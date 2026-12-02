"""Shared orchestration helpers for Stage 3+ method runs.

These helpers handle data loading, router-asset caching, method evaluation and
cost bookkeeping.  All metric computation is delegated to the locked
``span_metrics`` module and the ``evaluation_engine`` module.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.evaluation_engine import (
    aggregate_metrics,
    evaluate_examples,
    evaluate_oracle,
    evaluate_routed,
    oracle_dev_scores,
    route_representations,
)
from scfc_lora.independent_lora import (
    DATA_VERSION,
    PROMPT_VERSION,
    SCENES,
    build_training_features,
    load_scene,
    schema_types,
)
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scene_router import SceneRouter
from scfc_lora.shared_baseline import Expert, MethodState, expert_prototype
from scfc_lora.span_data import SpanExample

SCENE_LIST = ["conll2003", "scierc", "wnut17", "fewnerd"]
SPLIT_FILE = {"train": "train", "dev": "val", "test": "test"}


def load_all_scenes(
    scenes: Sequence[str],
    tokenizer: Any,
    *,
    limit: int | None = None,
    max_length: int = 512,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"data": {}, "features": {}, "skipped": {}, "max_new": {}, "types": {}}
    for scene in scenes:
        train, dev, test = load_scene(scene, limit)
        features, skipped = build_training_features(train, tokenizer, max_length)
        payload["data"][scene] = {"train": train, "dev": dev, "test": test}
        payload["features"][scene] = features
        payload["skipped"][scene] = skipped
        payload["max_new"][scene] = (max(int(f["target_length"]) for f in features) + 8) if features else 8
        payload["types"][scene] = schema_types(scene)
    return payload


def combined_features(payload: Mapping[str, Any], scenes: Sequence[str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scene in scenes:
        for feature in payload["features"][scene]:
            row = dict(feature)
            row["scene_id"] = scene
            output.append(row)
    return output


def data_split(payload: Mapping[str, Any], scenes: Sequence[str], split: str) -> dict[str, list[SpanExample]]:
    key = "dev" if split == "dev" else split
    return {scene: payload["data"][scene][key] for scene in scenes}


def types_by_scene(payload: Mapping[str, Any], scenes: Sequence[str]) -> dict[str, list[str]]:
    return {scene: payload["types"][scene] for scene in scenes}


def _cache_path(cache_root: Path | None, seed: int, split: str, scene: str) -> Path | None:
    if cache_root is None:
        return None
    return cache_root / f"seed{seed}" / split / f"{scene}.pt"


@contextmanager
def _file_lock(path: Path):
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def representations(
    composed: ComposedLM,
    texts: Sequence[str],
    cache_file: Path | None,
    *,
    max_length: int = 512,
    batch_size: int = 16,
) -> tuple[torch.Tensor, list[int]]:
    if cache_file is None:
        composed.clear_gates()
        return composed.extract_hidden_mean(texts, max_length=max_length, batch_size=batch_size)
    with _file_lock(cache_file):
        if cache_file.exists():
            obj = torch.load(cache_file, map_location="cpu", weights_only=True)
            return obj["representations"].float(), list(obj["truncated"])
        composed.clear_gates()
        reps, truncated = composed.extract_hidden_mean(texts, max_length=max_length, batch_size=batch_size)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(str(cache_file) + f".tmp.{os.getpid()}")
        torch.save({"representations": reps.half(), "truncated": truncated}, temp)
        os.replace(temp, cache_file)
        return reps, truncated


def all_representations(
    composed: ComposedLM,
    payload: Mapping[str, Any],
    scenes: Sequence[str],
    *,
    cache_root: Path | None,
    seed: int,
    splits: Sequence[str] = ("train", "dev", "test"),
    batch_size: int = 16,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for split in splits:
        output[split] = {}
        for scene in scenes:
            examples = payload["data"][scene]["dev" if split == "dev" else split]
            reps, truncated = representations(
                composed,
                [example.text for example in examples],
                _cache_path(cache_root, seed, split, scene),
                batch_size=batch_size,
            )
            output[split][scene] = {
                "representations": reps,
                "samples": len(examples),
                "truncated": int(sum(truncated)),
                "truncation_rate": (sum(truncated) / len(examples)) if examples else 0.0,
            }
    return output


def scene_router_from_reps(
    reps: Mapping[str, Mapping[str, Any]], scenes: Sequence[str], temperature: float = 0.07
) -> SceneRouter:
    router = SceneRouter(temperature)
    for scene in scenes:
        router.register(scene, reps[scene]["representations"].float())
    return router


def expert_router_from_prototypes(
    experts: Sequence[Expert],
    scene_prototypes: Mapping[str, torch.Tensor],
    sample_counts: Mapping[str, int],
    temperature: float = 0.07,
) -> SceneRouter:
    router = SceneRouter(temperature)
    for index, expert in enumerate(experts):
        vector = expert_prototype(expert, scene_prototypes, sample_counts)
        router.register_prototype(
            f"expert_{index}", vector.tolist(), sum(sample_counts[scene] for scene in expert.members)
        )
    return router


def group_max_new(state: MethodState, max_new_by_scene: Mapping[str, int]) -> dict[str, int]:
    output: dict[str, int] = {}
    for group in state.group_slots:
        members = [scene for scene, mapped in state.scene_to_group.items() if mapped == group]
        output[group] = max(int(max_new_by_scene[scene]) for scene in members)
    return output


def _paths(prefix: Path, split: str) -> Path:
    return prefix / f"{split}_routed.jsonl"


def evaluate_state(
    composed: ComposedLM,
    payload: Mapping[str, Any],
    state: MethodState,
    output_dir: Path,
    *,
    split: str,
    group_router: SceneRouter,
    scene_router: SceneRouter,
    representations_by_scene: Mapping[str, Mapping[str, Any]],
    scenes: Sequence[str],
    batch_size: int = 32,
    k: int = 1,
) -> dict[str, Any]:
    examples_by_scene = data_split(payload, scenes, split)
    types = types_by_scene(payload, scenes)
    max_new = {scene: payload["max_new"][scene] for scene in scenes}
    oracle = evaluate_oracle(
        composed,
        examples_by_scene,
        state.scene_slots,
        types,
        max_new,
        batch_size,
        output_dir / f"{split}_oracle",
        split,
    )
    all_examples: list[SpanExample] = []
    all_reps: list[torch.Tensor] = []
    for scene in scenes:
        all_examples.extend(examples_by_scene[scene])
        all_reps.append(representations_by_scene[scene]["representations"].float())
    reps = torch.cat(all_reps, dim=0) if all_reps else torch.empty((0, 1))
    routed = evaluate_routed(
        composed,
        all_examples,
        reps,
        group_router,
        state.group_slots,
        state.scene_to_group,
        types,
        group_max_new(state, max_new),
        batch_size,
        _paths(output_dir, split),
        split,
        k=k,
    )
    # Scene-level routing accuracy with the scene key set (descriptive).
    route_correct = 0
    offset = 0
    for scene in scenes:
        count = len(examples_by_scene[scene])
        scene_reps = reps[offset : offset + count]
        route_correct += sum(1 for entry in route_representations(scene_router, scene_reps, k=1) if entry[0][0] == scene)
        offset += count
    routed["scene_routing_accuracy"] = route_correct / len(all_examples) if all_examples else 0.0
    routed["oracle_group_mapping"] = dict(state.scene_to_group)
    return {"oracle": oracle, "routed": routed}


def tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def cost_record(
    artifact_dir: Path,
    *,
    state: MethodState,
    router_path: Path,
    schema_path: Path,
    update_seconds: float,
    temporary_bytes: int,
    validation: bool = False,
) -> dict[str, Any]:
    deployment_method = int(state.deployment_bytes)
    deployment_router = router_path.stat().st_size if router_path.exists() else 0
    deployment_schema = schema_path.stat().st_size if schema_path.exists() else 0
    deployment_total = deployment_method + deployment_router + deployment_schema
    checkpoints = sum(
        tree_bytes(path)
        for path in list(artifact_dir.glob("*checkpoint-epoch*")) + list(artifact_dir.glob("best_state*"))
    )
    prediction_files = [p for p in artifact_dir.rglob("*.jsonl")]
    predictions = sum(p.stat().st_size for p in prediction_files)
    logs = sum(p.stat().st_size for p in artifact_dir.rglob("*.log"))
    adapters = sum(
        tree_bytes(path) for path in artifact_dir.glob("*_adapter")
    )
    reports = sum(
        p.stat().st_size
        for p in artifact_dir.glob("*.json")
        if p.name
        in {"evaluation.json", "train_metrics.json", "run_config.json", "router.json", "method_state.json"}
    )
    audit_total = checkpoints + predictions + logs + adapters + reports
    return {
        "deployment_persistent": {
            "total_bytes": deployment_total,
            "method_state_bytes": deployment_method,
            "components": dict(state.deployment_components),
            "router_bytes": deployment_router,
            "schema_bytes": deployment_schema,
            "note": "base model, tokenizer and calibration cache are shared infrastructure and excluded",
        },
        "update_process": {
            "elapsed_seconds": update_seconds,
            "temporary_adapter_bytes": int(temporary_bytes),
            "note": "includes temporary LoRA consumption and training time; checkpoint snapshots are audit artifacts",
        },
        "audit_artifacts": {
            "total_bytes": audit_total,
            "epoch_checkpoints_and_best_state": checkpoints,
            "predictions": predictions,
            "logs": logs,
            "deployment_adapters_written_for_verification": adapters,
            "configs_and_reports": reports,
            "validation_run": bool(validation),
        },
        "f1_byte_frontier_uses": "deployment_persistent.total_bytes",
    }


def write_deployment_adapters(
    composed: ComposedLM,
    state: MethodState,
    output_dir: Path,
    base_model_name: str,
) -> dict[str, Any]:
    sizes: dict[str, int] = {}
    for group, slots in state.group_slots.items():
        directory = output_dir / f"deployment_{group}_adapter"
        composed.save_peft(directory, slots, base_model_name=base_model_name, max_rank=64)
        sizes[group] = tree_bytes(directory)
    return sizes


def state_manifest(state: MethodState) -> dict[str, Any]:
    return {
        "name": state.name,
        "scene_slots": state.scene_slots,
        "group_slots": state.group_slots,
        "scene_to_group": state.scene_to_group,
        "deployment_bytes": state.deployment_bytes,
        "deployment_components": state.deployment_components,
        "metadata": state.metadata,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
