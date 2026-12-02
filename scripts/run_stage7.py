#!/usr/bin/env python3
"""Stage-7 continual scene flow: nine methods x Order A/B at seed 13."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_common import state_deltas, write_json
from scfc_lora.composed_training import TrainConfig, train_composed
from scfc_lora.evaluation_engine import evaluate_oracle, oracle_dev_scores, route_representations
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.shared_baseline import (
    SCENE_ORDER,
    MethodState,
    adapter_delta_bytes,
    adapter_deltas,
    build_d002,
    build_d003,
    build_expert_slots,
    build_sequential,
    build_share_static,
    d002_gate_builder,
    d002_state,
    d003_gate_builder,
    d003_state,
    kmerge_state,
    kmerge_stream_experts,
    sequential_state,
    share_state,
)
from scfc_streaming import run_scfc_streaming
from reference_cache import cached_reference_dev
from signature_cache import adapter_signatures
from scfc_lora.function_signature import SignatureEngine
from stage_utils import (
    all_representations,
    combined_features,
    data_split,
    ensure_empty,
    evaluate_state,
    expert_router_from_prototypes,
    group_max_new,
    load_all_scenes,
    scene_router_from_reps,
    state_manifest,
    tree_bytes,
    types_by_scene,
    write_deployment_adapters,
)

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2_ROOT = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
STAGE5_ROOT = Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13")
BASE_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "scene_router": "1.0.0",
    "lora_composition": "1.0.1",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}
TRAIN_CLOSURE = {**BASE_CLOSURE, "shared_baseline": "1.0.1", "composed_training": "1.0.1"}
SHARED_CLOSURE = {**BASE_CLOSURE, "shared_baseline": "1.0.1"}
SCFC_CLOSURE = {
    **BASE_CLOSURE,
    "function_signature": "1.0.1",
    "scfc_projection": "1.0.1",
    "scfc_residual": "1.0.1",
}
DEPENDENCY_CLOSURE = {**TRAIN_CLOSURE, "function_signature": "1.0.1", "scfc_projection": "1.0.1", "scfc_residual": "1.0.1"}


def closure_for(method: str) -> dict[str, str]:
    if method == "independent":
        return dict(BASE_CLOSURE)
    if method in {"sequential_stream", "d002_stream", "d003_stream"}:
        return dict(TRAIN_CLOSURE)
    if method in {"kmerge_stream", "share_stream"}:
        return dict(SHARED_CLOSURE)
    return dict(SCFC_CLOSURE)
METHODS = [
    "independent",
    "sequential_stream",
    "d002_stream",
    "d003_stream",
    "kmerge_stream",
    "share_stream",
    "scfc_coefficient_only",
    "scfc_fixed_rank",
    "scfc_adaptive",
]


def adapter_path(scene: str, seed: int, root: Path | None = None) -> Path:
    return (root or STAGE2_ROOT) / f"seed{seed}" / scene / "best_adapter"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--order", required=True, choices=sorted(SCENE_ORDER))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    parser.add_argument("--stage5-dir", type=Path, default=STAGE5_ROOT)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/final_scfc_lora_experiments/shared_assets"))
    parser.add_argument("--no-reuse-stage5", action="store_true")
    args = parser.parse_args()
    scenes = list(SCENE_ORDER[args.order])
    ensure_empty(args.artifact_dir)
    run_id = args.run_id or f"stage7_{args.method}_order{args.order}_seed{args.seed}"
    reuse_stage5 = (
        args.method.startswith("scfc_")
        and args.seed == 13
        and args.order == "A"
        and args.stage5_dir.exists()
        and not args.no_reuse_stage5
    )
    if not args.validation:
            append_run(
            {
                "run_id": run_id,
                "method": args.method,
                "scene_order": scenes,
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": closure_for(args.method),
                "new_or_reuse": (
                    "reuses_stage5_adaptive_state" if reuse_stage5
                    else ("reuse_adapter_new_evaluation" if args.method == "independent" else "new")
                ),
                "upstream_run_ids": (
                    [f"stage5_residual_ablation_seed{args.seed}"] if reuse_stage5
                    else [f"stage2_independent_seed{args.seed}_{scene}" for scene in scenes]
                ),
                "output_dir": str(args.artifact_dir),
                "mode": "scene_flow",
                "enters_main_table": True,
                "status": "started",
            }
        )
    training_seconds = 0.0
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        payload = load_all_scenes(scenes, composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, scenes)
        dev = data_split(payload, scenes, "dev")
        test = data_split(payload, scenes, "test")
        max_new = {scene: payload["max_new"][scene] for scene in scenes}
        cache_root = args.cache_root
        reps = all_representations(composed, payload, scenes, cache_root=cache_root, seed=args.seed)
        adapter_deltas_map = {scene: adapter_deltas(adapter_path(scene, args.seed, args.stage2_root)) for scene in scenes}

        # Independent reference dev evaluations (also target_new references).
        references = {}
        reference_cache_root = Path("artifacts/final_scfc_lora_experiments/shared_assets")
        for scene in scenes:
            metrics = cached_reference_dev(
                composed,
                adapter_path(scene, args.seed, args.stage2_root),
                dev[scene],
                types[scene],
                max_new[scene],
                args.artifact_dir / "references" / f"dev_{scene}.jsonl",
                seed=args.seed,
                scene=scene,
                cache_root=reference_cache_root,
                batch_size=args.eval_batch_size,
            )
            references[scene] = metrics
        composed.remove_slot("ref_slot")

        stage_records: list[dict[str, Any]] = []
        historical_best: dict[str, float] = {}
        final_state: MethodState
        final_group_router = None
        final_scene_router = None
        training_metrics_all = []

        def record_stage(stage: int, seen: Sequence[str], per_scene: Mapping[str, float], router_accuracy: float, deployment_bytes: int, spans: Mapping[str, Any] | None = None) -> None:
            new_scene = seen[-1]
            for scene in seen:
                historical_best[scene] = max(historical_best.get(scene, -1.0), per_scene[scene])
            forgetting = {scene: historical_best[scene] - per_scene[scene] for scene in seen[:-1]}
            stage_records.append(
                {
                    "stage": stage,
                    "seen_scenes": list(seen),
                    "new_scene": new_scene,
                    "new_scene_dev_f1": per_scene[new_scene],
                    "dev_f1": dict(per_scene),
                    "historical_best_dev_f1": {scene: historical_best[scene] for scene in seen},
                    "forgetting": forgetting,
                    "router_accuracy": router_accuracy,
                    "deployment_bytes": deployment_bytes,
                    "dev_span": {scene: spans[scene] for scene in seen if spans and spans.get(scene)} if spans else {},
                }
            )
            write_json(args.artifact_dir / "stage_records.partial.json", stage_records)

        if args.method == "independent":
            for scene in scenes:
                composed.add_lora_from_adapter(f"ind_{scene}", adapter_path(scene, args.seed, args.stage2_root), trainable=False)
            for stage, scene in enumerate(scenes):
                seen = scenes[: stage + 1]
                per_scene = {item: float(references[item]["span_multiset"]["f1"]) for item in seen}
                router = scene_router_from_reps(
                    {item: {"representations": reps["train"][item]["representations"]} for item in seen}, seen
                )
                router_accuracy = 0.0
                total = 0
                for item in seen:
                    routes = route_representations(router, reps["dev"][item]["representations"], k=1)
                    router_accuracy += sum(1 for route in routes if route[0][0] == item)
                    total += len(routes)
                router_accuracy = router_accuracy / total if total else 0.0
                state = MethodState(
                    name="independent",
                    scene_slots={item: [f"ind_{item}"] for item in scenes},
                    group_slots={item: [f"ind_{item}"] for item in scenes},
                    scene_to_group={item: item for item in scenes},
                    deployment_bytes=sum(
                        composed.slot_parameter_bytes([f"ind_{item}"]) for item in seen
                    ),
                    deployment_components={item: composed.slot_parameter_bytes([f"ind_{item}"]) for item in seen},
                    metadata={"parameterization": "one independent rank-8 LoRA per scene"},
                )
                record_stage(stage, seen, per_scene, router_accuracy, state.deployment_bytes, {item: references[item]["span_multiset"] for item in seen})
            final_state = state
        elif args.method in {"sequential_stream", "d002_stream", "d003_stream"}:
            if args.method == "sequential_stream":
                build_sequential(composed)
                trainable = ["seq_shared"]
                gate = lambda batch_scenes, size, device: {"seq_shared": 1.0}
                shared_atom_bytes = 0
            elif args.method == "d002_stream":
                build_d002(composed, scenes)
                shared_atom_bytes = 0
                gate = d002_gate_builder(scenes)
            else:
                info = build_d003(composed, scenes, adapter_path(scenes[0], args.seed, args.stage2_root))
                shared_atom_bytes = int(info["shared_atom_bytes"])
                gate = d003_gate_builder(scenes)
            dev_cache: dict[str, dict[str, Any]] = {}
            for stage, scene in enumerate(scenes):
                seen = scenes[: stage + 1]
                if args.method == "sequential_stream":
                    trainable_here = ["seq_shared"]
                    state = sequential_state(composed, seen)
                elif args.method == "d002_stream":
                    trainable_here = ["d002_shared", f"d002_scene_{scene}"]
                    state = d002_state(composed, seen)
                else:
                    trainable_here = [f"d003_coeff_{scene}"] if stage > 0 else []
                    state = d003_state(composed, seen, shared_atom_bytes)
                if trainable_here:
                    features = combined_features(payload, [scene])

                    def eval_fn(epoch, seen=seen, state=state, cache=dev_cache):
                        return oracle_dev_scores(
                            composed,
                            {item: dev[item] for item in seen},
                            state.scene_slots,
                            {item: types[item] for item in seen},
                            {item: max_new[item] for item in seen},
                            args.eval_batch_size,
                            args.artifact_dir / f"stage{stage}"
                            / "epoch_dev",
                            epoch,
                            scenes=seen,
                            cached=cache if args.method == "d003_stream" else None,
                        )

                    config = TrainConfig(
                        min_epochs=1 if args.validation else 3,
                        max_epochs=1 if args.validation else 8,
                        patience=2,
                        min_delta=0.0005,
                        batch_size=args.batch_size,
                        seed=args.seed,
                    )
                    metrics = train_composed(
                        composed,
                        features,
                        trainable_here,
                        gate,
                        eval_fn,
                        config,
                        args.artifact_dir / f"stage{stage}",
                        phase_name=scene,
                    )
                    training_seconds += float(metrics["elapsed_seconds"])
                    training_metrics_all.append(metrics)
                    summary = metrics["best_dev_summary"]
                    if args.method == "d003_stream":
                        dev_cache[scene] = summary["scenes"][scene]
                else:
                    summary = oracle_dev_scores(
                        composed,
                        {item: dev[item] for item in seen},
                        state.scene_slots,
                        {item: types[item] for item in seen},
                        {item: max_new[item] for item in seen},
                        args.eval_batch_size,
                        args.artifact_dir / f"stage{stage}" / "dev",
                        stage,
                        scenes=seen,
                    )
                    if args.method == "d003_stream":
                        dev_cache[scene] = summary["scenes"][scene]
                per_scene = {item: float(summary["scenes"][item]["span_multiset"]["f1"]) for item in seen}
                router = scene_router_from_reps(
                    {item: {"representations": reps["train"][item]["representations"]} for item in seen}, seen
                )
                total = 0
                correct = 0
                for item in seen:
                    routes = route_representations(router, reps["dev"][item]["representations"], k=1)
                    correct += sum(1 for route in routes if route[0][0] == item)
                    total += len(routes)
                record_stage(stage, seen, per_scene, correct / total if total else 0.0, state.deployment_bytes, {item: summary["scenes"][item]["span_multiset"] for item in seen})
                if args.method == "sequential_stream":
                    state = sequential_state(composed, seen)
                elif args.method == "d002_stream":
                    state = d002_state(composed, seen)
                else:
                    state = d003_state(composed, seen, shared_atom_bytes)
            final_state = state
        elif args.method == "kmerge_stream":
            scene_router = scene_router_from_reps(reps["train"], scenes)
            prototypes = {scene: scene_router.prototypes[scene].tensor for scene in scenes}
            counts = {scene: len(payload["data"][scene]["train"]) for scene in scenes}
            adapters = {scene: adapter_path(scene, args.seed, args.stage2_root) for scene in scenes}
            experts = []
            for stage, scene in enumerate(scenes):
                seen = scenes[: stage + 1]
                experts = kmerge_stream_experts(seen, prototypes, counts, k=2, log=None)
                group_slots = build_expert_slots(composed, experts, adapters, prefix=f"km_s{stage}")
                state = kmerge_state(composed, experts, group_slots, name=f"K-Merge_stream_stage{stage}")
                per_scene = {}
                metrics_by_scene = {}
                for item in seen:
                    install = state.scene_slots[item]
                    from scfc_lora.evaluation_engine import evaluate_examples
                    metrics = evaluate_examples(
                        composed, dev[item], install, types[item], max_new[item], args.eval_batch_size,
                        args.artifact_dir / f"stage{stage}" / f"dev_{item}.jsonl", "dev", group_id=item,
                    )
                    per_scene[item] = float(metrics["span_multiset"]["f1"])
                    metrics_by_scene[item] = metrics["span_multiset"]
                expert_router = expert_router_from_prototypes(experts, prototypes, counts)
                total = correct = 0
                for item in seen:
                    routes = route_representations(expert_router, reps["dev"][item]["representations"], k=1)
                    correct += sum(1 for route in routes if route[0][0] == state.scene_to_group[item])
                    total += len(routes)
                record_stage(stage, seen, per_scene, correct / total if total else 0.0, state.deployment_bytes, metrics_by_scene)
            final_state = state
            final_group_router = expert_router_from_prototypes(experts, prototypes, counts)
            final_scene_router = scene_router_from_reps(reps["train"], scenes)
        elif args.method == "share_stream":
            scene_router = scene_router_from_reps(reps["train"], scenes)
            adapters = {scene: adapter_path(scene, args.seed, args.stage2_root) for scene in scenes}
            for stage, scene in enumerate(scenes):
                seen = scenes[: stage + 1]
                scene_slots, components = build_share_static(
                    composed, seen, {item: adapters[item] for item in seen}, prefix=f"sh_s{stage}"
                )
                state = share_state(composed, seen, scene_slots, components)
                per_scene = {}
                metrics_by_scene = {}
                from scfc_lora.evaluation_engine import evaluate_examples
                for item in seen:
                    metrics = evaluate_examples(
                        composed, dev[item], state.scene_slots[item], types[item], max_new[item],
                        args.eval_batch_size, args.artifact_dir / f"stage{stage}" / f"dev_{item}.jsonl", "dev",
                        group_id=item,
                    )
                    per_scene[item] = float(metrics["span_multiset"]["f1"])
                    metrics_by_scene[item] = metrics["span_multiset"]
                router = scene_router_from_reps(
                    {item: {"representations": reps["train"][item]["representations"]} for item in seen}, seen
                )
                total = correct = 0
                for item in seen:
                    routes = route_representations(router, reps["dev"][item]["representations"], k=1)
                    correct += sum(1 for route in routes if route[0][0] == item)
                    total += len(routes)
                record_stage(stage, seen, per_scene, correct / total if total else 0.0, state.deployment_bytes, metrics_by_scene)
            final_state = state
            final_scene_router = scene_router_from_reps(reps["train"], scenes)
        else:
            variant = args.method.replace("scfc_", "")
            if args.seed == 13 and args.order == "A" and args.stage5_dir.exists() and not args.no_reuse_stage5:
                summary_payload = json.loads((args.stage5_dir / "residual_ablation.json").read_text(encoding="utf-8"))
                states_meta = summary_payload["variants"][variant]
                dictionary_meta = summary_payload["dictionary"]
                coefficient_bytes_by_scene = {}
                for item in scenes:
                    payload_state = torch.load(args.stage5_dir / "state_tensors" / variant / f"{item}.pt", map_location="cpu", weights_only=False)
                    coefficient_bytes_by_scene[item] = sum(value.numel() * 4 for value in payload_state["coefficients"].values())
                for stage, scene in enumerate(scenes):
                    seen = scenes[: stage + 1]
                    per_scene = {item: float(states_meta[item]["dev_f1"]) for item in seen}
                    seen_router = scene_router_from_reps(
                        {item: {"representations": reps["train"][item]["representations"]} for item in seen}, seen
                    )
                    correct = total = 0
                    for item in seen:
                        routes = route_representations(seen_router, reps["dev"][item]["representations"], k=1)
                        correct += sum(1 for route in routes if route[0][0] == item)
                        total += len(routes)
                    deployment_here = int(dictionary_meta["deployment_bytes"]) + sum(
                        coefficient_bytes_by_scene[item] + int(states_meta[item].get("residual_bytes", 0)) for item in seen
                    )
                    record_stage(stage, seen, per_scene, correct / total if total else 0.0, deployment_here, {item: states_meta[item].get("dev_span") for item in seen})
                # Reconstruct final state slots for routing.
                state_tensors = torch.load(args.stage5_dir / "dictionary_D0_tensors.pt", map_location="cpu", weights_only=False)
                from scfc_lora.scfc_projection import DictionaryAtom, ModuleDictionary, SCFCDictionary
                import numpy as np
                dictionary = SCFCDictionary(version=state_tensors["version"])
                for module_key, record in state_tensors["atoms"].items():
                    atoms = [
                        DictionaryAtom(
                            atom_id, module_key, 0, record["u"][i].float(), record["v"][i].float(),
                            np.ones(65536, dtype=np.float32),
                        )
                        for i, atom_id in enumerate(record["atom_ids"])
                    ]
                    dictionary.modules[module_key] = ModuleDictionary(module_key, atoms)
                scene_slots = {}
                from scfc_lora.scfc_residual import ResidualAtom
                for scene in scenes:
                    payload_state = torch.load(
                        args.stage5_dir / "state_tensors" / variant / f"{scene}.pt", map_location="cpu", weights_only=False
                    )
                    atoms = [
                        ResidualAtom(
                            atom_id=record["atom_id"], module_key=record["module_key"], u=record["u"], v=record["v"],
                            sigma=float(record["sigma"]),
                        )
                        for record in payload_state["residual_atoms"]
                    ]
                    deltas = state_deltas(
                        dictionary,
                        {key: value.float() for key, value in payload_state["coefficients"].items()},
                        atoms,
                    )
                    from scfc_common import install_state_slot
                    slot = f"scfc_{variant}_{scene}"
                    complete = {key: deltas[key] for key in composed.module_keys() if deltas.get(key) is not None}
                    if len(complete) != len(composed.modules):
                        raise RuntimeError("missing deltas for SCFC state")
                    install_state_slot(composed, slot, complete)
                    scene_slots[scene] = [slot]
                final_state = MethodState(
                    name=args.method,
                    scene_slots=scene_slots,
                    group_slots=dict(scene_slots),
                    scene_to_group={scene: scene for scene in scenes},
                    deployment_bytes=int(summary_payload["dictionary"]["deployment_bytes"]) + sum(
                        sum(value.numel() * 4 for value in payload_state["coefficients"].values())
                        + int(states_meta[scene].get("residual_bytes", 0))
                        for scene, payload_state in [
                            (scene, torch.load(args.stage5_dir / "state_tensors" / variant / f"{scene}.pt", map_location="cpu", weights_only=False))
                            for scene in scenes
                        ]
                    ),
                    deployment_components={
                        "dictionary_bytes": int(summary_payload["dictionary"]["deployment_bytes"]),
                        "residual_bytes": {scene: int(states_meta[scene].get("residual_bytes", 0)) for scene in scenes},
                    },
                    metadata={"reused_from": "stage5_residual_ablation", "variant": variant},
                )
                oracle_test = {
                    scene: {
                        "f1": float(states_meta[scene]["test_f1"]),
                        "reused_from": "stage5_residual_ablation",
                    }
                    for scene in scenes
                }
                final_scene_router = scene_router_from_reps(reps["train"], scenes)
                final_group_router = final_scene_router
                # Routed test evaluation is new in Stage 7.
                from scfc_lora.evaluation_engine import evaluate_routed
                all_examples = []
                all_reps = []
                for scene in scenes:
                    all_examples.extend(test[scene])
                    all_reps.append(reps["test"][scene]["representations"].float())
                final_group_router.save(args.artifact_dir / "group_router.json")
                final_scene_router.save(args.artifact_dir / "scene_router.json")
                routed = evaluate_routed(
                    composed,
                    all_examples,
                    torch.cat(all_reps, dim=0),
                    final_group_router,
                    final_state.group_slots,
                    final_state.scene_to_group,
                    types,
                    group_max_new(final_state, max_new),
                    args.eval_batch_size,
                    args.artifact_dir / "test_routed.jsonl",
                    "test",
                )
                final_test = {
                    "oracle": {
                        "scenes": oracle_test,
                        "macro_span_f1": sum(item["f1"] for item in oracle_test.values()) / len(scenes),
                        "reused_from": "stage5_residual_ablation",
                    },
                    "routed": routed,
                }
                write_json(args.artifact_dir / "stage_records.json", stage_records)
                write_json(args.artifact_dir / "final_test.json", final_test)
                write_json(args.artifact_dir / "state.json", state_manifest(final_state))
                write_json(
                    args.artifact_dir / "evaluation.json",
                    {
                        "status": "complete",
                        "run_id": run_id,
                        "method": args.method,
                        "scene_order": scenes,
                        "seed": args.seed,
                        "stage_records": stage_records,
                        "final_test": final_test,
                        "stage5_reuse": True,
                        "costs": {
                            "deployment_method_bytes": final_state.deployment_bytes,
                            "deployment_router_bytes": tree_bytes(args.artifact_dir / "group_router.json"),
                            "deployment_schema_bytes": Path("configs/schemas/level0_registry.json").stat().st_size,
                            "deployment_bytes": final_state.deployment_bytes
                            + tree_bytes(args.artifact_dir / "group_router.json")
                            + Path("configs/schemas/level0_registry.json").stat().st_size,
                            "audit_bytes": tree_bytes(args.artifact_dir),
                        },
                        "dependency_closure": closure_for(args.method),
                        "router_truncation": {
                            split: {
                                scene: {"truncated": reps[split][scene]["truncated"], "rate": reps[split][scene]["truncation_rate"], "samples": reps[split][scene]["samples"]}
                                for scene in scenes
                            }
                            for split in ("train", "dev", "test")
                        },
                        "notes": ["oracle Stage-5 states and test metrics reused with new Stage-7 run id; routed test is a new evaluation"],
                    },
                )
                if not args.validation:
                    append_event(run_id, "completed", output_dir=str(args.artifact_dir), reused_stage5=True)
                    progress_update("7", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed")
                print(json.dumps({"run_id": run_id, "status": "complete", "reused_stage5": True}))
                return
            # Generic streaming for other orders/seeds.
            engine = SignatureEngine(composed)
            stream = run_scfc_streaming(
                composed,
                payload,
                scenes,
                seed=args.seed,
                engine=engine,
                adapter_dirs={scene: adapter_path(scene, args.seed, args.stage2_root) for scene in scenes},
                out_dir=args.artifact_dir,
                dev_examples=dev,
                types=types,
                max_new=max_new,
                independent_dev_f1={scene: float(references[scene]["span_multiset"]["f1"]) for scene in scenes},
                variant=variant,
                cache_root=cache_root,
                model_name=MODEL,
                batch_size=args.eval_batch_size,
            )
            states = stream["states"]
            for stage, scene in enumerate(scenes):
                seen = scenes[: stage + 1]
                per_scene = {item: float(states[item]["dev_f1"]) for item in seen}
                seen_router = scene_router_from_reps(
                    {item: {"representations": reps["train"][item]["representations"]} for item in seen}, seen
                )
                correct = total = 0
                for item in seen:
                    routes = route_representations(seen_router, reps["dev"][item]["representations"], k=1)
                    correct += sum(1 for route in routes if route[0][0] == item)
                    total += len(routes)
                record_stage(stage, seen, per_scene, correct / total if total else 0.0, int(stream["summary"]["deployment_bytes"]), {item: states[item].get("dev_span") for item in seen})
            scene_slots = {}
            from scfc_common import install_state_slot
            for scene in scenes:
                state = states[scene]
                deltas = state_deltas(stream["dictionary"], state["coefficients"], state["residual_atoms"])
                slot = f"scfc_{variant}_{scene}"
                install_state_slot(composed, slot, deltas)
                scene_slots[scene] = [slot]
            final_state = MethodState(
                name=args.method,
                scene_slots=scene_slots,
                group_slots=dict(scene_slots),
                scene_to_group={scene: scene for scene in scenes},
                deployment_bytes=int(stream["summary"]["deployment_bytes"]),
                deployment_components={"summary": int(stream["summary"]["deployment_bytes"])},
                metadata={"fallback_count": stream["summary"]["fallback_count"]},
            )
            final_scene_router = scene_router_from_reps(reps["train"], scenes)
            final_group_router = final_scene_router

        # Common final test evaluation.
        group_router = final_group_router or scene_router_from_reps(reps["train"], scenes)
        scene_router = final_scene_router or scene_router_from_reps(reps["train"], scenes)
        group_router.save(args.artifact_dir / "group_router.json")
        scene_router.save(args.artifact_dir / "scene_router.json")
        evaluation_payload = evaluate_state(
            composed,
            payload,
            final_state,
            args.artifact_dir / "final_test",
            split="test",
            group_router=group_router,
            scene_router=scene_router,
            representations_by_scene=reps["test"],
            scenes=scenes,
            batch_size=args.eval_batch_size,
        )
        deployment_sizes = write_deployment_adapters(composed, final_state, args.artifact_dir, MODEL)
        evaluation = {
            "status": "complete",
            "run_id": run_id,
            "method": args.method,
            "scene_order": scenes,
            "seed": args.seed,
            "stage_records": stage_records,
            "final_dev_reference": {
                scene: float(references[scene]["span_multiset"]["f1"]) for scene in scenes
            },
            "final_test": evaluation_payload,
            "training": training_metrics_all,
            "state": state_manifest(final_state),
            "deployment_adapters_written": deployment_sizes,
            "costs": {
                "training_seconds": training_seconds,
                "deployment_method_bytes": final_state.deployment_bytes,
                "deployment_router_bytes": tree_bytes(args.artifact_dir / "group_router.json"),
                "deployment_schema_bytes": Path("configs/schemas/level0_registry.json").stat().st_size,
                "deployment_bytes": final_state.deployment_bytes
                + tree_bytes(args.artifact_dir / "group_router.json")
                + Path("configs/schemas/level0_registry.json").stat().st_size,
                "audit_bytes": tree_bytes(args.artifact_dir),
                "temporary_lora_bytes": sum(adapter_delta_bytes(adapter_path(scene, args.seed, args.stage2_root)) for scene in scenes),
            },
            "dependency_closure": closure_for(args.method),
            "data_version": DATA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "router_truncation": {
                split: {
                    scene: {"truncated": reps[split][scene]["truncated"], "rate": reps[split][scene]["truncation_rate"], "samples": reps[split][scene]["samples"]}
                    for scene in scenes
                }
                for split in ("train", "dev", "test")
            },
            "provenance": {
                "adapters": {scene: str(adapter_path(scene, args.seed, args.stage2_root)) for scene in scenes},
                "test_single_evaluation": True,
            },
            "notes": [
                "each stage evaluated all seen scenes on dev before the next scene arrived",
                "forgetting = historical best dev F1 minus current dev F1 for an old scene",
                "test evaluated once after the final configuration was frozen",
                "independent adapters may be reused across orders but routing/evaluation runs are distinct",
            ],
        }
        write_json(args.artifact_dir / "evaluation.json", evaluation)
        write_json(args.artifact_dir / "stage_records.json", stage_records)
        write_json(args.artifact_dir / "state.json", state_manifest(final_state))
        if not args.validation:
            append_event(run_id, "completed", output_dir=str(args.artifact_dir))
            progress_update("7", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed", last_method=args.method)
        print(json.dumps({"run_id": run_id, "status": "complete", "test_macro": evaluation_payload["oracle"]["macro_span_f1"]}))
    except Exception as exc:  # noqa: BLE001
        record_failure("7", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
