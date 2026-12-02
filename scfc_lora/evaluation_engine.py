"""Unified evaluation for composed multi-adapter states.

All evaluation writes one JSONL row per example and computes the official
exact-span multiset metrics from those rows.  Oracle evaluation activates the
true scene's state; routed evaluation activates the state selected from raw
text by the frozen scene router (no scene id is available at inference).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from .lora_composition import ComposedLM
from .scene_router import SceneRouter
from .span_data import SpanExample, gold_entities
from .span_metrics import compute_span_metrics
from .span_prompt import build_span_prompt, parse_span_json


def parse_generation(raw: str) -> tuple[list[dict[str, Any]] | None, bool, bool, str | None]:
    try:
        json.loads(raw.strip())
        syntax = True
    except json.JSONDecodeError:
        syntax = False
    try:
        parsed = parse_span_json(raw)
        return parsed, syntax, True, None
    except ValueError as exc:
        return None, syntax, False, str(exc)


def span_text_consistent(row: Mapping[str, Any]) -> bool:
    prediction = row.get("parsed_prediction")
    tokens = row.get("tokens") or []
    if not isinstance(prediction, list):
        return True
    for item in prediction:
        try:
            start, end = int(item["start_token"]), int(item["end_token"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (0 <= start < end <= len(tokens)):
            return False
        if " ".join(tokens[start:end]) != str(item.get("text", "")):
            return False
    return True


def evaluate_examples(
    composed: ComposedLM,
    examples: Sequence[SpanExample],
    slot_names: Sequence[str],
    schema_types: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    output: Path,
    split: str,
    *,
    group_id: str,
    extras: Mapping[str, Mapping[str, Any]] | None = None,
    progress_every_batches: int = 100,
    schema_types_by_scene: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Generate with one fixed set of active slots and score the saved rows."""
    output.parent.mkdir(parents=True, exist_ok=True)
    composed.activate(list(slot_names))
    start = time.perf_counter()
    consistent = 0
    with output.open("w", encoding="utf-8") as handle:
        for begin in range(0, len(examples), batch_size):
            batch = examples[begin : begin + batch_size]
            generations = composed.generate_batch(
                [build_span_prompt(example.text) for example in batch],
                max_new_tokens=max_new_tokens,
                batch_size=len(batch),
            )
            for example, generation in zip(batch, generations):
                raw = generation["raw_text"]
                parsed, syntax, structure, error = parse_generation(raw)
                row = {
                    "split": split,
                    "scene_id": example.scene_id,
                    "example_id": example.example_id,
                    "text": example.text,
                    "tokens": list(example.tokens),
                    "token_count": len(example.tokens),
                    "gold_entities": gold_entities(example),
                    "raw_generation": raw,
                    "parsed_prediction": parsed,
                    "parse_error": error,
                    "json_syntax_valid": syntax,
                    "json_structure_valid": structure,
                    "schema_types": list(
                        schema_types_by_scene.get(example.scene_id, schema_types)
                        if schema_types_by_scene
                        else schema_types
                    ),
                    "generated_tokens": generation["generated_tokens"],
                    "hit_max_new_tokens": generation["hit_max_new_tokens"],
                    "evaluated_group": group_id,
                    "active_slots": list(slot_names),
                }
                row["uid"] = f"{example.scene_id}:{example.example_id}"
                if extras and (example.scene_id, example.example_id) in extras:
                    row.update(extras[(example.scene_id, example.example_id)])
                row["span_text_consistent"] = span_text_consistent(row)
                consistent += int(row["span_text_consistent"])
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            batch_index = begin // batch_size + 1
            if progress_every_batches and batch_index % progress_every_batches == 0:
                print(
                    json.dumps(
                        {
                            "split": split,
                            "group": group_id,
                            "processed": min(begin + len(batch), len(examples)),
                            "total": len(examples),
                        }
                    ),
                    flush=True,
                )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = compute_span_metrics(rows, list(schema_types))
    metrics.update(
        {
            "split": split,
            "group_id": group_id,
            "active_slots": list(slot_names),
            "evaluated_samples": len(rows),
            "eval_elapsed_seconds": time.perf_counter() - start,
            "prediction_path": str(output),
            "max_new_tokens": max_new_tokens,
            "span_text_consistency_rate": consistent / len(rows) if rows else 0.0,
        }
    )
    return metrics


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def aggregate_metrics(per_scene: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Micro pooled counts, macro F1 over scenes, both for span and entity-set."""
    if not per_scene:
        return {"scenes": {}, "macro_span_f1": 0.0, "micro_span": _prf(0, 0, 0), "macro_entity_set_f1": 0.0, "micro_entity_set": _prf(0, 0, 0)}
    span_tp = span_fp = span_fn = 0
    set_tp = set_fp = set_fn = 0
    for metrics in per_scene.values():
        span = metrics["span_multiset"]
        span_tp += int(span["tp"]); span_fp += int(span["fp"]); span_fn += int(span["fn"])
        entity = metrics["entity_set"]
        set_tp += int(entity["tp"]); set_fp += int(entity["fp"]); set_fn += int(entity["fn"])
    return {
        "scenes": dict(per_scene),
        "macro_span_f1": sum(float(m["span_multiset"]["f1"]) for m in per_scene.values()) / len(per_scene),
        "micro_span": _prf(span_tp, span_fp, span_fn),
        "macro_entity_set_f1": sum(float(m["entity_set"]["f1"]) for m in per_scene.values()) / len(per_scene),
        "micro_entity_set": _prf(set_tp, set_fp, set_fn),
    }


def _max_new(value: int | Mapping[str, int], key: str) -> int:
    if isinstance(value, Mapping):
        if key not in value:
            raise KeyError(f"no max_new_tokens for {key}")
        return int(value[key])
    return int(value)


def evaluate_oracle(
    composed: ComposedLM,
    examples_by_scene: Mapping[str, Sequence[SpanExample]],
    scene_slots: Mapping[str, Sequence[str]],
    schema_types_by_scene: Mapping[str, Sequence[str]],
    max_new_tokens: int | Mapping[str, int],
    batch_size: int,
    output_dir: Path,
    split: str,
    *,
    progress_every_batches: int = 100,
) -> dict[str, Any]:
    """Evaluate each scene with its own state (true scene id available)."""
    per_scene: dict[str, Any] = {}
    for scene_id, examples in examples_by_scene.items():
        if not examples:
            continue
        per_scene[scene_id] = evaluate_examples(
            composed,
            list(examples),
            scene_slots[scene_id],
            schema_types_by_scene[scene_id],
            _max_new(max_new_tokens, scene_id),
            batch_size,
            output_dir / f"{split}_{scene_id}.jsonl",
            split,
            group_id=scene_id,
            progress_every_batches=progress_every_batches,
        )
    summary = aggregate_metrics(per_scene)
    summary["split"] = split
    summary["mode"] = "oracle"
    return summary


def route_representations(
    router: SceneRouter,
    representations: torch.Tensor,
    *,
    k: int = 1,
) -> list[list[tuple[str, float, float]]]:
    """Vectorised Top-k routing for a matrix of representations."""
    if representations.numel() == 0:
        return []
    ids = list(router.prototypes)
    proto = torch.stack([router.prototypes[sid].tensor for sid in ids], dim=0)
    x = torch.nn.functional.normalize(representations.float(), dim=-1)
    similarities = x @ torch.nn.functional.normalize(proto, dim=-1).T
    probs = torch.softmax(similarities / router.temperature, dim=1)
    values, indices = torch.topk(probs, k=min(k, len(ids)), dim=1, largest=True, sorted=True)
    out: list[list[tuple[str, float, float]]] = []
    for row_values, row_indices in zip(values.tolist(), indices.tolist()):
        entry = []
        for prob, index in zip(row_values, row_indices):
            entry.append((ids[index], float(prob), float(math.log(max(prob, 1e-12)))))
        out.append(entry)
    return out


def evaluate_routed(
    composed: ComposedLM,
    examples: Sequence[SpanExample],
    representations: torch.Tensor,
    router: SceneRouter,
    group_slots: Mapping[str, Sequence[str]],
    true_scene_to_group: Mapping[str, str],
    schema_types_by_scene: Mapping[str, Sequence[str]],
    max_new_tokens: int | Mapping[str, int],
    batch_size: int,
    output_path: Path,
    split: str,
    *,
    k: int = 1,
    progress_every_batches: int = 100,
) -> dict[str, Any]:
    """Top-1 routed evaluation: each text is assigned a state from raw text."""
    if len(examples) != representations.shape[0]:
        raise ValueError("one representation per example is required")
    routes = route_representations(router, representations, k=k)
    extras: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[SpanExample]] = {}
    rows_for_metrics: list[dict[str, Any]] = []
    routing_correct = 0
    for example, route in zip(examples, routes):
        top = route[0]
        group = top[0]
        extras[(example.scene_id, example.example_id)] = {
            "routed_group": group,
            "route_probability": top[1],
            "route_logprob": top[2],
            "route_topk": [{"group": g, "probability": p, "logprob": lp} for g, p, lp in route],
            "oracle_group": true_scene_to_group[example.scene_id],
        }
        groups.setdefault(group, []).append(example)
        routing_correct += int(group == true_scene_to_group[example.scene_id])
    build_start = time.perf_counter()
    for group, group_examples in groups.items():
        types = schema_types_by_scene[group_examples[0].scene_id]
        evaluate_examples(
            composed,
            group_examples,
            group_slots[group],
            types,
            _max_new(max_new_tokens, group),
            batch_size,
            output_path.with_suffix(f".{group}.jsonl"),
            split,
            group_id=group,
            extras=extras,
            progress_every_batches=progress_every_batches,
            schema_types_by_scene=schema_types_by_scene,
        )
    rows = []
    for group in groups:
        part = output_path.with_suffix(f".{group}.jsonl")
        rows.extend(json.loads(line) for line in part.read_text(encoding="utf-8").splitlines() if line.strip())
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_true_scene: dict[str, Any] = {}
    for scene_id in sorted({example.scene_id for example in examples}):
        scene_rows = [row for row in rows if row["scene_id"] == scene_id]
        types = schema_types_by_scene[scene_id]
        metrics = compute_span_metrics(scene_rows, list(types))
        metrics["split"] = split
        metrics["evaluated_samples"] = len(scene_rows)
        per_true_scene[scene_id] = metrics
    summary = aggregate_metrics(per_true_scene)
    summary.update(
        {
            "split": split,
            "mode": "routed",
            "k": k,
            "routing_accuracy": routing_correct / len(examples) if examples else 0.0,
            "prediction_path": str(output_path),
            "eval_elapsed_seconds": time.perf_counter() - build_start,
            "route_group_counts": {group: len(items) for group, items in groups.items()},
        }
    )
    return summary


def oracle_dev_scores(
    composed: ComposedLM,
    examples_by_scene: Mapping[str, Sequence[SpanExample]],
    scene_slots: Mapping[str, Sequence[str]],
    schema_types_by_scene: Mapping[str, Sequence[str]],
    max_new_tokens: int | Mapping[str, int],
    batch_size: int,
    output_dir: Path,
    epoch: int,
    *,
    scenes: Sequence[str] | None = None,
    cached: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dev metrics per scene with optional cached (unchanged) scene results."""
    selected = list(scenes) if scenes is not None else list(examples_by_scene)
    per_scene: dict[str, Any] = {}
    paths: dict[str, str] = {}
    for scene_id in selected:
        if cached and scene_id in cached:
            per_scene[scene_id] = cached[scene_id]
            paths[scene_id] = str(cached[scene_id].get("prediction_path", ""))
            continue
        path = output_dir / f"dev_epoch{epoch}_{scene_id}.jsonl"
        per_scene[scene_id] = evaluate_examples(
            composed,
            list(examples_by_scene[scene_id]),
            scene_slots[scene_id],
            schema_types_by_scene[scene_id],
            _max_new(max_new_tokens, scene_id),
            batch_size,
            path,
            "dev",
            group_id=scene_id,
        )
        paths[scene_id] = str(path)
    summary = aggregate_metrics(per_scene)
    summary["epoch"] = epoch
    summary["prediction_paths"] = paths
    return summary
