"""Post-freeze Oracle / Top-1 / Top-k routing for a saved v2 state (dev only)."""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.span_data import SpanExample, gold_entities
from scfc_lora.span_prompt import build_span_prompt, parse_span_json

from .evaluate import Evaluator, dev_screening_subset, install_deltas, load_scene_examples, scene_types
from .paths import ORDER, SCENES, append_run_event, ensure_empty, write_json
from .state import SystemState, load_system_state


def build_prototypes(composed, scenes: Sequence[str], cache_dir: Path) -> dict[str, torch.Tensor]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    prototypes = {}
    for scene in scenes:
        path = cache_dir / f"{scene}.pt"
        if path.exists():
            prototypes[scene] = torch.load(path, map_location="cpu", weights_only=True).float()
            continue
        examples = load_scene_examples(scene, "train")
        reps, _ = composed.extract_hidden_mean([example.text for example in examples], max_length=512, batch_size=16)
        prototype = torch.nn.functional.normalize(reps.float().mean(dim=0), dim=0)
        torch.save(prototype.half(), path)
        prototypes[scene] = prototype
    return prototypes


def route(composed, examples: Sequence[SpanExample], prototypes: Mapping[str, torch.Tensor],
          *, temperature: float = 0.07, k: int = 2) -> list[dict[str, Any]]:
    reps, _ = composed.extract_hidden_mean([example.text for example in examples], max_length=512, batch_size=16)
    ids = list(prototypes)
    proto = torch.stack([prototypes[scene] for scene in ids], dim=0)
    x = torch.nn.functional.normalize(reps.float(), dim=-1)
    similarities = x @ torch.nn.functional.normalize(proto, dim=-1).T
    probs = torch.softmax(similarities / temperature, dim=1)
    values, indices = torch.topk(probs, k=min(k, len(ids)), dim=1)
    output = []
    for row in range(similarities.shape[0]):
        sims = similarities[row]
        mean = float(sims.mean().item())
        std = float(sims.std(unbiased=False).item()) or 1.0
        top = []
        for value, index in zip(values[row].tolist(), indices[row].tolist()):
            top.append({
                "scene": ids[index],
                "probability": float(value),
                "similarity": float(sims[index].item()),
                "zscore": (float(sims[index].item()) - mean) / std,
            })
        output.append({"top": top})
    return output


def _span_counts(row: Mapping[str, Any], types: Sequence[str]) -> tuple[int, int, int]:
    gold = row.get("gold_entities") or []
    parsed = row.get("parsed_prediction")
    prediction = list(parsed) if isinstance(parsed, list) else []
    gold_counter = Counter((int(item["start_token"]), int(item["end_token"]), str(item["type"])) for item in gold)
    pred_counter = Counter()
    invalid = 0
    n_tokens = int(row.get("token_count", 0))
    for item in prediction:
        try:
            start, end, typ = int(item["start_token"]), int(item["end_token"]), str(item["type"])
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if typ in types and 0 <= start < end <= n_tokens:
            pred_counter[(start, end, typ)] += 1
        else:
            invalid += 1
    tp = sum((gold_counter & pred_counter).values())
    fp = sum((pred_counter - gold_counter).values()) + invalid
    fn = sum((gold_counter - pred_counter).values())
    return tp, fp, fn


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_scene_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        types = scene_types(row["scene_id"])
        tp, fp, fn = _span_counts(row, types)
        per_scene_counts[row["scene_id"]][0] += tp
        per_scene_counts[row["scene_id"]][1] += fp
        per_scene_counts[row["scene_id"]][2] += fn
    per_scene = {scene: _prf(*counts) for scene, counts in per_scene_counts.items()}
    total_tp = sum(counts[0] for counts in per_scene_counts.values())
    total_fp = sum(counts[1] for counts in per_scene_counts.values())
    total_fn = sum(counts[2] for counts in per_scene_counts.values())
    return {
        "scenes": per_scene,
        "macro_span_f1": sum(value["f1"] for value in per_scene.values()) / len(per_scene) if per_scene else 0.0,
        "micro_span": _prf(total_tp, total_fp, total_fn),
        "samples": len(rows),
    }


def _generate_for_scene(
    composed,
    examples: Sequence[SpanExample],
    scene: str,
    deltas: Mapping[str, torch.Tensor],
    *,
    batch_size: int,
    group_id: str,
) -> list[dict[str, Any]]:
    slot = f"__route_{scene}__"
    install_deltas(composed, slot, deltas)
    composed.activate([slot])
    rows = []
    try:
        max_new = SCENES[scene]["max_new_tokens"]
        for begin in range(0, len(examples), batch_size):
            batch = examples[begin : begin + batch_size]
            generations = composed.generate_batch(
                [build_span_prompt(example.text) for example in batch],
                max_new_tokens=max_new,
                batch_size=len(batch),
            )
            for example, generation in zip(batch, generations):
                raw = generation["raw_text"]
                try:
                    parsed = parse_span_json(raw)
                    syntax = structure = True
                except ValueError:
                    parsed = None
                    syntax = structure = False
                rows.append({
                    "scene_id": example.scene_id,
                    "true_scene": example.scene_id,
                    "routed_scene": scene,
                    "example_id": example.example_id,
                    "text": example.text,
                    "tokens": list(example.tokens),
                    "token_count": len(example.tokens),
                    "gold_entities": gold_entities(example),
                    "raw_generation": raw,
                    "parsed_prediction": parsed,
                    "json_syntax_valid": syntax,
                    "json_structure_valid": structure,
                    "generated_tokens": generation["generated_tokens"],
                    "generated_ids": generation.get("generated_token_ids", []),
                    "hit_max_new_tokens": generation["hit_max_new_tokens"],
                })
    finally:
        composed.remove_slot(slot)
    return rows


def run_routing(
    *,
    state_dir: str | Path,
    output_dir: str | Path,
    run_id: str,
    split: str = "dev",
    batch_size: int = 32,
    temperature: float = 0.07,
) -> dict[str, Any]:
    if split == "test":
        raise RuntimeError("routing is a dev-time analysis here; test after freeze is a separate audit")
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    evaluator = Evaluator(output_dir)
    state = load_system_state(state_dir)
    scenes = [scene for scene in ORDER["A"] if scene in state.scenes]
    started = time.time()
    try:
        prototypes = build_prototypes(evaluator.composed, scenes, output_dir / "prototype_cache")
        examples_by_scene = {scene: load_scene_examples(scene, split) for scene in scenes}
        all_examples = [example for scene in scenes for example in examples_by_scene[scene]]
        routes = route(evaluator.composed, all_examples, prototypes, temperature=temperature, k=2)
        # Oracle rows.
        oracle_rows = []
        for scene in scenes:
            deltas = state.materialize_scene(scene)
            oracle_rows.extend(_generate_for_scene(
                evaluator.composed, examples_by_scene[scene], scene, deltas,
                batch_size=batch_size, group_id=scene,
            ))
        # Top-1 rows: group by routed scene.
        top1_rows: list[dict[str, Any]] = []
        by_scene: dict[str, list[SpanExample]] = defaultdict(list)
        for example, routed in zip(all_examples, routes):
            by_scene[routed["top"][0]["scene"]].append(example)
        for scene, examples in by_scene.items():
            deltas = state.materialize_scene(scene)
            top1_rows.extend(_generate_for_scene(
                evaluator.composed, examples, scene, deltas,
                batch_size=batch_size, group_id=scene,
            ))
        # Top-2 rerank policy selection on a deterministic 512-example dev subset.
        subset_examples = dev_screening_subset(all_examples, 512)
        subset_routes = route(evaluator.composed, subset_examples, prototypes, temperature=temperature, k=2)
        subset_first_rows: dict[tuple[str, str], dict[str, Any]] = {}
        first_groups: dict[str, list[SpanExample]] = defaultdict(list)
        for example, routed in zip(subset_examples, subset_routes):
            first_groups[routed["top"][0]["scene"]].append(example)
        for scene, examples in first_groups.items():
            deltas = state.materialize_scene(scene)
            rows = _generate_for_scene(evaluator.composed, examples, scene, deltas,
                                       batch_size=batch_size, group_id=scene)
            for row in rows:
                subset_first_rows[(row["scene_id"], row["example_id"])] = row
        rerank_rows: dict[float, list[dict[str, Any]]] = {}
        for tau in (-1.0, 0.0, 0.5, 1.0):
            rerank_examples = [
                (example, routed) for example, routed in zip(subset_examples, subset_routes)
                if routed["top"][0]["zscore"] < tau
            ]
            second_groups: dict[str, list[SpanExample]] = defaultdict(list)
            for example, routed in rerank_examples:
                second_groups[routed["top"][1]["scene"]].append(example)
            second_rows: dict[tuple[str, str], dict[str, Any]] = {}
            for scene, examples in second_groups.items():
                deltas = state.materialize_scene(scene)
                rows = _generate_for_scene(evaluator.composed, examples, scene, deltas,
                                           batch_size=batch_size, group_id=scene)
                for row in rows:
                    second_rows[(row["scene_id"], row["example_id"])] = row
            rows = []
            for example in subset_examples:
                first_row = subset_first_rows[(example.scene_id, example.example_id)]
                rerank_entry = next((routed for item, routed in rerank_examples if item.scene_id == example.scene_id and item.example_id == example.example_id), None)
                if rerank_entry is None:
                    rows.append(first_row)
                    continue
                second_row = second_rows[(example.scene_id, example.example_id)]
                pair = [first_row, second_row]
                prompts = [build_span_prompt(example.text)] * 2
                ids = [row["generated_ids"] for row in pair]
                logprobs = evaluator.composed.score_generated(prompts, ids, batch_size=2)
                scores = [sum(values) / max(1, len(values)) for values in logprobs]
                rows.append(pair[0] if scores[0] >= scores[1] else pair[1])
            rerank_rows[tau] = rows
        subset_top1_rows = [subset_first_rows[(example.scene_id, example.example_id)] for example in subset_examples]
        top1_subset = _aggregate(subset_top1_rows)
        oracle = _aggregate(oracle_rows)
        top1 = _aggregate(top1_rows)
        routing_accuracy = sum(
            1 for row in top1_rows if row["true_scene"] == row["routed_scene"]
        ) / len(top1_rows) if top1_rows else 0.0
        group_accuracy = sum(
            1 for row in top1_rows
            if state.scenes[row["routed_scene"]].group_id == state.scenes[row["true_scene"]].group_id
        ) / len(top1_rows) if top1_rows else 0.0
        rerank = {str(tau): {**_aggregate(rows), "routing_accuracy": sum(
            1 for row in rows if row["true_scene"] == row["routed_scene"]
        ) / len(rows) if rows else 0.0} for tau, rows in rerank_rows.items()}
        best_policy = max(
            [("top1", top1_subset, 0.0)] + [(f"top2_tau{tau}", result, tau) for tau, result in rerank.items()],
            key=lambda item: (item[1]["macro_span_f1"], -item[2]),
        )
        summary = {
            "run_id": run_id,
            "phase": 7,
            "split": split,
            "status": "complete_dev_only",
            "state_dir": str(state_dir),
            "scenes": scenes,
            "oracle": oracle,
            "top1": {**top1, "routing_accuracy": routing_accuracy},
            "top1_subset_512": top1_subset,
            "top2_rerank_subset_512_by_tau": rerank,
            "rerank_policy_note": "Top-2 rerank policy is selected on a deterministic 512-example dev subset; Top-1 is reported on full dev.",
            "selected_policy": {"name": best_policy[0], "macro_span_f1": best_policy[1]["macro_span_f1"], "tau": best_policy[2]},
            "router_bytes": sum(2 * value.numel() + 32 for value in prototypes.values()) + 64,
            "routing_accuracy": routing_accuracy,
            "group_routing_accuracy": group_accuracy,
            "elapsed_seconds": time.time() - started,
        }
        for name, rows in (("oracle", oracle_rows), ("top1", top1_rows)):
            path = output_dir / f"{split}_{name}.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(output_dir / "routing.json", summary)
        append_run_event("run_finished", run_id=run_id, phase=7, status="complete_dev_only",
                         output_dir=str(output_dir))
        return summary
    finally:
        evaluator.close()
