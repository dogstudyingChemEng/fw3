#!/usr/bin/env python3
"""Stage-9 Top-k routing and extraction-confidence ablation.

Uses the frozen Stage-5 adaptive state (Order A, seed 13).  Dev-pooled z-score
statistics are frozen per k and applied unchanged to test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_common import install_state_slot, state_deltas, write_json
from scfc_lora.evaluation_engine import aggregate_metrics, parse_generation, route_representations
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.router_confidence_topk import (
    ALPHAS,
    BETAS,
    KS,
    choose_candidate,
    select_configuration,
    stats_for_k,
)
from scfc_lora.scfc_projection import DictionaryAtom, ModuleDictionary, SCFCDictionary
from scfc_lora.scfc_residual import ResidualAtom
from scfc_lora.shared_baseline import ORDER_A
from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import build_span_prompt
from stage_utils import all_representations, data_split, ensure_empty, load_all_scenes, scene_router_from_reps, types_by_scene

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE5 = Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13")
DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "scene_router": "1.0.0",
    "lora_composition": "1.0.1",
    "router_confidence_topk": "1.0.0",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}


def load_adaptive_deltas(composed: ComposedLM, seed: int, stage5_dir: Path = STAGE5) -> dict[str, dict[str, torch.Tensor]]:
    dictionary_payload = torch.load(stage5_dir / "dictionary_D0_tensors.pt", map_location="cpu", weights_only=False)
    dictionary = SCFCDictionary(version=dictionary_payload["version"])
    for module_key, record in dictionary_payload["atoms"].items():
        atoms = [
            DictionaryAtom(atom_id, module_key, 0, record["u"][i].float(), record["v"][i].float(), np.ones(65536, dtype=np.float32))
            for i, atom_id in enumerate(record["atom_ids"])
        ]
        dictionary.modules[module_key] = ModuleDictionary(module_key, atoms)
    output = {}
    for scene in ORDER_A:
        state = torch.load(stage5_dir / "state_tensors" / "adaptive" / f"{scene}.pt", map_location="cpu", weights_only=False)
        atoms = [
            ResidualAtom(
                atom_id=record["atom_id"], module_key=record["module_key"], u=record["u"], v=record["v"],
                sigma=float(record["sigma"]),
            )
            for record in state["residual_atoms"]
        ]
        output[scene] = state_deltas(
            dictionary, {key: value.float() for key, value in state["coefficients"].items()}, atoms
        )
    return output


def generate_candidates(
    composed: ComposedLM,
    examples: Sequence[Any],
    scene: str,
    slot: str,
    max_new: int,
    batch_size: int,
) -> dict[str, dict[str, Any]]:
    composed.activate([slot])
    prompts = [build_span_prompt(example.text) for example in examples]
    start = time.perf_counter()
    generations = composed.generate_batch(
        prompts, max_new_tokens=max_new, batch_size=batch_size, return_token_logprobs=True
    )
    elapsed = time.perf_counter() - start
    results = {}
    for example, generation in zip(examples, generations):
        parsed, syntax, structure, error = parse_generation(generation["raw_text"])
        token_scores = generation.get("token_logprobs") or []
        confidence = float(sum(token_scores) / len(token_scores)) if token_scores else 0.0
        results[f"{scene}:{example.example_id}"] = {
            "scene": scene,
            "raw_generation": generation["raw_text"],
            "parsed_prediction": parsed,
            "json_syntax_valid": syntax,
            "json_structure_valid": structure,
            "valid": bool(structure),
            "extract_confidence": confidence,
            "generated_tokens": generation["generated_tokens"],
            "hit_max_new_tokens": generation["hit_max_new_tokens"],
            "elapsed_seconds": elapsed,
        }
    return results


def chosen_metrics(
    examples: Sequence[Any],
    chosen: Sequence[Mapping[str, Any]],
    types: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    per_scene_rows: dict[str, list[dict[str, Any]]] = {}
    for example, candidate in zip(examples, chosen):
        row = {
            "text": example.text,
            "token_count": len(example.tokens),
            "gold_entities": gold_entities(example),
            "parsed_prediction": candidate["parsed_prediction"],
            "json_syntax_valid": candidate["json_syntax_valid"],
            "json_structure_valid": candidate["json_structure_valid"],
            "raw_generation": candidate["raw_generation"],
            "hit_max_new_tokens": candidate["hit_max_new_tokens"],
        }
        per_scene_rows.setdefault(example.scene_id, []).append(row)
    per_scene = {
        scene: compute_span_metrics(rows, list(types[scene])) for scene, rows in per_scene_rows.items()
    }
    return aggregate_metrics(per_scene)


def per_example_f1(gold: Sequence[Mapping[str, Any]], prediction: Sequence[Mapping[str, Any]] | None) -> float:
    rows = [
        {
            "text": "",
            "token_count": 10**9,
            "gold_entities": list(gold),
            "parsed_prediction": list(prediction or []),
            "json_syntax_valid": True,
            "json_structure_valid": True,
        }
    ]
    # Use a type set that accepts every predicted type.
    types = sorted({str(item.get("type", "")) for item in list(gold) + list(prediction or [])})
    return float(compute_span_metrics(rows, types)["span_multiset"]["f1"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/final_scfc_lora_experiments/stage9_routing_ablation/seed13"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage5-dir", type=Path, default=STAGE5)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/final_scfc_lora_experiments/shared_assets"))
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    ensure_empty(args.artifact_dir)
    run_id = f"stage9_routing_ablation_seed{args.seed}"
    if not args.validation:
            append_run(
            {
                "run_id": run_id,
                "method": "topk_confidence_routing",
                "scene_order": list(ORDER_A),
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": DEPENDENCY_CLOSURE,
                "new_or_reuse": "reuses_stage5_adaptive_state",
                "upstream_run_ids": [f"stage5_residual_ablation_seed{args.seed}"],
                "output_dir": str(args.artifact_dir),
                "mode": "routing_analysis",
                "enters_main_table": True,
                "status": "started",
            }
        )
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        payload = load_all_scenes(list(ORDER_A), composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, ORDER_A)
        cache_root = args.cache_root
        reps = all_representations(composed, payload, ORDER_A, cache_root=cache_root, seed=args.seed)
        router = scene_router_from_reps(reps["train"], ORDER_A)
        deltas_by_scene = load_adaptive_deltas(composed, args.seed, args.stage5_dir)
        for scene in ORDER_A:
            install_state_slot(composed, f"scfc_{scene}", deltas_by_scene[scene])
        max_new = {scene: payload["max_new"][scene] for scene in ORDER_A}

        candidates_by_split: dict[str, list[list[dict[str, Any]]]] = {}
        examples_by_split: dict[str, list[Any]] = {}
        latency: dict[str, Any] = {}
        for split in ("dev", "test"):
            examples = []
            all_reps = []
            for scene in ORDER_A:
                examples.extend(payload["data"][scene]["dev" if split == "dev" else "test"])
                all_reps.append(reps[split][scene]["representations"].float())
            examples_by_split[split] = examples
            representations = torch.cat(all_reps, dim=0)
            routes = route_representations(router, representations, k=args.k)
            start = time.perf_counter()
            per_scene_candidates = {}
            for scene in ORDER_A:
                group = [index for index, route in enumerate(routes) if scene in [item[0] for item in route]]
                if not group:
                    continue
                group_examples = [examples[index] for index in group]
                generated = generate_candidates(
                    composed, group_examples, scene, f"scfc_{scene}", max_new[scene], args.batch_size
                )
                per_scene_candidates[scene] = generated
            candidates_by_split[split] = []
            for example, route in zip(examples, routes):
                candidates = []
                for rank, (scene, probability, logprob) in enumerate(route, start=1):
                    record = per_scene_candidates.get(scene, {}).get(f"{scene}:{example.example_id}")
                    if record is None:
                        continue
                    candidate = dict(record)
                    candidate.update(
                        {
                            "rank": rank,
                            "route_probability": probability,
                            "route_logprob": logprob,
                            "routed_scene": scene,
                            "true_scene": example.scene_id,
                        }
                    )
                    candidates.append(candidate)
                candidates_by_split[split].append(candidates)
            latency[split] = {
                "elapsed_seconds": time.perf_counter() - start,
                "examples": len(examples),
                "seconds_per_example": (time.perf_counter() - start) / max(1, len(examples)),
                "candidates_per_example": sum(len(item) for item in candidates_by_split[split]) / max(1, len(examples)),
            }
            with (args.artifact_dir / f"{split}_candidates.jsonl").open("w", encoding="utf-8") as handle:
                for example, candidates in zip(examples, candidates_by_split[split]):
                    handle.write(
                        json.dumps(
                            {
                                "example_id": example.example_id,
                                "scene_id": example.scene_id,
                                "text": example.text,
                                "gold_entities": gold_entities(example),
                                "candidates": candidates,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        dev_candidates = candidates_by_split["dev"]
        dev_examples = examples_by_split["dev"]
        grid = []
        stats_by_k = {}
        for k in KS:
            stats = stats_for_k(dev_candidates, k)
            stats_by_k[k] = stats
            for alpha in ALPHAS:
                for beta in BETAS:
                    chosen = [choose_candidate(candidates[:k], stats, alpha, beta) for candidates in dev_candidates]
                    metrics = chosen_metrics(dev_examples, chosen, types)
                    grid.append(
                        {
                            "k": k,
                            "alpha": float(alpha),
                            "beta": float(beta),
                            "dev_f1": float(metrics["micro_span"]["f1"]),
                            "dev_macro_f1": float(metrics["macro_span_f1"]),
                        }
                    )
        selected = select_configuration(grid)
        test_candidates = candidates_by_split["test"]
        test_examples = examples_by_split["test"]
        test_stats = stats_by_k[int(selected["k"])]
        test_chosen = [
            choose_candidate(candidates[: int(selected["k"])], test_stats, float(selected["alpha"]), float(selected["beta"]))
            for candidates in test_candidates
        ]
        test_metrics = chosen_metrics(test_examples, test_chosen, types)
        dev_chosen = [
            choose_candidate(candidates[: int(selected["k"])], stats_by_k[int(selected["k"])], float(selected["alpha"]), float(selected["beta"]))
            for candidates in dev_candidates
        ]
        dev_metrics = chosen_metrics(dev_examples, dev_chosen, types)

        recall = {}
        for k in KS:
            hits = sum(1 for example, candidates in zip(dev_examples, dev_candidates) if any(c["routed_scene"] == example.scene_id for c in candidates[:k]))
            best_hits = 0
            for example, candidates in zip(dev_examples, dev_candidates):
                gold = gold_entities(example)
                if any(per_example_f1(gold, c["parsed_prediction"]) >= 1.0 for c in candidates[:k]):
                    best_hits += 1
            recall[k] = {
                "scene_recall": hits / len(dev_examples),
                "oracle_extraction_recall": best_hits / len(dev_examples),
            }

        errors = {"routing_error": 0, "extraction_error": 0, "correct": 0}
        for example, candidate in zip(test_examples, test_chosen):
            if candidate["routed_scene"] != example.scene_id:
                errors["routing_error"] += 1
                continue
            f1 = per_example_f1(gold_entities(example), candidate["parsed_prediction"])
            if f1 >= 1.0:
                errors["correct"] += 1
            else:
                errors["extraction_error"] += 1
        total_errors = sum(errors.values())
        for key in errors:
            errors[key] = errors[key] / total_errors if total_errors else 0.0

        # New scene key registration effect on old-scene routing.
        registration = []
        for prefix in range(1, len(ORDER_A) + 1):
            seen = ORDER_A[:prefix]
            if prefix == 1:
                continue
            prefix_router = scene_router_from_reps(reps["train"], seen)
            old = seen[:-1]
            correct = 0
            total = 0
            for scene in old:
                routes = route_representations(prefix_router, reps["dev"][scene]["representations"], k=1)
                correct += sum(1 for route in routes if route[0][0] == scene)
                total += len(routes)
            registration.append(
                {
                    "registered_scenes": seen,
                    "new_scene": seen[-1],
                    "old_scene_routing_accuracy": correct / total if total else 0.0,
                }
            )

        stage5 = json.loads((args.stage5_dir / "residual_ablation.json").read_text(encoding="utf-8"))
        oracle_dev = stage5["variants"]["adaptive"]
        def macro_micro(span_key: str):
            tp = fp = fn = 0
            for scene in ORDER_A:
                span = oracle_dev[scene].get(span_key) or {}
                tp += int(span.get("tp", 0)); fp += int(span.get("fp", 0)); fn += int(span.get("fn", 0))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            micro = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            macro = sum(
                float(oracle_dev[scene].get(span_key, {}).get("f1", 0.0)) for scene in ORDER_A
            ) / len(ORDER_A)
            return {"micro_f1": micro, "macro_f1": macro, "tp": tp, "fp": fp, "fn": fn}
        oracle = {
            "dev_macro_f1": sum(float(oracle_dev[scene]["dev_f1"]) for scene in ORDER_A) / len(ORDER_A),
            "test_macro_f1": sum(float(oracle_dev[scene]["test_f1"]) for scene in ORDER_A) / len(ORDER_A),
            "dev_span": macro_micro("dev_span"),
            "test_span": macro_micro("test_span"),
            "per_scene_dev": {scene: float(oracle_dev[scene]["dev_f1"]) for scene in ORDER_A},
            "per_scene_test": {scene: float(oracle_dev[scene]["test_f1"]) for scene in ORDER_A},
            "source": "stage5 adaptive state",
        }
        report = {
            "status": "complete",
            "run_id": run_id,
            "scene_order": list(ORDER_A),
            "seed": args.seed,
            "grid": grid,
            "selected": selected,
            "frozen_dev_stats": {
                str(k): {
                    "route_mean": stats.route_mean,
                    "route_std": stats.route_std,
                    "extract_mean": stats.extract_mean,
                    "extract_std": stats.extract_std,
                }
                for k, stats in stats_by_k.items()
            },
            "dev": dev_metrics,
            "test": test_metrics,
            "oracle": oracle,
            "recall_at_k": recall,
            "routing_accuracy_top1": sum(1 for example, candidate in zip(test_examples, test_chosen) if candidate["routed_scene"] == example.scene_id) / len(test_examples),
            "error_decomposition": errors,
            "latency": latency,
            "router_truncation": {
                split: {scene: {"truncated": reps[split][scene]["truncated"], "rate": reps[split][scene]["truncation_rate"]} for scene in ORDER_A}
                for split in ("train", "dev", "test")
            },
            "scene_key_registration_effect": registration,
            "dependency_closure": DEPENDENCY_CLOSURE,
            "notes": [
                "z-score statistics are pooled over complete dev candidates for each k and frozen before test",
                "test never recomputes or per-sample z-scores",
                "each example returns exactly one selected prediction",
            ],
        }
        write_json(args.artifact_dir / "routing_ablation.json", report)
        if not args.validation:
            append_event(run_id, "completed", output_dir=str(args.artifact_dir), selected=selected)
            progress_update("9", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed")
        print(json.dumps({"run_id": run_id, "selected": selected, "test_f1": test_metrics["micro_span"]["f1"]}))
    except Exception as exc:  # noqa: BLE001
        record_failure("9", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
