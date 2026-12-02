#!/usr/bin/env python3
"""Stage-4 function signatures and compatibility signals (Order A, seed 13).

Six directed pairs (A_i, A_j), i < j.  The shared base is the dictionary built
from the earlier scene's temporary LoRA; the target is the later scene's
temporary LoRA.  Sharing uses the SCFC coefficient-only projection with the
frozen eta grid, dev-selected eta, and dev F1 measured against an independent
reference evaluation of the same target adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_common import (
    ETA_GRID,
    aggregate_coverage,
    aggregate_parameter_error,
    dictionary_from_adapter,
    evaluate_state_dev,
    fit_summary,
    install_state_slot,
    state_deltas,
    write_json,
)
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scene_router import cosine_similarity
from scfc_lora.shared_baseline import ORDER_A, adapter_deltas
from signature_cache import adapter_signatures, sha256_file
from stage_utils import (
    all_representations,
    data_split,
    ensure_empty,
    load_all_scenes,
    scene_router_from_reps,
    types_by_scene,
)

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2_ROOT = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "scene_router": "1.0.0",
    "lora_composition": "1.0.1",
    "function_signature": "1.0.1",
    "scfc_projection": "1.0.1",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}


def adapter_path(scene: str, seed: int, root: Path = STAGE2_ROOT) -> Path:
    return root / f"seed{seed}" / scene / "best_adapter"


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def loocv_linear(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if len(x) < 2:
        return {"mae": 0.0, "rmse": 0.0, "predictions": [], "note": "insufficient pairs for leave-one-pair-out regression"}
    predictions = []
    for held in range(len(x)):
        mask = np.arange(len(x)) != held
        if mask.sum() < 2:
            predictions.append(float(np.mean(y[mask])))
            continue
        design = np.stack([x[mask], np.ones(mask.sum())], axis=1)
        coefficients, *_ = np.linalg.lstsq(design, y[mask], rcond=None)
        predictions.append(float(coefficients[0] * x[held] + coefficients[1]))
    errors = np.asarray(predictions) - y
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "predictions": [float(value) for value in predictions],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/final_scfc_lora_experiments/stage4_compatibility/seed13"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/final_scfc_lora_experiments/shared_assets"))
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--scenes", default=None, help="comma-separated subset for validation")
    args = parser.parse_args()
    scenes = [item.strip() for item in args.scenes.split(",")] if args.scenes else list(ORDER_A)
    ensure_empty(args.artifact_dir)
    run_id = f"stage4_compatibility_seed{args.seed}"
    if not args.validation:
            append_run(
            {
                "run_id": run_id,
                "method": "compatibility_signal_analysis",
                "scene_order": list(scenes),
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": DEPENDENCY_CLOSURE,
                "new_or_reuse": "reuses_stage2_adapters",
                "upstream_run_ids": [f"stage2_independent_seed{args.seed}_{scene}" for scene in scenes],
                "output_dir": str(args.artifact_dir),
                "mode": "analysis",
                "enters_main_table": False,
                "status": "started",
            }
        )
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        payload = load_all_scenes(scenes, composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, scenes)
        dev = data_split(payload, scenes, "dev")
        cache_root = args.cache_root
        reps = all_representations(composed, payload, scenes, cache_root=cache_root, seed=args.seed)
        router = scene_router_from_reps(reps["train"], scenes)
        prototypes = {scene: router.prototypes[scene].tensor for scene in scenes}
        engine = SignatureEngine(composed)
        signature_dir = cache_root / "signatures"
        adapter_sigs: dict[str, dict[str, np.ndarray]] = {}
        signature_seconds = 0.0
        for scene in scenes:
            start = time.perf_counter()
            adapter_sigs[scene] = adapter_signatures(
                engine, adapter_path(scene, args.seed, args.stage2_root), signature_dir, seed=args.seed, scene=scene, model_name=args.model_name
            )
            signature_seconds += time.perf_counter() - start

        references: dict[str, dict] = {}
        for scene in scenes:
            slot = f"ref_{scene}"
            start = time.perf_counter()
            metrics = evaluate_state_dev(
                composed,
                slot,
                adapter_deltas(adapter_path(scene, args.seed, args.stage2_root)),
                dev[scene],
                types[scene],
                payload["max_new"][scene],
                args.artifact_dir / "references" / f"{scene}.jsonl",
                batch_size=args.batch_size,
            )
            composed.remove_slot(slot)
            references[scene] = {
                "dev_span_multiset": metrics["span_multiset"],
                "dev_f1": float(metrics["span_multiset"]["f1"]),
                "eval_seconds": time.perf_counter() - start,
                "run_id": f"stage4_reference_seed{args.seed}_{scene}",
            }
            write_json(args.artifact_dir / "references" / f"{scene}_metrics.json", metrics)
            if not args.validation:
                append_run(
                    {
                        "run_id": f"stage4_reference_seed{args.seed}_{scene}",
                    "method": "independent_reference_evaluation",
                    "scene_order": [scene],
                    "seed": args.seed,
                    "data_version": DATA_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "algorithm_version": "0A.1",
                    "dependency_closure": DEPENDENCY_CLOSURE,
                    "new_or_reuse": "reuse_adapter_new_evaluation",
                    "upstream_run_ids": [f"stage2_independent_seed{args.seed}_{scene}"],
                    "output_dir": str(args.artifact_dir / "references" / f"{scene}.jsonl"),
                    "mode": "evaluation_only",
                    "enters_main_table": False,
                    "status": "completed",
                }
            )

        dictionaries: dict[str, Any] = {}
        for index, scene in enumerate(scenes[:-1]):
            dictionary, _coefficients = dictionary_from_adapter(
                adapter_path(scene, args.seed, args.stage2_root),
                engine,
                signature_dir / f"seed{args.seed}" / f"d0_atoms_{scene}.npz",
                scene_id=scene,
                model_name=args.model_name,
            )
            dictionaries[scene] = dictionary

        pairs = []
        fista_seconds = 0.0
        for i, earlier in enumerate(scenes):
            for later in scenes[i + 1 :]:
                pair_id = f"{earlier}__{later}"
                pair_dir = args.artifact_dir / "pairs" / pair_id
                pair_dir.mkdir(parents=True, exist_ok=True)
                dictionary = dictionaries[earlier]
                target_deltas = adapter_deltas(adapter_path(later, args.seed, args.stage2_root))
                phi = adapter_sigs[later]
                fit_start = time.perf_counter()
                grid = dictionary.fit_eta_grid(phi, ETA_GRID)
                fista_seconds += time.perf_counter() - fit_start
                eta_rows = []
                for eta in ETA_GRID:
                    fit = grid[float(eta)]
                    deltas = state_deltas(dictionary, {key: value["coefficients"] for key, value in fit["modules"].items()})
                    slot = f"pair_{earlier}_{later}_{eta}".replace(".", "_")
                    metrics = evaluate_state_dev(
                        composed,
                        slot,
                        deltas,
                        dev[later],
                        types[later],
                        payload["max_new"][later],
                        pair_dir / f"eta_{eta}.jsonl",
                        batch_size=args.batch_size,
                    )
                    composed.remove_slot(slot)
                    eta_rows.append(
                        {
                            "eta": float(eta),
                            "dev_f1": float(metrics["span_multiset"]["f1"]),
                            "dev_span": metrics["span_multiset"],
                            "coefficient_count": fit["coefficient_count"],
                            "converged_all": fit["converged_all"],
                            "iterations_max": fit["iterations_max"],
                            "coverage": aggregate_coverage(dictionary, phi, fit),
                            "fit": fit_summary(fit),
                            "prediction_path": str(pair_dir / f"eta_{eta}.jsonl"),
                        }
                    )
                chosen = max(eta_rows, key=lambda row: (row["dev_f1"], -row["coefficient_count"], -row["eta"]))
                fit = grid[chosen["eta"]]
                deltas = state_deltas(dictionary, {key: value["coefficients"] for key, value in fit["modules"].items()})
                coverage = aggregate_coverage(dictionary, phi, fit)
                parameter_error = aggregate_parameter_error(dictionary, target_deltas)
                schema_types_earlier = set(types[earlier])
                schema_types_later = set(types[later])
                jaccard = len(schema_types_earlier & schema_types_later) / len(schema_types_earlier | schema_types_later)
                text_similarity = cosine_similarity(prototypes[earlier].tolist(), prototypes[later].tolist())
                delta_f1 = chosen["dev_f1"] - references[later]["dev_f1"]
                pair = {
                    "pair_id": pair_id,
                    "earlier": earlier,
                    "later": later,
                    "signals": {
                        "schema_jaccard": jaccard,
                        "prototype_cosine": text_similarity,
                        "parameter_projection_error": parameter_error,
                        "function_coverage": coverage,
                    },
                    "dev_f1_independent_reference": references[later]["dev_f1"],
                    "dev_f1_shared": chosen["dev_f1"],
                    "dev_f1_change": delta_f1,
                    "harmful_sharing": bool(delta_f1 < 0),
                    "chosen_eta": chosen["eta"],
                    "eta_grid": eta_rows,
                    "deployment_dictionary_bytes": dictionary.deployment_bytes(),
                    "target_adapter_sha256": sha256_file(adapter_path(later, args.seed, args.stage2_root) / "adapter_model.safetensors"),
                }
                write_json(pair_dir / "pair_result.json", pair)
                pairs.append(pair)

        signal_names = ["schema_jaccard", "prototype_cosine", "parameter_projection_error", "function_coverage"]
        y = np.asarray([pair["dev_f1_change"] for pair in pairs], dtype=np.float64)
        comparison = {"pairs": pairs, "harmful_share_rate": float(np.mean([pair["harmful_sharing"] for pair in pairs])), "signals": {}}
        for name in signal_names:
            x = np.asarray([pair["signals"][name] for pair in pairs], dtype=np.float64)
            comparison["signals"][name] = {
                "pearson": pearson(x, y),
                "spearman": spearman(x, y),
                "leave_one_pair_out_linear": loocv_linear(x, y),
            }
        comparison["costs"] = {
            "signature_seconds_total": signature_seconds,
            "fista_seconds_total": fista_seconds,
            "dev_evaluations": len(pairs) * len(ETA_GRID) + len(scenes),
            "note": "signature cache hits reduce measured signature_seconds; cache construction is an update-process cost",
        }
        comparison["dependency_closure"] = DEPENDENCY_CLOSURE
        comparison["interpretation_guard"] = "exploratory predictive ability only; no threshold or action rule was predefined"
        write_json(args.artifact_dir / "compatibility_signal_comparison.json", comparison)
        write_json(args.artifact_dir / "references.json", references)
        append_event(run_id, "completed", output_dir=str(args.artifact_dir), harmful_share_rate=comparison["harmful_share_rate"])
        progress_update("4", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed")
        print(json.dumps({"run_id": run_id, "pairs": len(pairs), "harmful_share_rate": comparison["harmful_share_rate"]}))
    except Exception as exc:  # noqa: BLE001
        record_failure("4", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
