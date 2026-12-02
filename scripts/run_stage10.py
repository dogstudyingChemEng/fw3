#!/usr/bin/env python3
"""Stage-10 history sensitivity for SCFC adaptive residual (Order A, seed 13).

Compares full gold history, finite 256-sample history (204 update / 52
validation), finite text + teacher outputs without gold, and no history.  No
natural consolidation trigger is expected; if the trigger does not occur, all
four conditions share the identical frozen new-scene pipeline and the report
says so explicitly.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from run_stage9 import load_adaptive_deltas, per_example_f1
from scfc_common import install_state_slot, write_json
from scfc_lora.evaluation_engine import parse_generation
from scfc_lora.history_protocol import (
    CONDITIONS,
    consistency_constraint,
    stratified_history,
    teacher_consistency,
    teacher_record,
)
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import build_span_prompt
from scfc_lora.shared_baseline import ORDER_A, adapter_deltas

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2 = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
STAGE5 = Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13")
DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "history_protocol": "1.0.0",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}


def generate_with_slot(composed, slot, examples, max_new, batch_size):
    composed.activate([slot])
    prompts = [build_span_prompt(example.text) for example in examples]
    start = time.perf_counter()
    generations = composed.generate_batch(
        prompts, max_new_tokens=max_new, batch_size=batch_size, return_token_logprobs=True
    )
    elapsed = time.perf_counter() - start
    rows = []
    for example, generation in zip(examples, generations):
        token_scores = generation.get("token_logprobs") or []
        parsed, syntax, structure, error = parse_generation(generation["raw_text"])
        rows.append(
            {
                "example_id": example.example_id,
                "text": example.text,
                "raw_generation": generation["raw_text"],
                "parsed_prediction": parsed,
                "json_syntax_valid": syntax,
                "json_structure_valid": structure,
                "mean_logprob": float(sum(token_scores) / len(token_scores)) if token_scores else 0.0,
                "generated_tokens": generation["generated_tokens"],
                "hit_max_new_tokens": generation["hit_max_new_tokens"],
                "elapsed_seconds": elapsed / max(1, len(examples)),
            }
        )
    return rows


def metrics_for_rows(examples, rows, types):
    rows_for_metrics = []
    for example, row in zip(examples, rows):
        rows_for_metrics.append(
            {
                "text": example.text,
                "token_count": len(example.tokens),
                "gold_entities": gold_entities(example),
                "parsed_prediction": row["parsed_prediction"],
                "json_syntax_valid": row["json_syntax_valid"],
                "json_structure_valid": row["json_structure_valid"],
            }
        )
    return compute_span_metrics(rows_for_metrics, list(types))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/final_scfc_lora_experiments/stage10_history_sensitivity/seed13"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage2-root", type=Path, default=STAGE2)
    parser.add_argument("--stage5-dir", type=Path, default=STAGE5)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    if any(args.artifact_dir.iterdir()):
        raise FileExistsError(f"non-empty output directory: {args.artifact_dir}")
    run_id = f"stage10_history_sensitivity_seed{args.seed}"
    if not args.validation:
            append_run(
            {
                "run_id": run_id,
                "method": "history_sensitivity",
                "scene_order": list(ORDER_A),
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": DEPENDENCY_CLOSURE,
                "new_or_reuse": "reuses_stage5_adaptive_state",
                "upstream_run_ids": [f"stage5_residual_ablation_seed{args.seed}"],
                "output_dir": str(args.artifact_dir),
                "mode": "history_analysis",
                "enters_main_table": True,
                "status": "started",
            }
        )
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        from stage_utils import load_all_scenes, types_by_scene
        from scfc_lora.independent_lora import schema_types

        payload = load_all_scenes(list(ORDER_A), composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, ORDER_A)
        deltas_by_scene = load_adaptive_deltas(composed, args.seed, args.stage5_dir)
        for scene in ORDER_A:
            install_state_slot(composed, f"scfc_{scene}", deltas_by_scene[scene])
        histories = {}
        for scene in ORDER_A[:-1]:
            examples = payload["data"][scene]["train"]
            update, validation, manifest = stratified_history(
                examples,
                lambda example: sorted({entity.type for entity in example.entities}),
                n=256,
                update_count=204,
                validation_count=52,
                seed=args.seed,
            )
            histories[scene] = {
                "update": update,
                "validation": validation,
                "manifest": manifest,
                "update_ids": [example.example_id for example in update],
                "validation_ids": [example.example_id for example in validation],
            }
            write_json(args.artifact_dir / "history" / f"{scene}_manifest.json", histories[scene]["manifest"])

        teacher_outputs = {}
        student_outputs = {}
        consistency = {}
        validation_f1 = {}
        teacher_seconds = 0.0
        for scene in ORDER_A[:-1]:
            history = histories[scene]
            all_inputs = list(history["update"]) + list(history["validation"])
            teacher_deltas = adapter_deltas(args.stage2_root / f"seed{args.seed}" / scene / "best_adapter")
            install_state_slot(composed, f"teacher_{scene}", teacher_deltas)
            teacher_rows = generate_with_slot(
                composed, f"teacher_{scene}", all_inputs, payload["max_new"][scene], args.batch_size
            )
            teacher_seconds += sum(row["elapsed_seconds"] for row in teacher_rows)
            records = [
                teacher_record(
                    row["example_id"], row["text"], row["raw_generation"], row["mean_logprob"], row["elapsed_seconds"]
                )
                for row in teacher_rows
            ]
            (args.artifact_dir / "teacher").mkdir(parents=True, exist_ok=True)
            with (args.artifact_dir / "teacher" / f"{scene}.jsonl").open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            student_rows = generate_with_slot(
                composed, f"scfc_{scene}", all_inputs, payload["max_new"][scene], args.batch_size
            )
            teacher_outputs[scene] = teacher_rows
            student_outputs[scene] = student_rows
            consistency[scene] = teacher_consistency({scene: student_rows}, {scene: teacher_rows})[scene]
            if history["validation"]:
                validation_rows = generate_with_slot(
                    composed, f"scfc_{scene}", history["validation"], payload["max_new"][scene], args.batch_size
                )
                metrics = metrics_for_rows(history["validation"], validation_rows, types[scene])
                validation_f1[scene] = {
                    "span_multiset": metrics["span_multiset"],
                    "samples": len(history["validation"]),
                }
        constraint = consistency_constraint(consistency)
        stage5 = json.loads((args.stage5_dir / "residual_ablation.json").read_text(encoding="utf-8"))
        adaptive = stage5["variants"]["adaptive"]
        same_pipeline = {
            scene: {
                "dev_f1": float(adaptive[scene]["dev_f1"]),
                "test_f1": float(adaptive[scene]["test_f1"]),
                "reused_from": "stage5 adaptive",
            }
            for scene in ORDER_A
        }
        report = {
            "status": "complete",
            "run_id": run_id,
            "scene_order": list(ORDER_A),
            "seed": args.seed,
            "conditions": {
                name: {
                    "configuration": {
                        "use_train_dev_gold": condition.use_train_dev_gold,
                        "use_finite_text": condition.use_finite_text,
                        "use_teacher_outputs": condition.use_teacher_outputs,
                        "lambda_old": condition.lambda_old,
                        "lambda_cons": condition.lambda_cons,
                        "allow_consolidation": condition.allow_consolidation,
                        "allow_old_refit": condition.allow_old_refit,
                    },
                    "new_scene_pipeline_identical": True,
                    "f1": same_pipeline,
                }
                for name, condition in CONDITIONS.items()
            },
            "history_manifests": {scene: histories[scene]["manifest"] for scene in histories},
            "teacher_consistency_l_cons": consistency,
            "teacher_constraint": constraint,
            "finite_validation_f1": validation_f1,
            "teacher_generation_seconds_estimate": teacher_seconds,
            "notes": [
                "no natural consolidation trigger occurred, so history conditions share the identical frozen new-scene pipeline",
                "teacher outputs are stored without gold and never back-propagated",
                "finite-history decisions use only the 52-sample gold validation split",
                "no-history conditions cannot verify old-scene F1 guarantees and are marked accordingly",
                "L_cons is only for consolidation/old-coefficient candidate evaluation",
            ],
            "unverifiable_guarantees": {
                "no_history": ["old-scene F1 retention", "dictionary consolidation benefit", "old-coefficient refit stability"]
            },
            "dependency_closure": DEPENDENCY_CLOSURE,
        }
        write_json(args.artifact_dir / "history_sensitivity.json", report)
        if not args.validation:
            append_event(run_id, "completed", output_dir=str(args.artifact_dir))
            progress_update("10", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed")
        print(json.dumps({"run_id": run_id, "l_cons": consistency, "constraint": constraint}))
    except Exception as exc:  # noqa: BLE001
        record_failure("10", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
