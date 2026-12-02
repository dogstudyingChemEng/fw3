#!/usr/bin/env python3
"""Official Stage-2 independent Prompt-free LoRA runner.

One invocation runs one (scene, seed) independent baseline with the frozen
3-8 epoch / patience-2 protocol, reloads the best checkpoint, evaluates dev
and test, and appends an auditable run record before training starts.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_lora.independent_lora import (
    DATA_VERSION,
    PROMPT_VERSION,
    IndependentConfig,
    run_independent,
)

DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "evaluation_audit": "1.0.0",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--mode", default="independent")
    args = parser.parse_args()

    record = {
        "run_id": args.run_id,
        "method": "independent_lora",
        "scene_order": [args.scene_id],
        "seed": args.seed,
        "data_version": DATA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "algorithm_version": "0A.1",
        "dependency_closure": DEPENDENCY_CLOSURE,
        "new_or_reuse": "new",
        "upstream_run_ids": [],
        "output_dir": str(args.artifact_dir),
        "mode": args.mode,
        "enters_main_table": True,
        "status": "started",
    }
    append_run(record)
    try:
        config = IndependentConfig(seed=args.seed, torch_dtype=args.torch_dtype)
        evaluation = run_independent(
            args.scene_id,
            args.artifact_dir,
            config,
            run_id=args.run_id,
            dependency_closure=DEPENDENCY_CLOSURE,
            limit=args.limit,
            no_test=args.no_test,
            allow_skipped=True,
            audit_dir=args.audit_dir,
        )
        append_event(
            args.run_id,
            "completed",
            output_dir=str(args.artifact_dir),
            dev_f1=evaluation["dev"]["span_multiset"]["f1"],
            test_f1=(evaluation.get("test") or {}).get("span_multiset", {}).get("f1"),
            best_epoch=evaluation["best_epoch_by_raw_score"],
            epochs_run=evaluation["train"]["epochs_run"],
        )
        progress_update(
            "2",
            run_id=args.run_id,
            artifact_dir=str(args.artifact_dir),
            status="in_progress",
            last_scene=args.scene_id,
            last_seed=args.seed,
        )
        print(json.dumps({"run_id": args.run_id, "status": "completed"}, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        record_failure("2", args.run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        append_event(args.run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
