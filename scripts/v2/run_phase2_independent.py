#!/usr/bin/env python3
"""Phase 2: no-skip independent Prompt-free LoRA runs (dev only)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from scfc_lora.independent_lora import IndependentConfig
from scfc_select_v2.audit import audit_independent_run
from scfc_select_v2.paths import SCENES, append_run_event
from scfc_select_v2.registry import lock_modules
from scfc_select_v2.train import run_independent


DEPENDENCY = {
    "span_data": "1.0.0",
    "span_prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "v2_train": "1.0.0",
    "v2_lora_io": "1.0.0",
    "v2_audit": "1.0.0",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", required=True, choices=sorted(SCENES))
    parser.add_argument("--seed", type=int, required=True, choices=[13, 42, 123])
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse-adapter", type=Path, default=None)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Phase-1 smoke only; never for formal runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    lock_modules(
        ["v2_paths", "v2_lora_io", "v2_train", "v2_audit"],
        tests="tests/test_select_v2_synthetic.py + GPU signature test",
        dependency_closure=DEPENDENCY,
    )
    config = IndependentConfig(
        seed=args.seed,
        max_length=int(SCENES[args.scene_id]["max_length"]),
        model_name="/home/kanghouyu/models/Llama-3.2-1B",
        local_files_only=True,
    )
    if args.smoke or args.limit is not None:
        config = replace(config, min_epochs=1, max_epochs=1)
        if args.limit is None:
            parser.error("--smoke requires --limit")
    append_run_event("run_started", run_id=args.run_id, phase=2, scene=args.scene_id,
                     seed=args.seed, output_dir=str(args.artifact_dir))
    evaluation = run_independent(
        args.scene_id,
        args.artifact_dir,
        config,
        run_id=args.run_id,
        dependency_closure=DEPENDENCY,
        reuse_adapter=args.reuse_adapter,
        no_test=True,
        limit=args.limit,
    )
    audit = audit_independent_run(args.artifact_dir, args.audit_dir, allow_test=False)
    append_run_event(
        "run_finished",
        run_id=args.run_id,
        phase=2,
        scene=args.scene_id,
        seed=args.seed,
        status=evaluation["status"],
        audit_status=audit["status"],
        dev_f1=float(evaluation["dev"]["span_multiset"]["f1"]),
        output_dir=str(args.artifact_dir),
    )
    print(json.dumps({
        "run_id": args.run_id,
        "scene": args.scene_id,
        "seed": args.seed,
        "status": evaluation["status"],
        "dev_f1": evaluation["dev"]["span_multiset"]["f1"],
        "audit": audit["status"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
