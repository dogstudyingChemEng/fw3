#!/usr/bin/env python3
"""Phase 3 Sequential Shared / D002 streaming baselines (dev only)."""

from __future__ import annotations

import argparse
import json

from scfc_select_v2.paths import append_run_event
from scfc_select_v2.shared_train import run_shared_stream


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["sequential_shared", "d002"])
    parser.add_argument("--order", default="A", choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--micro-batch", type=int, default=8)
    args = parser.parse_args()
    append_run_event("run_started", run_id=args.run_id, phase=3, method=args.method,
                     order=args.order, seed=args.seed, output_dir=args.artifact_dir)
    summary = run_shared_stream(
        method=args.method, seed=args.seed, order=args.order,
        output_dir=args.artifact_dir, run_id=args.run_id,
        micro_batch_size=args.micro_batch,
    )
    print(json.dumps({
        "run_id": args.run_id,
        "status": summary["status"],
        "final_dev_macro": summary["final_dev"]["macro_span_f1"],
        "final_dev_micro": summary["final_dev"]["micro_span"]["f1"],
        "method_bytes": summary["cost"]["method_bytes"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
