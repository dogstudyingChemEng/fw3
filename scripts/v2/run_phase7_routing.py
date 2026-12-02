#!/usr/bin/env python3
"""Phase 7 Oracle / Top-1 / Top-2 rerank routing on a frozen v2 state (dev only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scfc_select_v2.paths import append_run_event
from scfc_select_v2.routing import run_routing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    append_run_event("run_started", run_id=args.run_id, phase=7, method="routing",
                     state_dir=str(args.state_dir), output_dir=str(args.artifact_dir))
    summary = run_routing(state_dir=args.state_dir, output_dir=args.artifact_dir, run_id=args.run_id)
    print(json.dumps({
        "run_id": args.run_id,
        "oracle_macro": summary["oracle"]["macro_span_f1"],
        "top1_macro": summary["top1"]["macro_span_f1"],
        "selected_policy": summary["selected_policy"],
        "routing_accuracy": summary["routing_accuracy"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
