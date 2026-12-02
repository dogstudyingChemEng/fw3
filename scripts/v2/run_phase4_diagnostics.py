#!/usr/bin/env python3
"""Phase 4 residual diagnostics (seed 13, Order A by default; dev only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scfc_select_v2.diagnostics import run_diagnostics
from scfc_select_v2.paths import append_run_event


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--order", default="A", choices=["A", "B"])
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scenes", default=None, help="comma separated subset for parallel diagnostics")
    parser.add_argument("--temp-bank-root", type=Path,
                        default=Path("artifacts/scfc_select_v2/runs/phase2/independent"))
    args = parser.parse_args()
    temp_bank = {
        scene: str(args.temp_bank_root / scene / f"seed{args.seed}" / "best_adapter")
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd")
    }
    for scene, path in temp_bank.items():
        if not Path(path).exists():
            raise FileNotFoundError(path)
    append_run_event("run_started", run_id=args.run_id, phase=4, seed=args.seed,
                     order=args.order, output_dir=str(args.artifact_dir))
    subset = [item.strip() for item in args.scenes.split(",")] if args.scenes else None
    summary = run_diagnostics(
        seed=args.seed, order=args.order, temp_bank=temp_bank,
        output_dir=args.artifact_dir, run_id=args.run_id, scenes_subset=subset,
    )
    print(json.dumps({"run_id": args.run_id, "status": summary["status"],
                      "greedy_missed": {scene: record["greedy_missed_joint_solution"]
                                        for scene, record in summary["scenes"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
