#!/usr/bin/env python3
"""Phase 3 v1 single-dictionary coefficient/fixed/adaptive controls (dev only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scfc_select_v2.baselines import run_v1_single_dictionary
from scfc_select_v2.paths import append_run_event


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=["coefficient", "fixed", "adaptive"])
    parser.add_argument("--order", default="A", choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--temp-bank-root", type=Path,
                        default=Path("artifacts/scfc_select_v2/runs/phase2/independent"))
    args = parser.parse_args()
    temp_bank = {
        scene: str(args.temp_bank_root / scene / f"seed{args.seed}" / "best_adapter")
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd")
    }
    for path in temp_bank.values():
        if not Path(path).exists():
            raise FileNotFoundError(path)
    append_run_event("run_started", run_id=args.run_id, phase=3,
                     method=f"v1_{args.variant}", order=args.order, seed=args.seed,
                     output_dir=str(args.artifact_dir))
    summary = run_v1_single_dictionary(
        seed=args.seed, order=args.order, temp_bank=temp_bank,
        variant=args.variant, output_dir=args.artifact_dir, run_id=args.run_id,
    )
    print(json.dumps({"run_id": args.run_id, "status": summary["status"],
                      "dev_f1": {scene: record["dev_f1"] for scene, record in summary["scenes"].items()},
                      "bytes": summary["cost"]["deployment_total_bytes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
