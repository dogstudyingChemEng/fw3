#!/usr/bin/env python3
"""Summarize completed, globally frozen control holdout evaluations on CPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from scfc_select_v3.controls_report import report_controls

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = report_controls(args.campaign, args.output)
    print(json.dumps({"status": report["status"], "output": str(Path(args.output).resolve()),
                      "freeze_manifest_sha256": report["freeze_manifest_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
