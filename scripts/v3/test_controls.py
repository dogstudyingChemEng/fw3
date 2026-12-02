#!/usr/bin/env python3
"""Freeze all dev controls on CPU, or test one globally frozen target on GPU0/1/2."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("freeze", "test"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scene", choices=("conll2003", "scierc", "wnut17", "fewnerd"))
    args = parser.parse_args()
    if args.stage == "test" and args.scene is None:
        parser.error("--scene is required for --stage test")
    if args.stage == "freeze" and args.scene is not None:
        parser.error("freeze is global; omit --scene")
    if args.stage == "freeze":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scfc_select_v3.controls_test import freeze_controls, test_controls

    result = (freeze_controls(args.campaign, args.output) if args.stage == "freeze"
              else test_controls(args.campaign, args.output, args.scene))
    print(json.dumps({"status": result["status"], "output": str(args.output), "target_scene": args.scene}))


if __name__ == "__main__":
    main()
