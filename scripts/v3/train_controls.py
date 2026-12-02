#!/usr/bin/env python3
"""Train one fresh control adapter without opening held-out test data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfc_select_v3.controls_train import ALLOWED_SCENES, train_control  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--scene", required=True, choices=ALLOWED_SCENES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=13, choices=[13])
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    args = parser.parse_args()
    result = train_control(manifest_path=args.manifest, scene=args.scene, output=args.output,
                           seed=args.seed, cpu_threads=args.cpu_threads, eval_batch_size=args.eval_batch_size)
    print(json.dumps({key: result[key] for key in ("status", "scene_id", "best_adapter", "best_adapter_bf16")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
