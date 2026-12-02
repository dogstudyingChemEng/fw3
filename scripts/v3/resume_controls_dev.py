#!/usr/bin/env python3
"""Re-run the fixed dev grid with validated complete-cache reuse in a new run."""
from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scfc_select_v3.controls_dev import DevControlConfig
from scfc_select_v3.controls_resume import run_resume_dev_controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-from", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--signature-cache", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--signature-text-batch-size", type=int, default=32)
    parser.add_argument("--signature-direction-batch-size", type=int, default=8)
    parser.add_argument("--signature-probe-bytes", type=int, default=600_000_000)
    args = parser.parse_args()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    config = DevControlConfig(manifest=args.manifest, adapters_json=args.adapters, assets_dir=args.assets,
        signature_cache=args.signature_cache, target_scene=args.scene, output_dir=args.output,
        batch_size=args.batch_size, cpu_threads=args.cpu_threads, device=args.device, seed=args.seed,
        signature_text_batch_size=args.signature_text_batch_size,
        signature_direction_batch_size=args.signature_direction_batch_size,
        signature_probe_bytes=args.signature_probe_bytes)
    result = run_resume_dev_controls(config, args.reuse_from)
    print(json.dumps({"status": result["status"], "candidate_count": result["candidate_count"],
                      "output": str(args.output), "reuse_from": str(args.reuse_from)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
