#!/usr/bin/env python3
"""Build a new train-only router; never reuse historical prototypes or predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scfc_select_v3.controls_train import guard_single_gpu  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    gpu = guard_single_gpu()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    import torch
    from scfc_select_v3.controls_data import activate_control_splits
    from scfc_select_v3.gpu_evaluate import GPUEvaluator
    from scfc_select_v3.route_eval import prepare_routing_assets

    torch.set_num_threads(8)
    torch.manual_seed(13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest = activate_control_splits(args.manifest)
    expected = manifest["calibration_sha256"]
    actual = hashlib.sha256(Path(manifest["calibration_path"]).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("train-only calibration changed")
    started = time.monotonic()
    print(json.dumps({"event": "train_only_router_start", "gpu": gpu}), flush=True)
    evaluator = GPUEvaluator(args.output / "evaluator", device="cuda:0", dtype="bfloat16",
                             batch_size=args.batch_size, allow_test=False)
    try:
        assets = prepare_routing_assets(evaluator, sorted(manifest["scenes"]), args.output,
                                        embedding_batch_size=args.batch_size)
    finally:
        evaluator.close()
    result = {"status": "complete_train_only_assets", "gpu": gpu,
              "manifest": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "calibration_sha256": expected, "test_read": False,
              "router_provenance": assets["provenance"],
              "elapsed_seconds": time.monotonic() - started,
              "files": {p.name: {"bytes": p.stat().st_size,
                                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in (args.output / "router.pt", args.output / "schema_registry.json",
                                  args.output / "router_provenance.json")}}
    (args.output / "assets_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "elapsed_seconds": result["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
