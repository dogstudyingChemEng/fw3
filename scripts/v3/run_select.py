#!/usr/bin/env python3
"""SCFC-Select v3 command surface."""
from __future__ import annotations
import argparse
import json
import sys
import signal
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scfc_select_v3.cli import OUTPUTS
from scfc_select_v3.run import RunConfig, run_stream

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--describe", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--order", default="conll2003,scierc,wnut17,fewnerd")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--temp-adapter", action="append", default=[], metavar="SCENE=PATH")
    parser.add_argument("--policy", choices=["storage_first", "accuracy_first"], default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--signature-cache", type=Path)
    parser.add_argument("--signature-probe-bytes", type=int, default=600_000_000)
    parser.add_argument("--signature-text-batch-size", type=int, default=16)
    parser.add_argument("--signature-direction-batch-size", type=int, default=8)
    parser.add_argument("--signature-backend", choices=["jvp", "legacy_response"], default="jvp")
    parser.add_argument("--signature-validation", type=Path)
    parser.add_argument("--reuse-independent-cache", type=Path, action="append", default=[])
    parser.add_argument("--reuse-dense-cache", type=Path, action="append", default=[],
                        help="import completed dense-update evaluations with exact identity from matching JVP runs")
    parser.add_argument("--prototype-source", type=Path)
    parser.add_argument("--skip-routing", action="store_true", help="debug only; required routing output will remain pending")
    args = parser.parse_args()
    if args.describe is not None:
        args.describe.parent.mkdir(parents=True, exist_ok=True)
        args.describe.write_text(json.dumps({"version": 3, "outputs": OUTPUTS}, indent=2) + "\n", encoding="utf-8")
        return
    if args.artifact_dir is None or not args.temp_adapter:
        parser.error("provide --describe OUTPUT, or --artifact-dir and one --temp-adapter SCENE=PATH")
    adapters = {}
    for item in args.temp_adapter:
        if "=" not in item:
            parser.error(f"invalid --temp-adapter: {item}")
        scene, path = item.split("=", 1)
        adapters[scene] = path
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    summary = run_stream(RunConfig(order=[scene for scene in args.order.split(",") if scene], seed=args.seed,
                                   temp_adapters=adapters, output_root=args.artifact_dir,
                                   device=args.device, deployment_policy=args.policy, batch_size=args.batch_size,
                                   cpu_threads=args.cpu_threads, memory_fraction=args.memory_fraction,
                                   signature_cache_root=args.signature_cache, signature_probe_bytes=args.signature_probe_bytes,
                                   signature_text_batch_size=args.signature_text_batch_size,
                                   signature_direction_batch_size=args.signature_direction_batch_size,
                                   signature_backend=args.signature_backend, signature_validation_path=args.signature_validation,
                                   independent_cache_sources=args.reuse_independent_cache,
                                   dense_cache_sources=args.reuse_dense_cache,
                                   prototype_source=args.prototype_source, evaluate_routing=not args.skip_routing))
    print(json.dumps({"status": summary["status"], "output_root": str(args.artifact_dir)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
