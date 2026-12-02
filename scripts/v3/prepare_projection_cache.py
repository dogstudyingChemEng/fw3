"""Precompute the unchanged integer sparse projections using CPU workers only."""
# ruff: noqa: E402 -- standalone repository script
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scfc_lora.function_signature import SignatureConfig
from scfc_select_v3.projection_cache import prepare_projection_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New empty output directory")
    parser.add_argument("--model-config", type=Path,
                        help="Local model config.json or directory; no model weights are loaded")
    dimensions = parser.add_mutually_exclusive_group()
    dimensions.add_argument("--hidden-size", type=int, help="Attention hidden size; input dimension is 4 times this")
    dimensions.add_argument("--input-dim", type=int, help="Explicit flattened response dimension")
    parser.add_argument("--layers", "--layer-count", type=int, dest="layer_count",
                        help="Number of attention layers, numbered from zero")
    parser.add_argument("--text-count", type=int, default=256, choices=[256],
                        help="All 256 fixed calibration IDs are required")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dim", type=int, default=256)
    parser.add_argument("--density-denominator", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    model_config = {}
    if args.model_config is not None:
        path = args.model_config
        path = path / "config.json" if path.is_dir() else path
        model_config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(model_config, dict):
            parser.error("--model-config must contain a JSON object")
    model_hidden = model_config.get("hidden_size")
    hidden = args.hidden_size if args.hidden_size is not None else model_hidden
    input_dim = args.input_dim if args.input_dim is not None else (4 * hidden if hidden is not None else None)
    layers = args.layer_count if args.layer_count is not None else model_config.get("num_hidden_layers")
    if type(input_dim) is not int or input_dim <= 0 or type(layers) is not int or layers <= 0:
        parser.error("provide --model-config, or positive --hidden-size/--input-dim and --layers")
    if model_hidden is not None and input_dim != 4 * model_hidden:
        parser.error("explicit dimensions disagree with the local model config")
    if "num_hidden_layers" in model_config and layers != model_config["num_hidden_layers"]:
        parser.error("--layers disagrees with the local model config")
    config = SignatureConfig(output_dim=args.output_dim, density_denominator=args.density_denominator,
                             seed=args.seed)
    started = time.perf_counter()
    manifest = prepare_projection_cache(args.output, input_dim=input_dim, layer_ids=range(layers),
                                         text_count=args.text_count, config=config, workers=args.workers)
    print(json.dumps({"status": manifest["status"], "root": str(args.output.resolve()),
                      "layers": layers, "input_dim": input_dim, "text_count": args.text_count,
                      "entry_count": layers * args.text_count, "workers": args.workers,
                      "total_array_bytes": manifest["total_array_bytes"],
                      "elapsed_seconds": time.perf_counter() - started,
                      "source_sha256": manifest["source"]["sha256"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
