"""Bounded real-model validation of exact local-attention JVP signatures.

Uses a labeled calibration prefix, never a production-sized signature cache.
Finite differences serve only as an independent derivative check.
"""
# ruff: noqa: E402 -- repository imports follow the standalone-script path bootstrap
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from scfc_lora.function_signature import sparse_project
from scfc_lora.lora_composition import ComposedLM
from scfc_select_v2.paths import BASE_MODEL, CALIBRATION_PATH
from scfc_select_v3.jvp_signatures import JVPSignatureBank


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a.double() - b.double()) / torch.linalg.vector_norm(b.double()).clamp_min(1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-path", default=BASE_MODEL)
    parser.add_argument("--base-dtype", default="bfloat16")
    parser.add_argument("--local-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--calibration-limit", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, default=.2)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.calibration_limit <= 16:
        parser.error("validation calibration limit must be between 1 and 16")
    if not 0 < args.memory_fraction <= 1:
        parser.error("memory fraction must be in (0,1]")
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"validation output must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    source = ROOT / "scfc_select_v3/jvp_signatures.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    device = torch.device(args.device)
    local_dtype = getattr(torch, args.local_dtype)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(args.threads, 4))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(13)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
        torch.cuda.reset_peak_memory_stats(device)
    report = {
        "status": "running", "source_sha256": {"jvp_signatures.py": source_hash},
        "validation_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": str(device), "local_dtype": args.local_dtype, "base_dtype": args.base_dtype,
        "model_path": args.model_path, "calibration_limit": args.calibration_limit,
        "production_calibration_texts": 256, "production_signature_dim": 65536,
        "memory_fraction": args.memory_fraction, "checks": {},
        "finite_difference_role": "independent check only; all signatures computed by exact automatic differentiation JVP",
        "response_scope": "per_module_local_attention_before_residual_with_frozen_base_inputs",
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        report["device_name"] = props.name
        report["gpu_uuid"] = str(getattr(props, "uuid", "unavailable"))
    _write(root / "validation.json", report)
    started = time.perf_counter()
    composed = None
    try:
        composed = ComposedLM.from_pretrained(args.model_path, device=args.device,
                                             torch_dtype=args.base_dtype, local_files_only=True)
        bank = JVPSignatureBank(composed, root / "signature_cache", calibration_path=CALIBRATION_PATH,
                                calibration_limit=args.calibration_limit, text_batch_size=args.calibration_limit,
                                direction_batch_size=4, linearization_dtype=local_dtype,
                                max_probe_bytes=100_000_000)
        report["provenance"] = bank.provenance()
        report["validation_signature_dim"] = bank.signature_dim
        modules = [next(key for key in sorted(composed.modules) if key.endswith(suffix))
                   for suffix in ("q_proj", "v_proj")]
        generator = torch.Generator().manual_seed(20261112)
        for key in modules:
            module_started = time.perf_counter()
            module = composed.modules[key]
            shape = (module.out_features, module.in_features)
            u = torch.randn(shape, generator=generator, dtype=local_dtype) * (.1 / math.sqrt(shape[1]))
            v = torch.randn(shape, generator=generator, dtype=local_dtype) * (.1 / math.sqrt(shape[1]))
            values = bank.signatures_for_deltas(key, torch.stack([torch.zeros_like(u), u, v, u + v, -.7 * u]), use_cache=False)
            layer_id = int(key.split("layers.", 1)[1].split(".")[0])
            finite_errors = []
            reference = values[1, :bank.config.output_dim]
            for epsilon in (.1, .03, .01, .003):
                plus = bank.response_for_delta(key, u, scale=epsilon)
                minus = bank.response_for_delta(key, u, scale=-epsilon)
                projected = torch.from_numpy(sparse_project((plus - minus) / (2 * epsilon), layer_id, 0, bank.config))
                finite_errors.append({"epsilon": epsilon, "relative_error": _relative(projected, reference)})
            separately_cached = bank.signature_for_delta(key, u)
            cached = bank.cached_signature_for_delta(key, u)
            linearity = _relative(values[3], values[1] + values[2])
            scaling = _relative(values[4], -.7 * values[1])
            finite_tolerance = 5e-3 if local_dtype == torch.float32 else 1e-5
            checks = {
                "zero_update": bool(torch.count_nonzero(values[0]) == 0),
                "nonzero_direction_response": bool(torch.linalg.vector_norm(values[1]) > 1e-12),
                "linearity": linearity < 5e-5, "linearity_relative_error": linearity,
                "signed_scaling": scaling < 5e-5, "signed_scaling_relative_error": scaling,
                "finite_difference": min(row["relative_error"] for row in finite_errors) < finite_tolerance,
                "finite_difference_relative_tolerance": finite_tolerance, "finite_difference_errors": finite_errors,
                "cache_roundtrip": cached is not None and torch.equal(cached, separately_cached),
                "single_vs_batched_jvp": _relative(separately_cached, values[1]) < 5e-5,
                "signature_dim": values.shape[1], "elapsed_seconds": time.perf_counter() - module_started,
            }
            checks["passed"] = all(checks[name] for name in ("zero_update", "nonzero_direction_response", "linearity",
                                                             "signed_scaling", "finite_difference", "cache_roundtrip", "single_vs_batched_jvp"))
            report["checks"][key] = checks
            _write(root / "validation.json", report)
            print(json.dumps({"module": key, **checks}), flush=True)
        report["status"] = "passed" if all(row["passed"] for row in report["checks"].values()) else "failed"
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            report["status"] = "failed"
            report["source_changed_during_validation"] = True
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        if device.type == "cuda":
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        _write(root / "validation.json", report)
        if composed is not None:
            composed.model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(json.dumps({"status": report["status"], "output": str(root / "validation.json")}), flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
