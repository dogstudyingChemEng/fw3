"""Compare full-calibration JVP text batches without changing the JVP source.

The frozen-base BF16 input capture can vary slightly with batch shape. This
benchmark measures execution cost and numerical summaries; it does not claim
bitwise equivalence or supply extraction/accuracy results.
"""
# ruff: noqa: E402 -- standalone repository script
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from scfc_lora.function_signature import projection_entries
from scfc_lora.lora_composition import ComposedLM
from scfc_select_v2.lora_io import adapter_deltas
from scfc_select_v2.paths import BASE_MODEL, CALIBRATION_PATH
from scfc_select_v3.jvp_signatures import JVPSignatureBank


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-batches", default="16,64,128")
    parser.add_argument("--direction-batch", type=int, default=8)
    parser.add_argument("--signature-probe-bytes", type=int, default=1_200_000_000)
    parser.add_argument("--memory-fraction", type=float, default=.45)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"benchmark output must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    text_batches = [int(value) for value in args.text_batches.split(",")]
    if any(value < 1 or value > 256 for value in text_batches):
        raise ValueError("text batches must be in [1,256]")
    sources = [ROOT / "scfc_select_v3/jvp_signatures.py", Path(__file__)]
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    report = {
        "status": "running", "source_sha256": source_hashes, "device": args.device,
        "text_batches": text_batches, "direction_batch_size": args.direction_batch,
        "calibration_text_count": 256, "signature_dim": 65536,
        "signature_cache_used": False, "memory_fraction": args.memory_fraction,
        "signature_probe_bytes": args.signature_probe_bytes,
        "numeric_scope": "fixed local FP32 AD; frozen-base BF16 contexts may differ with text batch shape; no equivalence claim",
        "records": [],
    }

    def write():
        (root / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")

    def emit(stage, **values):
        print(json.dumps({"stage": stage, **values}), flush=True)

    device = torch.device(args.device)
    initialized = False
    composed = None
    started = time.perf_counter()
    write()
    try:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(min(args.threads, 4))
        torch.manual_seed(13)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        if device.type == "cuda":
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
            props = torch.cuda.get_device_properties(device)
            report["device_name"] = props.name
            report["gpu_uuid"] = str(getattr(props, "uuid", "unavailable"))
            report["device_total_bytes"] = props.total_memory
            initialized = True
        composed = ComposedLM.from_pretrained(BASE_MODEL, device=str(device), torch_dtype="bfloat16", local_files_only=True)
        adapter = ROOT / "artifacts/scfc_select_v2/runs/phase2/independent/conll2003/seed13/best_adapter"
        all_deltas = adapter_deltas(adapter)
        module_keys = [next(key for key in sorted(all_deltas) if key.endswith(suffix)) for suffix in ("q_proj", "v_proj")]
        deltas = {key: all_deltas[key] for key in module_keys}
        del all_deltas
        atom_directions = {}
        for key, delta in deltas.items():
            u, singular, vh = torch.linalg.svd(delta.to(device=device, dtype=torch.float32), full_matrices=False)
            keep = min(8, int((singular > 1e-8).sum().item()))
            if keep != 8:
                raise ValueError(f"expected 8 seed atoms for {key}, got {keep}")
            u = u[:, :keep].to(device="cpu", dtype=torch.bfloat16).float()
            vh = vh[:keep].to(device="cpu", dtype=torch.bfloat16).float()
            atom_directions[key] = torch.einsum("ok,ki->koi", u, vh).contiguous()
            del u, singular, vh
        if initialized:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        report["module_keys"] = module_keys
        write()
        for text_batch in text_batches:
            bank = None
            record = {"text_batch_size": text_batch, "status": "running", "modules": {}}
            config_started = time.perf_counter()
            try:
                if initialized:
                    torch.cuda.reset_peak_memory_stats(device)
                stage = time.perf_counter()
                bank = JVPSignatureBank(composed, root / f"unused_cache_batch{text_batch}",
                                        calibration_path=CALIBRATION_PATH, text_batch_size=text_batch,
                                        direction_batch_size=args.direction_batch,
                                        max_probe_bytes=args.signature_probe_bytes)
                record["bank_initialization_seconds"] = time.perf_counter() - stage
                record["provenance"] = bank.provenance()
                assert len(bank.texts) == 256 and bank.signature_dim == 65536
                stage = time.perf_counter()
                bank._capture_contexts()
                if initialized:
                    torch.cuda.synchronize(device)
                record["frozen_context_capture_seconds"] = time.perf_counter() - stage
                # Separate common Python sparse-projection construction from
                # GPU JVP execution so a CPU hotspot cannot masquerade as an
                # inefficient GPU batch. Both q/v share layer-0 projections.
                stage = time.perf_counter()
                layer_id = int(module_keys[0].split("layers.", 1)[1].split(".")[0])
                input_dim = 4 * composed.modules[module_keys[0]].in_features
                for text_id in range(256):
                    bank._entries[(layer_id, input_dim, text_id)] = projection_entries(input_dim, layer_id, text_id, bank.config)
                record["projection_entry_construction_seconds"] = time.perf_counter() - stage
                emit("common_preparation_complete", text_batch_size=text_batch,
                     capture_seconds=record["frozen_context_capture_seconds"],
                     projection_seconds=record["projection_entry_construction_seconds"])
                for key in module_keys:
                    values = {}
                    for name, directions in (("delta", deltas[key]), ("atoms8", atom_directions[key])):
                        stage = time.perf_counter()
                        signature = bank.signatures_for_deltas(key, directions, use_cache=False)
                        if initialized:
                            torch.cuda.synchronize(device)
                        elapsed = time.perf_counter() - stage
                        expected = 1 if directions.ndim == 2 else directions.shape[0]
                        assert signature.shape == (expected, 65536) and torch.isfinite(signature).all()
                        values[name] = {
                            "elapsed_seconds": elapsed, "directions": expected,
                            "calibration_texts_per_second": 256 * expected / elapsed,
                            "shape": list(signature.shape),
                            "norms": torch.linalg.vector_norm(signature.double(), dim=1).tolist(),
                            "finite": True,
                        }
                        del signature
                        emit("signature_complete", text_batch_size=text_batch, module=key, kind=name, **values[name])
                    zero = bank.signatures_for_deltas(key, torch.zeros_like(deltas[key]), use_cache=False)
                    values["zero_update"] = bool(torch.count_nonzero(zero) == 0)
                    del zero
                    record["modules"][key] = values
                record["status"] = "passed"
            except torch.OutOfMemoryError as error:
                record["status"] = "oom"
                record["error"] = str(error)
            finally:
                record["elapsed_seconds"] = time.perf_counter() - config_started
                if initialized:
                    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                report["records"].append(record)
                write()
                del bank
                gc.collect()
                if initialized:
                    torch.cuda.empty_cache()
            emit("configuration_complete", text_batch_size=text_batch, status=record["status"], elapsed_seconds=record["elapsed_seconds"])
        report["status"] = "complete"
        for path in sources:
            if hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[path.name]:
                report["status"] = "failed"
                report["source_changed_during_benchmark"] = str(path)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        write()
        if composed is not None:
            composed.model.to("cpu")
        if initialized:
            torch.cuda.empty_cache()
    emit("finished", status=report["status"], output=str(root / "benchmark.json"))


if __name__ == "__main__":
    main()
