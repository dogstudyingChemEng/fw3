"""Full-calibration JVP preparation smoke; performs no extraction selection.

Warms exact production caches for conll2003/scierc deltas and conll dictionary
atoms. Exercises every layer, four FISTA eta fits, and one B/C residual each,
without retaining twelve dense candidate copies or claiming dev results.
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

from scfc_lora.lora_composition import ComposedLM
from scfc_select_v2.candidates import ETA_GRID
from scfc_select_v2.lora_io import adapter_deltas
from scfc_select_v2.paths import BASE_MODEL, CALIBRATION_PATH
from scfc_select_v3.compute import (
    _residual_delta, block_sparse_residuals, build_group_from_seed,
    joint_low_rank_residuals, materialize_candidate,
)
from scfc_select_v3.fitting import fit_coefficients
from scfc_select_v3.jvp_signatures import JVPSignatureBank


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=.2)
    parser.add_argument("--signature-probe-bytes", type=int, default=600_000_000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--probe-eta", type=float, default=1e-4)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"smoke output must be new and empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    cache = (args.cache_dir or root / "signature_cache").resolve()
    if cache.exists() and any(cache.iterdir()):
        raise FileExistsError(f"production cache warmup requires a fresh cache: {cache}")
    device = torch.device(args.device)
    sources = ("scfc_select_v3/jvp_signatures.py", "scfc_select_v3/compute.py", "scfc_select_v3/fitting.py")
    source_hashes = {Path(name).name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    report = {
        "status": "running", "source_sha256": source_hashes, "device": str(device),
        "memory_fraction": args.memory_fraction, "signature_cache_dir": str(cache),
        "calibration_text_count": 256, "signature_dim": 65536,
        "scope": "preparation smoke only; no extraction, Pareto selection, or scientific accuracy claims",
        "probe_eta": args.probe_eta, "eta_source": "fixed diagnostic value; not selected on dev",
        "checks": {}, "stage_seconds": {},
    }

    def write():
        (root / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")

    def emit(stage, **payload):
        print(json.dumps({"stage": stage, **payload}), flush=True)

    def checked_signatures(scene, deltas, bank):
        values = {}
        for index, (key, delta) in enumerate(sorted(deltas.items())):
            signature = bank.signature_for_delta(key, delta)
            assert signature.shape == (65536,) and torch.isfinite(signature).all()
            values[key] = signature
            emit("delta_signatures", scene=scene, completed_modules=index + 1, total_modules=len(deltas))
        return values

    def validate_materialized(payload, reference):
        assert set(payload) == set(reference)
        for key, tensor in payload.items():
            assert tensor.shape == reference[key].shape and torch.isfinite(tensor).all()
        return {"modules": len(payload), "finite": True,
                "frobenius_norm": sum(float(torch.linalg.vector_norm(value.double()) ** 2) for value in payload.values()) ** .5}

    write()
    started = time.perf_counter()
    composed = None
    cuda_initialized = False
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
            torch.cuda.reset_peak_memory_stats(device)
            cuda_initialized = True
            props = torch.cuda.get_device_properties(device)
            report["device_name"] = props.name
            report["gpu_uuid"] = str(getattr(props, "uuid", "unavailable"))
        composed = ComposedLM.from_pretrained(BASE_MODEL, device=str(device), torch_dtype="bfloat16", local_files_only=True)
        bank = JVPSignatureBank(composed, cache, calibration_path=CALIBRATION_PATH,
                                max_probe_bytes=args.signature_probe_bytes)
        report["provenance"] = bank.provenance()
        assert bank.signature_dim == 65536 and len(bank.texts) == 256
        write()
        adapters = {scene: ROOT / "artifacts/scfc_select_v2/runs/phase2/independent" / scene / "seed13/best_adapter"
                    for scene in ("conll2003", "scierc")}
        stage = time.perf_counter()
        temporary = adapter_deltas(adapters["conll2003"])
        conll_phi = checked_signatures("conll2003", temporary, bank)
        report["stage_seconds"]["conll_delta_signatures"] = time.perf_counter() - stage
        report["checks"]["conll_delta_signatures"] = {"modules": len(conll_phi), "finite": True, "shape": [65536]}
        first = sorted(temporary)[0]
        assert torch.count_nonzero(bank.signature_for_delta(first, torch.zeros_like(temporary[first]))) == 0
        report["checks"]["zero_update"] = True
        del temporary, conll_phi
        gc.collect()
        write()

        stage = time.perf_counter()
        group = build_group_from_seed("candidate_conll2003", "conll2003", adapters["conll2003"], device=device)
        report["stage_seconds"]["dictionary_svd"] = time.perf_counter() - stage
        stage = time.perf_counter()
        for index, (key, module) in enumerate(sorted(group.modules.items())):
            module.signatures = bank.atom_signatures(key, module.u, module.vh)
            assert module.signatures.shape == (module.k, 65536) and torch.isfinite(module.signatures).all()
            emit("atom_signatures", completed_modules=index + 1, total_modules=len(group.modules), atoms=module.k)
        report["stage_seconds"]["conll_atom_signatures"] = time.perf_counter() - stage
        report["checks"]["atom_signatures"] = {"modules": len(group.modules), "finite": True,
                                                  "ranks": {key: module.k for key, module in group.modules.items()}}
        torch.save(group, root / "diagnostic_dictionary.pt")
        write()

        stage = time.perf_counter()
        temporary = adapter_deltas(adapters["scierc"])
        phi = checked_signatures("scierc", temporary, bank)
        report["stage_seconds"]["scierc_delta_signatures"] = time.perf_counter() - stage
        report["checks"]["scierc_delta_signatures"] = {"modules": len(phi), "finite": True, "shape": [65536]}
        write()

        stage = time.perf_counter()
        fits = {}
        for eta in ETA_GRID:
            coefficients = fit_coefficients(group, phi, float(eta))
            assert all(torch.isfinite(value).all() for value in coefficients.values())
            dense = materialize_candidate(group, coefficients, None, device=device)
            fits[str(eta)] = validate_materialized(dense, temporary)
            del dense
        report["stage_seconds"]["four_eta_fista_and_materialization"] = time.perf_counter() - stage
        report["checks"]["four_A_eta_fits"] = fits
        probe_fit = fit_coefficients(group, phi, args.probe_eta)
        base = materialize_candidate(group, probe_fit, None, device=device)
        errors = {key: temporary[key].float() - base[key].float() for key in base}
        del base
        write()

        stage = time.perf_counter()
        residuals = {
            "B_rank1": joint_low_rank_residuals(errors, ranks=(1,), device=device)[1],
            "C_budget001": block_sparse_residuals(errors, budgets=(.01,), device=device)[.01],
        }
        del errors
        report["stage_seconds"]["residual_construction"] = time.perf_counter() - stage
        for name, residual in residuals.items():
            stage = time.perf_counter()
            reduced = {}
            for index, key in enumerate(sorted(group.modules)):
                residual_delta = _residual_delta(residual, key, device)
                signature = bank.signature_for_delta(key, residual_delta)
                assert signature.shape == (65536,) and torch.isfinite(signature).all()
                reduced[key] = phi[key].float() - signature
                del residual_delta
                emit("residual_signatures", residual=name, completed_modules=index + 1, total_modules=len(group.modules))
            refit = fit_coefficients(group, reduced, args.probe_eta)
            dense = materialize_candidate(group, refit, residual, device=device)
            report["checks"][name] = validate_materialized(dense, temporary)
            report["stage_seconds"][name] = time.perf_counter() - stage
            del dense, reduced
            write()
        report["checks"]["candidate_family_spine"] = {"A": "four eta fits", "B": "one rank-1 refit", "C": "one .01 block-budget refit",
                                                         "all_12_candidates_materialized": False}
        report["status"] = "passed"
        for name in sources:
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != source_hashes[Path(name).name]:
                report["status"] = "failed"
                report["source_changed_during_smoke"] = name
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        if cuda_initialized:
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        write()
        if composed is not None:
            composed.model.to("cpu")
        if cuda_initialized:
            torch.cuda.empty_cache()
    emit("finished", status=report["status"], output=str(root / "smoke.json"))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
