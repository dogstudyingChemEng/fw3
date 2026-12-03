"""Call the author's DARE/TA code on FP32 effective LoRA updates.

MergeLM is an external checkout, not vendored code. Zero-reference parameter
carriers avoid rounding a small update through ``(base + delta) - base``. The
author's complete mask-merging entry point operates on every carrier parameter
in one call. Its native CPU Bernoulli draws are replayed only for an independent
numerical witness; no upstream function or random generator is replaced.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
from types import ModuleType
from typing import Any

import torch
from torch import nn


OFFICIAL_COMMIT = "6d49ad96fd69c92013654b837041b868aa806564"
DEFAULT_UPSTREAM = Path("/tmp/fw3-official-MergeLM-20261203")
_SOURCE_FILES = {
    "utils.utils": "utils/utils.py",
    "model_merging_methods.task_vector": "model_merging_methods/task_vector.py",
    "model_merging_methods.mask_weights_utils": "model_merging_methods/mask_weights_utils.py",
    "model_merging_methods.merging_methods": "model_merging_methods/merging_methods.py",
}
_IMPORT_ROOTS = ("utils", "model_merging_methods")
_LOCK = threading.RLock()
_RELATIVE_TOLERANCE = 1e-6


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args], check=False, capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"Cannot verify official checkout: {result.stderr.decode().strip()}")
    return result.stdout


def _checkout_identity(path: str | Path, expected_commit: str) -> dict[str, Any]:
    root = Path(path).expanduser().resolve(strict=True)
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError("expected_commit must be a complete lowercase 40-character commit hash")
    git_root = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if git_root != root:
        raise ValueError("Official source path must be the checkout root")
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    if commit != expected_commit:
        raise ValueError(f"Official commit mismatch: expected {expected_commit}, found {commit}")
    if _git(root, "status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("Official checkout must have a clean worktree and index")
    hashes = {}
    for relative in _SOURCE_FILES.values():
        source = root / relative
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Official source must be a regular file inside the checkout: {relative}")
        content = source.read_bytes()
        if content != _git(root, "show", f"{expected_commit}:{relative}"):
            raise ValueError(f"Official source differs from pinned commit: {relative}")
        hashes[relative] = _sha256(content)
    return {
        "path": str(root), "commit": commit, "expected_commit": expected_commit,
        "git_clean": True, "file_sha256": hashes,
    }


def _is_upstream_namespace(name: str) -> bool:
    return any(name == root or name.startswith(root + ".") for root in _IMPORT_ROOTS)


def _load_official(path: str | Path, expected_commit: str):
    """Import into temporary trusted namespaces, restoring unrelated modules.

The author uses generic absolute imports such as ``utils.utils``. Existing
modules with those names must never be mistaken for the verified checkout.
Loaded classes retain their own module globals after the aliases are restored.
The lock serializes this temporary namespace change and this module's CPU RNG
usage; callers should not concurrently use the global CPU RNG in other threads.
"""
    identity = _checkout_identity(path, expected_commit)
    root = Path(identity["path"])
    previous = {name: module for name, module in sys.modules.copy().items()
                if _is_upstream_namespace(name)}
    for name in previous:
        del sys.modules[name]
    try:
        for package_name in _IMPORT_ROOTS:
            package = ModuleType(package_name)
            package.__path__ = [str(root / package_name)]
            package.__package__ = package_name
            sys.modules[package_name] = package
        importlib.invalidate_caches()
        modules = {name: importlib.import_module(name) for name in _SOURCE_FILES}
        imported_paths = {}
        for name, module in modules.items():
            expected = root / _SOURCE_FILES[name]
            if Path(module.__file__).resolve() != expected:
                raise RuntimeError(f"Official import resolved outside verified source: {name}")
            imported_paths[name] = str(expected)
        method = modules["model_merging_methods.merging_methods"].MergingMethod
        mask_function = modules["model_merging_methods.mask_weights_utils"].mask_input_with_mask_rate
        task_vector = modules["model_merging_methods.task_vector"].TaskVector
        for function, relative in (
            (method.merging_models, _SOURCE_FILES["model_merging_methods.merging_methods"]),
            (method.task_arithmetic, _SOURCE_FILES["model_merging_methods.merging_methods"]),
            (mask_function, _SOURCE_FILES["model_merging_methods.mask_weights_utils"]),
            (task_vector.__init__, _SOURCE_FILES["model_merging_methods.task_vector"]),
        ):
            if Path(function.__code__.co_filename).resolve() != root / relative:
                raise RuntimeError("Official callable does not originate in verified source")
        if any(_sha256((root / relative).read_bytes()) != digest
               for relative, digest in identity["file_sha256"].items()):
            raise RuntimeError("Official source changed while it was being imported")
        identity["imported_module_paths"] = imported_paths
        identity["entrypoint"] = "model_merging_methods.merging_methods.MergingMethod.merging_models"
        return method, identity
    finally:
        for name in list(sys.modules):
            if _is_upstream_namespace(name):
                del sys.modules[name]
        sys.modules.update(previous)


def load_official(
    path: str | Path, expected_commit: str = OFFICIAL_COMMIT,
) -> dict[str, Any]:
    """Validate the pinned clean checkout and return its JSON-compatible identity."""
    with _LOCK:
        _, identity = _load_official(path, expected_commit)
        return identity


class _ParameterCarrier(nn.Module):
    def __init__(self, tensors: dict[str, torch.Tensor], names: list[str], *, zero: bool = False):
        super().__init__()
        for index, name in enumerate(names):
            value = torch.zeros_like(tensors[name]) if zero else tensors[name].detach().clone()
            self.register_parameter(
                f"matrix_{index:03d}", nn.Parameter(value.contiguous(), requires_grad=False),
            )


def _validate_deltas(deltas: list[dict[str, torch.Tensor]]) -> list[str]:
    if not isinstance(deltas, list) or len(deltas) < 2:
        raise ValueError("Official Task Arithmetic requires at least two source dictionaries")
    if any(not isinstance(source, dict) or not source for source in deltas):
        raise ValueError("Sources must be nonempty module dictionaries")
    if any(not isinstance(name, str) or not name for name in deltas[0]):
        raise ValueError("Module names must be nonempty strings")
    names = sorted(deltas[0])
    for source in deltas:
        if set(source) != set(names):
            raise ValueError("All sources must have exactly the same modules")
        for name in names:
            value = source[name]
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or value.dtype != torch.float32 or value.ndim != 2
                    or not value.numel() or not torch.isfinite(value).all()):
                raise ValueError("Effective deltas must be nonempty finite CPU FP32 matrices")
            if value.shape != deltas[0][name].shape:
                raise ValueError(f"Source shapes differ for {name}")
    return names


def _matrix_error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    if actual.shape != reference.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise RuntimeError("Numerical witness requires equally shaped finite outputs")
    difference = actual.double() - reference.double()
    numerator = float(torch.linalg.vector_norm(difference))
    denominator = float(torch.linalg.vector_norm(reference.double()))
    return {
        "max_absolute": float(difference.abs().max()),
        "relative_frobenius": numerator / max(denominator, 1e-30),
        "reference_frobenius": denominator,
        "exact_equal": bool(torch.equal(actual, reference)),
    }


def _comparison(errors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    maximum = max(row["relative_frobenius"] for row in errors.values())
    return {
        "passed": maximum <= _RELATIVE_TOLERANCE,
        "max_absolute": max(row["max_absolute"] for row in errors.values()),
        "max_relative_frobenius": maximum,
        "tolerance_relative": _RELATIVE_TOLERANCE,
        "per_module": errors,
    }


def _rng_hash(state: torch.Tensor) -> str:
    return _sha256(state.numpy().tobytes())


@torch.no_grad()
def merge_deltas(
    deltas: list[dict[str, torch.Tensor]], p: float, lambda_mean: float = 1.0,
    mask_seed: int = 0, upstream_path: str | Path = DEFAULT_UPSTREAM,
    expected_commit: str = OFFICIAL_COMMIT,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return official DARE-TA updates and their provenance/numerical witness.

Input source order is preserved; module names are sorted. ``lambda_mean`` is
converted to the author's sum coefficient by dividing by the source count.
CPU RNG state and input tensors are preserved. This is native official masking
on the registered adapted-parameter inventory, not a bitwise reproduction of
the full-model launcher, which also draws masks for unchanged parameters.
"""
    names = _validate_deltas(deltas)
    if isinstance(p, bool) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("p must be finite and in [0, 1)")
    if isinstance(lambda_mean, bool) or not math.isfinite(lambda_mean) or lambda_mean <= 0:
        raise ValueError("lambda_mean must be finite and positive")
    if isinstance(mask_seed, bool) or not isinstance(mask_seed, int) or not 0 <= mask_seed < 2**63:
        raise ValueError("mask_seed must be an integer in [0, 2**63)")
    p, lambda_mean = float(p), float(lambda_mean)
    coefficient = lambda_mean / len(deltas)
    parameter_map = {f"matrix_{index:03d}": name for index, name in enumerate(names)}
    with _LOCK, torch.random.fork_rng(devices=[]):
        method_class, identity = _load_official(upstream_path, expected_commit)
        zero = _ParameterCarrier(deltas[0], names, zero=True)
        carriers = [_ParameterCarrier(source, names) for source in deltas]
        # Seed only the CPU generator: this bridge never initializes or uses CUDA.
        torch.random.default_generator.manual_seed(mask_seed)
        initial_rng = torch.random.get_rng_state().clone()
        official = method_class("mask_merging").merging_models(
            merged_model=zero, models_to_merge=carriers, exclude_param_names_regex=[],
            scaling_coefficient=coefficient, weight_format="delta_weight",
            weight_mask_rates=[p] * len(deltas), use_weight_rescale=True,
            mask_strategy="random", mask_apply_method="task_arithmetic",
            models_use_deepcopy=False,
        )
        native_end_rng = torch.random.get_rng_state().clone()
        if set(official) != set(parameter_map):
            raise RuntimeError("Official result does not cover the registered parameter inventory")
        outputs = {name: official[parameter].detach().clone().contiguous()
                   for parameter, name in parameter_map.items()}
        del official

        # Replay exactly the native source-major, sorted-module draw schedule.
        # Division occurs before masking in this independent reference, unlike
        # upstream's multiply-then-divide implementation. No masks are retained.
        torch.random.set_rng_state(initial_rng)
        reference: dict[str, torch.Tensor] = {}
        source_errors, source_counts = [], []
        total = dropped = 0
        for source_index, (source, carrier) in enumerate(zip(deltas, carriers)):
            counts, errors = {}, {}
            parameters = dict(carrier.named_parameters())
            for parameter, name in parameter_map.items():
                value = source[name]
                mask = torch.bernoulli(torch.full_like(value, p))
                count = int(mask.sum().item())
                counts[name] = {"total": value.numel(), "dropped": count,
                                "kept": value.numel() - count}
                total += value.numel()
                dropped += count
                masked = value / (1.0 - p)
                masked[mask.bool()] = 0.0
                errors[name] = _matrix_error(parameters[parameter], masked)
                reference[name] = masked if source_index == 0 else reference[name] + masked
            source_counts.append({"source_index": source_index, "per_module": counts})
            source_errors.append(_comparison(errors))
        replay_end_rng = torch.random.get_rng_state().clone()
        del carriers
        rng_matches = bool(torch.equal(native_end_rng, replay_end_rng))
        same_mask = _comparison({name: _matrix_error(outputs[name], reference[name] * coefficient)
                                 for name in names})
        same_mask["per_source_max_absolute"] = [row["max_absolute"] for row in source_errors]
        same_mask["per_source_max_relative_frobenius"] = [row["max_relative_frobenius"]
                                                           for row in source_errors]
        same_mask["source_masking_passed"] = all(row["passed"] for row in source_errors)
        same_mask["reference_order"] = "divide_then_index_mask_then_source_order_sum_then_coefficient"
        del reference

        p0_witness = None
        if p == 0.0:
            ta = method_class("task_arithmetic").merging_models(
                merged_model=zero,
                models_to_merge=[_ParameterCarrier(source, names) for source in deltas],
                exclude_param_names_regex=[], scaling_coefficient=coefficient,
            )
            p0_witness = _comparison({name: _matrix_error(outputs[name], ta[parameter])
                                      for parameter, name in parameter_map.items()})
        if (not rng_matches or not same_mask["passed"] or not same_mask["source_masking_passed"]
                or (p0_witness is not None and not p0_witness["passed"])):
            raise RuntimeError("Official DARE numerical witness failed")

    audit = {
        "schema_version": 1, "status": "passed", "upstream": identity,
        "method": "official_dare_task_arithmetic", "source_count": len(deltas),
        "module_count": len(names), "module_order": names,
        "carrier_parameter_map": parameter_map, "zero_reference": True,
        "device": "cpu", "dtype": "torch.float32", "p": p, "drop_rate": p,
        "lambda_mean": lambda_mean, "scaling_coefficient": coefficient,
        "lambda_convention": "lambda_mean_times_mean_equals_official_coefficient_times_sum",
        "mask_seed": mask_seed, "mask_generator": "native_official_torch_bernoulli_cpu",
        "rng_schedule": "source_major_then_sorted_module",
        "rng_scope": "adapted_parameters_only_not_full_model_launcher_bitwise_reproduction",
        "official_calls": {"mask_merging": 1, "task_arithmetic_p0_witness": int(p == 0.0)},
        "same_mask_reference": same_mask, "p0_task_arithmetic": p0_witness,
        "mask_counts": {"total": total, "dropped": dropped,
                        "observed_drop_rate": dropped / total, "per_source": source_counts},
        "native_rng_initial_sha256": _rng_hash(initial_rng),
        "native_rng_after_sha256": _rng_hash(native_end_rng),
        "replay_rng_after_sha256": _rng_hash(replay_end_rng),
        "rng_replay_matches": rng_matches,
    }
    return outputs, audit
