"""DARE-TA construction for the post-review supplemental protocol.

Random drops act on the *effective dense update*, after LoRA scaling.  A local
CPU RNG produces the same uniform tensor for every drop rate of a given
seed/source/module.  CUDA FP32 dense SVD is mandatory for formal construction;
the explicit CPU escape hatch is for small numerical tests, never fallback.
"""

from __future__ import annotations

import hashlib
import math
import time
from contextlib import contextmanager
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.supplement.packages import FORMAT_VERSION, Package, validate_package


DROP_RATES = (0.1, 0.3, 0.5, 0.7)
LAMBDAS = (0.5, 1.0, 2.0)
MATCHED_RANKS = (16, 18)
MASK_VERSION = "review_dare_mask_v1"


def dare_config_id(drop_rate: float, lambda_value: float, rank: int) -> str:
    def token(value: float) -> str:
        return format(float(value), ".12g").replace(".", "p")

    return f"dare_p{token(drop_rate)}_l{token(lambda_value)}_r{rank}"


def default_dare_configs(mode: str = "matched_only") -> list[dict[str, Any]]:
    """Return the registered 24 calibrated configurations and fixed r8 anchor."""
    if mode not in ("matched_only", "full"):
        raise ValueError("DARE mode must be matched_only or full")
    ranks = (8, 16, 18) if mode == "full" else MATCHED_RANKS
    values = [{"drop_rate": p, "lambda_value": value, "rank": rank}
              for p in DROP_RATES for value in LAMBDAS for rank in ranks]
    if mode == "matched_only":
        values.append({"drop_rate": 0.5, "lambda_value": 1.0, "rank": 8})
    return values


def mask_seed(seed: int, source: str, module: str) -> int:
    """Length-prefixed UTF-8 names avoid ambiguous separators in RNG identity."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    parts = (MASK_VERSION, str(seed), source, module)
    encoded = b"".join(len(x.encode()).to_bytes(8, "big") + x.encode() for x in parts)
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**63)


def mask_uniform(shape: Sequence[int], *, seed: int, source: str, module: str) -> torch.Tensor:
    """FP32 CPU uniforms; does not read or alter global RNG state."""
    generator = torch.Generator(device="cpu").manual_seed(mask_seed(seed, source, module))
    return torch.rand(tuple(shape), generator=generator, dtype=torch.float32, device="cpu")


def drop_and_rescale(delta: torch.Tensor, uniform: torch.Tensor, drop_rate: float) -> torch.Tensor:
    """Elementwise DARE on a scaled dense matrix, with explicit keep probability."""
    if delta.ndim != 2 or delta.dtype != torch.float32 or not torch.isfinite(delta).all():
        raise ValueError("effective delta must be a finite FP32 matrix")
    if uniform.shape != delta.shape or uniform.dtype != torch.float32:
        raise ValueError("uniform tensor must match the matrix shape and be FP32")
    if not math.isfinite(drop_rate) or not 0 <= drop_rate < 1:
        raise ValueError("drop_rate must be in [0, 1)")
    if uniform.device != delta.device or not torch.isfinite(uniform).all():
        raise ValueError("uniform tensor must be finite and on the delta device")
    if torch.any((uniform < 0) | (uniform >= 1)):
        raise ValueError("uniform values must be in [0, 1)")
    return delta * (uniform >= drop_rate) / (1.0 - drop_rate)


def _device(value: str | torch.device, allow_cpu_for_tests: bool) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        if not (device.type == "cpu" and allow_cpu_for_tests):
            raise ValueError("formal DARE requires CUDA; CPU is only an explicit toy-test path")
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    return device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _fp32_context(device: torch.device):
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _configs(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result, identities = [], set()
    for item in values:
        p, value, rank = float(item["drop_rate"]), float(item["lambda_value"]), item["rank"]
        if not math.isfinite(p) or not 0 <= p < 1:
            raise ValueError("drop_rate must be in [0, 1)")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("lambda_value must be finite and positive")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError("rank must be a positive integer")
        name = dare_config_id(p, value, rank)
        if name in identities:
            raise ValueError("duplicate DARE configuration")
        identities.add(name)
        result.append({"id": name, "drop_rate": p, "lambda_value": value, "rank": rank})
    if not result:
        raise ValueError("at least one DARE configuration is required")
    return sorted(result, key=lambda x: (x["drop_rate"], x["lambda_value"], x["rank"]))


def _sources(sources: Mapping[str, Package]) -> tuple[list[str], list[str]]:
    if not sources or any(not isinstance(name, str) or not name for name in sources):
        raise ValueError("source adapters require nonempty string identities")
    scenes = sorted(sources)
    module_names = None
    shapes = {}
    for scene in scenes:
        package = sources[scene]
        validate_package(package)
        if package["kind"] != "lora":
            raise ValueError("DARE sources must be LoRA training packages")
        names = set(package["modules"])
        if module_names is None:
            module_names = names
        if names != module_names:
            raise ValueError("source adapters have different module sets")
        for key, values in package["modules"].items():
            a, b = values["A"], values["B"]
            if a.dtype != torch.float32 or b.dtype != torch.float32:
                raise ValueError("DARE sources must retain FP32 training factors")
            shape = (b.shape[0], a.shape[1])
            if key in shapes and shapes[key] != shape:
                raise ValueError(f"incompatible source module shapes: {key}")
            shapes[key] = shape
    return scenes, sorted(module_names)


def _svd(matrix: torch.Tensor, device: torch.device, driver: str) -> tuple[Any, float]:
    if matrix.device.type != device.type or matrix.dtype != torch.float32:
        raise ValueError("SVD input must follow the recorded FP32 device path")
    if device.index is not None and matrix.device.index != device.index:
        raise ValueError("SVD input is on a different device index")
    if matrix.ndim != 2 or not torch.isfinite(matrix).all().item():
        raise ValueError("SVD input must be a finite matrix")
    if driver not in ("gesvd", "gesvdj"):
        raise ValueError("only exact dense gesvd/gesvdj drivers are permitted")
    _sync(device)
    start = time.perf_counter()
    args = {"full_matrices": False}
    if device.type == "cuda":
        args["driver"] = driver
    result = torch.linalg.svd(matrix, **args)
    _sync(device)
    elapsed = time.perf_counter() - start
    if not all(torch.isfinite(x).all().item() for x in result):
        raise ValueError("non-finite SVD result")
    return result, elapsed


def _balanced_and_diagnostics(
    svd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    matrix: torch.Tensor, rank: int, value: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    u, singular, vh = svd
    if rank > singular.numel():
        raise ValueError("output rank exceeds matrix dimensions")
    root = (singular[:rank] * value).sqrt()
    a = root[:, None] * vh[:rank]
    b = u[:, :rank] * root[None]
    # Materialize each scale directly from FP32, never from an earlier BF16 package.
    packed = {"A": a.to(device="cpu", dtype=torch.bfloat16).contiguous(),
              "B": b.to(device="cpu", dtype=torch.bfloat16).contiguous(), "scale": 1.0}
    reference = b @ a
    rebuilt = packed["B"].to(matrix.device).float() @ packed["A"].to(matrix.device).float()
    ref_norm = float(torch.linalg.vector_norm(reference))
    merged_norm = float(torch.linalg.vector_norm(matrix)) * value
    diagnostics = {
        "output_rank": rank,
        "quantization_relative_frobenius": float(torch.linalg.vector_norm(rebuilt - reference))
        / max(ref_norm, 1e-30),
        "deployment_relative_frobenius_to_merged": float(
            torch.linalg.vector_norm(rebuilt - matrix * value)) / max(merged_norm, 1e-30),
        "theoretical_truncation_relative_frobenius": float(torch.linalg.vector_norm(singular[rank:]))
        / max(float(torch.linalg.vector_norm(singular)), 1e-30),
        "zero_reference": merged_norm == 0,
        "finite": bool(torch.isfinite(rebuilt).all()),
    }
    return packed, diagnostics


@torch.no_grad()
def dare_packages(
    sources: Mapping[str, Package], *, seed: int, svd_device: str = "cuda:0",
    configs: Sequence[Mapping[str, Any]] | None = None,
    allow_cpu_for_tests: bool = False, svd_driver: str = "gesvd",
) -> tuple[dict[str, Package], dict[str, Any]]:
    """Build all registered packages, returning JSON-compatible diagnostics.

    Formal input uses the five original FP32 I8 packages.  Module shapes and
    names must agree, but small fixtures are accepted on the explicit test path.
    The algorithm streams modules and source matrices; it does not stack all
    full-size source deltas.  Each module/drop-rate has exactly one dense SVD.
    """
    device = _device(svd_device, allow_cpu_for_tests)
    selected = _configs(default_dare_configs() if configs is None else configs)
    scenes, modules = _sources(sources)
    mask_seed(seed, scenes[0], modules[0])  # validate seed before any numerical work
    rates = sorted({item["drop_rate"] for item in selected})
    outputs = {item["id"]: {} for item in selected}
    config_diagnostics = {item["id"]: {} for item in selected}
    diagnostics: dict[str, Any] = {
        "schema_version": 1, "method": "DARE-TA-low-rank", "seed": seed,
        "source_scenes": scenes, "source_count": len(scenes), "configs": selected,
        "svd_device": str(device), "svd_dtype": "torch.float32",
        "svd_driver": svd_driver if device.type == "cuda" else "cpu_lapack_toy_only",
        "mask_version": MASK_VERSION, "mask_generator": "CPU torch.Generator FP32 uniform",
        "mask_coupling": "same uniforms across p; independent source/module identities",
        "tf32_allowed_during_build": False, "allow_cpu_for_tests": allow_cpu_for_tests,
        "decomposition": "dense_fp32", "svd_calls": 0, "svd_seconds": 0.0,
        "expected_svd_calls": len(modules) * len(rates), "per_module": {},
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    started = time.perf_counter()
    with _fp32_context(device):
        for module in modules:
            exemplar = sources[scenes[0]]["modules"][module]
            shape = (exemplar["B"].shape[0], exemplar["A"].shape[1])
            if max(item["rank"] for item in selected) > min(shape):
                raise ValueError(f"output rank exceeds dimensions for {module}")
            matrices = {p: torch.zeros(shape, dtype=torch.float32, device=device) for p in rates}
            module_diag: dict[str, Any] = {"shape": list(shape), "mask_seeds": {}, "drop_rates": {}}
            for scene in scenes:
                factors = sources[scene]["modules"][module]
                delta = (factors["B"].to(device) @ factors["A"].to(device)) * factors["scale"]
                uniform = mask_uniform(shape, seed=seed, source=scene, module=module).to(device)
                module_diag["mask_seeds"][scene] = mask_seed(seed, scene, module)
                for p in rates:
                    matrices[p].add_(drop_and_rescale(delta, uniform, p), alpha=1.0 / len(scenes))
                del delta, uniform
            for p in rates:
                matrix = matrices.pop(p)
                svd, elapsed = _svd(matrix, device, svd_driver)
                diagnostics["svd_calls"] += 1
                diagnostics["svd_seconds"] += elapsed
                module_diag["drop_rates"][str(p)] = {
                    "device": str(matrix.device), "dtype": str(matrix.dtype), "svd_seconds": elapsed,
                    "matrix_frobenius": float(torch.linalg.vector_norm(matrix)),
                    "singular_values_top18": svd[1][:18].cpu().tolist(), "finite": True,
                }
                for item in selected:
                    if item["drop_rate"] != p:
                        continue
                    packed, info = _balanced_and_diagnostics(svd, matrix, item["rank"], item["lambda_value"])
                    outputs[item["id"]][module] = packed
                    config_diagnostics[item["id"]][module] = info
                del matrix, svd
            diagnostics["per_module"][module] = module_diag
    _sync(device)
    diagnostics["elapsed_seconds"] = time.perf_counter() - started
    diagnostics["per_config_reconstruction"] = config_diagnostics
    diagnostics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    diagnostics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    if diagnostics["svd_calls"] != diagnostics["expected_svd_calls"]:
        raise RuntimeError("unexpected SVD count")
    packages = {}
    for item in selected:
        package = {"format_version": FORMAT_VERSION, "kind": "lora", "modules": outputs[item["id"]],
                   "metadata": {"method": "DARE-TA", "factor_dtype": "torch.bfloat16",
                                "drop_rate": item["drop_rate"], "lambda_value": item["lambda_value"],
                                "output_rank": item["rank"], "seed": seed, "source_scenes": scenes,
                                "mask_version": MASK_VERSION, "decomposition": "dense_fp32",
                                "svd_driver": diagnostics["svd_driver"], "lambda_convention": "lambda_times_mean"}}
        validate_package(package)
        packages[item["id"]] = package
    return packages, diagnostics


@torch.no_grad()
def gpu_svd_preflight(*, device: str = "cuda:0", seed: int = 20261202,
                      svd_driver: str = "gesvd") -> dict[str, Any]:
    """Profile both real module shapes on CUDA, without training or reading test data.

    Synthetic full-rank FP32 matrices give a construction-path timing witness;
    these timings are estimates, not measurements of the later DARE matrices.
    The caller owns any output-file persistence and formal resource admission.
    """
    target = _device(device, False)
    report: dict[str, Any] = {"kind": "engineering_gpu_svd_preflight", "seed": seed,
                              "device": str(target), "dtype": "torch.float32",
                              "driver": svd_driver, "tf32": False, "shapes": {}}
    with _fp32_context(target):
        for name, shape in (("q", (2048, 2048)), ("v", (512, 2048))):
            generator = torch.Generator(device="cpu").manual_seed(mask_seed(seed, "preflight", name))
            matrix = torch.randn(shape, generator=generator, dtype=torch.float32).to(target)
            torch.cuda.reset_peak_memory_stats(target)
            (u, singular, vh), seconds = _svd(matrix, target, svd_driver)
            reconstruction = (u * singular[None]) @ vh
            relative = float(torch.linalg.vector_norm(reconstruction - matrix) / torch.linalg.vector_norm(matrix))
            packed, quantization = _balanced_and_diagnostics((u, singular, vh), matrix, 18, 1.0)
            if not math.isfinite(relative) or relative > 1e-4:
                raise RuntimeError(f"GPU SVD reconstruction witness failed for {name}: {relative}")
            _sync(target)
            report["shapes"][name] = {
                "shape": list(shape), "actual_device": str(matrix.device), "actual_dtype": str(matrix.dtype),
                "svd_seconds": seconds, "full_svd_relative_frobenius": relative,
                "rank18_bf16_diagnostics": quantization,
                "stored_factor_dtypes": [str(packed["A"].dtype), str(packed["B"].dtype)],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(target),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(target),
            }
            del matrix, u, singular, vh, reconstruction, packed
    report["projected_384_svd_seconds"] = 192 * sum(x["svd_seconds"] for x in report["shapes"].values())
    report["projection_scope"] = "192 q and 192 v SVDs; excludes transfer, drops, packaging, loading and contention changes"
    report["passed"] = True
    return report
