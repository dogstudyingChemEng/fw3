"""Low-rank deployment files used for both costing and model evaluation.

LoRA factors and dictionary atoms are BF16 on disk by default; coefficients
are FP32. Loading into the existing composable slots promotes the factors to
FP32 for arithmetic, so tensor payload bytes are not runtime GPU memory.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.lora_composition import BasisSlot, LoRASlot

Package = dict[str, Any]
FORMAT_VERSION = 1


def _tensor(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=dtype).contiguous().clone()


def _new(kind: str, modules: dict[str, dict[str, Any]], **metadata: Any) -> Package:
    package = {"format_version": FORMAT_VERSION, "kind": kind, "modules": modules,
               "metadata": metadata}
    validate_package(package)
    return package


def validate_package(package: Mapping[str, Any]) -> None:
    if package.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported deployment package version")
    kind = package.get("kind")
    if kind not in {"lora", "dictionary", "coefficients"}:
        raise ValueError(f"unsupported package kind: {kind}")
    modules = package.get("modules")
    if not isinstance(modules, dict) or not modules:
        raise ValueError("package requires nonempty module mapping")
    for key, values in modules.items():
        if not isinstance(key, str) or not isinstance(values, dict):
            raise ValueError("invalid module entry")
        names = {"A", "B", "scale"} if kind == "lora" else (
            {"U", "Vh"} if kind == "dictionary" else {"c"})
        if set(values) != names:
            raise ValueError(f"wrong fields for {kind}/{key}: {set(values)}")
        for name, tensor in values.items():
            if name == "scale":
                if not isinstance(tensor, (int, float)) or not math.isfinite(tensor):
                    raise ValueError(f"invalid LoRA scale for {key}")
                continue
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError(f"{key}/{name} must be a CPU tensor")
            allowed = (torch.float32,) if name == "c" else (torch.bfloat16, torch.float32)
            if tensor.dtype not in allowed or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid dtype or non-finite values in {key}/{name}")
        if kind == "lora":
            a, b = values["A"], values["B"]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or a.shape[0] < 1:
                raise ValueError(f"invalid LoRA shapes for {key}; zero residual means no package")
        elif kind == "dictionary":
            u, vh = values["U"], values["Vh"]
            if u.ndim != 2 or vh.ndim != 2 or u.shape[1] != vh.shape[0] or u.shape[1] < 1:
                raise ValueError(f"invalid dictionary shapes for {key}")
        elif values["c"].ndim != 1 or values["c"].numel() < 1:
            raise ValueError(f"invalid coefficient shape for {key}")


def export_lora(composed: Any, slot: str, *,
                factor_dtype: torch.dtype = torch.bfloat16) -> Package:
    """Copy a trained slot without changing its alpha/r scaling.

    Use factor_dtype=torch.float32 when retaining a training-time source for
    dictionary construction; the default is the actual deployment format.
    """
    modules = {}
    for key, module in sorted(composed.modules.items()):
        source = module.slots[slot]
        if not isinstance(source, LoRASlot):
            raise TypeError(f"{key}/{slot} is not a LoRASlot")
        modules[key] = {"A": _tensor(source.A, factor_dtype),
                        "B": _tensor(source.B, factor_dtype), "scale": float(source.scale)}
    return _new("lora", modules, slot=slot, factor_dtype=str(factor_dtype))


def payload_bytes(package: Mapping[str, Any]) -> int:
    """Tensor payload only; scalar configuration and file headers are metadata."""
    validate_package(package)
    return sum(x.numel() * x.element_size() for values in package["modules"].values()
               for x in values.values() if isinstance(x, torch.Tensor))


def save_package(package: Package, path: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Save a standalone low-rank file and report its real serialization cost."""
    validate_package(package)
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clone views before saving: their backing storage must not inflate a file.
    stored = {**package, "modules": {
        key: {name: _tensor(value, value.dtype) if isinstance(value, torch.Tensor) else value
              for name, value in values.items()} for key, values in package["modules"].items()}}
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(stored, handle)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    tensor_bytes = payload_bytes(stored)
    actual_bytes = path.stat().st_size
    return {"path": str(path.resolve()), "kind": package["kind"],
            "parameter_payload_bytes": tensor_bytes, "file_bytes": actual_bytes,
            "serialization_overhead_bytes": actual_bytes - tensor_bytes,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_package(path: str | Path) -> Package:
    package = torch.load(Path(path), map_location="cpu", weights_only=True)
    validate_package(package)
    return package


def deployment_receipt(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Count each deployed file once, including a dictionary shared by scenes."""
    unique = sorted({Path(path).resolve() for path in paths})
    files = [{"path": str(path), "parameter_payload_bytes": payload_bytes(load_package(path)),
              "file_bytes": path.stat().st_size} for path in unique]
    return {"files": files,
            "parameter_payload_bytes": sum(x["parameter_payload_bytes"] for x in files),
            "file_bytes": sum(x["file_bytes"] for x in files)}


def _matching_modules(composed: Any, package: Package) -> None:
    if set(composed.modules) != set(package["modules"]):
        raise ValueError("deployment package must cover exactly all adapted modules")


def install_lora(composed: Any, name: str, package: Package) -> None:
    """Install the saved factors, never their dense reconstructed matrix."""
    validate_package(package)
    if package["kind"] != "lora":
        raise ValueError("install_lora requires a LoRA package")
    _matching_modules(composed, package)
    for key, values in package["modules"].items():
        module = composed.modules[key]
        a, b = values["A"], values["B"]
        if (a.shape[1], b.shape[0]) != (module.in_features, module.out_features):
            raise ValueError(f"deployment module shape mismatch: {key}")
        rank = a.shape[0]
        composed._add_slot(key, name, LoRASlot(module.in_features, module.out_features,
                          rank, alpha=rank * values["scale"], dropout=0.0,
                          a=a, b=b, trainable=False))
    composed.set_gate(name, 1.0)


def install_basis(composed: Any, name: str, dictionary: Package, coefficients: Package) -> None:
    validate_package(dictionary)
    validate_package(coefficients)
    if dictionary["kind"] != "dictionary" or coefficients["kind"] != "coefficients":
        raise ValueError("install_basis requires dictionary and coefficients")
    _matching_modules(composed, dictionary)
    _validate_coefficients(dictionary, coefficients)
    for key, values in dictionary["modules"].items():
        module = composed.modules[key]
        u, vh = values["U"], values["Vh"]
        if (vh.shape[1], u.shape[0]) != (module.in_features, module.out_features):
            raise ValueError(f"deployment module shape mismatch: {key}")
        composed._add_slot(key, name, BasisSlot(u, vh, coefficients["modules"][key]["c"]))
    composed.set_gate(name, 1.0)


def _validate_coefficients(dictionary: Package, coefficients: Package) -> None:
    if set(dictionary["modules"]) != set(coefficients["modules"]):
        raise ValueError("dictionary and coefficient modules differ")
    for key, values in dictionary["modules"].items():
        if coefficients["modules"][key]["c"].numel() != values["U"].shape[1]:
            raise ValueError(f"coefficient rank mismatch: {key}")


def dense_delta(package: Package, coefficients: Package | None = None) -> dict[str, torch.Tensor]:
    """Reconstruct for fitting/diagnostics only, not deployment evaluation."""
    validate_package(package)
    if package["kind"] == "lora":
        return {key: (v["B"].float() @ v["A"].float()) * v["scale"]
                for key, v in package["modules"].items()}
    if package["kind"] != "dictionary" or coefficients is None:
        raise ValueError("dictionary reconstruction requires coefficients")
    validate_package(coefficients)
    _validate_coefficients(package, coefficients)
    return {key: (v["U"].float() * coefficients["modules"][key]["c"].unsqueeze(0))
            @ v["Vh"].float() for key, v in package["modules"].items()}


def _pack_svd(svds: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
              rank: int, *, factor_dtype: torch.dtype = torch.bfloat16,
              method: str) -> tuple[Package, Package, dict[str, Any]]:
    atoms, coefficients, diagnostics = {}, {}, {}
    for key, (u, singular, vh) in svds.items():
        if rank < 1 or rank > singular.numel():
            raise ValueError(f"requested rank {rank} exceeds available factors for {key}")
        u, singular, vh = u.float().cpu(), singular.float().cpu(), vh.float().cpu()
        atoms[key] = {"U": _tensor(u[:, :rank], factor_dtype),
                      "Vh": _tensor(vh[:rank], factor_dtype)}
        coefficients[key] = {"c": _tensor(singular[:rank], torch.float32)}
        cutoff = float(singular[0]) * max(u.shape[0], vh.shape[1]) * torch.finfo(torch.float32).eps
        diagnostics[key] = {"stored_rank": rank,
                            "effective_rank": int((singular > cutoff).sum()),
                            "singular_values": singular[:rank].tolist(),
                            "discarded_singular_norm": float(torch.linalg.vector_norm(singular[rank:]))}
    dictionary = _new("dictionary", atoms, rank=rank, svd_method=method,
                      factor_dtype=str(factor_dtype), scaling_already_absorbed=True)
    coeff = _new("coefficients", coefficients, role="source_singular_values", ridge=None)
    return dictionary, coeff, {"svd_method": method, "per_module": diagnostics}


def make_dictionary(source_deltas: Mapping[str, torch.Tensor], rank: int = 8, *,
                    factor_dtype: torch.dtype = torch.bfloat16) -> tuple[Package, Package, dict[str, Any]]:
    """FP32 SVD of deltas whose LoRA alpha/r has already been absorbed."""
    svds = {key: torch.linalg.svd(value.detach().float().cpu(), full_matrices=False)
            for key, value in source_deltas.items()}
    return _pack_svd(svds, rank, factor_dtype=factor_dtype, method="dense_fp32")


def make_dictionary_from_lora(package: Package, rank: int = 8, *,
                              factor_dtype: torch.dtype = torch.bfloat16
                              ) -> tuple[Package, Package, dict[str, Any]]:
    """Exact thin-QR reduction before FP32 SVD; avoids full-size dense SVD.

    B=Qb Rb and A.T=Qa Ra, so scale*BA = Qb*(scale*Rb Ra.T)*Qa.T.
    Keeping all source ranks loses no algebraic information. Input factor
    precision is explicit: pass the FP32 training export for the source.
    """
    validate_package(package)
    if package["kind"] != "lora":
        raise ValueError("source must be a LoRA package")
    svds = {}
    for key, values in package["modules"].items():
        qb, rb = torch.linalg.qr(values["B"].float(), mode="reduced")
        qa, ra = torch.linalg.qr(values["A"].float().T, mode="reduced")
        u, singular, vh = torch.linalg.svd((rb @ ra.T) * values["scale"], full_matrices=False)
        svds[key] = qb @ u, singular, vh @ qa.T
    return _pack_svd(svds, rank, factor_dtype=factor_dtype, method="thin_qr_fp32")


def fit_coefficients(dictionary: Package, target_deltas: Mapping[str, Any], *,
                     ridge: float = 1e-8) -> Package:
    """Fit against the *stored* atom values, with the existing fixed ridge.

    The target can be a dense module mapping or a LoRA package. The small
    Gram matrix is computed from factor inner products without materializing
    a flattened [out*in, rank] dictionary. Source r0 uses sigma directly and
    must not call this function.
    """
    validate_package(dictionary)
    if dictionary["kind"] != "dictionary" or ridge < 0:
        raise ValueError("fit requires dictionary and nonnegative ridge")
    is_lora = target_deltas.get("kind") == "lora"
    targets = target_deltas["modules"] if is_lora else target_deltas
    if is_lora:
        validate_package(target_deltas)
    if set(dictionary["modules"]) != set(targets):
        raise ValueError("target and dictionary modules differ")
    coefficients = {}
    for key, values in dictionary["modules"].items():
        u, vh = values["U"].double(), values["Vh"].double()
        gram = (u.T @ u) * (vh @ vh.T)
        if is_lora:
            target = targets[key]
            inner = (u.T @ target["B"].double()) @ (target["A"].double() @ vh.T)
            rhs = inner.diagonal() * target["scale"]
        else:
            rhs = (u.T @ targets[key].double() @ vh.T).diagonal()
        c = torch.linalg.solve(gram + ridge * torch.eye(gram.shape[0], dtype=torch.float64), rhs)
        coefficients[key] = {"c": _tensor(c, torch.float32)}
    return _new("coefficients", coefficients, role="target_projection", ridge=ridge)


def package_from_deltas(deltas: Mapping[str, torch.Tensor], rank: int, *,
                        factor_dtype: torch.dtype = torch.bfloat16) -> Package:
    """Rank-truncate a merged delta and save balanced factors with scale=1."""
    return packages_from_deltas(deltas, [rank], factor_dtype=factor_dtype)[rank]


def packages_from_deltas(deltas: Mapping[str, torch.Tensor], ranks: Sequence[int], *,
                         factor_dtype: torch.dtype = torch.bfloat16) -> dict[int, Package]:
    """Produce r8/r16/r18 outputs using one FP32 SVD per merged module."""
    ranks = sorted(set(ranks))
    if not ranks or ranks[0] < 1:
        raise ValueError("merged output ranks must be positive")
    outputs: dict[int, dict[str, dict[str, Any]]] = {rank: {} for rank in ranks}
    for key, value in deltas.items():
        u, singular, vh = torch.linalg.svd(value.detach().float().cpu(), full_matrices=False)
        if ranks[-1] > singular.numel():
            raise ValueError(f"invalid output rank {ranks[-1]} for {key}")
        for rank in ranks:
            root = singular[:rank].sqrt()
            outputs[rank][key] = {"A": _tensor(root.unsqueeze(1) * vh[:rank], factor_dtype),
                                  "B": _tensor(u[:, :rank] * root.unsqueeze(0), factor_dtype),
                                  "scale": 1.0}
    return {rank: _new("lora", modules, rank=rank, origin="merged_svd", factor_dtype=str(factor_dtype))
            for rank, modules in outputs.items()}


def reconstruction_diagnostics(reference: Mapping[str, torch.Tensor], package: Package,
                               coefficients: Package | None = None) -> dict[str, Any]:
    reconstructed = dense_delta(package, coefficients)
    if set(reference) != set(reconstructed):
        raise ValueError("reference and reconstructed modules differ")
    per_module, error2, reference2 = {}, 0.0, 0.0
    for key, value in reference.items():
        original, rebuilt = value.detach().double().cpu(), reconstructed[key].double()
        diff_norm = float(torch.linalg.vector_norm(original - rebuilt))
        norm = float(torch.linalg.vector_norm(original))
        per_module[key] = {"relative_frobenius": diff_norm / max(norm, 1e-30),
                            "max_abs_error": float((original - rebuilt).abs().max())}
        error2 += diff_norm * diff_norm
        reference2 += norm * norm
    return {"relative_frobenius": math.sqrt(error2 / max(reference2, 1e-60)),
            "finite": all(torch.isfinite(t).all().item() for t in reconstructed.values()),
            "per_module": per_module}
