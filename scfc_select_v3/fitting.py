"""V3 coefficient fitting with exact zero-response JVP atoms fixed to zero."""
from __future__ import annotations

import math
from typing import Mapping

import torch

from scfc_lora.scfc_projection import fista_lasso_gram
from scfc_select_v2.state import GroupState


def fit_coefficients(
    group: GroupState,
    phi_by_module: Mapping[str, torch.Tensor],
    eta: float,
    *,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Keep the v2 fit/encoding, excluding only identically zero response rows.

    A zero response cannot improve reconstruction; its minimum-L1 coefficient
    is zero. Nonzero rows retain v2 normalization, FISTA, the 1e-12 physical
    coefficient cutoff and BF16 storage. The v2 1e-20 norm guard still rejects
    numerically tiny nonzero rows; they are not silently reclassified as zero.
    """
    if not math.isfinite(float(eta)) or not math.isfinite(float(tol)):
        raise ValueError("non-finite eta or tolerance")
    output = {}
    for module_key, module in sorted(group.modules.items()):
        signatures = module.signature_matrix().float()
        target = phi_by_module[module_key].float().reshape(-1)
        if signatures.ndim != 2 or signatures.shape != (module.k, target.numel()):
            raise ValueError(f"signature shape must be [atoms, target features] in {module_key}")
        if not bool(torch.isfinite(signatures).all()) or not bool(torch.isfinite(target).all()):
            raise ValueError(f"non-finite signature or target in {module_key}")
        active = torch.any(signatures != 0, dim=1)
        norms = torch.linalg.norm(signatures, dim=1)
        if not bool(torch.isfinite(norms).all()):
            raise ValueError(f"non-finite signature norm in {module_key}")
        if bool((norms[active] <= 1e-20).any()):
            raise ValueError(f"nonzero atom signature has too small a norm in {module_key}")
        physical = torch.zeros(module.k, dtype=torch.float32, device=signatures.device)
        if bool(active.any()):
            active_norms = norms[active]
            psi = (signatures[active] / active_norms.unsqueeze(1)).T.contiguous()
            result = fista_lasso_gram(target, psi, float(eta), max_iter=max_iter, tol=tol)
            physical[active] = result.coefficients / active_norms
        if not bool(torch.isfinite(physical).all()):
            raise ValueError(f"non-finite fitted coefficients in {module_key}")
        physical = torch.where(physical.abs() > 1e-12, physical, torch.zeros_like(physical))
        stored = physical.detach().float().to(torch.bfloat16).contiguous()
        if not bool(torch.isfinite(stored).all()):
            raise ValueError(f"non-finite BF16 coefficients in {module_key}")
        output[module_key] = stored
    return output
