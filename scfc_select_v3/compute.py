"""Device-aware v3 preparation using the frozen v2 decompositions and grids.

The numerical methods are unchanged: full per-module SVD, v2 FISTA, and
Frobenius-ranked 16-by-16 sparse blocks.  Only execution is reorganized: SVDs
are shared across ranks, block rankings across budgets, and dense linear
algebra runs on the requested device.  Persisted tensors always return to CPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import torch

from scfc_select_v2.candidates import (
    BLOCK_BUDGETS,
    BLOCK_SIZE,
    ETA_GRID,
    RANK_GRID,
    Candidate,
    ensure_group_signatures,
)
from scfc_select_v2.lora_io import adapter_deltas, adapter_weight_bytes
from scfc_select_v2.signatures import SignatureBank
from scfc_select_v2.state import (
    AtomDictionary,
    BlockSparseResidual,
    GroupState,
    LowRankResidual,
    coefficient_deployment_bytes,
)

from .fitting import fit_coefficients


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Use CUDA when requested/available, with a CPU-only environment fallback."""
    requested = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def _cpu_bf16(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


def _svd(value: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # This is the same complete per-module decomposition used in v2, not a
    # randomized or iterative low-rank approximation.
    return torch.linalg.svd(value.to(device=device, dtype=torch.float32), full_matrices=False)


@torch.no_grad()
def build_group_from_seed(
    group_id: str,
    seed_scene: str,
    seed_adapter: str | Path,
    *,
    max_rank: int = 8,
    singular_threshold: float = 1e-8,
    device: str | torch.device | None = None,
) -> GroupState:
    """Build the v2 dictionary with SVD on ``device`` and portable CPU atoms."""
    target = resolve_device(device)
    modules: dict[str, AtomDictionary] = {}
    for module_key, delta in sorted(adapter_deltas(seed_adapter).items()):
        u, s, vh = _svd(delta, target)
        keep = min(max_rank, int((s > singular_threshold).sum().item()))
        if keep <= 0:
            keep = 1
            u = torch.zeros(delta.shape[0], 1, device=target)
            vh = torch.zeros(1, delta.shape[1], device=target)
        modules[module_key] = AtomDictionary(
            module_key=module_key, u=_cpu_bf16(u[:, :keep]), vh=_cpu_bf16(vh[:keep]),
        )
        del u, s, vh
    return GroupState(group_id, seed_scene, str(seed_adapter), modules, adapter_weight_bytes(seed_adapter))


@torch.no_grad()
def joint_low_rank_residuals(
    errors: Mapping[str, torch.Tensor],
    ranks: Sequence[int] = RANK_GRID,
    *,
    device: str | torch.device | None = None,
) -> dict[int, LowRankResidual]:
    """Compute every requested v2 rank using one full SVD per module."""
    target = resolve_device(device)
    result = {int(rank): LowRankResidual({}) for rank in ranks}
    for module_key, error in sorted(errors.items()):
        u, s, vh = _svd(error, target)
        nonzero = int((s > 1e-12).sum().item())
        for rank, residual in result.items():
            keep = max(0, min(rank, s.numel(), nonzero))
            residual.modules[module_key] = (
                _cpu_bf16(u[:, :keep]), _cpu_bf16(s[:keep]), _cpu_bf16(vh[:keep]),
            )
        del u, s, vh
    return result


@torch.no_grad()
def block_sparse_residuals(
    errors: Mapping[str, torch.Tensor],
    budgets: Sequence[float] = BLOCK_BUDGETS,
    *,
    device: str | torch.device | None = None,
) -> dict[float, BlockSparseResidual]:
    """Rank all blocks once and gather the same v2 prefixes for each budget.

    Concatenation follows sorted module keys then ascending flat block index;
    stable descending sort therefore preserves the v2 exact tie break.
    """
    target = resolve_device(device)
    result = {float(budget): BlockSparseResidual({}, block_size=BLOCK_SIZE) for budget in budgets}
    device_errors: dict[str, torch.Tensor] = {}
    norms = []
    offsets: dict[str, tuple[int, int]] = {}
    total = 0
    for key, value in sorted(errors.items()):
        rows, cols = value.shape
        if rows % BLOCK_SIZE or cols % BLOCK_SIZE:
            raise ValueError("module dimensions must be divisible by 16")
        error = value.to(device=target, dtype=torch.float32)
        device_errors[key] = error
        view = error.reshape(rows // BLOCK_SIZE, BLOCK_SIZE, cols // BLOCK_SIZE, BLOCK_SIZE)
        norm = torch.linalg.norm(view, dim=(1, 3)).reshape(-1)
        norms.append(norm)
        offsets[key] = (total, total + norm.numel())
        total += norm.numel()
    ranking = (torch.argsort(torch.cat(norms), descending=True, stable=True) if norms
               else torch.empty(0, device=target, dtype=torch.long))
    for budget, residual in result.items():
        keep = int(budget * total)
        if keep <= 0:
            keep = 1 if total and budget > 0 else 0
        selected = ranking[:keep]
        for key, error in device_errors.items():
            start, stop = offsets[key]
            indices = selected[(selected >= start) & (selected < stop)] - start
            n_cols = error.shape[1] // BLOCK_SIZE
            # Index the strided view directly; no clone/Python object per block.
            blocks = error.reshape(error.shape[0] // BLOCK_SIZE, BLOCK_SIZE, n_cols, BLOCK_SIZE).permute(0, 2, 1, 3)
            values = blocks[indices // n_cols, indices % n_cols]
            residual.modules[key] = {
                "shape": tuple(error.shape), "indices": indices.cpu().contiguous(),
                "values": _cpu_bf16(values),
            }
    return result


def _residual_delta(
    residual: LowRankResidual | BlockSparseResidual, module_key: str, device: torch.device,
) -> torch.Tensor:
    if isinstance(residual, LowRankResidual):
        u, s, vh = (value.to(device=device, dtype=torch.float32) for value in residual.modules[module_key])
        return (u * s.unsqueeze(0)) @ vh
    entry = residual.modules[module_key]
    rows, cols = entry["shape"]
    dense = torch.zeros(rows, cols, device=device, dtype=torch.float32)
    indices = entry["indices"].to(device=device)
    n_cols = cols // residual.block_size
    blocks = dense.reshape(rows // residual.block_size, residual.block_size, n_cols, residual.block_size).permute(0, 2, 1, 3)
    blocks[indices // n_cols, indices % n_cols] = entry["values"].to(device=device, dtype=torch.float32)
    return dense


@torch.no_grad()
def materialize_candidate(
    group: GroupState,
    coefficients: Mapping[str, torch.Tensor],
    residual: LowRankResidual | BlockSparseResidual | None,
    *,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Materialize one candidate on the compute device, returning CPU deltas."""
    target = resolve_device(device)
    deltas: dict[str, torch.Tensor] = {}
    for key, module in sorted(group.modules.items()):
        u = module.u.to(device=target, dtype=torch.float32)
        vh = module.vh.to(device=target, dtype=torch.float32)
        c = coefficients[key].to(device=target, dtype=torch.float32)
        value = (u * c.unsqueeze(0)) @ vh
        if residual is not None:
            value += _residual_delta(residual, key, target)
        deltas[key] = value.cpu().contiguous()
    return deltas


@torch.no_grad()
def make_candidates(
    group: GroupState,
    temporary_deltas: Mapping[str, torch.Tensor],
    phi_temporary: Mapping[str, torch.Tensor],
    bank: SignatureBank,
    *,
    include_families: Sequence[str] = ("A", "B", "C"),
    selected_eta: float | None = None,
    device: str | torch.device | None = None,
) -> list[Candidate]:
    """V2-compatible candidates with shared decomposition work on the GPU.

    FISTA and function-signature fitting use the unmodified v2 implementation.
    Its small Gram solver creates CPU iterates, so these fits remain on CPU;
    decomposition, dense multiplication and sparse gathering use ``device``.
    """
    target = resolve_device(device)
    ensure_group_signatures(group, bank)
    phi = {key: value.detach().cpu() for key, value in phi_temporary.items()}
    candidates = []
    fits: dict[float, dict[str, torch.Tensor]] = {}
    if "A" in include_families:
        for eta in ETA_GRID:
            fits[eta] = fit_coefficients(group, phi, eta)
            coefficients = fits[eta]
            candidates.append(Candidate(
                candidate_id=f"{group.group_id}|A|eta{eta:g}", family="A", group_id=group.group_id,
                parameters={"eta": eta}, coefficients=coefficients, residual=None,
                added_bytes=coefficient_deployment_bytes(coefficients), eta=eta,
                materialized=materialize_candidate(group, coefficients, None, device=target),
            ))
    if not ({"B", "C"} & set(include_families)):
        return candidates
    if selected_eta is None:
        raise ValueError("selected_eta is required for B/C candidates")
    eta = float(selected_eta)
    if eta not in fits:
        fits[eta] = fit_coefficients(group, phi, eta)
    base = materialize_candidate(group, fits[eta], None, device=target)
    error = {key: temporary_deltas[key].float().cpu() - value for key, value in base.items()}
    del base
    residual_specs: list[tuple[str, str, dict[str, float | int], LowRankResidual | BlockSparseResidual]] = []
    if "B" in include_families:
        by_rank = joint_low_rank_residuals(error, device=target)
        residual_specs.extend(("B", f"r{rank}", {"rank": rank}, by_rank[rank]) for rank in RANK_GRID)
    if "C" in include_families:
        by_budget = block_sparse_residuals(error, device=target)
        residual_specs.extend(("C", f"b{budget:g}", {"budget": budget}, by_budget[budget]) for budget in BLOCK_BUDGETS)
    # Factor/block payloads own their storage, so release the dense working
    # error before model signatures and every final candidate are materialized.
    del error
    for family, suffix, parameters, residual in residual_specs:
        reduced = {
            key: phi[key].float() - bank.signature_for_delta(key, _residual_delta(residual, key, target)).float().cpu()
            for key in group.modules
        }
        refit = fit_coefficients(group, reduced, eta)
        candidates.append(Candidate(
            candidate_id=f"{group.group_id}|{family}|eta{eta:g}|{suffix}", family=family,
            group_id=group.group_id, parameters={"eta": eta, **parameters}, coefficients=refit,
            residual=residual, added_bytes=coefficient_deployment_bytes(refit) + residual.deployment_bytes(),
            eta=eta, materialized=materialize_candidate(group, refit, residual, device=target),
        ))
    return candidates
