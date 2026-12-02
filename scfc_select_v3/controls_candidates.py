"""Matched BF16 candidates for the prospective SCFC control experiments.

Only the projection metric changes between ``jvp`` and ``parameter``. Both
use the same normalized-column L1 objective, FISTA stopping rule, parameter
error, per-module SVD/block kernels, BF16 encoding, and residual-then-refit
schedule. Caller-side dev selection chooses ``selected_eta``; no data split
or extraction score is read here. Existing experiment modules are unchanged.

Direct-rank controls are ordinary BF16 PEFT adapters (family D), so the
existing deployment serializer stores no invented shared dictionary.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.scfc_projection import soft_threshold
from scfc_select_v2.candidates import BLOCK_BUDGETS, ETA_GRID, RANK_GRID, ensure_group_signatures
from scfc_select_v2.lora_io import adapter_deltas, adapter_weight_bytes
from scfc_select_v2.state import BlockSparseResidual, GroupState, LowRankResidual

from .candidates import Candidate
from .compute import (
    _residual_delta,
    _svd,
    block_sparse_residuals,
    joint_low_rank_residuals,
    materialize_candidate,
    resolve_device,
)
from .fitting import fit_coefficients
from .storage import serialized_bytes


def _check_fit_settings(eta: float, max_iter: int, tol: float) -> None:
    if not math.isfinite(float(eta)) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    if not math.isfinite(float(tol)) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if isinstance(max_iter, bool) or int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")


def _fista_from_gram(gram: torch.Tensor, rhs: torch.Tensor, eta: float,
                     *, max_iter: int, tol: float) -> torch.Tensor:
    """The existing Gram FISTA iteration, accepting precomputed statistics.

The reference ``fista_lasso_gram`` builds these same two tensors from an
explicit feature matrix. Rank-one parameter atoms admit them analytically,
avoiding a [matrix-elements, atoms] allocation. The gradient, Lipschitz
estimate, acceleration, FP32 iterates and relative stopping are unchanged.
    """
    gram = gram.detach().float().cpu().contiguous()
    rhs = rhs.detach().float().cpu().contiguous()
    if gram.shape != (rhs.numel(), rhs.numel()) or rhs.ndim != 1:
        raise ValueError("Gram and RHS dimensions do not match")
    if not bool(torch.isfinite(gram).all()) or not bool(torch.isfinite(rhs).all()):
        raise ValueError("non-finite parameter sufficient statistics")
    if not rhs.numel():
        return torch.empty(0, dtype=torch.float32)
    lipschitz = max(float(torch.linalg.eigvalsh(gram.double()).float().max().item()), 1e-12)
    coefficients = torch.zeros(rhs.numel(), dtype=torch.float32)
    extrapolated = coefficients.clone()
    momentum = 1.0
    for _ in range(max_iter):
        previous = coefficients.clone()
        gradient = gram @ extrapolated - rhs
        coefficients = soft_threshold(extrapolated - gradient / lipschitz, eta / lipschitz)
        next_momentum = (1.0 + (1.0 + 4.0 * momentum * momentum) ** 0.5) / 2.0
        extrapolated = coefficients + ((momentum - 1.0) / next_momentum) * (coefficients - previous)
        momentum = next_momentum
        relative = float((coefficients - previous).norm() / max(1.0, float(coefficients.norm())))
        if relative <= tol:
            break
    return coefficients


@torch.no_grad()
def fit_parameter_coefficients(
    group: GroupState,
    target_deltas: Mapping[str, torch.Tensor],
    eta: float,
    *,
    max_iter: int = 5000,
    tol: float = 1e-8,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Fit the parameter-space counterpart of the normalized JVP Lasso.

For atom d_j = u_j v_j^T, <d_i,d_j> = <u_i,u_j><v_i,v_j> and
<d_j,T> = u_j^T T v_j. Normalization and conversion back to physical
coefficients follow ``fitting.fit_coefficients``; returned tensors are BF16.
    """
    _check_fit_settings(eta, max_iter, tol)
    if set(group.modules) != set(target_deltas):
        raise ValueError("target and group module sets differ")
    target_device = resolve_device(device)
    output = {}
    for key, module in sorted(group.modules.items()):
        u = module.u.to(device=target_device, dtype=torch.float32)
        vh = module.vh.to(device=target_device, dtype=torch.float32)
        target = target_deltas[key].to(device=target_device, dtype=torch.float32)
        if u.ndim != 2 or vh.ndim != 2 or u.shape[1] != vh.shape[0]:
            raise ValueError(f"invalid atom factors in {key}")
        if target.shape != (u.shape[0], vh.shape[1]):
            raise ValueError(f"target shape differs from atom matrix in {key}")
        if any(not bool(torch.isfinite(value).all()) for value in (u, vh, target)):
            raise ValueError(f"non-finite parameter fitting input in {key}")
        gram_raw = (u.T @ u) * (vh @ vh.T)
        norms = torch.sqrt(torch.clamp(torch.diagonal(gram_raw), min=0))
        # Zero is detected from the factors, not from a possibly underflowed norm.
        active = torch.any(u != 0, dim=0) & torch.any(vh != 0, dim=1)
        if bool((norms[active] <= 1e-20).any()):
            raise ValueError(f"nonzero parameter atom has too small a norm in {key}")
        physical = torch.zeros(module.k, dtype=torch.float32)
        if bool(active.any()):
            scale = norms[active]
            gram = gram_raw[active][:, active] / (scale[:, None] * scale[None, :])
            rhs = ((u[:, active].T @ target) * vh[active]).sum(dim=1) / scale
            normalized = _fista_from_gram(gram, rhs, float(eta), max_iter=max_iter, tol=tol)
            physical[active.cpu()] = normalized / scale.cpu()
        if not bool(torch.isfinite(physical).all()):
            raise ValueError(f"non-finite parameter coefficients in {key}")
        physical = torch.where(physical.abs() > 1e-12, physical, torch.zeros_like(physical))
        stored = physical.to(torch.bfloat16).contiguous()
        if not bool(torch.isfinite(stored).all()):
            raise ValueError(f"non-finite BF16 parameter coefficients in {key}")
        output[key] = stored
    return output


def _candidate(group: GroupState, metric: str, family: str, eta: float,
               coefficients: Mapping[str, torch.Tensor], residual: Any,
               suffix: str, extra: Mapping[str, Any], device: torch.device) -> Candidate:
    parameters = {"projection_metric": metric, "eta": float(eta), "storage_dtype": "bfloat16", **extra}
    payload = {"family": family, "parameters": parameters, "coefficients": dict(coefficients), "residual": residual}
    return Candidate(
        candidate_id=f"{metric}|{group.group_id}|{family}|eta{eta:g}{suffix}",
        family=family, group_id=group.group_id, parameters=parameters,
        coefficients=dict(coefficients), residual=residual,
        deployment_bytes=serialized_bytes(payload),
        materialized=materialize_candidate(group, coefficients, residual, device=device),
    )


@torch.no_grad()
def make_controlled_candidates(
    group: GroupState,
    temporary_deltas: Mapping[str, torch.Tensor],
    *,
    metric: str,
    bank: Any = None,
    phi_temporary: Mapping[str, torch.Tensor] | None = None,
    include_families: Sequence[str] = ("A", "B", "C"),
    etas: Sequence[float] = ETA_GRID,
    selected_eta: float | None = None,
    ranks: Sequence[int] = RANK_GRID,
    block_budgets: Sequence[float] = BLOCK_BUDGETS,
    device: str | torch.device = "cpu",
) -> list[Candidate]:
    """Generate a matched A/B/C grid with only the projection metric varied.

Call with A only first, choose eta on dev, then request B/C with selected_eta.
Equal grids/budgets must be supplied to every experimental arm by the driver.
The metric never changes the SVD or Frobenius block-ranking construction.
    """
    if metric not in {"jvp", "parameter"}:
        raise ValueError("metric must be jvp or parameter")
    if set(include_families) - {"A", "B", "C"}:
        raise ValueError("controlled generator only supports A/B/C")
    if set(group.modules) != set(temporary_deltas):
        raise ValueError("temporary and group module sets differ")
    for key, module in group.modules.items():
        if module.u.dtype != torch.bfloat16 or module.vh.dtype != torch.bfloat16:
            raise ValueError(f"controlled group factors must use BF16 in {key}")
    eta_values = tuple(float(value) for value in etas)
    if len(set(eta_values)) != len(eta_values):
        raise ValueError("duplicate eta values")
    for eta in eta_values:
        _check_fit_settings(eta, 5000, 1e-8)
    residual_requested = bool(set(include_families) & {"B", "C"})
    if residual_requested:
        if selected_eta is None:
            raise ValueError("selected_eta must be fixed by caller before residual generation")
        _check_fit_settings(float(selected_eta), 5000, 1e-8)
        if float(selected_eta) not in eta_values:
            raise ValueError("selected_eta must belong to the registered eta grid")
    rank_values = tuple(int(rank) for rank in ranks)
    if any(isinstance(rank, bool) or int(rank) != rank or rank <= 0 for rank in ranks):
        raise ValueError("ranks must be positive integers")
    if len(set(rank_values)) != len(rank_values):
        raise ValueError("duplicate rank values")
    budgets = tuple(float(budget) for budget in block_budgets)
    if any(not math.isfinite(budget) or not 0 < budget <= 1 for budget in budgets):
        raise ValueError("block budgets must be finite fractions in (0, 1]")
    if len(set(budgets)) != len(budgets):
        raise ValueError("duplicate block budgets")
    target_device = resolve_device(device)
    targets = {key: value.detach().float().cpu() for key, value in temporary_deltas.items()}
    phi = None
    if metric == "jvp":
        if bank is None or phi_temporary is None:
            raise ValueError("jvp metric requires bank and phi_temporary")
        if set(phi_temporary) != set(group.modules):
            raise ValueError("response and group module sets differ")
        ensure_group_signatures(group, bank)
        phi = {key: value.detach().float().cpu() for key, value in phi_temporary.items()}

    def fit(residual: LowRankResidual | BlockSparseResidual | None, eta: float) -> dict[str, torch.Tensor]:
        if metric == "jvp":
            reduced = phi if residual is None else {
                key: phi[key] - bank.signature_for_delta(
                    key, _residual_delta(residual, key, target_device),
                ).detach().float().cpu()
                for key in group.modules
            }
            return fit_coefficients(group, reduced, eta)
        reduced = targets if residual is None else {
            key: target - _residual_delta(residual, key, target_device).cpu()
            for key, target in targets.items()
        }
        return fit_parameter_coefficients(group, reduced, eta, device=target_device)

    candidates = []
    fits = {}
    if "A" in include_families:
        for eta in eta_values:
            fits[eta] = fit(None, eta)
            candidates.append(_candidate(group, metric, "A", eta, fits[eta], None, "", {}, target_device))
    if not residual_requested:
        return candidates
    eta = float(selected_eta)
    if eta not in fits:
        fits[eta] = fit(None, eta)
    base = materialize_candidate(group, fits[eta], None, device=target_device)
    errors = {key: value - base[key] for key, value in targets.items()}
    del base
    specs = []
    if "B" in include_families:
        values = joint_low_rank_residuals(errors, ranks=rank_values, device=target_device)
        specs.extend(("B", f"|r{rank}", {"rank": rank}, values[rank]) for rank in rank_values)
    if "C" in include_families:
        values = block_sparse_residuals(errors, budgets=budgets, device=target_device)
        specs.extend(("C", f"|b{budget:g}", {"budget": budget}, values[budget]) for budget in budgets)
    del errors
    for family, suffix, extra, residual in specs:
        coefficients = fit(residual, eta)
        candidates.append(_candidate(group, metric, family, eta, coefficients, residual, suffix, extra, target_device))
    return candidates


@torch.no_grad()
def make_direct_rank_candidates(
    scene_id: str,
    source_adapter: str | Path,
    output_root: str | Path,
    *,
    ranks: Sequence[int] = RANK_GRID,
    device: str | torch.device = "cpu",
) -> list[Candidate]:
    """Write ordinary BF16 LoRAs for direct per-module rank-r SVD controls.

SVD operates on the source adapter's reconstructed update. The output uses
alpha/r=1, A=Vh and B=U*S rounded to BF16; evaluation uses the reloaded stored
matrices, never the pre-serialization approximation. The source is untouched.
Output paths must not exist, including empty directories or dangling links.
    """
    from safetensors.torch import save_file

    if not scene_id or Path(scene_id).name != scene_id or scene_id in {".", ".."}:
        raise ValueError("scene_id must be a single safe path component")
    rank_values = tuple(int(rank) for rank in ranks)
    if not rank_values or any(isinstance(rank, bool) or int(rank) != rank or rank <= 0 for rank in ranks):
        raise ValueError("ranks must be positive integers")
    if len(set(rank_values)) != len(rank_values):
        raise ValueError("duplicate rank values")
    source = Path(source_adapter)
    root = Path(output_root)
    destinations = {rank: root / scene_id / f"rank{rank}" for rank in rank_values}
    for destination in destinations.values():
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"refusing to overwrite direct-rank adapter: {destination}")
        if (destination.resolve().is_relative_to(source.resolve())
                or source.resolve().is_relative_to(destination.resolve())):
            raise ValueError("direct-rank output and source adapter directories must be disjoint")
    config = json.loads((source / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("fan_in_fan_out", False):
        raise ValueError("direct-rank control requires standard linear LoRA")
    if config.get("use_dora") or config.get("use_rslora") or config.get("lora_bias") or config.get("modules_to_save"):
        raise ValueError("extra trainable parameters are not supported by this direct-rank control")
    if config.get("bias", "none") != "none":
        raise ValueError("trainable bias is not supported by this direct-rank control")
    deltas = adapter_deltas(source)
    if not deltas:
        raise ValueError("source adapter has no LoRA modules")
    states: dict[int, dict[str, torch.Tensor]] = {rank: {} for rank in rank_values}
    target_device = resolve_device(device)
    for key, delta in sorted(deltas.items()):
        if not bool(torch.isfinite(delta).all()):
            raise ValueError(f"non-finite source update in {key}")
        if max(rank_values) > min(delta.shape):
            raise ValueError(f"requested rank exceeds matrix dimensions in {key}")
        u, singular, vh = _svd(delta, target_device)
        prefix = key if key.startswith("base_model.model.") else f"base_model.model.{key}"
        for rank, state in states.items():
            state[f"{prefix}.lora_A.weight"] = vh[:rank].to(device="cpu", dtype=torch.bfloat16).contiguous()
            state[f"{prefix}.lora_B.weight"] = (u[:, :rank] * singular[:rank]).to(
                device="cpu", dtype=torch.bfloat16,
            ).contiguous()
    candidates = []
    for rank in rank_values:
        destination = destinations[rank]
        destination.mkdir(parents=True, exist_ok=False)
        save_file(states[rank], str(destination / "adapter_model.safetensors"), metadata={"format": "pt"})
        adapter_config = {**config, "r": rank, "lora_alpha": rank, "rank_pattern": {}, "alpha_pattern": {},
                          "lora_dropout": 0.0, "inference_mode": True, "use_rslora": False}
        (destination / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2, sort_keys=True) + "\n")
        candidates.append(Candidate(
            candidate_id=f"{scene_id}|D|direct_rank_svd|r{rank}", family="D", group_id=None,
            parameters={"mode": "direct_rank_svd", "rank": rank, "storage_dtype": "bfloat16", "projection_metric": "parameter"},
            full_adapter=str(destination.resolve()), materialized=adapter_deltas(destination),
            deployment_bytes=adapter_weight_bytes(destination),
        ))
    return candidates
