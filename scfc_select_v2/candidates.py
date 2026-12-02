"""Candidate construction for SCFC-Select v2.

Families (frozen order and grids):

A. coefficient-only: FISTA L1 over the fixed group dictionary signatures.
B. joint low-rank: one-shot per-module rank-r SVD of E = T - D C, then refit C.
C. structured block-sparse: 16x16 blocks of the same E ranked globally by
   Frobenius norm, then refit C.
D. isolation is represented by a full temporary LoRA and is not a shared
   candidate.

No test data is used anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.scfc_projection import fista_lasso_gram

from .signatures import SignatureBank
from .state import (
    BlockSparseResidual,
    GroupState,
    LowRankResidual,
    coefficient_deployment_bytes,
)

ETA_GRID = (1e-6, 1e-5, 1e-4, 1e-3)
RANK_GRID = (1, 2, 4)
BLOCK_BUDGETS = (0.01, 0.05, 0.10, 0.25, 0.50)
BLOCK_SIZE = 16


def ensure_group_signatures(group: GroupState, bank: SignatureBank) -> None:
    missing = [module for module in group.modules.values() if module.signatures is None]
    for module in missing:
        module.signatures = bank.atom_signatures(module.module_key, module.u, module.vh).cpu()


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().to(torch.bfloat16).contiguous()


def fit_coefficients(
    group: GroupState,
    phi_by_module: Mapping[str, torch.Tensor],
    eta: float,
    *,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Per-module FISTA L1 over normalized atom signatures; BF16 physical coefficients."""
    output: dict[str, torch.Tensor] = {}
    for module_key, module in sorted(group.modules.items()):
        signatures = module.signature_matrix().float()
        norms = torch.linalg.norm(signatures, dim=1)
        if bool((norms <= 1e-20).any()):
            raise ValueError(f"zero atom signature in {module_key}")
        psi = (signatures / norms.unsqueeze(1)).T.contiguous()  # [features, atoms]
        target = phi_by_module[module_key].float().reshape(-1)
        result = fista_lasso_gram(target, psi, float(eta), max_iter=max_iter, tol=tol)
        physical = result.coefficients / norms
        physical = torch.where(physical.abs() > 1e-12, physical, torch.zeros_like(physical))
        output[module_key] = _bf16(physical)
    return output


def reduced_target_signatures(
    phi_by_module: Mapping[str, torch.Tensor],
    residual: LowRankResidual | BlockSparseResidual,
    modules: Sequence[str],
    bank: SignatureBank,
) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for module_key in modules:
        phi_residual = bank.signature_for_delta(module_key, residual.delta(module_key))
        output[module_key] = phi_by_module[module_key].float() - phi_residual.float()
    return output


def joint_low_rank_residual(e_by_module: Mapping[str, torch.Tensor], rank: int) -> LowRankResidual:
    modules: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for module_key, error in sorted(e_by_module.items()):
        u, s, vh = torch.linalg.svd(error.float(), full_matrices=False)
        keep = min(int(rank), int(s.numel()), int((s > 1e-12).sum().item()))
        keep = max(keep, 0)
        if keep == 0:
            modules[module_key] = (
                torch.zeros(error.shape[0], 0, dtype=torch.bfloat16),
                torch.zeros(0, dtype=torch.bfloat16),
                torch.zeros(0, error.shape[1], dtype=torch.bfloat16),
            )
        else:
            modules[module_key] = (
                _bf16(u[:, :keep]),
                _bf16(s[:keep]),
                _bf16(vh[:keep, :]),
            )
    return LowRankResidual(modules)


def _block_norms(error: torch.Tensor) -> torch.Tensor:
    out_features, in_features = error.shape
    if out_features % BLOCK_SIZE or in_features % BLOCK_SIZE:
        raise ValueError("module dimensions must be divisible by 16")
    view = error.float().reshape(out_features // BLOCK_SIZE, BLOCK_SIZE, in_features // BLOCK_SIZE, BLOCK_SIZE)
    return torch.linalg.norm(view, dim=(1, 3)).reshape(-1)


def block_sparse_residual(e_by_module: Mapping[str, torch.Tensor], budget: float) -> BlockSparseResidual:
    ranked: list[tuple[float, str, int, torch.Tensor, torch.Tensor]] = []
    for module_key, error in sorted(e_by_module.items()):
        norms = _block_norms(error)
        n_cols = error.shape[1] // BLOCK_SIZE
        view = error.float().reshape(error.shape[0] // BLOCK_SIZE, BLOCK_SIZE, n_cols, BLOCK_SIZE)
        for flat_index in range(norms.numel()):
            row = flat_index // n_cols
            col = flat_index % n_cols
            ranked.append(
                (
                    float(norms[flat_index].item()),
                    module_key,
                    int(flat_index),
                    view[row, :, col, :].detach().clone(),
                    error,
                )
            )
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    total = len(ranked)
    keep = int(budget * total)
    if keep <= 0:
        keep = 1 if total and budget > 0 else 0
    selected = ranked[:keep]
    modules: dict[str, dict[str, Any]] = {}
    for module_key, error in sorted(e_by_module.items()):
        entries = [entry for entry in selected if entry[1] == module_key]
        if not entries:
            modules[module_key] = {
                "shape": tuple(error.shape),
                "indices": torch.zeros(0, dtype=torch.long),
                "values": torch.zeros(0, BLOCK_SIZE, BLOCK_SIZE, dtype=torch.bfloat16),
            }
            continue
        indices = torch.tensor([entry[2] for entry in entries], dtype=torch.long)
        values = torch.stack([entry[3] for entry in selected if entry[1] == module_key], dim=0)
        modules[module_key] = {
            "shape": tuple(error.shape),
            "indices": indices,
            "values": _bf16(values),
        }
    return BlockSparseResidual(modules, block_size=BLOCK_SIZE)


@dataclass
class Candidate:
    candidate_id: str
    family: str
    group_id: str
    parameters: dict[str, Any]
    coefficients: dict[str, torch.Tensor]
    residual: LowRankResidual | BlockSparseResidual | None
    added_bytes: int
    eta: float
    materialized: dict[str, torch.Tensor] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "family": self.family,
            "group_id": self.group_id,
            "parameters": self.parameters,
            "eta": self.eta,
            "added_bytes": int(self.added_bytes),
            "coefficient_bytes": coefficient_deployment_bytes(self.coefficients),
            "residual_bytes": 0 if self.residual is None else int(self.residual.deployment_bytes()),
            "residual_ranks": self.residual.ranks() if isinstance(self.residual, LowRankResidual) else None,
            "residual_blocks": self.residual.block_counts() if isinstance(self.residual, BlockSparseResidual) else None,
        }


def materialize_candidate(group: GroupState, coefficients: Mapping[str, torch.Tensor],
                          residual: LowRankResidual | BlockSparseResidual | None) -> dict[str, torch.Tensor]:
    deltas: dict[str, torch.Tensor] = {}
    for module_key, module in sorted(group.modules.items()):
        value = module.delta(coefficients[module_key])
        if residual is not None:
            value = value + residual.delta(module_key)
        deltas[module_key] = value
    return deltas


def make_candidates(
    group: GroupState,
    temporary_deltas: Mapping[str, torch.Tensor],
    phi_temporary: Mapping[str, torch.Tensor],
    bank: SignatureBank,
    *,
    include_families: Sequence[str] = ("A", "B", "C"),
    selected_eta: float | None = None,
) -> list[Candidate]:
    """Generate A/B/C candidates.  The caller screens and byte-sorts them.

    A candidates are generated for every eta.  B/C candidates require the eta
    selected on the dev screening subset (``selected_eta``) so that only the
    frozen selected-eta branch is generated.
    """
    ensure_group_signatures(group, bank)
    candidates: list[Candidate] = []
    fits: dict[float, dict[str, torch.Tensor]] = {}
    if "A" in include_families:
        for eta in ETA_GRID:
            coefficients = fit_coefficients(group, phi_temporary, eta)
            materialized = materialize_candidate(group, coefficients, None)
            candidates.append(
                Candidate(
                    candidate_id=f"{group.group_id}|A|eta{eta:g}",
                    family="A",
                    group_id=group.group_id,
                    parameters={"eta": eta},
                    coefficients=coefficients,
                    residual=None,
                    added_bytes=coefficient_deployment_bytes(coefficients),
                    eta=eta,
                    materialized=materialized,
                )
            )
            fits[eta] = coefficients
    if "B" in include_families or "C" in include_families:
        if selected_eta is None:
            raise ValueError("selected_eta is required for B/C candidates")
        fits = {float(selected_eta): fit_coefficients(group, phi_temporary, float(selected_eta))}
    for eta, coefficients in fits.items():
        if "B" in include_families:
            base = materialize_candidate(group, coefficients, None)
            error = {key: temporary_deltas[key].float() - base[key].float() for key in base}
            for rank in RANK_GRID:
                residual = joint_low_rank_residual(error, rank)
                reduced = reduced_target_signatures(phi_temporary, residual, list(group.modules), bank)
                refit = fit_coefficients(group, reduced, eta)
                materialized = materialize_candidate(group, refit, residual)
                added = coefficient_deployment_bytes(refit) + residual.deployment_bytes()
                candidates.append(
                    Candidate(
                        candidate_id=f"{group.group_id}|B|eta{eta:g}|r{rank}",
                        family="B",
                        group_id=group.group_id,
                        parameters={"eta": eta, "rank": rank},
                        coefficients=refit,
                        residual=residual,
                        added_bytes=added,
                        eta=eta,
                        materialized=materialized,
                    )
                )
        if "C" in include_families:
            base = materialize_candidate(group, coefficients, None)
            error = {key: temporary_deltas[key].float() - base[key].float() for key in base}
            for budget in BLOCK_BUDGETS:
                residual = block_sparse_residual(error, budget)
                reduced = reduced_target_signatures(phi_temporary, residual, list(group.modules), bank)
                refit = fit_coefficients(group, reduced, eta)
                materialized = materialize_candidate(group, refit, residual)
                added = coefficient_deployment_bytes(refit) + residual.deployment_bytes()
                candidates.append(
                    Candidate(
                        candidate_id=f"{group.group_id}|C|eta{eta:g}|b{budget:g}",
                        family="C",
                        group_id=group.group_id,
                        parameters={"eta": eta, "budget": budget},
                        coefficients=refit,
                        residual=residual,
                        added_bytes=added,
                        eta=eta,
                        materialized=materialized,
                    )
                )
    return candidates


def residuals_cosine(
    group: GroupState,
    scenes: Mapping[str, Any],
    *,
    threshold: float = 0.95,
) -> list[dict[str, Any]]:
    """Merged-trigger scan: same-module flattened residual cosine across scenes."""
    triggers: list[dict[str, Any]] = []
    scene_ids = [scene_id for scene_id, scene in scenes.items() if scene.group_id == group.group_id]
    for module_key in sorted(group.modules):
        vectors: dict[str, torch.Tensor] = {}
        for scene_id in scene_ids:
            scene = scenes[scene_id]
            if scene.residual is None:
                continue
            vectors[scene_id] = scene.residual.delta(module_key).float().reshape(-1)
        ids = sorted(vectors)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = vectors[ids[i]], vectors[ids[j]]
                denominator = float(a.norm() * b.norm())
                cosine = 0.0 if denominator <= 1e-20 else float(torch.dot(a, b) / denominator)
                if abs(cosine) >= threshold:
                    triggers.append(
                        {
                            "module_key": module_key,
                            "scenes": [ids[i], ids[j]],
                            "cosine": cosine,
                            "abs_cosine": abs(cosine),
                        }
                    )
    return triggers
