"""Versioned dictionary consolidation with hard constraints and rollback.

Trigger: at least two accepted scenes have residual atoms in the same adapted
module whose signature cosine magnitude is at least 0.95.  Negatively
correlated atoms are sign-aligned before the joint fit.  The joint fit stacks
the aligned residuals with equal scene weights and takes the rank-1 SVD of the
resulting matrix; per-scene coefficients are then re-fitted by the caller.

A candidate is accepted only if it satisfies the old-scene retention limits,
reaches the new-scene target, and strictly lowers deployment bytes.  Otherwise
the parent dictionary version is kept (rollback).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


@dataclass
class ConsolidationCandidate:
    candidate_id: str
    new_f1: float
    old_f1_drops: Sequence[float]  # positive F1 drops (old current - old candidate)
    current_cost: int
    candidate_cost: int
    consistency_loss: float = 0.0
    version_change: tuple[int, int] = (0, 0)  # (new/changed atoms, affected scenes)


def candidate_utility(
    candidate: ConsolidationCandidate,
    current_new_f1: float,
    mu: float = 0.01,
    lambda_old: float = 1.0,
    lambda_cons: float = 0.0,
    *,
    temporary_lora_bytes: int | None = None,
) -> tuple[float, float, float]:
    delta = float(candidate.new_f1) - float(current_new_f1)
    drops = [max(0.0, float(value)) for value in candidate.old_f1_drops]
    old_loss = sum(drops) / len(drops) if drops else 0.0
    denominator = int(temporary_lora_bytes) if temporary_lora_bytes else max(1, candidate.current_cost)
    cost_delta = (candidate.candidate_cost - candidate.current_cost) / max(1, denominator)
    utility = delta - lambda_old * old_loss - mu * cost_delta - lambda_cons * float(candidate.consistency_loss)
    return utility, old_loss, cost_delta


def hard_constraints_pass(
    candidate: ConsolidationCandidate,
    *,
    old_mean_limit: float = 0.005,
    old_worst_limit: float = 0.01,
    target_new: float | None = None,
) -> tuple[bool, str]:
    if candidate.candidate_cost >= candidate.current_cost:
        return False, "deployment_cost_not_strictly_lower"
    if target_new is not None and candidate.new_f1 < target_new:
        return False, "target_new_not_reached"
    drops = [max(0.0, float(value)) for value in candidate.old_f1_drops]
    if drops:
        if sum(drops) / len(drops) > old_mean_limit:
            return False, "old_mean_drop"
        if max(drops) > old_worst_limit:
            return False, "old_worst_drop"
    return True, "ok"


def select_candidate(
    candidates: Sequence[ConsolidationCandidate],
    current_new_f1: float,
    old_mean_limit: float = 0.005,
    old_worst_limit: float = 0.01,
    *,
    target_new: float | None = None,
    temporary_lora_bytes: int | None = None,
    **kwargs: Any,
) -> ConsolidationCandidate | None:
    valid: list[tuple[float, ConsolidationCandidate, float, float]] = []
    for candidate in candidates:
        passed, _ = hard_constraints_pass(
            candidate,
            old_mean_limit=old_mean_limit,
            old_worst_limit=old_worst_limit,
            target_new=target_new,
        )
        if not passed:
            continue
        utility, old_loss, cost_delta = candidate_utility(
            candidate,
            current_new_f1,
            temporary_lora_bytes=temporary_lora_bytes,
            **kwargs,
        )
        valid.append((utility, candidate, old_loss, cost_delta))
    if not valid:
        return None
    valid.sort(
        key=lambda item: (
            -item[0],
            item[1].candidate_cost,
            item[1].version_change[0],
            item[1].version_change[1],
            item[1].candidate_id,
        )
    )
    return valid[0][1]


# ---------------------------------------------------------------------------
# Trigger detection and joint rank-1 fit
# ---------------------------------------------------------------------------
@dataclass
class ResidualRef:
    scene_id: str
    module_key: str
    atom_id: str
    u: torch.Tensor
    v: torch.Tensor
    sigma: float
    signature: np.ndarray
    index: int = 0


def signature_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-20:
        return 0.0
    return float(np.dot(a, b) / denominator)


def aligned_atom(atom: ResidualRef, reference_signature: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Flip the singular vector and coefficient sign when negatively correlated."""
    if signature_cosine(atom.signature, reference_signature) < 0:
        return -atom.u.float(), atom.v.float(), -float(atom.sigma)
    return atom.u.float(), atom.v.float(), float(atom.sigma)


def find_consolidation_candidates(
    residuals: Sequence[ResidualRef],
    *,
    threshold: float = 0.95,
    min_scenes: int = 2,
) -> list[dict[str, Any]]:
    """Deterministic connected groups of same-module residual atoms across scenes."""
    by_module: dict[str, list[ResidualRef]] = {}
    for atom in residuals:
        by_module.setdefault(atom.module_key, []).append(atom)
    output: list[dict[str, Any]] = []
    for module_key in sorted(by_module):
        atoms = by_module[module_key]
        parent = list(range(len(atoms)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                if atoms[i].scene_id == atoms[j].scene_id:
                    continue
                if abs(signature_cosine(atoms[i].signature, atoms[j].signature)) >= threshold:
                    union(i, j)
        groups: dict[int, list[ResidualRef]] = {}
        for index, atom in enumerate(atoms):
            groups.setdefault(find(index), []).append(atom)
        for root in sorted(groups):
            group = groups[root]
            scenes = sorted({atom.scene_id for atom in group})
            if len(scenes) < min_scenes:
                continue
            # One atom per scene: the highest-sigma atom in that scene.
            selected: list[ResidualRef] = []
            for scene in scenes:
                options = [atom for atom in group if atom.scene_id == scene]
                selected.append(max(options, key=lambda atom: (abs(atom.sigma), atom.atom_id)))
            selected = sorted(selected, key=lambda atom: atom.scene_id)
            candidate_id = "|".join(f"{atom.scene_id}:{atom.atom_id}" for atom in selected)
            output.append(
                {
                    "candidate_id": f"{module_key}::{candidate_id}",
                    "module_key": module_key,
                    "atoms": selected,
                    "scenes": scenes,
                }
            )
    return sorted(output, key=lambda item: item["candidate_id"])


def joint_rank1_fit(atoms: Sequence[ResidualRef]) -> dict[str, Any]:
    """Equal-scene-weight stack, rank-1 SVD, and per-scene projected coefficients."""
    if len(atoms) < 2:
        raise ValueError("joint fit requires at least two scenes")
    reference = atoms[0].signature
    aligned: list[tuple[ResidualRef, torch.Tensor, torch.Tensor, float]] = []
    flips: dict[str, bool] = {}
    for atom in atoms:
        u, v, sigma = aligned_atom(atom, reference)
        flips[atom.atom_id] = bool(signature_cosine(atom.signature, reference) < 0)
        aligned.append((atom, u, v, sigma))
    matrices = [sigma * torch.outer(u, v) for _, u, v, sigma in aligned]
    joined = torch.stack(matrices, dim=0).mean(dim=0)
    u_new, s_new, vh_new = torch.linalg.svd(joined.float(), full_matrices=False)
    u_new = u_new[:, 0].contiguous()
    v_new = vh_new[0, :].contiguous()
    sigma_new = float(s_new[0].item())
    shared = torch.outer(u_new, v_new)
    coefficients = {
        atom.atom_id: float(torch.sum(matrix * shared).item()) for (atom, *_), matrix in zip(aligned, matrices)
    }
    added_bytes = 4 * (u_new.numel() + v_new.numel())
    removed_bytes = sum(4 * (atom.u.numel() + atom.v.numel() + 1) for atom in atoms)
    return {
        "u": u_new,
        "v": v_new,
        "sigma": sigma_new,
        "coefficients": coefficients,
        "sign_flips": flips,
        "scenes": [atom.scene_id for atom in atoms],
        "added_bytes": added_bytes,
        "removed_bytes": removed_bytes,
        "net_byte_change": added_bytes - removed_bytes,
    }


def rollback(parent_version: str, candidate_id: str, reason: str) -> dict[str, Any]:
    return {
        "action": "rollback",
        "kept_version": parent_version,
        "rejected_candidate": candidate_id,
        "reason": reason,
    }
