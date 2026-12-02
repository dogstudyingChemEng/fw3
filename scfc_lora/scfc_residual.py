"""SCFC residual candidate construction and frozen acceptance rules.

The residual is always taken after the currently fitted coefficient-only state:
``T_s - D C - R_selected``.  When a residual candidate is considered, the
coefficients are refitted against ``Phi(T_s - R_selected)`` (the target is
reduced by every selected residual signature).  Acceptance uses the frozen
rules A/B and the low-sharing fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


@dataclass
class ResidualAtom:
    atom_id: str
    module_key: str
    u: torch.Tensor
    v: torch.Tensor
    sigma: float
    signature: np.ndarray | None = None  # signature of the unit atom
    signature_norm: float = 0.0
    origin_scene: str = ""
    index: int = 0

    def delta(self) -> torch.Tensor:
        return float(self.sigma) * torch.outer(self.u.float(), self.v.float())

    def component_bytes(self) -> int:
        return 4 * (self.u.numel() + self.v.numel() + 1)

    def scaled_signature(self) -> np.ndarray | None:
        if self.signature is None:
            return None
        return self.signature.astype(np.float32) * float(self.sigma)

    def scaled_signature_norm(self) -> float:
        return float(abs(self.sigma) * self.signature_norm)


def decompose_residual_atoms(
    residual_by_module: Mapping[str, torch.Tensor],
    *,
    scene_id: str,
    r_max: int = 4,
    threshold: float = 1e-8,
) -> dict[str, list[ResidualAtom]]:
    """Top-``r_max`` rank-1 components of every module's current residual."""
    output: dict[str, list[ResidualAtom]] = {}
    for module_key, residual in residual_by_module.items():
        u, s, vh = torch.linalg.svd(residual.float(), full_matrices=False)
        valid = int((s > threshold).sum().item())
        keep = min(r_max, valid)
        atoms: list[ResidualAtom] = []
        for index in range(keep):
            atoms.append(
                ResidualAtom(
                    atom_id=f"{scene_id}|{module_key}|{index}",
                    module_key=module_key,
                    u=u[:, index].contiguous(),
                    v=vh[index, :].contiguous(),
                    sigma=float(s[index].item()),
                    origin_scene=scene_id,
                    index=index,
                )
            )
        output[module_key] = atoms
    return output


def attach_signatures(
    atoms_by_module: Mapping[str, Sequence[ResidualAtom]],
    signatures_by_atom_id: Mapping[str, np.ndarray],
) -> None:
    for atoms in atoms_by_module.values():
        for atom in atoms:
            if atom.atom_id not in signatures_by_atom_id:
                raise KeyError(f"missing signature for {atom.atom_id}")
            atom.signature = np.asarray(signatures_by_atom_id[atom.atom_id], dtype=np.float32)
            atom.signature_norm = float(np.linalg.norm(atom.signature))


def global_candidate_order(atoms_by_module: Mapping[str, Sequence[ResidualAtom]]) -> list[ResidualAtom]:
    """Global descending ``||Phi(scaled residue)||`` with deterministic ties."""
    candidates = [atom for atoms in atoms_by_module.values() for atom in atoms]
    return sorted(
        candidates,
        key=lambda atom: (-atom.scaled_signature_norm(), atom.module_key, atom.atom_id),
    )


def residual_deltas(
    atoms: Sequence[ResidualAtom], module_keys: Sequence[str]
) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for module_key in module_keys:
        total = None
        for atom in atoms:
            if atom.module_key != module_key:
                continue
            delta = atom.delta()
            total = delta if total is None else total + delta
        output[module_key] = total
    return output


def residual_signature_sum(
    atoms: Sequence[ResidualAtom], module_keys: Sequence[str]
) -> dict[str, np.ndarray]:
    output = {key: np.zeros(65536, dtype=np.float32) for key in module_keys}
    for atom in atoms:
        scaled = atom.scaled_signature()
        if scaled is None:
            raise ValueError(f"atom {atom.atom_id} has no signature")
        output[atom.module_key] = output[atom.module_key] + scaled
    return output


def reduced_target_signatures(
    target_signatures: Mapping[str, np.ndarray],
    residual_atoms: Sequence[ResidualAtom],
    module_keys: Sequence[str],
) -> dict[str, np.ndarray]:
    subtracted = residual_signature_sum(residual_atoms, module_keys)
    return {key: target_signatures[key].astype(np.float32) - subtracted[key] for key in module_keys}


def full_residual_state(
    temporary_deltas: Mapping[str, torch.Tensor],
    *,
    max_rank: int = 8,
    relative_threshold: float = 1e-6,
) -> tuple[dict[str, torch.Tensor], list[ResidualAtom]]:
    """C = 0 and R = T (explicit full-residual / low-sharing fallback)."""
    atoms: list[ResidualAtom] = []
    for module_key, delta in temporary_deltas.items():
        u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
        cutoff = max(1e-8, relative_threshold * float(s[0].item()) if s.numel() else 1e-8)
        keep = min(int((s > cutoff).sum().item()), max_rank)
        for index in range(keep):
            atoms.append(
                ResidualAtom(
                    atom_id=f"full|{module_key}|{index}",
                    module_key=module_key,
                    u=u[:, index].contiguous(),
                    v=vh[index, :].contiguous(),
                    sigma=float(s[index].item()),
                    origin_scene="full",
                    index=index,
                )
            )
    return {key: torch.zeros_like(delta) for key, delta in temporary_deltas.items()}, atoms


@dataclass
class AcceptanceDecision:
    accepted: bool
    rule: str | None
    gain: float
    relative_cost: float
    reached_target: bool
    reason: str


def acceptance_decision(
    candidate_f1: float,
    previous_f1: float,
    target_new: float,
    candidate_bytes: int,
    full_lora_bytes: int,
    *,
    mu: float = 0.01,
    threshold: float = 0.001,
) -> AcceptanceDecision:
    gain = float(candidate_f1) - float(previous_f1)
    relative_cost = float(candidate_bytes) / max(1, int(full_lora_bytes))
    reached_target = float(candidate_f1) >= float(target_new)
    rule_a = reached_target and gain > 0
    rule_b = (gain - mu * relative_cost) >= threshold
    if rule_a:
        return AcceptanceDecision(True, "A", gain, relative_cost, reached_target, "target_reached_with_positive_gain")
    if rule_b:
        return AcceptanceDecision(True, "B", gain, relative_cost, reached_target, "cost_adjusted_gain")
    return AcceptanceDecision(False, None, gain, relative_cost, reached_target, "gain_below_rule")


def fixed_rank_candidates(
    atoms_by_module: Mapping[str, Sequence[ResidualAtom]], per_module: int = 2
) -> list[ResidualAtom]:
    """Top-``per_module`` residual components per module, in deterministic order."""
    selected: list[ResidualAtom] = []
    for module_key in sorted(atoms_by_module):
        atoms = sorted(atoms_by_module[module_key], key=lambda atom: -atom.sigma)[:per_module]
        selected.extend(atoms)
    return selected


@dataclass
class ResidualState:
    coefficients: dict[str, torch.Tensor]
    residual_atoms: list[ResidualAtom] = field(default_factory=list)
    fallback: bool = False
    target_reached: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)

    def residual_bytes(self) -> int:
        return sum(atom.component_bytes() for atom in self.residual_atoms)


def full_lora_bytes(deltas: Mapping[str, torch.Tensor], rank: int = 8) -> int:
    """Bytes of the temporary PEFT LoRA matrices (A and B per module)."""
    total = 0
    for delta in deltas.values():
        out_features, in_features = delta.shape
        total += 4 * rank * (out_features + in_features)
    return total
