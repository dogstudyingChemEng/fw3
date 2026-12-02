"""Formal v3 candidate generation, including isolation as a first-class family."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from scfc_select_v2.candidates import ETA_GRID
from .compute import make_candidates as _make_v2
from scfc_select_v2.lora_io import adapter_deltas, adapter_weight_bytes
from .storage import serialized_bytes


@dataclass
class Candidate:
    candidate_id: str
    family: str
    group_id: str | None
    parameters: dict[str, Any] = field(default_factory=dict)
    materialized: dict[str, torch.Tensor] | None = None
    scene_materialized: dict[str, dict[str, torch.Tensor]] | None = None
    coefficients: Any = None
    residual: Any = None
    full_adapter: str | None = None
    deployment_bytes: int = 0
    evaluation: dict[str, Any] | None = None
    full_evaluation: dict[str, Any] | None = None
    vector: Any = None

    @property
    def added_bytes(self) -> int:
        return self.deployment_bytes

    def to_record(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "family": self.family, "group_id": self.group_id,
            "parameters": self.parameters, "deployment_bytes": int(self.deployment_bytes),
            "coefficient_bytes": serialized_bytes(self.coefficients) if self.coefficients is not None else 0,
            "residual_bytes": serialized_bytes(self.residual) if self.residual is not None else 0,
            "full_adapter": self.full_adapter,
            "evaluation": self.evaluation,
            "full_dev_evaluation": self.full_evaluation,
            "vector": self.vector.to_record() if hasattr(self.vector, "to_record") else self.vector,
        }


def _shared_bytes(coefficients: Any, residual: Any, family: str, parameters: Mapping[str, Any]) -> int:
    # Include the family/shape metadata that a deployment loader needs.  This
    # is measured by the same serializer used by storage accounting.
    return serialized_bytes({"family": family, "parameters": dict(parameters),
                             "coefficients": coefficients, "residual": residual})


def isolation_candidate(scene_id: str, adapter_dir: str, *, group_id: str | None = None) -> Candidate:
    return Candidate(
        candidate_id=f"{scene_id}|D|isolation", family="D", group_id=group_id,
        parameters={"mode": "full_lora"}, full_adapter=str(adapter_dir),
        materialized=adapter_deltas(adapter_dir), deployment_bytes=adapter_weight_bytes(adapter_dir),
    )


def generate_candidates(group: Any, temporary_deltas: Mapping[str, torch.Tensor], phi_temporary: Mapping[str, torch.Tensor], bank: Any,
                        *, scene_id: str, isolation_adapter: str, include_families: Sequence[str] = ("A", "B", "C", "D"),
                        selected_eta: float | None = None) -> list[Candidate]:
    generated: list[Candidate] = []
    shared = [family for family in include_families if family in {"A", "B", "C"}]
    # Enumerate A for every eta. B/C use the eta selected from this A screen,
    # matching the v2 frozen 12-candidate group budget (4 A + 3 B + 5 C).
    if "A" in shared:
        for item in _make_v2(group, temporary_deltas, phi_temporary, bank, include_families=("A",)):
            generated.append(Candidate(
                candidate_id=item.candidate_id, family=item.family, group_id=item.group_id,
                parameters=dict(item.parameters), materialized=item.materialized,
                coefficients=item.coefficients, residual=item.residual,
                deployment_bytes=_shared_bytes(item.coefficients, item.residual, item.family, item.parameters),
            ))
    residual_families = tuple(family for family in shared if family in {"B", "C"})
    if residual_families and selected_eta is None:
        selected_eta = float(ETA_GRID[-1])
    for eta in (float(selected_eta),) if residual_families else ():
        for item in _make_v2(group, temporary_deltas, phi_temporary, bank,
                             include_families=residual_families, selected_eta=float(eta)):
            generated.append(Candidate(
                candidate_id=item.candidate_id, family=item.family, group_id=item.group_id,
                parameters=dict(item.parameters), materialized=item.materialized,
                coefficients=item.coefficients, residual=item.residual,
                deployment_bytes=_shared_bytes(item.coefficients, item.residual, item.family, item.parameters),
            ))
    if "D" in include_families:
        generated.append(isolation_candidate(scene_id, isolation_adapter, group_id=None))
    return sorted(generated, key=lambda item: item.candidate_id)


def generate_all_group_candidates(groups: Mapping[str, Any], temporary_deltas: Mapping[str, torch.Tensor],
                                  phi_temporary: Mapping[str, torch.Tensor], bank: Any, *, scene_id: str,
                                  isolation_adapter: str, include_families: Sequence[str] = ("A", "B", "C", "D"),
                                  selected_eta_by_group: Mapping[str, float] | None = None) -> list[Candidate]:
    """Enumerate every reusable group and add exactly one formal isolation candidate."""
    output: list[Candidate] = []
    shared = tuple(family for family in include_families if family in {"A", "B", "C"})
    for group_id in sorted(groups):
        output.extend(generate_candidates(groups[group_id], temporary_deltas, phi_temporary, bank,
                                          scene_id=scene_id, isolation_adapter=isolation_adapter,
                                          include_families=shared,
                                          selected_eta=None if selected_eta_by_group is None else selected_eta_by_group.get(group_id)))
    if "D" in include_families:
        output.append(isolation_candidate(scene_id, isolation_adapter))
    return sorted(output, key=lambda item: item.candidate_id)
