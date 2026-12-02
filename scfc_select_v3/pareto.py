"""Exact multi-objective selection for SCFC-Select v3.

Storage is minimized and every F1 coordinate is maximized.  There are no
quality or compression thresholds in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class EvaluationVector:
    deployment_bytes: int
    macro_f1: float
    micro_f1: float
    worst_f1: float
    old_scene_f1: Mapping[str, float] = field(default_factory=dict)
    old_scene_delta: Mapping[str, float] = field(default_factory=dict)

    @property
    def bytes(self) -> int:
        return self.deployment_bytes

    def to_record(self) -> dict[str, Any]:
        return {
            "deployment_bytes": int(self.deployment_bytes),
            "macro_f1": float(self.macro_f1),
            "micro_f1": float(self.micro_f1),
            "worst_f1": float(self.worst_f1),
            "old_scene_f1": {str(k): float(v) for k, v in sorted(self.old_scene_f1.items())},
            "old_scene_delta": {str(k): float(v) for k, v in sorted(self.old_scene_delta.items())},
        }


def _strictly_better(a: EvaluationVector, b: EvaluationVector) -> bool:
    return (
        a.deployment_bytes < b.deployment_bytes
        or a.macro_f1 > b.macro_f1
        or a.micro_f1 > b.micro_f1
        or a.worst_f1 > b.worst_f1
        or any(a.old_scene_f1.get(k, float("-inf")) > b.old_scene_f1.get(k, float("-inf"))
               for k in set(a.old_scene_f1) | set(b.old_scene_f1))
        or any(a.old_scene_delta.get(k, float("-inf")) > b.old_scene_delta.get(k, float("-inf"))
               for k in set(a.old_scene_delta) | set(b.old_scene_delta))
    )


def dominates(a: EvaluationVector, b: EvaluationVector) -> bool:
    """Return whether *a* Pareto-dominates *b* (bytes lower is better)."""
    no_worse = (
        a.deployment_bytes <= b.deployment_bytes
        and a.macro_f1 >= b.macro_f1
        and a.micro_f1 >= b.micro_f1
        and a.worst_f1 >= b.worst_f1
        and all(a.old_scene_f1.get(k, float("-inf")) >= b.old_scene_f1.get(k, float("-inf"))
                for k in set(a.old_scene_f1) | set(b.old_scene_f1))
        and all(a.old_scene_delta.get(k, float("-inf")) >= b.old_scene_delta.get(k, float("-inf"))
                for k in set(a.old_scene_delta) | set(b.old_scene_delta))
    )
    return no_worse and _strictly_better(a, b)


def domination_relations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ids = [str(record["candidate_id"]) for record in records]
    vectors = {str(record["candidate_id"]): record["vector"] for record in records}
    parsed = {key: vector if isinstance(vector, EvaluationVector) else EvaluationVector(**vector)
              for key, vector in vectors.items()}
    dominated_by: dict[str, list[str]] = {key: [] for key in ids}
    dominates_map: dict[str, list[str]] = {key: [] for key in ids}
    for left in ids:
        for right in ids:
            if left != right and dominates(parsed[left], parsed[right]):
                dominates_map[left].append(right)
                dominated_by[right].append(left)
    return {"dominates": dominates_map, "dominated_by": dominated_by}


def pareto_frontier(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return all non-dominated records, preserving deterministic candidate order."""
    rows = [dict(record) for record in records]
    parsed = {str(row["candidate_id"]): row["vector"] if isinstance(row["vector"], EvaluationVector)
              else EvaluationVector(**row["vector"]) for row in rows}
    output = []
    for row in rows:
        cid = str(row["candidate_id"])
        if not any(other != cid and dominates(parsed[other], parsed[cid]) for other in parsed):
            row["vector"] = parsed[cid].to_record()
            output.append(row)
    return sorted(output, key=lambda row: (int(row["vector"]["deployment_bytes"]), str(row["candidate_id"])))


def select_from_frontier(frontier: Sequence[Mapping[str, Any]], policy: str | None = None) -> dict[str, Any] | None:
    """Apply an explicit business preference after retaining the complete frontier."""
    if not frontier:
        return None
    if policy in (None, "frontier"):
        return None
    rows = list(frontier)
    if policy == "storage_first":
        return min(rows, key=lambda row: (row["vector"]["deployment_bytes"], -row["vector"]["micro_f1"], row["candidate_id"]))
    if policy == "accuracy_first":
        return max(rows, key=lambda row: (row["vector"]["worst_f1"], row["vector"]["micro_f1"], -row["vector"]["deployment_bytes"], row["candidate_id"]))
    raise ValueError(f"unknown deployment policy: {policy}")

pareto_dominates = dominates
compute_pareto_frontier = pareto_frontier
