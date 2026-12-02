"""Audit and artifact persistence for every v3 admission."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .candidates import Candidate
from .pareto import domination_relations

OUTPUT_NAMES = ("candidate_results.json", "pareto_frontier.json", "scene_performance.json",
                "storage_accounting.json", "routing_results.json", "update_cost.json", "audit.json")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def write_artifacts(output_dir: str | Path, *, candidates: Sequence[Candidate | Mapping[str, Any]], frontier: Sequence[Mapping[str, Any]],
                    scene_performance: Mapping[str, Any], storage_accounting: Mapping[str, Any],
                    routing_results: Mapping[str, Any], update_cost: Mapping[str, Any], audit: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = [candidate.to_record() if isinstance(candidate, Candidate) else dict(candidate) for candidate in candidates]
    relations = domination_relations([row for row in records if "vector" in row]) if records and all("vector" in row for row in records) else {"dominates": {}, "dominated_by": {}}
    audit_record = {**dict(audit), "domination_relations": relations, "artifact_names": list(OUTPUT_NAMES)}
    values = {
        "candidate_results.json": {"candidates": records}, "pareto_frontier.json": {"frontier": list(frontier)},
        "scene_performance.json": scene_performance, "storage_accounting.json": storage_accounting,
        "routing_results.json": routing_results, "update_cost.json": update_cost, "audit.json": audit_record,
    }
    paths = {}
    for name, value in values.items():
        path = root / name
        write_json(path, value)
        paths[name] = path
    return paths
