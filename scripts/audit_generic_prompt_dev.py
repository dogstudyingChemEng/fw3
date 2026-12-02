#!/usr/bin/env python3
"""Recompute generic-prompt dev metrics from saved predictions only."""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from scfc_lora.entity_set_metrics import compute_entity_set_metrics


DEFAULT_DIR = Path("artifacts/generative_conll2003_generic_prompt_corrected_dev_seed13")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _compare(audit: dict[str, Any], recorded: dict[str, Any]) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    for field in ("tp", "fp", "fn"):
        left = audit["entity_set"][field]
        right = recorded["entity_set"][field]
        if left != right:
            differences.append({"field": field, "audit": left, "recorded": right})
    for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
        left = float(audit["entity_set"][field])
        right = float(recorded["entity_set"][field])
        if abs(left - right) > 1e-12:
            differences.append({"field": field, "audit": left, "recorded": right, "absolute_difference": abs(left - right)})
    if audit["samples"] != recorded["samples"]:
        differences.append({"field": "samples", "audit": audit["samples"], "recorded": recorded["samples"]})
    return differences


def main() -> None:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    prediction_path = directory / "dev_predictions.jsonl"
    evaluation_path = directory / "evaluation.json"
    rows = _load_rows(prediction_path)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    recorded = evaluation["A_generic_prompt"]
    schema_types = rows[0].get("schema_types", []) if rows else []
    audit = compute_entity_set_metrics(rows, schema_types=schema_types)
    differences = _compare(audit, recorded)
    root = Path(__file__).resolve().parents[1]
    result = {
        "metric_name": "entity_set_f1",
        "prediction_file": str(prediction_path),
        "samples": len(rows),
        "audit": audit,
        "recorded_evaluation": recorded,
        "matches": not differences,
        "differences": differences,
        "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": f"{shlex.quote(sys.executable)} -m scripts.audit_generic_prompt_dev {shlex.quote(str(directory))}",
        "official_conll_span_f1": False,
    }
    (directory / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    evaluation["independent_audit"] = {
        "status": "complete",
        "matches": not differences,
        "comparison_path": str(directory / "comparison.json"),
        "differences": differences,
    }
    evaluation_path.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = directory / "REPORT.md"
    if report_path.exists():
        with report_path.open("a", encoding="utf-8") as handle:
            handle.write("\n- Independent saved-prediction audit matches recorded A metrics: `" + str(not differences) + "`.\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
