#!/usr/bin/env python3
"""Independent audit of generative CoNLL entity-set metrics including types.

This audit reads only saved prediction JSONL and evaluation JSON files.  It
does not load a model and compares both micro and per-entity-type counts/F1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from scfc_lora.entity_set_metrics import compute_entity_set_metrics


EXPECTED = {"dev": 3250, "test": 3453}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _metric_block(value: Mapping[str, Any]) -> dict[str, Any]:
    source = value.get("entity_set") or value.get("micro") or value
    return {
        key: source.get(key, source.get({
            "entity_set_precision": "precision",
            "entity_set_recall": "recall",
            "entity_set_f1": "f1",
        }.get(key, key)))
        for key in ("tp", "fp", "fn", "entity_set_precision", "entity_set_recall", "entity_set_f1")
    }


def _compare_metrics(actual: Mapping[str, Any], recorded: Mapping[str, Any], expected_samples: int) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if actual.get("samples") != expected_samples:
        differences.append({"field": "samples", "audit": actual.get("samples"), "recorded_expected": expected_samples})
    recorded_micro = _metric_block(recorded)
    for field in ("tp", "fp", "fn"):
        if actual["entity_set"][field] != recorded_micro[field]:
            differences.append({"field": field, "audit": actual["entity_set"][field], "recorded": recorded_micro[field]})
    for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
        if abs(float(actual["entity_set"][field]) - float(recorded_micro[field])) > 1e-12:
            differences.append({"field": field, "audit": actual["entity_set"][field], "recorded": recorded_micro[field]})
    actual_types = actual.get("per_type", {})
    recorded_types = recorded.get("per_type", {})
    for entity_type in sorted(set(actual_types) | set(recorded_types)):
        a = _metric_block(actual_types.get(entity_type, {}))
        r = _metric_block(recorded_types.get(entity_type, {}))
        for field in ("tp", "fp", "fn"):
            if a[field] != r[field]:
                differences.append({"field": f"per_type.{entity_type}.{field}", "audit": a[field], "recorded": r[field]})
        for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
            if abs(float(a[field]) - float(r[field])) > 1e-12:
                differences.append({"field": f"per_type.{entity_type}.{field}", "audit": a[field], "recorded": r[field]})
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"audit output directory is non-empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = json.loads((args.artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
    splits: dict[str, Any] = {}
    all_matches = True
    for split, expected in EXPECTED.items():
        prediction_path = args.artifact_dir / f"{split}_predictions.jsonl"
        rows = _load_rows(prediction_path)
        schema_types = rows[0].get("schema_types", []) if rows else []
        actual = compute_entity_set_metrics(rows, schema_types=schema_types)
        recorded = evaluation.get(split, {})
        differences = _compare_metrics(actual, recorded, expected)
        all_matches &= not differences
        splits[split] = {
            "prediction_file": str(prediction_path),
            "audit": actual,
            "recorded": recorded,
            "matches": not differences,
            "differences": differences,
        }
    root = Path(__file__).resolve().parents[1]
    source_files = [root / "scfc_lora/entity_set_metrics.py", Path(__file__)]
    result = {
        "metric_name": "entity_set_f1",
        "official_conll_span_f1": False,
        "source_artifact": str(args.artifact_dir),
        "all_matches": all_matches,
        "splits": splits,
        "audit_source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
    }
    (args.output_dir / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Entity-set metric audit", "", "Metric: `entity_set_f1` (per-sample deduplicated `(text, type)` pairs); this is not official CoNLL span F1.", ""]
    for split in ("dev", "test"):
        item = splits[split]
        metric = item["audit"]["entity_set"]
        lines.extend([f"## {split}", "", f"- Samples: `{item['audit']['samples']}`", f"- TP/FP/FN: `{metric['tp']}/{metric['fp']}/{metric['fn']}`", f"- P/R/F1: `{metric['entity_set_precision']}/{metric['entity_set_recall']}/{metric['entity_set_f1']}`", f"- Micro and per-type match: `{item['matches']}`"])
        if item["differences"]:
            lines.extend(["", "```json", json.dumps(item["differences"], ensure_ascii=False, indent=2), "```"])
        lines.append("")
    (args.output_dir / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all_matches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
