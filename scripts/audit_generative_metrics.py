#!/usr/bin/env python3
"""Independently audit saved CoNLL2003 entity-set metrics.

The script reads only saved JSONL predictions and the historical evaluation
JSON. It never loads a model and does not call the training evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from scfc_lora.entity_set_metrics import compute_entity_set_metrics
from scfc_lora.generative import build_prompt


DEFAULT_ARTIFACT = Path("artifacts/generative_conll2003_schema_prompt_full_epoch3_seed13")
DEFAULT_OUTPUT = Path("artifacts/audits/generative_conll2003_schema_prompt_epoch3_seed13")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _historical_entity_set(historical: Mapping[str, Any]) -> dict[str, Any]:
    # Historical files used generic micro field names. This audit deliberately
    # renames them in its own output without changing those files.
    source = historical.get("entity_set") or historical.get("micro") or {}
    return {
        "tp": source.get("tp"),
        "fp": source.get("fp"),
        "fn": source.get("fn"),
        "entity_set_precision": source.get("entity_set_precision", source.get("precision")),
        "entity_set_recall": source.get("entity_set_recall", source.get("recall")),
        "entity_set_f1": source.get("entity_set_f1", source.get("f1")),
    }


def _compare(actual: Mapping[str, Any], historical: Mapping[str, Any], expected_samples: int) -> dict[str, Any]:
    differences = []
    if actual.get("samples") != expected_samples:
        differences.append({"field": "samples", "audit": actual.get("samples"), "historical_expected": expected_samples})
    historical_metrics = _historical_entity_set(historical)
    for field in ("tp", "fp", "fn"):
        if actual["entity_set"][field] != historical_metrics[field]:
            differences.append({"field": field, "audit": actual["entity_set"][field], "historical": historical_metrics[field]})
    for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
        left = float(actual["entity_set"][field])
        right = float(historical_metrics[field])
        if abs(left - right) > 1e-12:
            differences.append({"field": field, "audit": left, "historical": right, "absolute_difference": abs(left - right)})
    return {"matches": not differences, "differences": differences}


def _write_report(path: Path, result: Mapping[str, Any]) -> None:
    lines = [
        "# CoNLL2003 generative entity metric audit",
        "",
        "The audited metric is **entity_set_f1**: each sample is converted to a set of `(entity text, entity type)` pairs before TP/FP/FN aggregation.",
        "This is not the official CoNLL occurrence/span F1 and is not claimed to be directly comparable to official CoNLL paper scores.",
        "",
    ]
    for split in ("dev", "test"):
        item = result["splits"][split]
        metric = item["audit"]["entity_set"]
        comparison = item["comparison"]
        lines.extend(
            [
                f"## {split}",
                "",
                f"- Samples: `{item['audit']['samples']}`",
                f"- TP / FP / FN: `{metric['tp']} / {metric['fp']} / {metric['fn']}`",
                f"- entity_set_precision: `{metric['entity_set_precision']}`",
                f"- entity_set_recall: `{metric['entity_set_recall']}`",
                f"- entity_set_f1: `{metric['entity_set_f1']}`",
                f"- Matches historical evaluation: `{comparison['matches']}`",
            ]
        )
        if comparison["differences"]:
            lines.extend(["- Differences:", "", "```json", json.dumps(comparison["differences"], ensure_ascii=False, indent=2), "```"])
        lines.append("")
    lines.extend(
        [
            "## Audit-time metadata",
            "",
            "Prompt and source hashes below were computed during this audit. They do not assert that the original training run stored the same fields.",
            "",
            "```json",
            json.dumps(result["audit_time_metadata"], ensure_ascii=False, indent=2),
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"audit output directory is non-empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    historical = json.loads((args.artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
    split_specs = {
        "dev": (args.artifact_dir / "dev_predictions.jsonl", 3250),
        "test": (args.artifact_dir / "test_predictions.jsonl", 3453),
    }
    results: dict[str, Any] = {}
    first_row = None
    for split, (prediction_path, expected_samples) in split_specs.items():
        rows = _load_rows(prediction_path)
        if first_row is None and rows:
            first_row = rows[0]
        schema_types = rows[0].get("schema_types", []) if rows else []
        actual = compute_entity_set_metrics(rows, schema_types=schema_types)
        results[split] = {
            "prediction_file": str(prediction_path),
            "audit": actual,
            "historical": historical.get(split, {}),
            "comparison": _compare(actual, historical.get(split, {}), expected_samples),
        }

    root = Path(__file__).resolve().parents[1]
    source_files = [
        root / "scfc_lora/generative.py",
        root / "scfc_lora/generative_full.py",
        root / "scfc_lora/entity_set_metrics.py",
        root / "scripts/audit_generative_metrics.py",
    ]
    schema_types = (first_row or {}).get("schema_types", [])
    prompt_text = build_prompt((first_row or {}).get("text", ""), schema_types) if first_row else ""
    output = {
        "metric_name": "entity_set_f1",
        "metric_definition": "Per-sample set of (entity text, entity type) pairs; invalid JSON has no valid prediction and all gold pairs are FN.",
        "official_conll_span_f1": False,
        "source_artifact": str(args.artifact_dir),
        "splits": results,
        "audit_time_metadata": {
            "audit_time_only": True,
            "prompt_text": prompt_text,
            "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text else None,
            "entity_types": schema_types,
            "source_sha256": {str(path.relative_to(root)): _sha256(path) for path in source_files},
        },
    }
    (args.output_dir / "audit.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(args.output_dir / "AUDIT.md", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

