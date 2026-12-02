#!/usr/bin/env python3
"""Independent per-split/per-type audit for a Schema-conditioned run.

Only saved JSONL predictions and the saved evaluation are read.  No model is
loaded and no generation or training code is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from scfc_lora.entity_set_metrics import compute_entity_set_metrics


EXPECTED_COUNTS = {
    "conll2003": {"dev": 3250, "test": 3453},
    "scierc": {"dev": 275, "test": 551},
}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _historical_metric(source: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "tp": source.get("tp"),
        "fp": source.get("fp"),
        "fn": source.get("fn"),
        "entity_set_precision": source.get("entity_set_precision", source.get("precision")),
        "entity_set_recall": source.get("entity_set_recall", source.get("recall")),
        "entity_set_f1": source.get("entity_set_f1", source.get("f1")),
    }


def _compare(audit: Mapping[str, Any], recorded: Mapping[str, Any], expected_samples: int) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if audit.get("samples") != expected_samples:
        differences.append({"field": "samples", "audit": audit.get("samples"), "expected": expected_samples})
    recorded_micro = _historical_metric(recorded.get("entity_set") or recorded.get("micro") or {})
    for field in ("tp", "fp", "fn"):
        if audit["entity_set"][field] != recorded_micro[field]:
            differences.append({"scope": "micro", "field": field, "audit": audit["entity_set"][field], "recorded": recorded_micro[field]})
    for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
        left = float(audit["entity_set"][field])
        right = float(recorded_micro[field])
        if abs(left - right) > 1e-12:
            differences.append({"scope": "micro", "field": field, "audit": left, "recorded": right, "absolute_difference": abs(left - right)})
    recorded_types = recorded.get("per_type", {})
    for entity_type, audit_type in audit.get("per_type", {}).items():
        if entity_type not in recorded_types:
            differences.append({"scope": "per_type", "entity_type": entity_type, "field": "missing_recorded_type"})
            continue
        recorded_type = _historical_metric(recorded_types[entity_type])
        for field in ("tp", "fp", "fn"):
            if audit_type[field] != recorded_type[field]:
                differences.append({"scope": "per_type", "entity_type": entity_type, "field": field, "audit": audit_type[field], "recorded": recorded_type[field]})
        for field in ("entity_set_precision", "entity_set_recall", "entity_set_f1"):
            left = float(audit_type[field])
            right = float(recorded_type[field])
            if abs(left - right) > 1e-12:
                differences.append({"scope": "per_type", "entity_type": entity_type, "field": field, "audit": left, "recorded": right, "absolute_difference": abs(left - right)})
    return differences


def _raw_json_status(raw: str) -> tuple[bool, bool, list[dict[str, str]] | None]:
    """Recompute syntax/structure validity without importing evaluator code."""
    try:
        payload = json.loads(raw.strip())
    except (TypeError, json.JSONDecodeError):
        return False, False, None
    if not isinstance(payload, dict) or set(payload) != {"entities"} or not isinstance(payload["entities"], list):
        return True, False, None
    entities = payload["entities"]
    for item in entities:
        if not isinstance(item, dict) or set(item) != {"text", "type"}:
            return True, False, None
        if not isinstance(item["text"], str) or not isinstance(item["type"], str):
            return True, False, None
    return True, True, entities


def _audit_auxiliary(rows: list[dict[str, Any]], schema_types: list[str]) -> dict[str, Any]:
    syntax = structure = legal = predicted = grounded = empty = max_hit = 0
    invalid_schema = ungrounded = gold_nonempty_pred_empty = gold_empty_pred_nonempty = raw_empty = 0
    for row in rows:
        raw = row.get("raw_generation", "")
        syntax_ok, structure_ok, raw_entities = _raw_json_status(raw)
        syntax += int(syntax_ok)
        structure += int(structure_ok)
        parsed = row.get("parsed_prediction") if isinstance(row.get("parsed_prediction"), list) else []
        gold = {(str(x["text"]), str(x["type"])) for x in row.get("gold_entities") or []}
        pred = {(str(x["text"]), str(x["type"])) for x in parsed}
        predicted += len(parsed)
        legal += sum(str(x.get("type")) in schema_types for x in parsed)
        invalid_schema += sum(str(x.get("type")) not in schema_types for x in parsed)
        grounded += sum(str(x.get("text")) in str(row.get("text", "")) for x in parsed)
        ungrounded += sum(str(x.get("text")) not in str(row.get("text", "")) for x in parsed)
        empty += int(not pred)
        max_hit += int(bool(row.get("hit_max_new_tokens")))
        raw_empty += int(not str(raw).strip())
        gold_nonempty_pred_empty += int(bool(gold) and not bool(pred))
        gold_empty_pred_nonempty += int(not bool(gold) and bool(pred))
    n = len(rows)
    return {
        "json_syntax_valid_rate": syntax / n if n else 0.0,
        "json_structure_valid_rate": structure / n if n else 0.0,
        "schema_type_legal_rate": legal / predicted if predicted else 0.0,
        "grounding_rate": grounded / predicted if predicted else 0.0,
        "empty_prediction_rate": empty / n if n else 0.0,
        "gold_nonempty_pred_empty_count": gold_nonempty_pred_empty,
        "gold_empty_pred_nonempty_count": gold_empty_pred_nonempty,
        "raw_generation_empty_rate": raw_empty / n if n else 0.0,
        "max_length_hit_rate": max_hit / n if n else 0.0,
        "json_syntax_valid_count": syntax,
        "json_structure_valid_count": structure,
        "predicted_entity_count": predicted,
        "schema_legal_prediction_count": legal,
        "invalid_schema_type_count": invalid_schema,
        "grounded_prediction_count": grounded,
        "ungrounded_prediction_count": ungrounded,
        "empty_prediction_count": empty,
        "raw_generation_empty_count": raw_empty,
        "max_length_hit_count": max_hit,
    }


def _compare_auxiliary(audit: Mapping[str, Any], recorded: Mapping[str, Any]) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    float_fields = {
        "json_syntax_valid_rate", "json_structure_valid_rate", "schema_type_legal_rate",
        "grounding_rate", "empty_prediction_rate", "raw_generation_empty_rate", "max_length_hit_rate",
    }
    int_fields = {
        "json_syntax_valid_count", "json_structure_valid_count", "predicted_entity_count",
        "schema_legal_prediction_count", "invalid_schema_type_count", "grounded_prediction_count",
        "ungrounded_prediction_count", "empty_prediction_count", "raw_generation_empty_count",
        "max_length_hit_count", "gold_nonempty_pred_empty_count", "gold_empty_pred_nonempty_count",
    }
    for field in float_fields:
        if field not in recorded:
            continue
        if abs(float(audit[field]) - float(recorded[field])) > 1e-12:
            differences.append({"scope": "auxiliary", "field": field, "audit": audit[field], "recorded": recorded.get(field)})
    for field in int_fields:
        if field not in recorded:
            continue
        if int(audit[field]) != int(recorded[field]):
            differences.append({"scope": "auxiliary", "field": field, "audit": audit[field], "recorded": recorded.get(field)})
    return differences


def _write_report(path: Path, result: Mapping[str, Any], scene_id: str) -> None:
    lines = [
        f"# Schema-conditioned {scene_id} independent audit",
        "",
        "The audit recomputes per-sample deduplicated `(entity text, entity type)` set metrics directly from saved predictions. It is not official CoNLL span F1.",
        "",
    ]
    for split in ("dev", "test"):
        item = result["splits"][split]
        metric = item["audit"]["entity_set"]
        lines.extend(
            [
                f"## {split}",
                "",
                f"- Samples: `{item['audit']['samples']}`",
                f"- TP / FP / FN: `{metric['tp']} / {metric['fp']} / {metric['fn']}`",
                f"- Precision / Recall / F1: `{metric['entity_set_precision']} / {metric['entity_set_recall']} / {metric['entity_set_f1']}`",
                f"- Micro and per-type evaluation match: `{item['matches']}`",
                f"- Auxiliary evaluation match: `{item['auxiliary_matches']}`",
                "",
                "Per-type audit:",
                "```json",
                json.dumps(item["audit"]["per_type"], ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
        if item["differences"]:
            lines.extend(["Differences:", "```json", json.dumps(item["differences"], ensure_ascii=False, indent=2), "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", default="conll2003")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"audit output directory is non-empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = json.loads((args.artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "metric_name": "entity_set_f1",
        "official_conll_span_f1": False,
        "source_artifact": str(args.artifact_dir),
        "splits": {},
    }
    if args.scene_id not in EXPECTED_COUNTS:
        raise ValueError(f"unknown scene for audit: {args.scene_id}")
    for split, expected_samples in EXPECTED_COUNTS[args.scene_id].items():
        rows = _load_rows(args.artifact_dir / f"{split}_predictions.jsonl")
        schema_types = rows[0].get("schema_types", []) if rows else []
        audit = compute_entity_set_metrics(rows, schema_types=schema_types)
        auxiliary = _audit_auxiliary(rows, schema_types)
        recorded = evaluation[split]
        differences = _compare(audit, recorded, expected_samples)
        auxiliary_differences = _compare_auxiliary(auxiliary, recorded)
        result["splits"][split] = {
            "prediction_file": str(args.artifact_dir / f"{split}_predictions.jsonl"),
            "audit": audit,
            "recorded": recorded,
            "matches": not differences,
            "differences": differences,
            "auxiliary": auxiliary,
            "auxiliary_matches": not auxiliary_differences,
            "auxiliary_differences": auxiliary_differences,
        }
    result["matches"] = all(item["matches"] and item["auxiliary_matches"] for item in result["splits"].values())
    result["scene_id"] = args.scene_id
    result["audit_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output_dir / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(args.output_dir / "AUDIT.md", result, args.scene_id)
    print(json.dumps({"matches": result["matches"], "splits": {k: (v["matches"] and v["auxiliary_matches"]) for k, v in result["splits"].items()}}, ensure_ascii=False, indent=2))
    if not result["matches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
