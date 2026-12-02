#!/usr/bin/env python3
"""Independent audit for a Prompt-free span run using saved JSONL only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from scfc_lora.span_metrics import compute_span_metrics


def _compare(a: dict[str, Any], b: dict[str, Any], fields: list[str], tol: float = 1e-12) -> list[dict[str, Any]]:
    diffs = []
    for field in fields:
        av, bv = a.get(field), b.get(field)
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            same = abs(float(av) - float(bv)) <= tol
        else:
            same = av == bv
        if not same:
            diffs.append({"field": field, "audit": av, "recorded": bv})
    return diffs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"non-empty audit directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = json.loads((args.artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
    result = {"metric_name": "exact_span_multiset_micro_f1", "official_span_f1": False, "artifact_dir": str(args.artifact_dir), "splits": {}}
    for split in ("dev", "test"):
        if not (args.artifact_dir / f"{split}_predictions.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (args.artifact_dir / f"{split}_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        types = rows[0].get("schema_types", []) if rows else []
        audit = compute_span_metrics(rows, types)
        recorded = evaluation.get(split) or {}
        diffs = []
        diffs += [{"scope": "span_multiset", **d} for d in _compare(audit["span_multiset"], recorded.get("span_multiset", {}), ["tp", "fp", "fn", "precision", "recall", "f1"])]
        diffs += [{"scope": "entity_set", **d} for d in _compare(audit["entity_set"], recorded.get("entity_set", {}), ["tp", "fp", "fn", "precision", "recall", "f1"])]
        recorded_types = recorded.get("per_type", {})
        for typ, recorded_value in recorded_types.items():
            if typ not in audit["per_type"]:
                diffs.append({"scope": "per_type", "type": typ, "field": "missing"})
            else:
                diffs += [{"scope": "per_type", "type": typ, **d} for d in _compare(audit["per_type"][typ], recorded_value, ["tp", "fp", "fn", "precision", "recall", "f1"])]
        aux_fields = ["json_syntax_valid_rate", "json_structure_valid_rate", "schema_type_legal_rate", "grounding_rate", "empty_prediction_rate", "gold_nonempty_pred_empty_count", "gold_empty_pred_nonempty_count", "raw_generation_empty_rate", "max_length_hit_rate"]
        diffs += [{"scope": "auxiliary", **d} for d in _compare(audit, recorded, aux_fields)]
        result["splits"][split] = {"samples": len(rows), "audit": audit, "recorded": recorded, "matches": not diffs, "differences": diffs}
    result["matches"] = all(item["matches"] for item in result["splits"].values())
    result["audit_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output_dir / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Independent Prompt-free span audit", "", "The audit reads saved prediction JSONL and recomputes exact-span multiset, entity-set, per-type, and auxiliary metrics.", ""]
    for split, item in result["splits"].items():
        m = item["audit"]["span_multiset"]
        lines += [f"## {split}", "", f"- Samples: `{item['samples']}`", f"- TP/FP/FN: `{m['tp']}/{m['fp']}/{m['fn']}`", f"- P/R/F1: `{m['precision']}/{m['recall']}/{m['f1']}`", f"- All fields match: `{item['matches']}`", "", "```json", json.dumps(item["audit"], ensure_ascii=False, indent=2), "```", ""]
    (args.output_dir / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"matches": result["matches"], "splits": {k: v["matches"] for k, v in result["splits"].items()}}, ensure_ascii=False))
    if not result["matches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
