"""Independent entity-set metric calculation for audit purposes.

This module intentionally does not import the training/evaluation aggregators.
It implements the historical per-sample set semantics directly from saved
prediction records.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Mapping, Sequence, Tuple


def _prf(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "entity_set_precision": precision,
        "entity_set_recall": recall,
        "entity_set_f1": f1,
    }


def _pairs(entities: Iterable[Mapping[str, Any]]) -> set[Tuple[str, str]]:
    return {(str(item["text"]), str(item["type"])) for item in entities}


def compute_entity_set_metrics(
    rows: Sequence[Mapping[str, Any]], schema_types: Sequence[str] | None = None
) -> dict[str, Any]:
    """Compute per-sample deduplicated entity-set metrics from JSONL rows.

    ``parsed_prediction`` being ``None`` means that the sample has no valid
    prediction; its gold set therefore contributes entirely to FN. Prediction
    items are never filtered by schema type or grounding.
    """

    ordered_types = list(schema_types or [])
    observed_types = []
    total_tp = total_fp = total_fn = 0
    per_type_counts: OrderedDict[str, dict[str, int]] = OrderedDict()
    for row in rows:
        gold = _pairs(row.get("gold_entities") or [])
        prediction = row.get("parsed_prediction")
        predicted = _pairs(prediction) if isinstance(prediction, list) else set()
        total_tp += len(gold & predicted)
        total_fp += len(predicted - gold)
        total_fn += len(gold - predicted)
        for _, entity_type in gold | predicted:
            if entity_type not in observed_types:
                observed_types.append(entity_type)
        for entity_type in ordered_types + observed_types:
            if entity_type not in per_type_counts:
                per_type_counts[entity_type] = {"tp": 0, "fp": 0, "fn": 0}
        for entity_type in per_type_counts:
            gold_type = {pair for pair in gold if pair[1] == entity_type}
            predicted_type = {pair for pair in predicted if pair[1] == entity_type}
            per_type_counts[entity_type]["tp"] += len(gold_type & predicted_type)
            per_type_counts[entity_type]["fp"] += len(predicted_type - gold_type)
            per_type_counts[entity_type]["fn"] += len(gold_type - predicted_type)

    return {
        "samples": len(rows),
        "entity_set": _prf(total_tp, total_fp, total_fn),
        "per_type": {entity_type: _prf(**counts) for entity_type, counts in per_type_counts.items()},
    }

