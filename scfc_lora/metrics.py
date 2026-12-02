"""Entity-level metrics for Level-0 evaluation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from .data import Example


def entity_set(items: Iterable[Mapping[str, object]]) -> set[tuple[str, str]]:
    return {(str(item.get("text", "")), str(item.get("type", ""))) for item in items if item.get("text") and item.get("type")}


def score_entities(gold: Sequence[Mapping[str, object]], pred: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    gold_set, pred_set = entity_set(gold), entity_set(pred)
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def aggregate_scores(rows: Iterable[tuple[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]]]]) -> dict[str, float | int]:
    totals = Counter()
    for gold, pred in rows:
        score = score_entities(gold, pred)
        totals.update({key: score[key] for key in ("tp", "fp", "fn")})
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def gold_entities(example: Example) -> list[dict[str, str]]:
    return [{"text": entity.text, "type": entity.type} for entity in example.entities]
