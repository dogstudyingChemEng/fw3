"""Exact span multiset metrics and auxiliary set metrics."""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Any, Iterable, Mapping, Sequence


def _prf(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def _key(item: Mapping[str, Any]) -> tuple[int, int, str]:
    return int(item["start_token"]), int(item["end_token"]), str(item["type"])


def _text_key(item: Mapping[str, Any]) -> tuple[str, str]:
    return str(item["text"]), str(item["type"])


def _valid(item: Mapping[str, Any], n_tokens: int, schema_types: Sequence[str]) -> bool:
    try:
        start, end = int(item["start_token"]), int(item["end_token"])
        return (
            str(item["type"]) in schema_types
            and 0 <= start < end <= n_tokens
        )
    except (KeyError, TypeError, ValueError):
        return False


def compute_span_metrics(rows: Sequence[Mapping[str, Any]], schema_types: Sequence[str]) -> dict[str, Any]:
    total = Counter()
    by_type: OrderedDict[str, Counter] = OrderedDict((t, Counter()) for t in schema_types)
    set_total = Counter()
    invalid_entities = 0
    syntax = structure = 0
    empty = gold_nonempty_pred_empty = gold_empty_pred_nonempty = raw_empty = max_hits = 0
    grounded = predicted = 0
    for row in rows:
        gold = list(row.get("gold_entities") or [])
        parsed = row.get("parsed_prediction")
        prediction = list(parsed) if isinstance(parsed, list) else []
        gold_counter = Counter(_key(item) for item in gold)
        pred_counter = Counter()
        for item in prediction:
            if _valid(item, int(row.get("token_count", 0)), schema_types):
                pred_counter[_key(item)] += 1
            else:
                invalid_entities += 1
        tp = sum((gold_counter & pred_counter).values())
        fp = sum((pred_counter - gold_counter).values()) + invalid_entities - (invalid_entities - invalid_entities)
        # Invalid entities are counted as FP for their own sample; use a local count.
        local_invalid = sum(not _valid(item, int(row.get("token_count", 0)), schema_types) for item in prediction)
        fp = sum((pred_counter - gold_counter).values()) + local_invalid
        fn = sum((gold_counter - pred_counter).values())
        total.update(tp=tp, fp=fp, fn=fn)
        for typ in set(schema_types) | {str(x.get("type", "")) for x in gold + prediction}:
            gold_t = Counter(k for k in gold_counter.elements() if k[2] == typ)
            pred_t = Counter(k for k in pred_counter.elements() if k[2] == typ)
            invalid_t = sum(not _valid(item, int(row.get("token_count", 0)), schema_types) and str(item.get("type", "")) == typ for item in prediction)
            by_type.setdefault(typ, Counter())
            by_type[typ].update(tp=sum((gold_t & pred_t).values()), fp=sum((pred_t - gold_t).values()) + invalid_t, fn=sum((gold_t - pred_t).values()))
        gold_set = set(_text_key(item) for item in gold)
        pred_set = set(_text_key(item) for item in prediction)
        set_total.update(tp=len(gold_set & pred_set), fp=len(pred_set - gold_set), fn=len(gold_set - pred_set))
        syntax += int(bool(row.get("json_syntax_valid")))
        structure += int(bool(row.get("json_structure_valid")))
        empty += int(not prediction)
        gold_nonempty_pred_empty += int(bool(gold) and not prediction)
        gold_empty_pred_nonempty += int(not gold and bool(prediction))
        raw_empty += int(not str(row.get("raw_generation", "")).strip())
        max_hits += int(bool(row.get("hit_max_new_tokens")))
        predicted += len(prediction)
        grounded += sum(str(item.get("text", "")) in str(row.get("text", "")) for item in prediction)
    n = len(rows)
    return {
        "samples": n,
        "span_multiset": _prf(total["tp"], total["fp"], total["fn"]),
        "entity_set": _prf(set_total["tp"], set_total["fp"], set_total["fn"]),
        "per_type": {t: _prf(v["tp"], v["fp"], v["fn"]) for t, v in by_type.items()},
        "invalid_entity_count": invalid_entities,
        "json_syntax_valid_rate": syntax / n if n else 0.0,
        "json_structure_valid_rate": structure / n if n else 0.0,
        "schema_type_legal_rate": (predicted - invalid_entities) / predicted if predicted else 0.0,
        "grounding_rate": grounded / predicted if predicted else 0.0,
        "empty_prediction_rate": empty / n if n else 0.0,
        "gold_nonempty_pred_empty_count": gold_nonempty_pred_empty,
        "gold_empty_pred_nonempty_count": gold_empty_pred_nonempty,
        "raw_generation_empty_rate": raw_empty / n if n else 0.0,
        "max_length_hit_rate": max_hits / n if n else 0.0,
    }
