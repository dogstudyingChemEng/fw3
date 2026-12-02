"""Finite-history sampling, teacher-output accounting and L_cons.

Finite history keeps 256 train samples per old scene (stratified by whether an
entity is present and by entity type), sampled with seed 13 and split into a
fixed 204-sample update set and 52-sample gold validation set.  Teacher outputs
are generated from the old scene's best checkpoint before the next scene
arrives; they are stored without gold and are only used to evaluate
consolidation and old-coefficient refits.  L_cons is never back-propagated and
never participates in temporary-LoRA, projection or residual training.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence, TypeVar

T = TypeVar("T")


def _stratum(example: Any, type_key: Callable[[Any], Sequence[str]]) -> Hashable:
    types = sorted(set(type_key(example)))
    if not types:
        return ("none",)
    return tuple(types)


def stratified_history(
    items: Sequence[T],
    type_key: Callable[[T], Sequence[str]] | None = None,
    *,
    n: int = 256,
    update_count: int = 204,
    validation_count: int = 52,
    seed: int = 13,
) -> tuple[list[T], list[T], dict[str, Any]]:
    """Deterministic stratified sample and fixed update/validation split."""
    if type_key is None:
        type_key = lambda item: ()  # noqa: E731 - single-stratum fallback
    rng = random.Random(seed)
    strata: dict[Hashable, list[T]] = defaultdict(list)
    for item in items:
        strata[_stratum(item, type_key)].append(item)
    for key in strata:
        strata[key].sort(key=lambda item: str(getattr(item, "example_id", item)))
        rng.shuffle(strata[key])
    if len(items) <= n:
        selected = list(items)
    else:
        keys = sorted(strata, key=lambda key: str(key))
        selected = []
        index = 0
        while len(selected) < n:
            progressed = False
            for key in keys:
                bucket = strata[key]
                if index < len(bucket) and len(selected) < n:
                    selected.append(bucket[index])
                    progressed = True
                if len(selected) >= n:
                    break
            if not progressed:
                break
            index += 1
    rng.shuffle(selected)
    if len(selected) <= update_count:
        update = list(selected)
        validation = []
    else:
        update = selected[:update_count]
        validation = selected[update_count : update_count + validation_count]
    manifest = {
        "seed": seed,
        "requested": n,
        "available": len(items),
        "selected": len(selected),
        "update_count": len(update),
        "validation_count": len(validation),
        "strata": {
            str(key): len(bucket) for key, bucket in sorted(strata.items(), key=lambda item: str(item[0]))
        },
        "rule": "stratified by has-entity and entity-type set; 204 update / 52 validation; fewer than 256 keeps all with the same proportional split",
    }
    return update, validation, manifest


def split_proportional(items: Sequence[T], update_count: int = 204, validation_count: int = 52) -> tuple[list[T], list[T]]:
    total = update_count + validation_count
    if len(items) <= total:
        scale = len(items) / total if total else 0.0
        update_size = max(1, min(len(items), int(round(update_count * scale))))
        if update_size >= len(items):
            return list(items), []
        return list(items[:update_size]), list(items[update_size:])
    return list(items[:update_count]), list(items[update_count : update_count + validation_count])


def _span_counter(entities: Iterable[Mapping[str, Any]]) -> Counter:
    counter: Counter = Counter()
    for item in entities:
        try:
            counter[(int(item["start_token"]), int(item["end_token"]), str(item["type"]))] += 1
        except (KeyError, TypeError, ValueError):
            continue
    return counter


def exact_span_f1(student_entities: Sequence[Mapping[str, Any]], teacher_entities: Sequence[Mapping[str, Any]]) -> float:
    student = _span_counter(student_entities)
    teacher = _span_counter(teacher_entities)
    tp = sum((student & teacher).values())
    fp = sum((student - teacher).values())
    fn = sum((teacher - student).values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def teacher_consistency(
    student_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    teacher_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, float]:
    """Per-scene ``mean_i(1 - exact_span_F1(student_i, teacher_i))``."""
    output: dict[str, float] = {}
    for scene, students in student_rows.items():
        teachers = {str(row["example_id"]): row for row in teacher_rows.get(scene, [])}
        losses = []
        for row in students:
            teacher = teachers.get(str(row["example_id"]))
            if teacher is None:
                continue
            student_entities = row.get("parsed_prediction") or []
            teacher_entities = teacher.get("parsed_prediction") or []
            losses.append(1.0 - exact_span_f1(student_entities, teacher_entities))
        output[scene] = sum(losses) / len(losses) if losses else 0.0
    return output


def consistency_constraint(
    per_scene_loss: Mapping[str, float],
    *,
    mean_limit: float = 0.05,
    worst_limit: float = 0.10,
) -> dict[str, Any]:
    losses = list(per_scene_loss.values())
    mean_loss = sum(losses) / len(losses) if losses else 0.0
    worst = max(losses) if losses else 0.0
    return {
        "mean_l_cons": mean_loss,
        "worst_l_cons": worst,
        "mean_limit": mean_limit,
        "worst_limit": worst_limit,
        "passed": mean_loss <= mean_limit and worst <= worst_limit,
    }


def teacher_record(example_id: str, text: str, raw_json: str, mean_logprob: float, generation_seconds: float) -> dict[str, Any]:
    return {
        "example_id": example_id,
        "text": text,
        "raw_json": raw_json,
        "mean_logprob": float(mean_logprob),
        "generation_seconds": float(generation_seconds),
        "gold_provided": False,
    }


@dataclass(frozen=True)
class HistoryCondition:
    name: str
    use_train_dev_gold: bool
    use_finite_text: bool
    use_teacher_outputs: bool
    lambda_old: float
    lambda_cons: float
    allow_consolidation: bool
    allow_old_refit: bool


CONDITIONS = {
    "full_history": HistoryCondition("full_history", True, False, False, 1.0, 0.0, True, True),
    "finite_history": HistoryCondition("finite_history", False, True, False, 1.0, 0.0, True, True),
    "finite_teacher_no_gold": HistoryCondition("finite_teacher_no_gold", False, True, True, 0.0, 1.0, True, True),
    "no_history": HistoryCondition("no_history", False, False, False, 0.0, 0.0, False, False),
}
