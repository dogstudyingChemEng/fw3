"""Uniform complete-dev evaluation for all v3 candidate families."""
from __future__ import annotations
from typing import Any, Callable, Mapping, Sequence
from .candidates import Candidate
from .pareto import EvaluationVector

def f1(metrics: Mapping[str, Any]) -> float:
    if "f1" in metrics:
        return float(metrics["f1"])
    return float(metrics.get("span_multiset", {}).get("f1", 0.0))

def _invoke(callback: Callable[..., Mapping[str, Any]], *args: Any, **kwargs: Any) -> Mapping[str, Any]:
    try:
        return callback(*args, **kwargs)
    except TypeError as error:
        if "unexpected keyword" not in str(error) and "positional" not in str(error):
            raise
        return callback(*args)

def evaluate_candidate(candidate: Candidate, *, new_scene: str, old_scenes: Sequence[str],
                       evaluate_deltas: Callable[..., Mapping[str, Any]],
                       evaluate_adapter: Callable[..., Mapping[str, Any]] | None = None,
                       evaluate_old: Callable[..., Mapping[str, Any]] | None = None,
                       independent_old_f1: Mapping[str, float] | None = None,
                       cache_prefix: str = "v3", subset: bool = True,
                       subset_size: int | None = 2048, stage: str = "screen") -> dict[str, Any]:
    def run(scene: str) -> Mapping[str, Any]:
        key = f"{cache_prefix}|{candidate.candidate_id}|{scene}|dev|{stage}|subset={subset_size if subset else 'full'}"
        if scene in old_scenes and evaluate_old is not None:
            return _invoke(evaluate_old, scene, candidate=candidate, cache_key=key, tag=f"v3_old_{stage}",
                           split="dev", subset=subset, subset_size=subset_size if subset else None)
        if scene in old_scenes and candidate.scene_materialized is None:
            raise ValueError("old-scene evaluation requires evaluate_old or scene_materialized")
        if candidate.family == "D" and candidate.full_adapter and evaluate_adapter is not None:
            return _invoke(evaluate_adapter, scene, candidate.full_adapter, split="dev", subset=subset,
                           subset_size=subset_size if subset else None, cache_key=key, tag=f"v3_{stage}")
        payload = (candidate.scene_materialized or {}).get(scene, candidate.materialized)
        if payload is None:
            raise ValueError(f"candidate {candidate.candidate_id} has no materialized deltas")
        return _invoke(evaluate_deltas, scene, payload, split="dev", subset=subset,
                       subset_size=subset_size if subset else None, cache_key=key, tag=f"v3_{stage}")
    metrics = {scene: dict(run(scene)) for scene in [*old_scenes, new_scene]}
    scene_f1 = {scene: f1(value) for scene, value in metrics.items()}
    values = list(scene_f1.values())
    macro = sum(values) / len(values) if values else 0.0
    micro = macro
    counts = [value.get("span_multiset") for value in metrics.values()]
    if all(isinstance(value, Mapping) and all(key in value for key in ("tp", "fp", "fn")) for value in counts):
        tp = sum(int(value["tp"]) for value in counts)
        fp = sum(int(value["fp"]) for value in counts)
        fn = sum(int(value["fn"]) for value in counts)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        micro = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    aggregate = metrics.get(new_scene, {})
    macro = float(aggregate.get("macro_f1", macro))
    micro = float(aggregate.get("micro_f1", micro))
    if isinstance(aggregate.get("micro_span"), Mapping):
        micro = f1(aggregate["micro_span"])
    old_f1 = {scene: scene_f1[scene] for scene in old_scenes}
    old_delta = {scene: scene_f1[scene] - float((independent_old_f1 or {}).get(scene, scene_f1[scene])) for scene in old_scenes}
    return {"metrics": metrics, "scene_f1": scene_f1, "macro_f1": macro, "micro_f1": micro,
            "worst_f1": min(values) if values else 0.0, "new_scene_f1": scene_f1[new_scene],
            "old_scene_f1": old_f1, "old_scene_delta": old_delta,
            "evaluation_stage": stage, "subset": bool(subset),
            "subset_size": int(subset_size) if subset else None}

def vector_from_evaluation(evaluation: Mapping[str, Any], deployment_bytes: int) -> EvaluationVector:
    return EvaluationVector(int(deployment_bytes), float(evaluation["macro_f1"]), float(evaluation["micro_f1"]), float(evaluation["worst_f1"]), dict(evaluation.get("old_scene_f1", {})), dict(evaluation.get("old_scene_delta", {})))
