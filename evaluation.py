"""Uniform complete-dev evaluation for all v3 candidate families."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

from .candidates import Candidate
from .pareto import EvaluationVector


def f1(metrics: Mapping[str, Any]) -> float:
    if "f1" in metrics:
        return float(metrics["f1"])
    return float(metrics.get("span_multiset", {}).get("f1", 0.0))


def _metrics_by_scene(result: Any) -> dict[str, float]:
    if isinstance(result, Mapping):
        if "scenes" in result and isinstance(result["scenes"], Mapping):
            return {str(k): f1(v) if isinstance(v, Mapping) else float(v) for k, v in result["scenes"].items()}
        if "scene_id" in result:
            return {str(result["scene_id"]): f1(result)}
    return {}


def aggregate_scene_f1(scene_f1: Mapping[str, float]) -> tuple[float, float, float]:
    values = [float(v) for v in scene_f1.values()]
    macro = sum(values) / len(values) if values else 0.0
    # When only per-scene F1 is available, the macro value is the honest
    # aggregate; evaluators returning micro counts are handled by evaluate.
    return macro, macro, min(values) if values else 0.0


def evaluate_candidate(
    candidate: Candidate,
    *,
    new_scene: str,
    old_scenes: Sequence[str],
    evaluate_deltas: Callable[..., Mapping[str, Any]],
    evaluate_adapter: Callable[..., Mapping[str, Any]] | None = None,
    cache_prefix: str = "v3",
) -> dict[str, Any]:
    """Evaluate new and old scenes with the same complete-dev callback."""
    def run(scene: str) -> Mapping[str, Any]:
        key = f"{cache_prefix}|{candidate.candidate_id}|{scene}|complete_dev"
        if candidate.family == "D" and candidate.full_adapter and evaluate_adapter is not None:
            return evaluate_adapter(scene, candidate.full_adapter, split="dev", subset=False, cache_key=key, tag="v3_complete")
        if candidate.materialized is None:
            raise ValueError(f"candidate {candidate.candidate_id} has no materialized deltas")
        return evaluate_deltas(scene, candidate.materialized, split="dev", subset=False, cache_key=key, tag="v3_complete")

    metrics = {scene: dict(run(scene)) for scene in [*old_scenes, new_scene]}
    scene_f1 = {scene: f1(value) for scene, value in metrics.items()}
    macro, micro, worst = aggregate_scene_f1(scene_f1)
    # Preserve exact micro/macro values whenever the callback supplies them.
    aggregate = metrics.get(new_scene, {})
    if "macro_f1" in aggregate:
        macro = float(aggregate["macro_f1"])
    if "micro_f1" in aggregate:
        micro = float(aggregate["micro_f1"])
    if "micro_span" in aggregate:
        micro = f1(aggregate["micro_span"])
    return {"metrics": metrics, "scene_f1": scene_f1, "macro_f1": macro, "micro_f1": micro, "worst_f1": worst,
            "new_scene_f1": scene_f1[new_scene], "old_scene_f1": {scene: scene_f1[scene] for scene in old_scenes}}


def vector_from_evaluation(evaluation: Mapping[str, Any], deployment_bytes: int) -> EvaluationVector:
    return EvaluationVector(int(deployment_bytes), float(evaluation["macro_f1"]), float(evaluation["micro_f1"]),
                            float(evaluation["worst_f1"]), dict(evaluation.get("old_scene_f1", {})))
