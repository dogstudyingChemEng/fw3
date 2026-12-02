"""Prompt-free scene identification separated from parameter binding."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class RouteResult:
    example_id: str
    scene_id: str
    ranked_scenes: tuple[str, ...]
    probabilities: tuple[float, ...] = ()

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


class ParameterBindingRegistry:
    """The second mapping, ``scene -> (group, coefficients, residual, schema)``."""
    def __init__(self, bindings: Mapping[str, Mapping[str, Any]] | None = None):
        self.bindings = {str(k): dict(v) for k, v in (bindings or {}).items()}

    def bind(self, scene_id: str, *, group_id: str | None, family: str, schema_id: str | None = None, **parameters: Any) -> None:
        self.bindings[str(scene_id)] = {"scene_id": scene_id, "group_id": group_id, "family": family,
                                        "schema_id": schema_id, **parameters}

    def resolve(self, scene_id: str) -> Mapping[str, Any]:
        return self.bindings[scene_id]

    def to_record(self) -> dict[str, Any]:
        return {key: dict(value) for key, value in sorted(self.bindings.items())}


def identify_scene(route_rows: Sequence[Mapping[str, Any]], *, top_k: int = 2) -> list[RouteResult]:
    """Normalize v2 ``route`` output; no parameter state is consulted."""
    output = []
    for index, row in enumerate(route_rows):
        top = list(row.get("top", []))[:top_k]
        scenes = tuple(str(item["scene"]) for item in top)
        probs = tuple(float(item.get("probability", 0.0)) for item in top)
        output.append(RouteResult(str(row.get("example_id", index)), scenes[0] if scenes else "", scenes, probs))
    return output


def resolve_route(route: RouteResult, registry: ParameterBindingRegistry, *, top_k: int = 1) -> list[Mapping[str, Any]]:
    return [registry.resolve(scene) for scene in route.ranked_scenes[:top_k] if scene in registry.bindings]


def compare_routing(oracle: Sequence[Mapping[str, Any]], routed_top1: Sequence[Mapping[str, Any]], routed_top2: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"oracle": list(oracle), "routed_top1": list(routed_top1), "routed_top2": list(routed_top2),
            "conditions": {"prompt_free": True, "same_router": True, "same_schema_registry": True}}


def evaluate_routing_modes(routes: Sequence[RouteResult], true_scenes: Sequence[str], registry: ParameterBindingRegistry,
                           score: Any) -> dict[str, Any]:
    """Evaluate Oracle, routed Top-1 and routed Top-2 with one score callback.

    ``score(true_scene, binding)`` must run the same extraction evaluator for
    every mode; the router only changes which binding is activated.
    """
    if len(routes) != len(true_scenes):
        raise ValueError("routes and true_scenes must have equal length")
    outputs: dict[str, list[float]] = {"oracle": [], "routed_top1": [], "routed_top2": []}
    for route, true_scene in zip(routes, true_scenes):
        oracle_binding = registry.resolve(true_scene)
        outputs["oracle"].append(float(score(true_scene, oracle_binding)))
        for mode, k in (("routed_top1", 1), ("routed_top2", 2)):
            options = resolve_route(route, registry, top_k=k)
            outputs[mode].append(max((float(score(true_scene, binding)) for binding in options), default=0.0))
    return {mode: {"mean_f1": sum(values) / len(values) if values else 0.0, "samples": len(values), "f1": values}
            for mode, values in outputs.items()}
