"""Compatibility signals kept separate from candidate acceptance."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def cosine(a: Any, b: Any) -> float:
    x, y = torch.as_tensor(a).float().reshape(-1), torch.as_tensor(b).float().reshape(-1)
    if x.numel() != y.numel():
        raise ValueError("compatibility vectors have different sizes")
    denominator = float(x.norm() * y.norm())
    return 0.0 if denominator <= 1e-20 else float(torch.dot(x, y) / denominator)


def function_response_similarity(phi_a: Mapping[str, Any], phi_b: Mapping[str, Any]) -> float:
    keys = sorted(set(phi_a) & set(phi_b))
    if not keys:
        return 0.0
    return cosine(torch.cat([torch.as_tensor(phi_a[k]).float().reshape(-1) for k in keys]),
                  torch.cat([torch.as_tensor(phi_b[k]).float().reshape(-1) for k in keys]))


def parameter_similarity(delta_a: Mapping[str, Any], delta_b: Mapping[str, Any]) -> float:
    return function_response_similarity(delta_a, delta_b)


def text_prototype_similarity(proto_a: Any, proto_b: Any) -> float:
    return cosine(proto_a, proto_b)


def schema_similarity(schema_a: Sequence[str] | Mapping[str, Any], schema_b: Sequence[str] | Mapping[str, Any]) -> float:
    a = set(schema_a if not isinstance(schema_a, Mapping) else schema_a.keys())
    b = set(schema_b if not isinstance(schema_b, Mapping) else schema_b.keys())
    return len(a & b) / len(a | b) if a | b else 1.0


def compatibility_report(*, function_response: float, parameter_space: float, text_prototype: float,
                         schema: float, shared_scene_f1: Mapping[str, float] | None = None,
                         independent_scene_f1: Mapping[str, float] | None = None) -> dict[str, Any]:
    changes = {}
    if shared_scene_f1 is not None and independent_scene_f1 is not None:
        changes = {scene: float(shared_scene_f1.get(scene, 0.0)) - float(independent_scene_f1.get(scene, 0.0))
                   for scene in sorted(set(shared_scene_f1) | set(independent_scene_f1))}
    return {"function_response_similarity": float(function_response), "parameter_space_similarity": float(parameter_space),
            "text_prototype_similarity": float(text_prototype), "schema_similarity": float(schema),
            "shared_f1_change": changes}
