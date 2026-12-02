"""Comparisons of residual ranking signals; no signal is treated as ground truth."""
from __future__ import annotations

from typing import Any, Callable, Mapping

import torch


def parameter_frobenius_ranking(errors: Mapping[str, torch.Tensor]) -> list[dict[str, Any]]:
    return sorted(({"module": key, "score": float(value.float().norm().item()), "criterion": "parameter_frobenius"}
                   for key, value in errors.items()), key=lambda row: (-row["score"], row["module"]))


def function_response_ranking(errors: Mapping[str, torch.Tensor], signature_fn: Callable[[str, torch.Tensor], torch.Tensor]) -> list[dict[str, Any]]:
    return sorted(({"module": key, "score": float(signature_fn(key, value).float().norm().item()), "criterion": "function_response"}
                   for key, value in errors.items()), key=lambda row: (-row["score"], row["module"]))


def dev_gain_ranking(candidates: Mapping[str, float]) -> list[dict[str, Any]]:
    return sorted(({"candidate": key, "score": float(value), "criterion": "dev_f1_gain"} for key, value in candidates.items()),
                  key=lambda row: (-row["score"], row["candidate"]))


def compare_rankings(*, parameter: list[dict[str, Any]], function_response: list[dict[str, Any]], dev_gain: list[dict[str, Any]]) -> dict[str, Any]:
    return {"parameter_frobenius": parameter, "function_response": function_response, "actual_dev_gain": dev_gain,
            "selection_rule": "descriptive comparison; no predeclared winner"}
