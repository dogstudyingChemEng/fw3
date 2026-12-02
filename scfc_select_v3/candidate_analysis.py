"""Descriptive residual comparisons using existing candidate evaluations/cache."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch

from .candidates import Candidate
from .compute import _residual_delta, resolve_device


def _score(candidate: Candidate) -> float:
    if candidate.evaluation is None or "new_scene_f1" not in candidate.evaluation:
        raise ValueError(f"evaluate candidate before residual analysis: {candidate.candidate_id}")
    value = float(candidate.evaluation["new_scene_f1"])
    if not math.isfinite(value):
        raise ValueError(f"non-finite new_scene_f1 for {candidate.candidate_id}")
    return value


def _policy(candidate: Candidate) -> tuple[Any, ...]:
    evaluation = candidate.evaluation or {}
    return tuple(evaluation.get(key) for key in ("evaluation_stage", "subset", "subset_size"))


def _cached_signature(bank: Any, module_key: str, delta: torch.Tensor) -> torch.Tensor | None:
    """Read the selected backend's cache without scheduling any model work."""
    if bank is not None and hasattr(bank, "cached_signature_for_delta"):
        return bank.cached_signature_for_delta(module_key, delta)
    if bank is None or not hasattr(bank, "_cache_path"):
        return None
    path = Path(bank._cache_path(module_key, delta.unsqueeze(0)))
    if not path.is_file():
        return None
    # The bank publishes these files atomically after computing a signature.
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] != 1:
        raise ValueError(f"unexpected cached residual signature shape: {path}")
    return value[0].float()


@torch.no_grad()
def analyze_residual_candidates(candidates: Sequence[Candidate], bank: Any) -> dict[str, Any]:
    """Rank B/C payloads by three signals without selecting a winner.

    Both norms concatenate all module vectors: sqrt(sum of squared per-module
    norms). Dev gain uses only the same group's A candidate at the same eta and
    evaluation policy. Function responses use the selected bank's cached signatures;
    absent cache entries remain explicitly unavailable and never trigger a
    new signature/model evaluation.
    """
    baselines: dict[tuple[Any, float], Candidate] = {}
    for candidate in candidates:
        if candidate.family != "A" or "eta" not in candidate.parameters:
            continue
        score = _score(candidate)
        key = (candidate.group_id, float(candidate.parameters["eta"]))
        old = baselines.get(key)
        if old is None or (-score, candidate.candidate_id) < (-_score(old), old.candidate_id):
            baselines[key] = candidate
    device = resolve_device(getattr(getattr(bank, "composed", None), "device", "cpu"))
    parameter_rows, response_rows, gain_rows = [], [], []
    for candidate in sorted(candidates, key=lambda value: value.candidate_id):
        if candidate.family not in {"B", "C"}:
            continue
        score = _score(candidate)
        if candidate.residual is None:
            raise ValueError(f"missing residual for {candidate.candidate_id}")
        common = {
            "candidate_id": candidate.candidate_id, "family": candidate.family,
            "group_id": candidate.group_id, "parameters": dict(candidate.parameters),
            "new_scene_f1": score, "evaluation_stage": candidate.evaluation.get("evaluation_stage"),
            "subset": candidate.evaluation.get("subset"), "subset_size": candidate.evaluation.get("subset_size"),
        }
        parameter_sq = response_sq = 0.0
        missing = []
        for module_key in sorted(candidate.residual.modules):
            delta = _residual_delta(candidate.residual, module_key, device)
            parameter_sq += float(torch.linalg.vector_norm(delta.float()).square().item())
            signature = _cached_signature(bank, module_key, delta)
            if signature is None:
                missing.append(module_key)
            else:
                response_sq += float(torch.linalg.vector_norm(signature).square().item())
            del delta, signature
        parameter_rows.append({**common, "score": math.sqrt(parameter_sq), "criterion": "parameter_frobenius"})
        response_rows.append({
            **common, "score": None if missing else math.sqrt(response_sq),
            "criterion": "function_response_norm", "cached_modules_missing": missing,
            "status": "cache_missing" if missing else "cached", "new_signature_evaluations": 0,
        })
        eta = candidate.parameters.get("eta")
        baseline = baselines.get((candidate.group_id, float(eta))) if eta is not None else None
        comparable = baseline is not None and _policy(candidate) == _policy(baseline)
        gain_rows.append({
            **common, "score": score - _score(baseline) if comparable else None,
            "criterion": "actual_dev_f1_gain", "baseline_candidate_id": baseline.candidate_id if baseline else None,
            "baseline_new_scene_f1": _score(baseline) if baseline else None,
            "status": "comparable" if comparable else ("evaluation_policy_mismatch" if baseline else "same_eta_A_missing"),
        })

    def ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda row: (row["score"] is None, -float(row["score"] or 0), row["candidate_id"]))

    return {
        "parameter_frobenius": ranked(parameter_rows), "function_response": ranked(response_rows),
        "actual_dev_gain": ranked(gain_rows), "selection_rule": "descriptive comparison; no predeclared winner",
        "norm_definition": "L2 norm of concatenated per-module residual parameters or selected-backend response vectors",
        "dev_baseline": "best evaluated A in the same group, at the same eta and evaluation policy",
        "function_response_source": "existing selected-backend signature cache only; no new model evaluations",
        "signature_backend": type(bank).__name__ if bank is not None else None,
    }
