"""Top-k scene routing with frozen dev-pooled confidence statistics.

For each k, all (example, candidate-rank) scores on the complete dev split are
pooled to compute the mean and standard deviation of ``route_logprob`` and
``extract_confidence``.  A zero standard deviation is replaced by 1.  These
statistics are frozen and applied unchanged to test; no per-sample or test-time
z-scoring is allowed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BETAS = (0.0, 0.5, 1.0)
KS = (1, 2, 3)
STD_FLOOR = 1e-12


def zscore(value: float, mean: float, std: float) -> float:
    scale = float(std) if abs(float(std)) >= STD_FLOOR else 1.0
    return (float(value) - float(mean)) / scale


def pooled_stats(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    mean = sum(float(value) for value in values) / len(values)
    variance = sum((float(value) - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(max(variance, 0.0))
    if std < STD_FLOOR:
        std = 1.0
    return mean, std


@dataclass(frozen=True)
class ConfidenceStats:
    route_mean: float
    route_std: float
    extract_mean: float
    extract_std: float


def stats_for_k(candidates_by_example: Sequence[Sequence[Mapping[str, Any]]], k: int) -> ConfidenceStats:
    route_values = []
    extract_values = []
    for candidates in candidates_by_example:
        for candidate in candidates[:k]:
            route_values.append(float(candidate["route_logprob"]))
            extract_values.append(float(candidate["extract_confidence"]))
    route_mean, route_std = pooled_stats(route_values)
    extract_mean, extract_std = pooled_stats(extract_values)
    return ConfidenceStats(route_mean, route_std, extract_mean, extract_std)


def combined_score(
    route_logprob: float,
    extract_confidence: float,
    valid: bool,
    stats: ConfidenceStats,
    alpha: float,
    beta: float,
) -> float:
    return (
        float(alpha) * zscore(route_logprob, stats.route_mean, stats.route_std)
        + (1.0 - float(alpha)) * zscore(extract_confidence, stats.extract_mean, stats.extract_std)
        + float(beta) * int(bool(valid))
    )


def choose_candidate(
    candidates: Sequence[Mapping[str, Any]],
    stats: ConfidenceStats,
    alpha: float,
    beta: float,
) -> Mapping[str, Any]:
    if not candidates:
        raise ValueError("at least one candidate required")
    scored = []
    for candidate in candidates:
        score = combined_score(
            float(candidate["route_logprob"]),
            float(candidate["extract_confidence"]),
            bool(candidate["valid"]),
            stats,
            alpha,
            beta,
        )
        scored.append((score, -int(candidate.get("rank", 1)), candidate))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return scored[0][2]


def select_configuration(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Select by dev F1; ties: smaller k, larger alpha, smaller beta."""
    if not results:
        raise ValueError("no configurations")
    return sorted(
        results,
        key=lambda row: (
            -float(row["dev_f1"]),
            int(row["k"]),
            -float(row["alpha"]),
            float(row["beta"]),
        ),
    )[0]


def evaluate_grid(
    candidates_by_example: Sequence[Sequence[Mapping[str, Any]]],
    gold_f1_fn,
    *,
    alphas: Sequence[float] = ALPHAS,
    betas: Sequence[float] = BETAS,
    ks: Sequence[int] = KS,
) -> list[dict[str, Any]]:
    """Evaluate every (k, alpha, beta) with dev-pooled statistics per k."""
    results = []
    for k in ks:
        stats = stats_for_k(candidates_by_example, k)
        for alpha in alphas:
            for beta in betas:
                chosen = [choose_candidate(candidates[:k], stats, alpha, beta) for candidates in candidates_by_example]
                results.append(
                    {
                        "k": int(k),
                        "alpha": float(alpha),
                        "beta": float(beta),
                        "dev_f1": float(gold_f1_fn(chosen)),
                        "stats": {
                            "route_mean": stats.route_mean,
                            "route_std": stats.route_std,
                            "extract_mean": stats.extract_mean,
                            "extract_std": stats.extract_std,
                        },
                        "chosen": chosen,
                    }
                )
    return results


def recall_at_k(candidates_by_example: Sequence[Sequence[Mapping[str, Any]]], k: int) -> float:
    hits = 0
    total = 0
    for candidates in candidates_by_example:
        for candidate in candidates[:k]:
            total += 1
            hits += int(bool(candidate.get("harmless", True)))
    return hits / total if total else 0.0
