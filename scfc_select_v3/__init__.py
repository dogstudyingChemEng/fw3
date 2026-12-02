"""Accuracy/storage Pareto selection built on SCFC-Select v2 kernels."""

from .pareto import EvaluationVector, dominates, pareto_frontier
from .pipeline import V3Config, V3Selector

__all__ = ["EvaluationVector", "dominates", "pareto_frontier", "V3Config", "V3Selector"]
