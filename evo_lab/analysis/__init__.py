"""Ecological, evolutionary, arena, and causal analysis modules."""

from evo_lab.analysis.arena import run_arena_comparison
from evo_lab.analysis.cic import evaluate_cic
from evo_lab.analysis.metrics import compute_ashmans_d, compute_bimodality, compute_metrics

__all__ = [
    "compute_ashmans_d",
    "compute_bimodality",
    "compute_metrics",
    "evaluate_cic",
    "run_arena_comparison",
]
