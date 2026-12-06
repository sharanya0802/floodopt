"""Experiment runner, statistical inference, publication figures, and LaTeX tables."""

from floodopt.eval.runner import run_experiments
from floodopt.eval.stats import bootstrap_ci, cliffs_delta, compute_paired_tests, holm_bonferroni

__all__ = [
    "bootstrap_ci",
    "cliffs_delta",
    "compute_paired_tests",
    "holm_bonferroni",
    "run_experiments",
]
