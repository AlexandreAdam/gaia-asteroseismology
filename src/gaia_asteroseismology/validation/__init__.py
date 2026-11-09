"""Does the pipeline recover what was put in? Recovery criteria and Monte Carlo experiments.

Modules
-------
recovery_metrics   when an estimate of νmax counts as recovered
monte_carlo        parallel single-star recovery experiments over sky position and S/N
self_challenge     the joint draw of the generative model; self-challenge files
"""
from .recovery_metrics import numax_recovered

__all__ = ["numax_recovered"]
