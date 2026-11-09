"""Population inference: a hierarchical prior on νmax and Δν fitted to many stars at once.

Modules
-------
scaling_relations          solar references; νmax and Δν from M, L, T (A, b₀)
hierarchical_model         Hyperparameters, the scaling-relation population model, reference priors
population_model           the population half of the simulator: sample stars, classes, amplitudes
likelihood_compression     per-star likelihood grids as (compressed) Gaussian mixtures
expectation_maximization   E-step, M-step, EM, SQUAREM, PX-EM, online EM
gradient_optimization      exact gradient (Fisher identity), L-BFGS
"""
from .hierarchical_model import Hyperparameters

__all__ = ["Hyperparameters"]
