"""From likelihoods to estimates for one star: priors and grid posteriors.

Modules
-------
priors           priors on νmax (log-normal, log-uniform) as log densities on a grid
grid_posterior   posterior on a frequency grid and its maximum
"""
from .grid_posterior import grid_posterior, map_frequency
from .priors import lognormal_prior, loguniform_prior

__all__ = ["grid_posterior", "lognormal_prior", "loguniform_prior", "map_frequency"]
