"""Likelihoods of a light curve as functions of the star's parameters, evaluated on grids.

Modules
-------
sinusoid               sinusoid least squares (generalised Lomb–Scargle) with nuisance regressors
gaussian_process       GP likelihoods: one SHO mode, the solar-like template, Δν scan, 2D grid
nuisance_regressors    design matrix of linear systematics (field-of-view offsets, scan angle)

Every grid is returned relative to a null model (white noise, or nuisance terms only), as
float arrays over the trial frequencies. Whether grids become objects is decision D1, deferred
to M5 (design/M2_reorganization.md).
"""
from .gaussian_process import gp_loglike_grid, gp_loglike_grid_2d, large_separation_loglike_scan
from .nuisance_regressors import nuisance_matrix
from .sinusoid import sinusoid_loglike_grid

__all__ = ["gp_loglike_grid", "gp_loglike_grid_2d", "large_separation_loglike_scan",
           "nuisance_matrix", "sinusoid_loglike_grid"]
