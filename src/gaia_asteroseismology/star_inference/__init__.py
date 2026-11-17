# ruff: noqa: E402  (JAX's 64-bit mode must be set before the submodules import it)
"""Measuring one star: from its light curve to νmax (and Δν).

Modules
-------
frequency_grid                trial frequency grids with resolution ~1/T
periodograms                  NUFFT power, the dirty periodogram and its exact expectation
window_function               the spectral window of a set of epochs
bandpowers                    bandpower covariance templates and their Fisher matrix
sinusoid_likelihood           sinusoid least squares (generalised Lomb–Scargle) with nuisance regressors
gaussian_process_likelihood   GP likelihoods: one SHO mode, the solar-like template, Δν scan, 2D grid
nuisance_regressors           design matrix of linear systematics (field-of-view offsets, scan angle)
marginal_likelihood           Gaussian likelihoods with linear nuisance terms marginalised (Woodbury)
multiband                     rank-1 multiband GP reduced exactly to one band
drift_information             a star's Fisher information on the instrument's drift (study 28)
instrument_model              instrument level: error scale, outlier process, drift, shared bad epochs (inputs)
object_nuisance               object level: band offsets, residual FoV offsets, blend harmonics (columns)
mixture_check                 the outlier mixture's likelihood exactly (enumeration, importance sampling over indicators)
noise_models                  the star's jitter and the outlier mixture (EM with leave-one-out residuals)
signal_models                 each class's kernel: constant, one mode (ν, Γ, σ), solar-like template
class_priors                  the classes' priors (inputs) and the grid cells of their evidences
class_evidence                per-star evidences: Laplace in σ per cell, the one-mode Jeffreys prior
likelihood_grid               a class's per-cell likelihood and prior mass; its evidence, reweighting
priors                        priors on νmax (log-normal, log-uniform) as log densities on a grid
grid_posterior                posterior on a frequency grid and its maximum

The likelihood of M5 (``signal_models``, ``marginal_likelihood``, ``multiband``, ``noise_models``) is
written in JAX (tinygp for the Gaussian processes), so the same code runs on CPU and GPU and can be
compiled, batched (``vmap``) and differentiated; importing this package turns on JAX's 64-bit mode,
which likelihoods need. Per-star constants (times, transit index, nuisance columns) stay numpy.

Every likelihood grid is returned relative to a null model (white noise, or nuisance terms only),
as float arrays over the trial frequencies. Whether grids become objects is decision D1 of the M2
design, deferred to M5 (design/M2_reorganization.md).
"""
import jax

jax.config.update("jax_enable_x64", True)

from .bandpowers import band_templates, bandpower_fisher
from .frequency_grid import frequency_grid
from .gaussian_process_likelihood import (
    gp_loglike_grid,
    gp_loglike_grid_2d,
    large_separation_loglike_scan,
)
from .grid_posterior import grid_posterior, map_frequency
from .nuisance_regressors import nuisance_matrix
from .periodograms import dirty_periodogram, expected_periodogram, nufft_power
from .priors import lognormal_prior, loguniform_prior
from .sinusoid_likelihood import sinusoid_loglike_grid
from .window_function import window_function

__all__ = ["band_templates", "bandpower_fisher", "dirty_periodogram", "expected_periodogram",
           "frequency_grid", "gp_loglike_grid", "gp_loglike_grid_2d", "grid_posterior",
           "large_separation_loglike_scan", "lognormal_prior", "loguniform_prior", "map_frequency",
           "nufft_power", "nuisance_matrix", "sinusoid_loglike_grid", "window_function"]
