"""Priors on a star's νmax, as log densities per unit frequency on a grid.

Log-normal of centre ν_c and width s dex (e.g. from Gaia luminosity and temperature), and
log-uniform (scale-free, e.g. "no information"):

    log π(f) = −½ ((log₁₀ f − log₁₀ ν_c) / s)² − log f,          log π(f) = −log f,

both up to constants, and both densities per unit f (the −log f is the Jacobian from log f),
so they add directly to log-likelihood grids over f.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``freqs``           f           grid of trial νmax [d⁻¹]
``centre``          ν_c         centre of the log-normal [d⁻¹]
``width_dex``       s           width of the log-normal [dex]
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: priors and posteriors" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def lognormal_prior(freqs, centre, width_dex):
    """log density (per unit f) of a log-normal prior on frequency."""
    z = (np.log10(freqs) - np.log10(centre)) / width_dex
    return -0.5 * z**2 - np.log(freqs)


def loguniform_prior(freqs):
    """log density (per unit f) of a log-uniform prior on frequency, up to a constant."""
    return -np.log(freqs)
