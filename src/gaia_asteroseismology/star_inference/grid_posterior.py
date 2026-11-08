"""Posterior of νmax on a frequency grid, from a log-likelihood grid and a log prior.

    p(f | y) = exp( log L(f) + log π(f) − max ) / Z,        Z = ∫ exp(…) df  (trapezoid rule),

and the maximum a posteriori f̂ = argmax_f [ log L(f) + log π(f) ].

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``freqs``           f           grid of trial νmax [d⁻¹]
``loglike``         log L(f)    log-likelihood grid
``logprior``        log π(f)    log-prior grid (per unit f)
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: priors and posteriors" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def map_frequency(freqs, loglike, logprior):
    """The grid frequency maximising log L + log π."""
    return freqs[np.argmax(loglike + logprior)]


def grid_posterior(freqs, loglike, logprior):
    """Posterior density on the grid, normalised with the trapezoid rule."""
    lp = loglike + logprior
    p = np.exp(lp - lp.max())
    return p / np.trapezoid(p, freqs)
