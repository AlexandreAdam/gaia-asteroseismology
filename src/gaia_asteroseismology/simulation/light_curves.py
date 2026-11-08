"""Exact Gaussian-process draws of a star's light curve at given epochs.

``draw_light_curve`` draws a light curve of any ``StarModel`` at times t exactly: with
K = L Lᵀ the kernel matrix (plus a tiny jitter on the diagonal) and z ~ N(0, I),

    y = L z + σ ε,       ε ~ N(0, I).

celerite2 applies L in O(n) operations. M4 extends this module to write a ``LightCurve`` and its
truth record.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t           observation times [d]
``sigma``           σ           white-noise rms per epoch (units of the light curve)
``jitter``          —           added to the kernel diagonal for numerical stability
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Simulation: light curves" (to be written in M6).
"""
from __future__ import annotations

import celerite2
import numpy as np


def draw_light_curve(star, t, sigma=0.0, rng=None, jitter=1e-10):
    """Exact GP draw of ``star``'s light curve at times ``t``, plus white noise of rms ``sigma``."""
    rng = np.random.default_rng(rng)
    t = np.asarray(t, float)
    o = np.argsort(t)
    gp = celerite2.GaussianProcess(star.kernel(), mean=0.0)
    gp.compute(t[o], diag=jitter * np.ones(t.size), check_sorted=False)
    y = np.empty(t.size)
    y[o] = gp.dot_tril(rng.standard_normal(t.size))   # L z with K = L L^T
    return y + sigma * rng.standard_normal(t.size)
