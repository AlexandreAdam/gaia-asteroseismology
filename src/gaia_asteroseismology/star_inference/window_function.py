"""The spectral window of a set of epochs: how sampling alone spreads power in frequency.

    |W(f)|² / |W(0)|²,        W(f) = Σ_j w_j e^{2πi f t_j},

on a grid of step Δf = 1/(m T), computed with the NUFFT (``periodograms.nufft_power``). A pure
sinusoid of frequency f₀ observed at the epochs has a periodogram ≈ |W(f − f₀)|², so peaks of
the window (e.g. at the 63-day precession) appear as aliases.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t_j         epochs [d]
``weights``         w_j         weights (default 1)
``fmax``            —           highest frequency [d⁻¹]
``oversample``      m           grid points per 1/T
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: spectral analysis" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

from .periodograms import nufft_power


def window_function(t, fmax, oversample=10, weights=None, eps=1e-9):
    """Normalized spectral window |W(f)|^2 / |W(0)|^2, W(f) = sum_j w_j e^{2 pi i f t_j}."""
    t = np.asarray(t, float)
    T = t.max() - t.min()
    df = 1.0 / (oversample * T)
    n = int(np.ceil(fmax / df)) + 1
    w = np.ones(t.size) if weights is None else np.asarray(weights, float)
    f, p = nufft_power(t - t.mean(), w, df, n, eps)
    return f, p / w.sum() ** 2
