"""Periodograms of irregularly sampled data, computed with the non-uniform FFT.

For epochs t_j, weights w_j and data y_j, the (dirty) periodogram is

    P̂(f) = | Σ_j w_j (y_j − ȳ) e^{2πi f t_j} |² / (Σ_j w_j)²,       ȳ = Σ w_j y_j / Σ w_j,

evaluated on f_k = k Δf with one type-1 NUFFT (FINUFFT): since every f_k is a multiple of Δf,
mapping x_j = 2π Δf t_j onto [−π, π) is exact. For a Gaussian process y ~ N(0, C), the exact
expectation is

    E[P̂(f)] = e(f)ᴴ C e(f) / (Σ w_j)²,       e_j(f) = w_j e^{−2πi f t_j},

a dense O(n²) sum per frequency, used to check the periodogram of short light curves.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t_j         epochs [d]
``y``               y_j         data
``weights``         w_j         weights (default 1)
``df``              Δf          frequency step [d⁻¹]
``oversample``      —           grid points per 1/T
``C``               C           covariance matrix of y
``eps``             —           NUFFT relative precision
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "The spectral window"; the lab notebook (notes/lab_notebook), Chapter A3.
"""
from __future__ import annotations

import finufft
import numpy as np


def nufft_power(t, c, df, n_freq, eps=1e-9):
    """|sum_j c_j exp(2 pi i f_k t_j)|^2 on f_k = k df, k = 0..n_freq-1 (type-1 NUFFT).

    Frequencies are integer multiples of df, so mapping x = 2 pi df t onto
    [-pi, pi) is exact.
    """
    x = np.mod(2 * np.pi * df * np.asarray(t, float) + np.pi, 2 * np.pi) - np.pi
    n_modes = 2 * n_freq
    F = finufft.nufft1d1(x, np.asarray(c, np.complex128), n_modes, eps=eps, isign=1)
    F = F[n_freq:]               # modes k = -n_freq..n_freq-1 -> keep k >= 0
    return np.arange(n_freq) * df, np.abs(F) ** 2


def dirty_periodogram(t, y, fmax, oversample=10, weights=None, eps=1e-9):
    """|sum_j w_j (y_j - ybar) e^{2 pi i f t_j}|^2 / (sum w)^2."""
    t = np.asarray(t, float)
    w = np.ones(t.size) if weights is None else np.asarray(weights, float)
    yc = y - np.sum(w * y) / w.sum()
    T = t.max() - t.min()
    df = 1.0 / (oversample * T)
    n = int(np.ceil(fmax / df)) + 1
    f, p = nufft_power(t - t.mean(), w * yc, df, n, eps)
    return f, p / w.sum() ** 2


def expected_periodogram(t, C, f, weights=None):
    """Exact E|sum_j w_j y_j e^{2 pi i f t_j}|^2/(sum w)^2 for y ~ N(0, C) (dense, small n)."""
    w = np.ones(len(t)) if weights is None else np.asarray(weights, float)
    E = np.exp(2j * np.pi * np.outer(f, t)) * w            # (nf, n)
    return np.real(np.einsum("fi,ij,fj->f", E, C, E.conj())) / w.sum() ** 2
