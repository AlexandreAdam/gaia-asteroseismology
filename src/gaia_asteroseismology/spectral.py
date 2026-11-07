"""
Spectral tools for irregular sampling: FINUFFT window functions / periodograms,
bandpower covariance templates, and the Gaussian bandpower Fisher matrix.

PSD convention: one-sided in cycles/day, k(tau) = int_0^inf P(f) cos(2 pi f tau) df.
"""
from __future__ import annotations

import numpy as np
import finufft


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


def window_function(t, fmax, oversample=10, weights=None, eps=1e-9):
    """Normalized spectral window |W(f)|^2 / |W(0)|^2, W(f) = sum_j w_j e^{2 pi i f t_j}."""
    t = np.asarray(t, float)
    T = t.max() - t.min()
    df = 1.0 / (oversample * T)
    n = int(np.ceil(fmax / df)) + 1
    w = np.ones(t.size) if weights is None else np.asarray(weights, float)
    f, p = nufft_power(t - t.mean(), w, df, n, eps)
    return f, p / w.sum() ** 2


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


# --------------------------------------------------------------------------
# Bandpowers
# --------------------------------------------------------------------------
def band_templates(t, f_edges, shape_psd, n_quad=48):
    """Q_b(t_i, t_j) = int_{band b} shape(f) cos(2 pi f (t_i - t_j)) df.

    shape_psd: callable P(f). Fiducial covariance is C = sum_b p_b Q_b + N with
    p_b = 1, so p_b are dimensionless bandpower amplitudes.
    Gauss-Legendre in log f within each band.
    """
    t = np.asarray(t, float)
    tau = t[:, None] - t[None, :]
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    Qs = []
    for lo, hi in zip(f_edges[:-1], f_edges[1:]):
        u = 0.5 * (np.log(hi) - np.log(lo)) * xg + 0.5 * (np.log(hi) + np.log(lo))
        f = np.exp(u)
        wq = 0.5 * (np.log(hi) - np.log(lo)) * wg * f * shape_psd(f)   # df = f du
        Q = np.zeros_like(tau)
        for fk, wk in zip(f, wq):
            Q += wk * np.cos(2 * np.pi * fk * tau)
        Qs.append(Q)
    return np.array(Qs)


def bandpower_fisher(Qs, noise_var):
    """F_bb' = 1/2 tr(C^-1 Q_b C^-1 Q_b') at the fiducial p_b = 1 (dense Cholesky)."""
    C = Qs.sum(0) + np.diag(np.broadcast_to(noise_var, Qs.shape[1]))
    L = np.linalg.cholesky(C)
    # A_b = L^-1 Q_b L^-T, then tr(C^-1 Q_a C^-1 Q_b) = tr(A_a A_b)
    A = np.array([np.linalg.solve(L, np.linalg.solve(L, Q).T) for Q in Qs])
    return 0.5 * np.einsum("aij,bji->ab", A, A)
