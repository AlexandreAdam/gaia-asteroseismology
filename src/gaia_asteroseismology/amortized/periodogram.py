"""The periodogram's peaks in NumPy, for the training stream's loader workers (lab notebook A54, "The periodogram's
peaks"; the encoder computes the same in JAX at inference).

The network reads each star's k highest periodogram peaks (``encoder``'s module docstring has the method). In training
they are computed here, by the loader's worker processes on the CPUs while the GPU trains, and packed with the batch
(``batch_peaks``), so that the training step does not wait for them; at inference the encoder computes them itself on
the GPU (``encoder.periodogram_features``, the same algorithm in JAX). Each star's generalized Lomb–Scargle power on the
G rows (weights w = 1/σ², normalized, a floating mean ỹ = y − Σ w y),

    p(f) = (SS·YC² + CC·YS² − 2 CS·YC·YS) / (YY (CC SS − CS²)),

with C + iS = Σ w e^{iφ}, YC + iYS = Σ w ỹ e^{iφ}, CC = ½(1 + Re Σ w e^{2iφ}) − C², SS = ½(1 − Re Σ w e^{2iφ}) − S²,
CS = ½ Im Σ w e^{2iφ} − C S, YY = Σ w ỹ², φ = 2π f Δt, on the linear grid f_k = f₀ + k Δf; the three sums are type-1
non-uniform FFTs,

    Σ_j c_j e^{2πi f_k Δt_j} = Σ_j (c_j e^{2πi f₀ Δt_j}) e^{i k θ_j},   θ_j = 2π Δf Δt_j,

computed by Gaussian gridding (Greengard & Lee 2004), the encoder's JAX algorithm: each row spread over
±``NUFFT_HALF_WIDTH`` points of a grid ``NUFFT_OVERSAMPLING`` times the modes' number with the kernel e^{−θ²/4τ}, one
FFT, the kernel's transform divided out, the modes centred (k = k′ + N/2). On stars of a few hundred rows it takes about
0.6 ms a star, twice as fast as finufft (2026-12-01), whose setup per call dominates transforms this small.
The peaks: the local maxima, the k highest by power, each refined by the parabola through its three grid points, as 3k features ((log₁₀ f − c_f)/s_f, p, log(p/(1 − p))/4), zeros for a missing peak.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``dt``              Δt          each row's time from the star's first [d]
``w``               w           the rows' weights 1/σ², normalized to sum to one
``theta``           θ           the rows' phases on the grid's step, 2π Δf Δt
``tau``             τ           the Gaussian kernel's width (gridding)
``k``               k           the number of peaks kept
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "What study 95 trains" (the periodogram's peaks) and
"Study 95 v1 trained" (why the loader computes them).
"""
from __future__ import annotations

import numpy as np

from .stream import VALUE_FEATURES

PERIODOGRAM_RANGE = (2.5e-4, 0.6)   # d⁻¹: periods to 4000 d (the LSP's 2000 d and beyond) up to past T1's highest ν_max
PERIODOGRAM_N = 2048                # a step of 2.9 × 10⁻⁴ d⁻¹, near 0.6/T for DR4's ~2000 d baseline
PEAK_CENTRE, PEAK_SCALE = -1.5, 1.0  # log₁₀ f [d⁻¹]: the grid's span as an order-one feature
NUFFT_OVERSAMPLING, NUFFT_HALF_WIDTH = 2, 8   # Gaussian gridding: grid 2N, kernel ±8 points (8 × 10⁻⁹ relative, tested)
_SIGMA, _Y, _BAND_G = (VALUE_FEATURES.index(k) for k in ("sigma", "y", "band_G"))


def nufft_type1(theta, c, n_modes: int) -> np.ndarray:
    """F_k = Σ_j c_j e^{i k θ_j} for k = 0 … n_modes − 1 (module docstring), complex (n_modes,)."""
    m = NUFFT_OVERSAMPLING * n_modes
    half = n_modes // 2
    theta = np.asarray(theta, np.float64)
    c = np.asarray(c, np.complex128) * np.exp(1j * half * theta)
    tau = np.pi * NUFFT_HALF_WIDTH / (n_modes ** 2 * NUFFT_OVERSAMPLING * (NUFFT_OVERSAMPLING - 0.5))
    h = 2 * np.pi / m
    th = np.mod(-theta, 2 * np.pi)                        # e^{+ikθ} = e^{−ik(−θ)}: the FFT's sign
    l0 = np.round(th / h).astype(np.int64)
    idx = l0[:, None] + np.arange(-NUFFT_HALF_WIDTH, NUFFT_HALF_WIDTH + 1)[None, :]
    spread = c[:, None] * np.exp(-(idx * h - th[:, None]) ** 2 / (4 * tau))
    grid = np.zeros(m, np.complex128)
    np.add.at(grid, np.mod(idx, m).ravel(), spread.ravel())
    k = np.arange(-half, n_modes - half)
    return np.fft.fft(grid)[np.mod(k, m)] / m * np.sqrt(np.pi / tau) * np.exp(k ** 2 * tau)


def power(dt, values, mask, f_max: float = PERIODOGRAM_RANGE[1], n_grid: int = PERIODOGRAM_N) -> np.ndarray:
    """One star's power on the grid to ``f_max`` (module docstring), float32 (``n_grid``,); zeros under three G rows."""
    use = np.asarray(mask, bool) & (np.asarray(values)[:, _BAND_G] > 0)
    if use.sum() < 3:
        return np.zeros(n_grid, np.float32)
    t = np.asarray(dt, np.float64)[use]
    w = 1.0 / np.maximum(np.asarray(values, np.float64)[use, _SIGMA], 1e-12) ** 2
    w = w / w.sum()
    y = np.asarray(values, np.float64)[use, _Y]
    yc = y - np.sum(w * y)
    f0, f1 = PERIODOGRAM_RANGE[0], f_max
    theta = 2 * np.pi * (f1 - f0) / (n_grid - 1) * t
    shift = np.exp(2j * np.pi * f0 * t)
    s1 = nufft_type1(theta, w * shift, n_grid)
    sy = nufft_type1(theta, w * yc * shift, n_grid)
    s2 = nufft_type1(2 * theta, w * shift ** 2, n_grid)
    C, S, YC, YS = s1.real, s1.imag, sy.real, sy.imag
    CC = 0.5 * (1 + s2.real) - C ** 2
    SS = 0.5 * (1 - s2.real) - S ** 2
    CS = 0.5 * s2.imag - C * S
    YY = np.sum(w * yc ** 2)
    p = (SS * YC ** 2 + CC * YS ** 2 - 2 * CS * YC * YS) / np.maximum(YY * (CC * SS - CS ** 2), 1e-30)
    return np.clip(p, 0.0, 1.0).astype(np.float32)


def peaks(dt, values, mask, k: int, f_max: float = PERIODOGRAM_RANGE[1], n_grid: int = PERIODOGRAM_N) -> np.ndarray:
    """One star's k highest peaks as 3k features (module docstring), float32, on the grid to ``f_max``."""
    f = np.linspace(PERIODOGRAM_RANGE[0], f_max, n_grid)
    p = power(dt, values, mask, f_max, n_grid).astype(np.float64)
    left = np.concatenate([[-1.0], p[:-1]])
    right = np.concatenate([p[1:], [-1.0]])
    score = np.where((p > left) & (p >= right) & (p > 0), p, -1.0)
    idx = np.argsort(-score, kind="stable")[:k]           # the highest first, ties to the lower frequency
    found = score[idx] > 0
    pw = np.where(found, score[idx], 0.0)
    lo, hi = np.clip(idx - 1, 0, f.size - 1), np.clip(idx + 1, 0, f.size - 1)
    curve = p[lo] - 2 * p[idx] + p[hi]
    shift = np.where(curve < 0, np.clip(0.5 * (p[lo] - p[hi]) / np.where(curve < 0, curve, -1.0), -0.5, 0.5), 0.0)
    f_peak = f[idx] + shift * (f[1] - f[0])
    logf = np.where(found, (np.log10(f_peak) - PEAK_CENTRE) / PEAK_SCALE, 0.0)
    odds = np.where(found, np.log(np.clip(pw, 1e-6, 1 - 1e-6) / np.clip(1 - pw, 1e-6, 1.0)) / 4.0, 0.0)
    return np.stack([logf, pw, odds], axis=1).reshape(-1).astype(np.float32)


def batch_peaks(batch: dict, k: int, f_max: float = PERIODOGRAM_RANGE[1], n_grid: int = PERIODOGRAM_N) -> np.ndarray:
    """Every star's peaks for a ``stream.pack`` batch, (B, 3k) float32: what the loader packs as ``batch["peaks"]``."""
    return np.stack([peaks(t, v, m, k, f_max, n_grid)
                     for t, v, m in zip(batch["dt"], batch["values"], batch["mask"], strict=True)])
