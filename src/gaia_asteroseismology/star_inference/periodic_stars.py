"""Unflagged variables among the quiet stars: each star's strongest sinusoid, tested against the noise model
(2026-12-11; PLAN T1.35; DR4 book, "Unflagged variables in the quiet sample").

The quiet sample is chosen from the catalogue alone (G, parallax, absolute magnitude, RUWE, colour, not flagged
``VARIABLE``), and 18 % of the CCD sample's quiet stars turned out to vary with periods of days (rotation, most
likely): enough to carry the day-scale excess the instrument model is fitted to. So each calibrator's light curve is
searched for a period, and a star with a significant one leaves the calibrators.

**Why not the white-noise periodogram.** The Lomb–Scargle periodogram with errors and Baluev's false-alarm bound assume
white noise. The instrument's noise is not white (weeks, the drift, the fields' offsets): light curves drawn from the
noise model alone, at real stars' epochs, came out "periodic" (FAP < 10⁻³) in 14–19 % of stars at every G, at every
period from 0.5 to 100 d, about as often as the real stars (17–32 %). A cut on it would take out the noisiest
instrument realisations and bias the calibrators low.

**The test.** For star k with epochs y_k, the noise model's covariance S_k = S_k(θ) (``noise_star_fit``, one white
level, λ = 1) and the columns X_k integrated flat (the mean, and the window's and saturation's where the star has them),
the restricted projection Π_k and M_k = y_kᵀΠ_k y_k with d_k = n_k − p_k contrasts. A sinusoid at frequency f,
A_f = [cos 2πft, sin 2πft], explains

    Δχ²(f) = b_fᵀ (A_fᵀ Π_k A_f)⁻¹ b_f,      b_f = A_fᵀ Π_k y_k,

and its F statistic, blind to the star's scale λ_k (S_k → λ S_k leaves it unchanged), is

    F(f) = (Δχ²(f)/2) / ((M_k − Δχ²(f)) / (d_k − 2)).

The star's statistic is the largest over the grid, F*_k = max_f F(f) (``FREQ``: 0.01–2 d⁻¹, periods 0.5–100 d, 5 times
oversampled over a 2 000 d baseline), its period 1/f*. Its distribution under the noise model has no closed form (the
grid's frequencies are not independent), so the threshold is drawn: the same stars' epochs redrawn from the model
(``noise_star_fit.simulate``, the fitted θ, ν, no outlier class), each draw's F*, and

    F_cut = the (1 − α) quantile of the draws' F*,     α = FALSE_RATE = 1 %,

a star **periodic** where F*_k > F_cut. On draws of the v2 fit, F*'s median was ≈ 10 and its 99th percentile ≈ 15
at every G; 9–12 % of the real stars were above it.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``FREQ``            f           the frequency grid [d⁻¹]
``f_star``          F*_k        the star's largest F over the grid
``period``          1/f*        its period [d]
``f_cut``           F_cut       the threshold, from draws under the noise model
``FALSE_RATE``      α           the share of the model's own draws above F_cut
``d``               d_k         n_k − p_k, the star's contrasts
``m``               M_k         yᵀΠy
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "Unflagged variables in the quiet sample, and what is left for the
instrument".
"""
from __future__ import annotations

import numpy as np

from . import noise_star_fit as nsf

FREQ = np.linspace(1 / 100, 2.0, 20000)       # d⁻¹: periods 0.5–100 d, step 10⁻⁴ (5× over a 2 000 d baseline)
FALSE_RATE = 0.01
BLOCK = 4000                                  # frequencies a matrix product (memory: BLOCK × n)


def strongest(t, Pi, beta, m: float, d: float, freq=FREQ) -> tuple[float, float]:
    """One star's largest F over the grid and its period [d] (module docstring), from its projection."""
    t = np.asarray(t, float)
    best, fb = -np.inf, np.nan
    for i in range(0, freq.size, BLOCK):
        ph = 2 * np.pi * np.outer(freq[i:i + BLOCK], t)
        C, S = np.cos(ph), np.sin(ph)
        CP, SP = C @ Pi, S @ Pi
        a, b, c = np.sum(CP * C, 1), np.sum(CP * S, 1), np.sum(SP * S, 1)
        u, v = C @ beta, S @ beta
        dchi = (c * u * u - 2 * b * u * v + a * v * v) / (a * c - b * b)
        j = int(np.argmax(dchi))
        if dchi[j] > best:
            best, fb = float(dchi[j]), float(freq[i + j])
    return (best / 2) / ((m - best) / (d - 2)), 1 / fb


def search(stars: list, theta: dict, nu: float, freq=FREQ) -> dict:
    """Every star's F* and period under θ, ν: arrays in the stars' order."""
    f_star, period = np.full(len(stars), np.nan), np.full(len(stars), np.nan)
    for i, Pi, beta, m, d in nsf.projections(stars, theta, nu):
        f_star[i], period[i] = strongest(stars[i]["t"], Pi, beta, m, d, freq)
    return {"f_star": f_star, "period": period}


def threshold(stars: list, theta: dict, nu: float, c_out: float, rng, false_rate: float = FALSE_RATE,
              freq=FREQ) -> tuple[float, np.ndarray]:
    """F_cut: the (1 − α) quantile of F* over the stars redrawn from the noise model (no outlier class); and the
    draws' F*."""
    draws = nsf.simulate(stars, theta, nu, 0.0, c_out, rng)
    f0 = search(draws, theta, nu, freq)["f_star"]
    return float(np.quantile(f0, 1 - false_rate)), f0
