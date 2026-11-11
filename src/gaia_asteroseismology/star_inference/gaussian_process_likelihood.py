"""Gaussian-process likelihoods of a light curve on grids of trial νmax (and Δν).

*Pre-evidence pipeline* (studies 01–07 and the golden-number regression): kept for those studies; the evidence pipeline
(M5) uses ``star_inference.class_evidence`` and ``signal_models`` instead.

For a stationary GP with kernel k_θ and per-epoch white noise σ_j,

    log L(θ) = log N( y − ȳ | 0, K_θ + diag σ² ),        (K_θ)_ij = k_θ(t_i − t_j),

computed in O(n) with celerite2. Grids are reported relative to white noise,
log L(θ) − log N(y − ȳ | 0, diag σ²).

The kernel at trial frequency f is either one SHO mode centred at f (``model="sho"``) or the
solar-like template ``stars.solar_like_kernel(f)``: three radial modes spaced by the Δν(νmax)
scaling relation plus granulation, so the scaling relations are built into the covariance.
The amplitude is not fitted: the signal variance is fixed to the excess variance of the data,

    v = max( Var(y) − ⟨σ²⟩, ¼ ⟨σ²⟩ ),       a = √( v / n_a ),

with n_a = 1 for one mode and n_a = 1 + 2·0.7² + 0.5² for the template (its variance per a²).
The likelihood is maximised over a small grid of quality factors Q. Trial points where a mode
frequency would be ≤ 0 are left at −∞.

``large_separation_loglike_scan`` fixes νmax and scans the factor c_Δν multiplying Δν(νmax);
``gp_loglike_grid_2d`` evaluates the template on the (νmax, c_Δν) grid.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``, ``y``        t_j, y_j    epochs [d] and data
``sigma``           σ_j         per-epoch error
``freqs``, ``f0``   f           trial νmax [d⁻¹]
``factors``         c_Δν        multipliers of the scaling-relation Δν
``Qs``              Q           quality factors maximised over
``a``               a           rms of the central mode
``ll0``             log L₀      white-noise log likelihood
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: likelihoods" (to be written in M6).
"""
from __future__ import annotations

import celerite2
import numpy as np
from celerite2 import terms

from ..stars.solar_like import large_separation, solar_like_kernel


def gp_loglike_grid(t, y, sigma, freqs, Qs=(5.0, 20.0, 80.0), model="sho"):
    """celerite2 log-likelihood on a grid of trial frequencies.

    model="sho":      one SHO mode centred at f (a stochastic sinusoid);
    model="seismic":  the solar-like template solar_like_kernel(f): three radial modes
                      spaced by the Delta nu scaling relation plus granulation, i.e.
                      the scaling relations are baked into the covariance.
    The total signal variance is fixed to the excess variance of the data (no
    optimisation); the result is maximised over the Q grid.
    Returns log L(f) - log L(white noise).
    """
    t = np.asarray(t, float)
    o = np.argsort(t)
    t, y = t[o], (y - np.mean(y))[o]
    s2 = np.broadcast_to(sigma, t.shape)[o] ** 2
    v = max(np.var(y) - np.mean(s2), 0.25 * np.mean(s2))
    norm = 1.0 if model == "sho" else 1 + 2 * 0.7**2 + 0.5**2
    a = np.sqrt(v / norm)
    gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=1.0, rho=1.0, Q=1.0))
    ll0 = -0.5 * np.sum(y**2 / s2 + np.log(2 * np.pi * s2))
    out = np.full((len(Qs), freqs.size), -np.inf)
    for i, Q in enumerate(Qs):
        for j, f in enumerate(freqs):
            if model == "sho":
                gp.kernel = terms.SHOTerm(sigma=a, rho=1.0 / f, Q=Q)
            else:
                if f - large_separation(f) <= 0:
                    continue
                gp.kernel = solar_like_kernel(f, a, Q)
            gp.compute(t, diag=s2, quiet=True)
            out[i, j] = gp.log_likelihood(y)
    return out.max(0) - ll0


def large_separation_loglike_scan(t, y, sigma, f0, factors, Qs=(5.0, 20.0, 80.0)):
    """log L of the seismic template at fixed nu_max = f0 as a function of Delta nu / Delta nu(f0)."""
    t = np.asarray(t, float)
    o = np.argsort(t)
    t, y = t[o], (y - np.mean(y))[o]
    s2 = np.broadcast_to(sigma, t.shape)[o] ** 2
    v = max(np.var(y) - np.mean(s2), 0.25 * np.mean(s2))
    a = np.sqrt(v / (1 + 2 * 0.7**2 + 0.5**2))
    gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=1.0, rho=1.0, Q=1.0))
    out = np.full((len(Qs), len(factors)), -np.inf)
    for i, Q in enumerate(Qs):
        for j, c in enumerate(factors):
            if f0 - c * large_separation(f0) <= 0:
                continue
            gp.kernel = solar_like_kernel(f0, a, Q, dnu_factor=c)
            gp.compute(t, diag=s2, quiet=True)
            out[i, j] = gp.log_likelihood(y)
    return out.max(0)


def gp_loglike_grid_2d(t, y, sigma, freqs, factors, Qs=(8.0, 40.0)):
    """log L of the seismic template on a (nu_max, Delta nu factor) grid, maximised over Q.

    factors multiply the scaling-relation Delta nu(nu_max). Returns (len(freqs), len(factors))
    relative to the white-noise model, plus the index of the best Q per cell.
    """
    t = np.asarray(t, float)
    o = np.argsort(t)
    t, y = t[o], (y - np.mean(y))[o]
    s2 = np.broadcast_to(sigma, t.shape)[o] ** 2
    v = max(np.var(y) - np.mean(s2), 0.25 * np.mean(s2))
    a = np.sqrt(v / (1 + 2 * 0.7**2 + 0.5**2))
    gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=1.0, rho=1.0, Q=1.0))
    ll0 = -0.5 * np.sum(y**2 / s2 + np.log(2 * np.pi * s2))
    out = np.full((len(Qs), freqs.size, len(factors)), -np.inf)
    for i, Q in enumerate(Qs):
        for j, f in enumerate(freqs):
            for k, c in enumerate(factors):
                if f - c * large_separation(f) <= 0:
                    continue
                gp.kernel = solar_like_kernel(f, a, Q, dnu_factor=c)
                gp.compute(t, diag=s2, quiet=True)
                out[i, j, k] = gp.log_likelihood(y)
    return out.max(0) - ll0, out.argmax(0).astype(np.int8)
