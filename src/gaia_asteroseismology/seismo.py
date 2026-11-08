"""
Single-star asteroseismology toolkit for sparse Gaia-like sampling.

Units: time in days, frequency in d^-1; PSDs one-sided in cycles per day
(conventions.py defines the units, the µHz conversion and the PSD normalisation).

Contents
  * likelihood grids over trial frequency:
      ls_grid      sinusoid + linear nuisance regressors (generalised Lomb-Scargle)
      gp_grid      celerite2 SHO (+ optional seismic background) profile likelihood
  * frequency priors and grid posteriors
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import celerite2
from celerite2 import terms

from .conventions import microhertz_to_per_day, one_sided_psd, per_day_to_microhertz
from .physics.scaling_relations import granulation_frequency, large_separation
from .stars.solar_like import solar_like_kernel


# ---------------------------------------------------------------- likelihood grids
def freq_grid(T, fmin=1e-3, fmax=0.4, oversample=5):
    return np.arange(fmin, fmax, 1.0 / (oversample * T))


def ls_grid(t, y, sigma, freqs, X=None):
    """Profile log-likelihood of a sinusoid at each trial frequency.

    Model: y = X beta + A cos + B sin + white noise (sigma known). X (n, p) holds
    nuisance regressors (default: a constant). Returns Delta chi^2 / 2 relative to
    the nuisance-only model, i.e. log L(f) - log L_0. Exact, vectorised over f.
    """
    t = np.asarray(t, float)
    w = 1.0 / np.broadcast_to(sigma, t.shape)
    X = np.ones((t.size, 1)) if X is None else np.asarray(X, float)
    Xw = X * w[:, None]
    yw = y * w
    Gi = np.linalg.pinv(Xw.T @ Xw)
    proj = lambda V: V - Xw @ (Gi @ (Xw.T @ V))
    r = proj(yw[:, None])[:, 0]
    ph = 2 * np.pi * np.outer(t, freqs)
    C = proj(np.cos(ph) * w[:, None])
    S = proj(np.sin(ph) * w[:, None])
    bc, bs = r @ C, r @ S
    cc, ss, cs = np.sum(C * C, 0), np.sum(S * S, 0), np.sum(C * S, 0)
    det = cc * ss - cs**2
    dchi2 = (ss * bc**2 - 2 * cs * bc * bs + cc * bs**2) / np.where(det > 0, det, np.inf)
    return 0.5 * dchi2


def gp_grid(t, y, sigma, freqs, Qs=(5.0, 20.0, 80.0), model="sho"):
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


def dnu_scan(t, y, sigma, f0, factors, Qs=(5.0, 20.0, 80.0)):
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


def gp_grid2d(t, y, sigma, freqs, factors, Qs=(8.0, 40.0)):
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


# ---------------------------------------------------------------- priors / posteriors
def lognormal_prior(freqs, centre, width_dex):
    """log density (per unit f) of a log-normal prior on frequency."""
    z = (np.log10(freqs) - np.log10(centre)) / width_dex
    return -0.5 * z**2 - np.log(freqs)


def loguniform_prior(freqs):
    return -np.log(freqs)


def map_freq(freqs, loglike, logprior):
    return freqs[np.argmax(loglike + logprior)]


def posterior(freqs, loglike, logprior):
    lp = loglike + logprior
    p = np.exp(lp - lp.max())
    return p / np.trapezoid(p, freqs)


def nuisance_matrix(fov, psi=None, extra=None):
    """Design matrix of systematics: one offset per FoV, scan-angle terms cos/sin 2 psi."""
    cols = [(fov == 1).astype(float), (fov == 2).astype(float)]
    if psi is not None:
        cols += [np.cos(2 * psi), np.sin(2 * psi)]
    if extra is not None:
        cols += list(np.atleast_2d(extra))
    return np.stack(cols, -1)
