"""Per-star light-curve likelihoods as Gaussian mixtures in (log νmax, log Δν), full or compressed.

The 2D likelihood grid of a star (``likelihoods.gp_loglike_grid_2d``, over νmax and the factor
c_Δν) becomes a mixture over cells p in y = (log₁₀ νmax, log₁₀ Δν):

    L(y) ≈ Σ_p w_p N(y | μ_p, Σ_p),

with log w_p = log L_p + log(cell area), μ_p the cell centre, and Σ_p the variance of a uniform
cell (Δ²/12 on each axis, with the correlation the Δν(νmax) relation induces). ``compress``
keeps the K basins of the νmax profile with the most weight, each moment-matched to one 2D
Gaussian. ``pad`` stacks stars into arrays of equal component count (padding weight −∞).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lw``              log w_p     log weight of component p
``mu``              μ_p         component mean in (log νmax, log Δν)
``S``               Σ_p         covariance as (Σ₁₁, Σ₁₂, Σ₂₂)
``inu``             —           νmax grid index of each component
``factors``         c_Δν        Δν factors of the 2D grid
``K``               K           components kept per star
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B6, "The stellar relations"; the lab notebook (notes/lab_notebook), Chapter A4.
"""
from __future__ import annotations

import numpy as np

from ..star_inference.frequency_grid import frequency_grid
from ..stars.solar_like import large_separation


def grid_components(r, factors):
    """Full (nu_max, Delta nu) grid as mixture components in (log nu, log Dnu) space."""
    fr = frequency_grid(r["T"])
    L2 = r["L2"].astype(float)
    df = fr[1] - fr[0]
    dlc = np.log10(factors[1] / factors[0])
    dlnu = df / (fr * np.log(10))
    lw = L2 + np.log(dlnu)[:, None] + np.log(dlc)
    mu1 = np.broadcast_to(np.log10(fr)[:, None], L2.shape)
    mu2 = np.log10(large_separation(fr))[:, None] + np.log10(factors)[None, :]
    s11 = np.broadcast_to((dlnu**2 / 12)[:, None], L2.shape)
    s12 = 0.772 * s11
    s22 = dlc**2 / 12 + 0.772**2 * s11
    ok = np.isfinite(lw)
    return dict(lw=lw[ok], mu=np.stack([mu1[ok], mu2[ok]], 1),
                S=np.stack([s11[ok], s12[ok], s22[ok]], 1), inu=np.nonzero(ok)[0])


def compress(comp, K, core=None):
    """Keep the K strongest modes of the nu_max profile; each mode is moment-matched to a 2D Gaussian."""
    lw, mu, S, inu = comp["lw"], comp["mu"], comp["S"], comp["inu"]
    nf = inu.max() + 1
    prof = np.full(nf, -np.inf)
    np.logaddexp.at(prof, inu, lw)
    # basins between consecutive local minima of the profile
    mins = np.r_[0, np.nonzero(np.r_[False, (prof[1:-1] <= prof[:-2]) & (prof[1:-1] < prof[2:]), False])[0], nf]
    basin = np.searchsorted(mins, inu, side="right") - 1
    nb = len(mins)
    Wl = np.full(nb, -np.inf)
    np.logaddexp.at(Wl, basin, lw)
    top = np.argsort(Wl)[::-1][:K]
    top = top[np.isfinite(Wl[top])]
    lws, mus, Ss = [], [], []
    for b in top:
        sel = basin == b
        if core is not None:              # moment-match only the peak of the basin (keep its total weight)
            sel = sel & (lw > lw[sel].max() - core)
        w = np.exp(lw[sel] - np.logaddexp.reduce(lw[sel]))
        mb = w @ mu[sel]
        d = mu[sel] - mb
        c11 = w @ (d[:, 0] ** 2) + w @ S[sel, 0]
        c12 = w @ (d[:, 0] * d[:, 1]) + w @ S[sel, 1]
        c22 = w @ (d[:, 1] ** 2) + w @ S[sel, 2]
        lws.append(Wl[b])
        mus.append(mb)
        Ss.append([c11, c12, c22])
    return dict(lw=np.array(lws), mu=np.array(mus), S=np.array(Ss), inu=None)


def pad(comps):
    P = max(c["lw"].size for c in comps)
    B = len(comps)
    lw = np.full((B, P), -np.inf)
    mu = np.zeros((B, P, 2))
    S = np.tile(np.array([1e-6, 0.0, 1e-6]), (B, P, 1))
    for i, c in enumerate(comps):
        k = c["lw"].size
        lw[i, :k], mu[i, :k], S[i, :k] = c["lw"], c["mu"], c["S"]
    return lw, mu, S
