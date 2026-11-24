"""A per-star method's error propagated to the population's exponents, from its terms on shifted population densities
(T1.15 (c)–(d); study 55; lab notebook A44).

For each star, a method (a grid arm) and the converged reference each give the star's term log I on population
densities whose centres are shifted by (o_x, o_d) in (log ν_max, log Δν) from the truth (``grid_refinement``). Their
difference δ(o) = log Î − log I, its constant removed, is fitted near o = 0 by a plane,

    δ(o) ≈ c + g_x o_x + g_d o_d,

over the offsets within ``reach``: g_x, g_d are the error's gradients in the centre [nat per dex]. In the budget model
(``population_budget``) a change of an exponent moves the star's centre by the exponent's change times its centred
(ℓ − ℓ₀) or (τ − τ₀), so

    ∂δ/∂b₁ = g_x (ℓ − ℓ₀),  ∂δ/∂c₁ = g_x (τ − τ₀),  ∂δ/∂b₂ = g_d (ℓ − ℓ₀),  ∂δ/∂c₂ = g_d (τ − τ₀),

and the shared gradient m (A44) is the population's average, each S/N stratum weighted by its share of T1 and its stars
equally within it (``stratum_mean``); its sampling error from the stars' spread. The reference's own curvature in the
centre, −∂² log I/∂o_x², is the star's exact information about the centre, to set against the Fisher approximation
1/(C_y,xx + w_x²) (study 54).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``offsets``         o           the densities' centre shifts (o_x, o_d) [dex], (n, 2)
``delta``           δ           a method's term less the reference's [nat], (n,)
``g_x``, ``g_d``    g           δ's gradient in the centre [nat/dex]
``shares``          —           each S/N stratum's share of T1
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "Measuring a method's error"; PLAN T1.15.
"""
from __future__ import annotations

import numpy as np

from .population_budget import ELL0, TAU0


def centre_gradient(offsets, delta, reach: float = 0.1) -> tuple[float, float]:
    """(g_x, g_d) [nat/dex]: a plane fitted to δ over the offsets with |o_x| ≤ ``reach``."""
    o = np.asarray(offsets, float)
    d = np.asarray(delta, float)
    m = np.abs(o[:, 0]) <= reach + 1e-12
    A = np.column_stack([np.ones(m.sum()), o[m, 0], o[m, 1]])
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    return float(coef[1]), float(coef[2])


def exponent_gradients(g_x, g_d, ell, tau) -> dict:
    """∂δ/∂(b₁, c₁, b₂, c₂) per star (module docstring)."""
    dl, dt = np.asarray(ell, float) - ELL0, np.asarray(tau, float) - TAU0
    return {"b1": np.asarray(g_x) * dl, "c1": np.asarray(g_x) * dt, "b2": np.asarray(g_d) * dl,
            "c2": np.asarray(g_d) * dt}


def stratum_mean(values, strata, shares) -> tuple[float, float]:
    """The population's mean of ``values`` (each stratum weighted by its share, its stars equally) and its standard
    error."""
    v, s = np.asarray(values, float), np.asarray(strata, int)
    shares = np.asarray(shares, float) / np.sum(shares)
    mean, var = 0.0, 0.0
    for k, w in enumerate(shares):
        x = v[s == k]
        if x.size == 0:
            continue
        mean += w * x.mean()
        var += w**2 * (x.var(ddof=1) / x.size if x.size > 1 else x[0] ** 2)
    return float(mean), float(np.sqrt(var))


def centre_curvature(offsets, terms, reach: float = 0.1) -> float:
    """−∂² log I/∂o_x² at the centre [1/dex²] from a quadratic fitted over o_x (o_d = 0, |o_x| ≤ ``reach``)."""
    o = np.asarray(offsets, float)
    t = np.asarray(terms, float)
    m = (np.abs(o[:, 1]) < 1e-12) & (np.abs(o[:, 0]) <= reach + 1e-12)
    a = np.polyfit(o[m, 0], t[m], 2)
    return float(-2 * a[0])
