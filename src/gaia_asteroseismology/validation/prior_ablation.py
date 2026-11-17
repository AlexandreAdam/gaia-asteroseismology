"""The solar-like class's posterior under another νmax prior, from a stored likelihood grid (study 26; lab notebook A20).

A solar-like ``LikelihoodGrid`` (``star_inference.class_priors.solar_like_cells``) holds, for each cell c = (νmax_i,
c_j, Γ_k), the likelihood L_c and the prior mass

    m_c = p(log₁₀ νmax_i) · Δ_i / ln 10 · n(z_j) · 1/K       (normalised),

with p the population's density of log₁₀ νmax given the star (a two-component normal mixture), Δ_i the width of node
i in ln νmax, n the standard normal at the Δν factor's node z_j ∈ linspace(−2.5, 2.5, J), and K linewidth nodes of
equal mass. The posterior under another density q of log₁₀ νmax keeps everything but p:

    m'_c ∝ q(log₁₀ νmax_i) · Δ_i · n(z_j),

so it needs no new likelihood. The widths Δ_i are rebuilt from the grid's own νmax nodes (edges halfway between
neighbours, the end cells as wide as their neighbour's half-gap on the inside), and z_j from the rank of c_j among the
grid's Δν factors, so nothing about the star is needed. The population density is recovered the same way, p ∝ m_c / (Δ_i
n(z_j)), which gives its centre for the priors that need one. Priors (``PRIORS``):

    population   q = p: the stored masses (the hierarchical model as E3 ran it)
    broad        q flat in log₁₀ νmax over the grid (about ±1.6 dex around the star's predicted νmax): the model alone
    lognormal    q = N(log₁₀ νmax; μ, w²), μ the population density's mode, w = ``width`` (0.3 dex)

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_mass``        log m_c     the cells' stored prior masses (normalised)
``widths``          Δ_i         widths of the νmax nodes in ln νmax
``z``               z_j         the Δν factor's node, from its rank
``mu``              μ           the population density's mode in log₁₀ νmax [log₁₀ d⁻¹]
``width``           w           the log-normal prior's width [dex]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A20, "The classical pipeline on 10⁴ stars", section "The
model or the prior"; the model book (notes/model), Appendix BB, the class priors.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from ..star_inference.likelihood_grid import LikelihoodGrid

PRIORS = ("population", "broad", "lognormal")
LN10 = np.log(10.0)


def node_widths(nodes) -> np.ndarray:
    """Widths in ln νmax of sorted, distinct ln νmax nodes (module docstring)."""
    x = np.asarray(nodes, float)
    if x.size == 1:
        return np.ones(1)
    edges = np.concatenate([[x[0] - 0.5 * (x[1] - x[0])], 0.5 * (x[1:] + x[:-1]), [x[-1] + 0.5 * (x[-1] - x[-2])]])
    return np.diff(edges)


def structure(grid: LikelihoodGrid) -> dict:
    """Each cell's νmax node, its width Δ_i, its Δν-factor node z_j, and the population's log density at its νmax."""
    numax, c, _ = grid.values.T
    ln_nu = np.log(numax)
    nodes, node = np.unique(ln_nu, return_inverse=True)
    widths = node_widths(nodes)[node]
    factors, rank = np.unique(c, return_inverse=True)
    z = np.linspace(-2.5, 2.5, factors.size)[rank] if factors.size > 1 else np.zeros(c.size)
    log_rest = np.log(widths) + norm.logpdf(z)
    log_p = grid.log_mass - log_rest                                  # log p(log₁₀ νmax) + const, per cell
    return {"log10_numax": ln_nu / LN10, "log_rest": log_rest, "log_p": log_p}


def reweighted_log_mass(grid: LikelihoodGrid, prior: str, width: float = 0.3) -> np.ndarray:
    """The cells' normalised log masses under ``prior`` (module docstring)."""
    if prior == "population":
        lm = np.asarray(grid.log_mass, float)
    else:
        s = structure(grid)
        if prior == "broad":
            lm = s["log_rest"]
        elif prior == "lognormal":
            mu = s["log10_numax"][np.argmax(s["log_p"])]
            lm = s["log_rest"] + norm.logpdf(s["log10_numax"], mu, width)
        else:
            raise ValueError(f"prior must be one of {PRIORS}")
    return lm - logsumexp(lm)


def posterior(grid: LikelihoodGrid, prior: str, width: float = 0.3) -> np.ndarray:
    """P(c | y) under ``prior``."""
    lp = reweighted_log_mass(grid, prior, width) + grid.log_likelihood
    return np.exp(lp - logsumexp(lp))
