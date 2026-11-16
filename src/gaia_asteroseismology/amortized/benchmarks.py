"""Synthetic posteriors with exact samples and densities, for testing the score head (M10.4; studies 20, 23, 24).

A conditional family p(φ | z) in three dimensions, shaped like our posteriors, the member chosen by a condition
(kind, log₁₀ w, m, e):

    gauss    N(m, diag s²), s = min(w (10, 1, 3), 0.5): broad in amplitude, narrow in frequency
    alias    two such modes along the frequency axis, φ₁ shifted by δ, weights a and 1 − a
    edge     the amplitude cut at the prior's edge φ₀ = −1, the centre within a couple of widths of it
    banana   φ₂ = m₂ + s₂ (ξ₂ + β (ξ₀² − 1)): the A–Q banana

with δ, a, β set by the extras e ∈ [0, 1]². The head is conditioned on z = [one-hot kind, standardized log₁₀ w, the
effective centre, e] (``condition_vector``). The metrics compare a head's samples and densities with the exact ones:
a sliced Wasserstein distance in true widths, the alias-weight error and the mass past the edge (``sample_metrics``),
the spread of log q − log p at exact points (``density_metrics``), and the efficiency of the weights p/q at the head's
own samples, (Σw)² / (n Σw²) (``ess_fraction``). ``matched`` gives each SDE the same smallest noise σ(ε) = σ₀.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``kind``            —           gauss, alias, edge, banana (0 … 3)
``logw``            log₁₀ w     the member's width, on the frequency axis
``m``               m           centre (before the edge's shift)
``e``               e           extras setting δ, a, β
``s``               s           the member's widths per coordinate
``sigma_zero``      σ₀          every SDE's smallest noise level
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The score head"; the lab notebook (notes/lab_notebook),
Chapters A21 and A23 (studies 20 and 23).
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm

from .sde import SDES

F32 = jnp.float32

KINDS = ("gauss", "alias", "edge", "banana")
PLANES = {"gauss": (0, 1), "alias": (0, 1), "edge": (0, 1), "banana": (0, 2)}
D = 3
LOG_WIDTH = (-3.0, -0.5)
STRETCH = np.array([10.0, 1.0, 3.0], np.float32)
MAX_SCALE = 0.5
Z_DIM = len(KINDS) + 1 + D + 2
SIGMA_ZERO = 1e-4
WIDTHS = (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5)
CENTRE, EXTRA = (0.2, -0.3, 0.1), (0.8, 0.3)
N_EXACT = 20000


def matched(name: str, sigma_zero: float = SIGMA_ZERO):
    """The SDE ``name`` with its smallest noise level σ(ε) = σ₀ (VE, TSVE through σ_min, the others through ε)."""
    sde = SDES[name]()
    if name in ("ve", "tsve"):
        return dataclasses.replace(sde, sigma_min=sigma_zero)
    lo, hi = np.log(1e-12), np.log(0.5)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(sde.sigma(jnp.float32(np.exp(mid)))) < sigma_zero else (lo, mid)
    return dataclasses.replace(sde, epsilon=float(np.exp(0.5 * (lo + hi))))


def scales(logw):
    return jnp.minimum(10.0 ** jnp.asarray(logw, F32)[..., None] * STRETCH, MAX_SCALE).astype(F32)


def members(kind, logw, m, e):
    """The parameters of each member: centre (after the edge's shift), widths, alias shift and weight, bend."""
    s = scales(logw)
    m0 = jnp.where(kind == 2, -1.0 + (-0.5 + 2.5 * e[..., 0]) * s[..., 0], m[..., 0])
    m = jnp.concatenate([m0[..., None], m[..., 1:]], -1)
    delta = jnp.sign(e[..., 0] - 0.5) * (0.05 + 0.25 * jnp.abs(2 * e[..., 0] - 1))
    weight = 0.5 + 0.45 * e[..., 1]
    beta = 0.5 + 1.5 * e[..., 0]
    return m, s, delta, weight, beta


def condition_vector(kind, logw, m, e):
    m_eff = members(kind, logw, m, e)[0]
    centre = (np.mean(LOG_WIDTH), 0.5 * (LOG_WIDTH[1] - LOG_WIDTH[0]))
    return jnp.concatenate([jax.nn.one_hot(kind, len(KINDS), dtype=F32), ((logw - centre[0]) / centre[1])[..., None],
                            m_eff, e], -1).astype(F32)


def draw_conditions(key, n):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    kind = jax.random.randint(k1, (n,), 0, len(KINDS))
    logw = jax.random.uniform(k2, (n,), F32, *LOG_WIDTH)
    m = jax.random.uniform(k3, (n, D), F32, -0.7, 0.7)
    e = jax.random.uniform(k4, (n, 2), F32)
    return kind, logw, m, e


def sample_targets(key, kind, logw, m, e):
    """One exact draw per condition (…, D)."""
    m, s, delta, weight, beta = members(kind, logw, m, e)
    k1, k2, k3 = jax.random.split(key, 3)
    xi = jax.random.normal(k1, s.shape, F32)
    gauss = m + s * xi
    second = jax.random.uniform(k2, kind.shape) > weight
    alias = gauss.at[..., 1].add(jnp.where(second, delta, 0.0))
    lower = (-1.0 - m[..., 0]) / s[..., 0]
    edge = gauss.at[..., 0].set(m[..., 0] + s[..., 0] * jax.random.truncated_normal(k3, lower, jnp.inf, kind.shape, F32))
    banana = gauss.at[..., 2].set(m[..., 2] + s[..., 2] * (xi[..., 2] + beta * (xi[..., 0] ** 2 - 1)))
    choice = jnp.stack([gauss, alias, edge, banana])
    return jnp.take_along_axis(choice, kind[None, ..., None].astype(int) * jnp.ones((1, 1, D), int), 0)[0]


def log_target(x, kind, logw, m, e):
    """log p(x | z) for one condition at points x (n, D)."""
    m, s, delta, weight, beta = members(kind, logw, m, e)
    log_s = jnp.sum(jnp.log(s))

    def gaussian(centre):
        return jnp.sum(norm.logpdf((x - centre) / s), -1) - log_s

    gauss = gaussian(m)
    alias = jnp.logaddexp(jnp.log(weight) + gauss, jnp.log1p(-weight) + gaussian(m.at[1].add(delta)))
    edge = jnp.where(x[:, 0] >= -1.0, gauss - log_ndtr((m[0] + 1.0) / s[0]), -jnp.inf)
    xi0 = (x[:, 0] - m[0]) / s[0]
    xi2 = (x[:, 2] - m[2]) / s[2] - beta * (xi0**2 - 1)
    banana = (norm.logpdf(xi0) + norm.logpdf((x[:, 1] - m[1]) / s[1]) + norm.logpdf(xi2)) - log_s
    return jnp.stack([gauss, alias, edge, banana])[kind]


def test_conditions():
    """The 24 fixed conditions of the evaluation: every kind at every width, one centre and one set of extras."""
    kind = np.repeat(np.arange(len(KINDS)), len(WIDTHS))
    logw = np.tile(np.array(WIDTHS, np.float32), len(KINDS))
    m = np.tile(np.array(CENTRE, np.float32), (len(kind), 1))
    e = np.tile(np.array(EXTRA, np.float32), (len(kind), 1))
    return jnp.asarray(kind), jnp.asarray(logw), jnp.asarray(m), jnp.asarray(e)


def exact_samples(conditions, n=N_EXACT, seed=20):
    kind, logw, m, e = conditions
    rep = [jnp.repeat(a[:, None], n, 1) for a in (kind, logw)] + [jnp.repeat(a[:, None], n, 1) for a in (m, e)]
    return np.asarray(sample_targets(jax.random.PRNGKey(seed), *rep))


def sample_metrics(x, exact, conditions, projections):
    """Errors of samples x (C, n, D) against exact samples (C, n_exact, D), in units of the true widths."""
    kind, logw, m, e = (np.asarray(a) for a in conditions)
    mean, std = exact.mean(1, keepdims=True), exact.std(1, keepdims=True)
    xw, ew = (x - mean) / std, (exact - mean) / std
    levels = (np.arange(x.shape[1]) + 0.5) / x.shape[1]
    sliced = np.array([np.mean([np.mean(np.abs(np.quantile(a @ p, levels) - np.quantile(b @ p, levels)))
                                for p in projections]) for a, b in zip(xw, ew, strict=True)])
    m_eff, _, delta, weight, _ = (np.asarray(v) for v in members(*conditions))
    split = m_eff[:, 1] + delta / 2
    upper = np.where(delta[:, None] > 0, x[..., 1] > split[:, None], x[..., 1] < split[:, None])
    alias_error = np.where(kind == 1, np.abs(upper.mean(1) - (1 - weight)), np.nan)
    leak = np.where(kind == 2, (x[..., 0] < -1.0).mean(1), np.nan)
    return {"mean": np.abs(xw.mean(1)).max(-1), "spread": np.abs(xw.std(1) - 1).max(-1), "sliced": sliced,
            "alias": alias_error, "leak": leak}


def density_metrics(lq, lp):
    """log q − log p at exact points: its median (a bias) and its spread (what the importance weights feel)."""
    return {"median": np.median(lq - lp, -1), "scatter": np.std(lq - lp, -1)}


def ess_fraction(lq, lp):
    """The effective sample size of the weights p/q at the model's own samples, as a fraction of their number."""
    logw = np.where(np.isfinite(lp), lp - lq, -np.inf)
    logw = logw - logw.max(-1, keepdims=True)
    w = np.exp(logw)
    return w.sum(-1) ** 2 / (w.shape[-1] * (w**2).sum(-1))
