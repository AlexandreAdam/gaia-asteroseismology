"""The noise of one star: error scale, jitter and a mixture of outliers (design M5, D5; DP1, DP2).

The reported error σ_j of row j (band b_j) is corrected by an error scale s_b and a jitter j,

    v_j = s_b² σ_j² + j²,

and a fraction ε of rows are outliers drawn from a broader distribution,

    e_j ~ (1 − ε) N(0, v_j) + ε N(0, v_j + o_j²),     o_j = max(k σ_j, o_min).

The floor o_min (in relative flux) matters: real outliers are not a few σ but up to tens of percent
of the flux (a wrong calibration, another source's flux). An outlier component only k σ wide charges
such rows quadratically again, and the signal model ends up absorbing them.

**Jitter.** j is marginalised on a small grid with a discrete prior (``JitterPrior``): a half-normal
of scale τ for now; a map j(Ω, G) can replace τ later without changing anything else. Two forms:
*additive* (v_j = s_b²σ_j² + j², a noise floor in relative flux) and *relative*
(v_j = (s_b² + η²) σ_j², a per-star error scale, with η on the grid), chosen by ``relative_jitter``.

**Outliers by EM.** The mixture couples every row to the GP, so its likelihood has no closed form.
The latent indicator of row j is handled by EM with Gaussian steps. Given effective variances u
(start: u = v), the Gaussian model y ~ N(0, S(u)), S(u) = K + diag(u) + XΛXᵀ, predicts row j from
all the others (leave-one-out, LOO) with

    r_j = y_j − E[y_j | y₋ⱼ] = [S⁻¹y]_j / [S⁻¹]_jj,   Var = 1/[S⁻¹]_jj = w_j + u_j,

where w_j is the variance of the model's prediction of the signal at row j. The LOO residual is what
an outlier shows: a flexible GP would bend towards a spike, and the posterior-mean residual would hide
it. The responsibility of the outlier component and the new effective precision are

    γ_j = ε N(r_j; 0, w_j + v_j + o_j²) / [(1 − ε) N(r_j; 0, w_j + v_j) + ε N(r_j; 0, w_j + v_j + o_j²)],
    1/u_j = (1 − γ_j)/v_j + γ_j/(v_j + o_j²),

iterated to convergence; an outlier gets a large u_j and stops pulling the fit. The log likelihood
reported swaps each row's Gaussian LOO factor for its mixture LOO factor,

    log p(y) ≈ log N(y; 0, S(u)) + Σ_j [ log mix_j(r_j) − log N(r_j; 0, w_j + u_j) ],

exact when the rows are independent (no signal, no columns), an approximation otherwise (tested
against brute-force sums over the 2ⁿ indicator configurations). The diagonal of S⁻¹ costs n solves,
so the EM runs only where it matters (design D4: the refine). With γ held fixed (the screen), the
correction uses the posterior-mean residual ê_j = u_j [S⁻¹y]_j instead, which needs no diagonal:

    log p(y) ≈ log N(y; 0, S(u)) + Σ_j [ log mix_j(ê_j) − log N(ê_j; 0, u_j) ],

also exact for independent rows; it only ranks frequencies, the refine recomputes with LOO.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``error_scale``     s_b         scale of the reported errors, per band
``jitter``          j           extra white noise added in quadrature
``outlier_rate``    ε           fraction of outlier rows
``outlier_scale``   k           outlier width in units of the reported error
``outlier_floor``   o_min       smallest outlier width [relative flux]
``relative_jitter`` —           jitter as a fraction η of σ_j (a per-star error scale)
``variance``        v_j         s_b² σ_j² + j²
``effective``       u_j         EM effective variance of row j
``gamma``           γ_j         posterior probability that row j is an outlier
``loo``             r_j         leave-one-out residual of row j
``w``               w_j         variance of the LOO prediction of the signal
==================  ==========  ===============================================================

Reference: notes/likelihood.tex, section "The noise" (M6: LaTeX math reference).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import logsumexp

from .marginal_likelihood import Marginal, Solver, marginal_loglike

LOG_2PI = float(np.log(2.0 * np.pi))


def _log_normal(x, var):
    return -0.5 * (x * x / var + np.log(var) + LOG_2PI)


@dataclass(frozen=True)
class JitterPrior:
    """A discrete prior on the jitter: grid values and their normalised log weights."""

    values: np.ndarray
    log_weights: np.ndarray

    def __post_init__(self):
        v = np.atleast_1d(np.asarray(self.values, float))
        lw = np.atleast_1d(np.asarray(self.log_weights, float))
        if v.shape != lw.shape or np.any(v < 0):
            raise ValueError("jitter values must be non-negative, one log weight each")
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "log_weights", lw - logsumexp(lw))

    @classmethod
    def none(cls) -> JitterPrior:
        """No jitter: j = 0."""
        return cls([0.0], [0.0])

    @classmethod
    def half_normal(cls, scale: float,
                    grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)) -> JitterPrior:
        """j on scale × grid with weights ∝ exp(−j²/2τ²), τ = scale."""
        if scale <= 0:
            raise ValueError("scale must be positive")
        g = np.asarray(grid, float)
        return cls(scale * g, -0.5 * g**2)


@dataclass(frozen=True)
class NoiseModel:
    """Error scale per band, a jitter prior, and the outlier mixture (module docstring)."""

    error_scale: tuple = (1.0, 1.0, 1.0)
    jitter: JitterPrior = field(default_factory=JitterPrior.none)
    outlier_rate: float = 0.0
    outlier_scale: float = 10.0
    outlier_floor: float = 0.0
    relative_jitter: bool = False

    def __post_init__(self):
        if min(self.error_scale) <= 0 or not 0 <= self.outlier_rate < 1 or self.outlier_scale <= 0:
            raise ValueError("need error_scale > 0, 0 ≤ outlier_rate < 1, outlier_scale > 0")

    def variance(self, sigma, band, jitter: float = 0.0) -> np.ndarray:
        """v_j = s_b² σ_j² + j² (additive) or (s_b² + j²) σ_j² (relative)."""
        s = np.asarray(self.error_scale, float)[np.asarray(band, np.int64)]
        sigma = np.asarray(sigma, float)
        if self.relative_jitter:
            return (s**2 + jitter**2) * sigma**2
        return (s * sigma) ** 2 + jitter**2


@dataclass(frozen=True)
class NoiseFit:
    """The likelihood with the noise model, and what it says about each row."""

    log_likelihood: float          # jitter marginalised
    gamma: np.ndarray              # outlier probability per row (at the most probable jitter)
    effective_variance: np.ndarray # u_j at the most probable jitter
    jitter_log_posterior: np.ndarray
    marginal: Marginal             # Gaussian step at the most probable jitter
    iterations: int


def _mixture_terms(r, w, v, out_var, rate):
    good = np.log1p(-rate) + _log_normal(r, w + v)
    bad = np.log(rate) + _log_normal(r, w + v + out_var)
    log_mix = np.logaddexp(good, bad)
    return log_mix, np.exp(bad - log_mix)


def _loo(res, u):
    """LOO residual and the signal part of its variance."""
    d = res.inverse_diag
    return res.inverse_y / d, np.maximum(1.0 / d - u, 0.0)


def _fit_one(make_solver, y, v, out_var, rate, X, prior_var, gamma, max_iter, tol):
    """Gaussian (rate 0), EM, or a fixed-γ evaluation at one jitter value."""
    if rate == 0:
        res = marginal_loglike(make_solver(v), y, X, prior_var)
        return res.log_likelihood, np.zeros_like(v), v, res, 0
    if gamma is not None:                    # screen: fixed γ, posterior-mean residual
        g = np.asarray(gamma, float)
        u = 1.0 / ((1 - g) / v + g / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var)
        e_hat = u * res.inverse_y
        log_mix, _ = _mixture_terms(e_hat, 0.0, v, out_var, rate)
        return res.log_likelihood + float(np.sum(log_mix - _log_normal(e_hat, u))), g, u, res, 0
    g = np.zeros_like(v)
    it = 0
    while True:
        u = 1.0 / ((1 - g) / v + g / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var, diagonal=True)
        r, w = _loo(res, u)
        log_mix, g_new = _mixture_terms(r, w, v, out_var, rate)
        it += 1
        if it >= max_iter or np.max(np.abs(g_new - g)) < tol:
            break
        g = g_new
    ll = res.log_likelihood + float(np.sum(log_mix - _log_normal(r, w + u)))
    return ll, g_new, u, res, it


def fit_noise(make_solver: Callable[[np.ndarray], Solver], y, sigma, band, noise: NoiseModel,
              X=None, prior_var=None, gamma=None, max_iter: int = 20,
              tol: float = 1e-3) -> NoiseFit:
    """log p(y) under ``noise``: jitter marginalised on its grid, outliers by EM (or fixed γ).

    ``make_solver(variance)`` builds the solver of the signal plus a diagonal noise with that
    per-row variance (e.g. ``CeleriteSolver`` or ``MultibandSolver``). Passing ``gamma`` skips the
    EM and evaluates the mixture with those outlier probabilities (the cheap screen of design D4).
    """
    y = np.asarray(y, float)
    sigma = np.asarray(sigma, float)
    out_var = np.maximum(noise.outlier_scale * sigma, noise.outlier_floor) ** 2
    fits = [_fit_one(make_solver, y, noise.variance(sigma, band, j), out_var, noise.outlier_rate,
                     X, prior_var, gamma, max_iter, tol) for j in noise.jitter.values]
    lls = np.array([f[0] for f in fits])
    post = noise.jitter.log_weights + lls
    best = int(np.argmax(post))
    ll, g, u, res, it = fits[best]
    return NoiseFit(float(logsumexp(post)), g, u, post - logsumexp(post), res,
                    max(f[4] for f in fits))
