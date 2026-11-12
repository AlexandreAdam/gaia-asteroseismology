"""The noise of one star: the instrument's noise as an input, a provisional per-star excess, and the
outlier mixture fitted by EM (design M5, D5; DP1, DP2).

The noise has two levels, like every nuisance term (``instrument_model``, ``object_nuisance``):

* the **instrument** (shared by all stars, an input here: ``InstrumentModel``): the error scale s_b,
  the jitter j(Ω, G) (a constant or a sky and magnitude map), the outlier rate ε (raised inside
  shared bad epochs) and the outlier width o_j;
* the **object** (this star, marginalised here: ``StarNoise``): an *excess* white noise beyond the
  instrument's, for what is specific to one star (a neighbour the blend columns miss, flicker that
  looks white at Gaia's cadence, a bad reference flux). **Provisional:** off by default; whether it
  is needed once the instrument terms are calibrated is the question of a miscalibration study
  (PLAN.md, DP15).

The variance of row j (band b_j) is

    v_j = s_b² σ_j² + j(Ω, G)² + x²           (additive excess x), or
    v_j = s_b² σ_j² + j(Ω, G)² + η² σ_j²      (relative excess η, a per-star error scale),

and a fraction ε_j of rows are outliers drawn from a broader distribution,

    e_j ~ (1 − ε_j) N(0, v_j) + ε_j N(0, v_j + o_j²).

The width o_j = max(k σ_j, o_min) has a floor because real outliers are not a few σ but up to tens
of percent of the flux (a wrong calibration, another source's flux).

**Excess.** x (or η) is marginalised on a small grid with a discrete prior (``JitterPrior``), a
half-normal of scale τ. In studies 09–11, with the instrument terms at their neutral defaults, the
relative excess stood in for a misestimated error scale, an instrument term (the same stopgap as a
per-star drift basis).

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
``error_scale``     s_b         scale of the reported errors, per band (instrument)
``jitter_map``      j(Ω, G)     the instrument's jitter, a constant or a map (instrument)
``jitter``          x, η        the star's excess noise (provisional), additive or relative
``outlier_rate``    ε_j         prior probability that row j is an outlier (instrument)
``relative_jitter`` —           excess as a fraction η of σ_j (a per-star error scale)
``variance``        v_j         s_b² σ_j² + j(Ω, G)² + excess
``effective``       u_j         EM effective variance of row j
``gamma``           γ_j         posterior probability that row j is an outlier
``loo``             r_j         leave-one-out residual of row j
``w``               w_j         variance of the LOO prediction of the signal
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level"; Chapter B4, "Outliers: the mixture by EM".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import logsumexp

from .instrument_model import InstrumentModel
from .marginal_likelihood import Marginal, Solver, marginal_loglike

LOG_2PI = float(np.log(2.0 * np.pi))


def _log_normal(x, var):
    return -0.5 * (x * x / var + jnp.log(var) + LOG_2PI)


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
        object.__setattr__(self, "log_weights", lw - float(np.logaddexp.reduce(lw)))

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
class StarNoise:
    """The star's provisional excess noise beyond the instrument's (module docstring)."""

    jitter: JitterPrior = field(default_factory=JitterPrior.none)
    relative_jitter: bool = False

    def variance(self, base_variance, sigma, jitter=0.0):
        """v_j = base_j + x² (additive) or base_j + η² σ_j² (relative); base = s_b² σ_j² + j(Ω, G)²."""
        if self.relative_jitter:
            return base_variance + jitter**2 * jnp.asarray(sigma, float) ** 2
        return base_variance + jitter**2


class NoiseFit(NamedTuple):
    """The likelihood with the noise model, and what it says about each row (JAX arrays)."""

    log_likelihood: jnp.ndarray          # jitter marginalised
    gamma: jnp.ndarray                   # outlier probability per row (at the most probable jitter)
    effective_variance: jnp.ndarray      # u_j at the most probable jitter
    jitter_log_posterior: jnp.ndarray
    marginal: Marginal                   # Gaussian step at the most probable jitter
    iterations: jnp.ndarray


class _Fit(NamedTuple):
    log_likelihood: jnp.ndarray
    gamma: jnp.ndarray
    effective_variance: jnp.ndarray
    marginal: Marginal
    iterations: jnp.ndarray


def _mixture_terms(r, w, v, out_var, rate):
    bad = jnp.log(rate) + _log_normal(r, w + v + out_var)   # rows with ε_j = 0: log ε_j = −∞
    good = jnp.log1p(-rate) + _log_normal(r, w + v)
    log_mix = jnp.logaddexp(good, bad)
    return log_mix, jnp.exp(bad - log_mix)


def _loo(res, u):
    """LOO residual and the signal part of its variance."""
    d = res.inverse_diag
    return res.inverse_y / d, jnp.maximum(1.0 / d - u, 0.0)


def _fit_one(make_solver, y, v, out_var, rate, X, prior_var, gamma, max_iter, tol) -> _Fit:
    """Gaussian (rate 0), EM, or a fixed-γ evaluation at one jitter value.

    Which of the three is decided by per-star constants (the rates, ``gamma`` given or not), so it is
    a Python branch; inside, everything is JAX."""
    if not np.any(rate):
        res = marginal_loglike(make_solver(v), y, X, prior_var)
        return _Fit(res.log_likelihood, jnp.zeros_like(v), v, res, jnp.asarray(0))
    if gamma is not None:                    # screen: fixed γ, posterior-mean residual
        g = jnp.asarray(gamma, float)
        u = 1.0 / ((1 - g) / v + g / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var)
        e_hat = u * res.inverse_y
        log_mix, _ = _mixture_terms(e_hat, 0.0, v, out_var, rate)
        return _Fit(res.log_likelihood + jnp.sum(log_mix - _log_normal(e_hat, u)), g, u, res,
                    jnp.asarray(0))

    def step(g):
        u = 1.0 / ((1 - g) / v + g / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var, diagonal=True)
        r, w = _loo(res, u)
        log_mix, g_new = _mixture_terms(r, w, v, out_var, rate)
        return g_new, (u, res, r, w, log_mix)

    def keep_going(state):
        g, g_new, it = state
        return (it < max_iter) & (jnp.max(jnp.abs(g_new - g)) >= tol)

    def iterate(state):
        _, g_new, it = state
        return g_new, step(g_new)[0], it + 1

    g0 = jnp.zeros_like(v)
    g, g_new, it = lax.while_loop(keep_going, iterate, (g0, step(g0)[0], jnp.asarray(1)))
    _, (u, res, r, w, log_mix) = step(g)          # the last Gaussian step, at the γ it started from
    ll = res.log_likelihood + jnp.sum(log_mix - _log_normal(r, w + u))
    return _Fit(ll, g_new, u, res, it)


def fit_noise(make_solver: Callable[[np.ndarray], Solver], y, sigma, band,
              star: StarNoise | None = None, instrument: InstrumentModel | None = None, t=None,
              X=None, prior_var=None, gamma=None, max_iter: int = 20, tol: float = 1e-3,
              position=None, G=None) -> NoiseFit:
    """log p(y) with the instrument's terms as inputs and the star's excess (if any) marginalised.

    ``make_solver(variance)`` builds the solver of the signal plus a diagonal noise with that
    per-row variance (e.g. ``GPSolver`` or ``MultibandSolver``; ``signal_models.solver_factory``). The instrument's drift is
    subtracted and its bad epochs raise the outlier prior; both need the rows' times ``t``. A jitter
    map needs the star's direction ``position`` (û) and magnitude ``G``. Outliers
    are fitted by EM; passing ``gamma`` skips the EM and evaluates the mixture with those outlier
    probabilities (the cheap screen of design D4).
    """
    star = StarNoise() if star is None else star
    instrument = InstrumentModel() if instrument is None else instrument
    sigma = np.asarray(sigma, float)
    if instrument.needs_time and t is None:
        raise ValueError("this instrument model needs the rows' times t")
    y = instrument.correct(t, band, y) if instrument.drift is not None else jnp.asarray(y, float)
    base = instrument.noise_variance(sigma, band, position, G)
    out_var = instrument.outlier_variance(sigma)
    rate = instrument.outlier_rates(sigma.size, t)

    def one(jitter):
        return _fit_one(make_solver, y, star.variance(base, sigma, jitter), out_var, rate,
                        X, prior_var, gamma, max_iter, tol)

    fits = jax.vmap(one)(jnp.asarray(star.jitter.values, float))     # one fit per jitter value
    post = jnp.asarray(star.jitter.log_weights) + fits.log_likelihood
    best = jnp.argmax(post)
    pick = jax.tree_util.tree_map(lambda a: a[best], fits)
    norm = logsumexp(post)
    return NoiseFit(norm, pick.gamma, pick.effective_variance, post - norm, pick.marginal,
                    jnp.max(fits.iterations))
