"""One star's likelihood: its per-star constants and the evaluation with the noise model (design M5d.3, move).

``StarData`` holds one star's rows and the per-star constants of its likelihood (numpy); ``fit_noise`` evaluates
log p(y | θ, σ) of a class with the instrument's noise as an input, the provisional excess marginalised, and the
outlier mixture fitted by EM. Moved here from ``noise_models`` (the EM) and ``class_evidence`` (``StarData``) so
that the likelihood has one module (the model book's B4 review); the equations are in the docstring of
``noise_models`` (the noise) and in the model book.

**Outliers by EM.** The mixture couples every row to the GP, so its likelihood has no closed form.
The latent indicator of row j is handled by EM with Gaussian steps. Given effective variances u
(start: u = v), the Gaussian model y ~ N(0, S(u)), S(u) = K + diag(u) + XΛXᵀ, predicts row j from
all the others (leave-one-out, LOO) with

    r_j = y_j − E[y_j | y₋ⱼ] = [S⁻¹y]_j / [S⁻¹]_jj,   Var = 1/[S⁻¹]_jj = w_j + u_j,

    γ_j = ε p_out(r_j) / [(1 − ε) N(r_j; 0, w_j + v_j) + ε p_out(r_j)],   p_out = t_ν(·; 0, w_j + v_j + o_j²),
    κ_j = (ν + 1) / (ν + r_j² / (w_j + v_j + o_j²)),
    1/u_j = (1 − γ_j)/v_j + γ_j κ_j/(v_j + o_j²),

iterated to convergence, and the log likelihood swaps each row's Gaussian LOO factor for its mixture factor,

    log p(y) ≈ log N(y; 0, S(u)) + Σ_j [ log mix_j(r_j) − log N(r_j; 0, w_j + u_j) ].

**Cycles.** The swap holds where each row's u agrees with its γ: at the fixed point. Far from the signal (an amplitude
thirty times too small, most rows flagged), the iteration can fall into a two-state cycle, rows flipping between
inlier and outlier; in the inlier state a row 30σ out is Gaussian in S(u), and the swap's correction overshoots by
hundreds of nats (lab notebook A40, "The outlier EM's cycles"). So once the change stops shrinking (by less than a
tenth in a step, ``STALL_RATIO``, after ``DAMP_AFTER`` iterations), each update moves halfway, (γ, γκ) ← ½(old + new),
which breaks a cycle and keeps the fixed point, and leaves a converging iteration as it was; and if ``max_iter`` is
still reached, the swap is evaluated at the last two states and the lower value returned (an overshoot is upward).

The outlier component is a Gaussian for ν = ∞ (κ_j = 1) and a Student-t otherwise: a Gaussian whose variance is
scaled by a latent factor, whose E-step weight κ_j falls as the row's residual grows, so that a row far out gets an
effective variance far above its own and stops pulling the signal (the instrument model's ``outlier_dof``). With γ
(and κ) held fixed, the posterior-mean residual ê_j = u_j [S⁻¹y]_j replaces r_j (no diagonal needed).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``y``, ``sigma``    y_j, σ_j    relative flux and reported error of row j
``X``, ``prior_var``  X, Λ      nuisance columns and their prior variances
``ratio``           r_b         band ratios
``effective``       u_j         EM effective variance of row j
``gamma``           γ_j         posterior probability that row j is an outlier
``kappa``           κ_j         the Student-t outlier component's E-step weight (1 for a Gaussian)
``out_dof``         ν           the outlier component's degrees of freedom
``loo``             r_j         leave-one-out residual of row j
``w``               w_j         variance of the LOO prediction of the signal
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B4, "Outliers: the mixture by EM" and "One evaluation,
in order".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import logsumexp

from .instrument_model import InstrumentModel
from .marginal_likelihood import DiagonalSolver, Marginal, Solver, marginal_loglike
from .noise_models import StarNoise
from .signal_models import solver_factory

LOG_2PI = float(np.log(2.0 * np.pi))


def _log_normal(x, var):
    return -0.5 * (x * x / var + jnp.log(var) + LOG_2PI)


def _log_outlier(x, var, nu):
    """log t_ν(x; 0, var), a Gaussian where ν = ∞."""
    finite = jnp.isfinite(nu)
    n = jnp.where(finite, nu, 1.0)
    student = (jax.scipy.special.gammaln(0.5 * (n + 1)) - jax.scipy.special.gammaln(0.5 * n)
               - 0.5 * jnp.log(n * jnp.pi * var) - 0.5 * (n + 1) * jnp.log1p(x * x / (n * var)))
    return jnp.where(finite, student, _log_normal(x, var))


def _outlier_weight(x, var, nu):
    """κ = (ν + 1)/(ν + x²/var), 1 where ν = ∞."""
    finite = jnp.isfinite(nu)
    n = jnp.where(finite, nu, 1.0)
    return jnp.where(finite, (n + 1) / (n + x * x / var), 1.0)


ROBUST_ITERATIONS = 3
DAMP_AFTER = 8
STALL_RATIO = 0.9                    # stalled: the change shrank by less than a tenth in one step


def robust_start(y, v, band, out_var, rate, out_dof, iterations: int = ROBUST_ITERATIONS):
    """The EM's starting (γ, κ) from each band's marginal mixture, the rows' correlation in time ignored: centre μ_b the
    median, the star's own scale s_b² = max(0, (1.4826 MAD)² − median v), then ``iterations`` marginal EM steps,

        γ_j = P(outlier | y_j) under (1 − ε_j) N(μ_b, s_b² + v_j) + ε_j t_ν(μ_b, s_b² + v_j + o_j²),
        μ_b = Σ w_j y_j / Σ w_j,   w_j = (1 − γ_j)/(s_b² + v_j) + γ_j κ_j/(s_b² + v_j + o_j²),
        s_b² = max(0, Σ (1 − γ_j)((y_j − μ_b)² − v_j) / Σ (1 − γ_j)),

    and κ_j the outlier's weight at the final centre (lab notebook A29's input mixture, with the likelihood's own outlier
    component). A row far from its band's bulk starts as an outlier, so the signal is not bent towards it in the first
    Gaussian step (numpy; run once per star)."""
    y, v, band = np.asarray(y, float), np.asarray(v, float), np.asarray(band)
    out_var, rate = np.broadcast_to(np.asarray(out_var, float), v.shape), np.broadcast_to(np.asarray(rate, float), v.shape)
    nu = np.broadcast_to(np.asarray(out_dof, float), v.shape)
    g, k = np.zeros_like(v), np.ones_like(v)
    for b in np.unique(band):
        sel = band == b
        yb, vb, ob, eb, nb = y[sel], v[sel], out_var[sel], rate[sel], nu[sel]
        mu = np.median(yb)
        s2 = max(0.0, (1.4826 * np.median(np.abs(yb - mu))) ** 2 - np.median(vb))
        for _ in range(iterations + 1):
            r = yb - mu
            bad = np.log(np.maximum(eb, 1e-300)) + np.asarray(_log_outlier(r, s2 + vb + ob, nb))
            good = np.log1p(-eb) + np.asarray(_log_normal(r, s2 + vb))
            gb = np.exp(bad - np.logaddexp(good, bad))
            kb = np.asarray(_outlier_weight(r, s2 + vb + ob, nb))
            w = (1 - gb) / (s2 + vb) + gb * kb / (s2 + vb + ob)
            mu = float(np.sum(w * yb) / np.sum(w))
            keep = 1 - gb
            s2 = max(0.0, float(np.sum(keep * ((yb - mu) ** 2 - vb)) / max(np.sum(keep), 1e-12)))
        g[sel], k[sel] = gb, kb
    return g, k




class NoiseFit(NamedTuple):
    """The likelihood with the noise model, and what it says about each row (JAX arrays)."""

    log_likelihood: jnp.ndarray          # jitter marginalised
    gamma: jnp.ndarray                   # outlier probability per row (at the most probable jitter)
    effective_variance: jnp.ndarray      # u_j at the most probable jitter
    jitter_log_posterior: jnp.ndarray
    marginal: Marginal                   # Gaussian step at the most probable jitter
    iterations: jnp.ndarray
    kappa: jnp.ndarray = None            # the outlier component's E-step weight per row (1: Gaussian)


class _Fit(NamedTuple):
    log_likelihood: jnp.ndarray
    gamma: jnp.ndarray
    effective_variance: jnp.ndarray
    marginal: Marginal
    iterations: jnp.ndarray
    kappa: jnp.ndarray


def _msum(x, mask):
    """Σ_j x_j over the real rows (``mask``; None: all rows)."""
    return jnp.sum(x if mask is None else jnp.where(mask, x, 0.0))


def _mixture_terms(r, w, v, out_var, rate, out_dof, mask=None):
    if mask is not None:                     # padded rows: harmless finite values, masked out by the caller
        r, w = jnp.where(mask, r, 0.0), jnp.where(mask, w, 0.0)
        v, out_var, rate = jnp.where(mask, v, 1.0), jnp.where(mask, out_var, 1.0), jnp.where(mask, rate, 0.0)
    bad = jnp.log(rate) + _log_outlier(r, w + v + out_var, out_dof)   # rows with ε_j = 0: log ε_j = −∞
    good = jnp.log1p(-rate) + _log_normal(r, w + v)
    log_mix = jnp.logaddexp(good, bad)
    return log_mix, jnp.exp(bad - log_mix), _outlier_weight(r, w + v + out_var, out_dof)


def _loo(res, u, mask=None):
    """LOO residual and the signal part of its variance (0 on padded rows)."""
    d = res.inverse_diag if mask is None else jnp.where(mask, res.inverse_diag, 1.0)
    r, w = res.inverse_y / d, jnp.maximum(1.0 / d - u, 0.0)
    return (r, w) if mask is None else (jnp.where(mask, r, 0.0), jnp.where(mask, w, 0.0))


def _fit_one(make_solver, y, v, out_var, rate, X, prior_var, gamma, max_iter, tol, *, outliers=None,
             mask=None, out_dof=None, kappa=None, start=None) -> _Fit:
    """Gaussian (no outliers), EM, or a fixed-γ evaluation at one jitter value.

    Which of the three is decided by per-star constants (``outliers``: whether any rate is positive;
    ``gamma`` given or not), so it is a Python branch; inside, everything is JAX. ``mask`` marks the real
    rows when the arrays are padded (padded rows have infinite variance and count for nothing)."""
    outliers = bool(np.any(rate)) if outliers is None else outliers
    out_dof = jnp.full_like(v, jnp.inf) if out_dof is None else jnp.asarray(out_dof, float)
    if not outliers:
        res = marginal_loglike(make_solver(v), y, X, prior_var)
        return _Fit(res.log_likelihood, jnp.zeros_like(v), v, res, jnp.asarray(0), jnp.ones_like(v))
    if gamma is not None:                    # fixed γ and κ (the Laplace steps, D5): posterior-mean residual
        g = jnp.asarray(gamma, float)
        k = jnp.ones_like(g) if kappa is None else jnp.asarray(kappa, float)
        u = 1.0 / ((1 - g) / v + g * k / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var)
        e_hat = u * res.inverse_y
        if mask is not None:
            e_hat, u_n = jnp.where(mask, e_hat, 0.0), jnp.where(mask, u, 1.0)
        else:
            u_n = u
        log_mix, _, _ = _mixture_terms(e_hat, 0.0, v, out_var, rate, out_dof, mask)
        return _Fit(res.log_likelihood + _msum(log_mix - _log_normal(e_hat, u_n), mask), g, u, res,
                    jnp.asarray(0), k)

    def step(gk):
        g, k = gk
        u = 1.0 / ((1 - g) / v + g * k / (v + out_var))
        res = marginal_loglike(make_solver(u), y, X, prior_var, diagonal=True)
        r, w = _loo(res, u, mask)
        log_mix, g_new, k_new = _mixture_terms(r, w, v, out_var, rate, out_dof, mask)
        if mask is not None:
            g_new, k_new = jnp.where(mask, g_new, 0.0), jnp.where(mask, k_new, 1.0)
        return (g_new, k_new), (u, res, r, w, log_mix)

    def change(a, b):                        # γ, and the outlier precision γκ that sets u
        return jnp.maximum(jnp.max(jnp.abs(b[0] - a[0])), jnp.max(jnp.abs(b[0] * b[1] - a[0] * a[1])))

    def keep_going(state):
        gk, gk_new, it, _ = state
        return (it < max_iter) & (change(gk, gk_new) >= tol)

    def damped(gk, gk_next, half):           # halfway in γ and in γκ (module docstring)
        g = jnp.where(half, 0.5 * (gk[0] + gk_next[0]), gk_next[0])
        gkap = jnp.where(half, 0.5 * (gk[0] * gk[1] + gk_next[0] * gk_next[1]), gk_next[0] * gk_next[1])
        return g, jnp.where(g > 0, gkap / jnp.where(g > 0, g, 1.0), gk_next[1])

    def iterate(state):
        gk, gk_new, it, last = state
        now = change(gk, gk_new)
        nxt = step(gk_new)[0]
        stalled = (it >= DAMP_AFTER) & (change(gk_new, nxt) >= STALL_RATIO * now)
        return gk_new, damped(gk_new, nxt, stalled), it + 1, now

    def swap(gk):                            # the last Gaussian step at (γ, κ), and the swapped log likelihood
        _, (u, res, r, w, log_mix) = step(gk)
        u_n = u if mask is None else jnp.where(mask, u, 1.0)
        return res.log_likelihood + _msum(log_mix - _log_normal(r, w + u_n), mask), u, res

    gk0 = (jnp.zeros_like(v), jnp.ones_like(v)) if start is None else \
        (jnp.asarray(start[0], float), jnp.asarray(start[1], float))
    gk, gk_new, it, _ = lax.while_loop(keep_going, iterate, (gk0, step(gk0)[0], jnp.asarray(1), jnp.asarray(jnp.inf)))
    ll, u, res = swap(gk)                    # at the (γ, κ) the last step started from
    capped = change(gk, gk_new) >= tol
    ll = lax.cond(capped, lambda: jnp.minimum(ll, swap(gk_new)[0]), lambda: ll)
    return _Fit(ll, gk_new[0], u, res, it, gk_new[1])


def fit_arrays(make_solver, y, base, sigma, out_var, rate, X=None, prior_var=None, gamma=None,
               star: StarNoise | None = None, *, outliers=None, mask=None, max_iter: int = 20,
               tol: float = 1e-3, out_dof=None, kappa=None, start=None) -> NoiseFit:
    """The JAX core of ``fit_noise``, on arrays prepared once per star: the drift-corrected rows ``y``, the
    instrument's variance ``base``, the outlier widths and rates; the excess marginalised over its grid.
    ``outliers`` (static) and ``mask`` (padded rows) as in ``_fit_one``."""
    star = StarNoise() if star is None else star

    def one(jitter):
        v = star.variance(base, sigma, jitter)
        return _fit_one(make_solver, y, v, out_var, rate, X, prior_var, gamma, max_iter, tol,
                        outliers=outliers, mask=mask, out_dof=out_dof, kappa=kappa, start=start)

    fits = jax.vmap(one)(jnp.asarray(star.jitter.values, float))     # one fit per jitter value
    post = jnp.asarray(star.jitter.log_weights) + fits.log_likelihood
    best = jnp.argmax(post)
    pick = jax.tree_util.tree_map(lambda a: a[best], fits)
    norm = logsumexp(post)
    return NoiseFit(norm, pick.gamma, pick.effective_variance, post - norm, pick.marginal,
                    jnp.max(fits.iterations), pick.kappa)


def fit_noise(make_solver: Callable[[np.ndarray], Solver], y, sigma, band,
              star: StarNoise | None = None, instrument: InstrumentModel | None = None, t=None,
              X=None, prior_var=None, gamma=None, max_iter: int = 20, tol: float = 1e-3,
              position=None, G=None, kappa=None, start: str = "zero") -> NoiseFit:
    """log p(y) with the instrument's terms as inputs and the star's excess (if any) marginalised.

    ``make_solver(variance)`` builds the solver of the signal plus a diagonal noise with that
    per-row variance (e.g. ``GPSolver`` or ``MultibandSolver``; ``signal_models.solver_factory``). The
    instrument's drift is subtracted and its bad epochs raise the outlier prior; both need the rows' times
    ``t``. A jitter map needs the star's direction ``position`` (û) and magnitude ``G``. Outliers are fitted
    by EM; passing ``gamma`` (and, for a Student-t outlier component, ``kappa``) skips the EM and evaluates the
    mixture with those outlier probabilities (held fixed through the amplitude's Laplace steps, design D5).
    ``start``: where the EM begins, "zero" (every row an inlier) or "robust" (``robust_start``: each band's marginal
    mixture; study 31, T1.3).
    """
    instrument = InstrumentModel() if instrument is None else instrument
    sigma = np.asarray(sigma, float)
    if instrument.needs_time and t is None:
        raise ValueError("this instrument model needs the rows' times t")
    y = instrument.correct(t, band, y) if instrument.drift is not None else jnp.asarray(y, float)
    base = instrument.noise_variance(sigma, band, position, G)
    out_var = instrument.outlier_variance(sigma)
    rate = instrument.outlier_rates(sigma.size, t)
    dofs = instrument.outlier_dofs(sigma.size)
    gk0 = None
    if start == "robust" and gamma is None and np.any(np.asarray(rate) > 0):
        gk0 = robust_start(y, np.asarray(base), band, out_var, rate, dofs)
    elif start not in ("zero", "robust"):
        raise ValueError("start must be 'zero' or 'robust'")
    return fit_arrays(make_solver, y, base, sigma, out_var, rate, X, prior_var, gamma, star,
                      max_iter=max_iter, tol=tol, out_dof=dofs, kappa=kappa, start=gk0)


@dataclass(frozen=True)
class StarData:
    """One star's rows and the per-star constants of its likelihood (all numpy)."""

    t: np.ndarray
    band: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    X: np.ndarray | None = None
    prior_var: np.ndarray | None = None
    ratio: tuple = (1.0, 1.4, 0.8)
    noise: StarNoise = field(default_factory=StarNoise)
    instrument: InstrumentModel = field(default_factory=InstrumentModel)

    @property
    def T(self) -> float:
        return float(np.max(self.t) - np.min(self.t))

    @property
    def has_outliers(self) -> bool:
        return bool(np.any(self.instrument.outlier_rates(self.sigma.size, self.t)))

    def loglike(self, model, theta, sigma, gamma=None, kappa=None):
        """log p(y | θ, σ) of a class (JAX)."""
        make = solver_factory(model, theta, sigma, self.t, self.band, self.ratio)
        return fit_noise(make, self.y, self.sigma, self.band, self.noise, self.instrument,
                         t=self.t, X=self.X, prior_var=self.prior_var, gamma=gamma, kappa=kappa).log_likelihood

    def constant_loglike(self) -> float:
        return float(fit_noise(DiagonalSolver, self.y, self.sigma, self.band, self.noise,
                               self.instrument, t=self.t, X=self.X,
                               prior_var=self.prior_var).log_likelihood)
