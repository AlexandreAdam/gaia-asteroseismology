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
own samples, (Σw)² / (n Σw²) (``ess_fraction``). ``matched`` gives each SDE the same smallest noise σ(ε) = σ₀. The
width range of the family (``log_width``) and the evaluation's widths are parameters.

**Training** (``train_head``): Adam with gradient clipping, a linear warm-up then a cosine learning rate, and an
exponential moving average of the weights, on fresh draws of conditions and exact samples at every step; a callback at
chosen steps (checkpoints) receives the averaged head. **The scaling evaluation** (``evaluate_head``; lab notebook A24)
measures, per condition: the total error (sliced Wasserstein, in true widths) of the fixed grid, the stiffness grid and
a converged reference; each solver's integration error (its distance to the reference from the same noise, RMS over
coordinates, median over samples); the density error s; the efficiency and the Pareto k̂ of the weights p/q at the head's
own samples (``importance``); the coverage of central 68 % and 95 % intervals; and Tweedie's bound, the largest
eigenvalue of −σ_t² sym(∇ₓs) at noised exact samples over a grid of λ, which no blurred density exceeds 1.

**What the population needs** (``population_metrics``; lab notebook A25). A Gaussian population π(φ | Λ) = N(m_pop,
τ² I), Λ = (m_pop, log τ), against a flat training prior: each condition's population term is log I(Λ) = log ∫ p(φ | z)
π(φ | Λ) dφ, closed-form for the gauss, alias and edge members (Gaussian products; the edge through Φ), so ∂Λ log I is
exact. Three cheap estimators of it from the head: reweighting its samples, log mean_j π(φ_j | Λ); the reverse estimator,
log mean_k q(φ_k | z) over draws φ_k of the population, which needs the head's normalized density; and importance
sampling with the exact target, log mean_j p(φ_j) π(φ_j | Λ) / q(φ_j), the debiasing subsample's estimator. Each one's
error on ∂Λ log I, in units of the exact gradients' spread over the conditions (a stand-in for s²/F̄), and the last one's
bias on log I. **Density off the head's samples:** the scatter of log q − log p at exact samples pushed twice as far from
the member's centre (the tails). **By noise level** (gauss and alias members, whose noised marginal is a Gaussian mixture
with an analytic score): the score error σ_t ‖s − s_true‖ and the divergence error σ_t² |tr ∇ₓs − tr ∇ₓs_true| at noised
exact samples on a grid of λ; and the head's probability-flow paths against the true ones from the same noise (their
distance in widths along the steps, and for aliases the share of paths in the second mode).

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
import time
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr, logsumexp
from jax.scipy.stats import norm

from .importance import efficiency, psis
from .score import (
    EnergyHead,
    HeadConfig,
    build_head,
    integrate_ode,
    log_prob,
    score_jacobian,
    score_matching_loss,
    time_grid,
)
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


def condition_vector(kind, logw, m, e, log_width=LOG_WIDTH):
    m_eff = members(kind, logw, m, e)[0]
    centre = (np.mean(log_width), 0.5 * (log_width[1] - log_width[0]))
    return jnp.concatenate([jax.nn.one_hot(kind, len(KINDS), dtype=F32), ((logw - centre[0]) / centre[1])[..., None],
                            m_eff, e], -1).astype(F32)


def draw_conditions(key, n, log_width=LOG_WIDTH):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    kind = jax.random.randint(k1, (n,), 0, len(KINDS))
    logw = jax.random.uniform(k2, (n,), F32, *log_width)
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


def test_conditions(widths=WIDTHS):
    """The fixed conditions of the evaluation: every kind at every width, one centre and one set of extras."""
    kind = np.repeat(np.arange(len(KINDS)), len(widths))
    logw = np.tile(np.array(widths, np.float32), len(KINDS))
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


# ---------------------------------------------------------------------------------------------------- training

@dataclass(frozen=True)
class Training:
    """Steps, batch of conditions, learning rate (peak), warm-up steps, gradient clip, moving-average decay."""

    steps: int = 8000
    batch: int = 256
    lr: float = 1e-3
    warmup: int = 200
    clip: float = 1.0
    ema: float = 0.999


def learning_rate(i, training: Training):
    warm = jnp.minimum(1.0, i / training.warmup)
    progress = jnp.minimum(1.0, i / training.steps)
    return training.lr * warm * (0.01 + 0.99 * 0.5 * (1 + jnp.cos(jnp.pi * progress)))


def _adam(params, grads, state, i, lr):
    m, v = state
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, grads)
    update = jax.tree.map(lambda m, v: -lr * (m / (1 - 0.9**i)) / (jnp.sqrt(v / (1 - 0.999**i)) + 1e-8), m, v)
    return eqx.apply_updates(params, update), (m, v)


def train_head(config: HeadConfig, key, training: Training = Training(), log_width=LOG_WIDTH, checkpoints=(),
               on_checkpoint=None):
    """A head trained on the family (module docstring); returns the averaged head, the training seconds (without the
    callbacks) and the loss every 100 steps. ``on_checkpoint(step, head, seconds, loss)`` is called at each checkpoint."""
    k_init, k_loop = jax.random.split(key)
    head = build_head(config, Z_DIM, k_init)
    params, static = eqx.partition(head, eqx.is_inexact_array)
    state = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))
    ema = params

    @jax.jit
    def step(params, state, ema, key, i):
        k1, k2, k3 = jax.random.split(key, 3)
        cond = draw_conditions(k1, training.batch, log_width)
        phi = sample_targets(k2, *cond)
        z = condition_vector(*cond, log_width)
        loss, grads = jax.value_and_grad(lambda p: score_matching_loss(eqx.combine(p, static), phi, z, k3))(params)
        norm_ = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, training.clip / (norm_ + 1e-12)), grads)
        params, state = _adam(params, grads, state, i, learning_rate(i, training))
        ema = jax.tree.map(lambda a, b: training.ema * a + (1 - training.ema) * b, ema, params)
        return params, state, ema, loss

    checkpoints, seconds, losses = set(checkpoints), 0.0, []
    for i in range(1, training.steps + 1):
        k_loop, k = jax.random.split(k_loop)
        start = time.time()
        params, state, ema, loss = step(params, state, ema, k, jnp.asarray(i, F32))
        if i % 100 == 0 or i in checkpoints:
            loss = float(loss)
            if i % 100 == 0:
                losses.append(loss)
        seconds += time.time() - start
        if on_checkpoint is not None and i in checkpoints:
            on_checkpoint(i, eqx.combine(ema, static), seconds, loss)
    return eqx.combine(ema, static), seconds, np.array(losses)


# ---------------------------------------------------------------------------------------------------- evaluation

@eqx.filter_jit
def _solve(head, Z, X0, steps, grid, c):
    return jax.vmap(lambda z, x0: integrate_ode(head, z, x0, steps, None, grid, c))(Z, X0)


@eqx.filter_jit
def _log_q(head, Z, X, steps):
    return jax.vmap(lambda z, x: log_prob(head, x, z, steps))(Z, X)


@eqx.filter_jit
def _tweedie(head, Z, X, T):
    """σ_t² λ_max(∇²ₓE) at points X (C, n, d), each at its own time T (C, n)."""
    def one(z, x, t):
        jac = score_jacobian(head, x, t, z)
        return head.sde.sigma(t) ** 2 * jnp.linalg.eigvalsh(-0.5 * (jac + jac.T))[-1]
    return jax.vmap(lambda z, xs, ts: jax.vmap(lambda x, t: one(z, x, t))(xs, ts))(Z, X, T)


def evaluate_head(head: EnergyHead, conditions, exact, key, log_width=LOG_WIDTH, n_samples=1000, n_density=200,
                  steps=32, reference_steps=256, c=0.25, n_projections=64, n_tweedie=64, n_levels=8, noise_sizes=None):
    """The scaling evaluation of the module docstring: a dict of arrays over the conditions."""
    sde, d = head.sde, exact.shape[-1]
    noise_sizes = noise_sizes or {}
    Z = condition_vector(*conditions, log_width)
    C = Z.shape[0]
    k_noise, k_tw = jax.random.split(key)
    x0 = sde.prior_sample(k_noise, (C, n_samples, d))
    rng = np.random.default_rng(7)
    projections = rng.normal(size=(n_projections, d))
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)
    widths = exact.std(1)
    out = {}
    reference = np.asarray(_solve(head, Z, x0, reference_steps, "log_snr", c))
    out["sliced_reference"] = sample_metrics(reference, exact, conditions, projections)["sliced"]
    samples = {}
    for name, grid in (("fixed", "log_snr"), ("stiffness", "stiffness")):
        x = np.asarray(_solve(head, Z, x0, steps, grid, c))
        samples[name] = x
        metrics = sample_metrics(x, exact, conditions, projections)
        out[f"sliced_{name}"] = metrics["sliced"]
        out[f"alias_{name}"] = metrics["alias"]
        out[f"integration_{name}"] = np.median(np.sqrt(np.mean(((x - reference) / widths[:, None, :]) ** 2, -1)), -1)
    points = jnp.asarray(exact[:, :n_density])
    lp_exact = np.asarray(jax.vmap(log_target)(points, *conditions))
    out["density_error"] = density_metrics(np.asarray(_log_q(head, Z, points, steps)), lp_exact)["scatter"]
    own = jnp.asarray(samples["fixed"])
    lw = np.asarray(jax.vmap(log_target)(own, *conditions)) - np.asarray(_log_q(head, Z, own, steps))
    out["efficiency"] = np.array([efficiency(row) for row in lw])
    out["k_hat"] = np.array([psis(row)[1] for row in lw])
    lq_own = np.asarray(jax.vmap(log_target)(own, *conditions)) - lw
    k_pop, k_noise = jax.random.split(jax.random.fold_in(key, 25))
    out.update(population_metrics(head, conditions, samples["fixed"], lq_own, k_pop, steps, log_width=log_width))
    out["tail_density_error"] = tail_density_error(head, conditions, exact, steps, n_density, log_width=log_width)
    out.update(noise_level_metrics(head, conditions, exact, k_noise, steps=steps, log_width=log_width,
                                   **noise_sizes))
    for level in (0.68, 0.95):
        lo, hi = np.quantile(samples["fixed"], [(1 - level) / 2, (1 + level) / 2], axis=1)       # (C, d)
        inside = (exact >= lo[:, None, :]) & (exact <= hi[:, None, :])
        out[f"coverage_{int(100 * level)}"] = inside.mean((1, 2))
    lam = np.linspace(float(sde.log_snr(jnp.asarray(sde.T, F32))), float(sde.log_snr(jnp.asarray(sde.epsilon, F32))),
                      n_levels)
    t = np.asarray(sde.time_at_log_snr(jnp.asarray(lam, F32)))
    k1, k2 = jax.random.split(k_tw)
    phi = exact[:, :n_tweedie]
    tt = np.asarray(t)[np.asarray(jax.random.randint(k1, (C, n_tweedie), 0, n_levels))]
    noise = np.asarray(jax.random.normal(k2, phi.shape, F32))
    xt = np.asarray(sde.mu(jnp.asarray(tt)))[..., None] * phi + np.asarray(sde.sigma(jnp.asarray(tt)))[..., None] * noise
    top = np.asarray(_tweedie(head, Z, jnp.asarray(xt, F32), jnp.asarray(tt, F32)))
    out["tweedie_max"] = top.max(1)
    out["tweedie_violations"] = (top > 1.0).mean(1)
    return out


# ---------------------------------------------------------------------------------------------------- the population

POPULATION_WIDTHS = (0.01, 0.1)                 # τ: as tight as the scaling relations' scatter, and a broad one
POPULATION_OFFSET = 0.5                         # m_pop = the member's centre + ½ τ in every coordinate


def population_lambda(conditions, tau):
    """Λ = (m_pop (C, 3), log τ (C,)) for each condition: the population sits half a width off the member."""
    m_eff = members(*conditions)[0]
    return m_eff + POPULATION_OFFSET * tau, jnp.full(m_eff.shape[0], np.log(tau), F32)


def _log_population(phi, m_pop, log_tau):
    tau = jnp.exp(log_tau)
    return jnp.sum(norm.logpdf((phi - m_pop) / tau), -1) - phi.shape[-1] * log_tau


def exact_log_i(kind, logw, m, e, m_pop, log_tau):
    """log ∫ p(φ | z) N(φ; m_pop, τ² I) dφ for one condition (gauss, alias, edge; NaN for the banana)."""
    centre, s, delta, weight, _ = members(kind, logw, m, e)
    tau2 = jnp.exp(2 * log_tau)
    var = s**2 + tau2

    def gaussian(c):
        return jnp.sum(norm.logpdf(c - m_pop, scale=jnp.sqrt(var)))

    gauss = gaussian(centre)
    alias = jnp.logaddexp(jnp.log(weight) + gauss, jnp.log1p(-weight) + gaussian(centre.at[1].add(delta)))
    # edge: coordinate 0 truncated at −1; the product with the population is a Gaussian in φ₀ of mean c, variance v
    v0 = s[0] ** 2 * tau2 / var[0]
    c0 = (centre[0] * tau2 + m_pop[0] * s[0] ** 2) / var[0]
    edge = gauss + log_ndtr((c0 + 1.0) / jnp.sqrt(v0)) - log_ndtr((centre[0] + 1.0) / s[0])
    return jnp.stack([gauss, alias, edge, jnp.nan])[kind]


@eqx.filter_jit
def _log_q_points(head, Z, X, steps):
    return jax.vmap(lambda z, x: log_prob(head, x, z, steps))(Z, X)


def population_metrics(head, conditions, samples, lq_samples, key, steps=32, n_reverse=256, log_width=LOG_WIDTH):
    """The population's needs (module docstring): per population width τ, each estimator's squared error on ∂Λ log I in
    units of the exact gradients' spread (C,), and the importance-sampling estimate's bias on log I (C,)."""
    Z = condition_vector(*conditions, log_width)
    kind = np.asarray(conditions[0])
    lp_samples = np.asarray(jax.vmap(log_target)(jnp.asarray(samples), *conditions))
    out = {}
    for tau in POPULATION_WIDTHS:
        m_pop, log_tau = population_lambda(conditions, tau)
        lam = jnp.concatenate([m_pop, log_tau[:, None]], -1)

        def split(lam_i):
            return lam_i[:3], lam_i[3]

        exact = jax.vmap(lambda c, l: jax.grad(lambda li: exact_log_i(*c, *split(li)))(l))(
            tuple(jnp.asarray(a) for a in conditions), lam)
        exact_value = jax.vmap(lambda c, l: exact_log_i(*c, *split(l)))(tuple(jnp.asarray(a) for a in conditions), lam)

        def forward(lam_i, x):
            return logsumexp(_log_population(x, *split(lam_i))) - jnp.log(x.shape[0])

        g_forward = jax.vmap(jax.grad(forward))(lam, jnp.asarray(samples))

        def importance(lam_i, x, lp, lq):
            return logsumexp(lp + _log_population(x, *split(lam_i)) - lq) - jnp.log(x.shape[0])

        lp, lq = jnp.asarray(lp_samples), jnp.asarray(lq_samples)
        g_is = jax.vmap(jax.grad(importance))(lam, jnp.asarray(samples), lp, lq)
        v_is = jax.vmap(importance)(lam, jnp.asarray(samples), lp, lq)
        xi = jax.random.normal(jax.random.fold_in(key, int(1e4 * tau)), (n_reverse, 3), F32)
        draws = m_pop[:, None, :] + jnp.exp(log_tau)[:, None, None] * xi[None]
        lq_draws = jnp.asarray(_log_q_points(head, Z, draws, steps))

        def reverse(lam_i, x, lqd):
            w = jax.nn.softmax(lqd)                                    # q-weighted average of ∂ log π (likelihood ratio)
            return jnp.sum(w[:, None] * jax.vmap(jax.grad(lambda l, xx: _log_population(xx, *split(l))),
                                                 in_axes=(None, 0))(lam_i, x), 0)

        g_reverse = jax.vmap(reverse)(lam, draws, lq_draws)
        ok = kind != 3
        scale = np.sqrt(np.mean(np.asarray(exact)[ok] ** 2, 0))           # the exact gradients' spread, per component
        for name, g in (("forward", g_forward), ("reverse", g_reverse), ("importance", g_is)):
            err = np.mean(((np.asarray(g) - np.asarray(exact)) / scale) ** 2, -1)
            out[f"population_{name}_{tau:g}"] = np.where(ok, err, np.nan)
        out[f"population_importance_bias_{tau:g}"] = np.where(ok, np.asarray(v_is) - np.asarray(exact_value), np.nan)
    return out


def tail_density_error(head, conditions, exact, steps=32, n_points=200, stretch=2.0, log_width=LOG_WIDTH):
    """Scatter of log q − log p at exact samples pushed ``stretch`` times as far from the member's centre (C,)."""
    Z = condition_vector(*conditions, log_width)
    centre = np.asarray(members(*conditions)[0])[:, None, :]
    pts = centre + stretch * (exact[:, :n_points] - centre)
    lp = np.asarray(jax.vmap(log_target)(jnp.asarray(pts, F32), *conditions))
    lq = np.asarray(_log_q_points(head, Z, jnp.asarray(pts, F32), steps))
    diff = np.where(np.isfinite(lp), lq - lp, np.nan)
    return np.nanstd(diff, -1)


# ---------------------------------------------------------------------------------------------------- by noise level

def true_log_marginal(sde, x, t, kind, logw, m, e):
    """log of the exact noised marginal at x (gauss and alias members: a Gaussian mixture), one point."""
    centre, s, delta, weight, _ = members(kind, logw, m, e)
    mu, sigma = sde.mu(t), sde.sigma(t)
    sd = jnp.sqrt(mu**2 * s**2 + sigma**2)

    def comp(c):
        return jnp.sum(norm.logpdf(x, loc=mu * c, scale=sd))

    first = comp(centre)
    second = comp(centre.at[1].add(delta))
    alias = jnp.logaddexp(jnp.log(weight) + first, jnp.log1p(-weight) + second)
    return jnp.where(kind == 1, alias, first)


def noise_level_metrics(head, conditions, exact, key, n_levels=8, n_points=64, n_paths=256, steps=32,
                        log_width=LOG_WIDTH):
    """Score and divergence errors by λ (C, L), path distance by step (C, steps + 1) and, for aliases, the share of
    paths in the second mode by step, the head's and the truth's (C, steps + 1); gauss and alias members only (NaN
    for the others)."""
    sde = head.sde
    Z = condition_vector(*conditions, log_width)
    kind = np.asarray(conditions[0])
    use = (kind == 0) | (kind == 1)
    cond = tuple(jnp.asarray(a) for a in conditions)
    lam = np.linspace(float(sde.log_snr(jnp.asarray(sde.T, F32))), float(sde.log_snr(jnp.asarray(sde.epsilon, F32))),
                      n_levels)
    ts = sde.time_at_log_snr(jnp.asarray(lam, F32))
    k1, k2 = jax.random.split(key)
    phi = jnp.asarray(exact[:, :n_points])
    noise = jax.random.normal(k1, (n_levels,) + phi.shape, F32)

    def per_level(t, eps):
        x = sde.mu(t) * phi + sde.sigma(t) * eps                                         # (C, n, d)

        def one(z, c, xs):
            learned = jax.vmap(lambda xx: head.score(xx, t, z))(xs)
            true = jax.vmap(jax.grad(lambda xx: true_log_marginal(sde, xx, t, *c)))(xs)
            div_l = jax.vmap(lambda xx: jnp.trace(score_jacobian(head, xx, t, z)))(xs)
            div_t = jax.vmap(lambda xx: jnp.trace(jax.hessian(lambda y: true_log_marginal(sde, y, t, *c))(xx)))(xs)
            return (jnp.sqrt(jnp.mean(jnp.sum((sde.sigma(t) * (learned - true)) ** 2, -1))),
                    jnp.mean(sde.sigma(t) ** 2 * jnp.abs(div_l - div_t)))

        return jax.vmap(one)(Z, cond, x)

    score_err, div_err = jax.lax.map(lambda args: per_level(*args), (ts, noise))       # (L, C) each
    grid = time_grid(sde, steps, "log_snr")

    def path(score_fn, x0):
        v = jax.vmap(lambda x, t: (sde.f(t) * x - 0.5 * sde.g2(t) * score_fn(x, t)).astype(F32), in_axes=(0, None))

        def step(x, pair):
            t0, t1 = pair
            dt = t1 - t0
            k1_ = v(x, t0)
            x1 = x + dt * (k1_ + v(x + dt * k1_, t1)) / 2
            return x1.astype(F32), x1

        _, xs = jax.lax.scan(step, x0, (grid[:-1], grid[1:]))
        return jnp.concatenate([x0[None], xs])                                           # (steps + 1, n, d)

    x0 = sde.prior_sample(k2, (Z.shape[0], n_paths, exact.shape[-1]))

    @eqx.filter_jit
    def both(head):
        def one(z, c, x):
            learned = path(lambda xx, t: head.score(xx, t, z), x)
            true = path(lambda xx, t: jax.grad(lambda y: true_log_marginal(sde, y, t, *c))(xx), x)
            return learned, true
        return jax.vmap(one)(Z, cond, x0)

    learned, true = (np.asarray(a) for a in both(head))                                 # (C, steps + 1, n, d)
    widths = exact.std(1)[:, None, None, :]
    mu = np.asarray(sde.mu(grid))[None, :, None, None]
    distance = np.median(np.sqrt(np.mean(((learned - true) / (mu * widths)) ** 2, -1)), -1)
    centre, _, delta, _, _ = (np.asarray(a) for a in members(*conditions))
    split = (centre[:, 1] + delta / 2)[:, None, None]
    sign = np.sign(delta)[:, None, None]

    def second_share(x):
        return np.mean(sign * (x[..., 1] / mu[..., 0] - split) > 0, -1)

    nan = np.full((Z.shape[0], len(lam)), np.nan)
    return {"lambda_levels": lam,
            "score_error_by_level": np.where(use[:, None], np.asarray(score_err).T, nan),
            "divergence_error_by_level": np.where(use[:, None], np.asarray(div_err).T, nan),
            "path_distance": np.where(use[:, None], distance, np.nan),
            "second_mode_learned": np.where((kind == 1)[:, None], second_share(learned), np.nan),
            "second_mode_true": np.where((kind == 1)[:, None], second_share(true), np.nan)}
