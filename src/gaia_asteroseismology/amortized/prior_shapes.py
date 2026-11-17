"""The training prior's shape at its edges: a box against smooth shoulders, for the score head (study 29; lab notebook A28).

The amplitude, frequency and coherence have log-uniform training priors: a box φ ∈ [−1, 1] in the head's coordinates,
with walls a diffusion on ℝᵈ can only approximate (its density leaks past them, its score blows up at them). Faint stars
press against the lower amplitude wall: their posterior is the prior. The alternative keeps the coordinates (affine in
log θ, so that log-Gaussian populations stay Gaussian and the guidance near-linear) and removes the walls from the
prior: a super-Gaussian π_p(φ) ∝ exp(−|φ|^p), a flat core with smooth shoulders (p = 8 and 4).

A conditional family in three dimensions measures the difference. Coordinate 0 is the bounded one, a Gaussian
likelihood times the prior; coordinates 1 and 2 are Gaussians of fixed widths:

    p(φ | z) ∝ N(φ₀; m₀, s₀²) π(φ₀) · N(φ₁; m₁, s₁²) N(φ₂; m₂, s₂²),      π = 1[|φ₀| ≤ 1] (box) or exp(−|φ₀|^p),

with s₀ from 10⁻² (a narrow posterior) to 3 (a faint star: the posterior is the prior), the centre m₀ anywhere in
[−1.3, 1.3] but at most 3 s₀ beyond the wall, s₁ = 0.05, s₂ = 0.15. The head is conditioned on z = [m₀, standardized
log₁₀ s₀, m₁, m₂]. Exact samples: the box's coordinate 0 is a truncated normal; a super-Gaussian's is drawn by the
inverse CDF on a grid of 4097 points over [−2.2, 2.2] (beyond it, π₄ < 10⁻¹⁰), its normalization by the trapezoid rule
on the same grid. The evaluation (``evaluate``) at a grid of conditions: the density error (the spread of log q − log p
at exact points), the efficiency and Pareto k̂ of the weights p/q at the head's own samples, and for the box the share of
samples past its walls, each with Heun at 32 steps and RK4 at 128.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``shape``           π           the prior of coordinate 0: "box", "soft8", "soft4"
``m0``, ``s0``      m₀, s₀      the likelihood's centre and width in coordinate 0
``p``               p           the super-Gaussian's exponent
``GRID``            —           the grid of the inverse-CDF draws and the quadrature
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A28, "Study 29"; the model and the code (notes/model),
Chapter B7, "The training prior".
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, log_ndtr, logsumexp
from jax.scipy.stats import norm

from .benchmarks import _log_q, _solve
from .importance import efficiency, psis
from .score import HeadConfig, build_head, score_matching_loss
from .trainer import Training, fit

SHAPES = {"box": None, "soft8": 8.0, "soft4": 4.0}
D, Z_DIM = 3, 4
S1, S2 = 0.05, 0.15
LOG_S0 = (-2.0, 0.5)
M0_RANGE = 1.3
GRID = np.linspace(-2.2, 2.2, 4097)
F32 = jnp.float32
TEST_S0 = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
TEST_M0 = ("wall", -0.9, -0.5, 0.0, "beyond")        # "wall": m₀ = −1; "beyond": 2 s₀ past it (at most 0.3)


def log_prior(x, shape: str):
    """log π(φ₀), normalized: the box's −log 2 inside [−1, 1], or −|φ₀|^p − log 2Γ(1 + 1/p)."""
    p = SHAPES[shape]
    if p is None:
        return jnp.where(jnp.abs(x) <= 1.0, -jnp.log(2.0), -jnp.inf)
    return -jnp.abs(x) ** p - (jnp.log(2.0) + gammaln(1.0 + 1.0 / p))


def _log_norm0(m0, s0, shape: str):
    """log ∫ N(φ; m₀, s₀²) π(φ) dφ: closed form for the box, the trapezoid rule on ``GRID`` otherwise."""
    if SHAPES[shape] is None:
        a, b = (-1.0 - m0) / s0, (1.0 - m0) / s0
        # log (Φ(b) − Φ(a)), from the tail the interval is nearer: Φ(−a) − Φ(−b) when m₀ < 0
        upper = log_ndtr(b) + jnp.log1p(-jnp.exp(log_ndtr(a) - log_ndtr(b)))
        lower = log_ndtr(-a) + jnp.log1p(-jnp.exp(log_ndtr(-b) - log_ndtr(-a)))
        return jnp.where(m0 < 0, lower, upper) - jnp.log(2.0)
    g = jnp.asarray(GRID)
    terms = norm.logpdf(g, m0, s0) + log_prior(g, shape)
    dx = float(GRID[1] - GRID[0])
    return logsumexp(terms + jnp.log(jnp.where((g == g[0]) | (g == g[-1]), 0.5, 1.0))) + jnp.log(dx)


def log_target(x, m0, s0, m1, m2, shape: str):
    """log p(φ | z) at points x (n, 3) of one condition."""
    lp0 = norm.logpdf(x[:, 0], m0, s0) + log_prior(x[:, 0], shape) - _log_norm0(m0, s0, shape)
    return lp0 + norm.logpdf(x[:, 1], m1, S1) + norm.logpdf(x[:, 2], m2, S2)


def _sample0(key, m0, s0, shape: str, n: int):
    if SHAPES[shape] is None:
        u = jax.random.truncated_normal(key, (-1.0 - m0) / s0, (1.0 - m0) / s0, (n,), jnp.float64)
        return m0 + s0 * u
    g = jnp.asarray(GRID)
    logw = norm.logpdf(g, m0, s0) + log_prior(g, shape)
    w = jnp.exp(logw - logw.max())
    cdf = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (w[1:] + w[:-1]))])
    return jnp.interp(jax.random.uniform(key, (n,), jnp.float64) * cdf[-1], cdf, g)


def sample_targets(key, m0, s0, m1, m2, shape: str, n: int = 1):
    """n exact draws of each condition (C, n, 3)."""
    keys = jax.random.split(key, 3)
    c = m0.shape[0]
    x0 = jax.vmap(lambda k, a, b: _sample0(k, a, b, shape, n))(jax.random.split(keys[0], c), m0, s0)
    x1 = m1[:, None] + S1 * jax.random.normal(keys[1], (c, n), jnp.float64)
    x2 = m2[:, None] + S2 * jax.random.normal(keys[2], (c, n), jnp.float64)
    return jnp.stack([x0, x1, x2], -1)


def condition_vector(m0, s0, m1, m2):
    mid, half = (LOG_S0[0] + LOG_S0[1]) / 2, (LOG_S0[1] - LOG_S0[0]) / 2
    return jnp.stack([m0, (jnp.log10(s0) - mid) / half, m1, m2], -1).astype(F32)


def draw_conditions(key, n: int):
    """Conditions of the family (module docstring): s₀ log-uniform, m₀ within 3 s₀ of the prior's core."""
    k1, k2, k3 = jax.random.split(key, 3)
    s0 = 10 ** jax.random.uniform(k1, (n,), jnp.float64, *LOG_S0)
    m0 = jax.random.uniform(k2, (n,), jnp.float64, -M0_RANGE, M0_RANGE)
    m0 = jnp.clip(m0, -1.0 - 3 * s0, 1.0 + 3 * s0)
    m12 = jax.random.uniform(k3, (n, 2), jnp.float64, -0.5, 0.5)
    return m0, s0, m12[:, 0], m12[:, 1]


def test_conditions():
    """The evaluation's grid: every s₀ of ``TEST_S0`` against every centre of ``TEST_M0``; m₁ = m₂ = 0."""
    m0, s0 = [], []
    for s in TEST_S0:
        for m in TEST_M0:
            s0.append(s)
            m0.append(-1.0 if m == "wall" else -1.0 - min(2 * s, 0.3) if m == "beyond" else m)
    z = np.zeros(len(m0))
    return np.array(m0), np.array(s0), z, z.copy()


def train(config: HeadConfig, shape: str, key, training: Training | None = None, path=None, checkpoints=(),
          on_checkpoint=None, script_params=None):
    """A head trained on the family of one prior shape (fresh conditions and exact draws on the device each step)."""
    training = Training() if training is None else training
    k_init, k_loop = jax.random.split(key)
    head = build_head(config, Z_DIM, k_init)

    def data(k):
        k1, k2 = jax.random.split(k)
        cond = draw_conditions(k1, training.batch)
        return sample_targets(k2, *cond, shape)[:, 0].astype(F32), condition_vector(*cond)

    result = fit(head, lambda model, batch, k: score_matching_loss(model, *batch, k), data, training, k_loop, path,
                 checkpoints, on_checkpoint, script_params=script_params)
    return result


def evaluate(head, shape: str, key, n_samples: int = 1000, n_density: int = 200,
             solvers=(("heun", 32), ("rk4", 128))) -> dict:
    """The metrics of the module docstring at ``test_conditions``, per solver: arrays over the conditions."""
    cond = test_conditions()
    jc = tuple(jnp.asarray(c, jnp.float64) for c in cond)
    Z = condition_vector(*jc)
    k_exact, k_noise = jax.random.split(key)
    exact = sample_targets(k_exact, *jc, shape, n_density)
    lp_exact = np.asarray(jax.vmap(lambda x, *c: log_target(x, *c, shape))(exact, *jc))
    x0 = head.sde.prior_sample(k_noise, (Z.shape[0], n_samples, D))
    out = {"m0": cond[0], "s0": cond[1]}
    for method, steps in solvers:
        tag = f"{method}{steps}"
        lq = np.asarray(_log_q(head, Z, jnp.asarray(exact, F32), steps, method))
        out[f"density_error_{tag}"] = np.std(lq - lp_exact, -1)
        own = _solve(head, Z, x0, steps, "log_snr", 0.25, method)
        lp_own = np.asarray(jax.vmap(lambda x, *c: log_target(x, *c, shape))(jnp.asarray(own, jnp.float64), *jc))
        lw = lp_own - np.asarray(_log_q(head, Z, own, steps, method))
        out[f"efficiency_{tag}"] = np.array([efficiency(row) for row in lw])
        out[f"k_hat_{tag}"] = np.array([psis(row)[1] for row in lw])
        out[f"outside_{tag}"] = np.mean(np.abs(np.asarray(own)[..., 0]) > 1.0, -1)
    return out
