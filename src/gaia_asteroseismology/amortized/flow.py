"""The flow-matching head: a star's posterior q(θ | z) given the encoder's summary z (M10.4; lab notebook A18, A19).

**Parameter space.** The head works in standardized, unbounded coordinates φ = T(θ) (``ParameterSpace``), one per
inferred parameter, fixed from the training prior so that the prior is of order one in every coordinate:

    amplitude   φ = (log₁₀ A − m_A) / h_A                     (log-uniform A: φ uniform on [−1, 1])
    frequency   φ = (log₁₀ ν_c − m_ν) / h_ν
    linewidth   φ = (log₁₀ Q − m_Q) / h_Q,  Q = ν_c / Γ       (the coherence, not Γ itself)
    shape       φ = logit(s) / κ,  κ = 1.8                    (uniform s: φ ≈ unit logistic)
    dnu_factor  φ = (log₁₀ c − μ_c) / (3 s_c)

with m, h the centre and half-width of each log-uniform range. The map is triangular (Q uses ν_c), so

    log |∂φ/∂θ| = Σ_i log |∂φ_i/∂θ_i|,

and a density in φ becomes one in θ by adding it (``ParameterSpace.log_jacobian``). Which parameters are inferred is a
choice (``HeadConfig.parameters``): the one-mode slice infers (A, ν_c, Γ), the whole template all five.

**Flow matching** (Lipman et al. 2023; the straight, "rectified" path). For φ₁ a training star's parameters and
φ₀ ~ N(0, I), the path φ_t = (1 − t) φ₀ + t φ₁ has velocity φ₁ − φ₀; the head v(φ_t, t, z) is trained by regression,

    L = E_{t ~ U(0,1), φ₀, (φ₁, z)} ‖v(φ_t, t, z) − (φ₁ − φ₀)‖²,

whose minimizer transports N(0, I) to the posterior p(φ | z) along dφ/dt = v. Each star's z is reused for K draws
of (t, φ₀) (``samples_per_star``), since the encoder is the expensive part.

**Sampling** integrates the ODE from t = 0 to 1 in N fixed steps of Heun's method (``sample``). **The density**
(``log_prob``) integrates it backwards from φ₁ with the instantaneous change of variables,

    log q(φ₁ | z) = log N(φ₀; 0, I) − ∫₀¹ ∇·v(φ_t, t, z) dt,

the divergence computed exactly (d ≤ 5: one Jacobian of v per step).

**The network** (``FlowHead``): the input φ_t and the condition c, each mapped to width W and added; R residual blocks, each LN, then a FiLM modulation by the
condition, x ← x (1 + γ(c)) + β(c), then an MLP (W → rW → W, GELU), added back; LN and a linear map to d outputs,
initialized at zero (the head starts as v = 0). The condition c is [z, Fourier features of t] (``time_frequencies``);
the population parameters Λ will join it when the hyperprior exists (A18). Everything computes in float32.

**Size handles** (``HeadConfig``): width W, blocks R, MLP ratio r, time frequencies; the inferred parameters.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           physical parameters (``stream.PARAMS`` order) [d⁻¹ for ν_c, Γ]
``phi``             φ           standardized coordinates of the inferred parameters
``z``               z           the encoder's summary of the star
``t``               t           flow time, 0 (noise) … 1 (posterior)
``width``           W           width of the head's residual stream
``blocks``          R           residual blocks
``mlp_ratio``       r           MLP width / W
``samples_per_star``  K         (t, φ₀) draws per star in the loss
``steps``           N           ODE steps for sampling and density
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A18, "Per star: a flow-matching posterior, conditioned on
the population"; Chapter A19, "The flow-matching head".
"""
from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from .parameters import ONE_MODE

F32 = jnp.float32


@dataclass(frozen=True)
class HeadConfig:
    """The head's size and what it infers (module docstring)."""

    parameters: tuple = ONE_MODE
    width: int = 256
    blocks: int = 4
    mlp_ratio: int = 2
    time_frequencies: int = 16
    samples_per_star: int = 4

    def __post_init__(self):
        if "linewidth" in self.parameters and "frequency" not in self.parameters:
            raise ValueError("the linewidth is inferred through Q = ν_c / Γ: infer the frequency with it")


def time_features(t, n: int):
    """Fourier features of the flow time t ∈ [0, 1]: (sin, cos)(π 2^j t), j < n/2, and t (n + 1,)."""
    k = jnp.pi * 2.0 ** jnp.arange(n // 2, dtype=F32)
    return jnp.concatenate([jnp.sin(k * t), jnp.cos(k * t), jnp.atleast_1d(t)]).astype(F32)


class FiLMBlock(eqx.Module):
    """LN, modulation by the condition, MLP, residual."""

    norm: eqx.nn.LayerNorm
    film: eqx.nn.Linear
    mlp: eqx.nn.MLP

    def __init__(self, width, condition, mlp_ratio, key):
        k1, k2 = jax.random.split(key)
        self.norm = eqx.nn.LayerNorm(width, use_weight=False, use_bias=False, dtype=F32)
        film = eqx.nn.Linear(condition, 2 * width, dtype=F32, key=k1)
        self.film = eqx.tree_at(lambda m: (m.weight, m.bias), film,
                                (jnp.zeros_like(film.weight), jnp.zeros_like(film.bias)))
        self.mlp = eqx.nn.MLP(width, width, mlp_ratio * width, depth=1, activation=jax.nn.gelu, dtype=F32, key=k2)

    def __call__(self, h, c):
        gamma, beta = jnp.split(self.film(c), 2)
        return h + self.mlp(self.norm(h) * (1 + gamma) + beta)


class FlowHead(eqx.Module):
    """v(φ_t, t, z) (module docstring), for one star; ``jax.vmap`` maps a batch."""

    config: HeadConfig = eqx.field(static=True)
    summary: int = eqx.field(static=True)
    embed: eqx.nn.Linear
    condition: eqx.nn.Linear
    blocks: tuple
    norm: eqx.nn.LayerNorm
    out: eqx.nn.Linear

    def __init__(self, config: HeadConfig, summary: int, key):
        k_e, k_c, k_b, k_o = jax.random.split(key, 4)
        self.config, self.summary = config, summary
        d, w = len(config.parameters), config.width
        condition = summary + config.time_frequencies // 2 * 2 + 1
        self.embed = eqx.nn.Linear(d, w, dtype=F32, key=k_e)
        self.condition = eqx.nn.Linear(condition, w, dtype=F32, key=k_c)
        self.blocks = tuple(FiLMBlock(w, condition, config.mlp_ratio, k)
                            for k in jax.random.split(k_b, config.blocks))
        self.norm = eqx.nn.LayerNorm(w, dtype=F32)
        out = eqx.nn.Linear(w, d, dtype=F32, key=k_o)
        self.out = eqx.tree_at(lambda m: (m.weight, m.bias), out,
                               (jnp.zeros_like(out.weight), jnp.zeros_like(out.bias)))

    def __call__(self, phi, t, z):
        c = jnp.concatenate([jnp.asarray(z, F32), time_features(jnp.asarray(t, F32), self.config.time_frequencies)])
        h = self.embed(jnp.asarray(phi, F32)) + self.condition(c)
        for block in self.blocks:
            h = block(h, c)
        return self.out(self.norm(h))


def flow_matching_loss(head: FlowHead, phi1, z, key):
    """L of the module docstring for a batch: φ₁ (B, d), z (B, S), K draws of (t, φ₀) per star."""
    b, d = phi1.shape
    k = head.config.samples_per_star
    kt, k0 = jax.random.split(key)
    t = jax.random.uniform(kt, (b, k), F32)
    phi0 = jax.random.normal(k0, (b, k, d), F32)
    phi_t = (1 - t[..., None]) * phi0 + t[..., None] * phi1[:, None, :]
    v = jax.vmap(jax.vmap(head, in_axes=(0, 0, None)))(phi_t, t, z)
    return jnp.mean(jnp.sum((v - (phi1[:, None, :] - phi0)) ** 2, -1))


def sample(head: FlowHead, z, key, n: int, steps: int = 32):
    """n draws of φ from q(φ | z) for one star (n, d): Heun's method from t = 0 to 1."""
    d = len(head.config.parameters)
    v = jax.vmap(head, in_axes=(0, None, None))
    dt = 1.0 / steps

    def step(phi, i):
        t = i * dt
        k1 = v(phi, t, z)
        k2 = v(phi + dt * k1, t + dt, z)
        return phi + dt * (k1 + k2) / 2, None

    phi, _ = jax.lax.scan(step, jax.random.normal(key, (n, d), F32), jnp.arange(steps, dtype=F32))
    return phi


def log_prob(head: FlowHead, phi1, z, steps: int = 32):
    """log q(φ₁ | z) for one star at points φ₁ (n, d): the ODE backwards with the exact divergence (Heun)."""
    d = phi1.shape[-1]
    dt = 1.0 / steps

    def field(phi, t):
        return head(phi, t, z), jnp.trace(jax.jacfwd(head, argnums=0)(phi, t, z))

    def one(phi_end):
        def step(carry, i):
            phi, div = carry
            t = 1.0 - i * dt
            v1, d1 = field(phi, t)
            v2, d2 = field(phi - dt * v1, t - dt)
            return (phi - dt * (v1 + v2) / 2, div + dt * (d1 + d2) / 2), None

        (phi0, integral), _ = jax.lax.scan(step, (jnp.asarray(phi_end, F32), jnp.zeros((), F32)),
                                           jnp.arange(steps, dtype=F32))
        return -0.5 * jnp.sum(phi0**2) - 0.5 * d * jnp.log(2 * jnp.pi) - integral

    return jax.vmap(one)(phi1)
