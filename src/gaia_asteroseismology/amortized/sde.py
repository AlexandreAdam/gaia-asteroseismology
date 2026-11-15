"""Linear diffusions for the score head, defined by their marginals (M10.4; lab notebook A19).

Every SDE here is linear in x and acts on each coordinate alike,

    dx = f(t) x dt + g(t) dW,        t ∈ [ε, T],  t = 0 data, t = T noise,

so its transition kernel is Gaussian, x_t | x₀ ~ N(μ(t) x₀, σ(t)² I). An SDE is defined by μ and σ alone; the drift
and diffusion follow from them,

    f = d log μ / dt,        g² = dσ²/dt − 2 f σ²,

computed by automatic differentiation (``SDE.f``, ``SDE.g2``), so adding a schedule means writing μ and σ. Which one
makes the probability-flow ODE

    dx/dt = f x − ½ g² ∇ₓ log p_t(x)

easiest to integrate (straight paths, few steps, accurate densities) is a question for experiment; ``SDES`` names the
candidates:

    ve          variance exploding (Song et al. 2021): μ = 1, σ = σ_min (σ_max/σ_min)^t
    vp          variance preserving, linear β (Song et al. 2021): μ = exp(−½ ∫β), σ² = 1 − μ²
    cosine      variance preserving, cosine schedule (Nichol & Dhariwal 2021)
    straight    the straight path μ = 1 − t, σ = t: its probability-flow ODE is the rectified flow
    tsve        truncated scaled VE (score_models): VE until t*, then the mean shrinks as exp(−β (t − t*))

The reference marginal. For data x₀ ~ N(0, v I), the marginal at t is N(0, s_t² I) with s_t² = μ² v + σ²; the
score head is built around it (``score.EnergyHead``: a fresh head is exactly this Gaussian), and the noise
distribution the samplers start from is N(0, s_T² I) (``SDE.prior_*``), which is the reference marginal at T, not
an approximation of it. v is the data scale (``data_scale``² ; φ uniform on [−1, 1] has v = 1/3).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t           diffusion time, ε (data) … T (noise)
``mu``              μ(t)        scale of the mean of x_t | x₀
``sigma``           σ(t)        standard deviation of x_t | x₀
``f``               f(t)        drift coefficient, d log μ/dt
``g2``              g(t)²       diffusion coefficient squared
``data_scale``      √v          standard deviation of the reference data distribution
``scale``           s_t         standard deviation of the reference marginal, √(μ² v + σ²)
``epsilon``         ε           smallest time (the samplers stop there)
``T``               T           largest time
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A19, "The score head".
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SDE:
    """A linear diffusion given by μ(t), σ(t) (module docstring); subclasses define ``mu`` and ``sigma``."""

    epsilon: float = 1e-3
    T: float = 1.0
    data_scale: float = 0.6

    def mu(self, t):
        raise NotImplementedError

    def sigma(self, t):
        raise NotImplementedError

    def log_snr(self, t):
        """log(μ/σ), the noise level that every SDE shares (decreasing in t)."""
        return jnp.log(self.mu(t)) - jnp.log(self.sigma(t))

    def f(self, t):
        return jax.grad(lambda s: jnp.log(self.mu(s)))(jnp.asarray(t, jnp.float32))

    def g2(self, t):
        t = jnp.asarray(t, jnp.float32)
        return jax.grad(lambda s: self.sigma(s) ** 2)(t) - 2 * self.f(t) * self.sigma(t) ** 2

    def scale(self, t):
        return jnp.sqrt(self.mu(t) ** 2 * self.data_scale**2 + self.sigma(t) ** 2)

    def perturb(self, x0, t, noise):
        """x_t = μ x₀ + σ ε."""
        return self.mu(t) * x0 + self.sigma(t) * noise

    def prior_sample(self, key, shape):
        return self.scale(self.T) * jax.random.normal(key, shape, jnp.float32)

    def prior_log_prob(self, x):
        s2, d = self.scale(self.T) ** 2, x.shape[-1]
        return -0.5 * jnp.sum(x**2, -1) / s2 - 0.5 * d * jnp.log(2 * jnp.pi * s2)


@dataclass(frozen=True)
class VE(SDE):
    sigma_min: float = 1e-3
    sigma_max: float = 5.0
    epsilon: float = 0.0

    def mu(self, t):
        return jnp.ones_like(jnp.asarray(t, jnp.float32))

    def sigma(self, t):
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** (t / self.T)


@dataclass(frozen=True)
class VP(SDE):
    beta_min: float = 0.1
    beta_max: float = 20.0
    epsilon: float = 1e-5

    def _integral(self, t):
        return 0.5 * (self.beta_max - self.beta_min) * t**2 + self.beta_min * t

    def mu(self, t):
        return jnp.exp(-0.5 * self._integral(t))

    def sigma(self, t):
        return jnp.sqrt(-jnp.expm1(-self._integral(t)))


@dataclass(frozen=True)
class Cosine(SDE):
    offset: float = 0.008
    epsilon: float = 1e-4
    T: float = 0.995

    def mu(self, t):
        a = 0.5 * jnp.pi / (1 + self.offset)
        return jnp.cos(a * (t + self.offset)) / jnp.cos(a * self.offset)

    def sigma(self, t):
        return jnp.sqrt(1 - self.mu(t) ** 2)


@dataclass(frozen=True)
class Straight(SDE):
    epsilon: float = 1e-3
    T: float = 0.999

    def mu(self, t):
        return 1 - t

    def sigma(self, t):
        return t


@dataclass(frozen=True)
class TSVE(SDE):
    sigma_min: float = 1e-3
    sigma_max: float = 50.0
    t_star: float = 0.4
    beta: float = 5.0
    epsilon: float = 0.0

    def _shrink(self, t):
        return -self.beta * jax.nn.relu(t / self.T - self.t_star)

    def mu(self, t):
        return jnp.exp(self._shrink(t))

    def sigma(self, t):
        lo, hi = jnp.log(self.sigma_min), jnp.log(self.sigma_max)
        return jnp.exp(self._shrink(t) + (hi - lo) * t / self.T + lo)


SDES = {"ve": VE, "vp": VP, "cosine": Cosine, "straight": Straight, "tsve": TSVE}
