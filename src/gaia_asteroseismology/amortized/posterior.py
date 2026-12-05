"""The per-star posterior network: the star encoder and the score head, trained together (M10.4; A18, A19).

For a batch of stars (``stream.pack``), the encoder gives z = E(x) and the head the energy of the noised posterior
q_t(φ | z) (``score``); the parameters are those of ``parameters.ParameterSpace``. The loss is denoising score
matching with z computed once per star,

    L(E, h) = E_{(θ, x)} E_{t, ε} ‖σ_t s_h(μ_t T(θ) + σ_t ε, t, E(x)) + ε‖²,     s_h = −∇ₓ E_h,

and both networks are trained end to end on it. Draws of θ come from the probability-flow ODE (or the reverse SDE)
and ``ParameterSpace.inverse``; the density in θ is

    log q(θ | x) = log q(φ | z) + log |∂φ/∂θ|,    φ = T(θ),  z = E(x).

**Conditioned on a population** (``EncoderConfig.population``): each star's context also carries a population density,
Gaussian in (x, log₁₀ Δν) with centre m and widths s; in training it is drawn around the star's truth,
m = (x, log Δν)_true + s ε (``draw_population``), so that the network learns the star's posterior under the population,
p(θ | D, m, s) ∝ L(D | θ) π(θ) N((x, log Δν)(θ); m, diag s²), the target the guided sampler approximates.

**The null population** (``EncoderConfig.population_null``; study 119 v1, 2026-12-04, Alexandre: one network for both).
With probability ``population_null`` a training star is given the null population instead: widths ``NULL_WIDTH`` = 30
dex at a fixed centre (``null_population``). That density is flat to better than 1 % over the prior (a few dex in x and
log Δν), so the target becomes p(θ | D) ∝ L π, the unconditioned posterior: one network learns both, the conditioned
under a real population, the unguided under the null one (as classifier-free guidance's dropped condition).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``encoder``         E           the star encoder (``encoder.StarEncoder``)
``head``            E_h, s_h    the score head (``score.EnergyHead``): energy and score
``space``           T           θ ↦ φ (``parameters.ParameterSpace``)
``z``               z           summary of a star
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B9, "The score head"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A18, A19.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..simulation.template_prior import TemplatePrior
from .encoder import EncoderConfig, StarEncoder, n_parameters
from .parameters import ParameterSpace
from .score import (
    EnergyHead,
    HeadConfig,
    build_head,
    score_matching_loss,
)
from .solvers import (
    METHODS,
    STIFFNESS_C,
    log_prob,
    sample,
)
from .stream import CONTEXT


class PosteriorModel(eqx.Module):
    """E and the head together (module docstring)."""

    encoder: StarEncoder
    head: EnergyHead
    space: ParameterSpace = eqx.field(static=True)

    def loss(self, batch: dict, key, log_snr=None, population_mode: str | None = None):
        if self.encoder.config.population:           # each star a population drawn around its truth (module docstring)
            key, k_pop = jax.random.split(key)
            batch = with_population(batch, draw_training_population(
                batch["theta"], k_pop, getattr(self.encoder.config, "population_null", 0.0), population_mode))
        z = self.encoder.encode(batch)
        phi = self.space.forward(batch["theta"], teff_of(batch))
        return score_matching_loss(self.head, phi.astype(jnp.float32), z, key, log_snr)

    def sample(self, batch: dict, key, n: int, steps: int | None = None, method: str = "heun", extra_score=None,
               grid: str = "log_snr", c: float = STIFFNESS_C) -> dict:
        """n draws of the inferred parameters for every star of the batch, by name (B, n), in physical units.

        ``method``: a solver of ``solvers.METHODS``, "euler", "heun" or "rk4" (the probability-flow ODE, 32 steps by
        default) or "euler_maruyama" (the reverse SDE, 256); ``extra_score(x, t)`` is added to the head's score (the
        same for every star: a change of prior). ``grid``: "log_snr", "edm" or "time" (fixed, ``steps``), or
        "stiffness" (Heun only: steps sized to the stiffness, ``c``).
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "euler_maruyama" and grid == "stiffness":
            raise ValueError("the stiffness grid is for the probability-flow ODE")
        return _sample(self, batch, key, n, steps, method, extra_score, grid, c)

    def log_prob(self, batch: dict, theta, steps: int = 32, grid: str = "log_snr", c: float = STIFFNESS_C,
                 method: str = "heun"):
        """log q(θ | x) at θ (B, n, len(PARAMS)) (``stream.PARAMS`` order; only the inferred parameters matter) (B, n)."""
        return _log_prob(self, batch, theta, steps, grid, c, method)


POPULATION_WIDTHS = ((0.02, 0.2), (0.01, 0.1))     # training's population widths in x and log Δν [dex], log-uniform
NULL_WIDTH = 30.0                                  # dex: the null population's widths, flat over the prior


def true_xd(theta):
    """(x, log₁₀ Δν) of θ (``stream.PARAMS`` order, (B, P)): log₁₀ ν_c and log₁₀ (c Δν_SR(ν_c))."""
    from ..stars.solar_like import large_separation
    from .stream import PARAMS
    th = jnp.asarray(theta, jnp.float64)
    nu = th[:, PARAMS.index("frequency")]
    return jnp.stack([jnp.log10(nu), jnp.log10(th[:, PARAMS.index("dnu_factor")] * large_separation(nu))], -1)


def draw_population(theta, key):
    """A population for each training star (B, 4): widths (s_x, s_d) log-uniform over ``POPULATION_WIDTHS``, the centre
    m = (x, log Δν)_true + s ε, ε ~ N(0, I). The joint p(θ, m) = π(θ) N(m; θ_xd, S) makes the posterior the network
    learns p(θ | D, m, S) ∝ L π N(θ_xd; m, S): the star's posterior under that population."""
    k_s, k_e = jax.random.split(key)
    b = theta.shape[0]
    lo = jnp.log(jnp.asarray([w[0] for w in POPULATION_WIDTHS]))
    hi = jnp.log(jnp.asarray([w[1] for w in POPULATION_WIDTHS]))
    s = jnp.exp(lo + (hi - lo) * jax.random.uniform(k_s, (b, 2), jnp.float64))
    m = true_xd(theta) + s * jax.random.normal(k_e, (b, 2), jnp.float64)
    return jnp.concatenate([m, s], -1)


def null_population(b: int):
    """The null population for b stars (b, 4): the training range's middle as centre, widths ``NULL_WIDTH`` (module
    docstring): a conditioned network given it targets the unconditioned posterior."""
    from .encoder import POPULATION_CENTRES
    row = jnp.asarray([POPULATION_CENTRES[0], POPULATION_CENTRES[1], NULL_WIDTH, NULL_WIDTH], jnp.float64)
    return jnp.tile(row, (b, 1))


def draw_training_population(theta, key, null_share: float = 0.0, mode: str | None = None):
    """``draw_population``, each star given the null population with probability ``null_share``; ``mode`` "null" or
    "real" forces one kind for every star (validation scores each)."""
    k_pop, k_null = jax.random.split(key)
    pop = draw_population(theta, k_pop)
    if mode == "real" or (mode is None and null_share <= 0):
        return pop
    b = theta.shape[0]
    null = mode == "null" if mode else jax.random.uniform(k_null, (b,)) < null_share
    null = jnp.broadcast_to(jnp.asarray(null), (b,))
    return jnp.where(null[:, None], null_population(b), pop)


def with_population(batch: dict, population) -> dict:
    """The batch with each star's population (B, 4): centre (m_x, m_d) [log₁₀ d⁻¹], widths (s_x, s_d) [dex], appended
    to its context, as a population-conditioned encoder reads it (inference passes the population it wants)."""
    context = jnp.asarray(batch["context"], jnp.float64)[:, :len(CONTEXT)]
    return {**batch, "context": jnp.concatenate([context, jnp.asarray(population, jnp.float64)], -1)}


# Compiled once per batch shape and solver setting, and reused: run eagerly, every call traced the solver's scans
# afresh and the memory grew with each call (training-curve-v2's probe, OOM-killed, 2026-11-20).
@eqx.filter_jit
def _sample(model: PosteriorModel, batch, key, n, steps, method, extra_score, grid, c):
    z = model.encoder.encode(batch)
    keys = jax.random.split(key, z.shape[0])
    phi = jax.vmap(lambda zi, ki: sample(model.head, zi, ki, n, method, steps, extra_score, grid, c))(z, keys)
    return model.space.inverse(phi, teff_of(batch)[:, None])


@eqx.filter_jit
def _log_prob(model: PosteriorModel, batch, theta, steps, grid, c, method):
    z = model.encoder.encode(batch)
    phi = model.space.forward(theta, teff_of(batch)[:, None])
    lq = jax.vmap(lambda p, zi: log_prob(model.head, p, zi, steps, grid, c, method))(phi, z)
    return lq + model.space.log_jacobian(theta)


def teff_of(batch: dict):
    """Each star's T_eff from its context (B,): it centres the band ratios' coordinates (``ParameterSpace``)."""
    return jnp.asarray(batch["context"], jnp.float64)[:, CONTEXT.index("Teff")]


def build_posterior(encoder: EncoderConfig | None = None, head: HeadConfig | None = None, key=None,
                    prior: TemplatePrior | None = None) -> PosteriorModel:
    """A fresh model: the encoder and head of these sizes, the parameter space of the head's parameters."""
    encoder, head = encoder or EncoderConfig(), head or HeadConfig()
    k_e, k_h = jax.random.split(jax.random.PRNGKey(0) if key is None else key)
    return PosteriorModel(StarEncoder(encoder, k_e), build_head(head, encoder.output_size, k_h),
                          ParameterSpace.from_prior(head.parameters, prior))


def parameter_counts(model: PosteriorModel) -> dict:
    """Trainable parameters of the encoder and of the head."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model.head, eqx.is_inexact_array))
    return {"encoder": n_parameters(model.encoder), "head": int(sum(x.size for x in leaves))}
