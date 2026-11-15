"""The per-star posterior network: the star encoder and the flow-matching head, trained together (M10.4; A18, A19).

For a batch of stars (``stream.pack``), the encoder gives z = E(x) and the head the velocity field of q(φ | z)
(``flow``); the parameters are those of ``ParameterSpace``. The loss is the flow-matching loss with z computed once
per star,

    L(E, v) = E_{(θ, x)} E_{t, φ₀} ‖v((1 − t) φ₀ + t T(θ), t, E(x)) − (T(θ) − φ₀)‖²,

and both networks are trained end to end on it. Draws of θ come from the head's ODE and ``ParameterSpace.inverse``;
the density in θ is

    log q(θ | x) = log q(φ | z) + log |∂φ/∂θ|,    φ = T(θ),  z = E(x).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``encoder``         E           the star encoder (``encoder.StarEncoder``)
``head``            v           the flow-matching head (``flow.FlowHead``)
``space``           T           θ ↦ φ (``flow.ParameterSpace``)
``z``               z           summary of a star
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A18, "Per star: a flow-matching posterior, conditioned on
the population"; Chapter A19, "The flow-matching head".
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..simulation.template_prior import TemplatePrior
from .encoder import EncoderConfig, StarEncoder, n_parameters
from .flow import FlowHead, HeadConfig, flow_matching_loss, log_prob, sample
from .parameters import ParameterSpace


class PosteriorModel(eqx.Module):
    """E and v together (module docstring)."""

    encoder: StarEncoder
    head: FlowHead
    space: ParameterSpace = eqx.field(static=True)

    def loss(self, batch: dict, key):
        z = self.encoder.encode(batch)
        return flow_matching_loss(self.head, self.space.forward(batch["theta"]).astype(jnp.float32), z, key)

    def sample(self, batch: dict, key, n: int, steps: int = 32) -> dict:
        """n draws of the inferred parameters for every star of the batch, by name (B, n), in physical units."""
        z = self.encoder.encode(batch)
        keys = jax.random.split(key, z.shape[0])
        phi = jax.vmap(lambda zi, ki: sample(self.head, zi, ki, n, steps))(z, keys)
        return self.space.inverse(phi)

    def log_prob(self, batch: dict, theta, steps: int = 32):
        """log q(θ | x) at θ (B, n, 5) (``stream.PARAMS`` order; only the inferred parameters matter) (B, n)."""
        z = self.encoder.encode(batch)
        phi = self.space.forward(theta)
        lq = jax.vmap(lambda p, zi: log_prob(self.head, p, zi, steps))(phi, z)
        return lq + self.space.log_jacobian(theta)


def build_posterior(encoder: EncoderConfig | None = None, head: HeadConfig | None = None, key=None,
                    prior: TemplatePrior | None = None) -> PosteriorModel:
    """A fresh model: the encoder and head of these sizes, the parameter space of the head's parameters."""
    encoder, head = encoder or EncoderConfig(), head or HeadConfig()
    k_e, k_h = jax.random.split(jax.random.PRNGKey(0) if key is None else key)
    return PosteriorModel(StarEncoder(encoder, k_e), FlowHead(head, encoder.summary, k_h),
                          ParameterSpace.from_prior(head.parameters, prior))


def parameter_counts(model: PosteriorModel) -> dict:
    """Trainable parameters of the encoder and of the head."""
    leaves = jax.tree_util.tree_leaves(eqx.filter(model.head, eqx.is_inexact_array))
    return {"encoder": n_parameters(model.encoder), "head": int(sum(x.size for x in leaves))}
