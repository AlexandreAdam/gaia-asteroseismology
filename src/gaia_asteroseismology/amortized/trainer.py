"""Training a head: the settings, the learning-rate schedule and Adam (M10.4b; lab notebook A24).

The learning rate rises linearly over ``warmup`` steps, then follows a cosine from its peak to 1% of it at ``steps``,

    η(i) = η₀ · min(1, i / warmup) · (0.01 + 0.99 · ½ (1 + cos(π min(1, i / steps)))),

and Adam (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸) takes the step, after the gradient is clipped to a global norm ``clip``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lr``              η₀          the peak learning rate
``warmup``          —           steps of the linear warm-up
``steps``           —           training steps
``clip``            —           the gradients' largest global norm
``ema``             β           the moving average's decay
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The benchmark of the head", section "Design".
"""
from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp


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
