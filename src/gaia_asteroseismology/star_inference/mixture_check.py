"""The outlier mixture's likelihood computed exactly, to measure the EM's approximation (M10.4h; study 31).

Each row j is an outlier with prior probability ε_j, its noise variance then v_j + o_j² instead of v_j
(``noise_models``). With a signal and nuisance columns the rows are coupled, and the likelihood is a sum over the 2ⁿ
indicator configurations z,

    p(y) = Σ_z Π_j ε_j^{z_j} (1 − ε_j)^{1−z_j} · N(y; 0, S(u(z))),      u_j(z) = v_j + z_j o_j²,

with S(u) = signal + diag(u) + XΛXᵀ (``marginal_likelihood``). The pipeline approximates it by leave-one-out EM
(``star_likelihood.fit_noise``); this module computes it:

* **by enumeration** for small n (all 2ⁿ terms);
* **by importance sampling** over z for realistic n: z_j ~ Bernoulli(q_j) independently, q_j = (1 − δ) γ_j + δ ε_j, with
  γ_j the EM's outlier probabilities and δ a defensive share of the prior,

      p̂(y) = (1/M) Σ_m p(z_m) N(y; 0, S(u(z_m))) / q(z_m),

  unbiased for p(y); log p̂ is returned with the weights' effective sample size, which says whether M sufficed.

For importance sampling of a star's posterior, a constant error of the EM cancels in the self-normalized weights: what
costs efficiency is how the error varies between the draws θ of one star (study 31).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``z``               z           the outlier indicators of the rows
``rate``            ε_j         prior outlier probability of row j
``v``, ``out_var``  v_j, o_j²   row j's variance, and the extra variance of an outlier
``gamma``           γ_j         the EM's outlier probability of row j (the proposal's centre)
``defensive``       δ           the prior's share in the proposal
``n_draws``         M           configurations drawn
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B4, "Outliers: the mixture by EM"; the lab notebook
(notes/lab_notebook), Chapter A27, "Study 31".
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from .marginal_likelihood import marginal_loglike


def _gauss(make_solver, y, u, X, prior_var):
    return marginal_loglike(make_solver(u), y, X, prior_var).log_likelihood


def exact_mixture_loglike(make_solver, y, v, out_var, rate, X=None, prior_var=None, *, gamma=None, key=None,
                          n_draws: int = 1024, defensive: float = 0.1, enumerate_below: int = 13) -> dict:
    """log p(y) of the outlier mixture (module docstring): enumerated when n < ``enumerate_below``, else by importance
    sampling from the EM's ``gamma`` (required then). Returns {"log_likelihood", "ess", "method"}."""
    y, v = jnp.asarray(y, float), jnp.asarray(v, float)
    out_var = jnp.broadcast_to(jnp.asarray(out_var, float), v.shape)
    rate = jnp.broadcast_to(jnp.asarray(rate, float), v.shape)
    log_eps, log_keep = jnp.log(rate), jnp.log1p(-rate)
    n = int(v.shape[0])

    def term(z):
        return (jnp.sum(jnp.where(z, log_eps, log_keep))
                + _gauss(make_solver, y, v + z * out_var, X, prior_var))

    if n < enumerate_below:
        z = jnp.asarray(np.array(list(itertools.product([0.0, 1.0], repeat=n))))
        terms = jax.jit(jax.vmap(term))(z)
        return {"log_likelihood": float(logsumexp(terms)), "ess": float(len(z)), "method": "enumeration"}
    if gamma is None or key is None:
        raise ValueError("importance sampling needs the EM's gamma and a key")
    q = jnp.clip((1 - defensive) * jnp.asarray(gamma, float) + defensive * rate, 1e-12, 1 - 1e-12)
    z = (jax.random.uniform(key, (n_draws, n)) < q).astype(float)

    def log_weight(zm):
        return term(zm) - jnp.sum(jnp.where(zm > 0, jnp.log(q), jnp.log1p(-q)))

    lw = np.asarray(jax.jit(jax.vmap(log_weight))(z))
    w = np.exp(lw - lw.max())
    return {"log_likelihood": float(logsumexp(lw) - np.log(n_draws)), "ess": float(w.sum() ** 2 / (w**2).sum()),
            "method": "importance"}
