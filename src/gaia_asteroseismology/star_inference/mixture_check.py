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

**A Student-t outlier** (``out_dof`` ν finite, T1.3e: the model's outlier row has variance (v_j + o_j²)/λ_j with
λ_j ~ Gamma(ν/2, ν/2), a t_ν of scale² v_j + o_j² on that row) adds each outlier's λ_j to the sum: always by importance
sampling, λ_j drawn for the outlier rows from Gamma((ν+1)/2, rate (ν+1)/(2κ_j)), mean the EM's κ_j, mixed defensively
with the prior,

    p̂(y) = (1/M) Σ_m p(z_m) p(λ_m) N(y; 0, S(u(z_m, λ_m))) / (q(z_m) q(λ_m)),     u_j = v_j or (v_j + o_j²)/λ_j,

the λ of the inlier rows not entering (their ratio is one). ν = ∞ is the Gaussian outlier above.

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
``out_dof``         ν           the outlier's degrees of freedom (∞: Gaussian; 1: the reference likelihood's Cauchy)
``kappa``           κ_j         the EM's expected outlier precision scale of row j (the λ proposal's mean)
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


def _gamma_logpdf(x, shape, rate):
    return shape * jnp.log(rate) + (shape - 1) * jnp.log(x) - rate * x - jax.scipy.special.gammaln(shape)


def exact_mixture_loglike(make_solver, y, v, out_var, rate, X=None, prior_var=None, *, gamma=None, key=None,
                          n_draws: int = 1024, defensive: float = 0.1, enumerate_below: int = 13, out_dof=None,
                          kappa=None) -> dict:
    """log p(y) of the outlier mixture (module docstring): enumerated when n < ``enumerate_below`` and the outlier is
    Gaussian, else by importance sampling from the EM's ``gamma`` (and ``kappa`` for a Student-t outlier, ``out_dof``
    finite). Returns {"log_likelihood", "ess", "method"}."""
    y, v = jnp.asarray(y, float), jnp.asarray(v, float)
    out_var = jnp.broadcast_to(jnp.asarray(out_var, float), v.shape)
    rate = jnp.broadcast_to(jnp.asarray(rate, float), v.shape)
    log_eps, log_keep = jnp.log(rate), jnp.log1p(-rate)
    n = int(v.shape[0])
    nu = None if out_dof is None else jnp.broadcast_to(jnp.asarray(out_dof, float), v.shape)
    student = nu is not None and bool(np.all(np.isfinite(np.asarray(nu))))
    if nu is not None and not student and np.any(np.isfinite(np.asarray(nu))):
        raise ValueError("out_dof: all finite or all infinite")

    def term(z, lam=None):
        u = v + z * out_var if lam is None else jnp.where(z > 0, (v + out_var) / lam, v)
        return jnp.sum(jnp.where(z, log_eps, log_keep)) + _gauss(make_solver, y, u, X, prior_var)

    if n < enumerate_below and not student:
        z = jnp.asarray(np.array(list(itertools.product([0.0, 1.0], repeat=n))))
        terms = jax.jit(jax.vmap(term))(z)
        return {"log_likelihood": float(logsumexp(terms)), "ess": float(len(z)), "method": "enumeration"}
    if gamma is None or key is None:
        raise ValueError("importance sampling needs the EM's gamma and a key")
    k_z, k_l, k_m = jax.random.split(key, 3)
    q = jnp.clip((1 - defensive) * jnp.asarray(gamma, float) + defensive * rate, 1e-12, 1 - 1e-12)
    z = (jax.random.uniform(k_z, (n_draws, n)) < q).astype(float)

    def log_q_z(zm):
        return jnp.sum(jnp.where(zm > 0, jnp.log(q), jnp.log1p(-q)))

    if not student:
        lw = np.asarray(jax.jit(jax.vmap(lambda zm: term(zm) - log_q_z(zm)))(z))
    else:
        k = jnp.ones_like(v) if kappa is None else jnp.clip(jnp.asarray(kappa, float), 1e-6, 1e6)
        a_post = (nu + 1) / 2
        b_post = a_post / k                                   # mean κ_j
        a_prior = b_prior = nu / 2
        lam_post = jax.random.gamma(k_l, jnp.broadcast_to(a_post, (n_draws, n))) / b_post
        lam_prior = jax.random.gamma(k_m, jnp.broadcast_to(a_prior, (n_draws, n))) / b_prior
        pick = jax.random.uniform(jax.random.fold_in(k_m, 1), (n_draws, n)) < defensive
        lam = jnp.where(pick, lam_prior, lam_post)

        def log_weight(zm, lm):
            lq = jnp.logaddexp(jnp.log(defensive) + _gamma_logpdf(lm, a_prior, b_prior),
                               jnp.log1p(-defensive) + _gamma_logpdf(lm, a_post, b_post))
            ratio = jnp.sum(jnp.where(zm > 0, _gamma_logpdf(lm, a_prior, b_prior) - lq, 0.0))
            return term(zm, lm) + ratio - log_q_z(zm)

        lw = np.asarray(jax.jit(jax.vmap(log_weight))(z, lam))
    w = np.exp(lw - lw.max())
    return {"log_likelihood": float(logsumexp(lw) - np.log(n_draws)), "ess": float(w.sum() ** 2 / (w**2).sum()),
            "method": "importance"}
