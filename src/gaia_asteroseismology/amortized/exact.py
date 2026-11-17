"""The exact likelihood at the head's samples, and the importance weights it gives (M10.4h; lab notebook A22, A27).

The head's draws (θ_k, r_k) ~ q(θ, r | x) are checked against the exact posterior under the training prior by
importance sampling,

    log w_k = log p(x | θ_k, r_k) + log π(θ_k) + log π(r_k | T_eff) − log q(θ_k, r_k | x),

whose efficiency ε and Pareto k̂ (``importance``) say how good the head is for that star (the validation of E4, the
per-star pilot of the triage, A22). ``check`` does it for a batch of stars: N draws from the head, their density, the
exact likelihood and the prior, and per star the weights, ε and k̂.

**The likelihood** p(x | θ, r) is the pipeline's own (``star_inference``, the model book Chapter B4): the nested template's
kernel at (ν_c, Γ, s, c) with total rms A (``signal_models.NestedTemplate``), seen in G, BP and RP at the star's own band
ratios (1, r_BP, r_RP); every object-level nuisance integrated out exactly (band and field-of-view offsets, blend
harmonics: the star's columns X, Woodbury); the instrument as inputs (error scale, jitter, the outlier mixture, by
leave-one-out EM, the one approximation of the likelihood). Under the ``calibrated`` preset the rows of the bad epochs
are removed and the drift subtracted before reading; the residual drift (rms 10⁻⁴) is not modelled, a small
misspecification against noise of 10⁻³. Many stars are evaluated in one compiled call, padded to common shapes
(``batched_evidence.pack``), each at its own N draws: ``vmap`` over stars, ``lax.map`` over draws in chunks.

**The prior** is the training prior: log-uniform A on its range, ν_c log-uniform (P = 1/ν_c log-uniform), Γ = ν_c / Q with
Q log-uniform (so log-uniform in Γ given ν_c), and for the whole template s uniform and the orders between modes
n = ν_c/Δν super-Gaussian in log₁₀(n − 1) (A30); the band ratios'
prior is each star's own, ln r_b ~ N(ln r_b^law(T_eff), s_r²). Its density is in the physical parameters (θ, r), as
``PosteriorModel.log_prob`` returns q, so the weights need no Jacobian. Outside the prior's support it is −∞.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           (A, ν_c, Γ, s, c, r_BP, r_RP) per draw (``stream.PARAMS`` order), (K, N, 7)
``names``           —           the inferred parameters (``parameters.ONE_MODE`` or ``TEMPLATE``)
``chunk``           —           draws evaluated together per star (``lax.map``)
``log_w``           log w       the importance log weights
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B10, "Two routes to exact samples"; the lab notebook
(notes/lab_notebook), Chapters A22 and A27.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jax.scipy.stats import norm

from ..simulation.template_prior import ORDERS_EXPONENT, TemplatePrior, orders_coordinate
from ..star_inference.batched_evidence import batch_shapes, pack, stack
from ..star_inference.multiband import MultibandSolver
from ..star_inference.signal_models import NestedTemplate
from ..star_inference.star_likelihood import fit_arrays
from ..stars.band_ratios import DEFAULT_SCATTER
from ..stars.solar_like import large_separation
from .parameters import RATIOS, ln_ratio_law
from .stream import PARAMS

MODEL = NestedTemplate()
_I = {n: i for i, n in enumerate(PARAMS)}


def _loglike_one(a, theta, noise, outliers):
    """log p(y | θ, r) of one packed star at one draw θ (7,)."""
    kernel = MODEL.kernel((theta[_I["frequency"]], theta[_I["linewidth"]], theta[_I["shape"]],
                           theta[_I["dnu_factor"]]), theta[_I["amplitude"]])
    ratio = jnp.stack([jnp.ones_like(theta[0]), theta[_I["ratio_bp"]], theta[_I["ratio_rp"]]])

    def make(var):
        return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), ratio, transit=a.transit, times=a.times,
                               row_mask=a.row_mask, transit_mask=a.transit_mask)

    return fit_arrays(make, a.y, a.base, a.sigma, a.out_var, a.rate, a.X, a.prior_var, None, noise,
                      outliers=outliers, mask=a.row_mask).log_likelihood


def log_likelihood(stars, theta, chunk: int = 64, quantum: int = 16):
    """log p(x_k | θ_kn, r_kn) for every star k (``StarData``) and each of its draws θ (K, N, 7) (module docstring);
    the stars share a noise model. Returns (K, N)."""
    theta = np.asarray(theta, float)
    if theta.shape[0] != len(stars) or theta.shape[-1] != len(PARAMS):
        raise ValueError(f"theta must be (stars, draws, {len(PARAMS)}), got {theta.shape}")
    n_pad, m_pad, p_pad = batch_shapes(stars, quantum)
    arrays = stack([pack(s, n_pad, m_pad, p_pad) for s in stars])
    outliers = any(s.has_outliers for s in stars)
    noise = stars[0].noise

    def one_star(a, th):
        return jax.lax.map(lambda t: _loglike_one(a, t, noise, outliers), th, batch_size=min(chunk, th.shape[0]))

    return np.asarray(jax.jit(jax.vmap(one_star))(arrays, jnp.asarray(theta)))


def log_prior(theta, teff, names, prior: TemplatePrior | None = None, ratio_scatter: float = DEFAULT_SCATTER):
    """log π(θ) π(r | T_eff) of the inferred parameters ``names`` at θ (…, 7), each star's T_eff broadcast against θ's
    leading axes (module docstring); −∞ outside the support."""
    prior = prior or TemplatePrior()
    theta = jnp.asarray(theta, float)
    th = {n: theta[..., i] for i, n in enumerate(PARAMS)}
    out = jnp.zeros(theta.shape[:-1])
    inside = jnp.ones(theta.shape[:-1], bool)
    a_lo, a_hi = prior.amplitude_range
    p_lo, p_hi = prior.period_range
    q_lo, q_hi = prior.q_range
    if "amplitude" in names:
        out = out - jnp.log(th["amplitude"]) - np.log(np.log(a_hi / a_lo))
        inside &= (th["amplitude"] >= a_lo) & (th["amplitude"] <= a_hi)
    if "frequency" in names:
        out = out - jnp.log(th["frequency"]) - np.log(np.log(p_hi / p_lo))
        inside &= (th["frequency"] >= 1 / p_hi) & (th["frequency"] <= 1 / p_lo)
    if "linewidth" in names:
        q = th["frequency"] / th["linewidth"]
        out = out - jnp.log(th["linewidth"]) - np.log(np.log(q_hi / q_lo))
        inside &= (q >= q_lo) & (q <= q_hi)
    if "shape" in names:
        s_lo, s_hi = prior.shape_range
        out = out - np.log(s_hi - s_lo)
        inside &= (th["shape"] >= s_lo) & (th["shape"] <= s_hi)
    if "dnu_factor" in names:                      # n = ν_c/Δν: e^{−|φ_n|⁴} in φ_n, its Jacobian to c (A30)
        m, h = orders_coordinate(prior.orders_range)
        c = th["dnu_factor"]
        orders = th["frequency"] / (c * large_separation(th["frequency"]))
        phi = (jnp.log10(jnp.maximum(orders - 1.0, 1e-300)) - m) / h
        out = out - jnp.abs(phi) ** ORDERS_EXPONENT - (np.log(2.0) + gammaln(1.0 + 1.0 / ORDERS_EXPONENT)) \
            + jnp.log(orders / (c * (orders - 1.0) * np.log(10.0) * h))
        inside &= orders > 1.0
    if any(n in names for n in RATIOS):
        law = ln_ratio_law(jnp.asarray(teff, float))
        for n in RATIOS:
            if n in names:
                r = th[n]
                out = out + norm.logpdf(jnp.log(r), law[..., RATIOS.index(n)], ratio_scatter) - jnp.log(r)
    return jnp.where(inside, out, -jnp.inf)


def assemble(draws: dict, fixed: dict | None = None):
    """θ (…, 7) from the head's draws by name (``PosteriorModel.sample``), the parameters it does not infer set from
    ``fixed`` (the one-mode slice: s = 0, c = 1, which its kernel ignores)."""
    fixed = {"shape": 0.0, "dnu_factor": 1.0, **(fixed or {})}
    shape = np.shape(next(iter(draws.values())))
    return np.stack([np.asarray(draws[n], float) if n in draws else np.broadcast_to(np.asarray(fixed[n], float), shape)
                     for n in PARAMS], -1)


def importance_log_weights(log_like, log_prior_value, log_q):
    """log w = log p(x | θ, r) + log π − log q (module docstring), −∞ where the draw is outside the prior."""
    log_like, log_prior_value, log_q = (np.asarray(v, float) for v in (log_like, log_prior_value, log_q))
    return np.where(np.isfinite(log_prior_value), log_like + log_prior_value - log_q, -np.inf)


def check(model, tokens, stars, key, n_draws: int = 256, steps: int = 128, method: str = "rk4", chunk: int = 64,
          prior: TemplatePrior | None = None) -> dict:
    """Importance sampling of each star against the exact posterior (module docstring): ``tokens`` (``StarTokens``)
    and ``stars`` (``StarData``) are the same stars in the same order. Draws and density from the same flow
    (``method``, ``steps``; RK4 at 128 by default, as study 27 decided). Returns per star the log weights (K, N), the
    efficiency, k̂, and the draws θ."""
    from .importance import efficiency, psis
    from .posterior import teff_of
    from .stream import pack as pack_tokens
    batch = pack_tokens(tokens)
    draws = {k: np.asarray(v) for k, v in model.sample(batch, key, n_draws, steps=steps, method=method).items()}
    theta = assemble(draws)
    log_q = np.asarray(model.log_prob(batch, theta, steps=steps, method=method))
    teff = np.asarray(teff_of(batch))[:, None]
    lp = np.asarray(log_prior(theta, teff, model.space.names, prior))
    ll = log_likelihood(stars, theta, chunk=chunk)
    lw = importance_log_weights(ll, lp, log_q)
    return {"log_w": lw, "efficiency": np.array([efficiency(row) for row in lw]),
            "k_hat": np.array([psis(row)[1] for row in lw]), "theta": theta}
