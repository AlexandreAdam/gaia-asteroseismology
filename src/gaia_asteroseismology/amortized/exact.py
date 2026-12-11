"""The exact likelihood at the head's samples, and the importance weights it gives (M10.4h; lab notebook A22, A27).

The head's draws (θ_k, r_k) ~ q(θ, r | x) are checked against the exact posterior under the training prior by
importance sampling,

    log w_k = log p(x | θ_k, r_k) + log π(θ_k) + log π(r_k | T_eff) − log q(θ_k, r_k | x),

whose efficiency ε and Pareto k̂ (``importance``) say how good the head is for that star (the validation of E4, the
per-star pilot of the triage, A22). ``check`` does it for a batch of stars: N draws from the head, their density, the
exact likelihood and the prior, and per star the weights, ε and k̂.

**The likelihood** p(x | θ, r) is the pipeline's own (``star_inference``, the model book Chapter B4): the nested template's
kernel at (ν_c, Γ, s, c) with total rms A (``signal_models.NestedTemplate``), plus the LSP's SHO term at (σ_L, ν_L, Q_L)
when the head infers it (``NestedTemplateLSP``, T1.13), seen in G, BP and RP at the star's own band
ratios (1, r_BP, r_RP); every object-level nuisance integrated out exactly (band and field-of-view offsets, blend
harmonics: the star's columns X, Woodbury; the blend harmonics' prior a scale mixture where the star carries one,
``StarData.blend``, audit F6); the instrument as inputs (error scale, jitter, the outlier mixture, by
leave-one-out EM, the one approximation of the likelihood). Under the ``calibrated`` preset the rows of the bad epochs
are removed and the drift subtracted before reading; the residual drift (rms 10⁻⁴) is not modelled, a small
misspecification against noise of 10⁻³. Many stars are evaluated in one compiled call, padded to common shapes
(``batched_evidence.pack``), each at its own N draws: ``vmap`` over stars, ``lax.map`` over draws in chunks.

**The prior** is the training prior: e^{−|φ|⁴} in the head's coordinates of A (truncated at its cap), ν_c, Q and the
orders between modes n (``TemplatePrior.coordinates``; A28, A30), times their Jacobian to (A, ν_c, Γ, c), and for the
whole template s uniform (``edges="box"``: log-uniform A, P and Q on their ranges); the band ratios'
prior is each star's own, ln r_b ~ N(ln r_b^law(T_eff), s_r²); the LSP's, e^{−|φ|⁴} in its coordinates (σ_L truncated
at its cap; ``TemplatePrior(lsp=True)``). Its density is in the physical parameters (θ, r), as
``PosteriorModel.log_prob`` returns q, so the weights need no Jacobian. Outside the prior's support it is −∞.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           (A, ν_c, Γ, s, c, r_BP, r_RP, σ_L, ν_L, Q_L) per draw (``stream.PARAMS``), (K, N, 10)
``names``           —           the inferred parameters (``parameters.ONE_MODE``, ``TEMPLATE`` or ``TEMPLATE_LSP``)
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
from scipy.special import gammainc

from ..simulation.template_prior import ORDERS_EXPONENT, TemplatePrior
from ..star_inference.batched_evidence import (
    NO_SHARED_NOISE,
    batch_shapes,
    noise_solver,
    pack,
    shared_noise,
    stack,
)
from ..star_inference.signal_models import NestedTemplate, sho_term
from ..star_inference.star_likelihood import BlendMixture, fit_arrays
from ..stars.band_ratios import DEFAULT_SCATTER
from .parameters import LSP, RATIOS, ParameterSpace, ln_ratio_law
from .stream import LSP_ABSENT, PARAMS

MODEL = NestedTemplate()
_I = {n: i for i, n in enumerate(PARAMS)}


def _loglike_one(a, theta, noise, outliers, lsp: bool = False, blend: bool = False, shared=NO_SHARED_NOISE):
    """log p(y | θ, r) of one packed star at one draw θ (len(PARAMS),); with ``lsp``, the LSP's term in the kernel;
    with ``blend``, the stars' blend mixtures (``star_likelihood``, audit F6); ``shared``: the one noise model (v5,
    ``batched_evidence.shared_noise``)."""
    kernel = MODEL.kernel((theta[_I["frequency"]], theta[_I["linewidth"]], theta[_I["shape"]],
                           theta[_I["dnu_factor"]]), theta[_I["amplitude"]])
    if lsp:
        kernel = kernel + sho_term(theta[_I["lsp_sigma"]], theta[_I["lsp_frequency"]], theta[_I["lsp_quality"]])
    ratio = jnp.stack([jnp.ones_like(theta[0]), theta[_I["ratio_bp"]], theta[_I["ratio_rp"]]])
    mix = BlendMixture(a.blend_mask, a.blend_log_w, a.blend_var) if blend else None
    return fit_arrays(noise_solver(a, kernel, ratio, shared), a.y, a.base, a.sigma, a.out_var, a.rate, a.X,
                      a.prior_var, None, noise, outliers=outliers, mask=a.row_mask, out_dof=a.out_dof, blend=mix,
                      scales=shared.scales).log_likelihood


def log_likelihood(stars, theta, chunk: int = 64, quantum: int = 16, lsp: bool = False):
    """log p(x_k | θ_kn, r_kn) for every star k (``StarData``) and each of its draws θ (K, N, len(PARAMS)) (module
    docstring), with the LSP's term if ``lsp``; the stars share a noise model. Returns (K, N)."""
    theta = np.asarray(theta, float)
    if theta.shape[0] != len(stars) or theta.shape[-1] != len(PARAMS):
        raise ValueError(f"theta must be (stars, draws, {len(PARAMS)}), got {theta.shape}")
    n_pad, m_pad, p_pad = batch_shapes(stars, quantum)
    arrays = stack([pack(s, n_pad, m_pad, p_pad) for s in stars])
    outliers = any(s.has_outliers for s in stars)
    blend = any(s.blend is not None for s in stars)
    shared = shared_noise(stars)
    compiled = _compiled(stars[0].noise, outliers, min(chunk, theta.shape[1]), lsp, blend, shared)
    return np.asarray(compiled(arrays, jnp.asarray(theta)))


_COMPILED: dict = {}


def _compiled(noise, outliers: bool, batch: int, lsp: bool = False, blend: bool = False, shared=NO_SHARED_NOISE):
    """The batched likelihood, compiled once per noise model, outlier switch and batch (then per input shape by JAX):
    a sampler calling ``log_likelihood`` thousands of times must not recompile it each time. The noise model holds
    arrays, so the cache is keyed by its identity, and keeps it alive so that the identity is not reused."""
    key = (id(noise), outliers, batch, lsp, blend, shared.key())
    if key not in _COMPILED:
        if len(_COMPILED) > 32:
            _COMPILED.clear()

        def one_star(a, th):
            return jax.lax.map(lambda t: _loglike_one(a, t, noise, outliers, lsp, blend, shared), th,
                                batch_size=batch)

        _COMPILED[key] = ((noise, shared), jax.jit(jax.vmap(one_star)))
    return _COMPILED[key][1]


SOFT = ("amplitude", "frequency", "linewidth", "dnu_factor")


def _log_z(upper: float) -> float:
    """log ∫_{−∞}^{upper} e^{−|φ|⁴} dφ."""
    half = gammaln(1.25)
    if not np.isfinite(upper):
        return float(np.log(2.0) + half)
    frac = gammainc(0.25, abs(upper) ** 4)          # ∫_0^{|u|} e^{−t⁴} dt / Γ(5/4)
    return float(half + np.log(1.0 + np.sign(upper) * frac))


def log_prior(theta, teff, names, prior: TemplatePrior | None = None, ratio_scatter: float = DEFAULT_SCATTER):
    """log π(θ) π(r | T_eff) of the inferred parameters ``names`` at θ (…, len(PARAMS)), each star's T_eff broadcast
    against θ's leading axes (module docstring); −∞ outside the support."""
    prior = prior or TemplatePrior()
    theta = jnp.asarray(theta, float)
    th = {n: theta[..., i] for i, n in enumerate(PARAMS[: theta.shape[-1]])}
    out = jnp.zeros(theta.shape[:-1])
    inside = jnp.ones(theta.shape[:-1], bool)
    soft = tuple(n for n in SOFT if n in names)
    if prior.edges == "soft" and soft:
        # e^{−|φ|⁴} in the head's coordinates (TemplatePrior.coordinates), times their Jacobian; the amplitude's
        # super-Gaussian truncated at its cap and renormalized (A28, A30)
        co = prior.coordinates()
        space = ParameterSpace(soft, tuple(co[n][0] for n in soft), tuple(co[n][1] for n in soft))
        phi = space.forward(theta)
        log_z = np.array([_log_z(prior.amplitude_upper()) if n == "amplitude" else _log_z(np.inf) for n in soft])
        out = out + jnp.sum(-jnp.abs(phi) ** ORDERS_EXPONENT - log_z, -1) + space.log_jacobian(theta)
        inside &= jnp.all(jnp.isfinite(phi), -1)
        if "amplitude" in soft:
            inside &= th["amplitude"] <= prior.amplitude_cap
    elif soft:                                     # the box: log-uniform A, P, Q on their ranges; n as above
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
        if "dnu_factor" in names:
            co = prior.coordinates()
            space = ParameterSpace(("dnu_factor",), (co["dnu_factor"][0],), (co["dnu_factor"][1],))
            phi = space.forward(theta)[..., 0]
            out = out - jnp.abs(phi) ** ORDERS_EXPONENT - _log_z(np.inf) + space.log_jacobian(theta)
            inside &= jnp.isfinite(phi)
    if "shape" in names:
        s_lo, s_hi = prior.shape_range
        out = out - np.log(s_hi - s_lo)
        inside &= (th["shape"] >= s_lo) & (th["shape"] <= s_hi)
    lsp = tuple(n for n in LSP if n in names)
    if lsp:
        # the LSP's e^{−|φ|⁴} in its coordinates, σ_L truncated at its cap (TemplatePrior(lsp=True))
        if not prior.lsp:
            raise ValueError("the LSP's prior needs a TemplatePrior(lsp=True)")
        if prior.lsp_cycles:                 # guard: the conditional's normalization at each ν_c is not computed here
            raise NotImplementedError("the exact prior of an LSP edge tied to ν_c (t1-dr4) is not built")
        co = prior.coordinates()
        space = ParameterSpace(lsp, tuple(co[n][0] for n in lsp), tuple(co[n][1] for n in lsp))
        phi = space.forward(theta)
        log_z = np.array([_log_z(prior.lsp_sigma_upper()) if n == "lsp_sigma" else _log_z(np.inf) for n in lsp])
        out = out + jnp.sum(-jnp.abs(phi) ** ORDERS_EXPONENT - log_z, -1) + space.log_jacobian(theta)
        inside &= jnp.all(jnp.isfinite(phi), -1)
        if "lsp_sigma" in lsp:
            inside &= th["lsp_sigma"] <= prior.lsp_sigma_cap
    if any(n in names for n in RATIOS):
        law = ln_ratio_law(jnp.asarray(teff, float))
        for n in RATIOS:
            if n in names:
                r = th[n]
                out = out + norm.logpdf(jnp.log(r), law[..., RATIOS.index(n)], ratio_scatter) - jnp.log(r)
    return jnp.where(inside, out, -jnp.inf)


def assemble(draws: dict, fixed: dict | None = None):
    """θ (…, len(PARAMS)) from the head's draws by name (``PosteriorModel.sample``), the parameters it does not infer
    set from ``fixed`` (the one-mode slice: s = 0, c = 1, which its kernel ignores; no LSP: ``LSP_ABSENT``; a G-only
    head's ratios at 1, which G rows never read)."""
    fixed = {"shape": 0.0, "dnu_factor": 1.0, "ratio_bp": 1.0, "ratio_rp": 1.0, **LSP_ABSENT, **(fixed or {})}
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
    ll = log_likelihood(stars, theta, chunk=chunk, lsp=any(n in LSP for n in model.space.names))
    lw = importance_log_weights(ll, lp, log_q)
    return {"log_w": lw, "efficiency": np.array([efficiency(row) for row in lw]),
            "k_hat": np.array([psis(row)[1] for row in lw]), "theta": theta}
