"""The gold sample's reference: a star's terms in the population fit by nested sampling, independent of the grid and of
the network (study 70; lab notebook A54, "The gold sample").

The term is the integral every arm estimates (``importance_terms``: the grid's pointwise likelihood, the amplitude by
Laplace, uniform in q and s over the box),

    I(Λ) = ∫ L(z) π(q, s) p_Λ(x, u) dz,      z = (x, u, q, s) = (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s).

**One run for every density.** Nested sampling integrates L against a prior; here the prior is

    P(z) = π(q, s) p_env(x, u) / C,      p_env = (1 − α) (1/M) Σ_Λ p_Λ + α U_box(x, u),      C = ∫_box p_env,

the M population densities' mixture with a share α of the box's uniform (so that the run also covers what the
densities miss, and later studies can reweight to other densities). Nested slice sampling (Yallup, Kroupa & Handley
2026, arXiv:2601.23252; ``blackjax.nss``) gives Z_env = ∫ L P dz and the dead points z_i with posterior weights W_i;
then for each density

    I(Λ) = C Z_env Σ_i W_i p_Λ(x_i, u_i) / p_env(x_i, u_i),

the ratio bounded by M/(1 − α), so every density is estimated as well as the posterior is sampled. Z_env's own error
is common to all M densities and cancels in their differences, the gradients the population fit uses.

**Its error.** Within a run, the simulated shrinkage of the prior volume (``shapes`` realizations,
``blackjax.ns.utils.log_weights``) gives each term's spread; independent runs (``gold-reference --runs``) add the
inner sampler's own noise, which the shrinkage does not see. The settings were checked on a four-dimensional Gaussian
with a known evidence: 1000 live points, half deleted per step, 20 inner slice steps, unbiased within ≈ 0.1 nat.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``z``               z           (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s), (K, 4)
``alpha``           α           the box's share of the prior's (x, u) density
``log_c``           log C       the prior's mass inside the box, (x, u)
``log_z_env``       log Z_env   the evidence under the envelope prior
``terms``           log I(Λ)    the star's term for each population density
``terms_sd``        —           their spread over the simulated volume shrinkages [nat]
``n_live``          —           live points
``inner_steps``     —           slice steps per replaced point
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A54, "The gold sample".
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..stars.solar_like import large_separation
from .importance_terms import Box


@dataclass(frozen=True)
class NestedTerms:
    terms: np.ndarray
    terms_sd: np.ndarray
    log_z_env: float
    log_z_env_sd: float
    log_c: float
    z: np.ndarray
    log_l: np.ndarray
    log_w: np.ndarray
    n_evaluations: int
    iterations: int
    converged: bool
    ess: float
    seconds: float
    step_seconds: tuple = ()             # wall seconds of each step of the batch (the first includes the compilation)
    step_calls: tuple = ()               # this run's likelihood calls in each of those steps (0 once it has converged)


def theta_of_z_jax(z):
    """(ν_c, Γ, s, c) from one z, traceable (``importance_terms.theta_of_z``'s map)."""
    nu_c = 10.0 ** z[0]
    c = nu_c / 10.0 ** z[1] / large_separation(nu_c)
    return jnp.stack([nu_c, nu_c / 10.0 ** z[2], z[3], c])


def envelope(box: Box, centres, widths, alpha: float, densities, rng, n_mass: int = 200_000):
    """The envelope prior's pieces: log p_env(x, u) (traceable), a sampler of P restricted to the box, and log C.
    ``centres`` (M, 2): each density's mean in (x, d), d = x − u = log₁₀ Δν; ``widths`` (2,): its widths; ``densities``:
    the M log p_Λ(x, u), as ``grid_refinement.population_densities`` makes them."""
    centres, widths = np.asarray(centres, float), np.asarray(widths, float)
    m = len(centres)
    area = (box.hi[0] - box.lo[0]) * (box.hi[1] - box.lo[1])

    def inside_xu(x, u):
        return (x >= box.lo[0]) & (x <= box.hi[0]) & (u >= box.lo[1]) & (u <= box.hi[1])
    mass = []
    for c in centres:
        x = c[0] + widths[0] * rng.standard_normal(n_mass)
        u = x - (c[1] + widths[1] * rng.standard_normal(n_mass))
        mass.append(np.mean(inside_xu(x, u)))
    log_c = float(np.log((1 - alpha) * np.mean(mass) + alpha))

    def log_env(x, u):
        parts = jnp.stack([dens(x, u) for dens in densities])
        mix = jax.scipy.special.logsumexp(parts) + jnp.log((1 - alpha) / m)
        return jnp.logaddexp(mix, jnp.log(alpha / area))

    def sample(n):
        out = []
        while sum(len(o) for o in out) < n:
            k = 4 * n
            comp = rng.integers(0, m, k)
            x = centres[comp, 0] + widths[0] * rng.standard_normal(k)
            u = x - (centres[comp, 1] + widths[1] * rng.standard_normal(k))
            flat = rng.random(k) < alpha
            x = np.where(flat, box.lo[0] + (box.hi[0] - box.lo[0]) * rng.random(k), x)
            u = np.where(flat, box.lo[1] + (box.hi[1] - box.lo[1]) * rng.random(k), u)
            q = box.lo[2] + (box.hi[2] - box.lo[2]) * rng.random(k)
            s = box.lo[3] + (box.hi[3] - box.lo[3]) * rng.random(k)
            z = np.stack([x, u, q, s], axis=1)
            out.append(z[box.inside(z)])
        return np.concatenate(out)[:n]
    return log_env, sample, log_c


def nested_terms(evaluator, box: Box, densities, centres, widths, key, rng, n_live: int = 1000, delete: float = 0.5,
                 inner_steps: int = 20, alpha: float = 0.1, dlogz: float = float(np.log(1e-3)),
                 max_iterations: int = 5000, shapes: int = 100, lsp_box=None) -> NestedTerms:
    """One nested-sampling run of a star: ``nested_runs`` with one key and one generator."""
    return nested_runs(evaluator, box, densities, centres, widths, [key], [rng], n_live=n_live, delete=delete,
                       inner_steps=inner_steps, alpha=alpha, dlogz=dlogz, max_iterations=max_iterations, shapes=shapes,
                       lsp_box=lsp_box)[0]


def nested_runs(evaluator, box: Box, densities, centres, widths, keys, rngs, n_live: int = 1000, delete: float = 0.5,
                inner_steps: int = 20, alpha: float = 0.1, dlogz: float = float(np.log(1e-3)),
                max_iterations: int = 5000, shapes: int = 100, lsp_box=None) -> list[NestedTerms]:
    """Independent nested-sampling runs of a star (module docstring), one per (``keys[r]``, ``rngs[r]``), stepped
    together: the sampler's step is vectorized over the runs, so each step evaluates every run's replaced points in one
    batch (the likelihood is latency-bound below a few thousand rows: study 92), and compiled once for all of them. A run
    that has converged is frozen while the others go on; each run is the one ``nested_terms`` would give with its key
    and generator. ``evaluator`` a ``CellEvaluator`` (its pointwise likelihood), ``densities`` the M population densities
    log p_Λ(x, u) (traceable), ``centres`` and ``widths`` their Gaussians' parameters in (x, d); a run stops when its live
    points could add less than e^``dlogz`` of Z (``converged``) or after ``max_iterations``. ``lsp_box`` ((3, 2),
    ``lsp_marginal.LSPPrior.box``): the one model, z extended by (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L) uniform over that box
    (the per-star stage's interim prior), integrated jointly with the template's parameters: the reference for stars
    with an LSP."""
    import blackjax
    from blackjax.ns.utils import finalise
    t0 = time.time()
    n_runs = len(keys)
    pieces = [envelope(box, centres, widths, alpha, densities, rng) for rng in rngs]      # each run its own log C
    log_env, log_cs = pieces[0][0], [p[2] for p in pieces]
    lo_np, hi_np = np.asarray(box.lo, float), np.asarray(box.hi, float)
    log_qs = -float(np.log((box.hi[2] - box.lo[2]) * (box.hi[3] - box.lo[3])))
    if lsp_box is not None:                                  # the LSP's three dimensions, uniform in z
        lb = np.asarray(lsp_box, float)
        lo_np, hi_np = np.concatenate([lo_np, lb[:, 0]]), np.concatenate([hi_np, lb[:, 1]])
        log_qs -= float(np.sum(np.log(lb[:, 1] - lb[:, 0])))

    def sample(r, n):
        z = pieces[r][1](n)
        if lsp_box is None:
            return z
        return np.concatenate([z, lb[:, 0] + (lb[:, 1] - lb[:, 0]) * rngs[r].random((n, 3))], axis=1)
    lo, hi = jnp.asarray(lo_np), jnp.asarray(hi_np)
    point = evaluator.point_function()

    def theta_of(z):
        th = theta_of_z_jax(z)
        return th if lsp_box is None else jnp.concatenate([th, 10.0 ** z[4:7]])

    def inside(z):
        return jnp.all((z >= lo) & (z <= hi))

    def logprior(z):                                         # log C, a constant, does not change the sampling
        return jnp.where(inside(z), log_qs + log_env(z[0], z[1]) - log_cs[0], -jnp.inf)

    def loglik(z):
        ll = point(theta_of(jnp.where(inside(z), z, 0.5 * (lo + hi))))
        return jnp.where(inside(z) & jnp.isfinite(ll), ll, -jnp.inf)
    algo = blackjax.nss(logprior, loglik, num_inner_steps=inner_steps, num_delete=max(1, int(n_live * delete)))
    start = jnp.stack([jnp.asarray(sample(r, n_live)) for r in range(n_runs)])   # the default float, as lo and hi
    state = jax.vmap(algo.init)(start)
    step = jax.jit(jax.vmap(algo.step))
    split = jax.jit(jax.vmap(jax.random.split))
    keys = jnp.stack([jnp.asarray(k) for k in keys])
    active = np.ones(n_runs, bool)
    dead, calls, iterations = [], np.full(n_runs, n_live), np.zeros(n_runs, int)
    converged = np.zeros(n_runs, bool)
    step_seconds, step_calls = [], []
    while active.any():
        t_step = time.time()
        pairs = split(keys)
        keys, k = pairs[:, 0], pairs[:, 1]
        new, info = step(k, state)
        dead.append((info, active.copy()))
        ui = info.update_info
        per = np.asarray(jnp.sum(ui.num_expansions.reshape(n_runs, -1), axis=1)
                         + jnp.sum(ui.num_shrink.reshape(n_runs, -1), axis=1)) + ui.num_shrink[0].size
        calls[active] += per[active]
        iterations[active] += 1
        keep = jnp.asarray(active)                           # converged runs keep their final state
        state = jax.tree.map(lambda a, b, keep=keep: jnp.where(keep.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), new, state)
        gap = np.asarray(state.integrator.logZ_live - state.integrator.logZ)
        converged |= active & (gap < dlogz)
        active &= ~converged & (iterations < max_iterations)
        step_seconds.append(time.time() - t_step)                            # the gap's read waits for the step
        step_calls.append(np.where(dead[-1][1], per, 0))
    out = []
    seconds = time.time() - t0
    for r in range(n_runs):
        take = lambda tree, r=r: jax.tree.map(lambda a: a[r], tree)                  # noqa: E731
        fin = finalise(take(state), [take(info) for info, on in dead if on[r]], update_info=False)
        _, k = jax.random.split(keys[r])
        res = _terms_of(fin, k, shapes, log_env, densities, log_cs[r], int(calls[r]), int(iterations[r]),
                        bool(converged[r]), seconds)
        out.append(dataclasses.replace(res, step_seconds=tuple(step_seconds),
                                       step_calls=tuple(int(c[r]) for c in step_calls)))
    return out


def _terms_of(fin, key, shapes: int, log_env, densities, log_c: float, calls: int, iterations: int, converged: bool,
              seconds: float) -> NestedTerms:
    """One finished run's terms for every density (module docstring), from its dead and final live points."""
    from blackjax.ns.utils import log_weights
    z = np.asarray(fin.particles.position, float)
    log_l = np.asarray(fin.particles.loglikelihood, float)
    lw = np.asarray(log_weights(key, fin, shape=shapes), float)               # (N, shapes): log dX + log L
    log_z = jax.scipy.special.logsumexp(lw, axis=0)
    log_w_post = lw - np.asarray(log_z)[None]                                 # posterior log weights, per realization
    env = np.asarray(jax.vmap(log_env)(jnp.asarray(z[:, 0]), jnp.asarray(z[:, 1])), float)
    terms = []
    for dens in densities:                                                    # in logs: far densities underflow
        log_r = np.asarray(dens(z[:, 0], z[:, 1]), float) - env
        terms.append(log_c + np.asarray(log_z) + np.logaddexp.reduce(log_w_post + log_r[:, None], axis=0))
    terms = np.array(terms)                                                   # (M, shapes)
    w_mean = np.exp(log_w_post).mean(axis=1)
    ess = float(w_mean.sum() ** 2 / np.sum(w_mean**2))
    return NestedTerms(terms.mean(axis=1), terms.std(axis=1), float(np.mean(log_z)), float(np.std(log_z)), log_c,
                       z.astype(np.float32), log_l.astype(np.float32), np.log(w_mean + 1e-300).astype(np.float32),
                       calls, iterations, converged, ess, seconds)
