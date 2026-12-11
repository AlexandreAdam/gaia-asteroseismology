"""Class grids of many stars in one compiled call: the per-star constants as padded inputs (design M5d, D5).

``class_evidence`` compiles one function per star (its constants are baked in). Here a star is a pytree of
arrays padded to a common shape, so one compiled function serves every star of a batch and is mapped over
cells and stars (the GPU path; on a CPU it is the same code):

    rows        n → n_pad: padded rows have infinite variance (weight 0) and a zero row of X;
    transits    m → m_pad: padded transits lie after the last real one, with variance PAD_VARIANCE in the
                reduced problem, their log det subtracted (``multiband``);
    columns     p → p_pad: zero columns of prior variance 1 (their Woodbury terms cancel exactly);
    cells       c → c_pad: copies of the last real cell, with prior mass 0 (log mass −∞);
    blend       the blend columns' scale mixture (``star_likelihood``) → ``BLEND_NODES`` nodes, absent ones of log
                weight −∞; a star without a mixture is one node, its own prior variances (used only when the batch's
                static ``blend`` is on).

The result equals ``class_evidence.class_grid`` star by star (tests: to 1e-8 nats). The likelihood of a cell
is the one of ``star_likelihood.fit_arrays`` with the mask of the real rows; the amplitude is integrated by the
same ``laplace_in_u``. Whether the outlier EM runs is a static choice for the batch (any star with outliers):
a star without outliers then runs the EM with rates 0, which equals the Gaussian likelihood.

**The one noise model** (v5, ``instrument_model``): its white part is in ``base``; its correlated terms are one
kernel beside the signal on each star's transits (``noise_solver``; the epoch inputs packed per transit, 0 on padded
ones, which ``PAD_VARIANCE`` keeps out of the real block), and its per-star scale λ is mixed over its nodes in
``fit_arrays``. The batch shares it (``shared_noise``); it is G's alone, one row per transit.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_pad``, ``m_pad``  —         padded rows and transits (multiples of ``quantum``)
``p_pad``           —           padded nuisance columns
``c_pad``           —           padded cells per star
``mu_u``, ``s_u``   μ_u, s_u    centre and width of the amplitude prior per cell (ln σ)
``chunk``           —           cells evaluated together (``lax.map`` batch size)
``blend_log_w``     log w_m     the blend mixture's log weights, padded to ``BLEND_NODES``
``blend_var``       τ_m²        its nodes' variances
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BB, "The integrals, on grids"; Appendix BC, "What it
costs"; design/M5d_compute.md, D5.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .class_evidence import laplace_in_u
from .class_priors import LN10, AmplitudePrior, Cells, one_mode_log_mass
from .likelihood_grid import LikelihoodGrid
from .marginal_likelihood import DiagonalSolver
from .multiband import MultibandSolver, transit_index
from .noise_models import StarNoise
from .signal_models import MODELS
from .star_likelihood import BlendMixture, StarData, fit_arrays

PAD_TIME_STEP = 1.0e3      # days between padded transits, after the last real one
BLEND_NODES = 4            # the blend mixture's nodes, padded (``simulation.blend_prior.N_NODES``)


class StarArrays(NamedTuple):
    """One star's likelihood constants as (padded) arrays: a pytree that can be stacked and mapped over."""

    y: np.ndarray
    base: np.ndarray            # the instrument's variance per row (∞ on padded rows)
    sigma: np.ndarray
    out_var: np.ndarray
    rate: np.ndarray
    out_dof: np.ndarray         # the outlier component's degrees of freedom per row (∞: Gaussian)
    band: np.ndarray
    transit: np.ndarray
    row_mask: np.ndarray
    times: np.ndarray
    transit_mask: np.ndarray
    X: np.ndarray
    prior_var: np.ndarray
    ratio: np.ndarray
    blend_mask: np.ndarray      # the blend columns among X's (p_pad,); all False without a mixture
    blend_log_w: np.ndarray     # the mixture's log weights (BLEND_NODES,), −∞ on absent nodes
    blend_var: np.ndarray       # its variances τ_m² (BLEND_NODES,)
    early_1: np.ndarray         # v5's epoch inputs per transit (``instrument_kernel.EpochInputs``; 0 without v5
    early_2: np.ndarray         # and on padded transits)
    big_1: np.ndarray
    big_2: np.ndarray


def round_up(x: int, quantum: int) -> int:
    return int(-(-int(x) // quantum) * quantum)


def shape_of(star: StarData) -> tuple[int, int, int]:
    """(rows, transits, columns) of a star."""
    p = 0 if star.X is None or np.size(star.X) == 0 else np.asarray(star.X).reshape(star.t.size, -1).shape[1]
    return int(star.t.size), int(np.unique(star.t).size), int(p)


def pack(star: StarData, n_pad: int, m_pad: int, p_pad: int) -> StarArrays:
    """``star`` padded to (n_pad rows, m_pad transits, p_pad columns) (module docstring)."""
    inst = star.instrument
    n, m, p = shape_of(star)
    if n > n_pad or m > m_pad or p > p_pad:
        raise ValueError(f"star of shape {(n, m, p)} does not fit {(n_pad, m_pad, p_pad)}")
    t, band, sigma = np.asarray(star.t, float), np.asarray(star.band, np.int64), np.asarray(star.sigma, float)
    y = np.asarray(inst.correct(t, band, star.y) if inst.drift is not None else star.y, float)
    times, transit = transit_index(t)

    def pad(a, size, value):
        out = np.full(size, value, dtype=np.result_type(a, type(value)))
        out[: len(a)] = a
        return out

    X = np.zeros((n_pad, p_pad))
    prior_var = np.ones(p_pad)
    if p:
        X[:n, :p] = np.asarray(star.X, float).reshape(n, p)
        prior_var[:p] = np.broadcast_to(np.asarray(star.prior_var, float), (p,))
    pad_times = times[-1] + PAD_TIME_STEP * np.arange(1, m_pad - m + 1)
    blend_mask, blend_log_w, blend_var = np.zeros(p_pad, bool), np.full(BLEND_NODES, -np.inf), np.zeros(BLEND_NODES)
    blend_log_w[0] = 0.0
    if star.blend is not None:
        k = len(star.blend.log_weights)
        if k > BLEND_NODES:
            raise ValueError(f"a blend mixture of {k} nodes: at most {BLEND_NODES}")
        blend_mask[:p] = np.asarray(star.blend.mask, bool)
        blend_log_w[:] = -np.inf
        blend_log_w[:k] = np.asarray(star.blend.log_weights, float)
        blend_var[:k] = np.asarray(star.blend.variance, float)
    epochs = [np.zeros(m)] * 4
    if star.epochs is not None:                 # v5: G only, one row per transit (``evidence_pipeline._v5_epochs``)
        if n != m or np.any(band != 0):
            raise ValueError("the one noise model (v5) is G's, one row per transit")
        epochs = [np.asarray(getattr(star.epochs, k), float) for k in ("early_1", "early_2", "big_1", "big_2")]
    return StarArrays(
        y=pad(y, n_pad, 0.0),
        base=pad(np.asarray(inst.noise_variance(sigma, band), float), n_pad, np.inf),
        sigma=pad(sigma, n_pad, 1.0),
        out_var=pad(np.asarray(inst.outlier_variance(sigma), float) * np.ones(n), n_pad, 1.0),
        rate=pad(np.asarray(inst.outlier_rates(n, t), float), n_pad, 0.0),
        out_dof=pad(np.asarray(inst.outlier_dofs(n), float), n_pad, np.inf),
        band=pad(band, n_pad, 0),
        transit=pad(transit.astype(np.int64), n_pad, 0),
        row_mask=pad(np.ones(n, bool), n_pad, False),
        times=np.concatenate([times, pad_times]),
        transit_mask=pad(np.ones(m, bool), m_pad, False),
        X=X, prior_var=prior_var, ratio=np.asarray(star.ratio, float),
        blend_mask=blend_mask, blend_log_w=blend_log_w, blend_var=blend_var,
        **{k: pad(e, m_pad, 0.0) for k, e in zip(("early_1", "early_2", "big_1", "big_2"), epochs, strict=True)})


def stack(arrays) -> StarArrays:
    return StarArrays(*(np.stack(field) for field in zip(*arrays, strict=True)))


class SharedNoise(NamedTuple):
    """The batch's one noise model (v5; ``instrument_model``): θ (None: none), its switched-on terms and the per-star
    scale's nodes λ (None: λ = 1). Every star of a batch shares it."""

    theta: object = None
    terms: tuple = ()
    scales: object = None

    def kernel(self, scale=1.0):
        """λ C_corr (``instrument_kernel.noise_kernel``), or None."""
        if self.theta is None:
            return None
        from .instrument_kernel import noise_kernel
        return noise_kernel(self.theta, self.terms, scale=scale)

    def key(self):
        """A hashable identity (θ by identity: the caller keeps it alive)."""
        return (id(self.theta), self.terms, None if self.scales is None else tuple(np.asarray(self.scales).tolist()))


NO_SHARED_NOISE = SharedNoise()


def shared_noise(stars) -> SharedNoise:
    """The stars' one noise model, which they must share (refused otherwise); empty without v5."""
    insts = [s.instrument for s in stars]
    theta = insts[0].noise_theta
    if any(i.noise_theta is not theta and i.noise_theta != theta for i in insts) or \
            any((i.noise_terms, i.noise_scale) != (insts[0].noise_terms, insts[0].noise_scale) for i in insts):
        raise ValueError("a batch's stars must share the one noise model (v5)")
    if theta is None:
        return SharedNoise()
    return SharedNoise(theta, tuple(insts[0].noise_terms), insts[0].scale_nodes())


def epoch_inputs(a: StarArrays):
    """v5's ``EpochInputs`` at a packed star's transits."""
    from .instrument_kernel import EpochInputs
    return EpochInputs(a.times, a.early_1, a.early_2, a.big_1, a.big_2)


def noise_solver(a: StarArrays, kernel, ratio, shared: SharedNoise = NO_SHARED_NOISE):
    """``(variance, λ) ↦ Solver`` of a packed star: the signal's ``kernel`` (or None) beside the one noise model's
    λ C_corr, or a diagonal solver when neither is there."""
    def make(var, scale=1.0):
        corr = shared.kernel(scale)
        if kernel is None and corr is None:
            return DiagonalSolver(var, a.row_mask)
        return MultibandSolver(kernel, None, a.band, jnp.sqrt(var), ratio, transit=a.transit, times=a.times,
                               row_mask=a.row_mask, transit_mask=a.transit_mask, noise_kernel=corr,
                               inputs=None if corr is None else epoch_inputs(a))
    return make


def _loglike(a: StarArrays, model, theta, sigma, gamma, noise, outliers, kappa=None, blend: bool = False,
             shared: SharedNoise = NO_SHARED_NOISE):
    """``fit_arrays`` on a packed star; ``blend`` (static): with its blend columns' scale mixture (a star packed
    without one carries a single node, its own prior variance, so a mixed batch is exact); ``shared``: the batch's
    one noise model."""
    mix = BlendMixture(a.blend_mask, a.blend_log_w, a.blend_var) if blend else None
    return fit_arrays(noise_solver(a, model.kernel(theta, sigma), a.ratio, shared), a.y, a.base, a.sigma, a.out_var,
                      a.rate, a.X, a.prior_var, gamma, noise, outliers=outliers, mask=a.row_mask, out_dof=a.out_dof,
                      kappa=kappa, blend=mix, scales=shared.scales)


def _cell(a: StarArrays, model, theta_vec, mu_u, s_u, noise, outliers, newton_steps, shared=NO_SHARED_NOISE):
    theta = tuple(theta_vec[i] for i in range(theta_vec.shape[0]))
    gamma = kappa = None
    if outliers:
        fit = _loglike(a, model, theta, jnp.exp(mu_u), None, noise, True, shared=shared)
        gamma, kappa = jax.lax.stop_gradient(fit.gamma), jax.lax.stop_gradient(fit.kappa)
    return laplace_in_u(lambda u: _loglike(a, model, theta, jnp.exp(u), gamma, noise, outliers, kappa,
                                           shared=shared).log_likelihood,
                        mu_u, s_u, newton_steps)


def batch_shapes(stars, quantum: int = 16) -> tuple[int, int, int]:
    shapes = np.array([shape_of(s) for s in stars])
    return round_up(shapes[:, 0].max(), quantum), round_up(shapes[:, 1].max(), quantum), int(shapes[:, 2].max())


def class_grids(stars, class_name: str, cells: list, amplitudes: list, *, newton_steps: int = 6,
                chunk: int = 64, quantum: int = 16, noise: StarNoise | None = None) -> list[LikelihoodGrid]:
    """``class_evidence.class_grid`` for every star of ``stars`` in one compiled call (module docstring).
    ``cells`` and ``amplitudes`` are per star (their masses set); the stars share the noise model."""
    model = MODELS[class_name]
    noise = stars[0].noise if noise is None else noise
    n_pad, m_pad, p_pad = batch_shapes(stars, quantum)
    arrays = stack([pack(s, n_pad, m_pad, p_pad) for s in stars])
    outliers = any(s.has_outliers for s in stars)
    shared = shared_noise(stars)
    c_pad = max(c.n for c in cells)
    P = cells[0].values.shape[1]
    theta = np.zeros((len(stars), c_pad, P))
    mu = np.zeros((len(stars), c_pad))
    s_u = np.array([a.scatter * LN10 for a in amplitudes])
    for k, (c, amp) in enumerate(zip(cells, amplitudes, strict=True)):
        theta[k, : c.n], theta[k, c.n:] = c.values, c.values[-1]
        at = c.values[:, 0] if class_name == "solar_like" else None
        mu[k, : c.n] = np.asarray(amp.mean_log10(at)) * LN10
        mu[k, c.n:] = mu[k, c.n - 1]

    def one_star(a, th, mu_k, su):
        return jax.lax.map(lambda x: _cell(a, model, x[0], x[1], su, noise, outliers, newton_steps, shared),
                           (th, mu_k), batch_size=chunk)

    ll, s_hat, s_sd = jax.jit(jax.vmap(one_star))(arrays, jnp.asarray(theta), jnp.asarray(mu), jnp.asarray(s_u))
    ll, s_hat, s_sd = np.asarray(ll), np.asarray(s_hat), np.asarray(s_sd)
    return [LikelihoodGrid(class_name, c.parameters, c.values, c.log_mass, ll[k, : c.n], s_hat[k, : c.n],
                           s_sd[k, : c.n]) for k, c in enumerate(cells)]


def constant_grids(stars, *, quantum: int = 16, noise: StarNoise | None = None) -> list[LikelihoodGrid]:
    """``class_evidence.constant_grid`` for every star, in one compiled call."""
    model = MODELS["constant"]
    noise = stars[0].noise if noise is None else noise
    n_pad, m_pad, p_pad = batch_shapes(stars, quantum)
    arrays = stack([pack(s, n_pad, m_pad, p_pad) for s in stars])
    outliers = any(s.has_outliers for s in stars)
    shared = shared_noise(stars)
    ll = jax.jit(jax.vmap(lambda a: _loglike(a, model, (), 0.0, None, noise, outliers,
                                             shared=shared).log_likelihood))(arrays)
    return [LikelihoodGrid("constant", (), np.zeros((1, 0)), np.zeros(1), np.array([float(v)])) for v in ll]


def evidences_batch(stars, solar_priors, solar_cells, mode_priors, mode_cells, *, newton_steps: int = 6,
                    chunk: int = 64, quantum: int = 16) -> list[dict]:
    """``class_evidence.evidences`` for every star (generator masses for the one-mode class), in one compiled
    call per class: a list of {class: LikelihoodGrid}."""
    mode = [Cells(c.parameters, c.values, one_mode_log_mass(c, p), c.area, c.fisher_point, c.lower, c.upper)
            for c, p in zip(mode_cells, mode_priors, strict=True)]
    kw = dict(newton_steps=newton_steps, chunk=chunk, quantum=quantum)
    const = constant_grids(stars, quantum=quantum)
    one = class_grids(stars, "mode", mode, [p.amplitude for p in mode_priors], **kw)
    solar = class_grids(stars, "solar_like", list(solar_cells), [p.amplitude for p in solar_priors], **kw)
    return [{"constant": c, "mode": m, "solar_like": sl} for c, m, sl in zip(const, one, solar, strict=True)]


__all__ = ["NO_SHARED_NOISE", "AmplitudePrior", "Cells", "SharedNoise", "StarArrays", "batch_shapes", "class_grids", "constant_grids", "evidences_batch", "noise_solver",
           "pack", "round_up", "shared_noise", "stack"]
