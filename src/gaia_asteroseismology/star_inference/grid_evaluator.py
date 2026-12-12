"""The adaptive grid's evaluator: one star's likelihood in a cell of (log ν_c, log n), its nuisances integrated (T1.12;
lab notebook A36).

At a cell's centre y = (ν_c, Δν), with x = log₁₀ ν_c, u = log₁₀ n and Δν = ν_c / n, the nested template's other
parameters are integrated:

    L(y) = Σ_j w_j Σ_k v_k ∫_{ln A_lo}^{ln A_hi} p(D | A, ν_c, Γ_k, s_j, c) d ln A / ln(A_hi/A_lo),      c = Δν / Δν_SR(ν_c),

* the **amplitude** A (the total rms) by Laplace in u = ln A under a prior flat in ln A over the seismic prior's
  amplitude core (``stars.seismic_prior``, ``amplitude_core``; ``class_evidence.laplace_in_box``, truncated at the
  core's edges; decision 2 of design/single_source_of_truth.md, 2026-12-05; before, a log-normal about 1 %, a decade
  either way): the cell stores the estimate Â and its error, so that the population fit can replace this interim prior
  by the amplitude relation (A35);
* the **linewidth** Γ = ν_c / Q on ``n_q`` Gauss–Legendre nodes Q_k in log₁₀ Q over ``q_range`` (weights v_k, a uniform
  prior in log Q); nine nodes integrate L(log Q) to 0.02 nat on weak and bright stars, where three erred by 0.5–0.65
  (A40);
* (T1.13's one model, an LSP in every star) an **LSP** held fixed in every cell, ``lsp`` = (σ_L, ν_L, Q_L) at the star's posterior mean
  (``lsp_marginal``), its marginal over the LSP's parameters a constant per star; ``at_lsp`` gives one cell's
  likelihood at many LSPs, for that marginal;
* the **shape** s on ``n_s`` Gauss–Lobatto nodes s_j in [0, 1] (weights w_j, uniform): the nested template's side modes
  and granulation at 0.7 s and 0.5 s of the central mode. Lobatto's nodes include the ends, so s = 0 (a single mode)
  is a node and a star with no side modes is not pushed to two dimensions by the template; seven nodes integrate
  L(s) to 0.02 nat on stars up to S/N 32, where three erred by up to 0.4 (lab notebook A40). Each node's likelihood (summed over Γ) is kept apart,
  ``log_like_s``, so that a later fit can learn the distribution of s from the same grid (A36, "The template's shape").

**Outliers.** The outlier EM (each epoch's probability of being an outlier, A37) depends on the amplitude: run at Newton's
start (1 %, ``AMPLITUDE_START``), a bright star's mode is partly taken for outliers, and the likelihood spikes from cell to cell
(32.6 nats of spread where the exact likelihood varies by 1.1, A40). So the EM is re-run at the Laplace estimate Â and
the Laplace step repeated from there, ``refits`` times (one by default): the outlier probabilities are then those of
the amplitude the data favour, as in the exact likelihood near its peak.

**Blends** (audit F6). With a star's blend mixture (``StarData.blend``: the blend columns' prior a scale mixture, the
weights and scales of ``simulation.blend_prior``), the likelihood throughout is the mixture's (``star_likelihood``), and
each θ also returns each node's log L less the mixture's, δ_m, at the Laplace estimate Â: the population fit or a later
blend prior w'_m then reweights a cell or a draw by log Σ_m w'_m e^{δ_m} (exact at Â; the Laplace step's shape shared by
the nodes). Per cell, δ is summed over the nodes of Γ and s like L (``node_sums``).

The star's arrays are packed once; the likelihood of a batch of (ν_c, Γ, s, c) is compiled once per noise model,
outlier switch, padded star shape and padded batch size (a module-level cache, as ``amortized.exact``), so that many
stars and many refinement rounds reuse it. The sums over the nodes of Γ and s (log-sum-exp) and the choice of the best
node run in the same compiled function, on the device: per cell only L, its n_s values per node of s and (Â, σ_Â) come
back to the host, not the n_s n_q values per cell. Building θ for a round's cells (their number changes every round)
stays on the host.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``amplitude_range`` A_lo, A_hi  the amplitude's interim prior: flat in ln A over it (the seismic prior's core)
``q_range``         —           the range of the quality factor Q = ν_c/Γ
``n_q``, ``n_s``    —           nodes in log Q and in s
``A_hat``, ``A_sd`` Â, σ_Â      the amplitude's Laplace estimate and error at the cell's best node
``log_like_s``      —           the cell's log likelihood at each node of s (summed over Γ)
``blend_delta``     δ_m         each blend node's log L less the mixture's (per row of θ, or per cell)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid"; the lab notebook
(notes/lab_notebook), Chapter A36, "The grid pipeline at DR4's scale: the design".
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..stars.seismic_prior import T1_V1
from ..stars.solar_like import large_separation
from .batched_evidence import NO_SHARED_NOISE, _loglike, pack, round_up, shape_of, shared_noise
from .class_evidence import laplace_in_box
from .signal_models import NestedTemplate, NestedTemplateLSP
from .star_likelihood import StarData

MODEL = NestedTemplate()
MODEL_LSP = NestedTemplateLSP()
BATCH_LADDER = (256, 1024, 4096, 16384, 65536)


@dataclass(frozen=True)
class GridPriors:
    """The nuisances' interim priors and nodes (module docstring)."""

    amplitude_range: tuple = T1_V1.amplitude_core   # flat in ln A over it (``stars.seismic_prior``'s t1-v1)
    q_range: tuple = T1_V1.q_core               # ``stars.seismic_prior``'s t1-v1
    n_q: int = 9
    n_s: int = 7
    newton_steps: int = 6
    refits: int = 1

    @classmethod
    def from_seismic(cls, prior, **nodes) -> GridPriors:
        """The interim priors of a ``stars.seismic_prior.SeismicPrior`` version (Q's and A's cores); ``nodes``: the
        quadrature's settings (``n_q``, ``n_s``, ``newton_steps``, ``refits``)."""
        return cls(amplitude_range=tuple(prior.amplitude_core), q_range=tuple(prior.q_core), **nodes)

    @property
    def u_range(self) -> tuple:
        """The box of u = ln A."""
        return float(np.log(self.amplitude_range[0])), float(np.log(self.amplitude_range[1]))


def gauss_legendre(n: int, lo: float, hi: float):
    """Nodes on [lo, hi] and log weights summing to one (a uniform prior over the interval)."""
    t, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (t + 1) / 2, np.log(w / 2)


def gauss_lobatto(n: int, lo: float, hi: float):
    """Nodes on [lo, hi], both ends included, and log weights summing to one; exact for polynomials of degree 2n − 3."""
    c = np.zeros(n)
    c[-1] = 1.0
    t = np.concatenate([[-1.0], np.sort(np.polynomial.legendre.legroots(np.polynomial.legendre.legder(c)).real), [1.0]])
    w = 2.0 / (n * (n - 1) * np.polynomial.legendre.legval(t, c) ** 2)
    return lo + (hi - lo) * (t + 1) / 2, np.log(w / 2)


AMPLITUDE_START = float(np.log(0.01))   # Newton's start in u = ln A (A = 1 %, the old prior's centre): not a prior
_COMPILED: dict = {}
CHUNK = 16384     # rows of θ a lax.map step: 4.2× faster than 256 on an A100, flat past 4096 (study 47)


def _cell(a, theta_vec, u_lo, u_hi, noise, outliers: bool, newton_steps: int, refits: int, model=MODEL,
          blend: bool = False, shared=NO_SHARED_NOISE):
    """(log L, Â, σ_Â) at one θ: Laplace in ln A, the outlier EM re-run at Â ``refits`` times (module docstring).
    ``blend`` (static): the likelihood with the star's blend mixture, and a fourth output, each node's log L less the
    mixture's at Â, (``BLEND_NODES``,) (module docstring, "Blends"). ``shared``: the star's one noise model (v5), in
    every likelihood the cell evaluates, as in L₀ (``batched_evidence.constant_grids``)."""
    theta = tuple(theta_vec[i] for i in range(theta_vec.shape[0]))
    if not outliers:
        out = laplace_in_box(lambda u: _loglike(a, model, theta, jnp.exp(u), None, noise, False, blend=blend, shared=shared)
                             .log_likelihood, u_lo, u_hi, newton_steps, AMPLITUDE_START)
        gamma = kappa = None
    else:
        u_at, out = jnp.clip(AMPLITUDE_START, u_lo, u_hi), None
        for _ in range(refits + 1):
            fit = _loglike(a, model, theta, jnp.exp(u_at), None, noise, True, blend=blend, shared=shared)
            gamma, kappa = jax.lax.stop_gradient(fit.gamma), jax.lax.stop_gradient(fit.kappa)
            out = laplace_in_box(lambda u, g=gamma, k=kappa: _loglike(a, model, theta, jnp.exp(u), g, noise, True, k,
                                                                      blend=blend, shared=shared).log_likelihood,
                                 u_lo, u_hi, newton_steps, u_at)
            u_at = jax.lax.stop_gradient(jnp.log(out[1]))
    if not blend:
        return out
    at = _loglike(a, model, theta, jax.lax.stop_gradient(out[1]), gamma, noise, outliers, kappa, blend=True,
                  shared=shared)
    delta = at.node_log_likelihood - at.log_likelihood
    return (*out, jnp.where(jnp.isfinite(a.blend_log_w), delta, jnp.nan))           # absent nodes: NaN


def node_sums(ll, a_hat, a_sd, log_wq, log_ws, delta=None):
    """Per cell, from (cells, n_s, n_q) arrays: log L = log Σ_j w_j Σ_k v_k L_jk, its value per node of s, and (Â, σ_Â)
    at the node of largest w_j v_k L_jk (module docstring). A cell whose nodes are all −∞ gets log L = −∞. With
    ``delta`` (cells, n_s, n_q, M), each blend node's offsets, also the cell's offset per blend node,
    log Σ_jk w_j v_k L_jk e^{δ_jkm} − log L, (cells, M)."""
    n = ll.shape[0]
    per_s = jax.nn.logsumexp(ll + log_wq[None, None, :], axis=2)                               # (n, n_s)
    log_like = jax.nn.logsumexp(per_s + log_ws[None, :], axis=1)
    weighted = ll + log_wq[None, None, :] + log_ws[None, :, None]
    best = jnp.argmax(weighted.reshape(n, -1), axis=1)

    def at_best(v):
        return jnp.take_along_axis(v.reshape(n, -1), best[:, None], axis=1)[:, 0]
    if delta is None:
        return log_like, per_s, at_best(a_hat), at_best(a_sd)
    per_node = jax.nn.logsumexp(weighted[..., None] + delta, axis=(1, 2))                     # (n, M)
    return log_like, per_s, at_best(a_hat), at_best(a_sd), per_node - log_like[:, None]


def forget_compiled():
    """Drops the compiled functions and JAX's own caches. The cache is keyed by the noise model's identity, and each star
    builds its own, so a loop over stars must call this after each: otherwise every star keeps its compiled likelihood
    (about 0.45 GB on CPU) until 16 have piled up (2026-12-07: star-checks killed at 8 GB after 10–13 stars)."""
    _COMPILED.clear()
    jax.clear_caches()


def _compiled(noise, outliers: bool, newton_steps: int, refits: int, chunk: int, model=MODEL, blend: bool = False,
              shared=NO_SHARED_NOISE):
    """Two compiled functions, cached together: ``rows`` gives (log L, Â, σ_Â) at each row of a flat θ; ``cells`` takes
    θ shaped (cells, n_s, n_q, P) and sums over the nodes on the device (module docstring), returning per cell
    (log L, log L per s node, Â, σ_Â at the best node), so that only these come back to the host. With ``blend``,
    each also returns the blend nodes' offsets (per row; per cell)."""
    key = (id(noise), outliers, newton_steps, refits, chunk, model.name, blend, shared.key())
    if key not in _COMPILED:
        if len(_COMPILED) > 16:
            _COMPILED.clear()

        def rows(a, theta, u_lo, u_hi):
            return jax.lax.map(lambda th: _cell(a, th, u_lo, u_hi, noise, outliers, newton_steps, refits, model,
                                                blend, shared), theta, batch_size=chunk)

        def cells(a, theta, log_wq, log_ws, u_lo, u_hi):
            n, ns, nq, p = theta.shape
            out = rows(a, theta.reshape(-1, p), u_lo, u_hi)
            ll, a_hat, a_sd = (v.reshape(n, ns, nq) for v in out[:3])
            delta = out[3].reshape(n, ns, nq, -1) if blend else None
            return node_sums(ll, a_hat, a_sd, log_wq, log_ws, delta)

        _COMPILED[key] = (noise, shared, jax.jit(rows), jax.jit(cells))
    return _COMPILED[key][2:]


def _pad(values: np.ndarray, ladder) -> np.ndarray:
    """``values`` padded along its first axis with copies of its last entry to the next size of ``ladder`` (or a
    multiple of its last), so that the compiled functions see few shapes."""
    m = values.shape[0]
    size = next((b for b in ladder if b >= m), round_up(m, ladder[-1]))
    return np.concatenate([values, np.repeat(values[-1:], size - m, axis=0)]) if size > m else values


class CellEvaluator:
    """``f(x, u)`` for ``adaptive_grid.refine``: one star's cells, nuisances integrated (module docstring)."""

    def __init__(self, star: StarData, priors: GridPriors = GridPriors(), chunk: int = CHUNK, quantum: int = 16,
                 lsp=None, lsp_model: bool = False):
        """``lsp``: an LSP (σ_L, ν_L, Q_L) held fixed in every cell (T1.13's one model, at the star's posterior
        mean, ``lsp_marginal``); ``lsp_model``: the LSP-enabled model without a fixed LSP (for ``at_lsp``)."""
        self.star, self.priors, self.chunk = star, priors, chunk
        self.lsp = None if lsp is None else np.asarray(lsp, float)
        self.model = MODEL_LSP if (lsp is not None or lsp_model) else MODEL
        n, m, p = shape_of(star)
        self.arrays = pack(star, round_up(n, quantum), round_up(m, quantum), max(p, 1))
        self.outliers = star.has_outliers
        self.blend = star.blend is not None
        self.shared = shared_noise([star])           # v5's correlated noise, as in L₀ (empty without v5)
        lq, self.log_wq = gauss_legendre(priors.n_q, *np.log10(priors.q_range))
        self.q = 10 ** lq
        self.s, self.log_ws = gauss_lobatto(priors.n_s, 0.0, 1.0)
        self.n_evaluations = 0

    def _functions(self):
        return _compiled(self.star.noise, self.outliers, self.priors.newton_steps, self.priors.refits, self.chunk,
                         self.model, self.blend, self.shared)

    def point_function(self):
        """log L at one row of θ = (ν_c, Γ, s, c) as a traceable JAX function: the same as ``likelihoods`` row by
        row, for samplers that trace and vectorize the likelihood themselves (nested sampling, the gold sample)."""
        a, (u_lo, u_hi) = self.arrays, self.priors.u_range
        noise, outliers, newton, refits, model, blend, shared = (self.star.noise, self.outliers,
                                                                 self.priors.newton_steps, self.priors.refits,
                                                                 self.model, self.blend, self.shared)
        return lambda th: _cell(a, th, u_lo, u_hi, noise, outliers, newton, refits, model, blend, shared)[0]

    def likelihoods(self, theta: np.ndarray):
        """(log L, Â, σ_Â) at each row of θ = (ν_c, Γ, s, c[, σ_L, ν_L, Q_L]), (M, 4 or 7); the batch padded to the
        ladder. With the star's blend mixture, a fourth: each blend node's log L less the mixture's, (M, nodes)."""
        m = theta.shape[0]
        out = self._functions()[0](self.arrays, jnp.asarray(_pad(theta, BATCH_LADDER)),
                                   *self.priors.u_range)
        self.n_evaluations += m
        return tuple(np.asarray(v)[:m] for v in out)

    def _cells(self, theta: np.ndarray):
        """θ (cells, n_s, n_q, P) -> per cell (log L, log L per s node, Â, σ_Â), the node sums on the device; the cells
        padded so that the rows follow ``BATCH_LADDER``."""
        n, per = theta.shape[0], self.s.size * self.q.size
        ladder = tuple(max(1, b // per) for b in BATCH_LADDER)
        out = self._functions()[1](self.arrays, jnp.asarray(_pad(theta, ladder)), jnp.asarray(self.log_wq),
                                   jnp.asarray(self.log_ws), *self.priors.u_range)
        self.n_evaluations += n * per
        return tuple(np.asarray(v)[:n] for v in out)

    def __call__(self, x, u) -> dict:
        x, u = np.asarray(x, float), np.asarray(u, float)
        nu_c = 10 ** x
        c = nu_c / 10 ** u / large_separation(nu_c)
        n, ns, nq = x.size, self.s.size, self.q.size
        NU = np.broadcast_to(nu_c[:, None, None], (n, ns, nq))
        S = np.broadcast_to(self.s[None, :, None], (n, ns, nq))
        G = NU / self.q[None, None, :]
        C = np.broadcast_to(c[:, None, None], (n, ns, nq))
        theta = np.stack([NU, G, S, C], axis=-1)                                           # (n, n_s, n_q, 4)
        if self.model is MODEL_LSP:
            if self.lsp is None:
                raise ValueError("an LSP-enabled evaluator needs a fixed lsp for cells (or use at_lsp)")
            theta = np.concatenate([theta, np.broadcast_to(self.lsp, (n, ns, nq, 3))], axis=-1)
        out = self._cells(theta)
        res = {"log_like": out[0], "log_like_s": out[1], "A_hat": out[2], "A_sd": out[3]}
        if self.blend:
            res["blend_delta"] = out[4]
        return res

    def at_lsp(self, x: float, u: float, lsp) -> np.ndarray:
        """log L of the cell at (x, u) for each LSP of ``lsp`` ((J, 3): σ_L, ν_L, Q_L), the template's nuisances
        integrated as in a cell (T1.13's marginal, ``lsp_marginal``). Needs ``lsp_model``."""
        if self.model is not MODEL_LSP:
            raise ValueError("at_lsp needs an LSP-enabled evaluator (lsp_model=True)")
        lsp = np.atleast_2d(np.asarray(lsp, float))
        nu_c = 10 ** float(x)
        c = nu_c / 10 ** float(u) / large_separation(nu_c)
        ns, nq, J = self.s.size, self.q.size, lsp.shape[0]
        base = np.stack(np.broadcast_arrays(nu_c, (nu_c / self.q)[None, :], self.s[:, None], c), axis=-1)  # (ns, nq, 4)
        theta = np.concatenate([np.broadcast_to(base[None], (J, ns, nq, 4)),
                                np.broadcast_to(lsp[:, None, None, :], (J, ns, nq, 3))], axis=-1)
        return self._cells(theta)[0]
