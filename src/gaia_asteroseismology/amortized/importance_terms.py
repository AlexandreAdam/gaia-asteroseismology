"""A star's term in the population fit by importance sampling: unbiased by construction, its error known star by star
(T1.15 (c); lab notebook A44, "The methods to compare").

The term is the grid's integral (``star_inference.adaptive_grid.integrate``) without its cells,

    I(Λ) = ∫ L(z) π(z) p_Λ(x, u) dz,      z = (x, u, q, s) = (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s),

with L the grid's own pointwise likelihood (``CellEvaluator.likelihoods``: the amplitude by Laplace under the same
interim prior, flat in ln A over the seismic prior's core, the same outlier treatment), π the nuisances' interim prior (uniform in q over ``q_range`` and in s over
[0, 1], as the grid's nodes) and the box of (x, u) the grid's; so the arms and the grid's reference compute the same
quantity and their difference is the method's error. With K draws z_k from a proposal q,

    Î(Λ) = (1/K) Σ_k w_k p_Λ(x_k, u_k),      w_k = L(z_k) π(z_k) / q(z_k),

is unbiased for every Λ at once (one set of draws serves all the population densities), and log Î is biased by about
−½ of its relative variance, which the draws themselves estimate (``se``: the delta method). Its error is random from
star to star: no systematic bias to bound (A44).

**With the LSP** (T1.13's one model): z gains (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L), π is uniform over the LSP's box too
(``Box.of(..., lsp_box)``, the per-star stage's interim prior), and L is the evaluator's with the LSP (``lsp_model``):
the term the gold sample's LSP references compute by nested sampling (``nested_reference``), here by importance
sampling with production's head (``tasks.production_arms``).

**The proposals**, each a defensive mixture with the box's uniform density (weight ``alpha``), so that no region the
target has weight in is missed by the proposal and the weights stay bounded by 1/alpha times the target over the box:

* ``head_proposal``: a Gaussian kernel mixture on the network's draws in z (one kernel per draw, the draws' covariance
  scaled by Scott's factor and ``inflate``): the head says where the posterior is, the kernels keep its modes and
  correlations, and their tails cover the head's errors;
* ``hybrid_proposal``: a small adaptive grid placed by the head (its seeds) gives the shape in (x, u), each cell drawn
  in proportion to its mass and uniformly within it, times the head's kernels in (q, s) mixed half and half with the
  box of (q, s) (a head wrong in Q or s cannot starve the draws): the grid sees the likelihood the head may misplace,
  and the weights remove the grid's own bias;
* ``guided_proposal``: kernels on draws the network made with the population in its sampler (guided NPE-IS,
  ``population_guidance``), the unguided kernels and the box as defence;
* ``population_proposal``: the head's kernels tilted by a pilot population density p_Λ̂, Gaussian in
  (x, x − u) = (log₁₀ ν_c, log₁₀ Δν) with mean m and covariance S: each kernel N(z; c_k, Σ) times p_Λ̂ is again a
  Gaussian, of covariance Σ' = (Σ⁻¹ + Aᵀ S⁻¹ A)⁻¹ and mean Σ'(Σ⁻¹ c_k + Aᵀ S⁻¹ m), weighted by
  N(A c_k; m, A Σ Aᵀ + S) (A maps z to (x, x − u)), so that the draws fall where the posterior *under the population*
  is rather than under the interim prior. The interim posterior reweighted to a narrow population leaves few effective
  draws (Essick & Farr 2022, arXiv:2204.00461: the precision needed of these sums grows with how far the population is
  from the interim prior); drawing near the population keeps them. Mixed with the untilted kernels (``head_share``: a
  pilot Λ̂ off from Λ still covered) and the box (``alpha``). The terms stay exact for every Λ: the weights use the
  proposal's own density.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``z``               z           (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s), (K, 4); with the LSP also
                                (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L), (K, 7)
``log_w``           log w       the importance weights, L π / q (log), (K,)
``terms``           log Î(Λ)    the star's term for each population density
``se``              —           its standard error [nat], from the draws (delta method)
``ess``             —           the weights' effective sample size (under the interim prior)
``ess_population``  ESS_Λ       the effective sample size of the weights times p_Λ, per density: the one that
                                matters for the population fit (Talbot & Golomb 2023; A51), 1/(se² + 1/K)
``k_hat``           k̂           Pareto-smoothed importance sampling's tail shape (``importance.psis``), of the
                                weights under the interim prior (a population-guided proposal is poor there by design)
``k_hat_population`` k̂_Λ        the same of the weights times p_Λ, per density: the guided proposals' own target
``draws``           —           kept draws: z, log L, log q, log π; any density's term later is
                                log mean exp(log L + log π − log q + log p_Λ(x, u))
``alpha``           α           the uniform component's weight in the proposal
``pop_mean``, ``pop_cov``  m, S  the pilot population density's mean and covariance in (x, x − u)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "The methods to compare"; PLAN T1.15 (c).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.solar_like import large_separation


@dataclass(frozen=True)
class Box:
    """The prior's support in z: bounds of x, u, q, s, (4,), and with the LSP of (log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L) too,
    (7,)."""

    lo: np.ndarray
    hi: np.ndarray
    lsp_edge: object = None        # an ``lsp_marginal.LSPPrior`` whose period edge follows ν_c (``stars.seismic_prior``)

    @classmethod
    def of(cls, x_range, u_range, q_range, lsp_box=None, lsp_edge=None):
        """``lsp_box`` ((3, 2), ``lsp_marginal.LSPPrior.box``): the one model's box, its LSP uniform in z over it (the
        per-star stage's interim prior, as the gold reference's ``nested_terms``). ``lsp_edge``: the LSP prior whose
        period edge follows ν_c (``LSPPrior.cycles`` > 0): z inside only where log₁₀ ν_L ≤ t(x), the LSP's prior
        normalized at each x."""
        lo = [x_range[0], u_range[0], np.log10(q_range[0]), 0.0]
        hi = [x_range[1], u_range[1], np.log10(q_range[1]), 1.0]
        if lsp_box is not None:
            lb = np.asarray(lsp_box, float)
            lo, hi = lo + list(lb[:, 0]), hi + list(lb[:, 1])
        edge = lsp_edge if lsp_edge is not None and getattr(lsp_edge, "cycles", 0) else None
        if edge is not None and lsp_box is None:
            raise ValueError("an LSP edge needs the LSP's box")
        return cls(np.array(lo, float), np.array(hi, float), edge)

    def in_box(self, z) -> np.ndarray:
        """Inside the bounds (the uniform proposal's support), whatever the edge."""
        return np.all((z >= self.lo) & (z <= self.hi), axis=-1)

    def inside(self, z) -> np.ndarray:
        """Inside the prior's support: the bounds, and with an edge log₁₀ ν_L ≤ t(x)."""
        ok = self.in_box(z)
        if self.lsp_edge is not None:
            z = np.asarray(z)
            ok = ok & (z[..., 5] <= self.lsp_edge.top(z[..., 0]))
        return ok

    def log_volume(self) -> float:
        return float(np.sum(np.log(self.hi - self.lo)))

    def log_prior(self, z) -> np.ndarray:
        """log π(z) per unit volume in z divided by p(x, u)'s own unit: uniform in q and s (the grid's nuisance
        priors) and, with the LSP, in its three coordinates; x and u carry the population density, so π has no factor
        for them."""
        flat = -float(np.sum(np.log(self.hi[2:] - self.lo[2:])))
        if self.lsp_edge is None:
            return np.where(self.inside(z), flat, -np.inf)
        z = np.asarray(z)
        inside = self.inside(z)
        ratio = self.lsp_edge.log_volume_ratio(np.where(inside, z[..., 0], self.lo[0]))   # V_box / V(x), the edge's
        return np.where(inside, flat + ratio, -np.inf)


def z_of_theta(nu_c, gamma, s, c) -> np.ndarray:
    """z from the template's (ν_c [d⁻¹], Γ [d⁻¹], s, c), as the grid defines u: n = ν_c / (c Δν_SR(ν_c))."""
    nu_c, gamma, s, c = (np.asarray(v, float) for v in (nu_c, gamma, s, c))
    n = nu_c / (c * large_separation(nu_c))
    return np.stack([np.log10(nu_c), np.log10(n), np.log10(nu_c / gamma), s], axis=-1)


def theta_of_z(z) -> np.ndarray:
    """(ν_c, Γ, s, c) for ``CellEvaluator.likelihoods`` from z, (K, 4); with the LSP's coordinates, z (K, 7), also
    (σ_L, ν_L, Q_L), for an evaluator with ``lsp_model``."""
    z = np.atleast_2d(z)
    nu_c = 10 ** z[:, 0]
    c = nu_c / 10 ** z[:, 1] / large_separation(nu_c)
    theta = np.stack([nu_c, nu_c / 10 ** z[:, 2], z[:, 3], c], axis=-1)
    return np.concatenate([theta, 10 ** z[:, 4:7]], axis=-1) if z.shape[1] == 7 else theta


class Uniform:
    def __init__(self, box: Box):
        self.box = box

    def sample(self, n, rng):
        return self.box.lo + (self.box.hi - self.box.lo) * rng.random((n, self.box.lo.size))

    def log_density(self, z):
        return np.where(self.box.in_box(z), -self.box.log_volume(), -np.inf)


class Kernels:
    """A Gaussian mixture, one kernel of covariance ``cov`` at each centre, equally weighted or by ``log_weights``."""

    def __init__(self, centres, cov, log_weights=None):
        self.centres = np.atleast_2d(np.asarray(centres, float))
        lw = np.zeros(len(self.centres)) if log_weights is None else np.asarray(log_weights, float)
        self.log_weights = lw - np.logaddexp.reduce(lw)
        self.cov = np.atleast_2d(np.asarray(cov, float))
        self.chol = np.linalg.cholesky(self.cov)
        d = self.centres.shape[1]
        self.log_norm = -0.5 * d * np.log(2 * np.pi) - np.sum(np.log(np.diag(self.chol)))

    @classmethod
    def on(cls, draws, inflate: float = 1.5, floor: float = 1e-3):
        """Kernels on ``draws`` (M, d): the draws' covariance times Scott's factor² and ``inflate``², its diagonal
        floored at ``floor``² (a head sure of a parameter still gets kernels of some width)."""
        draws = np.atleast_2d(draws)
        m, d = draws.shape
        cov = np.atleast_2d(np.cov(draws, rowvar=False)) if m > 1 else np.eye(d) * floor**2
        cov = cov + np.eye(d) * floor**2
        return cls(draws, cov * (inflate * m ** (-1.0 / (d + 4))) ** 2)

    def sample(self, n, rng):
        pick = rng.choice(len(self.centres), n, p=np.exp(self.log_weights))
        return self.centres[pick] + rng.standard_normal((n, self.centres.shape[1])) @ self.chol.T

    def log_density(self, z, chunk: int = 4096):
        z = np.atleast_2d(z)
        out = np.empty(len(z))
        inv = np.linalg.inv(self.chol)
        for a in range(0, len(z), chunk):
            d = (z[a:a + chunk, None, :] - self.centres[None, :, :]) @ inv.T
            q = -0.5 * np.sum(d**2, axis=-1)
            out[a:a + chunk] = np.logaddexp.reduce(q + self.log_weights[None, :], axis=1)
        return out + self.log_norm

    def tilted(self, A, mean, cov) -> Kernels:
        """These kernels times a Gaussian N(A z; mean, cov), renormalised: again a Gaussian mixture (module
        docstring, ``population_proposal``)."""
        A, mean, cov = np.atleast_2d(A), np.asarray(mean, float), np.atleast_2d(cov)
        s_inv, c_inv = np.linalg.inv(self.cov), np.linalg.inv(cov)
        new_cov = np.linalg.inv(s_inv + A.T @ c_inv @ A)
        new_cov = 0.5 * (new_cov + new_cov.T)
        centres = (self.centres @ s_inv.T + (A.T @ c_inv @ mean)[None, :]) @ new_cov.T
        marg = A @ self.cov @ A.T + cov
        d = self.centres @ A.T - mean[None, :]
        lw = self.log_weights - 0.5 * np.einsum("ki,ij,kj->k", d, np.linalg.inv(marg), d)
        return Kernels(centres, new_cov, lw)


class Cells:
    """(x, u) drawn from a grid's cells in proportion to their mass, uniformly within each."""

    def __init__(self, x_lo, x_hi, u_lo, u_hi, log_mass):
        self.b = np.stack([np.asarray(v, float) for v in (x_lo, x_hi, u_lo, u_hi)], axis=-1)
        lm = np.asarray(log_mass, float)
        self.log_p = lm - np.logaddexp.reduce(lm)
        self.log_area = np.log((self.b[:, 1] - self.b[:, 0]) * (self.b[:, 3] - self.b[:, 2]))

    def sample(self, n, rng):
        pick = rng.choice(len(self.log_p), n, p=np.exp(self.log_p))
        b = self.b[pick]
        r = rng.random((n, 2))
        return np.stack([b[:, 0] + r[:, 0] * (b[:, 1] - b[:, 0]), b[:, 2] + r[:, 1] * (b[:, 3] - b[:, 2])], axis=-1)

    def log_density(self, xu):
        xu = np.atleast_2d(xu)
        out = np.full(len(xu), -np.inf)
        for i in range(len(self.log_p)):        # cells do not overlap: at most one holds each point
            b = self.b[i]
            m = (xu[:, 0] >= b[0]) & (xu[:, 0] < b[1]) & (xu[:, 1] >= b[2]) & (xu[:, 1] < b[3])
            out[m] = self.log_p[i] - self.log_area[i]
        return out


class Product:
    """Independent parts over consecutive coordinates."""

    def __init__(self, parts, dims):
        self.parts, self.dims = parts, dims

    def sample(self, n, rng):
        return np.concatenate([p.sample(n, rng) for p in self.parts], axis=1)

    def log_density(self, z):
        z = np.atleast_2d(z)
        out, a = np.zeros(len(z)), 0
        for p, d in zip(self.parts, self.dims, strict=True):
            out = out + p.log_density(z[:, a:a + d])
            a += d
        return out


class Mixture:
    def __init__(self, parts, weights):
        self.parts = parts
        self.log_w = np.log(np.asarray(weights, float) / np.sum(weights))

    def sample(self, n, rng):
        counts = rng.multinomial(n, np.exp(self.log_w))
        z = np.concatenate([p.sample(k, rng) for p, k in zip(self.parts, counts, strict=True) if k > 0])
        return z[rng.permutation(len(z))]

    def log_density(self, z):
        return np.logaddexp.reduce(np.stack([lw + p.log_density(z) for p, lw in zip(self.parts, self.log_w,
                                                                                     strict=True)]), axis=0)


def head_proposal(z_head, box: Box, alpha: float = 0.1, inflate: float = 1.5) -> Mixture:
    """The defensive mixture on the network's draws in z (module docstring)."""
    return Mixture([Uniform(box), Kernels.on(z_head, inflate)], [alpha, 1 - alpha])


XD = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]])       # z ↦ (x, x − u) = (log₁₀ ν_c, log₁₀ Δν)


def population_proposal(z_head, box: Box, pop_mean, pop_cov, alpha: float = 0.1, head_share: float = 0.3,
                        inflate: float = 1.5) -> Mixture:
    """The head's kernels tilted by the pilot population density N((x, x − u); m, S), with the untilted kernels and the
    box as defensive parts (module docstring)."""
    head = Kernels.on(z_head, inflate)
    return Mixture([Uniform(box), head, head.tilted(XD, pop_mean, pop_cov)],
                   [alpha, head_share, 1 - alpha - head_share])


def guided_proposal(z_guided, z_head, box: Box, alpha: float = 0.1, head_share: float = 0.3,
                    inflate: float = 1.5) -> Mixture:
    """Guided NPE-IS's proposal (``population_guidance``; lab notebook A52): kernels on the draws the network made with
    the population in its sampler, with the unguided draws' kernels (a pilot off from Λ still covered) and the box as
    defensive parts, as ``population_proposal``'s."""
    return Mixture([Uniform(box), Kernels.on(z_head, inflate), Kernels.on(z_guided, inflate)],
                   [alpha, head_share, 1 - alpha - head_share])


def hybrid_proposal(grid, z_head, box: Box, alpha: float = 0.1, inflate: float = 1.5) -> Mixture:
    """The grid's cells in (x, u) times the head's kernels in the other coordinates ((q, s), and the LSP's three with the
    one model's box), in a defensive mixture (module docstring). A column cell (refined in x only) is drawn uniformly over
    its whole span of u."""
    cells = Cells(grid.x_lo, grid.x_hi, grid.u_lo, grid.u_hi, grid.log_mass)
    qs = Mixture([Uniform(Box(box.lo[2:], box.hi[2:])), Kernels.on(np.atleast_2d(z_head)[:, 2:], inflate)], [0.5, 0.5])
    return Mixture([Uniform(box), Product([cells, qs], [2, len(box.lo) - 2])], [alpha, 1 - alpha])


def head_seeds(z_head, n_seeds: int = 5, separation: float = 0.05) -> np.ndarray:
    """The grid's seeds in x from the head: the x of its densest draws (by their kernels), at least ``separation`` dex
    apart."""
    x = np.atleast_2d(z_head)[:, :1]
    dens = Kernels.on(x, 1.0).log_density(x)
    seeds = []
    for i in np.argsort(dens)[::-1]:
        if all(abs(x[i, 0] - s) >= separation for s in seeds):
            seeds.append(float(x[i, 0]))
        if len(seeds) == n_seeds:
            break
    return np.array(seeds)


@dataclass
class ImportanceTerms:
    terms: np.ndarray
    se: np.ndarray
    ess: float
    k_hat: float
    log_z: float                  # log Î with p_Λ = 1 over (x, u): the star's evidence under the interim priors
    n_evaluations: int
    ess_population: np.ndarray = None   # the effective sample size of the weights times each density (A51)
    draws: dict = None                  # with keep=True: z, log_l, log_q, log_pi, Â, σ_Â per draw (any p_Λ later),
    #                                     and blend_delta (each blend node's offset) with the star's blend mixture
    k_hat_population: np.ndarray = None  # k̂ of the weights times each density (the target a guided proposal aims at)


def estimate(evaluator, proposal, box: Box, k: int, densities, rng, keep: bool = False) -> ImportanceTerms:
    """The star's terms on ``densities`` (callables of x, u returning log p_Λ per unit area) from k draws of
    ``proposal`` with ``evaluator``'s likelihood (module docstring); ``keep``: the draws returned too."""
    z = proposal.sample(k, rng)
    return estimate_from_draws(evaluator, z, proposal.log_density(z), box, densities, keep)


def weight_diagnostics(log_w) -> tuple[float, float]:
    """PSIS's k̂ and the effective sample size (Σ w)² / Σ w² of log weights ``log_w`` (non-finite ones carry no
    weight): k̂ NaN with 10 or fewer finite weights, ESS 0 with none."""
    from .importance import psis
    log_w = np.asarray(log_w, float)
    fin = np.isfinite(log_w)
    if not fin.any():
        return np.nan, 0.0
    w = np.exp(log_w[fin] - np.max(log_w[fin]))
    k_hat = float(psis(log_w[fin])[1]) if fin.sum() > 10 else np.nan
    return k_hat, float(w.sum() ** 2 / np.sum(w**2))


def population_density(m_x: float, m_d: float, s_x: float, s_d: float):
    """A star's population as a density for ``estimate``: log N(x; m_x, s_x) + log N(x − u; m_d, s_d), per unit area
    in (x, u) (the map (x, u) → (x, log₁₀ Δν) = (x, x − u) has unit Jacobian); the density a population-conditioned
    head was given, against which its draws' weights are to be judged (k̂ of w N, not of w)."""
    norm = -np.log(2 * np.pi * s_x * s_d)

    def dens(x, u):
        return norm - 0.5 * (((x - m_x) / s_x) ** 2 + (((x - u) - m_d) / s_d) ** 2)
    return dens


def estimate_from_draws(evaluator, z, log_q, box: Box, densities, keep: bool = False) -> ImportanceTerms:
    """The star's terms from given draws ``z`` (K, 4) and their proposal's log density ``log_q`` in z (a sampler whose
    density is known draw by draw, ``guided_flow``: no proposal object to sample); draws with a non-finite density or
    outside the box carry no weight."""
    z = np.asarray(z, float)
    log_q = np.asarray(log_q, float)
    k = len(z)
    log_pi = box.log_prior(z)
    ok = np.isfinite(log_pi) & np.isfinite(log_q) & np.all(np.isfinite(z), axis=1)
    ll = np.full(k, -np.inf)
    a_hat, a_sd = np.full(k, np.nan), np.full(k, np.nan)
    delta = None
    if ok.any():
        out = evaluator.likelihoods(theta_of_z(z[ok]))
        ll[ok] = out[0]
        if len(out) > 2:                              # the amplitude's Laplace estimate and error (audit A1)
            a_hat[ok], a_sd[ok] = out[1], out[2]
        if len(out) > 3:                              # the star's blend mixture: each node's offset (``grid_evaluator``)
            delta = np.full((k, out[3].shape[1]), np.nan)
            delta[ok] = out[3]
    log_w = np.where(ok, ll + log_pi - log_q, -np.inf)
    terms, se, ess_pop, khat_pop = [], [], [], []
    for dens in densities:
        v = log_w + np.where(ok, dens(z[:, 0], z[:, 1]), -np.inf)
        k_v, ess_v = weight_diagnostics(v)
        khat_pop.append(k_v)
        ess_pop.append(ess_v)
        top = np.max(v)
        e = np.exp(v - top)
        mean = e.mean()
        terms.append(float(top + np.log(mean)))
        se.append(float(np.std(e, ddof=1) / np.sqrt(k) / mean) if mean > 0 else np.inf)
    k_hat, ess = weight_diagnostics(log_w)
    w = np.exp(log_w - np.max(log_w))
    log_z = float(np.max(log_w) + np.log(w.mean()))
    draws = {"z": z, "log_l": ll, "log_q": log_q, "log_pi": log_pi, "a_hat": a_hat, "a_sd": a_sd} if keep else None
    if keep and delta is not None:
        draws["blend_delta"] = delta
    return ImportanceTerms(np.array(terms), np.array(se), ess, k_hat, log_z, int(ok.sum()), np.array(ess_pop), draws,
                           np.array(khat_pop))


class GaussianMixture:
    """Σ_k w_k N(m_k, S_k) in z: draws and log density."""

    def __init__(self, weights, means, covs):
        self.w = np.asarray(weights, float) / np.sum(weights)
        self.m, self.s = np.asarray(means, float), np.asarray(covs, float)
        self._chol = np.linalg.cholesky(self.s)
        self._inv = np.linalg.inv(self.s)
        self._logdet = np.linalg.slogdet(2 * np.pi * self.s)[1]

    def sample(self, n, rng):
        comp = rng.choice(len(self.w), n, p=self.w)
        return self.m[comp] + np.einsum("nij,nj->ni", self._chol[comp], rng.standard_normal((n, self.m.shape[1])))

    def log_density(self, z):
        z = np.atleast_2d(z)
        d = z[:, None, :] - self.m[None]
        lp = -0.5 * np.einsum("nki,kij,nkj->nk", d, self._inv, d) - 0.5 * self._logdet
        return np.logaddexp.reduce(np.log(self.w) + lp, axis=1)


def fit_gaussian_mixture(z, log_w=None, n_components: int = 2, inflate: float = 1.0, min_ess: float = 0.0,
                         iters: int = 100, seed: int = 0) -> GaussianMixture:
    """A Gaussian mixture fitted to weighted draws (EM, k-means++ start), covariances scaled by ``inflate``². With
    ``min_ess``, the weights are first tempered, w^α with the largest α ≤ 1 keeping their effective size at least
    ``min_ess`` of the draws: weights carried by one draw would fit a point (A53, "Seven dimensions")."""
    x = np.asarray(z, float)
    lw = np.zeros(len(x)) if log_w is None else np.asarray(log_w, float)
    ok = np.all(np.isfinite(x), axis=1) & np.isfinite(lw)
    x, lw = x[ok], lw[ok]

    def weights(alpha):
        v = np.exp(alpha * (lw - lw.max()))
        return v / v.sum()
    alpha = 1.0
    if min_ess and 1.0 / np.sum(weights(1.0) ** 2) < min_ess * len(x):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if 1.0 / np.sum(weights(mid) ** 2) >= min_ess * len(x) else (lo, mid)
        alpha = lo
    w = weights(alpha)
    n, d = x.shape
    rng = np.random.default_rng(seed)
    means = [x[rng.choice(n, p=w)]]
    for _ in range(n_components - 1):
        d2 = np.min([np.sum((x - m) ** 2, axis=1) for m in means], axis=0) * w
        means.append(x[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.choice(n, p=w)])
    m = np.array(means)
    cov = np.array([np.cov(x, rowvar=False, aweights=w).reshape(d, d) + 1e-6 * np.eye(d)] * n_components)
    pk = np.full(n_components, 1.0 / n_components)
    for _ in range(iters):
        lp = np.stack([np.log(pk[k]) - 0.5 * np.einsum("ij,jk,ik->i", x - m[k], np.linalg.inv(cov[k]), x - m[k])
                       - 0.5 * np.linalg.slogdet(2 * np.pi * cov[k])[1] for k in range(n_components)], 1)
        resp = np.exp(lp - lp.max(1, keepdims=True))
        resp = resp / resp.sum(1, keepdims=True) * w[:, None]
        nk = resp.sum(0) + 1e-12
        pk = nk / nk.sum()
        m = (resp.T @ x) / nk[:, None]
        cov = np.array([((x - m[k]).T * resp[:, k]) @ (x - m[k]) / nk[k] + 1e-6 * np.eye(d)
                        for k in range(n_components)])
    return GaussianMixture(pk, m, cov * inflate**2)


@dataclass(frozen=True)
class TemperedTerms:
    terms: np.ndarray
    se: np.ndarray
    ess_population: np.ndarray
    log_z: float
    n_evaluations: int
    stages: int
    acceptance: float


def tempered_terms(evaluator, z_seed, log_q_seed, box: Box, densities, pilot, rng, n: int = 1024, rw_moves: int = 20,
                   independent_moves: int = 10, share: float = 0.15, min_ess: float = 0.1, inflate: float = 2.0,
                   target_ess: float = 0.5, max_stages: int = 60) -> TemperedTerms:
    """T, the corrector (A53, "Cheaper correctors", "Seven dimensions"): the star's terms by tempering from a reference
    built on guided draws, for the stars whose draws are flagged.

    From the seed draws ``z_seed`` with their exact log density ``log_q_seed`` (the guided flow's, in z): their weights
    on the pilot target γ = L π p_pilot (``pilot``: one population density, log p(x, u)) are tempered to keep
    ``min_ess`` of them effective and a two-Gaussian mixture is fitted, its covariances widened by ``inflate``; the
    reference ρ (fitted to the in-box seed draws unweighted when fewer than 2d + 2 weights are finite, a box-wide
    Gaussian when none is in the box) adds two defensive shares (``share`` each): the box's uniform, and the main Gaussian made broad along
    u = log₁₀ n (the direction aliases differ in). n fresh draws of ρ are tempered through ρ^{1−β} γ^β (adaptive β,
    the incremental weights' ESS ``target_ess`` n), each stage resampled (systematic) and moved by ``rw_moves``
    random-walk and ``independent_moves`` independence (from ρ) Metropolis–Hastings moves invariant to it; log Ẑ is the
    sum of the stages' log mean incremental weights. Then for each density p_Λ,

        log I(Λ) = log Ẑ + log mean_i p_Λ(x_i, u_i) / p_pilot(x_i, u_i),

    the particles at β = 1 reweighted (unbiased in Ẑ for a fixed schedule; ``se`` from that last mean only, which
    ignores the run's own variance: T's error is not self-reported, A53)."""
    def log_target(z):
        z = np.atleast_2d(z)
        lp = box.log_prior(z)
        ok = np.isfinite(lp) & np.all(np.isfinite(z), axis=1)
        out = np.full(len(z), -np.inf)
        if ok.any():
            out[ok] = evaluator.likelihoods(theta_of_z(z[ok]))[0] + lp[ok] + pilot(z[ok, 0], z[ok, 1])
        return out

    d = box.lo.size
    z_seed = np.asarray(z_seed, float)
    calls = len(z_seed)
    lw_seed = log_target(z_seed) - np.asarray(log_q_seed, float)
    finite, inside = np.isfinite(lw_seed), box.inside(z_seed) & np.all(np.isfinite(z_seed), axis=1)
    if finite.sum() > 2 * d + 2:                        # the seed's weights locate the target
        main = fit_gaussian_mixture(z_seed, lw_seed, n_components=2, inflate=inflate, min_ess=min_ess)
    elif inside.sum() > 2 * d + 2:                      # too few weights: where the seed draws are
        main = fit_gaussian_mixture(z_seed[inside], None, n_components=2, inflate=inflate)
    else:                                               # no seed in the box: the box itself
        main = GaussianMixture([1.0], [0.5 * (box.lo + box.hi)], [np.diag((box.hi - box.lo) ** 2 / 12)])
    k = int(np.argmax(main.w))
    am, ac = main.m[k].copy(), main.s[k].copy()
    am[1] = 0.5 * (box.lo[1] + box.hi[1])
    ac[1, :] = ac[:, 1] = 0.0
    ac[1, 1] = (box.hi[1] - box.lo[1]) ** 2 / 12
    ref = Mixture([main, Uniform(box), GaussianMixture([1.0], [am], [ac])], [1 - 2 * share, share, share])
    x = ref.sample(n, rng)
    lr, lt = ref.log_density(x), log_target(x)
    calls += n
    lw = np.full(n, -np.log(n))
    beta, log_z, stages, acc = 0.0, 0.0, 0, []

    def ess(v):
        v = v - np.logaddexp.reduce(v)
        return 1.0 / np.sum(np.exp(2 * v))

    while True:
        if beta > 0:
            u = (rng.random() + np.arange(n)) / n
            idx = np.clip(np.searchsorted(np.cumsum(np.exp(lw)), u), 0, n - 1)
            x, lr, lt = x[idx], lr[idx], lt[idx]
            lw = np.full(n, -np.log(n))
            for move in range(rw_moves + independent_moves):
                if move < rw_moves:
                    cov = np.cov(x, rowvar=False) + 1e-10 * np.eye(d)
                    xp = x + rng.standard_normal((n, d)) @ np.linalg.cholesky(cov * 2.38**2 / d).T
                    lrp, ltp = ref.log_density(xp), log_target(xp)
                    log_a = beta * (ltp - lt) + (1 - beta) * (lrp - lr)
                else:
                    xp = ref.sample(n, rng)
                    lrp, ltp = ref.log_density(xp), log_target(xp)
                    log_a = beta * (ltp - lt) - beta * (lrp - lr)
                calls += n
                ok = np.isfinite(ltp) & (np.log(rng.random(n)) < np.where(np.isfinite(log_a), log_a, -np.inf))
                x, lr, lt = np.where(ok[:, None], xp, x), np.where(ok, lrp, lr), np.where(ok, ltp, lt)
                acc.append(float(ok.mean()))
        if beta >= 1.0 or stages >= max_stages:
            break
        delta = np.where(np.isfinite(lt), lt - lr, -np.inf)
        if ess(lw + (1 - beta) * delta) >= target_ess * n:
            step = 1.0 - beta
        else:
            lo, hi = 0.0, 1.0 - beta
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ess(lw + mid * delta) >= target_ess * n else (lo, mid)
            step = max(lo, 1e-8)
        inc = step * delta
        log_z += float(np.logaddexp.reduce(lw + inc))
        lw = lw + inc
        lw = lw - np.logaddexp.reduce(lw)
        beta, stages = min(beta + step, 1.0), stages + 1
    lp_pilot = pilot(x[:, 0], x[:, 1])
    terms, se, ess_pop = [], [], []
    for dens in densities:
        v = dens(x[:, 0], x[:, 1]) - lp_pilot
        top = np.max(v)
        e = np.exp(v - top)
        mean = e.mean()
        terms.append(float(log_z + top + np.log(mean)))
        se.append(float(np.std(e, ddof=1) / np.sqrt(n) / mean))
        ess_pop.append(float(e.sum() ** 2 / np.sum(e**2)))
    return TemperedTerms(np.array(terms), np.array(se), np.array(ess_pop), log_z, calls, stages,
                         float(np.mean(acc)) if acc else 0.0)
