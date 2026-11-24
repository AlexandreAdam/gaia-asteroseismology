"""A star's term in the population fit by importance sampling: unbiased by construction, its error known star by star
(T1.15 (c); lab notebook A44, "The methods to compare").

The term is the grid's integral (``star_inference.adaptive_grid.integrate``) without its cells,

    I(Λ) = ∫ L(z) π(z) p_Λ(x, u) dz,      z = (x, u, q, s) = (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s),

with L the grid's own pointwise likelihood (``CellEvaluator.likelihoods``: the amplitude by Laplace under the same
interim prior, the same outlier treatment), π the nuisances' interim prior (uniform in q over ``q_range`` and in s over
[0, 1], as the grid's nodes) and the box of (x, u) the grid's; so the arms and the grid's reference compute the same
quantity and their difference is the method's error. With K draws z_k from a proposal q,

    Î(Λ) = (1/K) Σ_k w_k p_Λ(x_k, u_k),      w_k = L(z_k) π(z_k) / q(z_k),

is unbiased for every Λ at once (one set of draws serves all the population densities), and log Î is biased by about
−½ of its relative variance, which the draws themselves estimate (``se``: the delta method). Its error is random from
star to star: no shared part to bound (A44).

**The proposals**, each a defensive mixture with the box's uniform density (weight ``alpha``), so that no region the
target has weight in is missed by the proposal and the weights stay bounded by 1/alpha times the target over the box:

* ``head_proposal``: a Gaussian kernel mixture on the network's draws in z (one kernel per draw, the draws' covariance
  scaled by Scott's factor and ``inflate``): the head says where the posterior is, the kernels keep its modes and
  correlations, and their tails cover the head's errors;
* ``hybrid_proposal``: a small adaptive grid placed by the head (its seeds) gives the shape in (x, u), each cell drawn
  in proportion to its mass and uniformly within it, times the head's kernels in (q, s) mixed half and half with the
  box of (q, s) (a head wrong in Q or s cannot starve the draws): the grid sees the likelihood the head may misplace,
  and the weights remove the grid's own bias;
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
``z``               z           (log₁₀ ν_c, log₁₀ n, log₁₀ Q, s), (K, 4)
``log_w``           log w       the importance weights, L π / q (log), (K,)
``terms``           log Î(Λ)    the star's term for each population density
``se``              —           its standard error [nat], from the draws (delta method)
``ess``             —           the weights' effective sample size
``k_hat``           k̂           Pareto-smoothed importance sampling's tail shape (``importance.psis``)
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
    """The prior's support in z: (4,) bounds of x, u, q, s."""

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def of(cls, x_range, u_range, q_range):
        return cls(np.array([x_range[0], u_range[0], np.log10(q_range[0]), 0.0]),
                   np.array([x_range[1], u_range[1], np.log10(q_range[1]), 1.0]))

    def inside(self, z) -> np.ndarray:
        return np.all((z >= self.lo) & (z <= self.hi), axis=-1)

    def log_volume(self) -> float:
        return float(np.sum(np.log(self.hi - self.lo)))

    def log_prior(self, z) -> np.ndarray:
        """log π(z) per unit volume in (x, u, q, s) divided by p(x, u)'s own unit: uniform in q and s (the grid's
        nuisance priors); x and u carry the population density, so π has no factor for them."""
        width = (self.hi[2] - self.lo[2]) * (self.hi[3] - self.lo[3])
        return np.where(self.inside(z), -np.log(width), -np.inf)


def z_of_theta(nu_c, gamma, s, c) -> np.ndarray:
    """z from the template's (ν_c [d⁻¹], Γ [d⁻¹], s, c), as the grid defines u: n = ν_c / (c Δν_SR(ν_c))."""
    nu_c, gamma, s, c = (np.asarray(v, float) for v in (nu_c, gamma, s, c))
    n = nu_c / (c * large_separation(nu_c))
    return np.stack([np.log10(nu_c), np.log10(n), np.log10(nu_c / gamma), s], axis=-1)


def theta_of_z(z) -> np.ndarray:
    """(ν_c, Γ, s, c) for ``CellEvaluator.likelihoods`` from z, (K, 4)."""
    z = np.atleast_2d(z)
    nu_c = 10 ** z[:, 0]
    c = nu_c / 10 ** z[:, 1] / large_separation(nu_c)
    return np.stack([nu_c, nu_c / 10 ** z[:, 2], z[:, 3], c], axis=-1)


class Uniform:
    def __init__(self, box: Box):
        self.box = box

    def sample(self, n, rng):
        return self.box.lo + (self.box.hi - self.box.lo) * rng.random((n, self.box.lo.size))

    def log_density(self, z):
        return np.where(self.box.inside(z), -self.box.log_volume(), -np.inf)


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


def hybrid_proposal(grid, z_head, box: Box, alpha: float = 0.1, inflate: float = 1.5) -> Mixture:
    """The grid's cells in (x, u) times the head's kernels in (q, s), in a defensive mixture (module docstring). A
    column cell (refined in x only) is drawn uniformly over its whole span of u."""
    cells = Cells(grid.x_lo, grid.x_hi, grid.u_lo, grid.u_hi, grid.log_mass)
    qs = Mixture([Uniform(Box(box.lo[2:], box.hi[2:])), Kernels.on(np.atleast_2d(z_head)[:, 2:], inflate)], [0.5, 0.5])
    return Mixture([Uniform(box), Product([cells, qs], [2, 2])], [alpha, 1 - alpha])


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


def estimate(evaluator, proposal, box: Box, k: int, densities, rng) -> ImportanceTerms:
    """The star's terms on ``densities`` (callables of x, u returning log p_Λ per unit area) from k draws of
    ``proposal`` with ``evaluator``'s likelihood (module docstring)."""
    from .importance import psis
    z = proposal.sample(k, rng)
    log_pi = box.log_prior(z)
    ok = np.isfinite(log_pi)
    ll = np.full(k, -np.inf)
    if ok.any():
        ll[ok] = evaluator.likelihoods(theta_of_z(z[ok]))[0]
    log_w = np.where(ok, ll + log_pi - proposal.log_density(z), -np.inf)
    terms, se = [], []
    for dens in densities:
        v = log_w + np.where(ok, dens(z[:, 0], z[:, 1]), -np.inf)
        top = np.max(v)
        e = np.exp(v - top)
        mean = e.mean()
        terms.append(float(top + np.log(mean)))
        se.append(float(np.std(e, ddof=1) / np.sqrt(k) / mean) if mean > 0 else np.inf)
    w = np.exp(log_w - np.max(log_w))
    ess = float(w.sum() ** 2 / np.sum(w**2))
    k_hat = float(psis(log_w[np.isfinite(log_w)])[1]) if np.isfinite(log_w).sum() > 10 else np.nan
    log_z = float(np.max(log_w) + np.log(w.mean()))
    return ImportanceTerms(np.array(terms), np.array(se), ess, k_hat, log_z, int(ok.sum()))
