"""Gaussian marginal likelihoods with linear nuisance terms integrated out (design M5, D2).

Every likelihood of M5 has the form

    y ~ N(X β, C),   β ~ N(0, Λ)   ⇒   y ~ N(0, C + X Λ Xᵀ),

with C the covariance of signal plus noise (a Gaussian process, or the multiband reduction of
``multiband``) and X the columns of linear nuisance terms (band offsets, FoV offsets, scan-angle
harmonics, a drift basis). The coefficients β are integrated out exactly with the Woodbury identity
and the matrix determinant lemma,

    (C + XΛXᵀ)⁻¹ = C⁻¹ − C⁻¹X M⁻¹ XᵀC⁻¹,      M = Λ⁻¹ + XᵀC⁻¹X,
    log det(C + XΛXᵀ) = log det C + log det Λ + log det M,

so with b = XᵀC⁻¹y,

    log p(y) = −½ [ yᵀC⁻¹y − bᵀM⁻¹b + log det C + log det Λ + log det M + n log 2π ].

Only C⁻¹ applied to y and to the p columns of X is needed: p + 1 solves with a fast solver. The
posterior of the coefficients is β | y ~ N(M⁻¹b, M⁻¹), and (C + XΛXᵀ)⁻¹y = C⁻¹y − C⁻¹X M⁻¹b is
returned too: with D the noise part of C, the posterior mean of the noise is D (C + XΛXᵀ)⁻¹y, which
the outlier model of ``noise_models`` uses.

A prior that is a scale mixture on some columns (the blends', ``star_likelihood``) needs Λ at a few values Λ_m:
``marginal_nodes`` evaluates them all from the same p + 1 solves, in the form log det(I + S G S) with S = Λ_m^{1/2} and
G = XᵀC⁻¹X, exact where a variance is 0.

A ``Solver`` is anything that applies C⁻¹ and knows log det C; ``GPSolver`` wraps a tinygp Gaussian
process with a quasiseparable kernel (C = LLᵀ in O(n); rows sorted in time), ``DiagonalSolver``
white noise alone, ``multiband.MultibandSolver`` the rank-1 multiband covariance. Everything is JAX
(``jit``, ``vmap``, ``grad``); the prior Λ and the columns X are per-star constants.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``y``               y           data, n rows (mean already removed or modelled by X)
``C``               C           covariance of signal and noise
``X``               X           nuisance columns, shape (n, p)
``prior_var``       Λ           prior covariance of β: a (p,) diagonal or a (p, p) matrix
``M``               M           Λ⁻¹ + XᵀC⁻¹X
``b``               b           XᵀC⁻¹y
``log_det``         log det C   log-determinant of C
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B4, "Linear nuisance terms, marginalised".
"""
from __future__ import annotations

from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from tinygp import GaussianProcess

LOG_2PI = float(np.log(2.0 * np.pi))


@runtime_checkable
class Solver(Protocol):
    """Applies C⁻¹ and knows log det C for one covariance matrix C of size n."""

    n: int
    log_det: float

    def apply_inverse(self, v):
        """C⁻¹ v for v of shape (n,) or (n, k)."""
        ...


class GPSolver:
    """C = K + diag(variance) for a tinygp quasiseparable kernel at times ``t`` (sorted, ascending), or at structured
    inputs (a pytree whose leaves are per-row arrays, sorted by the kernel's ``coord_to_sortable``:
    ``instrument_kernel.EpochInputs``)."""

    def __init__(self, kernel, t, variance):
        if isinstance(t, tuple):
            t = type(t)(*(jnp.asarray(v, float) for v in t))
            self.n = jax.tree_util.tree_leaves(t)[0].shape[0]
        else:
            t = jnp.asarray(t, float)
            self.n = t.shape[0]
        gp = GaussianProcess(kernel, t, diag=jnp.broadcast_to(jnp.asarray(variance, float), (self.n,)))
        self._solver = gp.solver
        # tinygp's normalisation is ½ log det C + ½ n log 2π
        self.log_det = 2.0 * self._solver.normalization() - self.n * LOG_2PI

    def apply_inverse(self, v):
        z = self._solver.solve_triangular(jnp.asarray(v, float))
        return self._solver.solve_triangular(z, transpose=True)


class DiagonalSolver:
    """C = diag(variance): white noise only (the constant class, and tests). Padded rows (``mask`` False)
    have infinite variance and count for nothing."""

    def __init__(self, variance, mask=None):
        self.variance = jnp.asarray(variance, float)
        self.n = self.variance.shape[0]
        logv = jnp.log(self.variance)
        if mask is None:
            self.log_det = jnp.sum(logv)
        else:
            self.log_det = jnp.sum(jnp.where(mask, logv, 0.0))
            self.n_effective = jnp.sum(mask)

    def apply_inverse(self, v):
        v = jnp.asarray(v, float)
        return v / self.variance.reshape((-1,) + (1,) * (v.ndim - 1))


def gaussian_loglike(solver: Solver, y):
    """log N(y; 0, C)."""
    y = jnp.asarray(y, float)
    return -0.5 * (y @ solver.apply_inverse(y) + solver.log_det + solver.n * LOG_2PI)


class Marginal(NamedTuple):
    """log p(y) with the nuisance coefficients integrated out, and their posterior."""

    log_likelihood: jnp.ndarray
    coefficient_mean: jnp.ndarray       # M⁻¹ b
    coefficient_cov: jnp.ndarray        # M⁻¹
    inverse_y: jnp.ndarray              # (C + XΛXᵀ)⁻¹ y
    inverse_diag: jnp.ndarray | None = None   # diag (C + XΛXᵀ)⁻¹, when asked for


def _n_effective(solver):
    """Rows that count: all of them, or the real ones of a padded solver (``n_effective``)."""
    return getattr(solver, "n_effective", solver.n)


def marginal_loglike(solver: Solver, y, X=None, prior_var=None, diagonal: bool = False) -> Marginal:
    """log N(y; 0, C + XΛXᵀ) by Woodbury (module docstring); X None means no nuisance terms.

    ``diagonal=True`` also returns diag (C + XΛXᵀ)⁻¹ (n extra solves), which gives leave-one-out
    residuals: y_j − E[y_j | y₋ⱼ] = [S⁻¹y]_j / [S⁻¹]_jj, with variance 1 / [S⁻¹]_jj.
    """
    y = jnp.asarray(y, float)
    diag_ci = jnp.diag(solver.apply_inverse(jnp.eye(solver.n))) if diagonal else None
    if X is None or np.size(X) == 0:
        ciy = solver.apply_inverse(y)
        ll = -0.5 * (y @ ciy + solver.log_det + _n_effective(solver) * LOG_2PI)
        return Marginal(ll, jnp.zeros(0), jnp.zeros((0, 0)), ciy, diag_ci)
    X = jnp.asarray(X, float).reshape(solver.n, -1)
    p = X.shape[1]
    lam_inv, logdet_lam = _inverse_and_logdet(prior_var, p)
    cy = solver.apply_inverse(jnp.concatenate([y[:, None], X], axis=1))
    ciy, cix = cy[:, 0], cy[:, 1:]
    b = X.T @ ciy
    M = lam_inv + X.T @ cix
    L = jnp.linalg.cholesky(M)
    alpha = jnp.linalg.solve(L, b)
    logdet_M = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    ll = -0.5 * (y @ ciy - alpha @ alpha + solver.log_det + logdet_lam + logdet_M
                 + _n_effective(solver) * LOG_2PI)
    M_inv = jnp.linalg.inv(M)
    beta = M_inv @ b
    if diagonal:
        diag_ci = diag_ci - jnp.einsum("ij,jk,ik->i", cix, M_inv, cix)
    return Marginal(ll, beta, M_inv, ciy - cix @ beta, diag_ci)


def marginal_nodes(solver: Solver, y, X, node_var, diagonal: bool = False) -> Marginal:
    """``marginal_loglike`` at each of M diagonal priors Λ_m (``node_var``, (M, p)) on the same columns, sharing the
    p + 1 solves: the blend columns' scale mixture (``star_likelihood``; model book B4). With S = Λ_m^{1/2},

        log det Λ_m + log det M_m = log det(I + S XᵀC⁻¹X S),   bᵀM_m⁻¹b = (Sb)ᵀ(I + S XᵀC⁻¹X S)⁻¹(Sb),

    which holds where a variance is 0 (that column then drops out exactly), so a node "no blend" needs no special
    case. Each node costs one p × p Cholesky. Returns a ``Marginal`` whose fields carry a leading axis of M."""
    y = jnp.asarray(y, float)
    X = jnp.asarray(X, float).reshape(solver.n, -1)
    lam = jnp.asarray(node_var, float)
    diag_ci = jnp.diag(solver.apply_inverse(jnp.eye(solver.n))) if diagonal else None
    cy = solver.apply_inverse(jnp.concatenate([y[:, None], X], axis=1))
    ciy, cix = cy[:, 0], cy[:, 1:]
    b = X.T @ ciy
    G = X.T @ cix
    eye = jnp.eye(X.shape[1])
    base = y @ ciy + solver.log_det + _n_effective(solver) * LOG_2PI

    def one(lam_m):
        sq = jnp.sqrt(lam_m)
        A = eye + sq[:, None] * G * sq[None, :]
        L = jnp.linalg.cholesky(A)
        alpha = jax.scipy.linalg.solve_triangular(L, sq * b, lower=True)
        ll = -0.5 * (base - alpha @ alpha + 2.0 * jnp.sum(jnp.log(jnp.diag(L))))
        A_inv = jax.scipy.linalg.cho_solve((L, True), eye)
        cov = sq[:, None] * A_inv * sq[None, :]                         # M_m⁻¹, the coefficients' posterior
        beta = cov @ b
        d = None if diag_ci is None else diag_ci - jnp.einsum("ij,jk,ik->i", cix, cov, cix)
        return ll, beta, cov, ciy - cix @ beta, d

    ll, beta, cov, iy, d = jax.vmap(one)(lam)
    return Marginal(ll, beta, cov, iy, d)


def _inverse_and_logdet(prior_var, p: int):
    """Λ⁻¹ and log det Λ; Λ is a per-star constant, checked here (numpy), or a traced diagonal (batched stars)."""
    if isinstance(prior_var, jax.core.Tracer):
        lam = jnp.broadcast_to(prior_var, (p,))
        return jnp.diag(1.0 / lam), jnp.sum(jnp.log(lam))
    lam = np.asarray(prior_var, float)
    if lam.ndim == 0:
        lam = np.full(p, float(lam))
    if lam.ndim == 1:
        if lam.shape != (p,) or np.any(lam <= 0):
            raise ValueError(f"prior_var must be {p} positive variances")
        return jnp.diag(1.0 / lam), float(np.sum(np.log(lam)))
    if lam.shape != (p, p):
        raise ValueError(f"prior_var must have shape ({p},) or ({p}, {p})")
    L = np.linalg.cholesky(lam)
    return jnp.asarray(np.linalg.inv(lam)), float(2.0 * np.sum(np.log(np.diag(L))))
