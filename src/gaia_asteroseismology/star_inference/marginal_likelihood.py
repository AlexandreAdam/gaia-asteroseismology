"""Gaussian marginal likelihoods with linear nuisance terms integrated out (design M5, D2).

Every likelihood of M5 has the form

    y ~ N(X β, C),   β ~ N(0, Λ)   ⇒   y ~ N(0, C + X Λ Xᵀ),

with C the covariance of signal plus noise (a celerite GP, or the multiband reduction of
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

A ``Solver`` is anything that applies C⁻¹ and knows log det C; ``CeleriteSolver`` wraps a celerite2
GP (rows in any order), ``DiagonalSolver`` white noise alone, ``multiband.MultibandSolver`` the rank-1
multiband covariance.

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

Reference: notes/likelihood.tex, section "Linear nuisance terms" (M6: LaTeX math reference).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import celerite2
import numpy as np

LOG_2PI = float(np.log(2.0 * np.pi))


@runtime_checkable
class Solver(Protocol):
    """Applies C⁻¹ and knows log det C for one covariance matrix C of size n."""

    n: int
    log_det: float

    def apply_inverse(self, v: np.ndarray) -> np.ndarray:
        """C⁻¹ v for v of shape (n,) or (n, k)."""
        ...


class CeleriteSolver:
    """C = K + diag(σ²) for a celerite2 kernel, with rows in any order."""

    def __init__(self, kernel, t, variance):
        t = np.asarray(t, float)
        self.n = t.size
        self._order = np.argsort(t, kind="stable")
        self._gp = celerite2.GaussianProcess(kernel)
        self._gp.compute(t[self._order], diag=np.broadcast_to(variance, t.shape)[self._order],
                         quiet=True)
        # log N(0; 0, C) = −½ (log det C + n log 2π), through the public API
        self.log_det = float(-2.0 * self._gp.log_likelihood(np.zeros(self.n)) - self.n * LOG_2PI)

    def apply_inverse(self, v):
        v = np.asarray(v, float)
        out = np.empty_like(v)
        out[self._order] = self._gp.apply_inverse(v[self._order])
        return out


class DiagonalSolver:
    """C = diag(variance): white noise only (the constant class, and tests)."""

    def __init__(self, variance):
        self.variance = np.asarray(variance, float)
        self.n = self.variance.size
        self.log_det = float(np.sum(np.log(self.variance)))

    def apply_inverse(self, v):
        v = np.asarray(v, float)
        return v / self.variance.reshape((-1,) + (1,) * (v.ndim - 1))


def gaussian_loglike(solver: Solver, y) -> float:
    """log N(y; 0, C)."""
    y = np.asarray(y, float)
    return float(-0.5 * (y @ solver.apply_inverse(y) + solver.log_det + solver.n * LOG_2PI))


@dataclass(frozen=True)
class Marginal:
    """log p(y) with the nuisance coefficients integrated out, and their posterior."""

    log_likelihood: float
    coefficient_mean: np.ndarray       # M⁻¹ b
    coefficient_cov: np.ndarray        # M⁻¹
    inverse_y: np.ndarray              # (C + XΛXᵀ)⁻¹ y
    inverse_diag: np.ndarray | None = None   # diag (C + XΛXᵀ)⁻¹, when asked for


def marginal_loglike(solver: Solver, y, X=None, prior_var=None, diagonal: bool = False) -> Marginal:
    """log N(y; 0, C + XΛXᵀ) by Woodbury (module docstring); X None means no nuisance terms.

    ``diagonal=True`` also returns diag (C + XΛXᵀ)⁻¹ (n extra solves), which gives leave-one-out
    residuals: y_j − E[y_j | y₋ⱼ] = [S⁻¹y]_j / [S⁻¹]_jj, with variance 1 / [S⁻¹]_jj.
    """
    y = np.asarray(y, float)
    diag_ci = np.diag(solver.apply_inverse(np.eye(solver.n))).copy() if diagonal else None
    if X is None or np.size(X) == 0:
        ciy = solver.apply_inverse(y)
        ll = -0.5 * (y @ ciy + solver.log_det + solver.n * LOG_2PI)
        return Marginal(float(ll), np.zeros(0), np.zeros((0, 0)), ciy, diag_ci)
    X = np.asarray(X, float).reshape(solver.n, -1)
    p = X.shape[1]
    lam = np.asarray(prior_var, float)
    lam_inv, logdet_lam = _inverse_and_logdet(lam, p)
    cy = solver.apply_inverse(np.column_stack([y, X]))
    ciy, cix = cy[:, 0], cy[:, 1:]
    b = X.T @ ciy
    M = lam_inv + X.T @ cix
    L = np.linalg.cholesky(M)
    alpha = np.linalg.solve(L, b)
    logdet_M = 2.0 * np.sum(np.log(np.diag(L)))
    ll = -0.5 * (y @ ciy - alpha @ alpha + solver.log_det + logdet_lam + logdet_M
                 + solver.n * LOG_2PI)
    M_inv = np.linalg.inv(M)
    beta = M_inv @ b
    if diagonal:
        diag_ci = diag_ci - np.einsum("ij,jk,ik->i", cix, M_inv, cix)
    return Marginal(float(ll), beta, M_inv, ciy - cix @ beta, diag_ci)


def _inverse_and_logdet(lam: np.ndarray, p: int):
    if lam.ndim == 0:
        lam = np.full(p, float(lam))
    if lam.ndim == 1:
        if lam.shape != (p,) or np.any(lam <= 0):
            raise ValueError(f"prior_var must be {p} positive variances")
        return np.diag(1.0 / lam), float(np.sum(np.log(lam)))
    if lam.shape != (p, p):
        raise ValueError(f"prior_var must have shape ({p},) or ({p}, {p})")
    L = np.linalg.cholesky(lam)
    return np.linalg.inv(lam), float(2.0 * np.sum(np.log(np.diag(L))))
