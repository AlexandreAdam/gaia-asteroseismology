"""The rank-1 multiband Gaussian process, reduced exactly to one band (design M5, D3).

A star's G, BP and RP rows of one transit share the time t_j. A pulsation is one signal s(t) seen
in each band with a fixed amplitude ratio r_b (r_G = 1), plus independent noise:

    y_bj = r_b s(t_j) + e_bj,   e_bj ~ N(0, σ_bj²),   s ~ GP(0, K),

so the covariance of all rows is C = R K Rᵀ + D, with R mapping transit j to its rows with weights
r_b and D = diag(σ²). Completing the square per transit, with w_bj = 1/σ_bj²,

    Σ_b w_bj (y_bj − r_b s_j)² = (s_j − ŷ_j)² / τ_j² + Q_j,
    τ_j² = 1 / Σ_b r_b² w_bj,   ŷ_j = τ_j² Σ_b r_b w_bj y_bj,   Q_j = Σ_b w_bj y_bj² − ŷ_j² / τ_j²,

so the bands of a transit are sufficient for s(t_j) through (ŷ_j, τ_j), and exactly

    log N(y; 0, C) = log N(ŷ; 0, K + T) − ½ Σ_j Q_j − ½ Σ_bj log(2π σ_bj²) + ½ Σ_j log(2π τ_j²),

with T = diag(τ²): one single-band celerite GP on the transits. For linear nuisance terms
(``marginal_likelihood``) the same reduction gives C⁻¹ on any vector v of rows. With
v̂_j = τ_j² Σ_b r_b w_bj v_bj (the combination applied to v),

    C⁻¹ v = D⁻¹ [ v − R ( v̂ − T (K + T)⁻¹ v̂ ) ],
    log det C = log det D − log det T + log det(K + T),

which follow from Woodbury with RᵀD⁻¹R = T⁻¹. A transit may lack bands; one band with r = 1 is
the ordinary single-band GP.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ratio``           r_b         amplitude of the signal in band b relative to G
``sigma``           σ_bj        error of row (b, j)
``transit``         j           index of the transit of each row
``y_hat``           ŷ_j         band-combined value of transit j
``tau2``            τ_j²        its variance
``chi2_within``     Σ Q_j       scatter of the bands about the combined value
==================  ==========  ===============================================================

Reference: notes/likelihood.tex, section "Three bands, one signal" (M6: LaTeX math reference).
"""
from __future__ import annotations

import numpy as np

from .marginal_likelihood import LOG_2PI, CeleriteSolver


def transit_index(t) -> tuple[np.ndarray, np.ndarray]:
    """Distinct times and the transit index of each row (rows at the same time share a transit)."""
    times, inverse = np.unique(np.asarray(t, float), return_inverse=True)
    return times, inverse


class MultibandSolver:
    """C = R K Rᵀ + D for rows (t, band, σ) and band ratios r; a ``Solver``."""

    def __init__(self, kernel, t, band, sigma, ratio=(1.0, 1.0, 1.0), transit=None):
        t = np.asarray(t, float)
        self.n = t.size
        if transit is None:
            self.times, self.transit = transit_index(t)
        else:
            self.transit = np.asarray(transit, np.int64)
            self.times = np.zeros(self.transit.max() + 1)
            self.times[self.transit] = t
        self.m = self.times.size
        self.r = np.asarray(ratio, float)[np.asarray(band, np.int64)]
        var = np.broadcast_to(np.asarray(sigma, float) ** 2, t.shape)
        self.w = 1.0 / var
        self.tau2 = 1.0 / np.bincount(self.transit, self.r**2 * self.w, minlength=self.m)
        self._gp = CeleriteSolver(kernel, self.times, self.tau2)
        self.log_det = float(np.sum(np.log(var)) - np.sum(np.log(self.tau2)) + self._gp.log_det)

    def combine(self, v) -> np.ndarray:
        """v̂_j = τ_j² Σ_b r_b w_bj v_bj, for v of shape (n,) or (n, k)."""
        v = np.asarray(v, float)
        rw = (self.r * self.w).reshape((-1,) + (1,) * (v.ndim - 1))
        out = np.zeros((self.m,) + v.shape[1:])
        np.add.at(out, self.transit, rw * v)
        return out * self.tau2.reshape((-1,) + (1,) * (v.ndim - 1))

    def apply_inverse(self, v):
        v = np.asarray(v, float)
        shape = (-1,) + (1,) * (v.ndim - 1)
        v_hat = self.combine(v)
        z = v_hat - self.tau2.reshape(shape) * self._gp.apply_inverse(v_hat)
        return self.w.reshape(shape) * (v - self.r.reshape(shape) * z[self.transit])

    def reduced(self, y):
        """(ŷ, τ², Σ Q_j): the single-band problem and the within-transit scatter."""
        y = np.asarray(y, float)
        y_hat = self.combine(y)
        chi2_within = float(np.sum(self.w * y**2) - np.sum(y_hat**2 / self.tau2))
        return y_hat, self.tau2, chi2_within

    def loglike(self, y) -> float:
        """log N(y; 0, C) through the reduction (module docstring)."""
        y_hat, tau2, chi2_within = self.reduced(y)
        ll_reduced = -0.5 * (y_hat @ self._gp.apply_inverse(y_hat) + self._gp.log_det
                             + self.m * LOG_2PI)
        return float(ll_reduced - 0.5 * chi2_within - 0.5 * np.sum(np.log(2 * np.pi / self.w))
                     + 0.5 * np.sum(np.log(2 * np.pi * tau2)))
