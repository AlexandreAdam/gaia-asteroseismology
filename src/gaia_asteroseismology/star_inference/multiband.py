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

with T = diag(τ²): one single-band GP (tinygp, O(m)) on the transits. For linear nuisance terms
(``marginal_likelihood``) the same reduction gives C⁻¹ on any vector v of rows. With
v̂_j = τ_j² Σ_b r_b w_bj v_bj (the combination applied to v),

    C⁻¹ v = D⁻¹ [ v − R ( v̂ − T (K + T)⁻¹ v̂ ) ],
    log det C = log det D − log det T + log det(K + T),

which follow from Woodbury with RᵀD⁻¹R = T⁻¹. A transit may lack bands; one band with r = 1 is
the ordinary single-band GP. JAX throughout; the transit index is a per-star constant.

**The instrument's correlated noise** (2026-12-10; PLAN T1.35 (2) (e): one noise model, v5, in the stage). With
``noise_kernel`` (``instrument_kernel.noise_kernel``: v5's weeks, drift, early and large-error terms) and ``inputs``
(``instrument_kernel.EpochInputs`` at the transits), the transits' GP is

    log N(ŷ; 0, K + C_corr + T),

the signal's kernel on the inputs' times (``instrument_kernel.OnTime``) plus the noise's, still one quasiseparable
kernel, so the cost stays O(m). This is exact for the G band alone (one row a transit, r = 1, the white part of v5 in
D): v5 was fitted on G, and a correlated term shared by BP and RP rows would not scale as r_b. The callers that build
the inputs (``star_likelihood.StarData``, ``batched_evidence``, ``amortized.exact``) refuse other bands.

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
``noise_kernel``    C_corr      the instrument's correlated noise at the transits (v5; None: none)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B4, "Three bands, one signal".
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .marginal_likelihood import LOG_2PI, GPSolver

PAD_VARIANCE = 1e20
"""Variance of a padded transit in the reduced problem: it decouples it from the real ones to ~1e-25."""


def transit_index(t) -> tuple[np.ndarray, np.ndarray]:
    """Distinct times (sorted) and the transit index of each row; a per-star constant (numpy)."""
    times, inverse = np.unique(np.asarray(t, float), return_inverse=True)
    return times, inverse


class MultibandSolver:
    """C = R K Rᵀ + D for rows (t, band, σ) and band ratios r; a ``Solver`` (JAX).

    ``t`` and ``band`` are per-star constants; ``sigma`` may be traced (the noise model varies it).
    ``times`` and ``transit`` (from ``transit_index``) can be passed to skip recomputing them.

    Padded arrays (one compiled function for many stars, design M5d D5): ``row_mask`` marks the real rows,
    whose padded companions have infinite ``sigma`` (weight 0); ``transit_mask`` the real transits, the padded
    ones (no rows, times after the last real one) get the variance ``PAD_VARIANCE`` in the reduced problem,
    and their log det is subtracted, so the result equals the unpadded one."""

    def __init__(self, kernel, t, band, sigma, ratio=(1.0, 1.0, 1.0), transit=None, times=None,
                 row_mask=None, transit_mask=None, noise_kernel=None, inputs=None):
        if transit is None or times is None:
            times, transit = transit_index(t)
        coords = times
        if noise_kernel is not None:                   # v5's correlated terms beside the signal (module docstring)
            from .instrument_kernel import OnTime
            if inputs is None:
                raise ValueError("the instrument's correlated noise needs its inputs at the transits")
            kernel = noise_kernel if kernel is None else OnTime(kernel) + noise_kernel
            coords = inputs
        self.times = jnp.asarray(times, float)
        self.transit = jnp.asarray(transit, jnp.int32)
        self.m = int(np.shape(times)[0])
        self.n = int(np.shape(transit)[0])
        self.r = jnp.asarray(ratio, float)[jnp.asarray(band, jnp.int32)]
        var = jnp.broadcast_to(jnp.asarray(sigma, float) ** 2, (self.n,))
        self.w = 1.0 / var
        tau2 = 1.0 / self._sum(self.r**2 * self.w)
        if transit_mask is None:
            self.tau2 = tau2
            self._gp = GPSolver(kernel, coords, self.tau2)
            self.log_det = jnp.sum(jnp.log(var)) - jnp.sum(jnp.log(self.tau2)) + self._gp.log_det
        else:
            self.tau2 = jnp.where(transit_mask, tau2, PAD_VARIANCE)
            self._gp = GPSolver(kernel, coords, self.tau2)
            n_pad = self.m - jnp.sum(transit_mask)
            self.log_det = (jnp.sum(jnp.where(row_mask, jnp.log(var), 0.0))
                            - jnp.sum(jnp.where(transit_mask, jnp.log(self.tau2), 0.0))
                            + self._gp.log_det - n_pad * np.log(PAD_VARIANCE))
            self.n_effective = jnp.sum(row_mask)

    def _sum(self, v):
        """Σ over the rows of each transit."""
        return jax.ops.segment_sum(v, self.transit, num_segments=self.m)

    def combine(self, v):
        """v̂_j = τ_j² Σ_b r_b w_bj v_bj, for v of shape (n,) or (n, k)."""
        v = jnp.asarray(v, float)
        shape = (-1,) + (1,) * (v.ndim - 1)
        return self._sum((self.r * self.w).reshape(shape) * v) * self.tau2.reshape(shape)

    def apply_inverse(self, v):
        v = jnp.asarray(v, float)
        shape = (-1,) + (1,) * (v.ndim - 1)
        v_hat = self.combine(v)
        z = v_hat - self.tau2.reshape(shape) * self._gp.apply_inverse(v_hat)
        return self.w.reshape(shape) * (v - self.r.reshape(shape) * z[self.transit])

    def reduced(self, y):
        """(ŷ, τ², Σ Q_j): the single-band problem and the within-transit scatter."""
        y = jnp.asarray(y, float)
        y_hat = self.combine(y)
        chi2_within = jnp.sum(self.w * y**2) - jnp.sum(y_hat**2 / self.tau2)
        return y_hat, self.tau2, chi2_within

    def loglike(self, y):
        """log N(y; 0, C) through the reduction (module docstring)."""
        y_hat, tau2, chi2_within = self.reduced(y)
        ll_reduced = -0.5 * (y_hat @ self._gp.apply_inverse(y_hat) + self._gp.log_det
                             + self.m * LOG_2PI)
        return (ll_reduced - 0.5 * chi2_within - 0.5 * jnp.sum(jnp.log(2 * np.pi / self.w))
                + 0.5 * jnp.sum(jnp.log(2 * np.pi * tau2)))
