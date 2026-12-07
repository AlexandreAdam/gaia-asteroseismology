"""The instrument as seen by one star's likelihood: terms shared by every star (design M5, D2, D5).

The generative model separates what belongs to a star (its signal, its blend, its own extra noise:
``object_nuisance``, ``noise_models``) from what belongs to the instrument and is the same for every
star observed at the same time. The instrument terms are population nodes, fitted from all stars at
once (M5b); in a single star's likelihood they are fixed **inputs**, collected here:

* **jitter** j(Ω, G): the instrument adds white noise, beyond the reported errors σ_j, that depends on
  where the star is (scanning-law coverage, crowding) and how bright it is (calibration quality),

      v_j = s σ_j² + j(Ω, G)²,

  with j a constant or a map (``jitter_map``, a callable of the star's direction û and G), and s the reported
  errors' scale (``error_scale``, 1 by default). On the quiet stars a scale is nearly degenerate with a j free in G,
  and j absorbs it (lab notebook A46, "No error scale"); on T1's giants their own pairs of epochs separate the two by
  the spread of the reported errors within a bin, and the scale is 0.5–3 by colour (study 124, the calibrated error
  table: ``InstrumentFit.with_error_model``). With a noise curve (``error_curve``: knots of log σ and log v), the
  variance is the curve's instead, v_j = v(σ_j) + j², log-linear between the knots and along the end segments beyond
  (the giants' calibrated noise curve, study 124: the real noise is near proportional to σ, by 1.4–3.7 with colour,
  steeper in the tail; ``InstrumentFit.with_noise_curves``). The curve is a sky average; the quiet stars' sky term
  rides on it as a shift of the variance, v_j = max(v(σ_j) + Δ, v(σ_j)/10), Δ = j_q(Ω)² − ⟨j_q²⟩ (``curve_shift``:
  the quiet stars' jitter at the star's place, less its pair-weighted mean over the curve's bin, so the bin's mean is
  the curve's; ``InstrumentFit.instrument_for``);

* **outlier process**: a fraction ε of transits are wrong, with a width o_j = max(k σ_j, o_min);
  ε is raised to ε_bad for rows inside **shared bad epochs** [t₀, t₁] (a calibration problem that
  hits every star observed then). An outlier row is drawn about the signal from a Gaussian of variance
  v_j + o_j² (ν = ∞, the default) or from a Student-t of ν degrees of freedom and that scale,

      p_out(r) = t_ν(r; 0, v_j + o_j²),

  heavy-tailed for small ν: a row far out (a transit that caught a much brighter neighbour, tens of times the
  star's flux) costs log-likelihood growing as log r, not r², and does not drag the signal model;
* **calibration drift** d_b(t): one curve per band, subtracted from the rows,

      y_bj ← y_bj − d_b(t_j).

Until M5b estimates them, the defaults are neutral: j = 0, no outliers, no drift, no bad
epochs. **The likelihood's outlier component** is fixed here once (``OUTLIER_SCALE``, ``OUTLIER_FLOOR``,
``OUTLIER_DOF``: a Cauchy of width max(10 σ_j, 0.1), lab notebook A37), and every per-star likelihood starts from
``likelihood_instrument`` (design/single_source_of_truth.md, R3). The fits that measure ε, on the quiet stars
(``instrument_fit.fit_instrument``) and on the giants' pairs (``short_lag_jitter``), use the same component
(``log_outlier``), so that ε means one thing wherever it is fitted or applied (decision 1, 2026-12-05); the network's
input mixture (``amortized.input_mixture``, frozen with the trained networks) is separate on purpose. A per-star *excess* noise, beyond the instrument's, is a separate, provisional object-level
term (``noise_models.StarNoise``, off by default; whether it is needed is the subject of a
miscalibration study).

Symbols
-------
=========================  ==========  =========================================================
code                       math        meaning
=========================  ==========  =========================================================
``jitter``                 j           instrument jitter where no map is given [relative flux]
``jitter_map``             j(Ω, G)     callable (û, G) → jitter, or None
``error_scale``            s           the reported errors' variance scale (the giants' calibration; 1 by default)
``error_curve``            v(σ)        the noise curve: (log σ knots, log v knots), or None
``curve_shift``            Δ           the sky term's shift of the curve's variance [relative flux²]
``outlier_rate``           ε           fraction of outlier transits
``outlier_scale``          k           outlier width in units of the reported error
``outlier_floor``          o_min       smallest outlier width [relative flux]
``outlier_dof``            ν           the outlier component's degrees of freedom (∞: Gaussian)
``bad_epochs``             [t₀, t₁]    windows of shared bad epochs [d], shape (n, 2)
``bad_epoch_outlier_rate`` ε_bad       outlier prior of a row inside a bad epoch
``drift``                  d_b(t)      calibration drift per band [relative flux]
``OUTLIER_SCALE``          k           the likelihood's outlier width per reported error (10)
``OUTLIER_FLOOR``          o_min       the likelihood's smallest outlier width (0.1) [relative flux]
``OUTLIER_DOF``            ν           the likelihood's outlier degrees of freedom (1: a Cauchy)
=========================  ==========  =========================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTLIER_SCALE, OUTLIER_FLOOR, OUTLIER_DOF = 10.0, 0.1, 1.0      # the likelihood's outlier component (A37)


@dataclass(frozen=True)
class InstrumentModel:
    """Instrument-level terms shared by all stars, as inputs to one star's likelihood."""

    jitter: float = 0.0
    jitter_map: object = None
    error_scale: float = 1.0
    error_curve: object = None
    curve_shift: float = 0.0
    outlier_rate: float = 0.0
    outlier_scale: float = 10.0
    outlier_floor: float = 0.0
    outlier_dof: float = float("inf")
    drift: object = None
    bad_epochs: object = None
    bad_epoch_outlier_rate: float = 0.5

    def __post_init__(self):
        if not 0 <= self.outlier_rate < 1 or self.outlier_scale <= 0:
            raise ValueError("need 0 ≤ outlier_rate < 1, outlier_scale > 0")
        if self.jitter < 0:
            raise ValueError("need jitter ≥ 0")
        if not self.error_scale > 0:
            raise ValueError("need error_scale > 0")
        if not self.outlier_dof > 0:
            raise ValueError("need outlier_dof > 0 (inf for a Gaussian outlier component)")
        if not 0 <= self.bad_epoch_outlier_rate < 1:
            raise ValueError("need 0 ≤ bad_epoch_outlier_rate < 1")
        if self.bad_epochs is not None:
            windows = np.atleast_2d(np.asarray(self.bad_epochs, float))
            if windows.shape[1] != 2 or np.any(windows[:, 1] < windows[:, 0]):
                raise ValueError("bad_epochs must be (n, 2) windows [t0, t1] with t0 ≤ t1")
            object.__setattr__(self, "bad_epochs", windows)

    @property
    def needs_star(self) -> bool:
        """True if the jitter map needs the star's direction and magnitude."""
        return self.jitter_map is not None

    def jitter_at(self, position=None, G=None) -> float:
        """j for a star at direction û (``position``) and magnitude G."""
        if self.jitter_map is None:
            return float(self.jitter)
        if position is None:
            raise ValueError("the jitter map needs the star's direction (and magnitude)")
        try:
            return float(self.jitter_map(position, G))
        except TypeError:
            return float(self.jitter_map(position))

    def noise_variance(self, sigma, band, position=None, G=None) -> np.ndarray:
        """s σ_j² + j(Ω, G)², or the noise curve's v(σ_j) + j(Ω, G)² where one is given: the instrument's noise of
        every row of one star (``band`` kept for the callers' signature; the jitter is the same in every band until BP
        and RP are fitted)."""
        sigma = np.asarray(sigma, float)
        if self.error_curve is not None:                # the giants' noise curve: the variance as a function of σ
            v = error_curve_variance(self.error_curve, sigma)
            return np.maximum(v + self.curve_shift, 0.1 * v) + self.jitter_at(position, G) ** 2
        return self.error_scale * sigma ** 2 + self.jitter_at(position, G) ** 2

    @property
    def needs_time(self) -> bool:
        """True if the drift or the bad epochs need the rows' times."""
        return self.drift is not None or self.bad_epochs is not None

    def correct(self, t, band, y) -> np.ndarray:
        """y − d_b(t): the rows with the shared drift removed."""
        y = np.asarray(y, float)
        if self.drift is None:
            return y
        d = self.drift.evaluate(t, band) if hasattr(self.drift, "evaluate") else self.drift(t, band)
        return y - np.asarray(d, float)

    def outlier_variance(self, sigma) -> np.ndarray:
        """o_j² = max(k σ_j, o_min)²."""
        return outlier_variance(sigma, self.outlier_scale, self.outlier_floor)

    def outlier_dofs(self, n: int) -> np.ndarray:
        """ν per row (the same for every row)."""
        return np.full(n, float(self.outlier_dof))

    def outlier_rates(self, n: int, t=None) -> np.ndarray:
        """ε per row: ε, or ε_bad inside a shared bad epoch."""
        rate = np.full(n, float(self.outlier_rate))
        if self.bad_epochs is not None:
            if t is None:
                raise ValueError("bad epochs need the rows' times")
            t = np.asarray(t, float)
            inside = np.any((t[:, None] >= self.bad_epochs[None, :, 0])
                            & (t[:, None] <= self.bad_epochs[None, :, 1]), axis=1)
            rate[inside] = self.bad_epoch_outlier_rate
        return rate


def likelihood_instrument(outlier_rate: float = 0.0, outlier_floor: float = OUTLIER_FLOOR) -> InstrumentModel:
    """The per-star likelihood's instrument before a star's own terms (module docstring): the outlier component a
    Cauchy of width max(10 σ, o_min), ε ``outlier_rate``."""
    return InstrumentModel(outlier_rate=outlier_rate, outlier_scale=OUTLIER_SCALE, outlier_floor=outlier_floor,
                           outlier_dof=OUTLIER_DOF)


def outlier_variance(sigma, outlier_scale: float, outlier_floor: float) -> np.ndarray:
    """o² = max(k σ, o_min)²: an outlier row's extra variance."""
    return np.maximum(outlier_scale * np.asarray(sigma, float), outlier_floor) ** 2


def log_outlier(x, var, nu) -> np.ndarray:
    """log t_ν(x; 0, var), the outlier component's density at residual x with scale² ``var`` (a Gaussian where ν = ∞):
    the one form the fits on the quiet stars and on the giants' pairs use, the per-star likelihood's in numpy
    (``star_likelihood._log_outlier``, JAX, checked against it)."""
    from scipy.special import gammaln
    x, var = np.asarray(x, float), np.asarray(var, float)
    nu = np.broadcast_to(np.asarray(nu, float), np.broadcast_shapes(x.shape, var.shape, np.shape(nu)))
    finite = np.isfinite(nu)
    n = np.where(finite, nu, 1.0)
    student = (gammaln(0.5 * (n + 1)) - gammaln(0.5 * n) - 0.5 * np.log(n * np.pi * var)
               - 0.5 * (n + 1) * np.log1p(x * x / (n * var)))
    gauss = -0.5 * (np.log(2 * np.pi) + np.log(var) + x * x / var)
    return np.where(finite, student, gauss)


def outlier_weight(x, var, nu) -> np.ndarray:
    """κ = (ν + 1)/(ν + x²/var), an outlier row's EM precision factor (1 where ν = ∞)."""
    x, var = np.asarray(x, float), np.asarray(var, float)
    nu = np.asarray(nu, float)
    finite = np.isfinite(nu)
    n = np.where(finite, nu, 1.0)
    return np.where(finite, (n + 1) / (n + x * x / var), 1.0)


def error_curve_variance(curve, sigma) -> np.ndarray:
    """v(σ) from a noise curve's knots (log σ, log v): log-linear between them, along the end segments beyond (module
    docstring)."""
    xk, yk = (np.asarray(a, float) for a in curve)
    ls = np.log(np.maximum(np.asarray(sigma, float), 1e-12))
    y = np.interp(ls, xk, yk)
    lo, hi = ls < xk[0], ls > xk[-1]
    y = np.where(lo, yk[0] + (ls - xk[0]) * (yk[1] - yk[0]) / (xk[1] - xk[0]), y)
    y = np.where(hi, yk[-1] + (ls - xk[-1]) * (yk[-1] - yk[-2]) / (xk[-1] - xk[-2]), y)
    return np.exp(y)
