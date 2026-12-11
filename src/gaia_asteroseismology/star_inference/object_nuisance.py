"""Object-level nuisance: linear columns that belong to one star alone (design M5, D2; DP3).

The generative model separates the **object** (this star: its reference flux, a blend in its window,
a residual offset between its two fields of view) from the **instrument** (terms shared by every
star, fitted from all of them in M5b: ``instrument_model``). Object terms are free per star: linear
columns X with a prior β ~ N(0, Λ), integrated out by ``marginal_likelihood``. Every variability class
carries the same columns, so their evidences compare like with like (DP9).

A per-star drift basis (``drift_basis``) is kept only as an optional diagnostic, off by default: the
drift is an instrument term, one curve shared by all stars, and one star cannot tell a fast drift from
its own red noise (study 11).

Columns, evaluated at the rows (t_j, band b_j, field of view f_j, scan angle ψ_j):

* **band offsets**: 1[b_j = b] for each band present. The reference flux of each band is
  uncertain, so every class carries a free offset per band, with a broad prior. This replaces any
  centring of the data, which outliers can bias.
* **scan-angle harmonics of a blend** (S2): for k = 1 … K, each field of view f and band b,

      1[f_j = f, b_j = b] cos 2kψ_j,   1[f_j = f, b_j = b] sin 2kψ_j,

  since a_k cos 2k(ψ − θ) = A cos 2kψ + B sin 2kψ is linear in (A, B). These columns are in every
  class for every star (design M5, Q4, decided after study 10). The prior scale is broad by default
  and widened by Gaia's image diagnostics (``blend_prior_scale``):

      τ_n = max(τ₀, κ · A_IPD,n),

  with A_IPD the DR3 ``ipd_gof_harmonic_amplitude``; τ₀ and κ are population hyperparameters (M5b).
* **field-of-view offsets** (S1): 1[f_j = 2, b_j = b] for each band, a constant difference between
  the two telescopes, with a prior of a few mmag.
* **the fainter AF window's offset** (2026-12-10, PLAN T1.35 (2)): 1[w_j fainter, b_j = b] for each band whose rows
  are read in both AF window classes. Below G ≈ 13 a transit read in DR4's fainter AF window class (``transit_acq_flags``
  bit 4, ``Epochs.window``) reads 1.0–1.7 ppt fainter; the class switches from transit to transit near G 13, so a
  star's light curve steps between two levels. An instrument effect whose size varies from star to star, so a column
  per star with a broad prior (``WINDOW_SCALE``, 10 ppt: flat against the step), as the quiet stars' fit integrates
  it flat (``noise_star_fit`` v2). Rows of unknown window (−1) are in neither class.
* **saturation's offset** (2026-12-11, PLAN T1.35 (2) (e′); with the one noise model only): f_j 1[b_j = b], where
  a transit with some AF CCDs corrected for saturation (G ≈ 10.8–12) reads high by up to a few ppt. Its share is not
  in the epoch table; the error ratio stands in for it,

      r_j = q_j / med q,   q_j = σ_j/(1 + y_j),   f_j = max(0, 1 − (r₀/r_j)²),   r₀ = 1.465,

  and the rows of r_j > 3 (``MAX_RATIO``) are dropped first (``saturation_rows``), as the quiet stars' per-star fit v3
  has it (``noise_star_fit``). Its amplitude differs between stars, so a column per star with a broad prior
  (``SATURATION_SCALE``, 10 ppt), as the fit integrates it flat.
* **drift basis** (diagnostic only, off by default; the drift is an instrument-level input): a cosine
  series over the star's baseline, per band,

      cos(π m x_j),  x_j = (t_j − t_min)/(t_max − t_min),  m = 1 … M,

  which represents any smooth curve with timescales down to about T/M; its coefficients have a prior
  of the drift's rms (split over the M terms). With M = 8 a 600-day drift is captured to ~30 %
  residual rms, a 200–300-day one only to ~60–70 %: a fast drift has as many independent stretches
  as a star has room for parameters, and per star it cannot be told from red-noise variability. Fast
  drifts are the population node's job (d_b(t), learned from all stars, M5b).

**A test of scan-angle dependence** (``scan_dependence``; 2026-12-10, is the quiet stars' noisier group blended?):
under a star's own noise covariance S (its correlated terms included: a visit scans the star from nearly one
direction for days, so a plain fit would read the weeks term as ψ), the generalized least-squares gain of the
harmonic columns X₁ over each field's offset X₀,

    Δχ² = bᵀ (X₁ᵀ Π₀ X₁)⁻¹ b,   b = X₁ᵀ Π₀ y,   Π₀ = S⁻¹ − S⁻¹X₀(X₀ᵀS⁻¹X₀)⁻¹X₀ᵀS⁻¹,

is χ² with p = rank X₁ degrees of freedom if the star's flux does not depend on ψ and S is right.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``band``            b_j         band of row j
``fov``             f_j         field of view of row j (1, 2; −1 unknown: no scan-angle column)
``psi``             ψ_j         scan angle of row j [rad]
``n_harmonics``     K           harmonics of the scan-angle series
``offset_scale``    —           prior standard deviation of a band offset [relative flux]
``blend_scale``     τ           prior standard deviation of a harmonic coefficient
``ipd_amplitude``   A_IPD       DR3 ipd_gof_harmonic_amplitude of the star
``fov_scale``       —           prior standard deviation of a FoV offset [relative flux]
``window``          w_j         row j's AF window field (``transit_acq_flags`` bits 4–6; −1 unknown)
``WINDOW_SCALE``    —           prior standard deviation of the fainter window's offset [relative flux]
``f``               f_j         row j's saturation shape; r_j its error ratio, r₀ the shape's onset
``SATURATION_SCALE``  —         prior standard deviation of the saturation offset [relative flux]
``MAX_RATIO``       —           the largest error ratio r_j kept (3)
``n_drift``         M           cosine terms of the drift basis, per band
``drift_scale``     —           prior rms of the drift [relative flux]
``chi2``            Δχ²         the harmonic columns' generalized least-squares gain (``scan_dependence``)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The object level: the columns of every star".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Columns:
    """Nuisance columns X (n, p), the prior variances Λ (p,), and a name per column."""

    X: np.ndarray
    prior_var: np.ndarray
    names: tuple

    @property
    def p(self) -> int:
        return self.X.shape[1]

    def __add__(self, other: Columns) -> Columns:
        return Columns(np.column_stack([self.X, other.X]),
                       np.concatenate([self.prior_var, other.prior_var]),
                       self.names + other.names)

    @staticmethod
    def empty(n: int) -> Columns:
        return Columns(np.zeros((n, 0)), np.zeros(0), ())


def band_offsets(band, offset_scale: float = 0.05) -> Columns:
    """One offset column per band present."""
    band = np.asarray(band, np.int64)
    present = np.unique(band)
    X = (band[:, None] == present[None, :]).astype(float)
    return Columns(X, np.full(present.size, offset_scale**2),
                   tuple(f"offset_band{b}" for b in present))


def scan_harmonics(band, fov, psi, blend_scale: float, n_harmonics: int = 3) -> Columns:
    """cos/sin 2kψ columns per field of view and band (rows with an unknown FoV get none)."""
    band = np.asarray(band, np.int64)
    fov = np.asarray(fov, np.int64)
    psi = np.asarray(psi, float)
    cols, names = [], []
    for f in (1, 2):
        for b in np.unique(band):
            sel = ((fov == f) & (band == b)).astype(float)
            if not sel.any():
                continue
            for k in range(1, n_harmonics + 1):
                cols += [sel * np.cos(2 * k * psi), sel * np.sin(2 * k * psi)]
                names += [f"cos{2 * k}psi_fov{f}_band{b}", f"sin{2 * k}psi_fov{f}_band{b}"]
    if not cols:
        return Columns.empty(band.size)
    return Columns(np.column_stack(cols), np.full(len(cols), blend_scale**2), tuple(names))


DEFAULT_BLEND_SCALE = 0.03
"""τ₀: broad enough for companions up to q ≈ 0.3 (study 10); a population hyperparameter (M5b)."""
IPD_SLOPE = 0.3
"""κ: prior scale per unit of IPD harmonic amplitude (0.2 → 0.06); a population hyperparameter."""


def blend_prior_scale(ipd_amplitude=None, default: float = DEFAULT_BLEND_SCALE,
                      slope: float = IPD_SLOPE) -> float:
    """τ_n = max(τ₀, κ A_IPD); τ₀ when the diagnostic is unknown."""
    if ipd_amplitude is None or not np.isfinite(ipd_amplitude):
        return float(default)
    return float(max(default, slope * float(ipd_amplitude)))


def fov_offsets(band, fov, fov_scale: float = 2e-3) -> Columns:
    """1[f_j = 2, b_j = b] per band: the second telescope's offset from the first."""
    band = np.asarray(band, np.int64)
    fov = np.asarray(fov, np.int64)
    cols, names = [], []
    for b in np.unique(band):
        sel = ((fov == 2) & (band == b)).astype(float)
        if sel.any() and ((fov == 1) & (band == b)).any():
            cols.append(sel)
            names.append(f"fov2_band{b}")
    if not cols:
        return Columns.empty(band.size)
    return Columns(np.column_stack(cols), np.full(len(cols), fov_scale**2), tuple(names))


WINDOW_SCALE = 1e-2          # the fainter AF window's offset prior: 10 ppt, broad against its 1.0–1.7 ppt step


def fainter_window(window) -> np.ndarray:
    """Whether each row was read in the fainter AF window class: bit 4 of ``transit_acq_flags``, the lowest bit of the
    window field (−1, unknown, is not)."""
    w = np.asarray(window, np.int64)
    return (w >= 0) & ((w & 1) == 1)


def window_offsets(band, window, window_scale: float = WINDOW_SCALE) -> Columns:
    """1[w_j fainter, b_j = b] per band whose known rows are in both classes: the fainter AF window's offset."""
    band = np.asarray(band, np.int64)
    w = np.asarray(window, np.int64)
    faint, known = fainter_window(w), w >= 0
    cols, names = [], []
    for b in np.unique(band):
        sel = faint & (band == b)
        if sel.any() and (known & ~faint & (band == b)).any():
            cols.append(sel.astype(float))
            names.append(f"window_band{b}")
    if not cols:
        return Columns.empty(band.size)
    return Columns(np.column_stack(cols), np.full(len(cols), window_scale**2), tuple(names))


SATURATION_SCALE = 1e-2      # the saturation column's prior: 10 ppt, broad against its offsets of a few ppt
MAX_RATIO = 3.0              # rows of error ratio r above this are dropped (the per-star fit v3's cut)


def saturation_offsets(band, f, saturation_scale: float = SATURATION_SCALE) -> Columns:
    """f_j 1[b_j = b] per band with some f > 0: a transit's offset for saturation, its shape f (``saturation_rows``)."""
    band, f = np.asarray(band, np.int64), np.asarray(f, float)
    cols, names = [], []
    for b in np.unique(band):
        col = np.where(band == b, f, 0.0)
        if np.any(col > 0):
            cols.append(col)
            names.append(f"saturation_band{b}")
    if not cols:
        return Columns.empty(band.size)
    return Columns(np.column_stack(cols), np.full(len(cols), saturation_scale**2), tuple(names))


def saturation_rows(y, sigma, max_ratio: float = MAX_RATIO) -> tuple[np.ndarray, np.ndarray]:
    """(rows kept, their shape f): the per-star fit v3's error ratio r_j = q_j/med q, q = σ/(1 + y), and
    f_j = max(0, 1 − (r₀/r_j)²) (``noise_star_fit.saturation_shape``), the rows of r > ``max_ratio`` dropped."""
    from .noise_star_fit import saturation_shape
    f, r = saturation_shape(y, sigma)
    keep = r <= max_ratio
    return keep, f[keep]


def drift_basis(t, band, n_drift: int = 8, drift_scale: float = 1e-3) -> Columns:
    """cos(π m x) per band, m = 1 … M, x the time scaled to [0, 1] over the star's baseline."""
    t = np.asarray(t, float)
    band = np.asarray(band, np.int64)
    span = t.max() - t.min()
    if span <= 0 or n_drift < 1:
        return Columns.empty(t.size)
    x = (t - t.min()) / span
    cols, names = [], []
    for b in np.unique(band):
        sel = (band == b).astype(float)
        for m in range(1, n_drift + 1):
            cols.append(sel * np.cos(np.pi * m * x))
            names.append(f"drift{m}_band{b}")
    var = drift_scale**2 / n_drift
    return Columns(np.column_stack(cols), np.full(len(cols), var), tuple(names))


def standard_nuisance(t, band, fov, psi, ipd_amplitude=None, n_harmonics: int = 3,
                      fov_scale: float = 2e-3, n_drift: int = 0,
                      drift_scale: float = 1e-3) -> Columns:
    """The object-level nuisance columns of one star: band offsets, residual FoV offsets, blend
    harmonics (42 columns with three bands and both FoVs). ``n_drift > 0`` adds the diagnostic
    per-star drift basis."""
    cols = band_offsets(band) + fov_offsets(band, fov, fov_scale)
    cols = cols + scan_harmonics(band, fov, psi, blend_prior_scale(ipd_amplitude), n_harmonics)
    if n_drift > 0:
        cols = cols + drift_basis(t, band, n_drift, drift_scale)
    return cols


def scan_dependence(y, S, psi, fov, n_harmonics: int = 2) -> dict:
    """Does a star's flux depend on the scan angle (module docstring)? ``y`` its epochs, ``S`` their noise covariance,
    ``psi`` [rad] and ``fov`` (1, 2) per epoch; the cos/sin 2kψ columns per field, k = 1 … ``n_harmonics``, against
    each field's offset. Returns Δχ², its degrees of freedom, the χ² p-value, the coefficients and the amplitude of
    each harmonic (√(A² + B²), averaged over the fields)."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.stats import chi2
    y, psi, fov = np.asarray(y, float), np.asarray(psi, float), np.asarray(fov, np.int64)
    fields = [f for f in (1, 2) if np.any(fov == f)]
    X0 = np.column_stack([(fov == f).astype(float) for f in fields])
    X1 = scan_harmonics(np.zeros(y.size, np.int64), fov, psi, 1.0, n_harmonics).X
    c = cho_factor(np.asarray(S, float))
    Si = lambda M: cho_solve(c, M)                                      # noqa: E731
    SX0 = Si(X0)
    P0 = lambda M: Si(M) - SX0 @ np.linalg.solve(X0.T @ SX0, SX0.T @ M)   # noqa: E731
    F = X1.T @ P0(X1)
    b = X1.T @ P0(y)
    coef = np.linalg.solve(F, b)
    d2 = float(b @ coef)
    p = X1.shape[1]
    amp = [float(np.mean([np.hypot(*coef[2 * (a * n_harmonics + k):2 * (a * n_harmonics + k) + 2])
                          for a in range(len(fields))])) for k in range(n_harmonics)]
    return {"chi2": d2, "dof": p, "p": float(chi2.sf(d2, p)), "coef": coef.tolist(), "amplitude": amp}
