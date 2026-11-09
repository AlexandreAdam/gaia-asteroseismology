"""Nuisance terms of one star's likelihood: object-level columns, instrument-level inputs (M5, D2).

Two levels, which the generative model keeps apart:

* **object level** (this star only): the star's reference flux per band, a blend's scan-angle
  signal, a residual FoV offset. These are linear columns X with a prior β ~ N(0, Λ), integrated
  out per star by ``marginal_likelihood``.
* **instrument level** (shared by every star observed at the same time): the calibration drift
  d_b(t), shared bad epochs, the error scale. They are population nodes, fitted from all stars at
  once (M5b). In a single star's likelihood they are *inputs*: ``InstrumentModel`` subtracts the
  current estimate of the drift from the rows (zero until M5b provides one).

A per-star drift basis (``drift_basis``) is kept only as an optional diagnostic, off by default: a
drift is one curve shared by all stars, and one star cannot tell a fast drift from its own red noise
(study 11).

Object-level columns, evaluated at the rows (t_j, band b_j, field of view f_j, scan angle ψ_j):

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
* **drift basis** (diagnostic only, off by default; the drift is an instrument-level input): a cosine
  series over the star's baseline, per band,

      cos(π m x_j),  x_j = (t_j − t_min)/(t_max − t_min),  m = 1 … M,

  which represents any smooth curve with timescales down to about T/M; its coefficients have a prior
  of the drift's rms (split over the M terms). With M = 8 a 600-day drift is captured to ~30 %
  residual rms, a 200–300-day one only to ~60–70 %: a fast drift has as many independent stretches
  as a star has room for parameters, and per star it cannot be told from red-noise variability. Fast
  drifts are the population node's job (d_b(t), learned from all stars, M5b).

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
``n_drift``         M           cosine terms of the drift basis, per band
``drift_scale``     —           prior rms of the drift [relative flux]
``drift``           d_b(t)      shared calibration drift per band (instrument level, an input)
==================  ==========  ===============================================================

Reference: notes/likelihood.tex, section "Nuisance terms" (M6: LaTeX math reference).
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


@dataclass(frozen=True)
class InstrumentModel:
    """Instrument-level terms shared by all stars, as inputs to one star's likelihood.

    ``drift`` is any callable (t, band) → d_b(t), e.g. a ``simulation.systematics.SharedDrift`` or,
    after M5b, the population estimate; ``None`` means no drift correction.
    """

    drift: object = None

    def correct(self, t, band, y) -> np.ndarray:
        """y − d_b(t): the rows with the shared drift removed."""
        y = np.asarray(y, float)
        if self.drift is None:
            return y
        return y - np.asarray(self.drift.evaluate(t, band) if hasattr(self.drift, "evaluate")
                              else self.drift(t, band), float)
