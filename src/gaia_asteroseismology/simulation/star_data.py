"""The star half of the generative model: one star's rows in every band (design M4, D5).

Given a star's signal (``waveforms``), its epochs (``gaia_dr4``), the instrumental systematics
(``systematics``) and the noise level, it draws p(D_n | θ_n, φ_sys): for every transit j and band
b, the row

    y_{jb} = s_b(t_j) + Σ_c Δy_c(t_j, b, f_j, ψ_j) + ε_{jb},     ε_{jb} ~ N(0, σ_true,jb²),

in relative flux, with the reported error σ_rep,jb = σ_G e_b and ε from the error model S4
(Gaussian or Student-t). Row outliers (``outliers``) then change some values; they are recorded
in ``StarData.outliers`` so the truth file can list them.
Every transit gives one row per requested band, with the same t, f, ψ and ``transit_id`` = j.
The per-row parts (signal, each systematic, noise) are kept for diagnostics, and the truth merges
the signal's, the systematics' and the error model's parameters.

Magnitude errors convert to relative-flux errors to first order, σ_y = (ln 10 / 2.5) σ_m.

Symbols
-------
=================  ==========  ===================================================================
code               math        meaning
=================  ==========  ===================================================================
``y``              y_{jb}      relative flux of transit j in band b
``signal``         s_b(t)      the star's signal in band b
``systematics``    Δy_c        additive systematics (S1–S3)
``sigma_g``        σ_G         reported per-transit G error [relative flux]
``band_error``     e_b         reported error in band b relative to G
``error_model``    —           S4, σ_rep → σ_true, Gaussian or Student-t noise
``outliers``       —           row-outlier models applied last, recorded
=================  ==========  ===================================================================

Reference: the model and the code (notes/model), Chapter B3, "What the simulator draws".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..observations.epochs import Epochs
from .outliers import Outliers
from .systematics import ErrorModel
from .waveforms import Signal

MAGNITUDE_TO_RELATIVE = np.log(10.0) / 2.5
EXACT_ERRORS = ErrorModel()
"""S4 off: the reported errors are the true ones."""
DEFAULT_BAND_ERROR = (1.0, 2.0, 2.0)
"""Reported BP and RP errors relative to G (rough, for bright giants)."""


def relative_error(sigma_mag):
    """σ_y = (ln 10 / 2.5) σ_m: a magnitude error as a relative-flux error."""
    return MAGNITUDE_TO_RELATIVE * np.asarray(sigma_mag, float)


def _name(component) -> str:
    return {"FieldOfViewOffset": "fov_offset", "ScanAngleSignal": "scan_angle",
            "SharedDrift": "shared_drift",
            "ScanAngleHarmonics": "scan_floor"}.get(type(component).__name__, type(component).__name__)


@dataclass(frozen=True)
class StarData:
    """One star's rows (relative flux), the per-row parts, and its truth."""

    rows: dict
    parts: dict
    truth: dict
    outliers: Outliers

    @property
    def n_rows(self) -> int:
        return self.rows["time"].size


def draw_star_data(source_id: int, epochs: Epochs, signal: Signal, *, sigma_g: float, rng,
                   bands: Sequence[int] = (0, 1, 2), band_error=DEFAULT_BAND_ERROR,
                   systematics: Sequence = (), error_model: ErrorModel = EXACT_ERRORS,
                   outliers: Sequence = (), error_row_scatter: float = 0.0) -> StarData:
    """Draw one star's rows: signal + systematics + noise (module docstring). ``error_row_scatter`` > 0 scatters each
    row's error lognormally about the star's (σ_j = σ e^{s z_j}, the noise drawn at σ_j: DR4's errors vary transit to
    transit, lab notebook A46); 0 keeps one error a band (and the random stream unchanged)."""
    bands = np.asarray(bands, dtype=np.int64)
    n = epochs.n
    t = np.repeat(epochs.t, bands.size)
    band = np.tile(bands, n)
    fov = np.repeat(epochs.fov, bands.size)
    psi = np.repeat(epochs.psi, bands.size) if epochs.has_scan_angle else np.full(t.size, np.nan)
    transit = np.repeat(np.arange(n), bands.size)

    parts = {"signal": signal.draw(t, band, rng)}
    for component in systematics:
        parts[_name(component)] = component.evaluate(t, band, fov, psi)
    error = sigma_g * np.asarray(band_error, float)[band]
    if error_row_scatter > 0:
        error = error * np.exp(error_row_scatter * rng.standard_normal(t.size))
    parts["noise"] = error_model.draw_noise(error, rng)
    value = np.sum(list(parts.values()), axis=0)
    hit = Outliers.none(t.size)
    for model in outliers:
        hit = hit.merge(model.apply(dict(time=t, value=value + hit.delta, error=error, band=band,
                                         transit_id=transit), rng))
    parts["outliers"] = hit.delta
    value = value + hit.delta

    truth = {"source_id": int(source_id), **signal.truth(), "blended": False}
    for component in systematics:
        truth.update(component.truth())
    truth.update(error_model.truth())
    for model in outliers:
        if hasattr(model, "truth"):
            truth.update(model.truth())
    truth["n_outliers"] = int(hit.rows.size)
    rows = dict(source_id=np.full(t.size, source_id, np.int64), time=t, value=value, error=error,
                band=band.astype(np.int8), transit_id=transit, fov=fov.astype(np.int8), psi=psi,
                flag=np.zeros(t.size, np.uint16))
    return StarData(rows, parts, truth, hit)
