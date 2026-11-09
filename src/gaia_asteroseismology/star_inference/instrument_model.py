"""The instrument as seen by one star's likelihood: terms shared by every star (design M5, D2, D5).

The generative model separates what belongs to a star (its signal, its blend, its own extra noise:
``object_nuisance``, ``noise_models``) from what belongs to the instrument and is the same for every
star observed at the same time. The instrument terms are population nodes, fitted from all stars at
once (M5b); in a single star's likelihood they are fixed **inputs**, collected here:

* **error scale** s_b per band: the reported errors are too small (or large) by a common factor,

      v_j ← s_b² σ_j²   (before the star's own jitter is added);

* **outlier process**: a fraction ε of transits are wrong, with a width o_j = max(k σ_j, o_min);
  ε is raised to ε_bad for rows inside **shared bad epochs** [t₀, t₁] (a calibration problem that
  hits every star observed then);
* **calibration drift** d_b(t): one curve per band, subtracted from the rows,

      y_bj ← y_bj − d_b(t_j).

Until M5b estimates them, the defaults are neutral: s_b = 1, no outliers, no drift, no bad epochs.

Symbols
-------
=========================  ==========  =========================================================
code                       math        meaning
=========================  ==========  =========================================================
``error_scale``            s_b         scale of the reported errors, per band
``outlier_rate``           ε           fraction of outlier transits
``outlier_scale``          k           outlier width in units of the reported error
``outlier_floor``          o_min       smallest outlier width [relative flux]
``bad_epochs``             [t₀, t₁]    windows of shared bad epochs [d], shape (n, 2)
``bad_epoch_outlier_rate`` ε_bad       outlier prior of a row inside a bad epoch
``drift``                  d_b(t)      calibration drift per band [relative flux]
=========================  ==========  =========================================================

Reference: notes/likelihood.tex, section "Two levels: the instrument and the object".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InstrumentModel:
    """Instrument-level terms shared by all stars, as inputs to one star's likelihood."""

    error_scale: tuple = (1.0, 1.0, 1.0)
    outlier_rate: float = 0.0
    outlier_scale: float = 10.0
    outlier_floor: float = 0.0
    drift: object = None
    bad_epochs: object = None
    bad_epoch_outlier_rate: float = 0.5

    def __post_init__(self):
        if min(self.error_scale) <= 0 or not 0 <= self.outlier_rate < 1 or self.outlier_scale <= 0:
            raise ValueError("need error_scale > 0, 0 ≤ outlier_rate < 1, outlier_scale > 0")
        if not 0 <= self.bad_epoch_outlier_rate < 1:
            raise ValueError("need 0 ≤ bad_epoch_outlier_rate < 1")
        if self.bad_epochs is not None:
            windows = np.atleast_2d(np.asarray(self.bad_epochs, float))
            if windows.shape[1] != 2 or np.any(windows[:, 1] < windows[:, 0]):
                raise ValueError("bad_epochs must be (n, 2) windows [t0, t1] with t0 ≤ t1")
            object.__setattr__(self, "bad_epochs", windows)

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

    def error_variance(self, sigma, band) -> np.ndarray:
        """s_b² σ_j²."""
        s = np.asarray(self.error_scale, float)[np.asarray(band, np.int64)]
        return (s * np.asarray(sigma, float)) ** 2

    def outlier_variance(self, sigma) -> np.ndarray:
        """o_j² = max(k σ_j, o_min)²."""
        return np.maximum(self.outlier_scale * np.asarray(sigma, float), self.outlier_floor) ** 2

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
