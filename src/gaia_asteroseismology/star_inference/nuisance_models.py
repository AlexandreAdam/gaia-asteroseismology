"""Linear nuisance columns and their priors, for the marginal likelihood (design M5, D2; DP3, DP6).

Every column enters y = … + X β with β ~ N(0, Λ) and is integrated out by ``marginal_likelihood``.
Columns are evaluated at the rows (t_j, band b_j, field of view f_j, scan angle ψ_j):

* **band offsets**: 1[b_j = b] for each band present. The reference flux of each band is
  uncertain, so every class carries a free offset per band, with a broad prior. This replaces any
  centring of the data, which outliers can bias.
* **scan-angle harmonics of a blend** (S2): for k = 1 … K, each field of view f and band b,

      1[f_j = f, b_j = b] cos 2kψ_j,   1[f_j = f, b_j = b] sin 2kψ_j,

  since a_k cos 2k(ψ − θ) = A cos 2kψ + B sin 2kψ is linear in (A, B). The prior scale τ of these
  coefficients is per star: broad where the Gaia image diagnostics allow a companion, a floor
  otherwise (design M5, Q4).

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
