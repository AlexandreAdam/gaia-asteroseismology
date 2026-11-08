"""The scaling relations linking νmax and Δν to mass, luminosity and temperature.

Relative to the Sun,

    νmax / νmax,☉ = (M/M☉) (T/T☉)^3.5 (L/L☉)^-1,      Δν / Δν,☉ = (M/M☉)^0.5 (T/T☉)^3 (L/L☉)^-0.75.

In log10 units, with x = (m, l, τ) = (log M/M☉, log L/L☉, log T/T☉) and y = (log νmax, log Δν),
they are linear:

    y = A x + b₀,      A = [[1, −1, 3.5], [0.5, −0.75, 3]],      b₀ = (log νmax,☉, log Δν,☉),

using the solar reference values νmax,☉ = 3090 µHz, Δν,☉ = 135.1 µHz, T☉ = 5777 K. The hierarchical
model (``hierarchical_model``) adds offsets f and scatter s to these relations. The red-giant fit
Δν(νmax) of ``stars.solar_like`` does not reproduce the Sun exactly (Δν(νmax,☉) is ≈ 4 % below Δν,☉).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``NUMAX_SUN``       νmax,☉      solar νmax [d⁻¹]
``DNU_SUN``         Δν,☉        solar Δν [d⁻¹]
``TEFF_SUN``        T☉          solar effective temperature [K]
``LOG_*_SUN``       —           log10 of the above
``A``               A           exponents of (M, L, T) in the two relations
``B0``              b₀          (log νmax,☉, log Δν,☉)
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Population inference" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

from ..conventions import microhertz_to_per_day

NUMAX_SUN = microhertz_to_per_day(3090.0)
DNU_SUN = microhertz_to_per_day(135.1)
TEFF_SUN = 5777.0
LOG_NUMAX_SUN = np.log10(NUMAX_SUN)
LOG_DNU_SUN = np.log10(DNU_SUN)
LOG_TEFF_SUN = np.log10(TEFF_SUN)

A = np.array([[1.0, -1.0, 3.5], [0.5, -0.75, 3.0]])


B0 = np.array([LOG_NUMAX_SUN, LOG_DNU_SUN])
