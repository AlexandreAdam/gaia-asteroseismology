"""Asteroseismic scaling relations: large separation and granulation frequency from νmax.

Empirical power laws in µHz, evaluated here in d⁻¹ through ``conventions``:

    Δν   = 0.263 · νmax^0.772           (Stello et al. 2009)
    b₁   = 0.317 · νmax^0.97            (Kallinger et al. 2014, first granulation component)

with νmax, Δν, b₁ in µHz. For the population model, νmax and Δν scale with mass, luminosity and
temperature relative to the Sun,

    νmax / νmax,☉ = (M/M☉) (T/T☉)^3.5 (L/L☉)^-1,      Δν / Δν,☉ = (M/M☉)^0.5 (T/T☉)^3 (L/L☉)^-0.75,

using the solar reference values νmax,☉ = 3090 µHz, Δν,☉ = 135.1 µHz, T☉ = 5777 K. The power
laws above are fitted to red giants, so they do not reproduce the Sun exactly (Δν(νmax,☉) is
≈ 4 % below Δν,☉).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``numax``           νmax        frequency of maximum oscillation power [d⁻¹]
``dnu``             Δν          large frequency separation [d⁻¹]
``b1``              b₁          characteristic granulation frequency [d⁻¹]
``NUMAX_SUN``       νmax,☉      solar νmax [d⁻¹]
``DNU_SUN``         Δν,☉        solar Δν [d⁻¹]
``TEFF_SUN``        T☉          solar effective temperature [K]
``LOG_*_SUN``       —           log10 of the above
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Physics" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

from ..conventions import microhertz_to_per_day, per_day_to_microhertz

NUMAX_SUN = microhertz_to_per_day(3090.0)
DNU_SUN = microhertz_to_per_day(135.1)
TEFF_SUN = 5777.0
LOG_NUMAX_SUN = np.log10(NUMAX_SUN)
LOG_DNU_SUN = np.log10(DNU_SUN)
LOG_TEFF_SUN = np.log10(TEFF_SUN)


def large_separation(numax):
    """Δν from νmax [d⁻¹] (Stello et al. 2009 fit, made in µHz)."""
    return microhertz_to_per_day(0.263 * per_day_to_microhertz(numax) ** 0.772)


def granulation_frequency(numax):
    """Characteristic granulation frequency b₁ from νmax [d⁻¹] (Kallinger et al. 2014)."""
    return microhertz_to_per_day(0.317 * per_day_to_microhertz(numax) ** 0.97)
