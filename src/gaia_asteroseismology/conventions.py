"""Units, time system and power-spectrum normalisation used throughout the package.

Every other module takes these conventions from here; none redefines them.

Frequencies
-----------
Time stamps are in days, so frequencies are handled internally in cycles per day (d⁻¹).
Asteroseismology quotes frequencies in microhertz (µHz). The conversion is exact:

    1 µHz = 10⁻⁶ cycles s⁻¹ × 86 400 s d⁻¹ = 0.0864 d⁻¹.

Use :func:`microhertz_to_per_day` and :func:`per_day_to_microhertz` rather than multiplying
by the constant, so the direction of each conversion is explicit.

Time
----
Times are TCB days since 2010-01-01T00:00 (JD 2455197.5), the Gaia convention. Gaia's on-board
mission time (OBMT, in 6 h revolutions) converts with ``obmt_to_tcb``.

Power spectral density
----------------------
A stationary process with autocovariance k(τ) has a **one-sided PSD in cycles per day**,
P(f), defined by

    k(τ) = ∫₀^∞ P(f) cos(2π f τ) df,      so that   k(0) = ∫₀^∞ P(f) df = variance.

celerite2 kernels instead return S(ω) in angular frequency, with the convention

    k(τ) = (2π)^(-1/2) ∫_{-∞}^{∞} S(ω) e^{iωτ} dω.

S is even, so this is (2/√(2π)) ∫₀^∞ S(ω) cos(ωτ) dω. Substituting ω = 2πf, dω = 2π df gives

    k(τ) = 2√(2π) ∫₀^∞ S(2πf) cos(2πfτ) df,

hence

    P(f) = √(8π) · S(2πf).

`PSD_NORM` is that factor √(8π), and :func:`one_sided_psd` applies it.

Symbols
-------
==============================  ===========  =====================================================
code                            math         meaning
==============================  ===========  =====================================================
``f``                           f            frequency [d⁻¹]
``nu``                          ν            frequency [µHz]
``PER_DAY_PER_MICROHERTZ``      —            0.0864 d⁻¹ per µHz
``TIME_REFERENCE_JD``           —            JD of the time origin, 2455197.5 (2010-01-01, TCB)
``DAYS_PER_JULIAN_YEAR``        —            365.25 d
``PSD_NORM``                    √(8π)        celerite S(ω) → one-sided P(f) factor
``kernel``                      k(τ)         autocovariance (a celerite2 term)
``obmt_rev``                    —            Gaia on-board mission time [revolutions of 6 h]
==============================  ===========  =====================================================

Reference: LaTeX math reference, section "Conventions" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- frequency units
PER_DAY_PER_MICROHERTZ = 0.0864
"""Cycles per day in one microhertz (exact: 1e-6 Hz × 86 400 s/d)."""


def microhertz_to_per_day(nu):
    """Convert a frequency from µHz to d⁻¹."""
    return np.asarray(nu) * PER_DAY_PER_MICROHERTZ


def per_day_to_microhertz(f):
    """Convert a frequency from d⁻¹ to µHz."""
    return np.asarray(f) / PER_DAY_PER_MICROHERTZ


# ---------------------------------------------------------------- time system
TIME_SYSTEM = "TCB"
TIME_REFERENCE_JD = 2455197.5
"""Julian date of the time origin, 2010-01-01T00:00 TCB (Gaia convention)."""
DAYS_PER_JULIAN_YEAR = 365.25


# ---------------------------------------------------------------- power spectra
PSD_NORM = float(np.sqrt(8.0 * np.pi))
"""Factor converting a celerite2 S(ω) into the one-sided P(f) in cycles per day."""


def one_sided_psd(kernel, f):
    """One-sided PSD P(f) in cycles per day of a celerite2 kernel, at frequencies f [d⁻¹]."""
    return PSD_NORM * kernel.get_psd(2.0 * np.pi * np.asarray(f, dtype=float))


def obmt_to_tcb(obmt_rev):
    """Gaia on-board mission time [revolutions] → TCB days since 2010.0.

    One revolution is 6 h; the relation is the one used by gaiaunlimited,
    t = (OBMT − 1717.6256) / 4 − (JD_ref − 2457023.5 − 0.25).
    """
    return (np.asarray(obmt_rev) - 1717.6256) / 4.0 - (TIME_REFERENCE_JD - 2457023.5 - 0.25)
