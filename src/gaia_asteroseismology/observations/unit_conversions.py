"""Conversions between every photometric unit the package stores or receives.

All functions are pure and vectorised over NumPy arrays (later JAX arrays), and each pair of
conversions is an exact inverse for values. **Gaia flux is the hub**: :func:`convert` goes
from any unit to flux and from flux to any unit. Flux is also the stored unit (design
decision D3), because it stays defined for faint and negative measurements where magnitudes
do not.

Units
-----
* ``gaia_flux``: photo-electron rate F [e⁻ s⁻¹], as published per transit by Gaia.
* ``vega_mag``: m = −2.5 log₁₀ F + ZP_Vega.
* ``ab_mag``: m_AB = −2.5 log₁₀ F + ZP_AB.
* ``flux_density_jy``: f_ν = f_AB × 10^(−0.4 m_AB) = f_AB × F × 10^(−0.4 ZP_AB), with
  f_AB = 10^(−0.4 × 48.60) erg s⁻¹ cm⁻² Hz⁻¹ = 3630.78 Jy (exact AB definition). This is
  the AB-equivalent flux density at the band's pivot wavelength, not a spectral measurement.
  It is linear in F, so it stays defined for F ≤ 0.
* ``relative_flux``: y = F / F_ref − 1, dimensionless. F_ref is the star's reference flux in
  that band (by default the error-weighted median, :func:`reference_flux`). Inference works in y.

Errors
------
Linear conversions (flux, Jy, relative flux) propagate errors exactly: σ scales with the value.
Magnitudes use first-order propagation,

    σ_m = (2.5 / ln 10) · σ_F / F,

which is accurate only when σ_F / F is small. :func:`magnitude_error_is_accurate` marks where
σ_F / F ≤ 0.1. For F ≤ 0 the magnitude and its error are NaN.

Symbols
-------
=================  ========  ==========================================================
code               math      meaning
=================  ========  ==========================================================
``flux``           F         Gaia flux [e⁻ s⁻¹]
``flux_error``     σ_F       its uncertainty
``magnitude``      m         magnitude [mag], Vega or AB
``zero_point``     ZP        zero point of the band [mag]
``f_nu``           f_ν       AB-equivalent flux density [Jy]
``relative``       y         relative flux F/F_ref − 1
``f_ref``          F_ref     reference flux of the star in that band [e⁻ s⁻¹]
``band``           —         ``Band`` or integer band codes (0 = G, 1 = BP, 2 = RP)
=================  ========  ==========================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from enum import Enum

import numpy as np

from .photometric_systems import GAIA_DR3, PhotometricSystem

AB_REFERENCE_JY = 10.0 ** (-0.4 * 48.60) * 1e23
"""Flux density of an m_AB = 0 source [Jy]: m_AB = −2.5 log₁₀ f_ν[erg s⁻¹ cm⁻² Hz⁻¹] − 48.60
(Oke & Gunn 1983), i.e. 3630.78 Jy. The often-quoted 3631 Jy is this value rounded."""

MAGNITUDE_ERROR_FACTOR = 2.5 / np.log(10.0)
"""2.5 / ln 10 ≈ 1.0857: σ_m = factor · σ_F / F."""

ACCURATE_MAGNITUDE_ERROR_LIMIT = 0.1
"""Largest σ_F / F for which first-order magnitude errors are considered accurate."""


class Unit(str, Enum):
    """Units of photometric values. The string values are what files store."""

    gaia_flux = "gaia_flux"
    vega_mag = "vega_mag"
    ab_mag = "ab_mag"
    flux_density_jy = "flux_density_jy"
    relative_flux = "relative_flux"


# ---------------------------------------------------------------- flux ↔ magnitude
def flux_to_magnitude(flux, zero_point):
    """m = −2.5 log₁₀ F + ZP; NaN where F ≤ 0."""
    flux = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, -2.5 * np.log10(np.where(flux > 0, flux, 1.0)) + zero_point,
                        np.nan)


def magnitude_to_flux(magnitude, zero_point):
    """F = 10^(−0.4 (m − ZP))."""
    return 10.0 ** (-0.4 * (np.asarray(magnitude, dtype=float) - zero_point))


def flux_error_to_magnitude_error(flux, flux_error):
    """σ_m = (2.5 / ln 10) σ_F / F, first order; NaN where F ≤ 0."""
    flux = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, MAGNITUDE_ERROR_FACTOR * np.asarray(flux_error) / flux, np.nan)


def magnitude_error_to_flux_error(flux, magnitude_error):
    """σ_F = F σ_m ln 10 / 2.5, first order (inverse of :func:`flux_error_to_magnitude_error`)."""
    return np.asarray(flux, dtype=float) * np.asarray(magnitude_error) / MAGNITUDE_ERROR_FACTOR


def magnitude_error_is_accurate(flux, flux_error):
    """True where σ_F / F ≤ 0.1, i.e. where first-order magnitude errors can be trusted."""
    flux = np.asarray(flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (flux > 0) & (np.asarray(flux_error) / flux <= ACCURATE_MAGNITUDE_ERROR_LIMIT)


# ---------------------------------------------------------------- AB magnitude ↔ Jy
def ab_magnitude_to_jansky(magnitude_ab):
    """f_ν = f_AB × 10^(−0.4 m_AB), f_AB = 3630.78 Jy."""
    return AB_REFERENCE_JY * 10.0 ** (-0.4 * np.asarray(magnitude_ab, dtype=float))


def jansky_to_ab_magnitude(f_nu):
    """m_AB = −2.5 log₁₀(f_ν / f_AB); NaN where f_ν ≤ 0."""
    return flux_to_magnitude(np.asarray(f_nu, dtype=float) / AB_REFERENCE_JY, 0.0)


def flux_to_jansky(flux, zero_point_ab):
    """f_ν = f_AB × F × 10^(−0.4 ZP_AB); linear in F, so defined for any F."""
    return AB_REFERENCE_JY * np.asarray(flux, dtype=float) * 10.0 ** (-0.4 * zero_point_ab)


def jansky_to_flux(f_nu, zero_point_ab):
    """Inverse of :func:`flux_to_jansky`."""
    return np.asarray(f_nu, dtype=float) / (AB_REFERENCE_JY * 10.0 ** (-0.4 * zero_point_ab))


# ---------------------------------------------------------------- flux ↔ relative flux
def reference_flux(flux, flux_error=None):
    """Error-weighted median of F (weights 1/σ_F²); the plain median without errors."""
    flux = np.asarray(flux, dtype=float)
    ok = np.isfinite(flux)
    if flux_error is None:
        return float(np.median(flux[ok]))
    w = 1.0 / np.asarray(flux_error, dtype=float) ** 2
    ok &= np.isfinite(w)
    f, w = flux[ok], w[ok]
    order = np.argsort(f)
    f, cw = f[order], np.cumsum(w[order])
    return float(f[np.searchsorted(cw, 0.5 * cw[-1])])


def flux_to_relative(flux, f_ref):
    """y = F / F_ref − 1."""
    return np.asarray(flux, dtype=float) / f_ref - 1.0


def relative_to_flux(relative, f_ref):
    """F = F_ref (1 + y)."""
    return f_ref * (1.0 + np.asarray(relative, dtype=float))


# ---------------------------------------------------------------- generic conversion
def to_flux(value, error, unit, band, system: PhotometricSystem = GAIA_DR3, f_ref=None):
    """(F, σ_F) from ``value``/``error`` in ``unit``. ``error`` may be None."""
    unit = Unit(unit)
    e = None if error is None else np.asarray(error, dtype=float)
    if unit is Unit.gaia_flux:
        return np.asarray(value, dtype=float), e
    if unit in (Unit.vega_mag, Unit.ab_mag):
        zp = system.zero_point(band, "vega" if unit is Unit.vega_mag else "ab")
        flux = magnitude_to_flux(value, zp)
        return flux, None if e is None else magnitude_error_to_flux_error(flux, e)
    if unit is Unit.flux_density_jy:
        zp_ab = system.zero_point(band, "ab")
        return (jansky_to_flux(value, zp_ab),
                None if e is None else jansky_to_flux(e, zp_ab))
    _require_f_ref(f_ref)
    return relative_to_flux(value, f_ref), None if e is None else f_ref * e


def from_flux(flux, flux_error, unit, band, system: PhotometricSystem = GAIA_DR3, f_ref=None):
    """(value, error) in ``unit`` from (F, σ_F). ``flux_error`` may be None."""
    unit = Unit(unit)
    flux = np.asarray(flux, dtype=float)
    e = None if flux_error is None else np.asarray(flux_error, dtype=float)
    if unit is Unit.gaia_flux:
        return flux, e
    if unit in (Unit.vega_mag, Unit.ab_mag):
        zp = system.zero_point(band, "vega" if unit is Unit.vega_mag else "ab")
        return (flux_to_magnitude(flux, zp),
                None if e is None else flux_error_to_magnitude_error(flux, e))
    if unit is Unit.flux_density_jy:
        zp_ab = system.zero_point(band, "ab")
        return flux_to_jansky(flux, zp_ab), None if e is None else flux_to_jansky(e, zp_ab)
    _require_f_ref(f_ref)
    return flux_to_relative(flux, f_ref), None if e is None else e / f_ref


def convert(value, error, from_unit, to_unit, band, system: PhotometricSystem = GAIA_DR3,
            f_ref=None):
    """Convert (value, error) between any two units, through Gaia flux.

    ``band`` is one ``Band`` or an array of band codes matching ``value``. ``f_ref`` is needed
    when either unit is ``relative_flux`` (a scalar, or an array matching ``value``).
    """
    flux, flux_error = to_flux(value, error, from_unit, band, system, f_ref)
    return from_flux(flux, flux_error, to_unit, band, system, f_ref)


def _require_f_ref(f_ref):
    if f_ref is None:
        raise ValueError("relative_flux needs the reference flux f_ref")
