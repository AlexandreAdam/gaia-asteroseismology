"""Directions on the sky: ICRS, ecliptic and galactic coordinates as unit vectors.

The Gaia scanning law is simplest in ecliptic coordinates, so every sampler takes a star's
direction as an ecliptic unit vector û. This module converts to and from it.

Ecliptic (λ, β) → unit vector:

    û = ( cos β cos λ,  cos β sin λ,  sin β ).

ICRS (α, δ) → ecliptic is a rotation by the obliquity ε about the x axis (the equinox):

    x = cos δ cos α,   y = cos δ sin α,   z = sin δ,
    û = ( x,  cos ε · y + sin ε · z,  −sin ε · y + cos ε · z ),

and the inverse rotation gives (α, δ) from (λ, β). The galactic latitude from (α, δ) (``galactic_latitude``), with
the north galactic pole at (α_P, δ_P) = (192.85948°, 27.12825°):

    sin b = sin δ sin δ_P + cos δ cos δ_P cos(α − α_P). We use the IAU 1976 obliquity at J2000,
ε = 23.4392911°. Astropy's ``BarycentricMeanEcliptic`` (IAU 2006, with the ICRS frame bias)
differs by at most 0.04″ (2×10⁻⁷ rad), far below anything the scanning law resolves.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ra``, ``dec``     α, δ        ICRS right ascension and declination [deg]
``lam``, ``beta``   λ, β        ecliptic longitude and latitude [deg]
``l``, ``b``        l, b        galactic longitude and latitude [deg]
``u``               û           unit vector in ecliptic Cartesian coordinates
``OBLIQUITY_DEG``   ε           obliquity of the ecliptic [deg]
``NGP_DEG``         α_P, δ_P    the north galactic pole in ICRS [deg]
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Where and how often is a star observed?".
"""
from __future__ import annotations

import numpy as np

OBLIQUITY_DEG = 23.4392911
"""Obliquity of the ecliptic at J2000 (IAU 1976) [deg]."""
NGP_DEG = (192.85948, 27.12825)
"""The north galactic pole's (α, δ) in ICRS [deg]."""


def galactic_latitude(ra_deg, dec_deg) -> np.ndarray:
    """Galactic latitude b [deg] from ICRS (α, δ) [deg] (module docstring)."""
    a, d = np.deg2rad(np.asarray(ra_deg, float)), np.deg2rad(np.asarray(dec_deg, float))
    ap, dp = np.deg2rad(NGP_DEG)
    return np.rad2deg(np.arcsin(np.clip(np.sin(d) * np.sin(dp) + np.cos(d) * np.cos(dp) * np.cos(a - ap), -1, 1)))


def ecliptic_to_unit_vector(lam_deg, beta_deg) -> np.ndarray:
    """Ecliptic (λ, β) [deg] → ecliptic unit vector û, shape ``(..., 3)``."""
    lam, beta = np.deg2rad(lam_deg), np.deg2rad(beta_deg)
    return np.stack([np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)],
                    axis=-1)


def radec_to_ecliptic_unit_vector(ra_deg, dec_deg) -> np.ndarray:
    """ICRS (α, δ) [deg] → ecliptic unit vector û, shape ``(..., 3)``."""
    eps = np.deg2rad(OBLIQUITY_DEG)
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    return np.stack([x, np.cos(eps) * y + np.sin(eps) * z, -np.sin(eps) * y + np.cos(eps) * z],
                    axis=-1)


def ecliptic_to_radec(lam_deg, beta_deg) -> tuple[float, float]:
    """Ecliptic (λ, β) [deg] → ICRS (α, δ) [deg], α in [0, 360)."""
    eps = np.deg2rad(OBLIQUITY_DEG)
    lam, beta = np.deg2rad(lam_deg), np.deg2rad(beta_deg)
    xe, ye, ze = np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)
    x, y, z = xe, np.cos(eps) * ye - np.sin(eps) * ze, np.sin(eps) * ye + np.cos(eps) * ze
    ra = float(np.rad2deg(np.arctan2(y, x)) % 360.0)
    if ra >= 360.0:          # tiny negative angles round up to exactly 360
        ra = 0.0
    dec = float(np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0))))
    return ra, dec


def galactic_to_ecliptic_unit_vector(l_deg, b_deg) -> np.ndarray:
    """Galactic (l, b) [deg] → ecliptic unit vector û, shape ``(n, 3)`` (uses astropy)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(l=np.atleast_1d(l_deg) * u.deg, b=np.atleast_1d(b_deg) * u.deg,
                 frame="galactic").icrs
    return radec_to_ecliptic_unit_vector(c.ra.deg, c.dec.deg)
