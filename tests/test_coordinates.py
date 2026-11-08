"""Tests for coordinates.py: ICRS / ecliptic / galactic conversions, checked against astropy."""
import numpy as np
import pytest

from gaia_asteroseismology.coordinates import (
    OBLIQUITY_DEG,
    ecliptic_to_radec,
    ecliptic_to_unit_vector,
    galactic_to_ecliptic_unit_vector,
    radec_to_ecliptic_unit_vector,
)
from gaia_asteroseismology.observations.source import Source

astropy_coordinates = pytest.importorskip("astropy.coordinates")
units = pytest.importorskip("astropy.units")

RNG = np.random.default_rng(0)
RA = RNG.uniform(0.0, 360.0, 200)
DEC = np.rad2deg(np.arcsin(RNG.uniform(-1.0, 1.0, 200)))
# IAU 1976 vs IAU 2006 obliquity (0.042") plus the ICRS frame bias: at most 2.1e-7 rad.
ASTROPY_TOLERANCE_RAD = 1e-6


def angle_between(u, v):
    return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1))


def test_radec_to_ecliptic_matches_astropy():
    c = astropy_coordinates.SkyCoord(ra=RA * units.deg, dec=DEC * units.deg, frame="icrs")
    ecl = c.transform_to(astropy_coordinates.BarycentricMeanEcliptic(equinox="J2000"))
    expected = ecliptic_to_unit_vector(ecl.lon.deg, ecl.lat.deg)
    assert angle_between(radec_to_ecliptic_unit_vector(RA, DEC), expected).max() < ASTROPY_TOLERANCE_RAD


def test_galactic_to_ecliptic_matches_astropy():
    l, b = RA, DEC
    c = astropy_coordinates.SkyCoord(l=l * units.deg, b=b * units.deg, frame="galactic")
    ecl = c.transform_to(astropy_coordinates.BarycentricMeanEcliptic(equinox="J2000"))
    expected = ecliptic_to_unit_vector(ecl.lon.deg, ecl.lat.deg)
    assert angle_between(galactic_to_ecliptic_unit_vector(l, b), expected).max() < ASTROPY_TOLERANCE_RAD


def test_unit_vectors_have_unit_norm():
    assert np.allclose(np.linalg.norm(radec_to_ecliptic_unit_vector(RA, DEC), axis=-1), 1.0)
    assert np.allclose(np.linalg.norm(ecliptic_to_unit_vector(RA, DEC), axis=-1), 1.0)


@pytest.mark.parametrize("lam, beta", [(60.0, 0.0), (240.0, 45.0), (312.5, -85.4), (0.0, 90.0)])
def test_ecliptic_round_trip(lam, beta):
    s = Source.from_ecliptic(1, lam, beta)
    assert np.allclose(s.u, ecliptic_to_unit_vector(lam, beta), atol=1e-12)
    assert 0.0 <= s.ra < 360.0


def test_ecliptic_pole_in_icrs():
    ra, dec = ecliptic_to_radec(0.0, 90.0)
    assert ra == pytest.approx(270.0) and dec == pytest.approx(90.0 - OBLIQUITY_DEG)


def test_ra_never_rounds_to_360():
    ra, _ = ecliptic_to_radec(-1e-15, 0.0)
    assert 0.0 <= ra < 360.0
