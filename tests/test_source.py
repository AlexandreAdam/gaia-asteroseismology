"""Tests for source.py: the Source dataclass and its coordinate helpers."""
import math

import numpy as np
import pytest

from gaia_asteroseismology.common import Sampler as GaiaSampler
from gaia_asteroseismology.gaia_nsl import lonlat_to_xyz, radec_to_ecliptic_xyz
from gaia_asteroseismology.source import (
    Source,
    ecliptic_to_radec,
    position_unit_vector,
    radec_to_ecliptic_unit_vector,
)

OPTIONAL = ["G", "bp_rp", "parallax", "parallax_error", "L", "L_error", "Teff", "Teff_error"]


def test_required_fields_only():
    s = Source(4_295_806_720, 266.4, -28.9)
    assert s.source_id == 4_295_806_720 and s.ra == 266.4 and s.dec == -28.9
    for name in OPTIONAL:
        assert math.isnan(getattr(s, name)) and not s.has(name)
    assert dict(s.extra) == {}


def test_optional_fields():
    s = Source(1, 10.0, 20.0, G=12.3, bp_rp=1.9, parallax=0.5, parallax_error=0.03,
               L=850.0, L_error=120.0, Teff=3900.0, Teff_error=80.0)
    for name in OPTIONAL:
        assert s.has(name)
    assert s.Teff == 3900.0 and isinstance(s.G, float)


def test_numpy_integer_id_is_accepted():
    s = Source(np.int64(7), 1.0, 2.0)
    assert type(s.source_id) is int


@pytest.mark.parametrize("args, kwargs, err, msg", [
    ((1.5, 10.0, 0.0), {}, TypeError, "integer"),
    ((True, 10.0, 0.0), {}, TypeError, "integer"),
    (("12", 10.0, 0.0), {}, TypeError, "integer"),
    ((1, float("nan"), 0.0), {}, ValueError, "required"),
    ((1, 360.0, 0.0), {}, ValueError, "ra must be"),
    ((1, -1.0, 0.0), {}, ValueError, "ra must be"),
    ((1, 10.0, 91.0), {}, ValueError, "dec must be"),
    ((1, 10.0, 0.0), {"parallax_error": -0.1}, ValueError, "non-negative"),
    ((1, 10.0, 0.0), {"Teff": -5.0}, ValueError, "non-negative"),
    ((1, 10.0, 0.0), {"extra": {"G": 3.0}}, ValueError, "repeats"),
])
def test_validation(args, kwargs, err, msg):
    with pytest.raises(err, match=msg):
        Source(*args, **kwargs)


def test_negative_parallax_is_allowed():
    # Measured parallaxes of distant stars scatter below zero; that is data, not an error.
    assert Source(1, 10.0, 0.0, parallax=-0.2).parallax == -0.2


def test_immutable():
    s = Source(1, 10.0, 0.0, extra={"phot_g_n_obs": 312})
    with pytest.raises(AttributeError):
        s.G = 3.0
    with pytest.raises(TypeError):
        s.extra["phot_g_n_obs"] = 0


def test_extra_is_copied():
    extra = {"a": 1}
    s = Source(1, 10.0, 0.0, extra=extra)
    extra["a"] = 2
    assert s.extra["a"] == 1


def test_record_round_trip():
    s = Source(9, 80.9, -69.75, G=15.1, Teff=4000.0, extra={"ruwe": 1.02, "phot_g_n_obs": 400})
    rec = s.to_record()
    assert rec["ruwe"] == 1.02 and rec["source_id"] == 9
    back = Source.from_record(rec)
    assert back.to_record().keys() == rec.keys()
    assert all(a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))
               for a, b in zip(back.to_record().values(), rec.values(), strict=True))


# ---------------------------------------------------------------- coordinates
def test_unit_vector_matches_gaia_nsl():
    ra, dec = np.array([0.0, 80.9, 266.4, 359.9]), np.array([0.0, -69.75, -28.9, 89.0])
    assert np.allclose(radec_to_ecliptic_unit_vector(ra, dec), radec_to_ecliptic_xyz(ra, dec))


@pytest.mark.parametrize("lam, beta", [(60.0, 0.0), (240.0, 45.0), (312.5, -85.4), (0.0, 90.0)])
def test_ecliptic_round_trip(lam, beta):
    s = Source.from_ecliptic(1, lam, beta)
    assert np.allclose(s.u, lonlat_to_xyz(lam, beta), atol=1e-12)
    assert 0.0 <= s.ra < 360.0


def test_ecliptic_pole_in_icrs():
    ra, dec = ecliptic_to_radec(0.0, 90.0)
    assert ra == pytest.approx(270.0) and dec == pytest.approx(90.0 - 23.4392911)


def test_position_unit_vector_accepts_both():
    s = Source.from_ecliptic(1, 150.0, 20.0)
    assert np.array_equal(position_unit_vector(s), s.u)
    assert np.array_equal(position_unit_vector(s.u), s.u)
    with pytest.raises(TypeError):
        position_unit_vector([1.0, 0.0])


def test_sampler_accepts_source():
    gaia = GaiaSampler()
    s = Source.from_ecliptic(1, 240.0, 45.0)
    a = gaia.epochs(s, np.random.default_rng(0))
    b = gaia.epochs(lonlat_to_xyz(240.0, 45.0), np.random.default_rng(0))
    assert np.array_equal(a.t, b.t)
