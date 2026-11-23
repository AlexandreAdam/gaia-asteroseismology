"""``stars.colour_temperature``: the IRFM relations for giants (Mucciarelli, Bellazzini & Massari 2021; González
Hernández & Bonifacio 2009, J − K_s): an Arcturus-like star, the inverse on the rising branch, NaN outside the
calibrated ranges, and the simulator's BP − RP taken from the same row."""
import numpy as np

from gaia_asteroseismology.stars import colour_temperature as ct
from gaia_asteroseismology.stars import colours


def test_an_arcturus_like_giant():
    assert abs(ct.GIANTS["G-Ks"].teff(2.6, -0.52) - 4286) < 60          # Arcturus: 4286 K (IRFM)


def test_the_inverse_round_trips_on_every_relation():
    t = np.array([4000.0, 4500.0, 5000.0])
    for r in ct.GIANTS.values():
        for feh in (-0.5, 0.0):
            c = ct.colour_of_teff(r, t, feh)
            np.testing.assert_allclose(r.teff(c, feh, extrapolate=True), t, rtol=1e-9)


def test_outside_the_range_is_nan_unless_extrapolated():
    r = ct.GIANTS["G-Ks"]
    assert np.isnan(r.teff(3.5, 0.0)) and np.isfinite(r.teff(3.5, 0.0, extrapolate=True))
    assert np.isnan(ct.GIANTS["J-Ks"].teff(0.7, 0.5))                   # GHB09's [Fe/H] range stops at +0.2


def test_the_simulator_uses_the_same_row():
    assert colours.MBM21 == ct.GIANTS["BP-RP"].b and colours.SCATTER == ct.GIANTS["BP-RP"].scatter
    assert np.isclose(colours.teff_of_colour(1.2, -0.3), ct.GIANTS["BP-RP"].teff(1.2, -0.3))
