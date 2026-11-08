"""Tests for the scaling relations (stars/solar_like.py, population_inference/scaling_relations.py)
and simulation/photometric_noise.py."""
import numpy as np
import pytest

from gaia_asteroseismology.conventions import microhertz_to_per_day, per_day_to_microhertz
from gaia_asteroseismology.population_inference.scaling_relations import (
    B0,
    DNU_SUN,
    LOG_DNU_SUN,
    LOG_NUMAX_SUN,
    LOG_TEFF_SUN,
    NUMAX_SUN,
    TEFF_SUN,
    A,
)
from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
from gaia_asteroseismology.stars.solar_like import granulation_frequency, large_separation


def test_solar_reference_values():
    assert per_day_to_microhertz(NUMAX_SUN) == pytest.approx(3090.0)
    assert per_day_to_microhertz(DNU_SUN) == pytest.approx(135.1)
    assert TEFF_SUN == 5777.0
    assert 10**LOG_NUMAX_SUN == pytest.approx(NUMAX_SUN)
    assert 10**LOG_DNU_SUN == pytest.approx(DNU_SUN)
    assert 10**LOG_TEFF_SUN == pytest.approx(TEFF_SUN)


def test_giant_fit_is_close_to_the_sun():
    """The red-giant power law, extrapolated to the Sun, is within 5% of the solar Δν."""
    assert large_separation(NUMAX_SUN) == pytest.approx(DNU_SUN, rel=0.05)


@pytest.mark.parametrize("numax_uhz", [1.0, 10.0, 100.0])
def test_power_laws_in_microhertz(numax_uhz):
    f = microhertz_to_per_day(numax_uhz)
    assert per_day_to_microhertz(large_separation(f)) == pytest.approx(0.263 * numax_uhz**0.772)
    assert per_day_to_microhertz(granulation_frequency(f)) == pytest.approx(0.317 * numax_uhz**0.97)


def test_large_separation_is_vectorised_and_increasing():
    f = np.geomspace(1e-3, 1.0, 50)
    assert np.all(np.diff(large_separation(f)) > 0)


def test_per_transit_error_quoted_values():
    G = np.array([12.0, 15.0, 17.0, 19.0, 20.0])
    expected_mmag = np.array([2.0, 4.0, 8.0, 20.0, 40.0])
    assert np.allclose(1e3 * per_transit_error(G), expected_mmag, rtol=0.25)
    assert np.all(np.diff(per_transit_error(G)) > 0)


def test_numax_recovered_uses_the_wider_tolerance():
    from gaia_asteroseismology.validation import numax_recovered
    numax, dnu, T = 0.02, 0.002, 2000.0
    assert numax_recovered(numax + 1.4 * dnu, numax, dnu, T)
    assert not numax_recovered(numax + 1.6 * dnu, numax, dnu, T)
    assert numax_recovered(numax + 1.9 / 100.0, numax, 1e-5, 100.0)   # 2/T wins for short spans


def test_relation_matrix_reproduces_the_sun_and_the_power_laws():
    assert A @ np.zeros(3) + B0 == pytest.approx([LOG_NUMAX_SUN, LOG_DNU_SUN])
    x = np.array([np.log10(1.5), np.log10(80.0), np.log10(4500.0 / TEFF_SUN)])
    numax = NUMAX_SUN * 1.5 * (4500.0 / TEFF_SUN) ** 3.5 / 80.0
    dnu = DNU_SUN * 1.5**0.5 * (4500.0 / TEFF_SUN) ** 3 * 80.0**-0.75
    assert 10 ** (A @ x + B0) == pytest.approx([numax, dnu])
