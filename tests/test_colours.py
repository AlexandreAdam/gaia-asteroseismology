"""A giant's Gaia colour from its temperature (T1.2; lab notebook A30): the calibration of Mucciarelli, Bellazzini &
Massari (2021), its inverse, the scatter, the reddening, and the simulator's use of it."""
import numpy as np
import pytest

from gaia_asteroseismology.stars.colours import (
    CALIBRATED_COLOUR,
    COOL_SCATTER,
    SCATTER,
    band_offsets,
    colour_of_teff,
    coolest_calibrated,
    draw_colour,
    teff_of_colour,
)


def test_the_relation_and_its_inverse():
    c = np.linspace(*CALIBRATED_COLOUR, 50)
    np.testing.assert_allclose(colour_of_teff(teff_of_colour(c)), c, atol=1e-10)
    assert np.all(np.diff(teff_of_colour(c)) < 0)                         # redder is cooler
    assert 3850 < coolest_calibrated() < 4000                              # (G_BP − G_RP)₀ = 1.81 at solar metallicity
    t = np.array([3300.0, 3600.0])                                         # extrapolated, still monotonic and redder
    assert np.all(colour_of_teff(t) > CALIBRATED_COLOUR[1]) and colour_of_teff(t[0]) > colour_of_teff(t[1])


@pytest.mark.parametrize("teff, sd", [(4500.0, SCATTER), (3500.0, COOL_SCATTER)])
def test_the_scatter_widens_where_the_relation_is_extrapolated(teff, sd):
    rng = np.random.default_rng(1)
    pairs = np.array([draw_colour(teff, rng) for _ in range(4000)])
    observed, intrinsic = pairs[:, 0], pairs[:, 1]
    assert np.all(observed >= intrinsic)                                    # reddening only reddens
    back = teff_of_colour(intrinsic)
    assert abs(back.mean() - teff) < 0.05 * sd and abs(back.std() / sd - 1) < 0.1


def test_the_bands_follow_the_colour():
    g, bp, rp = band_offsets(2.0)
    assert g == 0 and bp - rp == pytest.approx(2.0) and bp > 0 > rp
    assert band_offsets(1.3)[1] == pytest.approx(0.6)                       # the earlier fixed colour's split


def test_the_calibrated_preset_draws_colours_from_temperature():
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge
    ch = draw_challenge(ChallengeConfig.calibrated(n_stars=60), np.random.default_rng(3))
    colour, teff = np.asarray(ch.sources["bp_rp"]), 10 ** np.asarray(ch.truth["log_teff"]) * 5777.0
    assert colour.std() > 0.1 and np.corrcoef(colour, teff)[0, 1] < -0.6     # scatter and reddening dilute it
    fixed = draw_challenge(ChallengeConfig(n_stars=10), np.random.default_rng(3))
    np.testing.assert_allclose(fixed.sources["bp_rp"], 1.3)
