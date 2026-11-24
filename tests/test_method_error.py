"""``validation.method_error``: a plane's gradients are recovered from δ on the shifted centres; the exponents' gradients
follow the centred luminosity and temperature; the stratum-weighted mean weights strata by their shares; a Gaussian
term's curvature is its information."""
import numpy as np

from gaia_asteroseismology.validation import method_error as me
from gaia_asteroseismology.validation.population_budget import ELL0, TAU0

OX = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3)
OD = (-0.04, 0.0, 0.04)
OFFSETS = np.array([(ox, od) for ox in OX for od in OD])


def test_a_plane_s_gradients_are_recovered():
    delta = 0.3 + 2e-3 * OFFSETS[:, 0] - 5e-3 * OFFSETS[:, 1] + 1.0 * (np.abs(OFFSETS[:, 0]) > 0.15)   # far points ignored
    gx, gd = me.centre_gradient(OFFSETS, delta)
    assert np.isclose(gx, 2e-3) and np.isclose(gd, -5e-3)


def test_exponent_gradients_follow_the_centred_star():
    g = me.exponent_gradients(1.0, 2.0, ELL0 + 0.5, TAU0 - 0.01)
    assert np.allclose([g["b1"], g["c1"], g["b2"], g["c2"]], [0.5, -0.01, 1.0, -0.02])


def test_the_stratum_mean_weights_by_share():
    values = np.array([1.0, 1.0, 1.0, 10.0])
    strata = np.array([0, 0, 0, 1])
    mean, _ = me.stratum_mean(values, strata, [0.9, 0.1])
    assert np.isclose(mean, 0.9 * 1 + 0.1 * 10)


def test_a_gaussian_term_s_curvature_is_its_information():
    var = 0.02**2 + 0.05**2
    terms = -0.5 * OFFSETS[:, 0] ** 2 / var + 3.0
    assert np.isclose(me.centre_curvature(OFFSETS, terms), 1 / var)
