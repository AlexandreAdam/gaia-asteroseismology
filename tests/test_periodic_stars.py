"""Unflagged variables tested against the noise model (``star_inference.periodic_stars``)."""
import numpy as np
import pytest
from test_noise_star_fit import THETA, stars

from gaia_asteroseismology.star_inference import noise_star_fit as nsf
from gaia_asteroseismology.star_inference import periodic_stars as pst

FREQ = np.linspace(0.01, 2.0, 2000)


def test_f_is_the_sinusoids_generalised_least_squares_f_test():
    """F* equals the dense F test of [1, cos, sin] against [1] under S at the best frequency, and is blind to the
    star's scale λ."""
    rng = np.random.default_rng(0)
    s = nsf.simulate(stars(rng, 1, n=60), THETA, 8.0, 0.0, 100.0, rng)[0]
    (i, Pi, beta, m, d), = nsf.projections([s], THETA, 8.0)
    F, period = pst.strongest(s["t"], Pi, beta, m, d, FREQ)
    S = nsf._cov(nsf._complete(THETA, False, 8.0), nsf.Chunk([s], [0]), False)[0][0]
    Si = np.linalg.inv(S)
    t, y = s["t"], s["y"]

    def chi2(X):
        b = np.linalg.solve(X.T @ Si @ X, X.T @ Si @ y)
        r = y - X @ b
        return r @ Si @ r
    one = np.ones((t.size, 1))
    full = np.column_stack([one, np.cos(2 * np.pi * t / period), np.sin(2 * np.pi * t / period)])
    c0, c1 = chi2(one), chi2(full)
    assert m == pytest.approx(c0, rel=1e-8)
    assert F == pytest.approx(((c0 - c1) / 2) / (c1 / (t.size - 3)), rel=1e-6)
    big = {**s, "y": 3.0 * s["y"]}
    (_, Pi3, beta3, m3, d3), = nsf.projections([big], THETA, 8.0)
    assert pst.strongest(t, Pi3, beta3, m3, d3, FREQ)[0] == pytest.approx(F, rel=1e-8)


def test_a_planted_period_is_found_and_the_model_alone_mostly_is_not():
    """A 3 d sinusoid of 3 ppt on noise drawn from the model is periodic at its period; of the model's own draws
    about α are."""
    rng = np.random.default_rng(1)
    ss = nsf.simulate(stars(rng, 120, n=70), THETA, 8.0, 0.0, 100.0, rng)
    f_cut, f_null = pst.threshold(ss, THETA, 8.0, 100.0, rng, 0.05, FREQ)
    assert np.mean(f_null > f_cut) == pytest.approx(0.05, abs=0.01)
    planted = [{**s, "y": s["y"] + 3e-3 * np.sin(2 * np.pi * s["t"] / 3.0)} for s in ss[:20]]
    found = pst.search(planted, THETA, 8.0, FREQ)
    assert np.mean(found["f_star"] > f_cut) >= 0.9
    assert np.median(found["period"]) == pytest.approx(3.0, rel=0.01)
