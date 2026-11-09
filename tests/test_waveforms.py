"""Signals by variability class (design M4, D2)."""
import math

import numpy as np
import pytest

from gaia_asteroseismology.simulation import waveforms as wf
from gaia_asteroseismology.stars.solar_like import SolarLikeStar

COMMON = {"variability_class", "numax", "dnu", "amplitude", "frequency", "Q", "ratio_BP",
          "ratio_RP"}


def signals():
    return [
        wf.SolarLikeSignal(SolarLikeStar(numax=0.05, amp=0.01, Q=20.0)),
        wf.SHOSignal(sigma=0.02, frequency=0.03, Q=500.0),
        wf.SinusoidSignal(frequencies=(0.02, 0.07), amplitudes=(0.01, 0.004), phases=(0.3, 1.0)),
        wf.LongPeriodSignal(sigma=0.05, period=200.0, sinusoid_frequency=1 / 330,
                            sinusoid_amplitude=0.1),
        wf.ConstantSignal(),
    ]


def transit_rows(n=40, seed=0):
    """Rows of n transits in G, BP, RP, as a Gaia light curve has them."""
    t = np.sort(np.random.default_rng(seed).uniform(1700, 3700, n))
    return np.repeat(t, 3), np.tile([0, 1, 2], n)


@pytest.mark.parametrize("signal", signals(), ids=lambda s: s.variability_class)
def test_protocol_truth_and_classes(signal):
    assert isinstance(signal, wf.Signal)
    assert signal.variability_class in wf.CLASSES
    truth = signal.truth()
    assert COMMON <= set(truth)
    assert all(k in COMMON or k.startswith(signal.variability_class) for k in truth)


@pytest.mark.parametrize("signal", signals(), ids=lambda s: s.variability_class)
def test_rows_of_a_transit_scale_by_the_band_ratios(signal):
    t, band = transit_rows()
    y = signal.draw(t, band, np.random.default_rng(1)).reshape(-1, 3)
    r = signal.band_ratio
    np.testing.assert_allclose(y[:, 1], r[1] * y[:, 0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(y[:, 2], r[2] * y[:, 0], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("signal", signals(), ids=lambda s: s.variability_class)
def test_draws_at_any_epochs(signal):
    rng = np.random.default_rng(2)
    assert signal.draw(np.zeros(0), np.zeros(0, int), rng).shape == (0,)
    t = np.array([3.0, 1.0, 2.0, 1.0])            # unsorted, a repeated time
    y = signal.draw(t, np.zeros(4, int), rng)
    assert y.shape == (4,) and np.all(np.isfinite(y)) and y[1] == y[3]


@pytest.mark.parametrize("signal", [s for s in signals() if hasattr(s, "kernel")],
                         ids=lambda s: s.variability_class)
def test_gaussian_process_draws_match_the_kernel(signal):
    """Empirical variance and lag covariance over many draws equal k(0) and k(τ)."""
    if signal.variability_class == "long_period":         # test the GP part alone
        signal = wf.LongPeriodSignal(sigma=signal.sigma, period=signal.period, Q=signal.Q)
    t = np.array([0.0, 7.0, 25.0])
    rng = np.random.default_rng(3)
    y = np.array([signal.draw(t, np.zeros(3, int), rng) for _ in range(6000)])
    k = signal.kernel().get_value(t - t[0])
    np.testing.assert_allclose(np.var(y[:, 0]), signal.variance, rtol=0.06)
    assert math.isclose(k[0], signal.variance, rel_tol=1e-9)
    cov = np.mean(y[:, 0] * y[:, 1:].T, axis=1)
    np.testing.assert_allclose(cov, k[1:], atol=0.06 * signal.variance)


def test_sinusoid_formula_and_truth():
    s = wf.SinusoidSignal(frequencies=0.05, amplitudes=0.02, phases=0.5)
    t = np.linspace(0, 100, 7)
    np.testing.assert_allclose(s.draw(t, np.zeros(7, int)), 0.02 * np.sin(2 * np.pi * 0.05 * t + 0.5))
    truth = s.truth()
    assert truth["Q"] == math.inf and truth["frequency"] == 0.05 and math.isnan(truth["numax"])


def test_long_period_adds_the_sinusoid():
    gp_only = wf.LongPeriodSignal(sigma=0.05, period=200.0)
    both = wf.LongPeriodSignal(sigma=0.05, period=200.0, sinusoid_frequency=0.01,
                               sinusoid_amplitude=0.1, sinusoid_phase=0.2)
    t = np.linspace(0, 300, 11)
    band = np.zeros(11, int)
    diff = both.draw(t, band, np.random.default_rng(4)) - gp_only.draw(t, band, np.random.default_rng(4))
    np.testing.assert_allclose(diff, 0.1 * np.sin(2 * np.pi * 0.01 * t + 0.2), atol=1e-12)


def test_solar_like_truth_from_the_star():
    star = SolarLikeStar(numax=0.05, amp=0.01, Q=20.0)
    truth = wf.SolarLikeSignal(star).truth()
    assert truth["numax"] == 0.05 and truth["dnu"] == star.dnu and truth["Q"] == 20.0


def test_constant_is_zero():
    t, band = transit_rows()
    assert not np.any(wf.ConstantSignal().draw(t, band))


@pytest.mark.parametrize("make", [
    lambda: wf.SHOSignal(0.01, 0.02, 10.0, band_ratio=(2.0, 1.0, 1.0)),
    lambda: wf.SHOSignal(0.01, -0.02, 10.0),
    lambda: wf.SinusoidSignal(frequencies=(0.1, 0.2), amplitudes=(0.1,), phases=(0.0, 0.0)),
    lambda: wf.LongPeriodSignal(0.01, 100.0, sinusoid_amplitude=0.1),
])
def test_invalid_parameters_raise(make):
    with pytest.raises(ValueError):
        make()
