"""Tests for star_inference/ spectral tools: frequency grids, NUFFT periodograms against direct sums, bandpowers."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import (
    band_templates,
    bandpower_fisher,
    dirty_periodogram,
    expected_periodogram,
    frequency_grid,
    window_function,
)

RNG = np.random.default_rng(4)
T_EPOCHS = np.sort(RNG.uniform(0.0, 2000.0, 70))
Y = np.sin(2 * np.pi * 0.013 * T_EPOCHS) + 0.3 * RNG.standard_normal(T_EPOCHS.size)
WEIGHTS = RNG.uniform(0.5, 2.0, T_EPOCHS.size)


def direct_power(t, c, f):
    return np.abs(np.exp(2j * np.pi * np.outer(f, t)) @ c) ** 2


def test_frequency_grid_step_and_range():
    f = frequency_grid(1000.0)
    assert f[0] == 1e-3 and f[-1] < 0.4
    assert np.allclose(np.diff(f), 1.0 / (5 * 1000.0))


@pytest.mark.parametrize("weights", [None, WEIGHTS])
def test_window_function_matches_direct_sum(weights):
    f, W = window_function(T_EPOCHS, 0.2, oversample=4, weights=weights)
    w = np.ones(T_EPOCHS.size) if weights is None else weights
    expected = direct_power(T_EPOCHS - T_EPOCHS.mean(), w, f) / w.sum() ** 2
    assert W[0] == pytest.approx(1.0)
    assert np.allclose(W, expected, rtol=1e-6, atol=1e-12)


def test_dirty_periodogram_matches_direct_sum_and_peaks_at_the_signal():
    f, P = dirty_periodogram(T_EPOCHS, Y, 0.05, oversample=10, weights=WEIGHTS)
    yc = Y - np.sum(WEIGHTS * Y) / WEIGHTS.sum()
    expected = direct_power(T_EPOCHS - T_EPOCHS.mean(), WEIGHTS * yc, f) / WEIGHTS.sum() ** 2
    assert np.allclose(P, expected, rtol=1e-6, atol=1e-12)
    assert abs(f[np.argmax(P)] - 0.013) < 1.0 / 2000.0


def test_expected_periodogram_of_white_noise_is_flat():
    sigma2 = 0.7
    f = np.linspace(0.01, 0.2, 9)
    E = expected_periodogram(T_EPOCHS, sigma2 * np.eye(T_EPOCHS.size), f)
    assert np.allclose(E, sigma2 / T_EPOCHS.size)


def test_bandpower_fisher_is_symmetric_positive_definite():
    t = T_EPOCHS[:40]
    Qs = band_templates(t, np.geomspace(1e-3, 0.3, 5), lambda f: 1.0 / f)
    F = bandpower_fisher(Qs, 0.1)
    assert F.shape == (4, 4) and np.allclose(F, F.T)
    assert np.all(np.linalg.eigvalsh(F) > 0)
