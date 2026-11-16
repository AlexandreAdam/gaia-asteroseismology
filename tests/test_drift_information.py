"""A star's Fisher information on the drift (star_inference.drift_information) against dense matrices."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from gaia_asteroseismology.star_inference.drift_information import (  # noqa: E402
    drift_columns,
    drift_information,
    per_frequency,
)
from gaia_asteroseismology.star_inference.marginal_likelihood import DiagonalSolver  # noqa: E402
from gaia_asteroseismology.star_inference.multiband import MultibandSolver  # noqa: E402
from gaia_asteroseismology.star_inference.signal_models import mode_kernel  # noqa: E402


def rows(seed=0, m=40):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, 2000, m))
    t = np.repeat(times, 3)
    band = np.tile([0, 1, 2], m)
    sigma = np.full(t.size, 2e-3)
    X = np.stack([(band == b).astype(float) for b in range(3)], axis=1)
    return t, band, sigma, X, np.full(3, 1e-2)


def test_information_matches_dense():
    t, band, sigma, X, lam = rows()
    ratio = (1.0, 1.4, 0.8)
    kernel = mode_kernel(5e-3, 0.02, 0.002)
    solver = MultibandSolver(kernel, t, band, sigma, ratio)
    f = np.array([1 / 500, 1 / 50, 1 / 10])
    B = drift_columns(t, band, f, bands=(0, 1))
    r = np.asarray(ratio)[band]
    S = np.outer(r, r) * np.asarray(kernel(t, t)) + np.diag(sigma**2) + X @ np.diag(lam) @ X.T
    dense = B.T @ np.linalg.solve(S, B)
    assert np.allclose(np.asarray(drift_information(solver, B, X, lam)), dense, rtol=1e-6, atol=1e-6 * dense.max())
    assert per_frequency(dense, 3, 2).shape == (2, 3)


def test_a_loud_signal_hides_the_drift_and_a_faint_one_does_not():
    """One band only (in several, the other bands predict the signal through the known band ratios). Sparse epochs:
    a signal well above the noise hides a drift at every frequency, as its value at one epoch is poorly predicted
    from the others; one well below the noise leaves the information of a quiet star."""
    t, band, sigma, X, lam = rows(1)
    keep = band == 0
    t, band, sigma, X, lam = t[keep], band[keep], sigma[keep], X[keep][:, :1], lam[:1]
    f = np.array([1 / 1000, 1 / 50, 1 / 5])
    B = drift_columns(t, band, f)
    quiet = per_frequency(drift_information(DiagonalSolver(sigma**2), B, X, lam), 3)[0]

    def info(amplitude):
        return per_frequency(drift_information(MultibandSolver(mode_kernel(amplitude, 1 / 50, 1 / 500), t, band,
                                                               sigma), B, X, lam), 3)[0]
    loud, faint = info(2e-2), info(2e-4)
    assert np.all(loud <= quiet * (1 + 1e-9)) and np.all(loud < 0.1 * quiet)
    assert np.all(faint > 0.9 * quiet)


def test_the_band_ratio_law_and_its_scatter():
    from gaia_asteroseismology.stars.band_ratios import draw_ratio, ratio_law
    law = ratio_law([3500.0, 4000.0, 5000.0])
    assert np.allclose(law[:, 0], 1.0) and np.all((law[:, 1] > 1.15) & (law[:, 1] < 1.3))
    assert np.all((law[:, 2] > 0.75) & (law[:, 2] < 0.85))
    rng = np.random.default_rng(0)
    draws = np.array([draw_ratio(4000.0, rng, 0.15) for _ in range(4000)])
    assert np.allclose(np.std(np.log(draws[:, 1:] / ratio_law(4000.0)[1:]), axis=0), 0.15, atol=0.01)
