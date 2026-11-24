"""The giants as their own calibrators (``instrument_fit.short_lag_pairs``, ``short_lag_jitter``, ``zero_lag``): pairs
across Gaia's two fields of view, the jitter recovered through the fields' offset and outlier epochs; on simulated
giants of the training stream, a planted jitter recovered and a fast signal flagged."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference.instrument_fit import (
    LAGS,
    short_lag_jitter,
    short_lag_pairs,
    zero_lag,
)


def synthetic(j, n_stars=300, n_pairs=8, sigma=1.8e-3, eps=0.01, offset=5e-4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_stars):
        t = np.sort(rng.uniform(0, 1500, n_pairs))
        t = np.concatenate([t, t + 0.074])
        fov = np.concatenate([np.ones(n_pairs, int), np.full(n_pairs, 2)])
        y = rng.normal(0, np.sqrt(sigma**2 + j**2), t.size) + np.where(fov == 1, offset * rng.normal(), 0.0)
        bad = rng.random(t.size) < eps
        y[bad] += rng.standard_cauchy(bad.sum()) * 0.05
        out.append(short_lag_pairs(t, y, np.full(t.size, sigma), fov, 0.074))
    return out


def test_pairs_are_oriented_by_field():
    t = np.array([0.0, 0.074, 10.0, 10.074])
    d, s2 = short_lag_pairs(t, np.array([1.0, 0.0, 0.0, 1.0]), np.full(4, 0.1), np.array([1, 2, 2, 1]), 0.074)
    np.testing.assert_allclose(d, [1.0, 1.0])                       # y(FoV 1) − y(FoV 2) both times
    np.testing.assert_allclose(s2, [0.02, 0.02])


@pytest.mark.parametrize("j", [5e-4, 1e-3, 2e-3])
def test_the_jitter_is_recovered_through_offsets_and_outliers(j):
    r = short_lag_jitter(synthetic(j))
    assert r["lo"] * 0.9 < j < r["hi"] * 1.1 and abs(r["j"] / j - 1) < 0.15 and r["eps"] < 0.05


def test_zero_lag_removes_a_growing_signal():
    j0, c = 1e-3, 3e-5
    short = {"j": np.sqrt(j0**2 + c * LAGS[0] ** 2)}
    long = {"j": np.sqrt(j0**2 + c * LAGS[1] ** 2)}
    z = zero_lag(short, long)
    assert z["j"] == pytest.approx(j0, rel=1e-6) and z["c"] == pytest.approx(c, rel=1e-6)


@pytest.mark.slow
def test_simulated_giants_give_the_planted_jitter_and_flag_a_fast_signal():
    from gaia_asteroseismology.amortized.stream import draw_stars
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    lib = build_epoch_library(400, np.random.default_rng(0), split_seed=2026)

    def run(prior, j):
        stars, _, _ = draw_stars(300, np.random.default_rng(1), library=lib, prior=prior, preset="matching_inference",
                                 overrides={"bands": (0,), "error_jitter": j})
        return [short_lag_jitter([short_lag_pairs(s.dt, s.values[:, 0], s.values[:, 1],
                                                  np.where(s.values[:, 5] > 0, 2, 1), lag) for s in stars])
                for lag in LAGS]
    quiet = TemplatePrior(amplitude_range=(1e-7, 2e-7), amplitude_cap=1e-6, period_range=(10.0, 1000.0))
    short, _ = run(quiet, 1e-3)
    assert abs(short["j"] / 1e-3 - 1) < 0.08
    fast, _ = run(TemplatePrior(period_range=(0.3, 1.0)), 1e-3)
    assert fast["eps"] > 0.1                                          # not white: pushed into the outliers
