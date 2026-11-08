"""Tests for likelihoods/ and inference/: grids against direct computations, priors, posteriors."""
import celerite2
import numpy as np
import pytest
from celerite2 import terms

from gaia_asteroseismology.inference import (
    grid_posterior,
    lognormal_prior,
    loguniform_prior,
    map_frequency,
)
from gaia_asteroseismology.likelihoods import (
    gp_loglike_grid,
    gp_loglike_grid_2d,
    large_separation_loglike_scan,
    nuisance_matrix,
    sinusoid_loglike_grid,
)

RNG = np.random.default_rng(11)
T = np.sort(RNG.uniform(0.0, 2000.0, 80))
FOV = RNG.integers(1, 3, T.size)
PSI = RNG.uniform(-np.pi, np.pi, T.size)
SIGMA = 0.3
F_TRUE = 0.021
Y = np.sin(2 * np.pi * F_TRUE * T + 0.4) + SIGMA * RNG.standard_normal(T.size)
FREQS = np.linspace(0.005, 0.05, 400)


def least_squares_chi2(t, y, sigma, design):
    w = 1.0 / sigma
    beta, *_ = np.linalg.lstsq(design * w, y * w, rcond=None)
    return np.sum(((y - design @ beta) * w) ** 2)


@pytest.mark.parametrize("with_systematics", [False, True])
def test_sinusoid_profile_matches_least_squares(with_systematics):
    X = nuisance_matrix(FOV, PSI) if with_systematics else np.ones((T.size, 1))
    f = np.array([0.0123, F_TRUE, 0.037])
    grid = sinusoid_loglike_grid(T, Y, SIGMA, f, X=X)
    chi2_null = least_squares_chi2(T, Y, SIGMA, X)
    for fk, value in zip(f, grid, strict=True):
        full = np.column_stack([X, np.cos(2 * np.pi * fk * T), np.sin(2 * np.pi * fk * T)])
        assert value == pytest.approx(0.5 * (chi2_null - least_squares_chi2(T, Y, SIGMA, full)),
                                      rel=1e-8)


def test_sinusoid_grid_peaks_at_the_signal_and_profiles_offsets_exactly():
    grid = sinusoid_loglike_grid(T, Y, SIGMA, FREQS)
    assert abs(FREQS[np.argmax(grid)] - F_TRUE) < 2e-4
    X = nuisance_matrix(FOV)
    shifted = Y + np.where(FOV == 1, 0.5, -0.2)       # per-FoV offsets, profiled out by X
    assert np.allclose(sinusoid_loglike_grid(T, shifted, SIGMA, FREQS, X=X),
                       sinusoid_loglike_grid(T, Y, SIGMA, FREQS, X=X))


def test_gp_grid_matches_a_direct_celerite_evaluation():
    f, Q = np.array([F_TRUE]), 20.0
    value = gp_loglike_grid(T, Y, SIGMA, f, Qs=(Q,))[0]
    yc = Y - Y.mean()
    a = np.sqrt(max(np.var(yc) - SIGMA**2, 0.25 * SIGMA**2))
    gp = celerite2.GaussianProcess(terms.SHOTerm(sigma=a, rho=1.0 / F_TRUE, Q=Q))
    gp.compute(T, diag=np.full(T.size, SIGMA**2))
    ll0 = -0.5 * np.sum(yc**2 / SIGMA**2 + np.log(2 * np.pi * SIGMA**2))
    assert value == pytest.approx(gp.log_likelihood(yc) - ll0, rel=1e-10)


def test_gp_grid_peaks_near_the_signal():
    grid = gp_loglike_grid(T, Y, SIGMA, FREQS)
    assert abs(FREQS[np.argmax(grid)] - F_TRUE) < 1e-3


def test_two_dimensional_grid_reduces_to_the_scan_and_the_template_grid():
    f = np.array([0.02, 0.03])
    factors = np.array([0.95, 1.0, 1.05])
    grid2d, best_q = gp_loglike_grid_2d(T, Y, SIGMA, f, factors, Qs=(8.0, 40.0))
    assert grid2d.shape == (2, 3) and best_q.dtype == np.int8
    template = gp_loglike_grid(T, Y, SIGMA, f, Qs=(8.0, 40.0), model="seismic")
    assert np.allclose(grid2d[:, 1], template)
    scan = large_separation_loglike_scan(T, Y, SIGMA, 0.02, factors, Qs=(8.0, 40.0))
    yc = Y - Y.mean()
    ll0 = -0.5 * np.sum(yc**2 / SIGMA**2 + np.log(2 * np.pi * SIGMA**2))
    assert np.allclose(scan - ll0, grid2d[0])


def test_lognormal_prior_is_a_density_in_frequency():
    f = np.geomspace(1e-4, 10.0, 20001)
    p = np.exp(lognormal_prior(f, 0.02, 0.2))
    mass = np.trapezoid(p, f)
    s = 0.2 * np.log(10)
    assert mass == pytest.approx(np.sqrt(2 * np.pi) * s, rel=1e-4)   # unnormalised log-normal
    assert np.allclose(np.diff(loguniform_prior(f)), np.diff(-np.log(f)))


def test_grid_posterior_is_normalised_and_map_is_its_maximum():
    loglike = sinusoid_loglike_grid(T, Y, SIGMA, FREQS)
    logprior = loguniform_prior(FREQS)
    p = grid_posterior(FREQS, loglike, logprior)
    assert np.trapezoid(p, FREQS) == pytest.approx(1.0)
    assert map_frequency(FREQS, loglike, logprior) == FREQS[np.argmax(p)]
