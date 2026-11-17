"""Woodbury marginal likelihood and the exact multiband reduction, against dense matrices (M5.1)."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gaia_asteroseismology.star_inference.marginal_likelihood import (
    GPSolver,
    Solver,
    gaussian_loglike,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.multiband import MultibandSolver
from gaia_asteroseismology.star_inference.signal_models import sho_term

KERNEL = sho_term(0.01, 1 / 40.0, 8.0) + sho_term(0.005, 1 / 300.0, 1 / np.sqrt(2))


def dense_kernel(t1, t2):
    return np.asarray(KERNEL(np.asarray(t1, float), np.asarray(t2, float)))


def multiband_rows(n_transit=40, seed=0, drop=0.2):
    """Rows of G/BP/RP at shared times, some bands missing, rows shuffled."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, 2000, n_transit))
    t = np.repeat(times, 3)
    band = np.tile([0, 1, 2], n_transit)
    keep = rng.random(t.size) > drop
    keep[::3] = True                                   # every transit keeps G
    t, band = t[keep], band[keep]
    sigma = np.array([0.003, 0.006, 0.005])[band] * rng.uniform(0.8, 1.2, t.size)
    perm = rng.permutation(t.size)
    return t[perm], band[perm], sigma[perm], rng


def dense_cov(t, band, sigma, ratio):
    r = np.asarray(ratio)[band]
    return np.outer(r, r) * dense_kernel(t, t) + np.diag(sigma**2)


def test_gp_solver_matches_dense():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 1000, 60))              # tinygp's quasiseparable solver: sorted
    s = np.full(60, 0.004)
    solver = GPSolver(KERNEL, t, s**2)
    C = dense_kernel(t, t) + np.diag(s**2)
    y = rng.multivariate_normal(np.zeros(60), C)
    assert isinstance(solver, Solver)
    np.testing.assert_allclose(solver.apply_inverse(y), np.linalg.solve(C, y), rtol=1e-8)
    assert solver.log_det == pytest.approx(np.linalg.slogdet(C)[1], rel=1e-10)
    assert gaussian_loglike(solver, y) == pytest.approx(
        multivariate_normal(np.zeros(60), C).logpdf(y), rel=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("ratio", [(1.0, 1.0, 1.0), (1.0, 1.4, 0.8), (1.0, 0.0, 2.0)])
def test_multiband_reduction_is_exact(ratio):
    t, band, sigma, rng = multiband_rows()
    C = dense_cov(t, band, sigma, ratio)
    y = rng.multivariate_normal(np.zeros(t.size), C)
    mb = MultibandSolver(KERNEL, t, band, sigma, ratio)
    assert mb.log_det == pytest.approx(np.linalg.slogdet(C)[1], rel=1e-10)
    np.testing.assert_allclose(mb.apply_inverse(y), np.linalg.solve(C, y), rtol=1e-7, atol=1e-6)
    V = rng.standard_normal((t.size, 4))
    np.testing.assert_allclose(mb.apply_inverse(V), np.linalg.solve(C, V), rtol=1e-7, atol=1e-6)
    exact = multivariate_normal(np.zeros(t.size), C).logpdf(y)
    assert mb.loglike(y) == pytest.approx(exact, rel=1e-10)
    assert gaussian_loglike(mb, y) == pytest.approx(exact, rel=1e-10)


def test_one_band_is_the_ordinary_gp():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 1000, 50))
    s = np.full(50, 0.004)
    y = rng.standard_normal(50) * 0.01
    mb = MultibandSolver(KERNEL, t, np.zeros(50, int), s)
    single = GPSolver(KERNEL, t, s**2)
    assert float(mb.loglike(y)) == pytest.approx(float(gaussian_loglike(single, y)), rel=1e-12)
    y_hat, tau2, chi2 = mb.reduced(y)
    np.testing.assert_allclose(y_hat, y)
    assert chi2 == pytest.approx(0.0, abs=1e-6)


def test_combined_value_is_the_weighted_mean_of_scaled_bands():
    t = np.array([5.0, 5.0, 5.0])
    mb = MultibandSolver(KERNEL, t, [0, 1, 2], [0.01, 0.02, 0.02], ratio=(1.0, 2.0, 0.5))
    y = np.array([1.0, 2.0, 0.5])                 # exactly r_b * 1
    y_hat, tau2, chi2 = mb.reduced(y)
    assert y_hat[0] == pytest.approx(1.0) and chi2 == pytest.approx(0.0, abs=1e-9)
    assert tau2[0] == pytest.approx(1 / (1e4 + 4 / 4e-4 + 0.25 / 4e-4))


@pytest.mark.slow
@pytest.mark.parametrize("prior", ["diag", "full"])
def test_woodbury_matches_dense(prior):
    t, band, sigma, rng = multiband_rows(seed=3)
    ratio = (1.0, 1.4, 0.8)
    psi = rng.uniform(0, 2 * np.pi, t.size)
    X = np.column_stack([np.cos(2 * psi), np.sin(2 * psi), np.cos(4 * psi), (band == 1) * 1.0,
                         (band == 2) * 1.0])
    lam = np.array([1e-4, 1e-4, 4e-5, 1e-2, 1e-2])
    if prior == "full":
        A = rng.standard_normal((5, 5)) * 0.003
        lam = np.diag(lam) + A @ A.T
    C = dense_cov(t, band, sigma, ratio)
    L = np.diag(lam) if np.ndim(lam) == 1 else lam
    y = rng.multivariate_normal(np.zeros(t.size), C + X @ L @ X.T)
    for solver in (MultibandSolver(KERNEL, t, band, sigma, ratio),):
        res = marginal_loglike(solver, y, X, lam)
        exact = multivariate_normal(np.zeros(t.size), C + X @ L @ X.T).logpdf(y)
        assert res.log_likelihood == pytest.approx(exact, rel=1e-9)
        # posterior of the coefficients: mean Λ Xᵀ (C + XΛXᵀ)⁻¹ y
        S = C + X @ L @ X.T
        np.testing.assert_allclose(res.coefficient_mean, L @ X.T @ np.linalg.solve(S, y),
                                   rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(res.coefficient_cov,
                                   L - L @ X.T @ np.linalg.solve(S, X @ L), rtol=1e-6, atol=1e-12)


def test_no_columns_is_the_plain_likelihood():
    rng = np.random.default_rng(4)
    t = np.sort(rng.uniform(0, 1000, 30))
    solver = GPSolver(KERNEL, t, np.full(30, 1e-5))
    y = rng.standard_normal(30) * 0.01
    assert marginal_loglike(solver, y).log_likelihood == pytest.approx(gaussian_loglike(solver, y))


def test_broad_prior_tends_to_the_profile_plus_occam_term():
    """As Λ grows, log p(y) + ½ log det Λ converges: the Occam penalty of each column is ½ log Λ."""
    rng = np.random.default_rng(5)
    t = np.sort(rng.uniform(0, 1000, 40))
    solver = GPSolver(KERNEL, t, np.full(40, 1e-5))
    X = np.ones((40, 1))
    y = 0.02 + rng.standard_normal(40) * 0.003
    vals = [marginal_loglike(solver, y, X, [v]).log_likelihood + 0.5 * np.log(v)
            for v in (1e2, 1e4, 1e6)]
    assert abs(vals[1] - vals[2]) < 1e-3


def test_bad_prior_raises():
    solver = GPSolver(KERNEL, np.arange(5.0), np.ones(5))
    with pytest.raises(ValueError):
        marginal_loglike(solver, np.zeros(5), np.ones((5, 2)), [1.0, -1.0])
