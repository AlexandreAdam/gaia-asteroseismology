"""Error scale, jitter and the outlier mixture (M5.2)."""
import itertools

import numpy as np
import pytest
from celerite2 import terms
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from gaia_asteroseismology.star_inference.marginal_likelihood import (
    CeleriteSolver,
    DiagonalSolver,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.noise_models import JitterPrior, NoiseModel, fit_noise

KERNEL = terms.SHOTerm(sigma=0.01, rho=40.0, Q=8.0)


def gp_solver(t):
    return lambda var: CeleriteSolver(KERNEL, t, var)


def gp_data(n=60, seed=0, sigma=0.003):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    C = KERNEL.get_value(np.abs(np.subtract.outer(t, t))) + np.eye(n) * sigma**2
    return t, rng.multivariate_normal(np.zeros(n), C), np.full(n, sigma), np.zeros(n, int), rng


def test_gaussian_limit_is_the_marginal_likelihood():
    t, y, s, band, _ = gp_data()
    fit = fit_noise(gp_solver(t), y, s, band, NoiseModel())
    assert fit.log_likelihood == pytest.approx(
        marginal_loglike(CeleriteSolver(KERNEL, t, s**2), y).log_likelihood)
    assert not fit.gamma.any()


def test_error_scale_per_band():
    noise = NoiseModel(error_scale=(1.0, 2.0, 3.0))
    np.testing.assert_allclose(noise.variance([1.0, 1.0, 1.0], [0, 1, 2], jitter=0.5),
                               [1.25, 4.25, 9.25])


def test_mixture_is_exact_for_independent_rows():
    rng = np.random.default_rng(1)
    s = np.full(40, 0.01)
    y = rng.standard_normal(40) * 0.01
    y[[3, 17]] = [0.2, -0.15]
    noise = NoiseModel(outlier_rate=0.05, outlier_scale=10.0)
    fit = fit_noise(DiagonalSolver, y, s, np.zeros(40, int), noise)
    v, o2 = s**2, (10 * s) ** 2
    exact = np.sum(np.logaddexp(np.log(0.95) + multivariate_normal(0, 1).logpdf(y / s) - np.log(s),
                                np.log(0.05) - 0.5 * (y**2 / (v + o2) + np.log(2 * np.pi * (v + o2)))))
    assert fit.log_likelihood == pytest.approx(exact, abs=1e-9)
    assert fit.gamma[3] > 0.99 and fit.gamma[17] > 0.99 and np.median(fit.gamma) < 0.05


def test_mixture_with_a_gp_is_close_to_the_brute_force_sum():
    """n = 9 rows: the exact mixture likelihood sums 2⁹ indicator configurations."""
    t, y, s, band, _ = gp_data(n=9, seed=2)
    y[4] += 0.08
    rate, k = 0.1, 10.0
    noise = NoiseModel(outlier_rate=rate, outlier_scale=k)
    fit = fit_noise(gp_solver(t), y, s, band, noise)
    K = KERNEL.get_value(np.abs(np.subtract.outer(t, t)))
    terms_ = []
    for z in itertools.product([0, 1], repeat=9):
        z = np.array(z)
        var = s**2 + z * (k * s) ** 2
        terms_.append(np.sum(np.where(z, np.log(rate), np.log1p(-rate)))
                      + multivariate_normal(np.zeros(9), K + np.diag(var)).logpdf(y))
    exact = logsumexp(terms_)
    assert abs(fit.log_likelihood - exact) < 0.05, (fit.log_likelihood, exact)
    assert fit.gamma[4] > 0.9


def test_spike_in_a_gp_light_curve_is_found_and_discounted():
    t, y, s, band, _ = gp_data(n=70, seed=3)
    y_spiked = y.copy()
    y_spiked[30] += 12 * s[30]
    gauss, robust = NoiseModel(), NoiseModel(outlier_rate=0.01)
    mix = fit_noise(gp_solver(t), y_spiked, s, band, robust)
    assert mix.gamma[30] > 0.8 and np.sum(mix.gamma > 0.5) == 1
    assert mix.effective_variance[30] > 5 * s[30] ** 2
    # a bigger spike keeps costing the Gaussian model more; the mixture's cost saturates
    def cost(noise, size):
        spiked = y.copy()
        spiked[30] += size * s[30]
        return (fit_noise(gp_solver(t), y, s, band, noise).log_likelihood
                - fit_noise(gp_solver(t), spiked, s, band, noise).log_likelihood)

    growth_gauss = cost(gauss, 40) - cost(gauss, 12)
    growth_mix = cost(robust, 40) - cost(robust, 12)
    assert growth_gauss > 30 and growth_mix < 0.1 * growth_gauss


def test_fixed_gamma_screen_is_close_to_the_em_result():
    t, y, s, band, _ = gp_data(n=50, seed=4)
    y[10] += 0.05
    noise = NoiseModel(outlier_rate=0.02)
    em = fit_noise(gp_solver(t), y, s, band, noise)
    fixed = fit_noise(gp_solver(t), y, s, band, noise, gamma=em.gamma)
    assert fixed.log_likelihood == pytest.approx(em.log_likelihood, abs=1.0)
    np.testing.assert_array_equal(fixed.gamma, em.gamma)


def test_jitter_posterior_finds_the_extra_noise():
    rng = np.random.default_rng(5)
    s = np.full(300, 0.002)
    y = rng.standard_normal(300) * np.hypot(0.002, 0.004)
    prior = JitterPrior.half_normal(0.004)
    fit = fit_noise(DiagonalSolver, y, s, np.zeros(300, int), NoiseModel(jitter=prior))
    assert prior.values[np.argmax(fit.jitter_log_posterior)] == pytest.approx(0.004)
    none = fit_noise(DiagonalSolver, y, s, np.zeros(300, int), NoiseModel())
    assert fit.log_likelihood > none.log_likelihood + 100


def test_jitter_prior():
    p = JitterPrior.half_normal(0.01)
    assert p.values[0] == 0 and np.isclose(logsumexp(p.log_weights), 0)
    assert JitterPrior.none().values.tolist() == [0.0]
    with pytest.raises(ValueError):
        JitterPrior([-1.0], [0.0])
    with pytest.raises(ValueError):
        NoiseModel(outlier_rate=1.0)


def test_relative_jitter_is_a_per_star_error_scale():
    noise = NoiseModel(relative_jitter=True)
    np.testing.assert_allclose(noise.variance([1.0, 2.0], [0, 1], jitter=0.5), [1.25, 5.0])


def test_outlier_floor_widens_the_outlier_component():
    """A row far beyond k sigma is cheaper with a floor on the outlier width."""
    s = np.full(20, 0.002)
    y = np.zeros(20)
    y[3] = 0.5                                     # a foreign flux, 250 sigma
    narrow = fit_noise(DiagonalSolver, y, s, np.zeros(20, int), NoiseModel(outlier_rate=0.02))
    wide = fit_noise(DiagonalSolver, y, s, np.zeros(20, int),
                     NoiseModel(outlier_rate=0.02, outlier_floor=0.3))
    assert wide.log_likelihood > narrow.log_likelihood + 100
