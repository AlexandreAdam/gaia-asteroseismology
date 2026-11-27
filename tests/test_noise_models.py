"""The star's jitter and the outlier mixture, with the instrument as an input (M5.2, M5.3)."""
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    DiagonalSolver,
    GPSolver,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.noise_models import JitterPrior, StarNoise
from gaia_asteroseismology.star_inference.signal_models import sho_term
from gaia_asteroseismology.star_inference.star_likelihood import fit_noise

KERNEL = sho_term(0.01, 1 / 40.0, 8.0)


def gp_solver(t):
    return lambda var: GPSolver(KERNEL, t, var)


def gp_data(n=60, seed=0, sigma=0.003):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    C = np.asarray(KERNEL(t, t)) + np.eye(n) * sigma**2
    return t, rng.multivariate_normal(np.zeros(n), C), np.full(n, sigma), np.zeros(n, int), rng


def test_gaussian_limit_is_the_marginal_likelihood():
    t, y, s, band, _ = gp_data()
    fit = fit_noise(gp_solver(t), y, s, band)
    assert fit.log_likelihood == pytest.approx(
        marginal_loglike(GPSolver(KERNEL, t, s**2), y).log_likelihood)
    assert not fit.gamma.any()


def test_excess_adds_to_the_instrument_variance():
    base = InstrumentModel(jitter=0.5).noise_variance([1.0, 2.0, 3.0], [0, 1, 2])
    np.testing.assert_allclose(StarNoise().variance(base, [1.0, 2.0, 3.0], jitter=0.5),
                               [1.5, 4.5, 9.5])


def test_mixture_is_exact_for_independent_rows():
    rng = np.random.default_rng(1)
    s = np.full(40, 0.01)
    y = rng.standard_normal(40) * 0.01
    y[[3, 17]] = [0.2, -0.15]
    inst = InstrumentModel(outlier_rate=0.05, outlier_scale=10.0)
    fit = fit_noise(DiagonalSolver, y, s, np.zeros(40, int), instrument=inst)
    v, o2 = s**2, (10 * s) ** 2
    exact = np.sum(np.logaddexp(np.log(0.95) + multivariate_normal(0, 1).logpdf(y / s) - np.log(s),
                                np.log(0.05) - 0.5 * (y**2 / (v + o2) + np.log(2 * np.pi * (v + o2)))))
    assert fit.log_likelihood == pytest.approx(exact, abs=1e-9)
    assert fit.gamma[3] > 0.99 and fit.gamma[17] > 0.99 and np.median(fit.gamma) < 0.05


@pytest.mark.slow
def test_mixture_with_a_gp_is_close_to_the_brute_force_sum():
    """n = 9 rows: the exact mixture likelihood sums 2⁹ indicator configurations."""
    t, y, s, band, _ = gp_data(n=9, seed=2)
    y[4] += 0.08
    rate, k = 0.1, 10.0
    inst = InstrumentModel(outlier_rate=rate, outlier_scale=k)
    fit = fit_noise(gp_solver(t), y, s, band, instrument=inst)
    K = np.asarray(KERNEL(t, t))
    terms_ = []
    for z in itertools.product([0, 1], repeat=9):
        z = np.array(z)
        var = s**2 + z * (k * s) ** 2
        terms_.append(np.sum(np.where(z, np.log(rate), np.log1p(-rate)))
                      + multivariate_normal(np.zeros(9), K + np.diag(var)).logpdf(y))
    exact = logsumexp(terms_)
    assert abs(fit.log_likelihood - exact) < 3e-4, (fit.log_likelihood, exact)   # measured 1.3 × 10⁻⁴ (model book B4)
    assert fit.gamma[4] > 0.9


@pytest.mark.slow
def test_spike_in_a_gp_light_curve_is_found_and_discounted():
    t, y, s, band, _ = gp_data(n=70, seed=3)
    y_spiked = y.copy()
    y_spiked[30] += 12 * s[30]
    gauss, robust = InstrumentModel(), InstrumentModel(outlier_rate=0.01)
    mix = fit_noise(gp_solver(t), y_spiked, s, band, instrument=robust)
    assert mix.gamma[30] > 0.8 and np.sum(mix.gamma > 0.5) == 1
    assert mix.effective_variance[30] > 5 * s[30] ** 2
    # a bigger spike keeps costing the Gaussian model more; the mixture's cost saturates
    def cost(noise, size):
        spiked = y.copy()
        spiked[30] += size * s[30]
        return (fit_noise(gp_solver(t), y, s, band, instrument=noise).log_likelihood
                - fit_noise(gp_solver(t), spiked, s, band, instrument=noise).log_likelihood)

    growth_gauss = cost(gauss, 40) - cost(gauss, 12)
    growth_mix = cost(robust, 40) - cost(robust, 12)
    assert growth_gauss > 30 and growth_mix < 0.1 * growth_gauss


@pytest.mark.slow
def test_fixed_gamma_screen_is_close_to_the_em_result():
    t, y, s, band, _ = gp_data(n=50, seed=4)
    y[10] += 0.05
    inst = InstrumentModel(outlier_rate=0.02)
    em = fit_noise(gp_solver(t), y, s, band, instrument=inst)
    fixed = fit_noise(gp_solver(t), y, s, band, instrument=inst, gamma=em.gamma)
    assert fixed.log_likelihood == pytest.approx(em.log_likelihood, abs=1.0)
    np.testing.assert_array_equal(fixed.gamma, em.gamma)


def test_jitter_posterior_finds_the_extra_noise():
    rng = np.random.default_rng(5)
    s = np.full(300, 0.002)
    y = rng.standard_normal(300) * np.hypot(0.002, 0.004)
    prior = JitterPrior.half_normal(0.004)
    fit = fit_noise(DiagonalSolver, y, s, np.zeros(300, int), StarNoise(jitter=prior))
    assert prior.values[np.argmax(fit.jitter_log_posterior)] == pytest.approx(0.004)
    none = fit_noise(DiagonalSolver, y, s, np.zeros(300, int))
    assert fit.log_likelihood > none.log_likelihood + 100


def test_jitter_prior():
    p = JitterPrior.half_normal(0.01)
    assert p.values[0] == 0 and np.isclose(logsumexp(p.log_weights), 0)
    assert JitterPrior.none().values.tolist() == [0.0]
    with pytest.raises(ValueError):
        JitterPrior([-1.0], [0.0])
    with pytest.raises(ValueError):
        InstrumentModel(outlier_rate=1.0)


def test_relative_jitter_is_a_per_star_error_scale():
    noise = StarNoise(relative_jitter=True)
    np.testing.assert_allclose(noise.variance(np.array([1.0, 4.0]), [1.0, 2.0], jitter=0.5),
                               [1.25, 5.0])


def test_outlier_floor_widens_the_outlier_component():
    """A row far beyond k sigma is cheaper with a floor on the outlier width."""
    s = np.full(20, 0.002)
    y = np.zeros(20)
    y[3] = 0.5                                     # a foreign flux, 250 sigma
    narrow = fit_noise(DiagonalSolver, y, s, np.zeros(20, int),
                       instrument=InstrumentModel(outlier_rate=0.02))
    wide = fit_noise(DiagonalSolver, y, s, np.zeros(20, int),
                     instrument=InstrumentModel(outlier_rate=0.02, outlier_floor=0.3))
    assert wide.log_likelihood > narrow.log_likelihood + 100


def test_drift_input_and_bad_epochs_need_times():
    from gaia_asteroseismology.simulation.systematics import SharedDrift
    rng = np.random.default_rng(6)
    t = np.sort(rng.uniform(1700, 3700, 60))
    s = np.full(60, 0.002)
    drift = SharedDrift.draw(rng, rms=0.01, timescale=200.0)
    y = drift.evaluate(t, np.zeros(60, int)) + rng.standard_normal(60) * 0.002
    band = np.zeros(60, int)
    corrected = fit_noise(DiagonalSolver, y, s, band, instrument=InstrumentModel(drift=drift), t=t)
    raw = fit_noise(DiagonalSolver, y, s, band)
    assert corrected.log_likelihood > raw.log_likelihood + 100
    with pytest.raises(ValueError, match="times"):
        fit_noise(DiagonalSolver, y, s, band, instrument=InstrumentModel(drift=drift))


def test_rows_in_a_bad_epoch_are_more_readily_outliers():
    s = np.full(40, 0.002)
    t = np.arange(40.0)
    y = np.zeros(40)
    y[10] = 0.01                                    # a 5-sigma excursion
    plain = fit_noise(DiagonalSolver, y, s, np.zeros(40, int), t=t,
                      instrument=InstrumentModel(outlier_rate=0.01))
    flagged = fit_noise(DiagonalSolver, y, s, np.zeros(40, int), t=t,
                        instrument=InstrumentModel(outlier_rate=0.01, bad_epochs=[[9.5, 10.5]]))
    assert flagged.gamma[10] > plain.gamma[10]


def test_instrument_jitter_enters_the_likelihood():
    rng = np.random.default_rng(7)
    s = np.full(300, 0.002)
    y = rng.standard_normal(300) * np.hypot(0.002, 0.004)
    band = np.zeros(300, int)
    right = fit_noise(DiagonalSolver, y, s, band, instrument=InstrumentModel(jitter=0.004))
    none = fit_noise(DiagonalSolver, y, s, band)
    assert right.log_likelihood > none.log_likelihood + 100


def test_student_outlier_mixture_is_exact_for_independent_rows():
    """A Student-t outlier component (``outlier_dof``): with independent rows the EM's likelihood is the sum of the
    rows' mixture densities, t_ν for the outliers."""
    from scipy.stats import t as student
    rng = np.random.default_rng(5)
    s = np.full(40, 0.01)
    y = rng.standard_normal(40) * 0.01
    y[[3, 17]] = [58.0, -0.5]                     # a foreign transit 58 times the flux, and a milder one
    for nu in (1.0, 4.0):
        inst = InstrumentModel(outlier_rate=0.05, outlier_scale=10.0, outlier_dof=nu)
        fit = fit_noise(DiagonalSolver, y, s, np.zeros(40, int), instrument=inst)
        v, o2 = s**2, (10 * s) ** 2
        exact = np.sum(np.logaddexp(np.log(0.95) + multivariate_normal(0, 1).logpdf(y / s) - np.log(s),
                                    np.log(0.05) + student(nu, scale=np.sqrt(v + o2)).logpdf(y)))
        assert fit.log_likelihood == pytest.approx(exact, rel=1e-9)
        assert fit.gamma[3] > 0.99 and fit.kappa[3] < 1e-3          # the far row: an outlier, weight near 0


@pytest.mark.slow
def test_a_cauchy_outlier_stops_costing_as_it_grows():
    """In a GP light curve, a row tens of times the flux: under a Gaussian outlier component its cost grows as its
    square, under a Cauchy one as its logarithm (study 35's star 23, lab notebook A29)."""
    t, y, s, band, _ = gp_data(n=25, seed=6)

    def cost(dof, size):
        spiked = y.copy()
        spiked[12] += size
        inst = InstrumentModel(outlier_rate=0.01, outlier_floor=0.1, outlier_dof=dof)
        return (fit_noise(gp_solver(t), y, s, band, instrument=inst).log_likelihood
                - fit_noise(gp_solver(t), spiked, s, band, instrument=inst).log_likelihood)

    assert cost(np.inf, 50.0) > 1e4                                  # the Gaussian: ~ (50 / 0.1)² / 2
    assert cost(1.0, 50.0) < 25 and cost(1.0, 50.0) - cost(1.0, 5.0) < 6   # the Cauchy: ~ 2 log(50 / 5)


def test_fixed_gamma_and_kappa_reproduce_the_em_with_a_cauchy():
    t, y, s, band, _ = gp_data(n=25, seed=7)
    y[10] += 30.0
    inst = InstrumentModel(outlier_rate=0.02, outlier_floor=0.1, outlier_dof=1.0)
    em = fit_noise(gp_solver(t), y, s, band, instrument=inst)
    fixed = fit_noise(gp_solver(t), y, s, band, instrument=inst, gamma=em.gamma, kappa=em.kappa)
    assert fixed.log_likelihood == pytest.approx(em.log_likelihood, abs=1.0)


@pytest.mark.slow
def test_robust_start_flags_the_far_rows_and_the_em_agrees_from_either_start():
    """The robust start (each band's marginal mixture) marks rows far from their band's bulk as outliers before the first
    Gaussian step; on a star with a GP signal and two outliers, the EM from either start reaches the same likelihood."""
    from gaia_asteroseismology.star_inference.star_likelihood import robust_start
    t, y, s, _, _ = gp_data(80, seed=3)
    y = np.asarray(y).copy()
    y[[10, 50]] += [0.5, -0.3]                       # far outside the signal's ±0.01
    band = np.zeros(80, int)
    inst = InstrumentModel(outlier_rate=0.02, outlier_scale=10.0, outlier_dof=1.0)
    g0, k0 = robust_start(y, s**2, band, np.asarray(inst.outlier_variance(s)), np.full(80, 0.02), np.ones(80))
    assert g0[10] > 0.99 and g0[50] > 0.99 and np.median(g0) < 0.05 and k0[10] < 0.1
    make = gp_solver(t)
    zero = fit_noise(make, y, s, band, instrument=inst)
    robust = fit_noise(make, y, s, band, instrument=inst, start="robust")
    assert float(robust.log_likelihood) == pytest.approx(float(zero.log_likelihood), abs=1e-3)
    assert robust.gamma[10] > 0.99 and robust.gamma[50] > 0.99
