"""The outlier mixture's exact likelihood (star_inference.mixture_check): enumeration, importance sampling, and the EM."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel  # noqa: E402
from gaia_asteroseismology.star_inference.marginal_likelihood import GPSolver  # noqa: E402
from gaia_asteroseismology.star_inference.mixture_check import exact_mixture_loglike  # noqa: E402
from gaia_asteroseismology.star_inference.signal_models import sho_term  # noqa: E402
from gaia_asteroseismology.star_inference.star_likelihood import fit_noise  # noqa: E402


def data(n, seed, spike=None):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1000, n))
    kernel = sho_term(5e-3, 1 / 60, 8.0)
    K = np.asarray(kernel(t, t))
    s = np.full(n, 2e-3)
    y = rng.multivariate_normal(np.zeros(n), K + np.diag(s**2))
    if spike is not None:
        y[spike] += 0.03
    return t, y, s, kernel


@pytest.mark.slow
def test_importance_sampling_agrees_with_enumeration():
    t, y, s, kernel = data(11, 0, spike=5)
    inst = InstrumentModel(outlier_rate=0.05, outlier_scale=10.0)
    make = lambda var: GPSolver(kernel, t, var)                                     # noqa: E731
    v, ov, rate = s**2, np.asarray(inst.outlier_variance(s)), np.asarray(inst.outlier_rates(11, t))
    full = exact_mixture_loglike(make, y, v, ov, rate)
    fit = fit_noise(make, y, s, np.zeros(11, int), instrument=inst)
    sampled = exact_mixture_loglike(make, y, v, ov, rate, gamma=np.asarray(fit.gamma), key=jax.random.PRNGKey(0),
                                    n_draws=4096, enumerate_below=0)
    assert full["method"] == "enumeration" and sampled["method"] == "importance"
    assert sampled["log_likelihood"] == pytest.approx(full["log_likelihood"], abs=0.02) and sampled["ess"] > 500
    assert abs(float(fit.log_likelihood) - full["log_likelihood"]) < 0.1                # the EM, close at n = 11


@pytest.mark.slow
def test_a_realistic_light_curve_is_measured():
    t, y, s, kernel = data(150, 1, spike=40)
    inst = InstrumentModel(outlier_rate=0.005, outlier_scale=10.0)
    make = lambda var: GPSolver(kernel, t, var)                                     # noqa: E731
    fit = fit_noise(make, y, s, np.zeros(150, int), instrument=inst)
    out = exact_mixture_loglike(make, y, s**2, np.asarray(inst.outlier_variance(s)),
                                np.asarray(inst.outlier_rates(150, t)), gamma=np.asarray(fit.gamma),
                                key=jax.random.PRNGKey(1), n_draws=1024)
    assert out["method"] == "importance" and out["ess"] > 100 and np.isfinite(out["log_likelihood"])
    assert abs(float(fit.log_likelihood) - out["log_likelihood"]) < 1.0


def test_student_outlier_reference_matches_the_closed_form_for_independent_rows():
    """With independent rows (no signal) a Student-t outlier mixture's likelihood is the sum of each row's mixture of a
    Gaussian and a t: the importance-sampled reference must reproduce it."""
    from scipy.stats import norm
    from scipy.stats import t as student

    from gaia_asteroseismology.star_inference.marginal_likelihood import DiagonalSolver
    rng = np.random.default_rng(7)
    n = 40
    s = np.full(n, 0.01)
    y = rng.standard_normal(n) * 0.01
    y[[3, 17, 30]] = [58.0, -0.5, 0.2]                       # a foreign transit, a milder outlier, a borderline row
    for nu in (1.0, 4.0):
        inst = InstrumentModel(outlier_rate=0.05, outlier_scale=10.0, outlier_dof=nu)
        fit = fit_noise(DiagonalSolver, y, s, np.zeros(n, int), instrument=inst)
        v, o2 = s**2, (10 * s) ** 2
        closed = np.sum(np.logaddexp(np.log(0.95) + norm(0, s).logpdf(y),
                                     np.log(0.05) + student(nu, scale=np.sqrt(v + o2)).logpdf(y)))
        ref = exact_mixture_loglike(DiagonalSolver, y, v, o2, np.full(n, 0.05), gamma=np.asarray(fit.gamma),
                                    kappa=np.asarray(fit.kappa), out_dof=nu, key=jax.random.PRNGKey(int(nu)),
                                    n_draws=4096)
        assert ref["method"] == "importance" and ref["ess"] > 300
        assert ref["log_likelihood"] == pytest.approx(closed, abs=0.05)
