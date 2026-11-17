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
