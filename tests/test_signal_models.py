"""Signal models of the evidence classes (M5.4c; the model and the code, Chapter B2; design M5 D10)."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gaia_asteroseismology.simulation import waveforms as wf
from gaia_asteroseismology.star_inference import signal_models as sm
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    DiagonalSolver,
    gaussian_loglike,
)
from gaia_asteroseismology.star_inference.signal_models import kernel_values
from gaia_asteroseismology.stars.solar_like import SolarLikeStar

TAU = np.linspace(0.0, 400.0, 17)


def closed_form(sigma, nu, gamma, tau=TAU):
    a, b = np.pi * gamma, 2 * np.pi * nu
    sinc = tau * np.sinc(b * tau / np.pi)          # sin(b τ)/b
    return sigma**2 * np.exp(-a * tau) * (np.cos(b * tau) + a * sinc)


@pytest.mark.parametrize("nu, gamma", [(0.05, 0.002), (0.01, 0.03), (0.02, 0.0), (0.0, 0.01)],
                         ids=["resolved", "broad", "coherent", "red-noise"])
def test_mode_kernel_is_the_closed_form_everywhere(nu, gamma):
    k = kernel_values(sm.mode_kernel(2e-3, nu, gamma), TAU)
    np.testing.assert_allclose(k, closed_form(2e-3, nu, gamma), rtol=1e-7, atol=1e-14)


def test_mode_kernel_is_continuous_at_the_coherent_edge():
    np.testing.assert_allclose(kernel_values(sm.mode_kernel(2e-3, 0.02, 1e-9), TAU),
                               kernel_values(sm.mode_kernel(2e-3, 0.02, 0.0), TAU), rtol=1e-5,
                               atol=1e-15)


@pytest.mark.parametrize("nu, gamma", [(0.05, 0.002), (0.02, 0.0), (0.0, 0.01)])
def test_one_mode_equals_the_simulators_mode(nu, gamma):
    model = kernel_values(sm.MODELS["mode"].kernel((nu, gamma), 3e-3), TAU)
    sim = wf.ModeSignal(3e-3, nu, gamma).kernel().get_value(TAU)      # celerite, the simulator's
    # 1e-9 apart: the coherent edge at Γ_coh, and celerite's ~5e-10 σ² at Q = ½ (tinygp is exact)
    np.testing.assert_allclose(model, sim, rtol=1e-8, atol=1e-14)


def test_solar_like_equals_the_simulators_star():
    """The class is parametrised by the central mode's linewidth Γ = νmax / Q."""
    numax, amp, Q, c = 0.04, 2e-3, 25.0, 0.93
    sim = wf.SolarLikeSignal(SolarLikeStar(numax=numax, amp=amp, Q=Q, dnu_factor=c))
    model = sm.MODELS["solar_like"]
    k = kernel_values(model.kernel((numax, c, numax / Q), amp), TAU)
    np.testing.assert_allclose(k, sim.kernel().get_value(TAU), rtol=1e-9)
    assert model.variance_per_sigma2 * amp**2 == pytest.approx(sim.variance)
    assert sim.truth()["linewidth"] == pytest.approx(numax / Q)


def test_models_are_the_simulators_classes_and_variances_per_sigma2():
    assert set(sm.MODELS) == set(wf.CLASSES)
    assert sm.MODELS["constant"].kernel((), 1.0) is None
    k0 = kernel_values(sm.MODELS["mode"].kernel((0.03, 0.001), 2.0), 0.0)
    assert float(k0[0]) == pytest.approx(4.0)


def dense_loglike(kernel, t, band, sigma, ratio, y):
    r = np.asarray(ratio)[band]
    K = np.asarray(kernel(t, t)) * np.outer(r, r)
    return multivariate_normal(np.zeros(t.size), K + np.diag(sigma**2)).logpdf(y)


@pytest.mark.parametrize("name, theta", [("mode", (0.05, 0.002)), ("mode", (0.02, 0.0)),
                                         ("mode", (0.0, 0.01)), ("solar_like", (0.05, 1.0, 0.002))])
@pytest.mark.slow
def test_solver_factory_gives_the_multiband_likelihood(name, theta):
    rng = np.random.default_rng(1)
    tj = np.sort(rng.uniform(0, 1900, 30))
    t, band = np.repeat(tj, 3), np.tile([0, 1, 2], 30)
    sigma = rng.uniform(2e-3, 5e-3, t.size)
    y = rng.normal(0, 4e-3, t.size)
    ratio = (1.0, 1.4, 0.8)
    model = sm.MODELS[name]
    solver = sm.solver_factory(model, theta, 3e-3, t, band, ratio)(sigma**2)
    assert float(gaussian_loglike(solver, y)) == pytest.approx(
        dense_loglike(model.kernel(theta, 3e-3), t, band, sigma, ratio, y), abs=1e-8)


def test_constant_solver_is_white_noise():
    assert sm.solver_factory(sm.MODELS["constant"], (), 0.0, [0.0], [0]) is DiagonalSolver


def test_validity_for_building_grids():
    mode, solar = sm.MODELS["mode"], sm.MODELS["solar_like"]
    assert mode.valid((0.02, 0.0)) and mode.valid((0.0, 0.01))
    assert not mode.valid((0.0, 0.0)) and not mode.valid((-0.1, 0.01))
    assert not solar.valid((0.01, 1.0, 0.0))
    assert not solar.valid((1e-4, 50.0, 1e-5))          # a side mode below zero frequency


@pytest.mark.slow
def test_jit_vmap_and_grad_through_a_class_likelihood():
    import jax
    rng = np.random.default_rng(3)
    tj = np.sort(rng.uniform(0, 1900, 25))
    t, band = np.repeat(tj, 3), np.tile([0, 1, 2], 25)
    sigma = np.full(t.size, 3e-3)
    y = rng.normal(0, 4e-3, t.size)

    def loglike(gamma):
        make = sm.solver_factory(sm.MODELS["mode"], (0.05, gamma), 3e-3, t, band, (1.0, 1.4, 0.8))
        return gaussian_loglike(make(sigma**2), y)

    gammas = np.array([1e-3, 2e-3, 4e-3])
    batched = jax.jit(jax.vmap(loglike))(gammas)
    np.testing.assert_allclose(batched, [float(loglike(g)) for g in gammas], rtol=1e-12)
    h = 1e-7
    fd = (float(loglike(2e-3 + h)) - float(loglike(2e-3 - h))) / (2 * h)
    assert float(jax.grad(loglike)(2e-3)) == pytest.approx(fd, rel=1e-5)
