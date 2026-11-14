"""The nested template (lab notebook A18; M10.1a): its slices are today's kernels, exactly; the prior's draws are valid."""
import numpy as np
import pytest

from gaia_asteroseismology.simulation.template_prior import PARAMETERS, TemplatePrior
from gaia_asteroseismology.simulation.waveforms import (
    ModeSignal,
    NestedTemplateSignal,
    SolarLikeSignal,
)
from gaia_asteroseismology.star_inference.signal_models import MODELS, NestedTemplate, kernel_values
from gaia_asteroseismology.stars.solar_like import SolarLikeStar, nested_template_variance

TAU = np.concatenate([[0.0], np.geomspace(1e-3, 3000.0, 200)])
CASES = [(0.02, 0.002, 0.8), (0.11, 0.01, 1.05), (0.0035, 0.00005, 0.93), (0.4, 0.3, 1.0)]   # ν_c, Γ, c


def celerite_values(signal, tau=TAU):
    return np.asarray(signal.kernel().get_value(tau))


@pytest.mark.parametrize("nu_c,gamma,c", CASES)
def test_shape_zero_is_the_one_mode_kernel(nu_c, gamma, c):
    """JAX and celerite: s = 0 equals one mode at ν = √(ν_c² − Γ²/4), linewidth Γ, rms A."""
    amp, nu = 0.003, np.sqrt(nu_c**2 - gamma**2 / 4)
    jax_template = kernel_values(NestedTemplate().kernel((nu_c, gamma, 0.0, c), amp), TAU)
    jax_mode = kernel_values(MODELS["mode"].kernel((nu, gamma), amp), TAU)
    np.testing.assert_allclose(jax_template, jax_mode, rtol=1e-12, atol=1e-18)
    sim_template = celerite_values(NestedTemplateSignal(amp, nu_c, gamma, 0.0, c))
    sim_mode = celerite_values(ModeSignal(amp, nu, gamma))
    np.testing.assert_allclose(sim_template, sim_mode, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("nu_c,gamma,c", CASES[:3])
def test_shape_one_is_the_solar_like_kernel(nu_c, gamma, c):
    """JAX and celerite: s = 1 equals the solar-like template at νmax = ν_c, central rms A / √k(0)/σ²."""
    amp = 0.003
    sigma = amp / np.sqrt(nested_template_variance(1.0))
    jax_template = kernel_values(NestedTemplate().kernel((nu_c, gamma, 1.0, c), amp), TAU)
    jax_solar = kernel_values(MODELS["solar_like"].kernel((nu_c, c, gamma), sigma), TAU)
    np.testing.assert_allclose(jax_template, jax_solar, rtol=1e-12, atol=1e-18)
    sim_template = celerite_values(NestedTemplateSignal(amp, nu_c, gamma, 1.0, c))
    sim_solar = celerite_values(SolarLikeSignal(SolarLikeStar(numax=nu_c, amp=sigma, Q=nu_c / gamma, dnu_factor=c)))
    np.testing.assert_allclose(sim_template, sim_solar, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("shape", [0.0, 0.3, 0.7, 1.0])
def test_amplitude_is_the_total_rms(shape):
    signal = NestedTemplateSignal(0.004, 0.05, 0.004, shape, 1.0)
    assert celerite_values(signal, np.zeros(1))[0] == pytest.approx(0.004**2, rel=1e-12)
    jax = kernel_values(NestedTemplate().kernel((0.05, 0.004, shape, 1.0), 0.004), np.zeros(1))
    assert float(jax[0]) == pytest.approx(0.004**2, rel=1e-12)


def test_validity():
    model = NestedTemplate()
    assert model.valid((0.05, 0.01, 0.5, 1.0)) and model.valid((0.05, 0.1, 0.0, 1.0))
    assert not model.valid((0.05, 0.2, 0.0, 1.0))          # ν_c < Γ/2: Q < ½
    assert not model.valid((0.05, 0.01, 1.2, 1.0))
    with pytest.raises(ValueError):
        NestedTemplateSignal(0.01, 0.05, 0.2, 0.0)


def test_prior_draws_are_valid_and_span_their_ranges():
    prior, rng = TemplatePrior(), np.random.default_rng(1)
    theta = prior.sample(20_000, rng)
    assert set(theta) == set(PARAMETERS)
    model = NestedTemplate()
    assert all(model.valid((theta["frequency"][i], theta["linewidth"][i], theta["shape"][i], theta["dnu_factor"][i]))
               for i in range(0, 20_000, 7))
    a = theta["amplitude"]
    assert a.min() < 2e-5 and a.max() > 0.2                # far below Gaia's noise, up to large amplitudes
    assert theta["shape"].min() < 0.01 and theta["shape"].max() > 0.99
    q = theta["frequency"] / theta["linewidth"]
    assert q.min() >= 0.5 and q.max() > 5e3


def test_prior_draws_a_signal_and_a_light_curve():
    rng = np.random.default_rng(2)
    signal = TemplatePrior().draw(rng)
    t = np.sort(rng.uniform(1700, 3600, 60))
    band = np.zeros(60, int)
    y = signal.draw(t, band, rng)
    assert y.shape == (60,) and np.all(np.isfinite(y))
    truth = signal.truth()
    assert truth["variability_class"] == "nested_template" and truth["nested_template_total_rms"] == signal.amplitude
