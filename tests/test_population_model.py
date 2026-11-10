"""The population half of the generative model (design M4, D5, Q6)."""
import numpy as np
import pytest

from gaia_asteroseismology.conventions import microhertz_to_per_day
from gaia_asteroseismology.population_inference import population_model as pm
from gaia_asteroseismology.population_inference.expectation_maximization import e_step
from gaia_asteroseismology.simulation.waveforms import SIMULATED_CLASSES, Signal


@pytest.fixture(scope="module")
def sample():
    model = pm.default_population(class_weights=pm.MISSPECIFIED_CLASS_WEIGHTS)
    return model, model.sample(20000, np.random.default_rng(0))


def test_shapes_classes_and_range(sample):
    model, s = sample
    assert all(np.shape(v)[0] == 20000 for v in s.values())
    freq = [np.mean(s["variability_class"] == c) for c in SIMULATED_CLASSES]
    np.testing.assert_allclose(freq, model.class_probabilities, atol=0.01)
    lo, hi = pm.numax_range_microhertz(model)
    assert 0.02 < lo < hi < 10
    nu = np.median(s["numax"])
    assert microhertz_to_per_day(lo) < nu < microhertz_to_per_day(hi)


def test_amplitude_relation_starts_at_the_kepler_fit(sample):
    rel = pm.AmplitudeRelation()
    one_uhz = microhertz_to_per_day(1.0)
    assert 10 ** rel.mean_log(one_uhz, pm.TEFF_KEPLER_BAND) == pytest.approx(860e-6)
    ratio = 10 ** (rel.mean_log(10 * one_uhz, 5934.0) - rel.mean_log(one_uhz, 5934.0))
    assert ratio == pytest.approx(10 ** -0.71)
    model, s = sample
    r = np.log10(s["amplitude"]) - rel.mean_log(s["numax"], s["teff"])
    assert abs(r.mean()) < 0.005 and abs(r.std() - 0.1) < 0.005
    assert rel.log_prob(10 ** rel.mean_log(one_uhz, 5934.0), one_uhz, 5934.0) == \
        pytest.approx(-np.log(0.1 * np.sqrt(2 * np.pi)))


def test_samples_agree_with_the_inference_model(sample):
    """The EM E-step, given the exact (νmax, Δν), returns calibrated posteriors for the mass and
    the outlier flag of the sampled stars: the simulator and the inference are one model."""
    model, s = sample
    interior = (s["l"] > 2.8) & (s["l"] < 4.0)
    n = int(interior.sum())
    lw = np.zeros((n, 1))
    mu = s["logy"][interior][:, None, :]
    S = np.tile([1e-10, 0.0, 1e-10], (n, 1, 1))
    _, st = e_step(model.hyper, lw, mu, S, s["L_obs"][interior], s["T_obs"][interior],
                   s["M_obs"][interior])
    z = (s["m"][interior] - st[:, 0]) / np.sqrt(st[:, 1] - st[:, 0] ** 2)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1.0) < 0.05
    p_out = st[:, 6]
    assert abs(p_out.mean() - model.hyper.eta) < 0.01
    assert p_out[s["outlier"][interior]].mean() > 0.5 > p_out[~s["outlier"][interior]].mean()


@pytest.mark.parametrize("cls", SIMULATED_CLASSES)
def test_signal_by_class(sample, cls):
    model, s = sample
    j = int(np.flatnonzero(s["variability_class"] == cls)[0])
    star = {k: v[j] for k, v in s.items()}
    sig = model.signal(star, np.random.default_rng(1))
    assert isinstance(sig, Signal) and sig.variability_class == cls
    truth = sig.truth()
    if cls == "solar_like":
        assert truth["numax"] == pytest.approx(star["numax"])
        assert truth["dnu"] == pytest.approx(star["dnu"])
        assert truth["amplitude"] == pytest.approx(star["amplitude"])
    else:
        assert np.isnan(truth["numax"])


def test_class_weights_validated():
    with pytest.raises(ValueError):
        pm.default_population(class_weights={"rr_lyrae": 1.0})
    only = pm.default_population(class_weights={"solar_like": 1.0})
    assert only.class_probabilities[SIMULATED_CLASSES.index("solar_like")] == 1.0
    realistic = pm.default_population()
    assert set(realistic.class_weights) == {"solar_like", "mode", "constant"}


def test_mode_population_draws_the_three_regimes():
    gen = pm.ModePopulation()
    rng = np.random.default_rng(5)
    sigs = [gen.draw(np.log10(2e-3), rng) for _ in range(4000)]
    nu = np.array([g.frequency for g in sigs])
    gam = np.array([g.linewidth for g in sigs])
    coherent, red = gam == 0, nu == 0
    np.testing.assert_allclose([coherent.mean(), red.mean()], gen.fractions[:2], atol=0.02)
    resolved = ~coherent & ~red
    q = np.sqrt((nu[resolved] / gam[resolved]) ** 2 + 0.25)
    assert q.min() >= gen.q_range[0] * (1 - 1e-9) and q.max() <= gen.q_range[1] * (1 + 1e-9)
    period = 1 / nu[~red]
    assert period.min() >= 5.0 and period.max() <= 1000.0
    knee = 1 / (np.pi * gam[red])
    assert knee.min() >= 5.0 and knee.max() <= 1000.0
    r = np.log10([g.sigma for g in sigs]) - np.log10(2e-3)
    assert abs(r.mean()) < 0.02 and abs(r.std() - 0.3) < 0.02
    with pytest.raises(ValueError):
        pm.ModePopulation(fractions=(0.5, 0.5, 0.5))
