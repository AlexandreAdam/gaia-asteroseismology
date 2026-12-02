"""The exact likelihood at the head's draws and the training prior's density (amortized.exact; M10.4h)."""
import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from gaia_asteroseismology.amortized import exact  # noqa: E402
from gaia_asteroseismology.amortized.parameters import ONE_MODE, TEMPLATE  # noqa: E402
from gaia_asteroseismology.amortized.stream import PARAMS, stream_rng, theta_by_source  # noqa: E402
from gaia_asteroseismology.observations.hdf5_files import lightcurves_from_exchange  # noqa: E402
from gaia_asteroseismology.simulation.epoch_library import build_epoch_library  # noqa: E402
from gaia_asteroseismology.simulation.template_prior import TemplatePrior  # noqa: E402
from gaia_asteroseismology.star_inference.evidence_pipeline import star_data  # noqa: E402
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel  # noqa: E402
from gaia_asteroseismology.star_inference.signal_models import NestedTemplate  # noqa: E402
from gaia_asteroseismology.validation.self_challenge import (  # noqa: E402
    ChallengeConfig,
    draw_challenge,
    exchange_attrs,
)


@pytest.fixture(scope="module")
def stars():
    """Four calibrated one-mode stars, read as the pipeline reads them, with the preset's outlier rate."""
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    cfg = ChallengeConfig.calibrated(n_stars=6, epoch_library=lib, signal_prior=TemplatePrior(shape_range=(0.0, 0.0)))
    ch = draw_challenge(cfg, stream_rng(5, "validation", 0))
    lcf = lightcurves_from_exchange(ch.sources, ch.rows, exchange_attrs())
    theta = theta_by_source(ch.truth)
    inst = InstrumentModel(outlier_rate=cfg.outlier_rate)
    out = [(star_data(lc, src, instrument=inst), theta[int(src.source_id)], src.Teff)
           for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True) if lc.t.size >= 10]
    return out[:4]


@pytest.mark.slow
def test_the_batched_likelihood_is_the_pipelines(stars):
    rng = np.random.default_rng(1)
    theta = np.array([[t * np.r_[np.exp(0.3 * rng.normal(size=3)), 1, 1, np.exp(0.1 * rng.normal(size=2)), 1, 1, 1]
                       for _ in range(3)] for _, t, _ in stars])          # each star's truth, perturbed: 3 draws
    ll = exact.log_likelihood([s for s, _, _ in stars], theta, chunk=2)
    assert ll.shape == (len(stars), 3) and np.all(np.isfinite(ll))
    for k, (s, _, _) in enumerate(stars):
        for n in range(3):
            th = dict(zip(PARAMS, theta[k, n], strict=True))
            one = dataclasses.replace(s, ratio=(1.0, th["ratio_bp"], th["ratio_rp"]))
            ref = float(one.loglike(NestedTemplate(), (th["frequency"], th["linewidth"], th["shape"],
                                                       th["dnu_factor"]), th["amplitude"]))
            assert ll[k, n] == pytest.approx(ref, abs=1e-6)


@pytest.mark.slow
def test_a_batch_mixing_blend_mixtures_is_each_star_s(stars):
    """Audit F6: one star with its blend mixture, the others without, in one batch; each equals its own likelihood."""
    from gaia_asteroseismology.star_inference.star_likelihood import BlendMixture
    s0 = stars[0][0]
    mask = np.zeros(s0.X.shape[1], bool)
    mask[-12:] = True                                                     # twelve of its harmonic columns
    mixed = [dataclasses.replace(s0, blend=BlendMixture(mask, np.log([0.9, 0.08, 0.02]),
                                                        np.array([0.0, 5e-4, 3e-3]) ** 2))] + [s for s, _, _ in stars[1:]]
    theta = np.array([[t] for _, t, _ in stars])
    ll = exact.log_likelihood(mixed, theta, chunk=1)
    for k, s in enumerate(mixed):
        th = dict(zip(PARAMS, theta[k, 0], strict=True))
        one = dataclasses.replace(s, ratio=(1.0, th["ratio_bp"], th["ratio_rp"]))
        ref = float(one.loglike(NestedTemplate(), (th["frequency"], th["linewidth"], th["shape"], th["dnu_factor"]),
                                th["amplitude"]))
        assert ll[k, 0] == pytest.approx(ref, abs=1e-6)


@pytest.mark.slow
def test_the_truth_is_likelier_than_a_far_draw(stars):
    s, t, _ = max(stars, key=lambda x: x[1][0] / np.median(x[0].sigma))                 # the loudest star
    far = t.copy()
    far[PARAMS.index("frequency")] *= 3.0
    ll = exact.log_likelihood([s], np.stack([t, far])[None])
    assert ll[0, 0] > ll[0, 1]


def test_the_prior_is_normalized():
    """The box prior (``edges="box"``) on its ranges; the soft prior's normalization is tested in test_parameters."""
    prior = TemplatePrior(shape_range=(0.0, 0.0), edges="box")
    base = np.array([1e-3, 0.05, 0.005, 0.0, 1.0, 1.2, 0.8])

    def integral(name, grid):
        th = np.repeat(base[None], grid.size, 0)
        th[:, PARAMS.index(name)] = grid
        lp = np.asarray(exact.log_prior(th, 4000.0, (name,), prior))
        return np.trapezoid(np.exp(np.where(np.isfinite(lp), lp, -np.inf)), grid)

    assert integral("amplitude", np.geomspace(1e-5, 0.3, 400_001)) == pytest.approx(1.0, abs=1e-3)
    assert integral("frequency", np.geomspace(1e-3, 0.5, 400_001)) == pytest.approx(1.0, abs=1e-3)
    assert integral("linewidth", np.geomspace(0.05 / 1e4, 0.05 / 0.5, 400_001)) == pytest.approx(1.0, abs=1e-3)
    assert integral("ratio_bp", np.linspace(0.3, 4.0, 400_001)) == pytest.approx(1.0, abs=1e-4)
    th = base.copy()
    th[0] = 0.5                                                                       # A beyond the prior's range
    assert np.isneginf(exact.log_prior(th, 4000.0, ONE_MODE, prior))
    assert np.isfinite(exact.log_prior(base, 4000.0, TEMPLATE))
    soft = TemplatePrior(shape_range=(0.0, 0.0))
    th[0] = 0.45                                                                      # in the soft shoulder
    assert np.isfinite(exact.log_prior(th, 4000.0, ONE_MODE, soft))
    th[0] = 0.6                                                                       # past the amplitude's cap
    assert np.isneginf(exact.log_prior(th, 4000.0, ONE_MODE, soft))


def test_weights_and_assembly():
    draws = {"amplitude": np.full((2, 3), 1e-3), "frequency": np.full((2, 3), 0.05),
             "linewidth": np.full((2, 3), 0.005), "ratio_bp": np.full((2, 3), 1.2), "ratio_rp": np.full((2, 3), 0.8)}
    theta = exact.assemble(draws)
    assert theta.shape == (2, 3, len(PARAMS)) and np.all(theta[..., PARAMS.index("shape")] == 0)
    assert np.all(theta[..., PARAMS.index("lsp_sigma")] == 0)                    # no LSP where the head has none
    lw = exact.importance_log_weights(np.zeros((2, 3)), np.array([[0.0, -np.inf, 1.0]] * 2), np.ones((2, 3)))
    assert np.isneginf(lw[0, 1]) and lw[0, 2] == 0.0


@pytest.mark.slow
def test_a_fresh_model_is_checked_end_to_end(stars):
    """The whole check on a tiny untrained model: the weights are finite where the draws are inside the prior."""
    from gaia_asteroseismology.amortized.benchmarks import matched
    from gaia_asteroseismology.amortized.encoder import EncoderConfig
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.score import HeadConfig
    from gaia_asteroseismology.amortized.stream import tokens
    model = build_posterior(EncoderConfig(width=16, depth=1, heads=2, summary=8),
                            HeadConfig(parameters=ONE_MODE, sde=matched("cosine", 1e-5), width=16, blocks=1),
                            jax.random.PRNGKey(0), TemplatePrior(shape_range=(0.0, 0.0)))
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    cfg = ChallengeConfig.calibrated(n_stars=6, epoch_library=lib, signal_prior=TemplatePrior(shape_range=(0.0, 0.0)))
    ch = draw_challenge(cfg, stream_rng(5, "validation", 0))
    lcf = lightcurves_from_exchange(ch.sources, ch.rows, exchange_attrs())
    th = theta_by_source(ch.truth)
    pairs = [(lc, src) for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True) if lc.t.size >= 10][:2]
    toks = [tokens(lc, src, th[int(src.source_id)]) for lc, src in pairs]
    inst = InstrumentModel(outlier_rate=cfg.outlier_rate)
    data = [star_data(lc, src, instrument=inst) for lc, src in pairs]
    out = exact.check(model, toks, data, jax.random.PRNGKey(1), n_draws=8, steps=4, method="heun", chunk=4)
    assert out["log_w"].shape == (2, 8) and out["theta"].shape == (2, 8, len(PARAMS))
    inside = np.isfinite(np.asarray(exact.log_prior(out["theta"], np.array([[s.Teff] for _, s in pairs]), ONE_MODE)))
    assert np.all(np.isfinite(out["log_w"][inside])) and np.all((out["efficiency"] >= 0) & (out["efficiency"] <= 1))


def a_bright_star_with_outliers(seed=3):
    """A strong mode (rms ≈ 0.1) at S/N ≈ 50 per epoch, with the outlier mixture on: far below its amplitude the
    outlier EM flags most epochs, the regime where it cycled."""
    from gaia_asteroseismology.star_inference.star_likelihood import StarData
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, 75))
    y = 0.15 * np.sin(2 * np.pi * 0.0163 * t) * (1 + 0.3 * rng.normal(size=75)) + 0.002 * rng.normal(size=75)
    inst = InstrumentModel(outlier_rate=0.02, outlier_floor=0.1, outlier_dof=exact.OUTLIER_DOF)
    return StarData(t=t, band=np.zeros(75, int), y=y, sigma=np.full(75, 0.002), instrument=inst)


def test_the_outlier_em_does_not_spike_where_it_used_to_cycle():
    """Lab notebook A40, "The outlier EM's cycles": a two-state cycle stopped at the iteration cap returned a swap
    value tens to hundreds of nats too high at isolated amplitudes. A scan in amplitude must be free of such spikes
    (a point above both neighbours by more than a few nats)."""
    lnA = np.linspace(-8, -4, 400)[340:]
    th = np.zeros((lnA.size, len(PARAMS)))
    th[:, 0], th[:, 1], th[:, 2], th[:, 3], th[:, 4], th[:, 5:7] = np.exp(lnA), 0.0163, 0.0163 / 600, 0.9, 1.0, (1.4, 0.8)
    th[:, 7:] = (0.0, 1e-3, 5.0)                                                 # no LSP
    v = exact.log_likelihood([a_bright_star_with_outliers()], th[None])[0]
    spike = v[1:-1] - np.maximum(v[:-2], v[2:]) - 0.5 * np.abs(v[:-2] - v[2:])
    assert spike.max() < 10
