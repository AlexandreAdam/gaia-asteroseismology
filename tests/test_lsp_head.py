"""The LSP in the training data and the head (T1.13; study 62): the simulator's template with an LSP, its prior, θ's
LSP columns through the stream and the stored sets, the head's coordinates, the exact likelihood and prior with the
LSP, the G-only stream, and study 62's run end to end on the laptop."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.amortized.stream import G_ONLY, LSP_ABSENT, PARAMS, draw_stars
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.simulation.waveforms import NestedTemplateSignal

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def test_the_signal_carries_an_lsp_term_and_its_truth():
    base = NestedTemplateSignal(1e-3, 0.05, 0.005, 0.5, 1.0)
    with_lsp = NestedTemplateSignal(1e-3, 0.05, 0.005, 0.5, 1.0, lsp_sigma=0.02, lsp_period=800.0, lsp_quality=4.0)
    assert len(with_lsp.kernel_terms()) == len(base.kernel_terms()) + 1
    assert "lsp_sigma" not in base.truth() and with_lsp.truth()["lsp_period"] == 800.0
    t = np.linspace(0, 1800, 300)
    draw = with_lsp.draw(t, np.zeros(t.size, int), np.random.default_rng(0))
    assert np.std(draw) > 5e-3                                     # the LSP dominates the template's 10⁻³
    with pytest.raises(ValueError):
        NestedTemplateSignal(1e-3, 0.05, 0.005, 0.5, lsp_sigma=-1.0)


def test_the_lsp_prior_keeps_the_templates_draws_and_its_limits():
    a = TemplatePrior().sample(500, np.random.default_rng(1))
    b = TemplatePrior(lsp=True).sample(500, np.random.default_rng(1))
    assert all(np.array_equal(a[k], b[k]) for k in a)            # the template's draws unchanged by the LSP's
    s = TemplatePrior(lsp=True).sample(20000, np.random.default_rng(2))
    assert s["lsp_sigma"].max() <= 1.0 and s["lsp_quality"].min() > 0.5
    core = np.mean((s["lsp_sigma"] > 1e-4) & (s["lsp_sigma"] < 0.5))
    assert 0.75 < core < 0.95                                    # most draws in the core, soft shoulders beyond
    with pytest.raises(ValueError):
        TemplatePrior(lsp=True, lsp_q_range=(0.4, 30.0))


def test_the_stream_carries_the_lsp_and_g_only_stars():
    stars, _, _ = draw_stars(6, np.random.default_rng(3), prior=TemplatePrior(lsp=True), overrides=G_ONLY)
    th = np.stack([s.theta for s in stars])
    assert th.shape[1] == len(PARAMS) and np.all(th[:, PARAMS.index("lsp_sigma")] > 0)
    assert all(np.all(s.values[:, 2] == 1) for s in stars)                    # G rows only
    plain, _, _ = draw_stars(3, np.random.default_rng(3))
    for k, v in LSP_ABSENT.items():
        assert all(s.theta[PARAMS.index(k)] == v for s in plain)


def test_the_head_coordinates_round_trip_with_the_lsp():
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP, ParameterSpace
    prior = TemplatePrior(lsp=True)
    space = ParameterSpace.from_prior(TEMPLATE_G_LSP, prior)
    stars, _, _ = draw_stars(8, np.random.default_rng(4), prior=prior, overrides=G_ONLY)
    th = jnp.asarray(np.stack([s.theta for s in stars]))
    back = space.inverse(space.forward(th))
    for n in TEMPLATE_G_LSP:
        np.testing.assert_allclose(np.asarray(back[n]), np.asarray(th[:, PARAMS.index(n)]), rtol=1e-6)
    assert np.all(np.isfinite(np.asarray(space.log_jacobian(th))))
    with pytest.raises(ValueError):
        ParameterSpace.from_prior(TEMPLATE_G_LSP, TemplatePrior())           # no LSP coordinates without lsp=True


@pytest.mark.slow
def test_the_exact_likelihood_sees_the_lsp():
    """On G-only stars drawn with an LSP: with the LSP's term the truth is far likelier than the same θ without its LSP
    for the loudest LSP, and a negligible σ_L gives the template's likelihood."""
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import stream_rng, theta_by_source
    from gaia_asteroseismology.observations.hdf5_files import lightcurves_from_exchange
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    from gaia_asteroseismology.validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        exchange_attrs,
    )
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    cfg = ChallengeConfig.calibrated(n_stars=8, epoch_library=lib, signal_prior=TemplatePrior(lsp=True), bands=(0,),
                                     outlier_rate=0.0)
    ch = draw_challenge(cfg, stream_rng(7, "validation", 0))
    lcf = lightcurves_from_exchange(ch.sources, ch.rows, exchange_attrs())
    theta = theta_by_source(ch.truth)
    pairs = [(star_data(lc, src, instrument=InstrumentModel(), bands=("G",)), theta[int(src.source_id)])
             for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True) if lc.t.size >= 20]
    s, t = max(pairs, key=lambda p: p[1][PARAMS.index("lsp_sigma")] / np.median(p[0].sigma))
    off = t.copy()
    off[PARAMS.index("lsp_sigma")] = 1e-7
    ll = exact.log_likelihood([s], np.stack([t, off])[None], chunk=2, lsp=True)[0]
    plain = exact.log_likelihood([s], off[None, None], chunk=1)[0, 0]
    assert ll[0] - ll[1] > 10 and abs(ll[1] - plain) < 1e-3


def _exact_prior_cases():
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP
    prior = TemplatePrior(lsp=True)
    stars, _, _ = draw_stars(4, np.random.default_rng(5), prior=prior, overrides=G_ONLY)
    th = np.stack([s.theta for s in stars])
    lp = np.asarray(exact.log_prior(th, np.full(4, 4500.0), TEMPLATE_G_LSP, prior))
    over = th.copy()
    over[:, PARAMS.index("lsp_sigma")] = 2.0                                    # above σ_L's cap
    lp_over = np.asarray(exact.log_prior(over, np.full(4, 4500.0), TEMPLATE_G_LSP, prior))
    return lp, lp_over


def test_the_exact_prior_with_the_lsp():
    lp, lp_over = _exact_prior_cases()
    assert np.all(np.isfinite(lp)) and np.all(np.isneginf(lp_over))
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP
    with pytest.raises(ValueError, match="lsp=True"):
        exact.log_prior(np.zeros((1, len(PARAMS))) + 1.0, np.array([4500.0]), TEMPLATE_G_LSP, TemplatePrior())


def test_old_stored_sets_read_as_without_an_lsp(tmp_path):
    from gaia_asteroseismology.amortized.loader import heldout_stars
    from gaia_asteroseismology.tasks import Run, Stage, run_index
    run = Run("old", (Stage("lib", "epoch-library", {"n_positions": 50, "seed": 1}),
                      Stage("set", "training-set", {"n_stars": 4, "seed": 2, "split": "validation",
                                                    "library_stage": "lib", "prior": "t1-v1"}, depends_on=("lib",))))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path / "old", force=True)
    shard = tmp_path / "old" / "set" / "shard_0000"
    import h5py
    with h5py.File(shard / "params.h5", "a") as h5:                     # as a set drawn before the LSP
        for k in LSP_ABSENT:
            del h5["params"][k]
    stars = heldout_stars(shard)
    assert stars and all(s.theta[PARAMS.index("lsp_sigma")] == 0 for s in stars)


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_study_62_validates():
    from gaia_asteroseismology.tasks import validate_run
    study = load("62_template_lsp_head.py")
    for local in (False, True):
        validate_run(study.run(local=local))
    train = study.run().stage("train")
    assert train.config["lsp"] and train.config["g_only"] and train.config["template"]
    assert study.run().stage("validation-lsp").config["g_only"] is True
    assert study.run().stage("train-more").depends_on == ("train",)


@pytest.mark.slow
def test_study_62_trains_a_tiny_head(tmp_path):
    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP
    from gaia_asteroseismology.tasks import run_index
    run = load("62_template_lsp_head.py").run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path / "head", force=True)
    model, header = ck.load_portable(tmp_path / "head" / "train" / "model_00.eqx")
    assert model.space.names == TEMPLATE_G_LSP
