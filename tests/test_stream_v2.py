"""The v2 training stream (PLAN T1.19 (b); audit F1, F3): each star's jitter, error scatter and outlier rate drawn, the
fitted jitter folded into the tokens as the stage will on DR4, the bad epochs' rows kept; v1's draws unchanged; the
held-out sets restricted to T1's domain; a training started from another's weights."""
import numpy as np
import pytest

from gaia_asteroseismology.amortized.stream import (
    G_ONLY,
    challenge_config,
    draw_stars,
    stream_rng,
    tokens,
)
from gaia_asteroseismology.observations.epochs import Epochs
from gaia_asteroseismology.simulation.star_data import draw_star_data
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig

V2 = ChallengeConfig.calibrated_v2()


def test_v1_draws_and_their_random_stream_are_unchanged():
    """study 62 trains on ``calibrated``: its stream must not move (its train-more runs the installed code)."""
    v1 = ChallengeConfig.calibrated()
    assert v1.jitter_range is None and v1.outlier_rate_range is None and v1.error_factor_range is None
    assert v1.error_row_scatter == 0.0 and v1.jitter_fit_scatter == 0.0 and v1.drop_bad_epoch_rows
    signal = TemplatePrior().draw(np.random.default_rng(0))
    epochs = Epochs(np.linspace(0.0, 2000.0, 60), np.ones(60, int))
    a_rng, b_rng = np.random.default_rng(5), np.random.default_rng(5)
    a = draw_star_data(1, epochs, signal, sigma_g=1e-3, rng=a_rng)
    b = draw_star_data(1, epochs, signal, sigma_g=1e-3, rng=b_rng, error_row_scatter=0.0)
    np.testing.assert_array_equal(a.rows["value"], b.rows["value"])
    assert a_rng.random() == b_rng.random()                                    # the same draws consumed


@pytest.fixture(scope="module")
def drawn():
    return draw_stars(24, stream_rng(9, "validation", 0), prior=TemplatePrior(lsp=True), preset="calibrated_v2",
                      overrides=G_ONLY)


def test_v2_draws_each_stars_instrument(drawn):
    stars, lcf, ch = drawn
    truth = ch.truth
    j, j_fit = np.asarray(truth["error_jitter"]), np.asarray(truth["jitter_fit"])
    assert np.all((j >= V2.jitter_range[0]) & (j <= V2.jitter_range[1])) and np.std(np.log(j)) > 0.5
    assert 0.05 < np.std(np.log(j_fit / j)) < 0.5                                # fitted to ~20 %
    eps = np.asarray(truth["outlier_rate"])
    assert np.all((eps >= V2.outlier_rate_range[0]) & (eps <= V2.outlier_rate_range[1]))
    f = np.asarray(truth["error_factor"])
    assert np.all((f >= 0.5) & (f <= 2.0))
    err = np.asarray(ch.rows["error"])[np.asarray(ch.rows["source_id"]) == ch.rows["source_id"][0]]
    err = err[err > 0]
    assert 0.15 < np.std(np.log(err)) < 0.35                                    # each row's error scattered by 25 %


def test_v2_keeps_the_bad_epochs_rows(drawn):
    _, _, ch = drawn
    bad = ch.systematics["truth_bad_epochs"]
    t = np.asarray(ch.rows["time"])
    inside = np.zeros(t.size, bool)
    for c, w in zip(bad["center"], bad["half_width"], strict=True):
        inside |= np.abs(t - c) <= w
    assert inside.any()                                                          # calibrated would have cut them


def test_the_tokens_fold_the_fitted_jitter_into_sigma(drawn):
    stars, lcf, ch = drawn
    j_fit = dict(zip(np.asarray(ch.truth["source_id"]).tolist(), np.asarray(ch.truth["jitter_fit"]), strict=True))
    for i, s in enumerate(stars[:5]):
        raw = tokens(lcf.lightcurves[i], lcf.sources[i], s.theta).values[:, 1]   # σ as the file has it
        np.testing.assert_allclose(s.values[:, 1], np.sqrt(raw.astype(float) ** 2 + j_fit[s.source_id] ** 2),
                                   rtol=1e-5)
    psi = np.concatenate([s.values[:, 6:8] for s in stars[:5]])
    assert np.std(psi[:, 0]) > 0.3                                               # ψ kept: sin ψ as drawn, not 0



def test_the_tokens_carry_the_instruments_whole_noise(drawn):
    """Audit B1 (design/single_source_of_truth.md, R3): with a calibrated error scale or a noise curve, each row's error
    is the instrument's whole noise, ``InstrumentModel.noise_variance``^½, as the likelihood's."""
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    stars, lcf, _ = drawn
    lc, src, theta = lcf.lightcurves[0], lcf.sources[0], stars[0].theta
    raw = tokens(lc, src, theta).values[:, 1].astype(float)
    scaled = tokens(lc, src, theta, instrument=InstrumentModel(jitter=1e-3, error_scale=2.0)).values[:, 1]
    np.testing.assert_allclose(scaled, np.sqrt(2.0 * raw**2 + 1e-6), rtol=1e-5)
    curve = (np.log([1e-4, 1e-2]), np.log([4e-8, 4e-4]))                         # v(σ) = 4 σ², no jitter
    curved = tokens(lc, src, theta, instrument=InstrumentModel(error_curve=curve)).values[:, 1]
    np.testing.assert_allclose(curved, 2.0 * raw, rtol=1e-4)

def test_the_v2_preset_is_a_stream_preset():
    cfg = challenge_config(3, preset="calibrated_v2")
    assert cfg.jitter_range == (1e-4, 3e-3) and not cfg.drop_bad_epoch_rows and cfg.blend_prior is not None


@pytest.mark.slow
def test_a_t1_held_out_set_of_the_v2_stream(tmp_path):
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.loader import heldout_stars
    from gaia_asteroseismology.amortized.stream import read_params
    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.tasks import Run, Stage, run_index
    run = Run("heldout-v2-test", (
        Stage("library", "epoch-library", {"n_positions": 200, "seed": 0}),
        Stage("set", "training-set", {"prior": "t1-v1", "n_stars": 40, "seed": 3, "split": "validation", "library_stage": "library",
                                      "preset": "calibrated_v2", "lsp": True, "g_only": True, "domain": "t1"},
              depends_on=("library",)),
    ))
    run_index(run, "library", 0, tmp_path)
    run_index(run, "set", 0, tmp_path)
    shard = tmp_path / "set" / "shard_0000"
    c = read_params(shard / "params.h5")["columns"]
    assert 0 < c["source_id"].size < 40                                          # the domain kept some, not all
    assert {"jitter", "jitter_fit", "outlier_rate", "error_factor"} <= set(c)
    stars = heldout_stars(shard)
    assert np.all(in_domain(observables(stars), T1))                             # judged on the same tokens


@pytest.mark.slow
def test_a_training_starts_from_another_trainings_weights(tmp_path):
    import equinox as eqx
    import jax

    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.amortized.encoder import EncoderConfig
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.score import HeadConfig
    from gaia_asteroseismology.tasks.posterior_training import initial_weights
    enc, head = EncoderConfig(width=16, depth=1, heads=2, summary=8), HeadConfig(width=16, blocks=1)
    source = build_posterior(enc, head, jax.random.PRNGKey(1))
    ck.save_checkpoint(tmp_path / "v1", source, step=10)
    fresh = build_posterior(enc, head, jax.random.PRNGKey(2))
    started = initial_weights(fresh, tmp_path / "v1")
    for a, b in zip(jax.tree.leaves(eqx.filter(started, eqx.is_inexact_array)),
                    jax.tree.leaves(eqx.filter(source, eqx.is_inexact_array)), strict=True):
        np.testing.assert_array_equal(a, b)
    other = build_posterior(EncoderConfig(width=32, depth=1, heads=2, summary=8), head, jax.random.PRNGKey(2))
    with pytest.raises(ValueError, match="architecture differs"):
        initial_weights(other, tmp_path / "v1")
