"""T1.22's network for DR4: the star token reads the number of rows alone (``context="rows"``), the band flags can
leave the tokens, both survive a checkpoint while older models' hyperparameters stay as saved; the v3 stream's
instrumental scan-angle floor (``ScanFloor``, ``ScanAngleHarmonics``) and its lower errors."""
import jax
import numpy as np
import pytest

from gaia_asteroseismology.amortized.encoder import EncoderConfig, StarEncoder
from gaia_asteroseismology.amortized.stream import CONTEXT, G_ONLY, draw_stars, pack
from gaia_asteroseismology.simulation.blend_prior import FLOOR_TAUS, FLOOR_WEIGHTS, ScanFloor
from gaia_asteroseismology.simulation.systematics import ScanAngleHarmonics

SMALL = dict(width=16, depth=1, heads=2, n_frequencies=4, summary=8)


@pytest.fixture(scope="module")
def batch():
    return pack(draw_stars(3, np.random.default_rng(4), overrides=G_ONLY)[0])


def test_the_rows_context_reads_nothing_of_the_star_but_its_row_count(batch):
    enc = StarEncoder(EncoderConfig(**SMALL, context="rows", band_flags=False), jax.random.PRNGKey(0))
    assert enc.config.n_context == 1 and enc.config.n_token_features == 6
    z = np.asarray(enc.encode(batch))
    other = dict(batch, context=batch["context"].copy())
    for name, value in (("G", 6.0), ("bp_rp", 3.0), ("L", 50.0), ("Teff", 5000.0), ("ra", 10.0), ("dec", -60.0)):
        other["context"][:, CONTEXT.index(name)] = value
    assert np.allclose(np.asarray(enc.encode(other)), z, atol=1e-6)
    other["context"][:, CONTEXT.index("n_rows")] *= 2                     # the row count does enter
    assert not np.allclose(np.asarray(enc.encode(other)), z, atol=1e-6)


def test_the_star_context_still_reads_the_star(batch):
    enc = StarEncoder(EncoderConfig(**SMALL), jax.random.PRNGKey(0))
    other = dict(batch, context=batch["context"].copy())
    other["context"][:, CONTEXT.index("Teff")] = 5000.0
    assert not np.allclose(np.asarray(enc.encode(other)), np.asarray(enc.encode(batch)), atol=1e-6)


def test_an_unknown_context_is_refused():
    with pytest.raises(ValueError, match="context"):
        EncoderConfig(context="sky")


def test_the_new_fields_round_trip_and_defaults_stay_out_of_the_hyperparameters(tmp_path, batch):
    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.score import HeadConfig
    head = HeadConfig(width=16, blocks=1)
    old = build_posterior(EncoderConfig(**SMALL), head, jax.random.PRNGKey(1))
    h = ck.model_hyperparameters(old)["encoder"]
    assert "context" not in h and "band_flags" not in h                  # older models resume as they were saved
    new = build_posterior(EncoderConfig(**SMALL, context="rows", band_flags=False), head, jax.random.PRNGKey(1))
    ck.save_checkpoint(tmp_path, new, 3)
    saved = ck.load_hyperparameters(tmp_path)["encoder"]
    assert saved["context"] == "rows" and saved["band_flags"] is False
    loaded, _, _ = ck.load_model(tmp_path)
    assert np.allclose(np.asarray(loaded.encoder.encode(batch)), np.asarray(new.encoder.encode(batch)), atol=1e-6)


def _sinusoid(f, n=90, seed=0):
    """A star of n G rows over ~2000 d carrying a sinusoid at f [d⁻¹], as packed values (n, 8)."""
    from gaia_asteroseismology.amortized.stream import VALUE_FEATURES
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    v = np.zeros((n, len(VALUE_FEATURES)), np.float32)
    v[:, VALUE_FEATURES.index("y")] = 3e-3 * np.sin(2 * np.pi * f * t) + 3e-4 * rng.standard_normal(n)
    v[:, VALUE_FEATURES.index("sigma")] = 3e-4
    v[:, VALUE_FEATURES.index("band_G")] = 1
    return t, v, np.ones(n, bool)


def test_the_wide_periodogram_finds_a_high_numax_peak_the_default_misses():
    """A signal at 1.5 d⁻¹ (17 µHz): the 2.4 d⁻¹ grid's highest peak is there, NumPy and JAX alike; the default grid
    (to 0.6 d⁻¹) cannot hold it."""
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import encoder as en
    from gaia_asteroseismology.amortized import periodogram as pd
    t, v, m = _sinusoid(1.5)
    wide = pd.peaks(t, v, m, 4, 2.4, 8192).reshape(4, 3)
    f_top = 10 ** (wide[0, 0] * pd.PEAK_SCALE + pd.PEAK_CENTRE)
    assert abs(f_top - 1.5) < 2e-3 and wide[0, 1] > 0.8
    jax_wide = np.asarray(en.periodogram_features(jnp.asarray(t), jnp.asarray(v), jnp.asarray(m), 4, 2.4, 8192))
    np.testing.assert_allclose(jax_wide, wide.reshape(-1), atol=2e-4)
    narrow = pd.peaks(t, v, m, 4).reshape(4, 3)
    assert np.all(10 ** (narrow[narrow[:, 1] > 0, 0] * pd.PEAK_SCALE + pd.PEAK_CENTRE) <= 0.6 + 1e-9)


def test_the_periodogram_grid_round_trips_and_its_defaults_stay_out(tmp_path, batch):
    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.score import HeadConfig
    head = HeadConfig(width=16, blocks=1)
    old = build_posterior(EncoderConfig(**SMALL, periodogram=4), head, jax.random.PRNGKey(1))
    assert not {"periodogram_max", "periodogram_n"} & set(ck.model_hyperparameters(old)["encoder"])
    new = build_posterior(EncoderConfig(**SMALL, periodogram=4, periodogram_max=2.4, periodogram_n=8192), head,
                          jax.random.PRNGKey(1))
    ck.save_checkpoint(tmp_path, new, 3)
    loaded, _, _ = ck.load_model(tmp_path)
    assert loaded.encoder.config.periodogram_max == 2.4 and loaded.encoder.config.periodogram_n == 8192
    assert np.allclose(np.asarray(loaded.encoder.encode(batch)), np.asarray(new.encoder.encode(batch)), atol=1e-6)
    with pytest.raises(ValueError, match="grid"):
        EncoderConfig(periodogram_n=2)


def test_the_dr4_prior_moves_the_core_of_nu_c():
    from gaia_asteroseismology.tasks.posterior_training import template_prior
    prior = template_prior(True, True, "t1-dr4")
    assert prior.period_range == (0.5, 1000.0) and prior.lsp and prior.lsp_cycles == 10.0
    nu = prior.sample(20_000, np.random.default_rng(0))["frequency"]
    m, h = prior.coordinates()["frequency"]
    assert 10 ** (m + h) == pytest.approx(2.0)                                     # the core's top at 2 d⁻¹
    assert 0.12 < np.mean(nu > 0.5) < 0.22                                         # ~0.6 of its 3.3 dex above the old edge
    assert template_prior(True, True, "t1-v1").period_range == (2.0, 1000.0)
    assert template_prior(False, False, "t1-dr4").shape_range == (0.0, 0.0)      # the one-mode slice of the version
    with pytest.raises(ValueError, match="names its prior"):                     # every run names its prior
        template_prior(True, True, "")


def test_the_scan_floor_draws_its_mixture():
    floor = ScanFloor()
    rng = np.random.default_rng(0)
    taus = np.array([0.0 if (d := floor.draw(rng)) is None else d.tau for _ in range(20_000)])
    for tau, w in zip(FLOOR_TAUS, FLOOR_WEIGHTS, strict=True):
        assert abs(np.mean(taus == tau) - w) < 0.012
    with pytest.raises(ValueError, match="weight"):
        ScanFloor(weights=(0.5, 0.4, 0.0, 0.0, 0.0))


def test_the_scan_harmonics_follow_psi_and_the_field_of_view():
    h = ScanAngleHarmonics.draw(np.random.default_rng(1), 1e-3)
    psi = np.linspace(0, 2 * np.pi, 7)
    one, two = (h.evaluate(np.zeros(7), np.zeros(7, int), np.full(7, f), psi) for f in (1, 2))
    assert np.allclose(h.evaluate(np.zeros(7), np.zeros(7, int), np.ones(7), psi + np.pi), one)   # π-periodic
    assert not np.allclose(one, two)                                     # each field of view its own
    assert np.all(h.evaluate(np.zeros(7), np.zeros(7, int), np.zeros(7), psi) == 0)              # unknown FoV
    assert h.truth()["scan_floor_tau"] == 1e-3


def test_the_v3_stream_has_lower_errors_and_the_floor():
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig
    config = ChallengeConfig.calibrated_v3()
    assert config.error_factor_range == (0.15, 1.2) and isinstance(config.scan_floor, ScanFloor)
    stars, _, challenge = draw_stars(60, np.random.default_rng(2), prior=TemplatePrior(lsp=True),
                                     preset="calibrated_v3", overrides=G_ONLY)
    sigma = np.array([np.median(s.values[:, 1]) for s in stars])
    assert np.min(sigma) < 8e-4                                          # DR4's brightest giants' errors reached
    assert 0 < np.mean(np.asarray(challenge.truth["scan_floor_tau"]) > 0) < 0.6


@pytest.mark.slow
def test_study_119_runs_locally_and_its_networks_sample(tmp_path):
    """Study 119's run at tiny sizes: the library, a v3 validation shard, both trainings exported, reloaded, sampled."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.amortized.checkpoints import load_portable
    from gaia_asteroseismology.amortized.posterior import with_population
    from gaia_asteroseismology.tasks import run_index
    spec = importlib.util.spec_from_file_location("s119", Path(__file__).parent.parent / "studies" / "119_network_dr4.py")
    s119 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s119)
    run = s119.run(local=True)
    root = tmp_path / s119.NAME
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, root, force=True)
    stars = draw_stars(2, np.random.default_rng(3), overrides=G_ONLY)[0]
    for name in s119.NETWORKS:
        model, _ = load_portable(root / name / "model_00.eqx")
        cfg = model.encoder.config
        assert cfg.context == "rows" and not cfg.band_flags and cfg.periodogram == 8
        assert cfg.periodogram_max == 2.4 and cfg.periodogram_n == 8192
        assert 10 ** (model.space.centres[1] + model.space.scales[1]) == pytest.approx(2.0)   # ν_c's core to 2 d⁻¹
        b = pack(stars)
        if cfg.population:
            b = with_population(b, np.tile([-1.6, -2.1, 0.1, 0.05], (2, 1)))
        draws = model.sample(b, jax.random.PRNGKey(0), 4)
        assert all(np.all(np.isfinite(np.asarray(v))) and np.shape(v) == (2, 4) for v in draws.values())


def test_study_119_v1_is_one_network_with_the_null_population_in_two_chained_stages():
    """v1's run: one conditioned network with 15 % null populations, v0's library and validation, 10⁶ steps as two
    stages, the second continuing the first."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s119", Path(__file__).parent.parent / "studies" / "119_network_dr4.py")
    s119 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s119)
    run = s119.run_v1()
    a, b = run.stages
    assert run.name == "network-dr4-v1" and [s.name for s in run.stages] == ["one-a", "one-b"]
    assert a.config["population"] and a.config["population_null"] == pytest.approx(0.15)
    assert a.config["source_run"] == "network-dr4-v0" and a.config["steps"] == 1_000_000
    assert b.config["model_stage"] == "one-a" and b.depends_on == ("one-a",)
    assert a.config["prior"] == "t1-dr4" and a.config["context"] == "rows"


def test_study_119_v2_trains_v1_s_network_on_the_v4_stream_with_its_own_validation():
    """v2's run (PLAN T1.30 (e)): v1's recipe on ``calibrated_v4``, a library rebuilt with v0's seed and a validation set
    drawn under v4, both trainings reading them from v2's own run."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s119", Path(__file__).parent.parent / "studies" / "119_network_dr4.py")
    s119 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s119)
    run = s119.run_v2()
    st = {s.name: s for s in run.stages}
    assert run.name == "network-dr4-v2" and list(st) == ["library", "validation", "one-a", "one-b"]
    assert st["library"].config["seed"] == s119.SEED and st["validation"].config["preset"] == "calibrated_v4"
    a, b = st["one-a"], st["one-b"]
    assert a.config["preset"] == "calibrated_v4" and "source_run" not in a.config
    assert a.config["population"] and a.config["population_null"] == pytest.approx(0.15)
    assert a.config["steps"] == 1_000_000 and a.depends_on == ("library", "validation")
    assert b.config["model_stage"] == "one-a" and b.depends_on == ("one-a",)
    assert a.resources["cpus_per_task"] == s119.N_WORKERS + 1 and st["validation"].resources["partition"] == "genx"


def test_study_115_em_dr4_v1_runs_round_0_on_the_same_network_unguided():
    """em-dr4-v1: network-dr4-v1 for both arms (round 0 with the null population, rounds 1–3 with the centres), the
    grid pilot's stars, t1-dr4, and a population fit that leaves out the stars flagged for the law."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s115", Path(__file__).parent.parent / "studies" / "115_em_conditioned.py")
    s115 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s115)
    run = s115.run(which="dr4-v1")
    st = {s.name: s for s in run.stages}
    assert run.name == "em-dr4-v1" and list(st)[:4] == ["head", "stars-0", "merge-0", "fit-0"]
    assert st["head"].task == "export-head" and st["head"].config == {"model_dir": "network-dr4-v1/one-a/model_00",
                                                                      "step": -1}   # the training's latest checkpoint
    assert st["stars-0"].depends_on == ("head",)
    head = "em-dr4-v1/head/model.eqx"
    assert st["stars-0"].config["null_population"] and not st["stars-0"].config.get("population")
    assert st["fit-0"].depends_on == ("merge-0",) and st["fit-0"].config["stars"] == "em-dr4-v1/merge-0/stars.h5"
    for k in (1, 2, 3):
        cfg = st[f"stars-{k}"].config
        assert cfg["population"] == f"em-dr4-v1/centres-{k}/centres.npz" and "null_population" not in cfg
        assert st[f"centres-{k}"].config["stars"] == "em-dr4-v1/merge-0/stars.h5"
        assert st[f"fit-{k}"].config["quality"] == "dr4-quality-flags-v2/flags/quality.npz"
    for name in ("stars-0", "stars-1", "stars-3"):
        cfg = st[name].config
        assert cfg["head"] == head and cfg["prior"] == "t1-dr4"
        assert cfg["lightcurves"] == "dr4-grid-pilot-v0/pilot/pilot.h5"
        assert cfg["instrument"] == "dr4-instrument-giants-v1/instrument/instrument.npz"


def test_study_115_em_dr4_v2_reruns_rounds_1_to_3_from_v1_s_round_0():
    """em-dr4-v2: em-dr4-v1's head, round 0's draws and fit reused (no head, stars-0 or fit-0 stage), rounds 1–3 on the
    same stars and inputs, the fits on a genx core."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s115", Path(__file__).parent.parent / "studies" / "115_em_conditioned.py")
    s115 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s115)
    v1 = {s.name: s for s in s115.run(which="dr4-v1").stages}
    run = s115.run(which="dr4-v2")
    st = {s.name: s for s in run.stages}
    assert run.name == "em-dr4-v2" and list(st)[0] == "centres-1"
    assert not {"head", "stars-0", "merge-0", "fit-0"} & set(st) and len(st) == 12
    assert st["centres-1"].config["fit"] == "em-dr4-v1/fit-0/fit.npz" and st["centres-1"].depends_on == ()
    for k in (1, 2, 3):
        cfg = st[f"stars-{k}"].config
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["population"] == f"em-dr4-v2/centres-{k}/centres.npz"
        for key in ("prior", "lightcurves", "instrument", "thermometer", "is_draws"):
            assert cfg[key] == v1[f"stars-{k}"].config[key]
        assert st[f"centres-{k}"].config["stars"] == "em-dr4-v1/merge-0/stars.h5"
        assert st[f"fit-{k}"].config == {**v1[f"fit-{k}"].config, "stars": f"em-dr4-v2/merge-{k}/stars.h5"}
        assert st[f"fit-{k}"].resources["partition"] == "genx" and st[f"stars-{k}"].resources["time"] == "00:30:00"
    assert st["centres-2"].config["fit"] == "em-dr4-v2/fit-1/fit.npz"
