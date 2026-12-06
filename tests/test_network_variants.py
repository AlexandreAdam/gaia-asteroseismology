"""The network's variants (``train-posterior --parameters xd``, ``--population``, ``--periodogram``,
``--time-sampling focused``): a 2-D head on (x, log Δν), heads conditioned on a population density, on the periodogram's
peaks, with the focused noise schedule, trained, exported, reloaded and sampled (tiny sizes); the periodogram against
astropy's; study 62's head loading unchanged."""
import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """Study 62's local library and validation set, once."""
    from gaia_asteroseismology.tasks import run_index
    spec = importlib.util.spec_from_file_location("s62", Path(__file__).parent.parent / "studies" /
                                                  "62_template_lsp_head.py")
    s62 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s62)
    root = tmp_path_factory.mktemp("variants") / "head"
    run = s62.run(local=True)
    for stage in run.stages[:2]:
        for i in range(stage.count):
            run_index(run, stage.name, i, root, force=True)
    return s62, root


@pytest.mark.parametrize("parameters, population, periodogram", [("xd", False, 0), ("xd", True, 0), ("", True, 0),
                                                                  ("", False, 4), ("xd", True, 4)])
def test_a_network_variant_trains_exports_and_samples(tiny_run, parameters, population, periodogram):
    from gaia_asteroseismology.amortized.checkpoints import load_portable
    from gaia_asteroseismology.amortized.posterior import with_population
    from gaia_asteroseismology.amortized.stream import pack
    from gaia_asteroseismology.tasks.posterior_training import train_posterior
    from gaia_asteroseismology.tasks.registry import TaskContext
    s62, root = tiny_run
    ctx = TaskContext("head", f"train-{parameters or 'seven'}-{population}-{periodogram}", 0, 1, root)
    opts = {k: v for k, v in s62.TINY_TRAIN.items()}
    focused = {"time_sampling": "focused"} if periodogram else {}
    train_posterior(ctx, **opts, parameters=parameters, population=population, periodogram=periodogram, **focused)
    model, _ = load_portable(ctx.output_dir / "model_00.eqx")
    assert model.encoder.config.population == population and model.encoder.config.periodogram == periodogram
    assert model.head.config.time_sampling == ("focused" if periodogram else "log_snr")
    assert model.space.names == (("frequency", "dnu_factor") if parameters else model.space.names)
    shard = sorted((root / "validation-lsp").glob("shard_*"))[0]
    from gaia_asteroseismology.amortized.loader import heldout_stars
    stars = heldout_stars(shard)[:2]
    batch = pack(stars)
    if population:
        batch = with_population(batch, np.array([[-1.6, -2.1, 0.05, 0.02]] * len(stars)))
    draws = model.sample(batch, jax.random.PRNGKey(0), 8, steps=4)
    for name in model.space.names:
        assert np.all(np.isfinite(np.asarray(draws[name])))


def test_the_periodogram_is_astropy_s_and_its_peaks_lead_with_the_signal():
    import jax.numpy as jnp
    from astropy.timeseries import LombScargle

    from gaia_asteroseismology.amortized import encoder as en
    from gaia_asteroseismology.amortized.stream import VALUE_FEATURES
    rng = np.random.default_rng(0)
    n = 120
    t = np.sort(rng.uniform(0, 2000, n))
    y = 0.01 * np.sin(2 * np.pi * 0.1 * t) + 0.003 * rng.standard_normal(n)
    vals = np.zeros((n, len(VALUE_FEATURES)))
    col = {k: i for i, k in enumerate(VALUE_FEATURES)}
    vals[:, col["y"]], vals[:, col["sigma"]], vals[:, col["band_G"]] = y, 0.003, 1.0
    mask = np.ones(n, bool)
    f = np.linspace(*en.PERIODOGRAM_RANGE, en.PERIODOGRAM_N)
    p = np.asarray(en.periodogram_power(jnp.asarray(t), jnp.asarray(vals), jnp.asarray(mask)))      # the NUFFT
    np.testing.assert_allclose(p, LombScargle(t, y, np.full(n, 0.003)).power(f), atol=1e-5)
    peaks = np.asarray(en.periodogram_features(jnp.asarray(t), jnp.asarray(vals), jnp.asarray(mask), 4)).reshape(4, 3)
    assert 10 ** (peaks[0, 0] * en.PEAK_SCALE + en.PEAK_CENTRE) == pytest.approx(0.1, rel=2e-3)
    assert peaks[0, 1] == p.max() and np.all(np.diff(peaks[:, 1]) <= 0)               # by power
    mask[:] = False
    assert not np.any(np.asarray(en.periodogram_features(jnp.asarray(t), jnp.asarray(vals), jnp.asarray(mask), 4)))


def test_the_loader_s_peaks_are_the_encoder_s():
    """The training stream's peaks (``periodogram.py``, NumPy) are the encoder's own (JAX's NUFFT) on real stream
    stars, so a network trained on the loader's peaks reads the same features at inference; the
    encoder gives the same summary from packed peaks as from its own; the loader packs them."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import encoder as en
    from gaia_asteroseismology.amortized import periodogram as pd
    from gaia_asteroseismology.amortized.loader import TrainingLoader
    from gaia_asteroseismology.amortized.stream import draw_stars, pack
    stars, _, _ = draw_stars(12, np.random.default_rng(3))
    batch = pack(stars)
    k = 8
    own = np.asarray(jax.vmap(lambda a, b, c: en.periodogram_features(a, b, c, k))(
        jnp.asarray(batch["dt"], jnp.float64), jnp.asarray(batch["values"]), jnp.asarray(batch["mask"])))
    np.testing.assert_allclose(pd.batch_peaks(batch, k), own, atol=2e-4)
    cfg = en.EncoderConfig(width=16, depth=1, heads=2, n_frequencies=8, summary=8, periodogram=k)
    enc = en.StarEncoder(cfg, jax.random.PRNGKey(0))
    np.testing.assert_allclose(np.asarray(enc.encode({**batch, "peaks": pd.batch_peaks(batch, k)})),
                               np.asarray(enc.encode(batch)), atol=1e-4)
    with TrainingLoader(None, seed=1, batch_size=8, n_workers=0, pool_batches=1, periodogram=k) as loader:
        b = next(iter(loader))
    assert b["peaks"].shape == (len(b["dt"]), 3 * k) and b["peaks"].dtype == np.float32


def test_the_nufft_periodogram_is_the_direct_one():
    """The three type-1 NUFFTs give the direct sums' periodogram on stars of every size, a padded one included."""
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import encoder as en
    from gaia_asteroseismology.amortized.stream import VALUE_FEATURES
    col = {k: i for i, k in enumerate(VALUE_FEATURES)}
    rng = np.random.default_rng(5)
    for n, pad in ((25, 0), (120, 40), (600, 0)):
        t = np.sort(rng.uniform(0, 2000, n + pad))
        vals = np.zeros((n + pad, len(VALUE_FEATURES)))
        vals[:, col["y"]] = 0.01 * np.sin(2 * np.pi * rng.uniform(0.01, 0.5) * t) + 0.003 * rng.standard_normal(n + pad)
        vals[:, col["sigma"]] = rng.uniform(0.002, 0.005, n + pad)
        vals[:, col["band_G"]] = 1.0
        mask = np.arange(n + pad) < n
        args = (jnp.asarray(t), jnp.asarray(vals), jnp.asarray(mask))
        fast = np.asarray(en.periodogram_power(*args, method="nufft"))
        slow = np.asarray(en.periodogram_power(*args, method="direct"))
        np.testing.assert_allclose(fast, slow, atol=2e-5)
    theta = rng.uniform(0, 6, 50)
    c = rng.standard_normal(50) + 1j * rng.standard_normal(50)
    direct = (c[:, None] * np.exp(1j * np.arange(64)[None, :] * theta[:, None])).sum(0)
    np.testing.assert_allclose(np.asarray(en.nufft_type1(jnp.asarray(theta), jnp.asarray(c), 64)), direct,
                               rtol=0, atol=1e-6 * np.abs(direct).max())


def test_the_focused_schedule_moves_draws_off_the_low_noise_end():
    from gaia_asteroseismology.amortized.score import HeadConfig, draw_log_snr
    for sampling, share in (("log_snr", 0.276), ("focused", 0.082)):
        config = HeadConfig(parameters=("frequency", "dnu_factor"), time_sampling=sampling)
        lam = np.asarray(draw_log_snr(config, config.sde, jax.random.PRNGKey(1), (40_000,)))
        assert np.mean(lam > 7) == pytest.approx(share, abs=0.01)


def test_study_62_s_head_still_loads():
    from gaia_asteroseismology.amortized.checkpoints import load_portable
    path = Path(__file__).parent.parent / "data" / "runs" / "template-head-lsp-gband-v0" / "train" / "model_00.eqx"
    if not path.exists():
        pytest.skip("study 62's head is not on this machine")
    model, _ = load_portable(path)
    assert model.encoder.config.periodogram == 0 and model.head.config.time_sampling == "log_snr"


@pytest.mark.slow
def test_a_two_d_head_runs_production_s_flow_arms_with_a_kernel_head(tiny_run, tmp_path):
    """A 2-D head (``--parameters xd``) in ``production-is`` (A67): its flow arms, unguided, guided and mixed, as
    proposals in (x, u) times a 7-D kernel head's other five coordinates, give finite terms on every density; without a
    kernel head it is refused."""
    from gaia_asteroseismology.tasks.posterior_training import train_posterior
    from gaia_asteroseismology.tasks.production_arms import production_is
    from gaia_asteroseismology.tasks.registry import TaskContext
    s62, root = tiny_run
    heads = {}
    for parameters in ("xd", ""):
        ctx = TaskContext("head", f"pair-{parameters or 'seven'}", 0, 1, root)
        train_posterior(ctx, **dict(s62.TINY_TRAIN), parameters=parameters)
        heads[parameters] = str(ctx.output_dir / "model_00.eqx")
    tiny = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": "1,1,1,1,1", "n_draw": 600, "refits": 0,
            "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024, "head_draws": 64, "is_draws": "", "lsp": True}
    ctx = TaskContext("gold", "two-d", 0, 1, tmp_path)
    with pytest.raises(ValueError, match="kernel-head"):
        production_is(ctx, head=heads["xd"], **tiny, flow_draws="64", flow_forms="none")
    production_is(ctx, head=heads["xd"], kernel_head=heads[""], **tiny, flow_draws="64", flow_forms="none,tmpd,mix",
                  flow_steps=8)
    with np.load(ctx.output_dir / "star_000.npz") as z:
        for arm in ("flow64", "tmpd64", "mix64"):
            assert np.all(np.isfinite(z[f"{arm}/terms"])) and z[f"{arm}/k_hat_population"].shape == (2,), arm


def test_the_null_population_is_drawn_at_its_share_and_flat_over_the_prior():
    """``draw_training_population``: about ``null_share`` of the stars get the null population, the rest a real one
    around their truth; ``mode`` forces one kind; the null density varies by under 1 % across the prior's range."""
    from gaia_asteroseismology.amortized.posterior import (
        NULL_WIDTH,
        POPULATION_WIDTHS,
        draw_training_population,
    )
    from gaia_asteroseismology.amortized.stream import PARAMS
    theta = jax.numpy.zeros((4000, len(PARAMS))).at[:, PARAMS.index("frequency")].set(0.02).at[
        :, PARAMS.index("dnu_factor")].set(1.0)
    pop = np.asarray(draw_training_population(theta, jax.random.PRNGKey(0), 0.15))
    null = pop[:, 2] == NULL_WIDTH
    assert abs(null.mean() - 0.15) < 0.03 and np.all(pop[~null, 2] <= POPULATION_WIDTHS[0][1] * 1.0001)
    assert np.all(np.asarray(draw_training_population(theta, jax.random.PRNGKey(1), 0.15, "null"))[:, 2] == NULL_WIDTH)
    assert not np.any(np.asarray(draw_training_population(theta, jax.random.PRNGKey(1), 0.15, "real"))[:, 2] == NULL_WIDTH)
    span = 4.0                                                     # dex: the prior's range in x is about this
    assert 1 - np.exp(-0.5 * (span / NULL_WIDTH) ** 2) < 0.01


def test_a_network_trained_with_the_null_population_scores_both_modes_and_samples_unguided(tiny_run):
    """``train-posterior --population --population-null 0.2``: the config records the share, the validation both modes'
    losses apart, and the exported head samples under the null population."""
    import json

    from gaia_asteroseismology.amortized.checkpoints import load_portable
    from gaia_asteroseismology.amortized.loader import heldout_stars
    from gaia_asteroseismology.amortized.posterior import null_population, with_population
    from gaia_asteroseismology.amortized.stream import pack
    from gaia_asteroseismology.tasks.posterior_training import train_posterior
    from gaia_asteroseismology.tasks.registry import TaskContext
    s62, root = tiny_run
    ctx = TaskContext("head", "train-null", 0, 1, root)
    train_posterior(ctx, **dict(s62.TINY_TRAIN), population=True, population_null=0.2)
    model, _ = load_portable(ctx.output_dir / "model_00.eqx")
    assert model.encoder.config.population and abs(model.encoder.config.population_null - 0.2) < 1e-9
    history = json.loads((ctx.output_dir / "model_00" / "validation.json").read_text())
    assert all(np.isfinite(h["validation_loss_null"]) and np.isfinite(h["validation_loss_real"]) for h in history)
    stars = heldout_stars(sorted((root / "validation-lsp").glob("shard_*"))[0])[:2]
    batch = with_population(pack(stars), null_population(len(stars)))
    draws = model.sample(batch, jax.random.PRNGKey(0), 8, steps=4)
    assert all(np.all(np.isfinite(np.asarray(draws[n]))) for n in model.space.names)
