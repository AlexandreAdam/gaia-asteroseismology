"""The checkpoint layout of amortized.checkpoints: a head is rebuilt from its directory alone."""
from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
eqx = pytest.importorskip("equinox")
jnp = jax.numpy

from gaia_asteroseismology.amortized import checkpoints as ck  # noqa: E402
from gaia_asteroseismology.amortized.score import HeadConfig, build_head  # noqa: E402
from gaia_asteroseismology.amortized.sde import TSVE, Cosine  # noqa: E402


def trained_like(head, key):
    """The head with every array perturbed, so a reload from a fresh skeleton is a real test."""
    params, static = eqx.partition(head, eqx.is_inexact_array)
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(key, len(leaves))
    leaves = [x + 0.1 * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(leaves, keys, strict=True)]
    return eqx.combine(jax.tree.unflatten(tree, leaves), static)


@pytest.mark.slow
@pytest.mark.parametrize("parameterization", ["energy", "score"])
def test_round_trip(tmp_path, parameterization):
    config = HeadConfig(parameters=("amplitude", "frequency", "linewidth"), sde=Cosine(epsilon=2.5e-9), width=16,
                        blocks=2, time_sampling="log_snr", second_order_weight=1.0, parameterization=parameterization)
    head = trained_like(build_head(config, 10, jax.random.PRNGKey(1)), jax.random.PRNGKey(2))
    state = jax.tree.map(jnp.ones_like, eqx.filter(head, eqx.is_inexact_array))
    n1 = ck.save_checkpoint(tmp_path, head, 100, optimizer_state=state, loss=1.5, seconds_per_step=0.01,
                            script_params={"lr": 1e-3})
    head2 = trained_like(head, jax.random.PRNGKey(3))
    n2 = ck.save_checkpoint(tmp_path, head2, 200, loss=1.25, seconds_per_step=0.02, script_params={"lr": 1e-3})
    assert (n1, n2) == (1, 2)
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "checkpoint_step0000100_001.eqx", "checkpoint_step0000200_002.eqx", "hyperparameters.json", "loss.txt",
        "optimizer_001.eqx", "script_params.json"]

    loaded, n, step = ck.load_model(tmp_path)
    assert (n, step) == (2, 200)
    assert loaded.config == head.config and loaded.summary == 10 and type(loaded) is type(head)
    x, z = jnp.array([0.1, -0.2, 0.3]), jnp.linspace(-1, 1, 10)
    assert jnp.allclose(loaded.score(x, 0.3, z), head2.score(x, 0.3, z))
    first, n, step = ck.load_model(tmp_path, checkpoint=1)
    assert (n, step) == (1, 100) and jnp.allclose(first.score(x, 0.3, z), head.score(x, 0.3, z))

    like = jax.tree.map(jnp.zeros_like, state)
    restored = ck.load_optimizer_state(tmp_path, like, checkpoint=1)
    assert all(bool(jnp.all(a == 1)) for a in jax.tree.leaves(restored))
    with pytest.raises(FileNotFoundError):
        ck.load_optimizer_state(tmp_path, like)                      # none saved at checkpoint 2

    assert [r["step"] for r in ck.read_loss_file(tmp_path)] == [100, 200]
    assert ck.load_global_step(tmp_path) == 200 and ck.load_global_step(tmp_path / "none") == 0
    assert json.loads((tmp_path / "script_params.json").read_text()) == {"lr": 1e-3}


def test_hyperparameters_rebuild_the_sde():
    config = HeadConfig(sde=TSVE(sigma_min=1e-5), width=8, blocks=1)
    h = ck.head_hyperparameters(build_head(config, 4, jax.random.PRNGKey(0)))
    assert h["model_architecture"] == "posterior_head" and h["sde"] == "tsve" and h["sigma_min"] == 1e-5
    back, summary = ck.head_config(json.loads(json.dumps(h)))
    assert back == config and summary == 4


def test_one_model_per_directory(tmp_path):
    a = build_head(HeadConfig(width=8, blocks=1), 4, jax.random.PRNGKey(0))
    b = build_head(HeadConfig(width=16, blocks=1), 4, jax.random.PRNGKey(0))
    ck.save_checkpoint(tmp_path, a, 1)
    with pytest.raises(ValueError, match="one model per directory"):
        ck.save_checkpoint(tmp_path, b, 2)
    with pytest.raises(FileNotFoundError):
        ck.find_checkpoint(tmp_path, checkpoint=5)


def test_retention_and_portable_export(tmp_path):
    config = HeadConfig(parameters=("amplitude", "frequency", "linewidth"), sde=Cosine(epsilon=2.5e-9), width=16,
                        blocks=2, parameterization="score")
    heads = [trained_like(build_head(config, 10, jax.random.PRNGKey(1)), jax.random.PRNGKey(k)) for k in range(4)]
    state = jax.tree.map(jnp.ones_like, eqx.filter(heads[0], eqx.is_inexact_array))
    run = tmp_path / "run"
    for i, head in enumerate(heads):
        ck.save_checkpoint(run, head, 100 * (i + 1), optimizer_state=state, keep=3, script_params={"lr": 1e-3})
    assert [n for n, _, _ in ck.checkpoints(run)] == [2, 3, 4]                # the oldest weights pruned
    assert sorted(f.name for f in run.glob("optimizer_*")) == ["optimizer_004.eqx"]   # only the latest state

    file = ck.export_model(run, tmp_path / "head.eqx", checkpoint=3)
    model, header = ck.load_portable(file)
    assert header["source"] == {"directory": "run", "checkpoint": 3, "step": 300}
    assert header["script_params"] == {"lr": 1e-3} and header["format"] == ck.PORTABLE_FORMAT
    x, z = jnp.array([0.1, -0.2, 0.3]), jnp.linspace(-1, 1, 10)
    assert jnp.allclose(model.score(x, 0.3, z), heads[2].score(x, 0.3, z))
    assert file.stat().st_size < 1.1 * (run / "checkpoint_step0000300_003.eqx").stat().st_size + 4096

    (tmp_path / "other.eqx").write_bytes(b'{"format": "other"}\n')
    with pytest.raises(ValueError, match="not a"):
        ck.load_portable(tmp_path / "other.eqx")


@pytest.mark.slow
def test_a_whole_posterior_model_round_trips(tmp_path):
    from gaia_asteroseismology.amortized.encoder import EncoderConfig
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.stream import draw_stars, pack

    model = build_posterior(EncoderConfig(width=16, depth=1, heads=2, n_frequencies=4, summary=8),
                            HeadConfig(width=16, blocks=1), jax.random.PRNGKey(5))
    model = trained_like(model, jax.random.PRNGKey(6))
    ck.save_checkpoint(tmp_path, model, 10)
    h = ck.load_hyperparameters(tmp_path)
    assert h["model_architecture"] == "posterior_model" and h["encoder"]["width"] == 16 and h["head"]["summary"] == 8
    loaded, n, step = ck.load_model(tmp_path)
    batch = pack(draw_stars(3, np.random.default_rng(1))[0])
    assert np.allclose(loaded.encoder.encode(batch), model.encoder.encode(batch), atol=1e-6)
    assert loaded.space == model.space
    file = ck.export_model(tmp_path, tmp_path / "model.eqx")
    portable, _ = ck.load_portable(file)
    assert np.allclose(portable.encoder.encode(batch), model.encoder.encode(batch), atol=1e-6)


@pytest.mark.slow
def test_a_posterior_model_with_mixture_inputs_and_a_skip_round_trips(tmp_path):
    """The head reads the encoder's summary and its skip (lab notebook A29); both survive a checkpoint."""
    from gaia_asteroseismology.amortized.encoder import EncoderConfig
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.stream import draw_stars, pack

    config = EncoderConfig(width=16, depth=1, heads=2, n_frequencies=4, summary=8, inputs="mixture", skip=4)
    model = trained_like(build_posterior(config, HeadConfig(width=16, blocks=1), jax.random.PRNGKey(5)),
                         jax.random.PRNGKey(6))
    ck.save_checkpoint(tmp_path, model, 10)
    h = ck.load_hyperparameters(tmp_path)
    assert h["encoder"]["inputs"] == "mixture" and h["encoder"]["skip"] == 4 and h["head"]["summary"] == 12
    loaded, _, _ = ck.load_model(tmp_path)
    batch = pack(draw_stars(3, np.random.default_rng(1))[0])
    assert np.allclose(loaded.encoder.encode(batch), model.encoder.encode(batch), atol=1e-6)
