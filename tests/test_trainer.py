"""The trainer (amortized.trainer): schedules, the moving averages, checkpoints, resuming and the time budget."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")
eqx = pytest.importorskip("equinox")
jnp = jax.numpy

from gaia_asteroseismology.amortized import checkpoints as ck  # noqa: E402
from gaia_asteroseismology.amortized.trainer import (  # noqa: E402
    Training,
    ema_beta,
    fit,
    learning_rate,
    power_gamma,
)

TOY = {"model_architecture": "toy"}


def toy():
    return eqx.nn.Linear(3, 1, key=jax.random.PRNGKey(0))


def data(k):
    x = jax.random.normal(k, (32, 3))
    return x, x @ jnp.array([1.0, -2.0, 0.5]) + 0.3


def loss(model, batch, k):
    x, y = batch
    return jnp.mean((jax.vmap(model)(x)[:, 0] - y) ** 2)


def leaves(model):
    return np.concatenate([np.ravel(a) for a in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))])


@pytest.mark.parametrize("sigma_rel", [0.05, 0.1])
def test_power_gamma_has_the_relative_width(sigma_rel):
    g = power_gamma(sigma_rel)          # the profile t^γ on [0, 1]: its standard deviation over its length
    assert np.sqrt((g + 1) / (g + 3)) / (g + 2) == pytest.approx(sigma_rel, rel=1e-6)


def test_averages_start_at_the_first_weights():
    assert float(ema_beta(1.0, Training(ema="power"))) == 0.0
    classical = Training(ema="classical", ema_decay=0.9999)
    assert float(ema_beta(10.0, classical)) == pytest.approx(11 / 20)
    assert float(ema_beta(1e7, classical)) == pytest.approx(0.9999)


def test_schedules():
    t = Training(steps=1000, warmup=100, lr=1.0, schedule="cosine")
    assert float(learning_rate(5000.0, Training(lr=1.0))) == 0.5     # the default: warm-up of 10⁴ steps, then constant
    assert float(learning_rate(10**6, Training(lr=1.0))) == 1.0
    assert float(learning_rate(50.0, t)) == pytest.approx(0.5 * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * 0.05))))
    assert float(learning_rate(1000.0, t)) == pytest.approx(0.01)
    inv = Training(steps=1000, warmup=100, lr=1.0, schedule="inverse_sqrt", decay_steps=400)
    assert float(learning_rate(1600.0, inv)) == pytest.approx(0.5)
    assert float(learning_rate(300.0, inv)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        Training(schedule="linear")


def test_fit_learns_and_saves(tmp_path):
    seen = []
    t = Training(steps=300, lr=0.05, warmup=10, log_every=50, checkpoint_every=100)
    result = fit(toy(), loss, data, t, jax.random.PRNGKey(1), path=tmp_path, checkpoints=(150,),
                 on_checkpoint=lambda i, m, s, lo: seen.append(i), hyperparameters=TOY)
    assert seen == [100, 150, 200, 300] == result.checkpoints and result.stopped == "steps"
    assert result.losses.shape == (6, 3) and result.losses[-1, 1] < 1e-3
    assert [n for n, _, _ in ck.checkpoints(tmp_path)] == [1, 2, 3, 4]
    assert sorted(f.name for f in tmp_path.glob("optimizer_*")) == ["optimizer_004.eqx"]
    assert ck.load_hyperparameters(tmp_path, "script_params")["steps"] == 300
    w = leaves(eqx.tree_deserialise_leaves(ck.find_checkpoint(tmp_path)[2], toy()))
    assert np.allclose(w, leaves(result.model))


def test_iterator_data():
    batches = (data(jax.random.PRNGKey(i)) for i in range(10**6))
    result = fit(toy(), loss, batches, Training(steps=200, lr=0.05, warmup=10), jax.random.PRNGKey(1))
    assert result.losses[-1, 1] < 1e-2


@pytest.mark.slow
def test_resumed_training_equals_the_uninterrupted_one(tmp_path):
    t = Training(steps=12, lr=0.05, warmup=3, log_every=4)
    whole = fit(toy(), loss, data, t, jax.random.PRNGKey(2), path=tmp_path / "whole", hyperparameters=TOY)
    runs = 0
    while ck.load_global_step(tmp_path / "parts") < t.steps:     # each run: one step, then out of time
        part = fit(toy(), loss, data, t, jax.random.PRNGKey(2), path=tmp_path / "parts", max_seconds=0.0,
                   hyperparameters=TOY)
        runs += 1
        assert part.stopped == "time" or part.step == t.steps
    assert runs == t.steps
    assert np.allclose(leaves(part.model), leaves(whole.model), rtol=1e-6, atol=1e-7)
    assert ck.load_global_step(tmp_path / "parts") == 12


def test_mixed_precision_leaves_keep_their_dtypes():
    """A float64 leaf (like the encoder's fixed frequencies) must not promote the float32 weights."""
    class Mixed(eqx.Module):
        lin: eqx.nn.Linear
        fixed: jax.Array

        def __call__(self, x):
            return self.lin(x) + 0.0 * jax.lax.stop_gradient(self.fixed).sum().astype(jnp.float32)

    model = Mixed(eqx.nn.Linear(3, 1, dtype=jnp.float32, key=jax.random.PRNGKey(0)), jnp.ones(2, jnp.float64))
    result = fit(model, lambda m, b, k: jnp.mean((jax.vmap(m)(b[0])[:, 0] - b[1]) ** 2), data,
                 Training(steps=5, lr=0.05, warmup=1, log_every=5, posthoc=()), jax.random.PRNGKey(0))
    assert result.model.lin.weight.dtype == jnp.float32 and result.model.fixed.dtype == jnp.float64


def test_a_non_finite_step_is_skipped(tmp_path):
    """A NaN batch leaves the weights, the moments and the averages as they were (study 27's diverged run)."""
    def poisoned(n):
        for i in range(10**6):
            x, y = data(jax.random.PRNGKey(i))
            yield (x, y.at[0].set(jnp.nan)) if i in n else (x, y)

    t = Training(steps=60, lr=0.05, warmup=5, log_every=10, posthoc=(0.05,), snapshot_every=30)
    clean = fit(toy(), loss, poisoned(()), t, jax.random.PRNGKey(1), path=tmp_path / "clean", hyperparameters=TOY)
    hit = fit(toy(), loss, poisoned((20, 41)), t, jax.random.PRNGKey(1), path=tmp_path / "hit", hyperparameters=TOY)
    assert clean.skipped == 0 and hit.skipped == 2
    assert np.all(np.isfinite(leaves(hit.model))) and np.isfinite(hit.losses[-1, 1]) and hit.losses[-1, 1] < 0.1
    for _, _, file in ck.snapshots(tmp_path / "hit"):                   # the post-hoc averages too
        assert np.all(np.isfinite(leaves(eqx.tree_deserialise_leaves(file, toy()))))
    longer = dataclasses.replace(t, steps=70)                          # and the saved training state resumes
    resumed = fit(toy(), loss, poisoned(()), longer, jax.random.PRNGKey(1), path=tmp_path / "hit", hyperparameters=TOY,
                  script_params=dataclasses.asdict(t))
    assert resumed.step == 70 and np.all(np.isfinite(leaves(resumed.model)))
