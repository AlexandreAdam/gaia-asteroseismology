"""Post-hoc averages (amortized.posthoc): the synthesis reproduces averages tracked during training."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
eqx = pytest.importorskip("equinox")
jnp = jax.numpy

from gaia_asteroseismology.amortized import checkpoints as ck  # noqa: E402
from gaia_asteroseismology.amortized import posthoc  # noqa: E402
from gaia_asteroseismology.amortized.trainer import Training, fit, power_gamma  # noqa: E402

TOY = {"model_architecture": "toy"}


def toy():
    return eqx.nn.Linear(4, 1, key=jax.random.PRNGKey(0))


def data(k):
    """A target that drifts with nothing: the noise keeps the weights wandering, so averages of different widths
    differ."""
    k1, k2 = jax.random.split(k)
    x = jax.random.normal(k1, (8, 4))
    return x, x @ jnp.array([1.0, -2.0, 0.5, 0.0]) + jax.random.normal(k2, (8,))


def loss(model, batch, k):
    x, y = batch
    return jnp.mean((jax.vmap(model)(x)[:, 0] - y) ** 2)


def flat(model):
    return np.concatenate([np.ravel(a) for a in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    path = tmp_path_factory.mktemp("posthoc")
    t = Training(steps=2000, lr=0.05, warmup=10, schedule="constant", posthoc=(0.05, 0.08, 0.12),
                 snapshot_every=100, log_every=500)
    fit(toy(), loss, data, t, jax.random.PRNGKey(1), path=path, hyperparameters=TOY)
    return path


def test_profile_dot_is_the_l2_product():
    t, g = 1.0, power_gamma(0.1)
    tau = np.linspace(0, t, 200_001)[1:]
    p = (g + 1) * tau**g / t ** (g + 1)
    q = (power_gamma(0.05) + 1) * tau ** power_gamma(0.05) / 0.7 ** (power_gamma(0.05) + 1) * (tau <= 0.7)
    assert posthoc.profile_dot(1.0, g, 1.0, g) == pytest.approx(np.trapezoid(p * p, tau), rel=1e-3)
    assert posthoc.profile_dot(0.7, power_gamma(0.05), 1.0, g) == pytest.approx(np.trapezoid(q * p, tau), rel=1e-3)


def test_a_tracked_average_is_reproduced(run):
    model, info = posthoc.synthesize(run, 0.08, model=toy())
    tracked = eqx.tree_deserialise_leaves(
        [f for s, r, f in ck.snapshots(run) if s == 2000 and abs(r - 0.08) < 1e-4][0], toy())
    assert info["profile_error"] < 1e-6 and info["max_weight"] == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(flat(model), flat(tracked), atol=1e-6)


def test_a_third_average_from_two_others(run):
    """σ_rel = 0.08, tracked, synthesized from the 0.05 and 0.12 snapshots only."""
    model, info = posthoc.synthesize(run, 0.08, lengths=(0.05, 0.12), model=toy())
    tracked = eqx.tree_deserialise_leaves(
        [f for s, r, f in ck.snapshots(run) if s == 2000 and abs(r - 0.08) < 1e-4][0], toy())
    narrow = eqx.tree_deserialise_leaves(
        [f for s, r, f in ck.snapshots(run) if s == 2000 and abs(r - 0.05) < 1e-4][0], toy())
    assert info["profile_error"] < 0.01 and info["max_weight"] < 100 and sum(info["weights"]) == pytest.approx(1.0)
    spread = np.abs(flat(tracked) - flat(narrow)).max()
    assert spread > 1e-3                                           # the averages do differ
    assert np.abs(flat(model) - flat(tracked)).max() < 0.02 * spread      # 0.24% measured


def test_earlier_steps_and_refusals(run):
    _, info = posthoc.synthesize(run, 0.1, step=1000, model=toy())
    assert max(s for s, _ in info["snapshots"]) == 1000
    with pytest.raises(ValueError, match="not representable"):
        posthoc.synthesize(run, 0.27, lengths=(0.05,), model=toy())     # far outside one narrow length
    with pytest.raises(ValueError):
        posthoc.synthesize(run, 0.3, model=toy())


@pytest.mark.slow
def test_export(run, tmp_path):
    from gaia_asteroseismology.amortized.score import HeadConfig, build_head

    head = build_head(HeadConfig(width=8, blocks=1), 4, jax.random.PRNGKey(0))
    path = tmp_path / "head"
    for step in (100, 200):
        for r in (0.05, 0.1):
            ck.save_snapshot(path, head, step, r)
    with pytest.warns(UserWarning, match="profile error"):                # two snapshot steps: a rough profile
        file = posthoc.export_posthoc(path, tmp_path / "head.eqx", 0.07)
    model, header = ck.load_portable(file)
    assert header["source"]["posthoc"]["sigma_rel"] == 0.07 and header["source"]["posthoc"]["step"] == 200
    assert np.allclose(flat(model), flat(head), atol=1e-6)           # every snapshot equal: so is any average
