"""The network's variants (``train-posterior --parameters xd``, ``--population``): a 2-D head on (x, log Δν), and
heads conditioned on a population density, trained, exported, reloaded and sampled (tiny sizes)."""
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


@pytest.mark.parametrize("parameters, population", [("xd", False), ("xd", True), ("", True)])
def test_a_network_variant_trains_exports_and_samples(tiny_run, parameters, population):
    from gaia_asteroseismology.amortized.checkpoints import load_portable
    from gaia_asteroseismology.amortized.posterior import with_population
    from gaia_asteroseismology.amortized.stream import pack
    from gaia_asteroseismology.tasks.posterior_training import train_posterior
    from gaia_asteroseismology.tasks.registry import TaskContext
    s62, root = tiny_run
    ctx = TaskContext("head", f"train-{parameters or 'seven'}-{population}", 0, 1, root)
    opts = {k: v for k, v in s62.TINY_TRAIN.items()}
    train_posterior(ctx, **opts, parameters=parameters, population=population)
    model, _ = load_portable(ctx.output_dir / "model_00.eqx")
    assert model.encoder.config.population == population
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
