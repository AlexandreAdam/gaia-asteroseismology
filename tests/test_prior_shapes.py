"""The prior-shape benchmark (amortized.prior_shapes; study 29): exact targets, and the study's graph on the laptop."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from gaia_asteroseismology.amortized import prior_shapes as ps  # noqa: E402
from gaia_asteroseismology.jobs.bundles import bundle  # noqa: E402
from gaia_asteroseismology.jobs.commands import load_study  # noqa: E402
from gaia_asteroseismology.tasks import run_index  # noqa: E402

STUDY = Path(__file__).resolve().parents[1] / "studies" / "29_prior_shape.py"


@pytest.mark.parametrize("shape", list(ps.SHAPES))
def test_targets_are_normalized_and_their_draws_follow_them(shape):
    for m0, s0 in ((-1.0, 0.01), (-1.02, 0.01), (0.0, 3.0), (-1.3, 0.3)):
        g = np.linspace(-2.2, 2.2, 200_001)
        x = np.stack([g, np.zeros_like(g), np.zeros_like(g)], 1)
        dens = np.exp(np.asarray(ps.log_target(jnp.asarray(x), m0, s0, 0.0, 0.0, shape))
                      - (-0.5 * np.log(2 * np.pi * ps.S1**2) - 0.5 * np.log(2 * np.pi * ps.S2**2)))
        assert np.trapezoid(dens, g) == pytest.approx(1.0, abs=2e-3)
        draws = np.asarray(ps.sample_targets(jax.random.PRNGKey(1), jnp.array([m0]), jnp.array([s0]), jnp.zeros(1),
                                             jnp.zeros(1), shape, 20_000))[0, :, 0]
        if shape == "box":                                  # the truncated normal's mean (a quadrature misses the wall)
            from scipy.stats import truncnorm
            expected = truncnorm.mean((-1 - m0) / s0, (1 - m0) / s0, loc=m0, scale=s0)
            assert np.all(np.abs(draws) <= 1.0)
        else:
            expected = np.trapezoid(g * dens, g)
        assert draws.mean() == pytest.approx(expected, abs=4 * draws.std() / np.sqrt(draws.size) + 1e-5)


@pytest.mark.slow
def test_bundle_and_local_graph(tmp_path, capsys, monkeypatch):
    b = bundle(load_study(STUDY).run(), "abc")
    assert b["runs"]["slurm"]["array"] == "0-5" and b["runs"]["slurm"]["cpus_per_task"] == 1
    (tmp_path / "root" / "notes" / "tables").mkdir(parents=True)
    (tmp_path / "root" / "figures").mkdir(parents=True)
    (tmp_path / "root" / "data").mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path / "run")
    rows = study.figures(tmp_path / "run" / "summary", write_numbers=False)
    assert len(rows) == 6 and {r["shape"] for r in rows} == set(ps.SHAPES)
    assert (tmp_path / "root" / "figures" / "a01_prior_shape_efficiency.pdf").exists()
    assert "past the wall" in capsys.readouterr().out
