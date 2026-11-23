"""Study 47 (``evaluator-benchmark``, ``benchmark-summary``): the run validates offline with one GPU and CPU-only stages;
sets of cells of different sizes share their first cells; the node counts' comparison keeps the spread and drops the
constant; and (slow) a tiny benchmark end to end, its summary holding every arm."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run
from gaia_asteroseismology.tasks.evaluator_benchmark import benchmark_cells

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load():
    spec = importlib.util.spec_from_file_location("study47", STUDIES / "47_evaluator_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_validates_with_one_gpu_and_cpu_only_stages():
    study = load()
    for local in (False, True):
        validate_run(study.run(local=local))
    stages = {s.name: s for s in study.run().stages}
    assert stages["gpu"].resources["gres"] == "gpu:1" and stages["gpu"].resources["cpus_per_task"] == 1
    for name in ("cpu1", "cpu8"):
        assert stages[name].resources["environment"]["JAX_PLATFORMS"] == "cpu" and "gres" not in stages[name].resources
    assert stages["summary"].depends_on == ("gpu", "cpu1", "cpu8")


def test_sets_of_different_sizes_share_their_first_cells():
    theta = np.array([1.0, 0.05, 0.0, 0.0, 1.0, 0.0, 0.0])
    (a1, b1), (c1, d1) = benchmark_cells(theta, 10, 0.15, 7)
    (a2, b2), (c2, d2) = benchmark_cells(theta, 25, 0.15, 7)
    assert np.allclose(c1, c2[:10]) and np.allclose(d1, d2[:10])
    assert not np.allclose(a1, c1)                            # the two sets differ


def test_the_node_comparison_drops_the_constant_and_keeps_the_spread():
    study = load()
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 3, 200)
    jitter = rng.normal(0, 0.01, 300)
    arms = [{"nodes": "7x9", "log_like": ref.tolist()},
            {"nodes": "5x5", "log_like": (np.concatenate([ref, rng.normal(0, 3, 100)]) + 2.0 + jitter).tolist()}]
    out = study.node_spread(arms)["5x5"]
    assert abs(out["offset"] - 2.0) < 0.01 and out["spread"] < 0.02 and out["max_dev"] < 0.05


@pytest.mark.slow
def test_a_tiny_benchmark_end_to_end(tmp_path):
    run = load().run(local=True)
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path, force=True)
    rows = json.loads((tmp_path / "summary" / "summary.json").read_text())
    assert set(rows) == {"gpu", "cpu1", "cpu8"}
    arms = rows["cpu1"]["arms"]
    assert len(arms) == 4 and all(a["ms_per_cell"] > 0 and len(a["log_like"]) == a["cells"] for a in arms)
