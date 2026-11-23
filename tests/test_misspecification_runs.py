"""Studies 52 and 53 (``misspecification-grid``, ``misspecification-summary``): both runs validate offline with
CPU-only, single-threaded tasks; and (slow) a two-sampling LSP run end to end, its figures drawn from the summary."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["52_lsp_misspecification.py", "53_jitter_misspecification.py"])
def test_the_runs_validate(name):
    study = load(name)
    for local in (False, True):
        validate_run(study.run(local=local))
    grid = study.run().stages[0]
    assert grid.count == 24 and grid.resources["cpus_per_task"] == 1 and "gres" not in grid.resources
    assert grid.resources["environment"]["JAX_PLATFORMS"] == "cpu"


@pytest.mark.slow
def test_a_small_lsp_run_end_to_end(tmp_path, monkeypatch):
    study = load("52_lsp_misspecification.py")
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path, force=True)
    z = np.load(tmp_path / "summary" / "results.npz")
    assert z["nu_c"].size == 2 * 72 and np.all(np.isfinite(z["loss_nu"])) and np.all(z["loss_nu"] >= 0.99)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path))
    numbers = study.figures(tmp_path / "summary")
    assert set(numbers) >= {"lspBiasBig", "lspLossBig"}
