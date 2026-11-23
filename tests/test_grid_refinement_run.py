"""Study 45's runs (``grid-refine``, ``grid-summary``): both studies' runs validate against the tasks' options, offline;
and (slow) one tiny star end to end, its rounds logged, the summary holding both grids and their terms."""
import importlib.util
import json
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


def test_the_runs_validate():
    for name in ("45_grid_refinement.py", "45_grid_refinement_profile.py"):
        study = load(name)
        for local in (False, True):
            validate_run(study.run(local=local))
    full = load("45_grid_refinement.py").run()
    assert full.stages[0].count == 64 and full.stages[0].resources["gres"] == "gpu:1"
    assert full.stages[0].resources["cpus_per_task"] == 1


@pytest.mark.slow
def test_one_tiny_star_end_to_end(tmp_path, capsys):
    study = load("45_grid_refinement.py")
    run = study.run(local=True)
    stage = run.stages[0]
    tiny = type(stage)(stage.name, stage.task, {**stage.config, "max_cells": 1400, "reference_cells": 1400,
                                                "offsets_x": "0", "offsets_d": "0"}, count=1)
    run = type(run)(run.name, (tiny, run.stages[1]))
    run_index(run, "grid", 0, tmp_path, force=True)
    log = capsys.readouterr().out                             # every round in the job's log, both runs finished
    assert "ms per evaluation" in log and "grid: done" in log and "reference: done" in log
    run_index(run, "summary", 0, tmp_path, force=True)
    rows = json.loads((tmp_path / "summary" / "summary.json").read_text())
    z = np.load(tmp_path / "summary" / "grids.npz")
    assert len(rows) == 1 and {"grid", "reference"} <= rows[0].keys()
    assert z["0/grid/terms"].shape == (1,) and np.isfinite(z["0/reference/terms"]).all()
    assert z["0/grid/coarse"].shape[1] == 10
