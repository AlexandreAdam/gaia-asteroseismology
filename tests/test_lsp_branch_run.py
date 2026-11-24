"""Study 56's run (``grid-refine`` with several LSP conditions): it validates offline, its indices map to (condition,
star) as the study says; and (slow) one tiny star under two conditions end to end, through the study's table."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load():
    spec = importlib.util.spec_from_file_location("lsp_branch", STUDIES / "56_lsp_branch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_validates():
    study = load()
    for local in (False, True):
        validate_run(study.run(local=local))
    grid = study.run().stages[0]
    assert grid.count == 60 and grid.resources["cpus_per_task"] == 1 and grid.resources["gres"] == "gpu:1"
    assert grid.config["stars"].split(",")[:4] == ["0", "1", "2", "12"]       # study 55's first three a stratum
    assert len(grid.config["inject_lsp"].split("/")) == len(study.CONDITIONS)


@pytest.mark.slow
def test_one_star_two_conditions(tmp_path):
    study = load()
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path, force=True)
    rows = json.loads((tmp_path / "summary" / "summary.json").read_text())
    z = dict(np.load(tmp_path / "summary" / "grids.npz"))
    assert [r["condition"] for r in rows] == [0, 1]
    assert rows[0]["injected_lsp"] is None and rows[1]["injected_lsp"]["period"] == 1500
    study.CONDITIONS = {"none": "none", "strong": "8,1500,5"}
    t = study.table(z, rows)
    assert [r["condition"] for r in t] == ["none", "strong"]
    assert all(np.isfinite(r["bias_x_B"]) and r["sd_x_B"] > 0 for r in t)
    assert t[1]["log_ratio"] > t[0]["log_ratio"]
