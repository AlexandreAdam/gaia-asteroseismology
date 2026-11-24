"""Studies 58 and 59 (the template head; T1.15 (c)'s random arms): both runs validate offline; and (slow) a tiny template
head trained, then one star through every random arm into the summary."""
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
    head, arms = load("58_template_head.py"), load("59_method_arms.py")
    for local in (False, True):
        validate_run(head.run(local=local))
    validate_run(arms.run())
    validate_run(arms.run(local=True, head="/tmp/model.eqx"))
    train = head.run().stage("train")
    assert train.config["template"] is True and train.resources["gres"] == "gpu:1"
    grid = arms.run().stage("grid")
    assert grid.count == 60 and grid.config["head"].startswith("template-head-v0/")
    assert grid.config["no_reference"] is True and grid.resources["cpus_per_task"] == 1


@pytest.mark.slow
def test_tiny_head_then_the_arms(tmp_path):
    head = load("58_template_head.py").run(local=True)
    for stage in head.stages:
        for i in range(stage.count):
            run_index(head, stage.name, i, tmp_path / "head", force=True)
    model = tmp_path / "head" / "train" / "model_00.eqx"
    assert model.exists()
    study = load("59_method_arms.py")
    run = study.run(local=True, head=str(model))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path / "arms", force=True)
    row = json.loads((tmp_path / "arms" / "summary" / "summary.json").read_text())[0]
    z = np.load(tmp_path / "arms" / "summary" / "grids.npz")
    assert study.arm_names(row) == ["hybrid100", "is256"]
    for arm in study.arm_names(row):
        assert np.isfinite(z[f"0/{arm}/terms"]).all() and np.isfinite(z[f"0/{arm}/se"]).all()
        assert row[arm]["ess"] >= 1 and row[arm]["evaluations"] > 0
    assert z["0/head/z"].shape[1] == 4
