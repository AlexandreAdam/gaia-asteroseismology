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
    assert grid.count == 60 and grid.config["head"] == "method-arms-v0/head/model.eqx" and grid.depends_on == ("head",)
    head_cfg = arms.run().stage("head").config
    assert head_cfg["model_dir"] == "template-head-v0/train/model_00" and head_cfg["step"] == 1_000_000
    assert head_cfg["sigma_rels"] == grid.config["head_widths"]
    assert head.run().stage("train").config["snapshot_every"] == 25_000
    assert head.run().stage("train").config["partial_ok"] is True
    more = head.run().stage("train-more")
    assert more.config["model_stage"] == "train" and more.depends_on == ("train",)
    assert grid.config["no_reference"] is True and grid.resources["cpus_per_task"] == 1


@pytest.mark.slow
def test_tiny_head_then_the_arms(tmp_path):
    head = load("58_template_head.py").run(local=True)
    for stage in head.stages:
        for i in range(stage.count):
            run_index(head, stage.name, i, tmp_path / "head", force=True)
    model = tmp_path / "head" / "train" / "model_00.eqx"
    assert model.exists()
    from gaia_asteroseismology.tasks import Run, Stage
    export = Run("export", (Stage("head", "export-head", {"model_dir": str(tmp_path / "head" / "train" / "model_00"),
                                                         "step": 8, "sigma_rels": "0.05,0.1"}),))
    run_index(export, "head", 0, tmp_path / "export", force=True)           # step 8 and two averages as head files
    for name in ("model.eqx", "model_0.05.eqx", "model_0.1.eqx"):
        assert (tmp_path / "export" / "head" / name).exists()
    model = tmp_path / "export" / "head" / "model.eqx"
    latest = run_index(type(export)("export3", (type(export.stages[0])("head", "export-head", {          # step -1: the latest
        "model_dir": str(tmp_path / "head" / "train" / "model_00"), "step": -1}),)), "head", 0, tmp_path / "y", force=True)
    assert latest["result"]["step"] == 8 and (tmp_path / "y" / "head" / "model.eqx").exists()
    with pytest.raises(FileNotFoundError):
        run_index(type(export)("export2", (type(export.stages[0])("head", "export-head", {
            "model_dir": str(tmp_path / "head" / "train" / "model_00"), "step": 5}),)), "head", 0, tmp_path / "x",
            force=True)
    study = load("59_method_arms.py")
    run = study.run(local=True, head=str(model))
    grid = run.stage("grid")
    run = type(run)(run.name, (type(grid)(grid.name, grid.task, {**grid.config, "head_widths": "0.05,0.1",
                                                                 "width_draws": 128}, count=1), run.stages[-1]))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path / "arms", force=True)
    row = json.loads((tmp_path / "arms" / "summary" / "summary.json").read_text())[0]
    z = np.load(tmp_path / "arms" / "summary" / "grids.npz")
    assert study.arm_names(row) == ["flow64", "guided256", "hybrid100", "is256", "pop256", "tmpd64", "w0.05", "w0.1"]
    for arm in study.arm_names(row):
        assert np.isfinite(z[f"0/{arm}/terms"]).all() and np.isfinite(z[f"0/{arm}/se"]).all()
        assert row[arm]["ess"] >= 1 and row[arm]["evaluations"] > 0
    assert z["0/head/z"].shape[1] == 4
    assert np.all(np.isfinite(z["0/guided256/ess_population"]))
