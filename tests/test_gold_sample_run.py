"""Study 70 (the gold sample): the run validates offline; its references come first and the arms after them; the
selection is bright-weighted, and its first 12 stars of each stratum are studies 55 and 59's; and (slow) one star
through every arm with a tiny head."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run
from gaia_asteroseismology.tasks.grid_refinement import stratum_slot

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_validates_and_orders_its_jobs():
    study = load("70_gold_sample.py")
    validate_run(study.run())
    validate_run(study.run(local=True, head="/tmp/model.eqx"))
    run = study.run()
    ref, arms = run.stage("reference"), run.stage("arms")
    assert ref.count == arms.count == 128 and arms.depends_on == ("reference",)
    assert run.stage("gold").depends_on == ("reference",) and run.stage("summary").depends_on == ("arms",)
    assert ref.config["stratum_counts"] == arms.config["stratum_counts"] == "20,20,24,32,32"
    assert arms.config["arms"] == "grid,cap5k,settled" and arms.config["no_reference"] is True
    assert ref.resources["cpus_per_task"] == arms.resources["cpus_per_task"] == 1


def test_the_gold_selection_contains_the_old_sixty():
    counts = (20, 20, 24, 32, 32)
    starts = [0, 20, 40, 64, 96]
    for k in range(5):
        for j in range(12):
            assert stratum_slot(starts[k] + j, counts) == stratum_slot(12 * k + j, 12) == (k, j)


@pytest.mark.slow
def test_tiny_head_then_one_star_through_every_arm(tmp_path):
    """A tiny template head trained, then one star of the gold selection through the arms job: the grid, the kernel
    arms, the network's flow unguided and Tweedie-guided (S1) and the corrector T, into the summary."""
    head = load("58_template_head.py").run(local=True)
    for stage in head.stages:
        for i in range(stage.count):
            run_index(head, stage.name, i, tmp_path / "head", force=True)
    run = load("70_gold_sample.py").run(local=True, head=str(tmp_path / "head" / "train" / "model_00.eqx"))
    for name in ("arms", "summary"):
        run_index(run, name, 0, tmp_path / "gold", force=True)
    row = json.loads((tmp_path / "gold" / "summary" / "summary.json").read_text())[0]
    z = np.load(tmp_path / "gold" / "summary" / "grids.npz")
    for arm in ("grid", "tmpd64", "flow64", "is256", "pop256", "temper256"):
        assert np.isfinite(z[f"0/{arm}/terms"]).all(), arm
    assert row["temper256"]["stages"] >= 1 and 0 < row["temper256"]["acceptance"] <= 1
