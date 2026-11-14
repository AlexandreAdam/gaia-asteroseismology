"""E3 (the classical pipeline on 10⁴ simulated DR4 stars): the bundle, and the graph run end to end with its report."""
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.pipeline import pit

STUDY = Path(__file__).resolve().parents[1] / "studies" / "e3_mixture_10k.py"


def test_pit_is_the_posterior_mass_below_the_truth():
    values, w = np.array([1.0, 2.0, 3.0, 4.0]), np.full(4, 0.25)
    assert pit(values, w, 2.5) == pytest.approx(0.5)
    assert pit(values, w, 3.0) == pytest.approx(0.625)          # half the mass at the truth
    assert pit(values, w, 0.0) == 0.0 and pit(values, w, 9.0) == pytest.approx(1.0)


def test_bundle_is_five_jobs_with_two_arrays_of_a_hundred():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"set", "shards", "calibration", "merge", "summary"}
    assert b["shards"]["slurm"]["array"] == "0-99" and b["calibration"]["slurm"]["array"] == "0-99"
    assert b["shards"]["slurm"]["constraint"] == "a100-80gb" and b["shards"]["script_args"]["batch"] == 20
    assert b["set"]["script_args"]["n_stars"] == 10_000 and b["merge"]["slurm"]["mem"] == "128G"
    assert set(b["summary"]["dependencies"]) == {"merge", "set", "calibration"}
    assert b["summary"]["script_args"]["calibration_stage"] == "calibration"


@pytest.mark.slow
def test_local_run_end_to_end_with_the_report(tmp_path, capsys):
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    summary = tmp_path / "summary"
    cal = json.loads((summary / "calibration.json").read_text())
    src = json.loads((summary / "sources.json").read_text())
    assert len(cal) == 6 and len(src["source_id"]) == 6
    assert all(r["u_numax"] is None or 0 <= r["u_numax"] <= 1 for r in cal)
    d = study.figures(summary, write_numbers=False)
    assert d["p"].shape == (6, 3) and "in their true class" in capsys.readouterr().out
