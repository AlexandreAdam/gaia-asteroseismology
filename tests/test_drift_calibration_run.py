"""Study 28 (each star's information on the drift): its bundle, and its graph end to end on the laptop."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index

pytest.importorskip("jax")
STUDY = Path(__file__).resolve().parents[1] / "studies" / "28_drift_information.py"


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"template", "population", "summary"}
    assert b["template"]["slurm"]["array"] == "0-9" and b["population"]["slurm"]["array"] == "0-19"
    assert b["population"]["slurm"]["cpus_per_task"] == 1 and "gres" not in b["population"]["slurm"]
    assert b["template"]["script_args"]["kind"] == "template" and b["summary"]["script_args"]["counts"] == "10,20"


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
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
    with np.load(tmp_path / "run" / "summary" / "drift_information.npz") as f:
        assert f["periods"].size == 8 and f["population/R_model"].shape[1] == 8
        for key in ("R_model", "R_law", "R_white", "R_g_only"):
            r = f[f"template/{key}"]
            assert np.all(np.isfinite(r)) and np.all((r > 0) & (r <= 1 + 1e-6))
        assert np.all(f["template/R_law"] <= f["template/R_model"] * (1 + 1e-6))      # misspecification costs
    study.figures(tmp_path / "run" / "summary", write_numbers=False)
    assert (tmp_path / "root" / "figures" / "i01_drift_information_periods.pdf").exists()
    assert "median R" in capsys.readouterr().out
