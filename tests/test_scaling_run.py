"""Study 24 (the scaling run): the bundle asks for one GPU array of 24, and the toy graph runs end to end."""
import json
import sys
from pathlib import Path

import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.scaling import scaling_grid

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def test_the_grid_has_8_configurations_and_the_smoke_run_picks_the_slowest():
    grid = scaling_grid()
    assert len(grid) == 8 and len({json.dumps(g, sort_keys=True) for g in grid}) == 8
    assert {g["parameterization"] for g in grid} == {"score", "energy"}
    assert grid[3] == {"sde": "cosine", "parameterization": "energy", "width": 512, "alpha": 1.0, "eta": 1.0, "seed": 0}


def test_bundles_ask_for_a100s():
    for name, array in (("24_scaling_run.py", "0-7"), ("24_scaling_smoke.py", None)):
        b = bundle(load_study(STUDIES / name).run(), "abc")
        assert b["runs"]["slurm"]["gres"] == "gpu:1" and b["runs"]["slurm"]["constraint"] == "a100-80gb"
        assert b["runs"]["slurm"].get("array") == array
        assert b["summary"]["dependencies"] == ["runs"] and "gres" not in b["summary"]["slurm"]


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    (tmp_path / "root" / "notes").mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))     # figures and tables away from the working tree
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDIES / "24_scaling_run.py")
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    grid = json.loads((tmp_path / "summary" / "grid.json").read_text())
    assert len(grid["runs"]) == 2 and grid["missing"] == []
    from gaia_asteroseismology.amortized.checkpoints import load_model, read_loss_file
    from gaia_asteroseismology.tasks.scaling import scaling_grid
    head, n, step = load_model(tmp_path / "runs" / "run_01")                # rebuilt from its directory alone
    assert (n, step) == (2, 200) and head.config.parameterization == scaling_grid()[1]["parameterization"]
    assert [r["step"] for r in read_loss_file(tmp_path / "runs" / "run_01")] == [100, 200]
    study.figures(tmp_path / "summary", write_numbers=False)
    assert "ms/step" in capsys.readouterr().out
