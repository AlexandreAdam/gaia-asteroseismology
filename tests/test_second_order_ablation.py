"""Study 27 (the second-order term ablated): its grid, bundle, and graph end to end on the laptop."""
import sys
from pathlib import Path

import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.scaling import scaling_grid

STUDY = Path(__file__).resolve().parents[1] / "studies" / "27_second_order_ablation.py"


def test_the_grid_separates_the_term_and_the_hinge():
    grid = scaling_grid("second_order")
    assert len(grid) == 10 and {(g["alpha"], g["eta"]) for g in grid} == {(0, 0), (0, 1), (0.1, 0), (1, 0), (1, 1)}
    assert all(g["parameterization"] == "score" and g["sde"] == "cosine" for g in grid)
    assert sorted(g["seed"] for g in grid) == [0] * 5 + [1] * 5
    assert len(scaling_grid("head")) == 8
    with pytest.raises(ValueError):
        scaling_grid("other")


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert b["runs"]["slurm"]["array"] == "0-9" and b["runs"]["script_args"]["grid"] == "second_order"
    assert b["runs"]["script_args"]["accurate_steps"] == 128 and b["runs"]["slurm"]["cpus_per_task"] == 1


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    (tmp_path / "root" / "notes" / "tables").mkdir(parents=True)
    (tmp_path / "root" / "figures").mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    rows = study.figures(tmp_path / "summary", write_numbers=False)
    assert len(rows) == 2 and all("density_error_accurate" in r for r in rows)
    assert "RK4" in capsys.readouterr().out
