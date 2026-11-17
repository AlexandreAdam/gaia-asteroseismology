"""Study 33 (the straight path against cosine and VE): its grid, the matched range, the bundle, and the graph end to end
on the laptop."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.amortized.sde import straight_matched
from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.scaling import scaling_grid

STUDY = Path(__file__).resolve().parents[1] / "studies" / "33_straight_path.py"


def test_the_grid_is_the_straight_path_at_two_ranges_and_two_seeds():
    grid = scaling_grid("straight")
    assert len(grid) == 4 and all(g["sde"] == "straight" and g["parameterization"] == "score" for g in grid)
    assert {(g["range"], g["seed"]) for g in grid} == {("own", 0), ("own", 1), ("cosine", 0), ("cosine", 1)}


def test_the_matched_straight_path_covers_cosines_range_in_lambda():
    from gaia_asteroseismology.amortized.benchmarks import matched

    def lam(sde, t):
        return float(np.log(sde.mu(np.float64(t)) / sde.sigma(np.float64(t))))

    cos, straight = matched("cosine", 1e-5), straight_matched(1e-5)
    assert abs(lam(straight, straight.T) - lam(cos, cos.T)) < 1e-6
    assert abs(float(straight.sigma(straight.epsilon)) - 1e-5) < 1e-8 and isinstance(straight.T, float)
    assert lam(matched("straight", 1e-5), 0.999) < lam(straight, straight.T) - 1.5     # its own range reaches further


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert b["runs"]["slurm"]["array"] == "0-3" and b["runs"]["script_args"]["grid"] == "straight"
    assert b["runs"]["script_args"]["accurate_steps"] == 128 and b["runs"]["slurm"]["cpus_per_task"] == 1


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    for sub in ("notes/tables", "figures", "data"):
        (tmp_path / "root" / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDY)
    run = study.run(local=True)
    out = tmp_path / "runs" / "straight-path-v0"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    summary = study.figures(out / "summary", write_numbers=False)     # no stored cosine or VE runs here: only its own
    assert [e["label"] for e in summary] == ["straight"] and np.isfinite(summary[0]["efficiency_accurate"])
    assert "RK4" in capsys.readouterr().out
    assert (tmp_path / "root" / "figures" / "ab01_straight_path.pdf").exists()
