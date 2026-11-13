"""E2 (design M5d, study 18): the profiling run's bundle asks for A100s at most 2 at a time; its graph runs here."""
import json
from pathlib import Path

import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.profiling import configurations

STUDY = Path(__file__).resolve().parents[1] / "studies" / "18_profiling.py"


def test_configurations_are_batches_outer_chunks_inner():
    assert configurations("5,10", "32,64") == [(5, 32), (5, 64), (10, 32), (10, 64)]


def test_bundle_sweeps_on_a100s_two_at_a_time():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"set", "batches", "chunks", "cpu", "summary"}
    assert b["batches"]["slurm"]["array"] == "0-3%2" and b["chunks"]["slurm"]["array"] == "0-2%2"
    assert b["batches"]["slurm"]["constraint"] == "a100" and "gres" not in b["cpu"]["slurm"]
    assert b["batches"]["script_args"]["batches"] == "5,10,20,40" and b["chunks"]["script_args"]["chunks"] == "32,128,256"
    assert b["set"]["script_args"]["n_stars"] == 80
    assert set(b["summary"]["dependencies"]) == {"batches", "chunks", "cpu"}


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys):
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    profiles = json.loads((tmp_path / "summary" / "profiles.json").read_text())["profiles"]
    assert [(p["stage"], p["batch"], p["chunk"]) for p in profiles] == [
        ("batches", 1, 16), ("batches", 2, 16), ("chunks", 1, 8), ("chunks", 1, 32), ("cpu", 1, 16)]
    assert all(c["compile_seconds"] > 0 and c["seconds_per_star"] > 0 for p in profiles for c in p["calls"])
    study.figures(tmp_path / "summary")
    assert "configurations" in capsys.readouterr().out
