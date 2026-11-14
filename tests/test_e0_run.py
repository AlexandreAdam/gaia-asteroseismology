"""E0 (design M5d): the smoke run's graph runs end to end on the laptop's CPU, and its bundle asks for GPUs."""
import json
from pathlib import Path

import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index

STUDY = Path(__file__).resolve().parents[1] / "studies" / "e0_gpu_smoke.py"


def test_bundle_asks_for_a100s_and_orders_the_stages():
    run = load_study(STUDY).run()
    b = bundle(run, "abc")
    assert b["env"]["slurm"]["partition"] == "gpu" and b["env"]["slurm"]["constraint"] == "a100-80gb"
    assert b["env"]["slurm"]["gres"] == "gpu:1"
    assert b["env"]["environment"] == {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    assert b["shards"]["slurm"]["array"] == "0-1" and set(b["shards"]["dependencies"]) == {"set", "env"}
    assert b["summary"]["dependencies"] == ["merge", "set", "env"]
    assert "constraint" not in b["merge"]["slurm"]


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys):
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    env = json.loads((tmp_path / "summary" / "env_environment.json").read_text())
    assert env["x64"] and env["agreement"]["max_abs_diff"] < 1e-8
    assert env["agreement"]["compile_seconds_device"] > 0 and env["agreement"]["compile_seconds_cpu"] > 0
    assert json.loads((tmp_path / "summary" / "summary.json").read_text())["status"] == {"ok": 4}
    study.figures(tmp_path / "summary", write_numbers=False)
    assert "device vs CPU" in capsys.readouterr().out
