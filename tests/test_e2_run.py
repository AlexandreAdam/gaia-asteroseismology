"""E2 (design M5d, study 18): the profiling run profiles A100 80 GB and H100 80 GB, arrays uncapped; its graph runs here."""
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


def test_bundle_profiles_both_gpus_without_a_cap():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"set", "env-h100", "batches-a100", "chunks-a100", "joint-a100", "batches-h100", "chunks-h100",
                      "joint-h100", "cpu-genoa", "cpu-icelake", "cpu-rome", "summary"}
    assert {b[f"{s}-a100"]["slurm"]["constraint"] for s in ("batches", "chunks", "joint")} == {"a100-80gb"}
    assert {b[f"{s}-h100"]["slurm"]["constraint"] for s in ("batches", "chunks", "joint")} == {"h100-80gb"}
    assert b["env-h100"]["slurm"]["constraint"] == "h100-80gb" and "env-h100" in b["batches-h100"]["dependencies"]
    assert "env-h100" not in b["batches-a100"]["dependencies"]
    assert b["batches-a100"]["slurm"]["array"] == "0-2" and b["chunks-h100"]["slurm"]["array"] == "0-1"
    assert b["batches-a100"]["script_args"]["chunks"] == "256"
    for name, cores in (("genoa", 96), ("icelake", 64), ("rome", 128)):
        job = b[f"cpu-{name}"]
        assert job["slurm"]["constraint"] == name and job["slurm"]["cpus_per_task"] == cores
        assert job["script_args"]["workers"] == cores // 2 and job["script_args"]["n_stars"] == cores
        assert "gres" not in job["slurm"] and job["script"].endswith("profile-workers")
    assert b["set"]["script_args"]["n_stars"] == 160 and len(b["summary"]["dependencies"]) == 9


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys):
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    profiles = json.loads((tmp_path / "summary" / "profiles.json").read_text())["profiles"]
    stages = [p["stage"] for p in profiles]
    assert stages == ["batches-a100"] * 2 + ["chunks-a100"] * 2 + ["joint-a100", "batches-h100", "batches-h100",
                      "chunks-h100", "chunks-h100", "joint-h100", "cpu-genoa", "cpu-icelake", "cpu-rome"]
    gpu = [p for p in profiles if p.get("mode") != "workers"]
    assert not any(p["oom"] for p in gpu) and all(p["complete"] and p["device_kind"] for p in gpu)
    cpu = [p for p in profiles if p.get("mode") == "workers"]
    assert all(p["n_stars"] == 2 and p["status"] == {"ok": 2} and p["stars_per_hour_node"] > 0 for p in cpu)
    assert all(c["compile_seconds"] > 0 and c["seconds_per_star"] > 0 for p in gpu for c in p["calls"])
    study.figures(tmp_path / "summary", write_numbers=False)
    assert "configurations" in capsys.readouterr().out


def test_out_of_memory_is_recorded_not_raised(tmp_path, monkeypatch):
    study = load_study(STUDY)
    run = study.run(local=True)
    run_index(run, "set", 0, tmp_path)

    def exhausted(*args, **kwargs):
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 81.2GiB")

    monkeypatch.setattr("gaia_asteroseismology.star_inference.batched_evidence.evidences_batch", exhausted)
    record = run_index(run, "joint-a100", 0, tmp_path)
    profile = json.loads((tmp_path / "joint-a100" / "0.json").read_text())
    assert record["result"]["oom"] and profile["oom"] and len(profile["calls"]) == 1


def test_other_errors_still_fail(tmp_path, monkeypatch):
    study = load_study(STUDY)
    run = study.run(local=True)
    run_index(run, "set", 0, tmp_path)

    def broken(*args, **kwargs):
        raise ValueError("a real bug")

    monkeypatch.setattr("gaia_asteroseismology.star_inference.batched_evidence.evidences_batch", broken)
    with pytest.raises(ValueError, match="a real bug"):
        run_index(run, "joint-a100", 0, tmp_path)
