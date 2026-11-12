"""The jobs layer (design M5d.2) against autoslurm's local profile and a fake sbatch that runs the scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

autoslurm = pytest.importorskip("autoslurm")

from autoslurm import storage  # noqa: E402
from autoslurm.utils import save_config  # noqa: E402

from gaia_asteroseismology.jobs import commands  # noqa: E402
from gaia_asteroseismology.jobs.bundles import array_spec, bundle  # noqa: E402
from gaia_asteroseismology.jobs.snapshot import build_snapshot  # noqa: E402
from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def small_run(name="jobs-demo", fail_once=()):
    return Run(name, (Stage("work", "echo", {"fail_once": list(fail_once)}, count=3,
                            resources={"time": "00:05:00", "mem": "1G", "max_concurrent": 2}),
                      Stage("summary", "gather", depends_on=("work",))))


def test_array_spec_and_bundle_shape():
    assert array_spec(range(4)) == "0-3"
    assert array_spec([1, 3], 2) == "1,3%2"
    b = bundle(small_run(), "abc+def")
    assert b["work"]["slurm"]["array"] == "0-2%2" and "max_concurrent" not in b["work"]["slurm"]
    assert b["work"]["working_directory"] == "gaia-seismo/code/abc_def/src"
    assert b["work"]["script"] == "python -m gaia_asteroseismology.tasks"
    assert b["summary"]["dependencies"] == ["work"] and "array" not in b["summary"]["slurm"]
    redo = bundle(small_run(), "abc", stages=["work", "summary"], indices={"work": [1]})
    assert redo["work"]["slurm"]["array"] == "1-1%2"


def test_snapshot_holds_the_code_and_its_id(tmp_path):
    code, snap = build_snapshot(REPO, tmp_path)
    assert (snap / "CODE_ID").read_text().strip() == code
    assert (snap / "src" / "gaia_asteroseismology" / "tasks" / "runner.py").exists()
    assert (snap / "pyproject.toml").exists() and not (snap / "notes").exists()
    assert build_snapshot(REPO, tmp_path) == (code, snap)          # built once


@pytest.fixture
def mock_machine(tmp_path, monkeypatch):
    """autoslurm with a local profile, its storage in tmp; sbatch replaced by a runner of the scripts."""
    storage.set_storage_root(tmp_path / "autoslurm")
    storage.ensure_storage_dirs()
    project = tmp_path / "project"
    project.mkdir()
    save_config({"machines": {"mock": {"slurm_account": "mock", "env_command": "true",
                                       "project_root": str(project)}}, "default_machine": "mock"})
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    real_run = subprocess.run
    failed_jobs, counter = set(), [100]

    def fake(command, *args, **kwargs):
        name = command[0] if isinstance(command, list) else str(command).split()[0]
        if name in ("squeue", "sacct"):
            return subprocess.CompletedProcess(command, 0, "", "")
        if name != "sbatch":
            return real_run(command, *args, **kwargs)
        script = Path(command[-1])
        text = script.read_text()
        job_id = str(counter[0])
        counter[0] += 1
        if "--dependency" in command:
            deps = re.findall(r"\d+", command[command.index("--dependency") + 1])
            if any(d in failed_jobs for d in deps):                 # afterok never satisfied: never runs
                failed_jobs.add(job_id)
                return subprocess.CompletedProcess(command, 0, f"Submitted batch job {job_id}\n", "")
        array = re.search(r"^#SBATCH --array=([\d,-]+)", text, re.M)
        if array:
            idx = []
            for part in array[1].split(","):
                a, _, b = part.partition("-")
                idx += list(range(int(a), int(b or a) + 1))
        else:
            idx = [None]
        for i in idx:
            env = dict(os.environ)
            if i is not None:
                env["SLURM_ARRAY_TASK_ID"] = str(i)
            r = real_run(["bash", str(script)], env=env, capture_output=True, text=True)
            if r.returncode != 0:
                failed_jobs.add(job_id)
        return subprocess.CompletedProcess(command, 0, f"Submitted batch job {job_id}\n", "")

    monkeypatch.setattr("subprocess.run", fake)
    yield tmp_path
    storage.set_storage_root(None)


def test_plan_submit_status_resubmit_fetch(mock_machine):
    root, snaps = mock_machine / "runs", mock_machine / "snapshots"
    run = small_run(fail_once=[1])
    rec = commands.plan(run, "mock", repo=REPO, root=root, snapshots=snaps)
    assert (root / run.name / "run.json").exists() and rec["code_id"]

    commands.submit(run.name, root=root)
    st = commands.status(run.name, root=root)
    assert st["stages"]["work"] == {0: "DONE", 1: "UNKNOWN", 2: "DONE"}
    assert {(f["stage"], f["index"]) for f in st["failed"]} == {("work", 1), ("summary", 0)}

    out = commands.resubmit(run.name, root=root)
    assert out["resubmitted"] == {"work": [1], "summary": [0]}
    st = commands.status(run.name, root=root)
    assert not st["failed"] and all(v == "DONE" for s in st["stages"].values() for v in s.values())

    summary = commands.fetch(run.name, root=root)
    assert (summary / "gathered.json").exists()
    record = commands.load_record(run.name, root)
    assert len(record["submissions"]) == 2 and record["fetches"]
    # the job imported the shipped snapshot, not this checkout
    project = mock_machine / "project" / "gaia-seismo" / "code"
    assert [p.name for p in project.iterdir()] == [rec["code_id"].replace("+", "_")]
