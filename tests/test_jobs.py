"""The jobs layer (design M5d.2) against autoslurm's local profile and a fake sbatch that runs the scripts.

The layer reaches a machine only through autoslurm: no test here may see it start ssh, rsync or scp, and a
remote profile is planned without any connection."""
import base64
import json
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
from gaia_asteroseismology.jobs.bundles import (  # noqa: E402
    array_spec,
    bundle,
    format_resource_view,
    hours,
    resource_view,
)
from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402
from gaia_asteroseismology.tasks.__main__ import main as task_main  # noqa: E402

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
    assert "working_directory" not in b["work"] and "input_args" not in b["work"]
    assert b["work"]["script"] == "python -m gaia_asteroseismology.tasks"
    args = b["work"]["script_args"]
    assert args["code_id"] == "abc+def" and args["output_root"] == "gaia-seismo/jobs-demo"
    assert Run.from_dict(json.loads(base64.b64decode(args["run_data"]))).run_hash == small_run().run_hash
    assert re.fullmatch(r"[A-Za-z0-9+/=]+", args["run_data"])          # one shell-safe word, unquoted by autoslurm
    assert b["summary"]["dependencies"] == ["work"] and "array" not in b["summary"]["slurm"]
    redo = bundle(small_run(), "abc", stages=["work", "summary"], indices={"work": [1]})
    assert redo["work"]["slurm"]["array"] == "1-1%2"


def test_resource_view_counts_the_worst_case():
    run = Run("r", (Stage("gpu", "echo", count=2, resources={"gres": "gpu:h200:1", "cpus_per_task": 12,
                                                               "time": "00:30:00"}),
                    Stage("cpu", "echo", resources={"cpus_per_task": 4, "time": "15"}, depends_on=("gpu",)),
                    Stage("free", "echo")))
    view = resource_view(run)
    assert view["worst_case_gpu_hours"] == 1.0 and view["worst_case_cpu_hours"] == 13.0
    assert view["stages_without_time_limit"] == ["free"]
    assert hours("1-02:00:00") == 26 and hours(None) is None
    assert "worst case: 1.0 GPU-hours, 13.0 CPU-hours" in format_resource_view(view)


def test_task_takes_the_run_inline_and_checks_the_code(tmp_path, monkeypatch):
    run = small_run()
    data = bundle(run, "x")["summary"]["script_args"]["run_data"]
    common = ["--run-data", data, "--stage", "work", "--index", "0", "--output-root", str(tmp_path)]
    monkeypatch.setattr("gaia_asteroseismology.tasks.provenance.code_id", lambda root=None: "abc")
    with pytest.raises(SystemExit, match="planned at def"):
        task_main(common + ["--code-id", "def"])
    assert task_main(common + ["--code-id", "abc"]) == 0
    assert (tmp_path / "work" / "0.json").exists()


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
    failed_jobs, counter, seen = set(), [100], []

    def fake(command, *args, **kwargs):
        name = command[0] if isinstance(command, list) else str(command).split()[0]
        seen.append(name)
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
    assert not {"ssh", "rsync", "scp"} & set(seen), f"the jobs layer opened a connection: {seen}"
    storage.set_storage_root(None)


def test_plan_submit_status_resubmit_fetch(mock_machine):
    root = mock_machine / "runs"
    run = small_run(fail_once=[1])
    rec = commands.plan(run, "mock", repo=REPO, root=root)
    assert (root / run.name / "run.json").exists() and rec["code_id"] and not rec["remote"]
    assert rec["resources"]["stages"][0]["tasks"] == 3 and rec["preview"]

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


def test_plan_on_a_remote_profile_opens_no_connection(tmp_path, monkeypatch):
    storage.set_storage_root(tmp_path / "autoslurm")
    storage.ensure_storage_dirs()
    save_config({"machines": {"far": {"slurm_account": "a", "venv_path": "/home/a/env", "ssh_alias": "far",
                                      "results_root": "/ceph/a", "software_root": "/home/a/projects"}},
                 "default_machine": "far"})
    seen = []
    real_run = subprocess.run
    monkeypatch.setattr("subprocess.run", lambda c, *a, **k: (seen.append(c), real_run(c, *a, **k))[1])
    try:
        monkeypatch.setattr(commands, "code_id_from_git", lambda repo: "abc+123")
        with pytest.raises(RuntimeError, match="commit"):
            commands.plan(small_run(), "far", repo=REPO, root=tmp_path / "runs")
        monkeypatch.setattr(commands, "code_id_from_git", lambda repo: "abc")
        rec = commands.plan(small_run(), "far", repo=REPO, root=tmp_path / "runs")
        assert rec["remote"] and rec["preview"] is None and rec["code_id"] == "abc"
        assert not [c for c in seen if (c[0] if isinstance(c, list) else str(c).split()[0]) in ("ssh", "rsync", "scp")]
        with pytest.raises(NotImplementedError, match="far:/ceph/a/gaia-seismo/jobs-demo/summary"):
            commands.fetch("jobs-demo", root=tmp_path / "runs")
    finally:
        storage.set_storage_root(None)
