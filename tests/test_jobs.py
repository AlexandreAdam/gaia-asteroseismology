"""The jobs layer (design M5d.2) against autoslurm's local profile and a fake sbatch that runs the scripts.

The layer reaches a machine only through autoslurm: no test here may see it start ssh, rsync or scp, and a
remote profile is planned without any connection."""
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
    array_tasks,
    bundle,
    format_resource_view,
    hours,
    read_bundle,
    resource_view,
)
from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402
from gaia_asteroseismology.tasks.__main__ import main as task_main  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def small_run(name="jobs-demo", fail_once=()):
    return Run(name, (Stage("work", "echo", {"payload": "hi", "fail_once": ",".join(map(str, fail_once))}, count=3,
                            resources={"time": "00:05:00", "mem": "1G", "max_concurrent": 2}),
                      Stage("summary", "gather", {"from_stage": "work", "from_count": 3}, depends_on=("work",))))


def test_array_spec_and_bundle_shape():
    assert array_spec(range(4)) == "0-3"
    assert array_spec([1, 3], 2) == "1,3%2"
    b = bundle(small_run(), "abc+def")
    assert b["work"]["slurm"]["array"] == "0-2%2" and "max_concurrent" not in b["work"]["slurm"]
    assert "working_directory" not in b["work"] and "input_args" not in b["work"]
    assert b["work"]["script"] == "python -m gaia_asteroseismology.tasks echo"
    assert b["work"]["script_args"] == {"run": "jobs-demo", "stage": "work", "count": 3,   # every setting, by name
                                        "planned_code_id": "abc+def", "output_root": "gaia-seismo/jobs-demo",
                                        "payload": "hi", "fail_once": ""}
    assert b["summary"]["script_args"]["from_stage"] == "work" and b["summary"]["script_args"]["from_count"] == 3
    with pytest.raises(ValueError, match="no option"):
        bundle(Run("x", (Stage("w", "echo", {"payloud": "typo"}),)), "c")
    assert b["summary"]["dependencies"] == ["work"] and "array" not in b["summary"]["slurm"]
    redo = bundle(small_run(), "abc", stages=["work", "summary"], indices={"work": [1]})
    assert redo["work"]["slurm"]["array"] == "1-1%2"


def test_resource_view_reads_the_bundle(tmp_path):
    run = Run("r", (Stage("gpu", "echo", count=4, resources={"gres": "gpu:h200:1", "cpus_per_task": 12,
                                                               "time": "00:30:00", "max_concurrent": 2}),
                    Stage("cpu", "echo", resources={"cpus_per_task": 4, "time": "15"}, depends_on=("gpu",)),
                    Stage("free", "echo")))
    view = resource_view(bundle(run, "c"))
    assert view["n_jobs"] == 3 and view["n_tasks"] == 6
    assert view["worst_case_gpu_hours"] == 2.0 and view["worst_case_cpu_hours"] == 25.0
    assert view["jobs"][0]["max_concurrent"] == 2 and view["jobs_without_time_limit"] == ["free"]
    assert view["whole_node_jobs"] == ["cpu", "free"]          # small CPU tasks outside genx take whole nodes
    redo = resource_view(bundle(run, "c", stages=["gpu"], indices={"gpu": [1, 3]}))   # a resubmission
    assert redo["n_tasks"] == 2 and redo["worst_case_gpu_hours"] == 1.0
    assert hours("1-02:00:00") == 26 and hours(None) is None and array_tasks("0-9:3%2") == (4, 2)
    text = format_resource_view(view)
    assert "3 jobs, 6 tasks; worst case: 2.0 GPU-hours, 25.0 CPU-hours" in text and "≤2 at once" in text
    assert "WARNING" in text and "cpu, free" in text
    shared = Run("s", (Stage("cpu", "echo", resources={"partition": "genx", "cpus_per_task": 1, "time": "1"}),))
    assert resource_view(bundle(shared, "c"))["whole_node_jobs"] == []
    (tmp_path / "b.json").write_text(json.dumps(bundle(run, "c")))
    assert resource_view(read_bundle(tmp_path / "b.json")) == view


def test_job_command_records_the_planned_code(tmp_path, monkeypatch):
    monkeypatch.setattr("gaia_asteroseismology.tasks.provenance.code_id", lambda root=None: "newer")
    assert task_main(["echo", "--run", "jobs-demo", "--stage", "work", "--index", "0", "--count", "3",
                      "--output-root", str(tmp_path), "--planned-code-id", "older", "--payload", "hi"]) == 0
    marker = json.loads((tmp_path / "work" / "done" / "0.json").read_text())
    assert marker["code_id"] == "newer" and marker["planned_code_id"] == "older"   # runs what is installed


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
    assert rec["resources"]["jobs"][0]["tasks"] == 3 and rec["preview"]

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


def test_the_record_names_the_runs_own_files_relative_to_its_directory(mock_machine):
    """No absolute path of the laptop in the record: the runs folder can move and still be read."""
    root = mock_machine / "runs"
    run = small_run()
    commands.plan(run, "mock", repo=REPO, root=root, purpose="Why: to move it.")
    record = commands.load_record(run.name, root)
    assert record["run_file"] == "run.json" and record["context_file"] == "context.md"
    moved = mock_machine / "elsewhere"
    root.rename(moved)
    assert "Why: to move it." in commands.show(run.name, root=moved, resources=False)
    assert commands.run_path(record, "run_file", moved).exists()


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
        rec = commands.plan(small_run(), "far", repo=REPO, root=tmp_path / "runs")
        assert rec["remote"] and rec["preview"] is None and rec["code_id"] == "abc+123"
        assert any("uncommitted" in w for w in rec["warnings"])        # a warning, not a refusal
        assert not [c for c in seen if (c[0] if isinstance(c, list) else str(c).split()[0]) in ("ssh", "rsync", "scp")]
        with pytest.raises(NotImplementedError, match="far:/ceph/a/gaia-seismo/jobs-demo/summary"):
            commands.fetch("jobs-demo", root=tmp_path / "runs")
    finally:
        storage.set_storage_root(None)


@pytest.fixture
def remote_profile(tmp_path, monkeypatch):
    """A remote autoslurm profile; any ssh/rsync/scp fails the test; update and submit are faked."""
    storage.set_storage_root(tmp_path / "autoslurm")
    storage.ensure_storage_dirs()
    save_config({"machines": {"far": {"slurm_account": "a", "venv_path": "/home/a/env", "ssh_alias": "far",
                                      "results_root": "/ceph/a", "software_root": "/home/a/projects"}},
                 "default_machine": "far"})
    real_run = subprocess.run

    def guarded(c, *a, **k):
        name = c[0] if isinstance(c, list) else str(c).split()[0]
        assert name not in ("ssh", "rsync", "scp"), f"connection attempted: {c}"
        return real_run(c, *a, **k)

    monkeypatch.setattr("subprocess.run", guarded)
    submitted = []
    monkeypatch.setattr(autoslurm, "submit_jobs", lambda name, **k: submitted.append(name) or
                        {"receipt_path": "r.json", "state": "submitted"})
    monkeypatch.setattr(commands, "code_id_from_git", lambda repo: "planned")
    commands.plan(small_run(), "far", repo=REPO, root=tmp_path / "runs", purpose="Why: to test.\n\nStages: two.")
    yield tmp_path / "runs", submitted
    storage.set_storage_root(None)


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def test_submit_pulls_the_checkout_first_and_records_it(remote_profile, monkeypatch):
    root, submitted = remote_profile
    before, after = _git("rev-parse", "HEAD~1"), _git("rev-parse", "HEAD")
    calls = []
    monkeypatch.setattr(autoslurm, "update_software", lambda **k: calls.append(k) or {
        "state": "updated", "before_commit": before, "after_commit": after, "machine": "far"})
    monkeypatch.setattr(commands, "declared_dependencies", lambda c, repo=REPO: "same")
    rec = commands.submit("jobs-demo", root=root)
    assert calls == [{"machine": "far", "project": "gaia-asteroseismology"}] and submitted
    assert rec["code_updates"][-1]["dependencies"] == "unchanged"
    assert rec["code_updates"][-1]["planned_code_id"] == "planned"
    assert rec["submissions"][-1]["code_after_update"] == after


def test_submit_stops_on_an_unknown_pull_or_changed_dependencies(remote_profile, monkeypatch):
    root, submitted = remote_profile

    def unknown(**k):
        raise autoslurm.SoftwareUpdateError("lost", {"state": "unknown", "stage": "transport"})

    monkeypatch.setattr(autoslurm, "update_software", unknown)
    with pytest.raises(commands.CodeUpdateStopped, match="asl software status"):
        commands.submit("jobs-demo", root=root)
    monkeypatch.setattr(autoslurm, "update_software", lambda **k: {
        "state": "updated", "before_commit": "a" * 40, "after_commit": "b" * 40})
    monkeypatch.setattr(commands, "declared_dependencies", lambda c, repo=REPO: c[0])
    with pytest.raises(commands.CodeUpdateStopped, match="dependencies"):
        commands.submit("jobs-demo", root=root)
    assert not submitted                                   # nothing reached the scheduler
    assert len(commands.load_record("jobs-demo", root)["code_updates"]) == 2
    commands.submit("jobs-demo", root=root, update=False)  # after a reinstall: submit without pulling
    assert submitted


def test_context_and_resources_are_shown_before_submitting(remote_profile, monkeypatch):
    root, submitted = remote_profile
    text = commands.show("jobs-demo", root=root)
    assert "# Run `jobs-demo`" in text and "Why: to test." in text and "| `work` | `echo` | 3 |" in text
    assert "2 jobs, 4 tasks; worst case" in text
    assert "Why: to test." not in commands.show("jobs-demo", root=root, context=False)
    pulled, seen = [], []
    monkeypatch.setattr(autoslurm, "update_software", lambda **k: pulled.append(k) or {
        "state": "up_to_date", "before_commit": "a" * 40, "after_commit": "a" * 40})
    with pytest.raises(commands.NotConfirmed):
        commands.submit("jobs-demo", root=root, confirm=lambda path: seen.append(path) or False)
    assert seen and not pulled and not submitted              # declined: not even the pull reached the machine
    commands.submit("jobs-demo", root=root, confirm=lambda path: True)
    assert pulled and submitted


def test_cli_prints_then_asks(remote_profile, monkeypatch, capsys):
    root, submitted = remote_profile
    monkeypatch.setattr("gaia_asteroseismology.jobs.layout.LOCAL_RUNS", root)
    monkeypatch.setattr(autoslurm, "update_software", lambda **k: {
        "state": "up_to_date", "before_commit": "a" * 40, "after_commit": "a" * 40})
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert commands.main(["submit", "jobs-demo", "--resources"]) == 1 and not submitted
    out = capsys.readouterr().out
    assert "time/task" in out and "not submitted" in out and "Why: to test." not in out
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert commands.main(["submit", "jobs-demo", "--context", "--resources"]) == 0 and submitted
    assert "Why: to test." in capsys.readouterr().out
    assert commands.main(["show", "jobs-demo"]) == 0


def test_submit_from_the_cluster_pulls_the_local_checkout(tmp_path, monkeypatch):
    """A local profile whose software_root holds the checkout (submitting on the cluster) is updated too."""
    storage.set_storage_root(tmp_path / "autoslurm")
    storage.ensure_storage_dirs()
    software = tmp_path / "projects"
    (software / "gaia-asteroseismology" / ".git").mkdir(parents=True)
    save_config({"machines": {"here": {"slurm_account": "a", "venv_path": str(tmp_path / "env"),
                                       "software_root": str(software), "results_root": str(tmp_path / "ceph")},
                              "laptop": {"slurm_account": "a", "env_command": "true"}},
                 "default_machine": "here"})
    (tmp_path / "ceph").mkdir()
    try:
        calls, submitted = [], []
        monkeypatch.setattr(autoslurm, "update_software", lambda **k: calls.append(k) or {
            "state": "up_to_date", "before_commit": "a" * 40, "after_commit": "a" * 40,
            "installation": {"state": "installed", "python": "/env/bin/python"}})
        monkeypatch.setattr(autoslurm, "submit_jobs", lambda name, **k: submitted.append(name) or
                            {"receipt_path": "r.json", "state": "submitted"})
        monkeypatch.setattr(autoslurm, "preview_bundle", lambda path, machine=None: {"jobs": {}})
        root = tmp_path / "runs"
        commands.plan(small_run(), "here", repo=REPO, root=root)
        commands.submit("jobs-demo", root=root)
        assert calls == [{"machine": "here", "project": "gaia-asteroseismology"}] and submitted
        commands.plan(small_run("other"), "laptop", repo=REPO, root=root)   # no software_root: no pull
        commands.submit("other", root=root)
        assert len(calls) == 1 and len(submitted) == 2
    finally:
        storage.set_storage_root(None)


def test_a_bundle_has_at_most_fifty_jobs_but_arrays_of_any_size():
    from gaia_asteroseismology.jobs.bundles import MAX_JOBS, TooManyJobs
    big_array = Run("wide", (Stage("work", "echo", {}, count=500),))
    assert bundle(big_array, "abc")["work"]["slurm"]["array"] == "0-499"
    many = Run("many", tuple(Stage(f"s{i}", "echo", {}) for i in range(MAX_JOBS + 1)))
    with pytest.raises(TooManyJobs, match="51 jobs"):
        bundle(many, "abc")


def test_indices_cancelled_before_they_started_count_as_failed(monkeypatch):
    """An array cancelled while some of its indices still waited: sacct keeps no row for those (UNKNOWN). Once the
    array has left the queue they are failed, so ``resubmit`` reruns them, even while another stage of the run is
    queued (2026-12-02: r2's thermometer 49–99 left out of r3)."""
    import autoslurm

    from gaia_asteroseismology.jobs import commands
    from gaia_asteroseismology.tasks import Run, Stage
    run = Run("r", (Stage("a", "noop", count=4), Stage("b", "noop", count=1)))
    record = {"submissions": [{"receipt": "one"}], "remote": True}
    views = {"one": {"jobs": [{"name": "a", "tasks": [{"task_index": 0, "state": "CANCELLED"},
                                                      {"task_index": 1, "state": "COMPLETED"},
                                                      {"task_index": 2, "state": "UNKNOWN"},
                                                      {"task_index": 3, "state": "UNKNOWN"}]},
                              {"name": "b", "tasks": [{"task_index": None, "state": "PENDING"}]}]}}
    monkeypatch.setattr(commands, "load_record", lambda name, root=None: record)
    monkeypatch.setattr(commands, "run_path", lambda rec, key, root=None: "run.json")
    monkeypatch.setattr(commands.Run, "read", classmethod(lambda cls, path: run))
    monkeypatch.setattr(autoslurm, "inspect_bundle", lambda receipt_path, refresh=True, **k: views[receipt_path])
    st = commands.status("r")
    assert st["active"] and sorted((f["stage"], f["index"]) for f in st["failed"]) == [("a", 0), ("a", 2), ("a", 3)]
    views["one"]["jobs"][0]["tasks"][1]["state"] = "RUNNING"          # still in the queue: unknown is not failed yet
    assert sorted(f["index"] for f in commands.status("r")["failed"]) == [0]
