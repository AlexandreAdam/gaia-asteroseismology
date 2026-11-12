"""``gaia-seismo-jobs``: plan, submit, follow, resubmit and fetch a run (design M5d, D9).

    gaia-seismo-jobs plan STUDY [--machine M]   write data/runs/<run>/run.json and the bundle; print the resource view
    gaia-seismo-jobs submit RUN                 submit the planned bundle once, through autoslurm
    gaia-seismo-jobs status RUN                 per stage and index: the scheduler's state; failures and log tails
    gaia-seismo-jobs resubmit RUN               a new bundle for the failed indices and the stages after them
    gaia-seismo-jobs fetch RUN                  bring results/gaia-seismo/<run>/summary back to data/runs/<run>/
    gaia-seismo-jobs figures STUDY              the study's figures(), on the fetched summary

A study is a Python file with ``run() -> Run`` and ``figures(summary_dir)``. Everything about a run is recorded
in ``data/runs/<run>/record.json`` (code id, machine, resource view, bundle and receipt paths, fetches), so a
fresh session finds it by name.

**autoslurm is the only way to the machine.** This module and its siblings never open a connection themselves
(no ``ssh``, ``rsync``, ``scp``), and import autoslurm lazily: ``machine_config`` (the profile, read from the
local configuration), ``save_bundle``, ``preview_bundle`` (local profiles only: for a remote one it probes the
machine), ``submit_jobs``, ``inspect_bundle``. ``plan`` reads nothing remote; ``submit``, ``status``,
``resubmit`` reach the machine through autoslurm and are run by a person, not an agent (CLAUDE.md). The code a
job runs is the one checkout installed in the machine's single environment, brought to the latest commit of
``main`` before each submission; the commit the laptop was at when planning is recorded as metadata, and
``plan`` warns when the laptop has code the cluster cannot get (uncommitted changes, commits not pushed).
``fetch`` of a remote run waits for autoslurm's retrieval of results (G1); it says what to copy until then.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``record``          —           the run record (``record.json``)
``FAILED``          —           scheduler states that mean an index must run again
``DONE``            —           an index that completed (Slurm), or has our done marker (local profile)
``ACTIVE``          —           states of a run still in the queue; while any remains, nothing counts as missing
``BLOCKED``         —           pending on a dependency that failed: it will never start
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D9; docs/cluster_workflow_pattern.md, "One laptop command".
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..tasks.provenance import code_id_from_git
from ..tasks.run_file import Run
from .bundles import bundle, format_resource_view, resource_view
from .layout import LOCAL_RUNS, REPO, SUMMARY_STAGE, local_run_dir, remote_output_root

FAILED = {"FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}


def profile(machine: str | None) -> tuple[str, dict, bool]:
    """The autoslurm profile, from the local configuration only: (name, config, is remote)."""
    from autoslurm import machine_config
    from autoslurm.config import is_remote_machine
    name, config = machine_config(machine=machine)
    return name, config, bool(is_remote_machine(config))


def local_results_root(name: str) -> Path:
    """The results root of a local profile (no connection: refuses a remote one)."""
    from autoslurm import resolve_execution_context
    _, config, remote = profile(name)
    if remote:
        raise RuntimeError(f"{name} is a remote machine: its files are reached through autoslurm only")
    return Path(resolve_execution_context(name, config).results_root)


# ---------------------------------------------------------------- records
def record_path(run_name: str, root=None) -> Path:
    return local_run_dir(run_name, root) / "record.json"


def load_record(run_name: str, root=None) -> dict:
    p = record_path(run_name, root)
    if not p.exists():
        raise FileNotFoundError(f"no run {run_name!r} here ({p}); plan it first")
    return json.loads(p.read_text())


def save_record(record: dict, root=None) -> Path:
    p = record_path(record["run"], root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)
    return p


def load_study(path):
    """Import a study file (``run()`` and, optionally, ``figures(summary_dir)``)."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"study_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


# ---------------------------------------------------------------- the commands
def code_warnings(code: str, repo=REPO) -> list[str]:
    """What the cluster's checkout cannot get from this laptop: uncommitted code, commits not on the upstream
    branch (local refs only: no fetch)."""
    out = []
    if "+" in code:
        out.append("src/ or pyproject.toml has uncommitted changes: the cluster runs the latest pushed commit, "
                   "without them")
    r = subprocess.run(["git", "rev-list", "--count", "@{upstream}..HEAD"], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        out.append("this branch has no upstream: the cluster cannot pull these commits")
    elif int(r.stdout.strip() or 0):
        out.append(f"{r.stdout.strip()} commit(s) not pushed (as of the last fetch): push before the cluster's "
                   "checkout is pulled")
    return out


def plan(run: Run, machine: str | None = None, *, repo=REPO, root=None) -> dict:
    """Write the run file and the bundle, and the resource view; nothing leaves here."""
    from autoslurm import preview_bundle, save_bundle
    name, _, remote = profile(machine)
    code = code_id_from_git(repo)
    run_dir = local_run_dir(run.name, root)
    run_file = run.write(run_dir / "run.json")
    bundle_name = f"gs-{run.name}"
    path = save_bundle(bundle(run, code), bundle_name)
    record = {"run": run.name, "run_hash": run.run_hash, "code_id": code, "machine": name, "remote": remote,
              "bundle_name": bundle_name, "planned_bundle": str(path), "run_file": str(run_file),
              "resources": resource_view(run), "warnings": code_warnings(code, repo) if remote else [],
              "submissions": [], "fetches": [],
              "planned_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    record["preview"] = None if remote else preview_bundle(path, machine=name)
    save_record(record, root)
    return record


def submit(run_name: str, *, root=None, bundle_path=None, label="first") -> dict:
    """Submit the planned bundle once, through autoslurm."""
    from autoslurm import submit_jobs
    from autoslurm.submission import SubmissionError
    record = load_record(run_name, root)
    path = bundle_path or record["planned_bundle"]
    try:
        receipt = submit_jobs(Path(path).stem.rsplit("_", 1)[0], machine=record["machine"], bundle_path=path)
    except SubmissionError as err:                       # keep the evidence, do not retry
        record["submissions"].append({"label": label, "bundle": str(path), "receipt": err.receipt["receipt_path"],
                                      "state": err.receipt.get("state"), "error": str(err)})
        save_record(record, root)
        raise
    record["submissions"].append({"label": label, "bundle": str(path), "receipt": receipt["receipt_path"],
                                  "state": receipt.get("state"),
                                  "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    save_record(record, root)
    return record


def status(run_name: str, *, root=None, refresh: bool = True, logs: bool = False) -> dict:
    """Per stage and index, the latest scheduler state over every submission of the run."""
    from autoslurm import inspect_bundle
    record = load_record(run_name, root)
    states: dict[str, dict[int, str]] = {}
    failures = []
    for sub in record["submissions"]:
        view = inspect_bundle(receipt_path=sub["receipt"], refresh=refresh)
        for job in view["jobs"]:
            for t in job["tasks"]:
                i = int(t["task_index"]) if t.get("task_index") is not None else 0
                st = t["state"]
                if st == "PENDING" and "DependencyNeverSatisfied" in str(t.get("reason") or ""):
                    st = "BLOCKED"                        # an upstream index failed; it will never start
                states.setdefault(job["name"], {})[i] = st
    run = Run.read(record["run_file"])
    done = {} if record.get("remote", True) else local_done(record["machine"], run_name)
    for s in run.stages:
        for i in range(s.count):
            st = states.get(s.name, {}).get(i, "UNKNOWN")
            st = "DONE" if st == "COMPLETED" or i in done.get(s.name, set()) else st
            states.setdefault(s.name, {})[i] = st
    active = any(st in ACTIVE for v in states.values() for st in v.values())
    for s in run.stages:
        for i in range(s.count):
            st = states[s.name][i]
            # failed: the scheduler says so, or nothing of the run is queued any more and the index left no marker
            if st in FAILED or (not active and st != "DONE" and record["submissions"]):
                item = {"stage": s.name, "index": i, "state": st}
                if logs:
                    item["log"] = _log_tail(record["submissions"][-1]["receipt"], s.name, i if s.count > 1 else None)
                failures.append(item)
    return {"run": run_name, "active": active,
            "stages": {k: dict(sorted(v.items())) for k, v in states.items()}, "failed": failures}


def local_done(machine: str, run_name: str) -> dict[str, set[int]]:
    """Stage → indices with a done marker, for a run on a local profile (a directory listing here)."""
    root = local_results_root(machine) / remote_output_root(run_name)
    done: dict[str, set[int]] = {}
    for p in root.glob("*/done/*.json"):
        done.setdefault(p.parent.parent.name, set()).add(int(p.stem))
    return done


def _log_tail(receipt, job, index, tail=20):
    from autoslurm import inspect_bundle
    try:
        view = inspect_bundle(receipt_path=receipt, include_logs=True, job_name=job, task_index=index, tail=tail)
        return [t.get("log") for j in view["jobs"] for t in j["tasks"] if t.get("log")]
    except Exception as err:                              # logs are context, not evidence
        return [f"(log unavailable: {err})"]


def resubmit(run_name: str, *, root=None) -> dict:
    """A new bundle with the failed indices of each stage and every stage after a failed one; then submit it."""
    from autoslurm import save_bundle
    st = status(run_name, root=root)
    if not st["failed"]:
        return {"run": run_name, "resubmitted": {}}
    record = load_record(run_name, root)
    run = Run.read(record["run_file"])
    failed: dict[str, list[int]] = {}
    for f in st["failed"]:
        failed.setdefault(f["stage"], []).append(f["index"])
    redo = set(failed)
    for s in run.stages:                                  # stages downstream of a failed one run again, whole
        if any(d in redo for d in s.depends_on):
            redo.add(s.name)
    names = [s.name for s in run.stages if s.name in redo]
    n = len(record["submissions"])
    path = save_bundle(bundle(run, record["code_id"], names, failed), f"{record['bundle_name']}-r{n}")
    submit(run_name, root=root, bundle_path=path, label=f"resubmit {n}")
    return {"run": run_name, "resubmitted": {k: failed.get(k, "all") for k in names}}


def fetch(run_name: str, *, root=None) -> Path:
    """Bring the run's summary back to ``data/runs/<run>/summary`` (local profiles; remote ones wait for G1)."""
    record = load_record(run_name, root)
    target = local_run_dir(run_name, root) / "summary"
    relative = f"{remote_output_root(run_name)}/{SUMMARY_STAGE}"
    if record.get("remote", True):
        _, config, _ = profile(record["machine"])
        source = f"{config.get('results_root', '<results_root>')}/{relative}"
        raise NotImplementedError(
            f"autoslurm cannot bring results back yet (G1, filtered retrieval of results_root). Until it can, copy "
            f"{record['machine']}:{source}/ to {target}/ yourself; gaia-seismo-jobs figures reads it from there.")
    source = local_results_root(record["machine"]) / relative
    if not source.is_dir():
        raise FileNotFoundError(f"{source} does not exist (has the run finished?)")
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target)
    record["fetches"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "to": str(target)})
    save_record(record, root)
    return target


# ---------------------------------------------------------------- the command line
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gaia-seismo-jobs", description="Plan, submit, follow and fetch runs.")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "figures"):
        c = sub.add_parser(name)
        c.add_argument("study", help="a study file with run() (and figures(summary_dir))")
        c.add_argument("--machine")
    for name in ("submit", "status", "resubmit", "fetch"):
        c = sub.add_parser(name)
        c.add_argument("run")
    sub.choices["status"].add_argument("--logs", action="store_true")
    a = p.parse_args(argv)
    if a.command == "plan":
        rec = plan(load_study(a.study).run(), a.machine)
        print(json.dumps({k: rec[k] for k in ("run", "code_id", "machine", "planned_bundle")}, indent=2))
        print(format_resource_view(rec["resources"]))
        for w in rec["warnings"]:
            print(f"warning: {w}")
        if rec["preview"]:
            for job, info in rec["preview"]["jobs"].items():
                print(f"--- {job}\n{info.get('script_text', info.get('script', ''))}")
    elif a.command == "figures":
        study = load_study(a.study)
        study.figures(local_run_dir(study.run().name) / "summary")
    elif a.command == "submit":
        rec = submit(a.run)
        print(json.dumps(rec["submissions"][-1], indent=2))
    elif a.command == "status":
        print(json.dumps(status(a.run, logs=a.logs), indent=2))
    elif a.command == "resubmit":
        print(json.dumps(resubmit(a.run), indent=2))
    elif a.command == "fetch":
        print(fetch(a.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["LOCAL_RUNS", "fetch", "load_record", "load_study", "main", "plan", "resubmit", "status", "submit"]
