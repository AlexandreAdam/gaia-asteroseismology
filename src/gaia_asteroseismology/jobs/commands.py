"""``gaia-seismo-jobs``: plan, submit, follow, resubmit and fetch a run (design M5d, D9).

    gaia-seismo-jobs plan STUDY [--machine M]   write run.json, context.md and the bundle; print the resource view
    gaia-seismo-jobs show RUN [--context] [--resources]   print the run's context and/or its bundle's resources
    gaia-seismo-jobs submit RUN [--no-update] [--context] [--resources] [--yes]
                                                pull the cluster's checkout (asl software update), then submit once;
                                                with --context/--resources, print them and ask before submitting
    gaia-seismo-jobs status RUN                 per stage and index: the scheduler's state; failures and log tails
    gaia-seismo-jobs resubmit RUN               a new bundle for the failed indices and the stages after them
    gaia-seismo-jobs fetch RUN                  bring results/gaia-seismo/<run>/summary back to data/runs/<run>/
    gaia-seismo-jobs figures STUDY              the study's figures(), on the fetched summary

A study is a Python file with ``run() -> Run`` and ``figures(summary_dir)``; its docstring is the run's purpose.
Everything about a run is recorded in ``data/runs/<run>/record.json`` (code id, machine, resource view, bundle
and receipt paths, fetches), so a fresh session finds it by name. The run's own files are named relative to its
directory (``run.json``, ``context.md``, ``summary``), so the repository can move; bundle and receipt paths are
autoslurm's, as it returns them; ``data/runs/<run>/context.md`` says what it is
for (the study's docstring, the stages, the code and machine). The resource view is read from the bundle file
itself, so a resubmission shows only what it reruns.

**autoslurm is the only way to the machine.** This module and its siblings never open a connection themselves
(no ``ssh``, ``rsync``, ``scp``), and import autoslurm lazily: ``machine_config`` (the profile, read from the
local configuration), ``save_bundle``, ``preview_bundle`` (local profiles only: for a remote one it probes the
machine), ``submit_jobs``, ``inspect_bundle``. ``plan`` reads nothing remote; ``submit``, ``status``,
``resubmit`` reach the machine through autoslurm and are run by a person, not an agent (CLAUDE.md). The code a
job runs is the one checkout installed in the machine's single environment, brought to the latest commit of
``main`` by ``submit`` itself (autoslurm's ``update_software``: ``git pull --ff-only``, then ``pip install
--no-deps --editable`` of the checkout into the profile's venv, so new command-line tools are installed and the
dependencies stay the machine's) before it submits. This happens for a remote profile, and for a local profile
whose ``software_root`` holds the checkout (submitting from the cluster itself). The
pull's before and after commits go into the run record next to the commit the laptop was at when planning (all
metadata). ``submit`` does not submit when the pull failed or its outcome is unknown (no retry), or when the pull
changed ``pyproject.toml``'s dependencies (the environment needs reinstalling first; then ``--no-update``).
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

from ..tasks.provenance import code_id_from_git, requirements_hash
from ..tasks.run_file import Run
from .bundles import bundle, check_job_count, format_resource_view, read_bundle, resource_view
from .layout import (
    LOCAL_RUNS,
    REPO,
    SOFTWARE_PROJECT,
    SUMMARY_STAGE,
    local_run_dir,
    remote_output_root,
)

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


def run_path(record: dict, key: str, root=None) -> Path:
    """A file of the run's own directory named in the record. The record stores these relative to the run's
    directory (``run.json``, ``context.md``), so a repository moved or copied to another machine still finds
    them; an absolute path (records written before 2026-11-13) is kept as is."""
    return local_run_dir(record["run"], root) / record[key]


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


def write_context(run: Run, record: dict, purpose: str | None, path) -> Path:
    """``context.md``: what the run is for (the study's docstring), its stages, the code and the machine."""
    rows = []
    for s in run.stages:
        config = json.dumps(s.config, sort_keys=True, separators=(",", ":"))
        config = config if len(config) <= 80 else config[:77] + "…"
        rows.append(f"| `{s.name}` | `{s.task}` | {s.count} | {', '.join(s.depends_on) or '—'} | `{config}` |")
    warnings = "".join(f"- {w}\n" for w in record.get("warnings", [])) or "none\n"
    text = (f"# Run `{run.name}`\n\n{run.description or '(no description)'}\n\n"
            f"- planned {record['planned_at']} on the laptop, code `{record['code_id']}` "
            f"(metadata: the cluster runs the latest `main`)\n- machine `{record['machine']}`\n"
            f"- bundle `{record['planned_bundle']}`\n\n"
            f"## Purpose\n\n{(purpose or '(the study has no docstring)').strip()}\n\n"
            f"## Stages\n\n| stage | task | tasks | after | config |\n|---|---|---|---|---|\n"
            + "\n".join(rows) + f"\n\n## Warnings\n\n{warnings}")
    path = Path(path)
    path.write_text(text)
    return path


def plan(run: Run, machine: str | None = None, *, repo=REPO, root=None, purpose: str | None = None) -> dict:
    """Write the run file, the bundle, ``context.md`` and the resource view; nothing leaves here."""
    from autoslurm import preview_bundle, save_bundle
    name, _, remote = profile(machine)
    code = code_id_from_git(repo)
    run_dir = local_run_dir(run.name, root)
    run_file = run.write(run_dir / "run.json")
    bundle_name = f"gs-{run.name}"
    jobs = bundle(run, code)
    path = save_bundle(jobs, bundle_name)
    record = {"run": run.name, "run_hash": run.run_hash, "code_id": code, "machine": name, "remote": remote,
              "bundle_name": bundle_name, "planned_bundle": str(path), "run_file": run_file.name,
              "resources": resource_view(jobs), "warnings": code_warnings(code, repo) if remote else [],
              "submissions": [], "fetches": [],
              "planned_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    record["preview"] = None if remote else preview_bundle(path, machine=name)
    record["context_file"] = write_context(run, record, purpose, run_dir / "context.md").name
    save_record(record, root)
    return record


def show(run_name: str, *, root=None, context: bool = True, resources: bool = True, bundle_path=None) -> str:
    """The run's context (``context.md``) and/or the resources of a bundle (default: the planned one), as text.
    Reads local files only."""
    record = load_record(run_name, root)
    out = []
    if context:
        p = run_path({"context_file": "context.md"} | record, "context_file", root)
        out.append(p.read_text() if p.exists() else f"(no context file: plan {run_name} again)")
    if resources:
        path = bundle_path or record["planned_bundle"]
        out.append(f"Resources of {path}:\n" + format_resource_view(resource_view(read_bundle(path))))
    return "\n\n".join(out)


def declared_dependencies(commit: str, repo=REPO) -> str | None:
    """The dependency hash of ``pyproject.toml`` at a commit, from this repository (None if the commit is unknown
    here: fetch first)."""
    import tomllib

    r = subprocess.run(["git", "show", f"{commit}:pyproject.toml"], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return requirements_hash(tomllib.loads(r.stdout)["project"].get("dependencies", []))


class CodeUpdateStopped(RuntimeError):
    """The cluster's checkout was not brought up to date safely: nothing was submitted."""


def update_code(record: dict, *, repo=REPO, root=None) -> dict:
    """Pull the machine's checkout through autoslurm (``git pull --ff-only``), keep the evidence in the run record,
    and stop before submitting if the pull failed, its outcome is unknown, or the dependencies changed."""
    from autoslurm import SoftwareUpdateError, update_software
    try:
        ev = update_software(machine=record["machine"], project=SOFTWARE_PROJECT)
    except SoftwareUpdateError as err:
        ev = dict(err.evidence)
        record.setdefault("code_updates", []).append(ev)
        save_record(record, root)
        if ev.get("state") == "unknown":
            raise CodeUpdateStopped(
                f"the pull's outcome is unknown ({err}); nothing submitted. Do not retry blindly: check "
                f"`asl software status --machine {record['machine']} --project {SOFTWARE_PROJECT}` first") from err
        raise CodeUpdateStopped(f"the pull failed at {ev.get('stage')}: {err}; nothing submitted") from err
    before, after = ev.get("before_commit"), ev.get("after_commit")
    ev = {**ev, "planned_code_id": record["code_id"]}
    if before != after:
        old, new = declared_dependencies(before, repo), declared_dependencies(after, repo)
        ev["dependencies"] = ("unverified (fetch here to check)" if old is None or new is None
                              else "changed" if old != new else "unchanged")
    record.setdefault("code_updates", []).append(ev)
    save_record(record, root)
    if ev.get("dependencies") == "changed":
        raise CodeUpdateStopped(
            f"the pull ({before[:8]} → {after[:8]}) changed pyproject.toml's dependencies; nothing submitted. "
            "Reinstall the environment (pip dry run first, never over a module's package), then submit with "
            "--no-update")
    return ev


class NotConfirmed(RuntimeError):
    """The person reading the context or resources chose not to submit: nothing was sent."""


def updates_code(record: dict) -> bool:
    """Whether ``submit`` pulls a checkout first: always for a remote profile; for a local one, when its
    ``software_root`` holds the project's checkout (on the cluster). Local test profiles have none."""
    if record.get("remote", True):
        return True
    _, config, _ = profile(record["machine"])
    root = config.get("software_root")
    return bool(root) and (Path(root) / SOFTWARE_PROJECT / ".git").exists()


def submit(run_name: str, *, root=None, bundle_path=None, label="first", update: bool = True,
           repo=REPO, confirm=None) -> dict:
    """Pull the machine's checkout (remote profiles, unless ``update=False``), then submit the bundle once.
    ``confirm(bundle_path) -> bool``, if given, is asked first, before anything reaches the machine."""
    from autoslurm import submit_jobs
    from autoslurm.submission import SubmissionError
    record = load_record(run_name, root)
    check_job_count(read_bundle(bundle_path or record["planned_bundle"]))   # ≤ 50 Slurm submissions at a time
    if confirm is not None and not confirm(bundle_path or record["planned_bundle"]):
        raise NotConfirmed(f"{run_name}: not submitted")
    update = update and updates_code(record)
    if update:
        update_code(record, repo=repo, root=root)
        record = load_record(run_name, root)
    path = bundle_path or record["planned_bundle"]
    try:
        receipt = submit_jobs(Path(path).stem.rsplit("_", 1)[0], machine=record["machine"], bundle_path=path)
    except SubmissionError as err:                       # keep the evidence, do not retry
        record["submissions"].append({"label": label, "bundle": str(path), "receipt": err.receipt["receipt_path"],
                                      "state": err.receipt.get("state"), "error": str(err)})
        save_record(record, root)
        raise
    code = record.get("code_updates", [{}])[-1].get("after_commit") if update else None
    record["submissions"].append({"label": label, "bundle": str(path), "receipt": receipt["receipt_path"],
                                  "state": receipt.get("state"), "code_after_update": code,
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
            seen = {t["state"] for t in job["tasks"]}
            left_queue = bool(seen & FAILED) and not seen & ACTIVE     # the array is out of the queue, some indices ended
            for t in job["tasks"]:
                i = int(t["task_index"]) if t.get("task_index") is not None else 0
                st = t["state"]
                if st == "PENDING" and "DependencyNeverSatisfied" in str(t.get("reason") or ""):
                    st = "BLOCKED"                        # an upstream index failed; it will never start
                if st == "UNKNOWN" and left_queue:        # cancelled before it started: sacct keeps no row for it
                    st = "CANCELLED"                      # (2026-12-02: r2's 51 waiting thermometer tasks)
                states.setdefault(job["name"], {})[i] = st
    run = Run.read(run_path(record, "run_file", root))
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


def resubmit(run_name: str, *, root=None, update: bool = True, confirm=None) -> dict:
    """A new bundle with the failed indices of each stage and every stage after a failed one; then submit it."""
    from autoslurm import save_bundle
    st = status(run_name, root=root)
    if not st["failed"]:
        return {"run": run_name, "resubmitted": {}}
    record = load_record(run_name, root)
    run = Run.read(run_path(record, "run_file", root))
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
    submit(run_name, root=root, bundle_path=path, label=f"resubmit {n}", update=update, confirm=confirm)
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
    record["fetches"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "to": target.name})
    save_record(record, root)
    return target


# ---------------------------------------------------------------- the command line
def _confirm_after_printing(a):
    """Print the requested context/resources of the bundle about to be submitted, then ask (or not, with --yes)."""
    def confirm(path) -> bool:
        print(show(a.run, context=a.context, resources=a.resources, bundle_path=path))
        if a.yes:
            return True
        if not sys.stdin.isatty():
            print("not a terminal: pass --yes to submit after printing")
            return False
        return input("Submit? [y/N] ").strip().lower() in ("y", "yes")
    return confirm


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gaia-seismo-jobs", description="Plan, submit, follow and fetch runs.")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "figures"):
        c = sub.add_parser(name)
        c.add_argument("study", help="a study file with run() (and figures(summary_dir))")
        c.add_argument("--machine")
    for name in ("show", "submit", "status", "resubmit", "fetch"):
        c = sub.add_parser(name)
        c.add_argument("run")
    sub.choices["status"].add_argument("--logs", action="store_true")
    for name in ("show", "submit", "resubmit"):
        sub.choices[name].add_argument("--context", action="store_true",
                                       help="print the run's context.md (purpose, stages, code, machine)")
        sub.choices[name].add_argument("--resources", action="store_true",
                                       help="print the jobs and resources read from the bundle file")
    for name in ("submit", "resubmit"):
        sub.choices[name].add_argument("--no-update", action="store_true",
                                       help="do not pull the machine's checkout first")
        sub.choices[name].add_argument("--yes", action="store_true",
                                       help="with --context/--resources: print them and submit without asking")
    a = p.parse_args(argv)
    if a.command == "plan":
        study = load_study(a.study)
        rec = plan(study.run(), a.machine, purpose=study.__doc__)
        print(json.dumps({k: rec[k] for k in ("run", "code_id", "machine", "planned_bundle")}, indent=2))
        print(format_resource_view(rec["resources"]))
        print(f"context: {rec['context_file']}")
        for w in rec["warnings"]:
            print(f"warning: {w}")
        if rec["preview"]:
            for job, info in rec["preview"]["jobs"].items():
                print(f"--- {job}\n{info.get('script_text', info.get('script', ''))}")
    elif a.command == "figures":
        study = load_study(a.study)
        study.figures(local_run_dir(study.run().name) / "summary")
    elif a.command == "show":
        both = not (a.context or a.resources)
        print(show(a.run, context=a.context or both, resources=a.resources or both))
    elif a.command in ("submit", "resubmit"):
        confirm = _confirm_after_printing(a) if (a.context or a.resources) else None
        try:
            if a.command == "submit":
                rec = submit(a.run, update=not a.no_update, confirm=confirm)
            else:
                out = resubmit(a.run, update=not a.no_update, confirm=confirm)
                rec = load_record(a.run)
        except NotConfirmed as err:
            print(err)
            return 1
        if not a.no_update and rec.get("code_updates"):
            u = rec["code_updates"][-1]
            inst = u.get("installation") or {}
            print(f"code: {u.get('state')} {str(u.get('before_commit'))[:8]} → {str(u.get('after_commit'))[:8]} "
                  f"(planned at {rec['code_id'][:8]}); install: {inst.get('state', '—')} with {inst.get('python')}")
        print(json.dumps(rec["submissions"][-1] if a.command == "submit" else out, indent=2))
    elif a.command == "status":
        print(json.dumps(status(a.run, logs=a.logs), indent=2))
    elif a.command == "resubmit":
        print(json.dumps(resubmit(a.run, update=not a.no_update), indent=2))
    elif a.command == "fetch":
        print(fetch(a.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["LOCAL_RUNS", "fetch", "load_record", "load_study", "main", "plan", "resubmit", "show", "status",
           "submit"]
