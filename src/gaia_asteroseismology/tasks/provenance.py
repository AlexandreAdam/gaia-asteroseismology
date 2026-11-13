"""Which code made an output: the code id, the dependency hash, and the ``done.json`` marker (design M5d, D3–D4).

**Code id.** The exact tree a run used:

    code_id = <commit>                        (clean working tree)
            = <commit>+<sha256(diff)[:12]>    (development run: src/ or pyproject.toml differ from the commit)

The id comes from ``git`` in the repository the package is installed from (an editable checkout, two levels
above the package: ``<root>/src/gaia_asteroseismology``), or is ``unknown``. On the cluster that checkout lives
under autoslurm's ``software_root`` and is brought to the latest commit before each submission. The id is
metadata: every output records the code that made it, and nothing refuses to run because of it.

**Dependency hash.** sha256 of the ``dependencies`` list of ``pyproject.toml`` (canonical JSON): the first task
of a run compares the checkout's with the installed distribution's.

**Stage hash.** What an index of a stage is asked to do, independent of the code:

    stage_hash = sha256(canonical JSON of {run, stage, task, count, options})[:16]

**Done marker.** ``<output_dir>/done/<index>.json`` records the run, the stage, the stage hash, the index, the
code id that ran (and the planned one), the host, the seconds, the peak resident memory and the task's returned
numbers. An index is done when its marker has the same stage hash, whatever code made it; a rerun skips it
(``--force`` redoes it), and a stage asked with other options runs again.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``code_id``         —           commit, or commit+diff hash
``dependency_hash`` —           sha256 of pyproject's dependency list
``stage_hash``      —           what a stage's indices are asked to do (its task, options, count)
``marker``          —           the ``done.json`` record of one index
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D3 and D4; docs/cluster_workflow_pattern.md, "Code on the cluster".
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import tomllib
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
ROOT = PACKAGE_DIR.parents[1]                      # <root>/src/gaia_asteroseismology → <root>


def _git(*args, cwd=ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


CODE_PATHS = ("src", "pyproject.toml")
"""What the code id covers: what a task imports. Edits elsewhere (notes, studies) do not make a run dirty."""


def code_id_from_git(root=ROOT) -> str:
    """The commit, plus a hash of the diff (tracked and untracked files of ``CODE_PATHS``) when they are dirty."""
    commit = _git("rev-parse", "HEAD", cwd=root).strip()
    diff = _git("diff", "HEAD", "--binary", "--", *CODE_PATHS, cwd=root)
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS, cwd=root).split()
    if not diff and not untracked:
        return commit
    h = hashlib.sha256(diff.encode())
    for f in sorted(untracked):
        h.update(f.encode())
        p = Path(root) / f
        if p.is_file():
            h.update(p.read_bytes())
    return f"{commit}+{h.hexdigest()[:12]}"


def code_id(root=ROOT) -> str:
    """The id of the code this process runs (module docstring)."""
    try:
        return code_id_from_git(root)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def requirements_hash(reqs) -> str:
    norm = sorted(r.replace(" ", "").lower() for r in reqs)
    return hashlib.sha256(json.dumps(norm).encode()).hexdigest()


def dependency_hash(pyproject=ROOT / "pyproject.toml") -> str:
    """Hash of the dependencies a source tree declares."""
    deps = tomllib.loads(Path(pyproject).read_text())["project"].get("dependencies", [])
    return requirements_hash(deps)


def installed_dependency_hash() -> str | None:
    """Hash of the dependencies of the installed distribution (extras left out), or None if not installed."""
    try:
        from importlib.metadata import PackageNotFoundError, distribution
        reqs = distribution("gaia-asteroseismology").requires or []
    except PackageNotFoundError:
        return None
    return requirements_hash(r for r in reqs if "extra" not in r)


def peak_memory_bytes() -> int:
    """Peak resident memory of this process (bytes; macOS reports bytes, Linux kilobytes)."""
    import resource
    import sys
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def marker_path(output_dir, index: int) -> Path:
    return Path(output_dir) / "done" / f"{index}.json"


def stage_hash(run: str, stage: str, task: str, count: int, options: dict) -> str:
    """The stage hash of the module docstring."""
    blob = json.dumps({"run": run, "stage": stage, "task": task, "count": int(count), "options": options},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def write_marker(output_dir, index: int, *, run: str, stage: str, stage_hash: str, code: str, seconds: float,
                 result: dict | None = None, planned_code: str | None = None) -> Path:
    path = marker_path(output_dir, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"run": run, "stage": stage, "stage_hash": stage_hash, "index": int(index), "code_id": code,
              "planned_code_id": planned_code,
              "host": socket.gethostname(), "seconds": float(seconds), "peak_memory_bytes": peak_memory_bytes(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "result": result or {}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def read_marker(output_dir, index: int) -> dict | None:
    path = marker_path(output_dir, index)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def is_done(output_dir, index: int, *, stage_hash: str) -> bool:
    m = read_marker(output_dir, index)
    return bool(m and m.get("stage_hash") == stage_hash)
