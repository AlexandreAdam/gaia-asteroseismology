"""Running one index of one stage of a run: the whole contract of a task, in one place (design M5d, D1, D4).

For run R, stage s and index i, with the run's output root O:

    output_dir = O/<s>,      inputs = {d: O/<d> for d in s.depends_on},

the runner (1) skips the index if its done marker matches (R's hash and s; the code id is recorded, not compared), (2) on the first index of
the run's first stage, checks that the code's declared dependencies match the installed ones, (3) calls the task,
(4) writes the done marker with the seconds and the task's returned numbers. Any exception propagates, so the
process exits nonzero and no marker is written.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``output_root``     O           the run's directory: one subdirectory per stage
``index``           i           0 … count − 1
``force``           —           rerun an index even if it is done
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1 and D4; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import time
from pathlib import Path

from . import provenance
from .registry import TaskContext, get_task
from .run_file import Run


class DependencyMismatch(RuntimeError):
    """The code declares other dependencies than the installed distribution was installed with."""


def check_dependencies(root=provenance.ROOT) -> None:
    """Compare the dependencies ``pyproject.toml`` declares with those of the installed distribution."""
    pyproject = Path(root) / "pyproject.toml"
    installed = provenance.installed_dependency_hash()
    if not pyproject.exists() or installed is None:
        return                                              # not a checkout, or not installed: nothing to compare
    if installed != provenance.dependency_hash(pyproject):
        raise DependencyMismatch(
            "pyproject.toml declares other dependencies than the installed environment was installed with; "
            "reinstall the environment (a pip dry run first: never over a module's package) before this run")


def run_index(run: Run, stage_name: str, index: int, output_root, *, force: bool = False,
              planned_code_id: str | None = None) -> dict:
    """Run one index (module docstring). Returns the done marker's record, or ``{"skipped": True}``."""
    stage = run.stage(stage_name)
    if not 0 <= index < stage.count:
        raise ValueError(f"stage {stage_name} has indices 0…{stage.count - 1}, not {index}")
    output_root = Path(output_root)
    out = output_root / stage.name
    code = provenance.code_id()
    if not force and provenance.is_done(out, index, run_hash=run.run_hash, stage=stage.name):
        return {"skipped": True}
    if stage is run.stages[0] and index == 0:
        check_dependencies()
    out.mkdir(parents=True, exist_ok=True)
    ctx = TaskContext(run, stage, index, out, {d: output_root / d for d in stage.depends_on})
    t0 = time.time()
    result = get_task(stage.task)(ctx)
    path = provenance.write_marker(out, index, run_hash=run.run_hash, stage=stage.name, code=code,
                                   seconds=time.time() - t0, result=result, planned_code=planned_code_id)
    return provenance.read_marker(out, index) | {"marker": str(path)}


def missing_indices(run: Run, stage_name: str, output_root) -> list[int]:
    """Indices of a stage without a matching done marker (any code id): what a reducer would miss."""
    stage = run.stage(stage_name)
    out = Path(output_root) / stage.name
    missing = []
    for i in range(stage.count):
        m = provenance.read_marker(out, i)
        if not (m and m.get("run_hash") == run.run_hash and m.get("stage") == stage.name):
            missing.append(i)
    return missing
