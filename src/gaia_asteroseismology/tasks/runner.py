"""Running one index of one stage: the whole contract of a task, in one place (design M5d, D1, D4).

For run R, stage s of task T with options o and N indices, index i, and the run's output root O:

    output_dir = O/<s>,      stage_hash = h(R, s, T, N, o),

the runner (1) skips the index if its done marker has this stage hash (the code id is recorded, not compared),
(2) checks that the code's declared dependencies match the installed ones, (3) calls ``T(ctx, **o)``, (4) writes
the done marker with the seconds and the task's returned numbers. Under Slurm, JAX's compiled programs are kept
on disk (``compilation_cache``): a task whose programs an earlier task compiled (the same shapes, the same code) loads
them instead of compiling, minutes a star (study 92). Any exception propagates, so the process exits
nonzero and no marker is written. ``execute`` is that step; the command line (``__main__``) and ``run_index``
(a stage of a ``Run``, here) both call it, with the same options.

A reducer checks its inputs with ``missing_indices(O, s, N)``: the indices of stage s without a done marker,
and all present markers must share one stage hash (one set of options).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``output_root``     O           the run's directory: one subdirectory per stage
``index``           i           0 … N − 1
``options``         o           the task's options (the stage's config)
``force``           —           rerun an index even if it is done
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1 and D4; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import time
from pathlib import Path

from . import provenance
from .registry import TaskContext, check_value, get_task
from .run_file import Run

CACHE_VARIABLE = "GAIA_SEISMO_JAX_CACHE"


def compilation_cache(environ=None) -> Path | None:
    """Turn on JAX's persistent compilation cache and return its folder, or None. The folder: ``$GAIA_SEISMO_JAX_CACHE``
    ("off" for none); under Slurm without it, ``~/.cache/gaia-seismo/jax`` (the home directory: a cache is never put on
    ceph); elsewhere none. Every program that takes over a second to compile is kept; JAX keys it by the program, the
    shapes, the backend and its own version, so a stale entry is never used."""
    import os
    env = os.environ if environ is None else environ
    value = env.get(CACHE_VARIABLE)
    if value is None:
        if "SLURM_JOB_ID" not in env:
            return None
        value = str(Path.home() / ".cache" / "gaia-seismo" / "jax")
    if value.lower() == "off" or not value:
        return None
    try:
        import jax
    except ImportError:                                     # a task without JAX: nothing to cache
        return None
    folder = Path(value).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(folder))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    return folder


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


def execute(task: str, *, run: str, stage: str, index: int, count: int, output_root, options: dict,
            force: bool = False, planned_code_id: str | None = None) -> dict:
    """Run one index (module docstring). Returns the done marker's record, or ``{"skipped": True}``."""
    spec = get_task(task)
    for name, value in options.items():
        check_value(spec, name, value)
    if not 0 <= index < count:
        raise ValueError(f"stage {stage} has indices 0…{count - 1}, not {index}")
    full = {o.name: options.get(o.name, o.default) for o in spec.options}
    h = provenance.stage_hash(run, stage, task, count, full)
    ctx = TaskContext(run, stage, index, count, Path(output_root), full)
    out = ctx.output_dir
    code = provenance.code_id()
    if not force and provenance.is_done(out, index, stage_hash=h):
        return {"skipped": True}
    check_dependencies()
    out.mkdir(parents=True, exist_ok=True)
    cache = compilation_cache()
    if cache is not None:
        print(f"JAX compilation cache: {cache}", flush=True)
    t0 = time.time()
    result = spec.function(ctx, **full)
    path = provenance.write_marker(out, index, run=run, stage=stage, stage_hash=h, code=code,
                                   seconds=time.time() - t0, result=result, planned_code=planned_code_id)
    return provenance.read_marker(out, index) | {"marker": str(path)}


def run_index(run: Run, stage_name: str, index: int, output_root, *, force: bool = False,
              planned_code_id: str | None = None) -> dict:
    """One index of a stage of ``run``, in this process (the same step a job runs from its command line)."""
    s = run.stage(stage_name)
    return execute(s.task, run=run.name, stage=s.name, index=index, count=s.count, output_root=output_root,
                   options=dict(s.config), force=force, planned_code_id=planned_code_id)


def missing_indices(output_root, stage: str, count: int) -> list[int]:
    """Indices 0…count−1 of ``stage`` without a done marker; raises if the markers disagree on the stage hash."""
    out = Path(output_root) / stage
    missing, hashes = [], set()
    for i in range(count):
        m = provenance.read_marker(out, i)
        if m and m.get("stage") == stage:
            hashes.add(m.get("stage_hash"))
        else:
            missing.append(i)
    if len(hashes) > 1:
        raise RuntimeError(f"stage {stage}: its indices were done with different options ({sorted(hashes)})")
    return missing
