"""The task registry: the science a run can call, as plain functions registered by name (design M5d, D1).

A task is a function of one ``TaskContext``,

    task(ctx) -> dict | None,      ctx = (run, stage, index, count, output_dir, inputs),

that reads its configuration from ``ctx.stage.config``, writes only under ``ctx.output_dir`` and may return a
small dict of numbers that goes into the index's ``done.json``. ``inputs`` maps each stage the current one
depends on to that stage's output directory. Tasks never import the scheduler; they run the same on the laptop
and in a Slurm array task.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``TASKS``           —           name → function
``index``, ``count``  i, N      this index of the stage, and the stage's number of indices
``output_dir``      —           the stage's output directory, shared by its indices
``inputs``          —           depended-on stage name → its output directory
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .run_file import Run, Stage

TASKS: dict[str, Callable] = {}


@dataclass(frozen=True)
class TaskContext:
    """What a task is given: its run and stage, its index, where to write and where its inputs are."""

    run: Run
    stage: Stage
    index: int
    output_dir: Path
    inputs: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return self.stage.count

    @property
    def config(self) -> dict:
        return self.stage.config


def task(name: str):
    """Register a function as the task ``name``."""
    def register(fn):
        if name in TASKS and TASKS[name] is not fn:
            raise ValueError(f"task {name!r} is already registered")
        TASKS[name] = fn
        return fn
    return register


def get_task(name: str) -> Callable:
    from . import builtin  # noqa: F401  (registers the package's tasks)
    try:
        return TASKS[name]
    except KeyError:
        raise KeyError(f"no task {name!r}; registered: {sorted(TASKS)}") from None
