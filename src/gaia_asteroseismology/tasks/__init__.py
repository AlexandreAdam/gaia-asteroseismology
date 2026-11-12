"""The work layer: tasks a run can call, and the one entry point that runs them (design M5d, D1–D4).

Nothing here imports the scheduler; every task runs the same on the laptop and in a Slurm array task.

Modules
-------
run_file      Run and Stage: a run as data, its JSON file and hash
registry      the task registry and the context a task receives
provenance    code id, dependency hash, done markers
runner        one index of one stage: skip if done, run, record
builtin       the package's small tasks (echo, gather), registered on first use
pipeline      the pipeline as tasks: set, shards, merge, summary
diagnostics   what JAX sees on the machine, and device–CPU agreement
__main__      ``gaia-seismo-task`` / ``python -m gaia_asteroseismology.tasks``
"""
from .registry import TaskContext, get_task, task
from .run_file import Run, Stage
from .runner import missing_indices, run_index

__all__ = ["Run", "Stage", "TaskContext", "get_task", "missing_indices", "run_index", "task"]
