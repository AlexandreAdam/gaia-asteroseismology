"""The work layer: tasks a run can call, and the one entry point that runs them (design M5d, D1–D4).

Nothing here imports the scheduler; every task runs the same on the laptop and in a Slurm array task.

Modules
-------
run_file      Run and Stage: a run as data, its JSON file and hash
registry      the task registry: typed task functions, their options, the context a task receives
provenance    code id, dependency hash, done markers
runner        one index of one stage: skip if done, run, record; missing indices for reducers
builtin       the package's small tasks (echo, gather), registered on first use
pipeline      the pipeline as tasks: set, shards, merge, summary
prior_shape   the training prior's shape at its edges, box against soft (study 29)
calibration   how much each simulated star tells about the drift (study 28)
posterior_check  a trained posterior against the exact likelihood on fresh validation stars (study 32)
detected_weights why detected stars' importance weights collapse: the exact posterior by MCMC (study 35)
diagnostics   what JAX sees on the machine, and device–CPU agreement
__main__      ``gaia-seismo-task`` / ``python -m gaia_asteroseismology.tasks``: one Typer command per task
"""
from .registry import TaskContext, get_task, task, validate_run
from .run_file import Run, Stage
from .runner import execute, missing_indices, run_index

__all__ = ["Run", "Stage", "TaskContext", "execute", "get_task", "missing_indices", "run_index", "task",
           "validate_run"]
