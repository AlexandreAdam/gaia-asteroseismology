"""The task registry: the science a run can call, as typed functions registered by name (design M5d, D1).

A task is a function of a ``TaskContext`` and its own options,

    task(ctx, *, option_1: type = default, …) -> dict | None,

that writes only under ``ctx.output_dir`` and may return a small dict of numbers that goes into the index's
``done.json``. Its options are its whole configuration: the same signature is the task's ``gaia-seismo-task``
command (Typer: ``option_1`` is ``--option-1``), the keys a ``Stage`` config may use, and the arguments the jobs
layer passes one by one to autoslurm, so a job script and its bundle JSON list every setting by name. A task
finds the outputs of other stages through options naming them (``ctx.stage_dir(name)``). Tasks never import the
scheduler; they run the same on the laptop and in a Slurm array task.

Options are plain scalars: ``int``, ``float``, ``str``, ``bool`` (or ``X | None``), each with a default; a
boolean defaults to ``False`` (a bundle can only switch a flag on), lists are comma-separated strings, and a
string value is one shell-safe token (autoslurm writes non-path arguments unquoted).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``TASKS``           —           command name → ``TaskSpec``
``index``, ``count``  i, N      this index of the stage, and the stage's number of indices
``output_root``     O           the run's directory: one subdirectory per stage
``output_dir``      O/s         the stage's output directory, shared by its indices
``options``         —           the task's option values (its configuration)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .run_file import Run, Stage

TASKS: dict[str, TaskSpec] = {}
COMMON = ("run", "stage", "output_root", "index", "count", "planned_code_id", "force")
"""Options every command has; a task's own options may not reuse these names."""
TOKEN = re.compile(r"^[A-Za-z0-9_.,:/+=@-]*$")
SCALARS = (bool, int, float, str)


@dataclass(frozen=True)
class TaskContext:
    """What a task is given besides its options: the run and stage it belongs to, its index, where to write."""

    run: str
    stage: str
    index: int
    count: int
    output_root: Path
    options: dict = field(default_factory=dict)

    @property
    def output_dir(self) -> Path:
        return self.output_root / self.stage

    def stage_dir(self, name: str) -> Path:
        """The output directory of another stage of the same run."""
        return self.output_root / name


@dataclass(frozen=True)
class Option:
    """One option of a task: its name, scalar type, whether it may be None, and its default."""

    name: str
    type: type
    optional: bool
    default: object

    @property
    def flag(self) -> str:
        return "--" + self.name.replace("_", "-")


@dataclass(frozen=True)
class TaskSpec:
    """A registered task: its command name, function and options."""

    name: str
    function: Callable
    options: tuple

    def option(self, name: str) -> Option:
        for o in self.options:
            if o.name == name:
                return o
        raise KeyError(name)


def _scalar(annotation) -> tuple[type, bool]:
    """(scalar type, accepts None) of an option's annotation."""
    args = typing.get_args(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType) and type(None) in args:
        rest = [a for a in args if a is not type(None)]
        if len(rest) == 1 and rest[0] in SCALARS:
            return rest[0], True
    if annotation in SCALARS:
        return annotation, False
    raise TypeError(f"option type {annotation!r}: int, float, str, bool or X | None only")


def options_of(fn: Callable) -> tuple:
    """A task function's options, from its signature (everything after ``ctx``)."""
    hints = typing.get_type_hints(fn)
    params = list(inspect.signature(fn).parameters.values())[1:]
    out = []
    for p in params:
        if p.default is inspect.Parameter.empty:
            raise TypeError(f"{fn.__name__}: option {p.name!r} needs a default")
        if p.name in COMMON:
            raise TypeError(f"{fn.__name__}: option {p.name!r} is a common option of every command")
        kind, optional = _scalar(hints[p.name])
        if kind is bool and p.default is not False:
            raise TypeError(f"{fn.__name__}: boolean option {p.name!r} must default to False")
        out.append(Option(p.name, kind, optional, p.default))
    return tuple(out)


def task(name: str):
    """Register a function as the task (command) ``name``."""
    def register(fn):
        if name in TASKS and TASKS[name].function is not fn:
            raise ValueError(f"task {name!r} is already registered")
        TASKS[name] = TaskSpec(name, fn, options_of(fn))
        return fn
    return register


def get_task(name: str) -> TaskSpec:
    from . import builtin  # noqa: F401  (registers the package's tasks)
    try:
        return TASKS[name]
    except KeyError:
        raise KeyError(f"no task {name!r}; registered: {sorted(TASKS)}") from None


def all_tasks() -> dict[str, TaskSpec]:
    from . import builtin  # noqa: F401
    return dict(TASKS)


def check_value(spec: TaskSpec, name: str, value) -> None:
    """Raise unless ``value`` fits the option ``name`` of the task, and travels as one shell-safe word."""
    try:
        o = spec.option(name)
    except KeyError:
        raise ValueError(f"task {spec.name}: no option {name!r}; options: "
                         f"{', '.join(x.name for x in spec.options)}") from None
    if value is None:
        if not o.optional and o.default is not None:
            raise ValueError(f"task {spec.name}: option {name!r} cannot be None")
        return
    ok = (isinstance(value, bool) if o.type is bool else
          isinstance(value, (int, float)) and not isinstance(value, bool) if o.type is float else
          isinstance(value, int) and not isinstance(value, bool) if o.type is int else
          isinstance(value, str))
    if not ok:
        raise ValueError(f"task {spec.name}: option {name!r} is {o.type.__name__}, got {value!r}")
    if o.type is str and not TOKEN.match(value):
        raise ValueError(f"task {spec.name}: option {name!r} = {value!r} must be one word "
                         "(letters, digits and _.,:/+=@-), as autoslurm writes it unquoted")


def validate_stage(stage: Stage) -> TaskSpec:
    """The stage's task exists and its config is a valid set of that task's options."""
    spec = get_task(stage.task)
    for name, value in stage.config.items():
        check_value(spec, name, value)
    return spec


def validate_run(run: Run) -> None:
    """Every stage of the run names a task and gives it valid options (done before any job is written)."""
    for stage in run.stages:
        validate_stage(stage)
