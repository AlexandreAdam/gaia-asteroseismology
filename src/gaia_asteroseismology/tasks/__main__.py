"""``gaia-seismo-task``: run one index of one stage, one Typer command per task (design M5d, D1).

    gaia-seismo-task TASK --run R --stage S --output-root DIR [--index I] [--count N]
                          [--planned-code-id ID] [--force] [task options…]

    e.g. gaia-seismo-task pipeline-shard --run e0-gpu-smoke --stage shards --count 2 \\
             --output-root gaia-seismo/e0-gpu-smoke --lightcurves-stage set --batch 4 --solar-ln-step 0.02

Each registered task is a command whose options are the task function's own (``--option-name`` for
``option_name``), after the options every command shares. The index defaults to ``$SLURM_ARRAY_TASK_ID`` (an
array task), or to 0 for a stage of one index. ``--planned-code-id`` is metadata: the commit the laptop was at when
the run was planned; the task runs the installed code, and its done marker records both. The exit code is 0 when
the index ran or was already done, nonzero on any failure. ``gaia-seismo-task --help`` lists the tasks;
``gaia-seismo-task TASK --help`` lists a task's options.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``--run``           —           the run's name (recorded in done markers)
``--stage``         —           the stage's name; its outputs go to ``<output-root>/<stage>``
``--output-root``   O           the run's output directory
``--index``         i           the index; else SLURM_ARRAY_TASK_ID; else 0 if the stage has one
``--count``         N           the stage's number of indices (its array size)
``--planned-code-id`` —         the laptop's code id when the run was planned (recorded)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from typing import Optional

import typer

from .registry import TaskSpec, all_tasks
from .runner import execute


def resolve_index(given: int | None, count: int) -> int:
    if given is not None:
        return given
    env = os.environ.get("SLURM_ARRAY_TASK_ID")
    if env not in (None, ""):
        return int(env)
    if count == 1:
        return 0
    raise SystemExit("this stage has several indices: give --index or run it as an array task")


def _common() -> list[inspect.Parameter]:
    kw = inspect.Parameter.KEYWORD_ONLY
    return [
        inspect.Parameter("run", kw, annotation=str, default=typer.Option(..., help="the run's name")),
        inspect.Parameter("stage", kw, annotation=str, default=typer.Option(..., help="the stage's name")),
        inspect.Parameter("output_root", kw, annotation=str,
                          default=typer.Option(..., help="the run's output directory")),
        inspect.Parameter("index", kw, annotation=Optional[int],  # noqa: UP045  (Typer reads the annotation)
                          default=typer.Option(None, help="the index (default: SLURM_ARRAY_TASK_ID)")),
        inspect.Parameter("count", kw, annotation=int, default=typer.Option(1, help="the stage's indices")),
        inspect.Parameter("planned_code_id", kw, annotation=Optional[str],  # noqa: UP045
                          default=typer.Option(None, help="the code id the run was planned at (recorded)")),
        inspect.Parameter("force", kw, annotation=bool, default=typer.Option(False, help="rerun a done index")),
    ]


def _command(spec: TaskSpec):
    """A Typer command for one task: the common options, then the task's own (its signature)."""
    def command(**kw):
        common = {k: kw.pop(k) for k in ("run", "stage", "output_root", "index", "count", "planned_code_id",
                                         "force")}
        index = resolve_index(common.pop("index"), common["count"])
        record = execute(spec.name, index=index, options=kw, **common)
        print(json.dumps({k: record.get(k) for k in ("stage", "index", "code_id", "planned_code_id", "seconds",
                                                     "skipped") if k in record}))

    own = [inspect.Parameter(o.name, inspect.Parameter.KEYWORD_ONLY, default=o.default,
                             annotation=Optional[o.type] if o.optional else o.type)  # noqa: UP045
           for o in spec.options]
    command.__signature__ = inspect.Signature(_common() + own)
    command.__doc__ = (inspect.getdoc(spec.function) or f"The {spec.name} task.").split("\n")[0]
    return command


def app() -> typer.Typer:
    cli = typer.Typer(add_completion=False, no_args_is_help=True,
                      help="Run one index of one stage of a gaia-asteroseismology run.")
    for name, spec in sorted(all_tasks().items()):
        cli.command(name)(_command(spec))
    return cli


def main(argv=None) -> int:
    """The entry point. From the shell (``argv`` None) Typer handles usage errors and exit codes; called with a
    list (tests), it returns 0 or raises."""
    command = typer.main.get_command(app())
    if argv is None:
        command.main(prog_name="gaia-seismo-task")             # exits
    command.main(args=list(argv), prog_name="gaia-seismo-task", standalone_mode=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
