"""``gaia-seismo-task``: run one index of one stage of a run (design M5d, D1).

    gaia-seismo-task (--run RUN.json | --run-data BASE64) --stage NAME --output-root DIR
                     [--code-id ID] [--index I] [--force]

The run is a file, or (in a job of the jobs layer) its canonical JSON in base64 inside the job script. With
``--code-id``, the task stops unless the code it runs has that id: the installed checkout must be at the commit
the run was planned at. The index defaults to ``$SLURM_ARRAY_TASK_ID`` (an array task), or to 0 for a stage of
one index. The exit code is 0 when the index ran or was already done, nonzero on any failure.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``--run``           —           the run file
``--run-data``      —           the run, base64 of its canonical JSON
``--code-id``       —           the code id the run was planned at
``--stage``         —           the stage to run
``--output-root``   O           the run's output directory (stage outputs are O/<stage>)
``--index``         i           the index; else SLURM_ARRAY_TASK_ID; else 0 if the stage has one
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys

from . import provenance
from .run_file import Run
from .runner import run_index


def resolve_index(given: int | None, count: int) -> int:
    if given is not None:
        return given
    env = os.environ.get("SLURM_ARRAY_TASK_ID")
    if env not in (None, ""):
        return int(env)
    if count == 1:
        return 0
    raise SystemExit("this stage has several indices: give --index or run it as an array task")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gaia-seismo-task", description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="the run file (JSON)")
    src.add_argument("--run-data", help="the run: base64 of its canonical JSON")
    p.add_argument("--stage", required=True)
    p.add_argument("--output-root", required=True, help="the run's output directory")
    p.add_argument("--code-id", help="stop unless the code this process runs has this id")
    p.add_argument("--index", type=int)
    p.add_argument("--force", action="store_true", help="rerun even if the index is done")
    a = p.parse_args(argv)
    run = Run.read(a.run) if a.run else Run.from_dict(json.loads(base64.b64decode(a.run_data)))
    if a.code_id and provenance.code_id() != a.code_id:
        raise SystemExit(f"the installed code is {provenance.code_id()}, the run was planned at {a.code_id}: "
                         "bring the checkout in the machine's environment to that commit first")
    index = resolve_index(a.index, run.stage(a.stage).count)
    record = run_index(run, a.stage, index, a.output_root, force=a.force)
    print(json.dumps({k: record.get(k) for k in ("stage", "index", "code_id", "seconds", "skipped")
                      if k in record}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
