"""The package's tasks, registered by name (design M5d, D1).

* ``echo``: writes ``{index, count, config}`` to ``<index>.json``; the smallest task, for tests and smoke runs.
  ``config["fail_once"]`` lists indices that fail on their first attempt (a transient failure, for tests of
  resubmission).
* ``environment_report`` (``diagnostics``): what JAX sees, and device–CPU agreement (E0).
* the pipeline's tasks (``pipeline``): ``self_challenge_set``, ``pipeline_shard``, ``pipeline_merge``,
  ``pipeline_summary``.
* ``gather``: reads every ``<index>.json`` of the stages it depends on and writes their list to
  ``gathered.json``; fails naming the indices that are missing (the shape every reducer follows).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ctx``             —           the task's context (``registry.TaskContext``)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D1; docs/cluster_workflow_pattern.md, "Three layers".
"""
from __future__ import annotations

import json

from .registry import task
from .runner import missing_indices


def write_json(path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@task("echo")
def echo(ctx):
    if ctx.index in ctx.config.get("fail_once", []):
        flag = ctx.output_dir / f"failed_once_{ctx.index}"
        if not flag.exists():
            flag.write_text("")
            raise RuntimeError(f"index {ctx.index} fails on its first attempt (fail_once)")
    write_json(ctx.output_dir / f"{ctx.index}.json", {"index": ctx.index, "count": ctx.count, "config": ctx.config})
    return {"index": ctx.index}


@task("gather")
def gather(ctx):
    root = ctx.output_dir.parent
    items = []
    for name in ctx.stage.depends_on:
        missing = missing_indices(ctx.run, name, root)
        if missing:
            raise RuntimeError(f"stage {name}: indices {missing} are not done")
        for i in range(ctx.run.stage(name).count):
            items.append(json.loads((ctx.inputs[name] / f"{i}.json").read_text()))
    write_json(ctx.output_dir / "gathered.json", items)
    return {"n": len(items)}


from . import diagnostics, pipeline  # noqa: E402,F401  (registers their tasks)
