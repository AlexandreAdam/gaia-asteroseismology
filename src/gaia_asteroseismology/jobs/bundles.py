"""A run as an autoslurm bundle: one job per stage, and the resource view of it (design M5d, D9).

For stage s (task T, options o, N indices) of run R at code id c, the job is

    script             python -m gaia_asteroseismology.tasks T   (the package installed on the machine)
    script_args        --run R --stage s --count N --planned-code-id c --output-root gaia-seismo/<R>
                       then every option of o by name (--batch 4 --solar-ln-step 0.02 …)
    path_args          output_root                              (resolved under the results root)
    slurm              s.resources, plus array = "0-(N−1)" (or the listed indices) when N > 1
    dependencies       the depended-on stages present in the bundle (afterok on the whole array)

so the bundle JSON and the job script list every setting by name; the run's options are checked against the
task commands before the bundle is written (``tasks.registry.validate_run``). Nothing is copied to the machine by
us. The job runs whatever code is installed (the checkout, brought to the latest commit before submitting); c is
recorded next to the code id that actually ran, as metadata. A resubmission bundle has a subset of the stages, and for a
stage the indices to run again; dependencies on stages that are not in it (already done) are dropped.

**At most 50 jobs per bundle** (``MAX_JOBS``; Alexandre's rule, 2026-11-13): a job is one Slurm submission, and an
array is one job whatever its size, so arrays of hundreds of tasks are fine and need no cap on how many run at once.
``bundle`` refuses a larger bundle, and ``gaia-seismo-jobs submit`` checks the bundle file again before sending it.

The resource view is what a person reads before submitting. It is read mechanically from a bundle (the jobs as
they will be submitted, so a resubmission bundle shows only what it reruns): per job, the array size and the
resources per task, and the worst case (every task using its whole time limit),

    GPU-hours = Σ_j N_j · g_j · t_j,        CPU-hours = Σ_j N_j · n_j · c_j · t_j.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``stages``          —           names of the stages to include (default: all)
``indices``         —           stage → the indices to run (default: all)
``max_concurrent``  K           optional cap on concurrent array tasks (``%K``), from resources (none by default)
``MAX_JOBS``        —           the most jobs (Slurm submissions) one bundle may have: 50
``environment``     —           literal environment variables of the job, from resources
``tasks``           N_j         array tasks of job j (1 without an array)
``gpus``            g_j         GPUs per array task (``gres`` ``gpu[:type]:N``, or ``gpus``)
``ntasks``          n_j         Slurm tasks per array task (``tasks``/``ntasks``, default 1)
``cpus``            c_j         CPUs per Slurm task (``cpus_per_task``, default 1)
``hours``           t_j         time limit per array task, in hours
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D9; docs/cluster_workflow_pattern.md, "A run is data".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..tasks.registry import validate_run
from ..tasks.run_file import Run
from .layout import remote_output_root

SCRIPT = "python -m gaia_asteroseismology.tasks"


def array_spec(indices, max_concurrent=None) -> str:
    idx = sorted(int(i) for i in indices)
    spec = f"{idx[0]}-{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1)) else ",".join(map(str, idx))
    return f"{spec}%{int(max_concurrent)}" if max_concurrent else spec


MAX_JOBS = 50


class TooManyJobs(ValueError):
    """A bundle with more jobs (Slurm submissions) than ``MAX_JOBS``."""


def check_job_count(jobs: dict) -> None:
    """Raise unless the bundle has at most ``MAX_JOBS`` jobs (arrays count once, whatever their size)."""
    if len(jobs) > MAX_JOBS:
        raise TooManyJobs(f"{len(jobs)} jobs in one bundle (at most {MAX_JOBS}): merge stages into arrays, "
                          "or split the run")


def bundle(run: Run, code_id: str, stages=None, indices: dict | None = None) -> dict:
    """The autoslurm bundle definition of ``run`` (module docstring)."""
    validate_run(run)
    names = [s.name for s in run.stages] if stages is None else list(stages)
    indices = indices or {}
    jobs = {}
    for s in run.stages:
        if s.name not in names:
            continue
        resources = dict(s.resources)
        cap = resources.pop("max_concurrent", None)
        env = resources.pop("environment", {})
        idx = indices.get(s.name, range(s.count))
        slurm = {"tasks": 1, **resources}
        if s.count > 1:
            slurm["array"] = array_spec(idx, cap)
        jobs[s.name] = {
            "name": s.name,
            "script": f"{SCRIPT} {s.task}",
            "script_args": {"run": run.name, "stage": s.name, "count": s.count, "planned_code_id": code_id,
                            "output_root": str(remote_output_root(run.name)), **s.config},
            "path_args": ["output_root"],
            "slurm": slurm,
            # OpenMP's threads from Slurm's cores, unless the study sets them itself (autoslurm refuses both)
            "runtime_environment": {"OMP_NUM_THREADS": "SLURM_CPUS_PER_TASK"}
            if "cpus_per_task" in resources and "OMP_NUM_THREADS" not in (env or {}) else {},
            "dependencies": [d for d in s.depends_on if d in names],
        }
        if not jobs[s.name]["runtime_environment"]:
            del jobs[s.name]["runtime_environment"]
        if env:
            jobs[s.name]["environment"] = dict(env)
    check_job_count(jobs)
    return jobs


def hours(limit: str | None) -> float | None:
    """A Slurm time limit (``MM``, ``HH:MM:SS``, ``D-HH[:MM[:SS]]``) in hours; None if not set."""
    if not limit:
        return None
    days, _, rest = str(limit).rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    if not days and len(parts) == 1:
        h, m, sec = 0, parts[0], 0                         # Slurm: a bare number is minutes
    else:
        h, m, sec = (parts + [0, 0])[:3]
    return int(days or 0) * 24 + h + m / 60 + sec / 3600


def gpus(slurm: dict) -> int:
    """GPUs per array task: ``gres`` (``gpu:1``, ``gpu:h200:2``) or ``gpus``."""
    if slurm.get("gpus") is not None:
        return int(str(slurm["gpus"]).rsplit(":", 1)[-1])
    m = re.match(r"gpu(?::[A-Za-z0-9_]+)?:(\d+)$", str(slurm.get("gres") or ""))
    return int(m[1]) if m else 0


def array_tasks(spec: str | None) -> tuple[int, int | None]:
    """(number of array tasks, concurrency cap) of an ``--array`` spec (``0-9%2``, ``1,3``, ``0-9:3``)."""
    if not spec:
        return 1, None
    spec, _, cap = str(spec).partition("%")
    n = 0
    for part in spec.split(","):
        rng, _, step = part.partition(":")
        a, _, b = rng.partition("-")
        n += len(range(int(a), int(b or a) + 1, int(step or 1)))
    return n, int(cap) if cap else None


SHARED_PARTITIONS = ("genx",)      # rusty's partition for jobs smaller than a node: nodes shared, a task charged its cores
SMALLEST_NODE = 64                 # cores: rusty's smallest CPU node (icelake); gen and the centre partitions give whole
#                                    nodes, so a 1-core task there holds (and is charged) 64–128 cores (2026-11-28)


def resource_view(jobs: dict) -> dict:
    """Per job of a bundle (name → autoslurm job), the array and the resources per task; the worst case."""
    rows, gpu_h, cpu_h, unbounded, whole = [], 0.0, 0.0, [], []
    for name, job in jobs.items():
        r = job.get("slurm", {})
        n, cap = array_tasks(r.get("array"))
        g, c = gpus(r), int(r.get("tasks", r.get("ntasks", 1))) * int(r.get("cpus_per_task", 1))
        t = hours(r.get("time"))
        if t is None:
            unbounded.append(name)
        else:
            gpu_h += n * g * t
            cpu_h += n * c * t
        if g == 0 and c < SMALLEST_NODE and r.get("partition") not in SHARED_PARTITIONS:
            whole.append(name)
        rows.append({"job": name, "array": r.get("array"), "tasks": n, "max_concurrent": cap,
                     "partition": r.get("partition", "default"), "constraint": r.get("constraint"), "gpus": g,
                     "cpus": c, "mem": r.get("mem"), "time": r.get("time"),
                     "depends_on": list(job.get("dependencies", []))})
    return {"jobs": rows, "n_jobs": len(rows), "n_tasks": sum(row["tasks"] for row in rows),
            "worst_case_gpu_hours": round(gpu_h, 2), "worst_case_cpu_hours": round(cpu_h, 2),
            "jobs_without_time_limit": unbounded, "whole_node_jobs": whole}


def read_bundle(path) -> dict:
    """A saved autoslurm bundle file: name → job (a plain JSON read, here)."""
    data = json.loads(Path(path).read_text())
    return data if isinstance(data, dict) else {j["name"]: j for j in data}


def format_resource_view(view: dict) -> str:
    """The resource view as a plain-text table."""
    head = ("job", "tasks", "partition", "constraint", "GPUs/task", "CPUs/task", "mem/task", "time/task", "after")
    lines = [[s["job"], f"{s['tasks']}" + (f" (≤{s['max_concurrent']} at once)" if s["max_concurrent"] else ""),
              s["partition"], s["constraint"] or "—", str(s["gpus"]), str(s["cpus"]), s["mem"] or "—",
              s["time"] or "—", ", ".join(s["depends_on"]) or "—"] for s in view["jobs"]]
    widths = [max(len(str(x)) for x in col) for col in zip(head, *lines, strict=True)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out = [fmt.format(*head)] + [fmt.format(*row) for row in lines]
    out.append(f"{view['n_jobs']} jobs, {view['n_tasks']} tasks; worst case: {view['worst_case_gpu_hours']} "
               f"GPU-hours, {view['worst_case_cpu_hours']} CPU-hours")
    if view["jobs_without_time_limit"]:
        out.append(f"no time limit (the partition's default applies): {', '.join(view['jobs_without_time_limit'])}")
    if view.get("whole_node_jobs"):
        out.append(f"WARNING, CPU tasks smaller than a node outside {'/'.join(SHARED_PARTITIONS)}: each holds and is "
                   f"charged a whole node (64–128 cores): {', '.join(view['whole_node_jobs'])}")
    return "\n".join(out)
