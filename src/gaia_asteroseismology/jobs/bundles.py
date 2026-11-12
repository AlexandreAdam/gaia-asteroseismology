"""A run as an autoslurm bundle: one job per stage, and the resource view of it (design M5d, D9).

For stage s of run R at code id c, the job is

    script             python -m gaia_asteroseismology.tasks     (the package installed on the machine)
    script_args        --run-data <R as base64 JSON> --stage s --planned-code-id c --output-root gaia-seismo/<R>
    path_args          output_root                              (resolved under the results root)
    slurm              s.resources, plus array = "0-(N−1)" (or the listed indices) when N > 1
    dependencies       the depended-on stages present in the bundle (afterok on the whole array)

The run travels inside the job scripts (autoslurm transfers them), so nothing is copied to the machine by us.
The job runs whatever code is installed (the checkout, brought to the latest commit before submitting); c is
recorded next to the code id that actually ran, as metadata. A resubmission bundle has a subset of the stages, and for a
stage the indices to run again; dependencies on stages that are not in it (already done) are dropped.

The resource view is what a person reads before submitting: per stage, the array size and the resources per
task, and the worst case over the run (every task using its whole time limit),

    GPU-hours = Σ_s N_s · g_s · t_s,        CPU-hours = Σ_s N_s · c_s · t_s.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``stages``          —           names of the stages to include (default: all)
``indices``         —           stage → the indices to run (default: all)
``max_concurrent``  K           optional cap on concurrent array tasks (``%K``), from resources
``environment``     —           literal environment variables of the job, from resources
``count``           N_s         tasks of stage s
``gpus``            g_s         GPUs per task (from ``gres``)
``cpus``            c_s         CPUs per task (``cpus_per_task``, default 1)
``hours``           t_s         time limit per task, in hours
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D9; docs/cluster_workflow_pattern.md, "A run is data".
"""
from __future__ import annotations

import base64
import re

from ..tasks.run_file import Run, canonical_json
from .layout import remote_output_root

SCRIPT = "python -m gaia_asteroseismology.tasks"


def encode_run(run: Run) -> str:
    """The run as one shell-safe word (base64 of its canonical JSON)."""
    return base64.b64encode(canonical_json(run.to_dict()).encode()).decode()


def array_spec(indices, max_concurrent=None) -> str:
    idx = sorted(int(i) for i in indices)
    spec = f"{idx[0]}-{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1)) else ",".join(map(str, idx))
    return f"{spec}%{int(max_concurrent)}" if max_concurrent else spec


def bundle(run: Run, code_id: str, stages=None, indices: dict | None = None) -> dict:
    """The autoslurm bundle definition of ``run`` (module docstring)."""
    names = [s.name for s in run.stages] if stages is None else list(stages)
    indices = indices or {}
    data = encode_run(run)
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
            "script": SCRIPT,
            "script_args": {"run_data": data, "stage": s.name, "planned_code_id": code_id,
                            "output_root": str(remote_output_root(run.name))},
            "path_args": ["output_root"],
            "slurm": slurm,
            "runtime_environment": {"OMP_NUM_THREADS": "SLURM_CPUS_PER_TASK"} if "cpus_per_task" in resources
            else {},
            "dependencies": [d for d in s.depends_on if d in names],
        }
        if not jobs[s.name]["runtime_environment"]:
            del jobs[s.name]["runtime_environment"]
        if env:
            jobs[s.name]["environment"] = dict(env)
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


def gpus(gres: str | None) -> int:
    """GPUs per task from a ``gres`` string (``gpu:1``, ``gpu:h200:2``)."""
    m = re.match(r"gpu(?::[A-Za-z0-9_]+)?:(\d+)$", str(gres or ""))
    return int(m[1]) if m else 0


def resource_view(run: Run) -> dict:
    """Per stage, the array and the resources per task; the run's worst-case GPU- and CPU-hours."""
    rows, gpu_h, cpu_h, unbounded = [], 0.0, 0.0, []
    for s in run.stages:
        r = s.resources
        g, c, t = gpus(r.get("gres")), int(r.get("cpus_per_task", 1)), hours(r.get("time"))
        if t is None:
            unbounded.append(s.name)
        else:
            gpu_h += s.count * g * t
            cpu_h += s.count * c * t
        rows.append({"stage": s.name, "task": s.task, "tasks": s.count, "max_concurrent": r.get("max_concurrent"),
                     "partition": r.get("partition", "default"), "constraint": r.get("constraint"), "gpus": g,
                     "cpus": c, "mem": r.get("mem"), "time": r.get("time"), "depends_on": list(s.depends_on)})
    return {"run": run.name, "stages": rows, "worst_case_gpu_hours": round(gpu_h, 2),
            "worst_case_cpu_hours": round(cpu_h, 2), "stages_without_time_limit": unbounded}


def format_resource_view(view: dict) -> str:
    """The resource view as a plain-text table."""
    head = ("stage", "tasks", "partition", "constraint", "GPUs", "CPUs", "mem", "time", "depends on")
    lines = [[s["stage"], f"{s['tasks']}" + (f" (%{s['max_concurrent']})" if s["max_concurrent"] else ""),
              s["partition"], s["constraint"] or "—", str(s["gpus"]), str(s["cpus"]), s["mem"] or "—",
              s["time"] or "—", ", ".join(s["depends_on"]) or "—"] for s in view["stages"]]
    widths = [max(len(str(x)) for x in col) for col in zip(head, *lines, strict=True)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out = [fmt.format(*head)] + [fmt.format(*row) for row in lines]
    out.append(f"worst case: {view['worst_case_gpu_hours']} GPU-hours, {view['worst_case_cpu_hours']} CPU-hours")
    if view["stages_without_time_limit"]:
        out.append(f"no time limit (the partition's default applies): {', '.join(view['stages_without_time_limit'])}")
    return "\n".join(out)
