"""A run as an autoslurm bundle: one job per stage (design M5d, D9).

For stage s of run R at code id c, the job is

    script             python -m gaia_asteroseismology.tasks
    working_directory  gaia-seismo/code/<c>/src              (project-relative: the snapshot is imported)
    script_args        --run <run file> --stage s --output-root gaia-seismo/<R>
    input_args         run                                   (autoslurm checks it exists before submitting)
    path_args          output_root                           (resolved under the results root)
    slurm              s.resources, plus array = "0-(N−1)" (or the listed indices) when N > 1
    dependencies       the depended-on stages present in the bundle (afterok on the whole array)

A resubmission bundle has a subset of the stages, and for a stage the indices to run again; dependencies on
stages that are not in it (already done) are dropped.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``stages``          —           names of the stages to include (default: all)
``indices``         —           stage → the indices to run (default: all)
``max_concurrent``  K           optional cap on concurrent array tasks (``%K``), from resources
``environment``     —           literal environment variables of the job, from resources
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D9; docs/cluster_workflow_pattern.md, "A run is data".
"""
from __future__ import annotations

from ..tasks.run_file import Run
from .layout import remote_code, remote_output_root, remote_run_file

SCRIPT = "python -m gaia_asteroseismology.tasks"


def array_spec(indices, max_concurrent=None) -> str:
    idx = sorted(int(i) for i in indices)
    spec = f"{idx[0]}-{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1)) else ",".join(map(str, idx))
    return f"{spec}%{int(max_concurrent)}" if max_concurrent else spec


def bundle(run: Run, code_id: str, stages=None, indices: dict | None = None) -> dict:
    """The autoslurm bundle definition of ``run`` (module docstring)."""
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
            "script": SCRIPT,
            "working_directory": f"{remote_code(code_id)}/src",
            "script_args": {"run": str(remote_run_file(run.name)), "stage": s.name,
                            "output_root": str(remote_output_root(run.name))},
            "input_args": ["run"],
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
