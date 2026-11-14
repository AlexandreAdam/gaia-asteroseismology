"""
E0: the first run on the cluster: does the environment work, and does a GPU give the CPU's evidences?

Not a study of the model (no lab-notebook chapter of its own; its result goes into the profiling chapter, M5d.4):
an infrastructure check, run through the jobs layer (design/M5d_compute.md, experiment E0). The run:

  env       environment-report on one GPU: JAX's versions, backend and devices, 64-bit mode, the device's
            memory; class grids of 3 synthetic stars on the GPU and on the CPU, their largest difference
            (must be ≤ 1e-6 nats; ≈ 1e-10 expected). The run stops here if the environment is wrong.
  set       a self-challenge set of 8 stars drawn from the inference's own model (CPU)
  shards    the pipeline on the set in 2 shards of 4 stars, each batched in one compiled call on one GPU
  merge     the two shards into the set's estimates and likelihood files (CPU)
  summary   estimates, truth, environment.json and summary.json: what comes back

Usage (on the laptop, with autoslurm's development version and a machine profile for the cluster):

    gaia-seismo-jobs plan studies/e0_gpu_smoke.py --machine <profile>
    gaia-seismo-jobs show e0-gpu-smoke                          # this context and the bundle's resources
    gaia-seismo-jobs submit e0-gpu-smoke --context --resources  # print them, ask, pull the checkout, submit
    gaia-seismo-jobs status e0-gpu-smoke [--logs]
    gaia-seismo-jobs fetch e0-gpu-smoke
    gaia-seismo-jobs figures studies/e0_gpu_smoke.py

``run(local=True)`` is the same graph on CPUs with a tiny grid, for tests on the laptop.
"""
import json
import sys
from pathlib import Path

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e0-gpu-smoke"

# One A100 80 GB on rusty's gpu partition (-C a100-80gb: -C a100 also matches 20 GB MIG slices): a smoke test
# needs no H200 (an A100 node has 16 cores and ~256 GB per GPU).
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G",
       "time": "00:30:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
CPU = {"cpus_per_task": 4, "mem": "16G", "time": "00:15:00"}      # the cluster's default partition

# The grid, as pipeline-shard options (solar_* for solar_like_cells, mode_* for one_mode_cells).
MEDIUM_GRID = {"solar_ln_step": 0.02, "solar_tail_step": 0.05, "mode_ln_step": 0.6}
TINY_GRID = {"solar_width": 2.0, "solar_ln_step": 0.08, "solar_n_linewidth": 2, "solar_n_dnu_factor": 3,
             "solar_tail_step": 0.3, "mode_ln_step": 1.2, "mode_oversample": 0.25}


def run(local: bool = False) -> Run:
    gpu, cpu = ({}, {}) if local else (GPU, CPU)
    grid = TINY_GRID if local else MEDIUM_GRID
    n_stars, n_shards = (4, 2) if local else (8, 2)
    return Run(NAME, (
        Stage("env", "environment-report", {"require_gpu": not local, "n_stars": 2 if local else 3},
              resources=gpu),
        Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": 1700},
              resources=cpu),
        Stage("shards", "pipeline-shard", {"lightcurves_stage": "set", "batch": n_stars // n_shards, **grid},
              count=n_shards, resources=gpu, depends_on=("set", "env")),
        Stage("merge", "pipeline-merge", {"shards_stage": "shards", "n_shards": n_shards}, resources=cpu,
              depends_on=("shards",)),
        Stage("summary", "pipeline-summary", {"merge_stage": "merge", "set_stage": "set", "include": "env"},
              resources=cpu, depends_on=("merge", "set", "env")),
    ), description="E0: environment, device-CPU agreement, a small batched pipeline run on GPUs")


def study_support():
    """studies/study_support.py (the notes' paths; needs the ``studies`` extra), or None without matplotlib."""
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    except ImportError as err:
        print(f"(numbers not written: {err}; install the studies extra)")
        return None
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


def figures(summary_dir, write_numbers: bool = True):
    """No figure: print what E0 settles, and write its numbers (\\eZero…) into notes/numbers.tex."""
    env = json.loads((summary_dir / "env_environment.json").read_text())
    summary = json.loads((summary_dir / "summary.json").read_text())
    agree = env["agreement"]
    print(f"code {env['code_id']} on {env['host']}: JAX {env['jax']} ({env['backend']}: {', '.join(env['devices'])}),"
          f" float64 {env['x64']}")
    print(f"device vs CPU: max |Δ log L| = {agree['max_abs_diff']:.2e} nats; "
          f"{agree['seconds_device']:.1f} s on the device, {agree['seconds_cpu']:.1f} s on the CPU "
          f"({agree['n_stars']} stars, cells {agree['cells']})")
    print(f"pipeline: {summary['n_stars']} stars, status {summary['status']}, "
          f"seconds per star {summary['seconds_per_star']}, cells {summary['cells_per_class']}")
    support = study_support()
    if support is None:
        return None
    sec, cells = summary["seconds_per_star"], summary["cells_per_class"]
    return support.save_run_numbers("eZero", {
        "eZeroDiff": support.sci(agree["max_abs_diff"]), "eZeroCheckStars": agree["n_stars"],
        "eZeroCheckCells": sum(agree["cells"].values()), "eZeroSecGpu": f"{agree['seconds_device']:.1f}",
        "eZeroSecCpu": f"{agree['seconds_cpu']:.1f}", "eZeroJax": env["jax"], "eZeroPython": env["python"],
        "eZeroStars": summary["n_stars"], "eZeroOk": summary["status"].get("ok", 0),
        "eZeroSecStar": f"{sec['median']:.1f}", "eZeroSecStarMax": f"{sec['max']:.1f}",
        "eZeroCellsMode": f"{cells['mode']:,}".replace(",", "\\,"),
        "eZeroCellsSolar": f"{cells['solar_like']:,}".replace(",", "\\,")}, write_numbers)
