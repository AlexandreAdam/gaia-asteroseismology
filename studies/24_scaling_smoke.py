"""
Study 24, smoke run: one task of the scaling run on a GPU, to measure its cost before the 24 (M10.4; lab notebook A24).

  runs      one task (``scaling-run --config-index 3``): the slowest configuration of the grid (cosine, the energy
            head, width 512, second-order Tweedie term and hinge), trained 5000 steps and evaluated once, as in the full
            run (32 conditions, 1000 samples each, the population and noise-level diagnostics included). Its seconds per step and the evaluation's wall time set the full run's
            time limit; its results check that every metric comes out on the GPU.
  summary   its run file as scaling.npz and grid.json (``scaling-summary``): what is fetched.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/24_scaling_smoke.py --machine <profile>
    gaia-seismo-jobs submit scaling-v0-smoke --context --resources
    gaia-seismo-jobs fetch scaling-v0-smoke
    gaia-seismo-jobs figures studies/24_scaling_smoke.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "scaling-v0-smoke"
STEPS = 5000
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    options = {"config_index": 3, **({"quick": True} if local else {"steps": STEPS, "checkpoints": str(STEPS)})}
    return Run(NAME, (
        Stage("runs", "scaling-run", options, count=1, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": 1}, resources=summ, depends_on=("runs",)),
    ), description="Study 24 smoke run: the slowest configuration of the benchmark, 5000 steps, on one A100")


def figures(summary_dir, write_numbers: bool = True):
    """The measured cost, and what it means for the full run's 4 h limit."""
    grid = json.loads((Path(summary_dir) / "grid.json").read_text())["runs"]
    with np.load(Path(summary_dir) / "scaling.npz") as f:
        stops = f["0/checkpoints"]
        last = int(stops[-1])
        seconds = float(f[f"0/{last}/seconds"])
        widths = f["0/eval_widths"]
        by_width = {name: np.nanmedian(f[f"0/{last}/{name}"].reshape(4, len(widths)), 0)
                    for name in ("efficiency", "density_error", "population_importance_0.01")}
    per_step = seconds / last
    print(f"configuration {grid[0]}: {1e3 * per_step:.2f} ms a step; 4 × 10⁵ steps would take "
          f"{4e5 * per_step / 3600:.2f} h of training. After {last} steps, by width (median over the four kinds):")
    for j in np.argsort(widths):
        print(f"  10^{widths[j]:+.1f}: efficiency {by_width['efficiency'][j]:.2f}, density error "
              f"{by_width['density_error'][j]:.2f} nat, population error {by_width['population_importance_0.01'][j]:.2g}")
