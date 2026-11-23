"""
Study 45, the profiling run: two of A40's stars (S/N 2.1, the one genuinely 2-D, and S/N 32, the brightest) through
``grid-refine`` on one A100 each, the reference stopped at 30 minutes, to measure a cell's cost on the GPU and size the
full run (studies/45_grid_refinement.py; lab notebook A41).

  grid     ``grid-refine --stars 3,7``: each star refined by the grid's defaults (≤ 2 × 10⁴ cells) and by the strict
           reference (≤ 2 × 10⁵ cells or 30 minutes); star_<i>.npz (a few MB each).
  summary  both into grids.npz and summary.json (``grid-summary``): fetched.

What it decides: the time limit and the array of the full run, from the seconds per cell (summary.json: each grid's
``seconds`` and ``evaluations``, and its rounds' times).

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/45_grid_refinement_profile.py --machine <profile>
    gaia-seismo-jobs submit grid-refinement-profile --context --resources
    gaia-seismo-jobs fetch grid-refinement-profile
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("study45", Path(__file__).with_name("45_grid_refinement.py"))
study45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study45)

NAME = "grid-refinement-profile"
OPTIONS = {**study45.GRID, "stars": "3,7", "reference_minutes": 30.0}
RESOURCES = {**study45.GRID_GPU, "time": "01:30:00"}


def run(local: bool = False):
    if local:
        return study45.run(local=True, name=NAME)
    return study45.run(name=NAME, options=OPTIONS, count=2, resources=RESOURCES)


def figures(summary_dir, write_numbers: bool = False):
    return study45.figures(summary_dir, write_numbers=False)
