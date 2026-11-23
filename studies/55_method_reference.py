"""
Study 55: T1.15 (b) and the grid's arms of (c): an S/N-stratified population of simulated T1 stars, each refined to a
converged reference and by three of the grid's stopping rules, its term in the population fit on 27 population
densities for each (lab notebook A44; PLAN T1.15).

The population: simulated T1 stars (the amortized stream's validation draws of seed 55 on DR4-like sampling, kept in
T1's domain) in the five S/N strata of study 54 (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3), 12 a stratum, each stratum's stars
in draw order so that it carries T1's own mix of ν_max, Q and sampling (``grid_refinement.select_stratified``). The
strata's shares of T1 (in the 6000 draws: 37, 12, 14, 14, 23 %) weight them when the errors are propagated. G band, the
outlier mixture of the reference likelihood; no LSP branch yet (the evaluator has no LSP term: T1.13).

Per star (``grid-refine``, the evaluator at a 16 384-row batch, study 47):
  arms       the grid's defaults (≤ 2 × 10⁴ cells), a 5000-cell cap, the settled rule (stop once log Z moved by
             < 0.01 nat over two rounds); each ≤ 10 minutes;
  reference  every column refined in u, reach 25 nats, tol 0.25, mass_tol 10⁻⁴, no stop at the resolution, ≤ 2 × 10⁵
             cells or 60 minutes;
  terms      log I(Λ) on the 27 densities around the truth (centres shifted −0.3 … 0.3 dex in log ν_c, −0.04, 0, 0.04 in
             log Δν, widths 0.05 and 0.02 dex), for each run: δ = arm − reference, and its change across the centres,
             the gradient the budget needs (a shift of the centre by Δb (ℓ − ℓ₀) is a change of an exponent b).

  grid     60 tasks (``grid-refine``), one A100 80 GB, 1 CPU, 32 GB, 2 h; star_<i>.npz (a few MB each).
  summary  one task (``grid-summary --terms-only``): each run's terms and coarse map, and summary.json (fetched).

What it decides, with study 54's budget: whether the grid's arms meet the per-star tolerance stratum by stratum
(worst case within each stratum), at what cost (seconds and cells per star), and how well the Fisher approximation of
study 54 holds against the exact terms. Figures and numbers when fetched.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/55_method_reference.py --machine <profile>
    gaia-seismo-jobs submit method-reference-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "method-reference-v0"
STRATA = "0,0.1,0.3,1,3,1e9"
PER_STRATUM = 12
N_STARS = 5 * PER_STRATUM
OPTIONS = {"strata": STRATA, "per_stratum": PER_STRATUM, "n_draw": 6000, "seed": 55, "arms": "grid,cap5k,settled",
           "max_cells": 20_000, "grid_minutes": 10.0, "reference_cells": 200_000, "reference_minutes": 60.0,
           "chunk": 16384}
LOCAL = {"strata": STRATA, "per_stratum": 1, "n_draw": 600, "seed": 55, "arms": "grid,settled", "n_q": 1, "n_s": 2,
         "refits": 0, "max_cells": 600, "reference_cells": 1200, "reference_minutes": 2.0, "offsets_x": "0",
         "offsets_d": "0", "chunk": 1024}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False) -> Run:
    n = 1 if local else N_STARS
    stages = (Stage("grid", "grid-refine", LOCAL if local else OPTIONS, count=n, resources={} if local else GPU),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n, "terms_only": True},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 55: T1.15 (b), an S/N-stratified reference and the grid's stopping rules")


def figures(summary_dir, write_numbers: bool = False):
    import json
    from pathlib import Path
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    for r in rows:
        arms = {k: (v["cells"], round(v["seconds"])) for k, v in r.items() if isinstance(v, dict) and "cells" in v}
        print(r["star"], r["stratum"], f"S/N {r['snr']:.2f}", arms)
    return rows
