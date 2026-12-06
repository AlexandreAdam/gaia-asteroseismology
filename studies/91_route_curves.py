"""
Study 91: the grid and production nested sampling along their cost knobs (design
T1_production_rehearsal_and_dr4_first_look.md §1c, "Accuracy against cost").

The routes for rich and bright stars (§2b), measured as curves on the same gold stars as S1, without an LSP: the first
star of each of gold-v2's 15 cells.

  grid-<n>   4 stages × 15 tasks (``grid-refine``, the adaptive grid capped at n = 1 000, 2 000, 5 000, 20 000 cells,
             no time cap, then the one model's LSP branch with the same budget, ``--lsp-branch``: its ``lsp`` terms are
             what is scored, its cost the grid's plus the branch's). One A100 80 GB, 1 CPU, 32 GB; 1, 1, 2 and 3 hours
             (the full grid took 23–45 A100-minutes a star in study 55; the LSP branch adds to it).
  ns-<n>     3 stages × 15 tasks (``gold-reference --alpha 1``: one nested-sampling run under the interim prior, the box
             alone, so that its dead points serve any population model; n = 100, 250, 500 live points, half replaced per
             step by 20 slice moves). One A100 80 GB, 1 CPU, 32 GB; 1, 2 and 3 hours (a run at 1 000 live points took
             38–118 minutes in gold-v2's medians, 3.6 hours for gold-v1's brightest).

Worst case 195 A100-hours (the limits: 15 × (1 + 1 + 2 + 3) + 15 × (1 + 2 + 3)); expected ≈ 40–60. At most 16 tasks at
once. On ceph: 105 star files, ≈ 0.5 GB (the grids' cells, the runs' dead points). Read with study 88 (``CURVES``).

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/91_route_curves.py --machine rusty
    gaia-seismo-jobs submit route-curves-v0 --context --resources
"""
from __future__ import annotations

NAME = "route-curves-v0"
V2_COUNTS = (8,) * 10 + (10,) * 5
SUBSET = tuple(sum(V2_COUNTS[:k]) for k in range(15))                          # the first star of each cell
COUNTS = ",".join(str(c) for c in V2_COUNTS)
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": COUNTS, "epoch_strata": "0,55,95,1e9", "n_draw": 6000,
             "seed": 55}
CAPS = {1000: 1, 2000: 1, 5000: 2, 20000: 3}                                   # cells: hours
LIVE = {100: 1, 250: 2, 500: 3}                                                # live points: hours


def gpu(hours: int) -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
            "time": f"{hours:02d}:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    stars = ",".join(map(str, SUBSET))
    stages = [Stage(f"grid-{n}", "grid-refine", {**SELECTION, "stars": stars, "arms": "grid", "max_cells": n,
                                                  "grid_minutes": 0.0, "no_reference": True, "lsp_branch": True},
                    count=len(SUBSET), resources=gpu(h)) for n, h in CAPS.items()]
    stages += [Stage(f"ns-{n}", "gold-reference", {**SELECTION, "indices": stars, "runs": 1, "n_live": n, "alpha": 1.0,
                                                    "delete": 0.5, "inner_steps": 20},
                     count=len(SUBSET), resources=gpu(h)) for n, h in LIVE.items()]
    return Run(NAME, tuple(stages), description="Study 91: the grid along its cap and nested sampling along its live points")
