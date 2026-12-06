"""
Study 96: the hybrid on every gold star (lab notebook A54, "Moving the draws with the likelihood").

Study 94's pilot on four gold stars found the hybrid (the network places a small adaptive grid over (x, u), each draw a
cell picked by its likelihood mass and the other five coordinates from the network's kernels, every draw importance-
weighted with the full likelihood) the first network-based method to beat plain importance sampling clearly: its error
two to three times smaller on three stars of four, its effective sample under the population from single digits to tens
(hundreds on a bright star at 3 000 cells), at 100–390 A100-seconds a star. Four stars are an anecdote; this run measures
its bias on the population's scale, on study 89's 130 gold stars without an LSP, beside the kernels in the same run:

  arms  130 tasks (``production-is``, study 62's head, 128 integration steps): the hybrid at 300 and 3 000 cells (16 384
        draws each) and the network's kernels + IS at 16 384 draws. One A100 80 GB, 1 CPU, 16 GB, 1 hour (the pilot's
        slowest star took 7 minutes for both hybrids).

Expected about 15 A100-hours (130 × ~7 minutes), worst case 130; at most 16 at once, about an hour of wall time. On
ceph: 130 star files (~1 MB each, the largest arm's draws stored). Read with study 88: the arms join bp01's Pareto plot
as the curve "hybrid" (``CURVES``), and ``--score gold-hybrid-v0/arms:hybrid300`` etc.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/96_gold_hybrid.py --machine rusty
    gaia-seismo-jobs submit gold-hybrid-v0 --context --resources
"""
from __future__ import annotations

NAME = "gold-hybrid-v0"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"
N_STARS = 130
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(["8"] * 10 + ["10"] * 5),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}          # study 89's
ARMS = {**SELECTION, "head": HEAD, "head_draws": 512, "head_steps": 128, "is_draws": "16384", "hybrid_cells": "300,3000",
        "hybrid_draws": 16384}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("arms", "production-is", ARMS, count=N_STARS, resources=GPU),),
               description="Study 96: the hybrid (network-placed grid + kernels + IS) on the 130 gold stars")
