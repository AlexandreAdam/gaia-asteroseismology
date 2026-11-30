"""
Study 94: the two methods built after study 89, on four gold stars first (lab notebook A54, "Every method on the gold
stars", "Does the network need a different architecture?").

Study 89 found the network's methods failing in two ways (A54, Figure bp04): unguided proposals ignore the population on
faint stars, and every network proposal is wider than a bright star's likelihood peak; inside the population the
target is a comb of alias peaks no network draw resolves. Two methods that move the draws with the exact likelihood
were then built in ``production-is`` and tested on the laptop:

  hybrid<C>  the network places a small adaptive grid of at most C cells over (x, u) (A51's network-seeded grid), its
             cells drawn in proportion to their likelihood mass, the other five coordinates from the network's kernels,
             every draw importance-weighted with the full likelihood;
  smc<N>     twisted sequential Monte Carlo on the network's reverse chain, guided to the population, with
             Metropolis–Hastings moves under the exact likelihood at 8 levels below noise 0.3 (A53's S4): the likelihood
             moves the particles into the comb.

Their cost on an A100 is unmeasured, so a pilot of four stars of gold-v2's selection, spanning the cells: star 0 (sparse,
faint), 20 (sparse, S/N 0.9), 32 (sparse, S/N 3.1) and 80 (rich epochs, no signal), the stars of A54's draws figure
where it has them.

  pilot  4 tasks (``production-is``, study 62's head): the hybrid at 300, 1 000 and 3 000 cells (16 384 draws each), SMC
         at 1 024 particles (256 steps, 8 checkpoints, 2 moves each), and beside them the kernels and the guided flow at
         16 384 draws (128 integration steps) for comparison. One A100 80 GB, 1 CPU, 16 GB, 1 hour.

Worst case 4 A100-hours, expected about 1. On ceph: four star files (a few MB). Read with study 88: each arm's terms
against the references (``--score pilot:hybrid1000`` etc.), its seconds, ESS and k̂; it sizes the full run on all 130
gold stars.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/94_new_arms_pilot.py --machine rusty
    gaia-seismo-jobs submit new-arms-pilot --context --resources
"""
from __future__ import annotations

NAME = "new-arms-pilot"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"
STARS = (0, 20, 32, 80)
SELECTION = {"strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(["8"] * 10 + ["10"] * 5),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
ARMS = {**SELECTION, "head": HEAD, "indices": ",".join(str(i) for i in STARS), "head_draws": 512, "head_steps": 128,
        "is_draws": "16384", "flow_draws": "16384", "flow_forms": "tmpd", "hybrid_cells": "300,1000,3000",
        "hybrid_draws": 16384, "smc_particles": "1024", "smc_steps": 256, "smc_checkpoints": 8, "smc_mh": 2}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("pilot", "production-is", ARMS, count=len(STARS), resources=GPU),),
               description="Study 94: the hybrid and twisted SMC with the likelihood, a pilot on four gold stars")
