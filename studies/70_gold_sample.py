"""
Study 70: the gold sample, 128 simulated T1 stars with nested-sampling references, and every method's arms on them
(T1.15 (b), (c), (c′); lab notebook A54, "The gold sample"; PLAN T1.15).

Study 55's references were the grid itself, refined further: 59 of its 60 stopped on their time limit, not their own
criterion (A44), and the grid integrates (q, s) by nodes where the random arms integrate them exactly, so every arm's
measured error held some of the reference's. The gold sample replaces them with an independent standard (your decision,
2026-11-26): each star's terms by nested sampling (blackjax's nested slice sampling, Yallup, Kroupa & Handley 2026,
arXiv:2601.23252), the same pointwise likelihood the random arms integrate, converged by its own criterion, two
independent runs per star so that the reference states and checks its own error. It is kept apart, and grown by new
runs (the next stars of each stratum's pool), never recomputed.

The stars: the S/N-stratified selection of studies 55 and 59 (seed 55, 6000 validation draws, the strata's pools 1340,
443, 492, 492, 847 stars), 20, 20, 24, 32 and 32 from faint to bright (bright-weighted, where the network misses and the
methods fail; the population's S/N mix weights the strata afterwards). The first 12 of each stratum are studies 55 and
59's 60 stars, so their results are rescored directly. Stages:

  reference  128 tasks (``gold-reference``): two nested-sampling runs per star, 1000 live points, half replaced per
             step by 20 slice moves, the prior the 27 population densities' mixture with 10 % of the box (one run gives
             every density's term); the terms, each run's terms, evidence and dead points. One A100 80 GB, 1 CPU,
             32 GB, 2 h (≈ 1–3 × 10⁶ likelihoods a run, ≈ 10–25 minutes; two runs ≲ 1 h).
  gold       one task (``gold-summary``): gold.npz and gold.json, the gold sample. 1 CPU, 8 GB, 20 min.
  arms       128 tasks (``grid-refine``), after the reference (your decision: the arms start once the references are
             done): every method of studies 55, 59 and 69 on every star, no grid reference:
               grid, cap5k, settled   study 55's grid arms (≤ 2 × 10⁴ cells, a 5000-cell cap, the settled rule; 10
                                      minutes each at most);
               is<K>, pop<K>          NPE-IS and tilted NPE-IS, K = 256 … 16 384 (study 59);
               hybrid<C>              NPE-seeded grid IS, C = 300, 1000, 3000 cells, 4096 draws (study 59);
               flow<K>, tmpd<K>       the network's flow unguided and guided (S1), K = 256 … 16 384 (A53: S1 the guided one);
               temper1024             T, the corrector (A53), on every star, so that routing can be scored;
             the head: study 59's export of template-head-v0 at 10⁶ steps (method-arms-v0/head/model.eqx, on ceph).
             One A100 80 GB, 1 CPU, 32 GB, 3 h (≈ 30 minutes of grid arms and ≈ 20 of random arms expected).
  summary    one task (``grid-summary --terms-only``): every arm's terms, errors, ESS, k̂, likelihoods, seconds.

What it decides: every number of studies 55 and 59 again against the gold references (honesty, random part, bias bound,
cost per stratum, the Pareto plot), first on their 60 stars (do the conclusions survive the new standard?), then on all
128; and the guided sampler's questions (S1, its k̂ as a flag for its own failures, T, the routed estimator: S1, T where
k̂ > 0.7) on the same footing. Figures and numbers
with the analysis (prefix ``gld``).

Usage (Alexandre submits; blackjax 1.7.1 must be installed in the cluster environment, which needs JAX ≥ 0.9; plan on the
machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/70_gold_sample.py --machine rusty
    gaia-seismo-jobs submit gold-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "gold-v0"
HEAD = "method-arms-v0/head/model.eqx"
STRATA, COUNTS = "0,0.1,0.3,1,3,1e9", "20,20,24,32,32"
N_STARS = 128
DRAWS = "256,1024,4096,16384"
SELECTION = {"strata": STRATA, "stratum_counts": COUNTS, "n_draw": 6000, "seed": 55}
REFERENCE = {**SELECTION, "runs": 2, "n_live": 1000, "delete": 0.5, "inner_steps": 20, "alpha": 0.1}
ARMS = {**SELECTION, "arms": "grid,cap5k,settled", "max_cells": 20_000, "grid_minutes": 10.0, "no_reference": True,
        "chunk": 16384, "head": HEAD, "head_draws": 512, "head_steps": 32, "is_draws": DRAWS, "pop_draws": DRAWS,
        "pop_pilot": "0,0", "hybrid_cells": "300,1000,3000", "hybrid_draws": 4096, "flow_draws": DRAWS,
        "flow_forms": "none,tmpd", "temper_particles": 1024}
LOCAL_SELECTION = {"strata": STRATA, "stratum_counts": "1,1,1,1,1", "n_draw": 600, "seed": 55}
LOCAL_REFERENCE = {**LOCAL_SELECTION, "runs": 2, "n_live": 200, "delete": 0.5, "inner_steps": 20, "refits": 0,
                   "offsets_x": "0,0.1", "offsets_d": "0"}
LOCAL_ARMS = {**LOCAL_SELECTION, "arms": "grid", "max_cells": 600, "no_reference": True, "n_q": 3, "n_s": 3,
              "refits": 0, "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024, "head": "", "head_draws": 64,
              "head_steps": 8, "is_draws": "256", "pop_draws": "256", "flow_draws": "64", "flow_forms": "none,tmpd",
              "temper_particles": 256, "temper_seed": 256}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False, head: str = "", stars: int = 1) -> Run:
    """``local``: ``stars`` stars, small settings, ``head`` a local template head (the tests train a tiny one)."""
    n = stars if local else N_STARS
    ref_opts = LOCAL_REFERENCE if local else REFERENCE
    arm_opts = {**LOCAL_ARMS, "head": head} if local else ARMS
    res = (lambda hours: {}) if local else (lambda hours: {**GPU, "time": f"{hours:02d}:00:00"})
    return Run(NAME, (
        Stage("reference", "gold-reference", ref_opts, count=n, resources=res(2)),
        Stage("gold", "gold-summary", {"from_stage": "reference", "from_count": n},
              resources={} if local else SUMMARY, depends_on=("reference",)),
        Stage("arms", "grid-refine", arm_opts, count=n, resources=res(3), depends_on=("reference",)),
        Stage("summary", "grid-summary", {"from_stage": "arms", "from_count": n, "terms_only": True},
              resources={} if local else SUMMARY, depends_on=("arms",))),
        description="Study 70: the gold sample (nested-sampling references) and every method's arms on it")
