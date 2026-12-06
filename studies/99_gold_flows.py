"""
Study 99: the network's flows on the gold stars at 128 integration steps, their defensive mixture, and study 95's
seven-parameter network (lab notebook A54, "Comparing the methods by their effective sample", "The mixture").

Study 89 ran the network's two flows at 32 integration steps: the unguided flow with its exact density and the flow
guided to the population (Tweedie moment projection). A54's effective-sample comparison (bp07--bp10) found the guided
flow dominant on stars whose posterior is as wide as the population and worse than the unguided one on narrower ones,
and its terms about 2 nat above the unguided flow's on the narrow and middle stars. A step scan on four gold stars
(2026-12-01, the laptop) then found 32 steps too few for the unguided flow on one star of four (its effective sample
16 → 116 at 128 steps) and the guided flow's 32-step density off by up to 1.8 nat; on star 108 the guided flow's
effective sample under the population rose from 1.7 at 32 steps to 8.2 at 128. (The k̂ these runs stored is of the
weights under the interim prior, which a guided proposal does not aim at: from this run on, ``k_hat_population``, k̂ of
the weights times each population density, is stored beside it and is the one read.) So:

  * both flows at **128 steps** (``--flow-steps 128``), at 4 096 and 16 384 draws (``flow<K>``, ``tmpd<K>``);
  * their **defensive mixture** (``mix<K>``): K/2 draws of each flow, every draw weighted by ½ q_unguided + ½ q_guided,
    its own flow's density from the forward map and the other's at the draw by the reverse ODE
    (``guided_flow.log_density``): the unguided half covers where the guided flow is thin, so the weights' tails stay
    bounded, and the guided half keeps its large effective sample on the wide stars;

on study 89's 130 gold stars without an LSP, for two networks:

  production   study 62's network (``template-head-lsp-gband-v0``), as study 89: the steps' and the mixture's effect.
  seven-d      study 95 v1's seven-parameter variant (``network-variants-v1/seven-d``: the periodogram's peaks in the
               context, the "focused" noise sampling, the v2 training stream, 5 × 10⁵ steps), the same arms and the
               kernels + IS at 16 384 draws: is the new network better?
  pop-seven-d  study 95 v1's population-conditioned 7-D variant, given the pilot population in its context (its draws
               already target the star's posterior under it: the guidance learnt), its unguided flow at 4 096 and
               16 384 draws and its kernels at 16 384; never guided again (that would count the population twice).

  130 tasks a stage (``production-is``), one gold star each. One A100 80 GB, 1 CPU, 16 GB; 1 hour (the two 7-D stages
  with every flow), 30 minutes (pop-seven-d).

**Cost.** Measured on the laptop (gold star 108, 1 024 draws, 128 steps): the unguided flow 32 s, the guided 185 s, the
mixture 202 s (half the draws from each flow, then each draw's density under the other: the guided flow's reverse ODE
nests a Jacobian in a Jacobian). Study 89's A100 ran the flows about 25 times the laptop's speed, so a star of the two
7-D stages should take about 6 minutes (both K, all three flows), of pop-seven-d about 1. Expected about 30 A100-hours
(130 × (6 + 6 + 1.5) minutes, compilation included); worst case 325 (the limits). At most 16 at once: about 2.5 hours of
wall time. On ceph: 390 star files of ~1 MB.

**The reading, fixed before the data** (study 88: ``--score gold-flows-v0/production:mix16384`` etc., and the effective
sample, ``ess_pareto`` / ``ess_strata`` with these arms): per arm, the law-level bias on bp01's scale against the
references' floor; the effective sample at the population's centre by posterior-width stratum (bp09's) and k̂ under the
population (``k_hat_population`` at the centre): its median and share above 0.7. The mixture works if, in every width
stratum, its effective sample is at least about half the better flow's, its k̂ under the population no worse than the
better flow's, and its bias no worse than either's: one arm never far from the best, no routing needed; 128 steps matter if the 128-step arms' bias and k̂ differ from study 89's 32-step ones; the new network
is better if its arms beat production's on the same stars.

**v1** (``gold-flows-v1``, 2026-12-01, after v0 was submitted): study 95's two **2-D** variants, which v0 could not run
(production's route needs a proposal in all seven coordinates; A67, "How each samples the parameter space"). A 2-D head
gives (x, u) only, so each flow arm is the hybrid's construction with the flow in place of the grid: a tenth the box's
uniform, nine tenths the flow's (x, u) (``guided_flow.FlowPair``, its density at any point by the reverse ODE) times the
other five coordinates from study 62's kernels mixed half with their box (``--kernel-head``):

  two-d      study 95's 2-D variant: its unguided, guided and mixed flows at 4 096 and 16 384 draws, 128 steps.
  pop-two-d  the population-conditioned 2-D variant given the pilot population: its unguided flow (the guidance learnt).

  130 tasks a stage, one A100 80 GB, 1 CPU, 16 GB; 1 hour (two-d), 30 minutes (pop-two-d). Measured on the laptop
  (gold star 108, 256 draws, 32 steps): 13, 18 and 20 s for the unguided, guided and mixed arms, 12 s for pop-two-d's;
  scaled to 20 480 draws at 128 steps and an A100's 25 times, about 10 minutes a star for two-d and 3 for pop-two-d:
  about 28 A100-hours, worst case 195 (the limits); at most 16 at once, about 2 hours. On ceph: 260 star files of ~1 MB.
  Read with v0's arms, the same reading.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/99_gold_flows.py --machine rusty
    gaia-seismo-jobs submit gold-flows-v1 --context --resources      # v0 was submitted from 511372d
"""
from __future__ import annotations

NAME = "gold-flows-v1"                   # v0 (the 7-D networks) submitted from 511372d; v1 the 2-D ones (docstring)
TWO_D = "network-variants-v1/two-d/model_00.eqx"
POP_TWO_D = "network-variants-v1/pop-two-d/model_00.eqx"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"              # study 62's, production's
VARIANT = "network-variants-v1/seven-d/model_00.eqx"               # study 95 v1's seven-parameter variant
N_STARS = 130
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(["8"] * 10 + ["10"] * 5),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}          # study 89's
FLOWS = {**SELECTION, "head_draws": 512, "head_steps": 128, "flow_steps": 128, "flow_draws": "4096,16384",
         "flow_forms": "none,tmpd,mix"}
POP_VARIANT = "network-variants-v1/pop-seven-d/model_00.eqx"       # its population-conditioned 7-D variant


def gpu(time: str) -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
            "time": time, "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    pair = {**FLOWS, "kernel_head": HEAD, "is_draws": ""}
    return Run(NAME, (Stage("two-d", "production-is", {**pair, "head": TWO_D}, count=N_STARS,
                            resources=gpu("01:00:00")),
                      Stage("pop-two-d", "production-is", {**pair, "head": POP_TWO_D, "flow_forms": "none"},
                            count=N_STARS, resources=gpu("00:30:00"))),
               description="Study 99 v1: study 95's 2-D networks' flows (unguided, guided, mixed; the conditioned one "
                           "unguided) as proposals in (x, u) with study 62's kernels in the rest, on the 130 gold stars")


def run_v0():
    """v0's run as submitted (from 511372d): the 7-D networks."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run("gold-flows-v0", (Stage("production", "production-is", {**FLOWS, "head": HEAD, "is_draws": ""}, count=N_STARS,
                            resources=gpu("01:00:00")),
                      Stage("seven-d", "production-is", {**FLOWS, "head": VARIANT, "is_draws": "16384"},
                            count=N_STARS, resources=gpu("01:00:00")),
                      Stage("pop-seven-d", "production-is", {**FLOWS, "head": POP_VARIANT, "is_draws": "16384",
                                                              "flow_forms": "none"},
                            count=N_STARS, resources=gpu("00:30:00"))),
               description="Study 99: the flows at 128 steps, their defensive mixture, and study 95's seven-parameter "
                           "network, on the 130 gold stars")
