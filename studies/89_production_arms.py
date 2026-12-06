"""
Study 89: production's routes on every gold star without an LSP, and the control (design
T1_production_rehearsal_and_dr4_first_look.md §1c jobs 1, 2 and 5; lab notebook A54, "v3").

The gold sample's 130 stars without an LSP (gold-v2's selection: 15 cells of G epochs × S/N; references in gold-v2 and
study 85's gold-v3-no-lsp), every route run on every star so that the routing (S1 where its k̂ is low, T elsewhere)
can be scored afterwards, as the v0 arms were (A53):

  production  130 tasks (``production-is``, study 62's head ``template-head-lsp-gband-v0/train/model_00.eqx``):
              NPE-IS, the head's unguided draws as importance-sampling kernels at 1 024, 4 096 and 16 384 draws (the
              largest arm's draws kept: any population model later); the flow with its exact density, unguided
              (``flow<K>``) and Tweedie-guided (S1, ``tmpd<K>``, A53), at 4 096 and 16 384 draws; and the corrector
              T (A53: 1 024 particles from 1 024 Tweedie-guided seeds, both defensive shares). S1 and T are guided by
              the pilot population at the truth (population-specific: rerun per population model). NPE-IS against S1
              is guiding against not (design §1c). One A100 80 GB, 1 CPU, 16 GB, 60 min.
  control     130 tasks (``grid-refine``, no grid, study 59's head ``method-arms-v0/head/model.eqx``: the template
              without the LSP, G, BP and RP): NPE-IS at 1 024, 4 096 and 16 384 draws, the likelihood without the LSP.
              What production gains from the one model on stars that have none. One A100 80 GB, 1 CPU, 16 GB, 30 min.

Worst case 195 A100-hours (130 × 60 min + 130 × 30 min, the limits); expected ≈ 10–20 (study 87's pilot measures the
time a star first), at most 16 tasks at once. On ceph: 260 star files, ≈ 1 GB (the kept draws, 16 384 × 7 a star).

Submit after study 87's pilot is read (its times set the limits) and once study 85 has finished (the references, for
the scoring; the arms themselves do not need them). Read with study 88:

    python studies/88_gold_v3_scoring.py --score production-arms-v0/production:is4096 production-arms-v0/control:is4096

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/89_production_arms.py --machine rusty
    gaia-seismo-jobs submit production-arms-v0 --context --resources
"""
from __future__ import annotations

NAME = "production-arms-v0"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"
CONTROL_HEAD = "method-arms-v0/head/model.eqx"
V2_COUNTS = ",".join(["8"] * 10 + ["10"] * 5)
N_STARS = 130
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": V2_COUNTS, "epoch_strata": "0,55,95,1e9",
             "n_draw": 6000, "seed": 55}
PRODUCTION = {**SELECTION, "head": HEAD, "head_draws": 512, "is_draws": "1024,4096,16384", "flow_draws": "4096,16384",
              "flow_forms": "none,tmpd", "temper_particles": 1024, "temper_seed": 1024}
CONTROL = {**SELECTION, "head": CONTROL_HEAD, "arms": "", "no_reference": True, "head_draws": 512,
           "is_draws": "1024,4096,16384"}


def gpu(minutes: int) -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
            "time": f"{minutes // 60:02d}:{minutes % 60:02d}:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("production", "production-is", PRODUCTION, count=N_STARS, resources=gpu(60)),
                      Stage("control", "grid-refine", CONTROL, count=N_STARS, resources=gpu(30))),
               description="Study 89: NPE-IS, S1 (guided), T on every gold star without an LSP, and the control")
