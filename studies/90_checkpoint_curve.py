"""
Study 90: NPE-IS and S1 along the head's training, the checkpoint curves (design
T1_production_rehearsal_and_dr4_first_look.md §1c; PLAN T1.15 (c′.4), decided 2026-11-25 for study 59's head, carried to production's).

Does production's head still improve at 4 × 10⁶ steps? Study 62's training (``template-head-lsp-gband-v0``) saved a
checkpoint every 10⁵ steps in ``train/model_00/``; only the final weights are a portable file. Five checkpoints are
exported, and both estimators run with each on a stratified subset of the gold stars without an LSP, the first two
stars of each of gold-v2's 15 cells (30 stars): NPE-IS (unguided) and S1 (Tweedie-guided, A53), each a curve along
training, guiding against not (your decision, 2026-11-25: "unguided and guided, each a curve"). Study 89 runs the
final head on every star.

  export-<s>   5 tasks (``export-head``, one per step s = 5 × 10⁵, 10⁶, 2 × 10⁶, 3 × 10⁶, 4 × 10⁶): the checkpoint as
               ``model.eqx`` (~23 MB). genx, 1 CPU, 8 GB, 15 min.
  arms-<s>     5 stages × 30 tasks (``production-is``, that checkpoint's head): NPE-IS at 1 024, 4 096 and 16 384
               draws, S1 (``tmpd<K>``) at 1 024 and 4 096; no T. Each after its export. One A100 80 GB, 1 CPU, 16 GB,
               30 min.

Worst case 75 A100-hours (150 × 30 min) and 1.25 CPU-hours; expected ≈ 5–10 (study 87's pilot measures a star first).
On ceph: 5 heads (~120 MB) and 150 star files (≈ 0.6 GB, the kept draws). Read with study 88 (``CURVES``).

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/90_checkpoint_curve.py --machine rusty
    gaia-seismo-jobs submit checkpoint-curve-v0 --context --resources
"""
from __future__ import annotations

NAME = "checkpoint-curve-v0"
TRAINING = "template-head-lsp-gband-v0/train/model_00"
STEPS = (500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000)
V2_COUNTS = (8,) * 10 + (10,) * 5
SUBSET = tuple(sum(V2_COUNTS[:k]) + j for k in range(15) for j in range(2))       # the first two stars of each cell
SELECTION = {"strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(str(c) for c in V2_COUNTS),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "00:30:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    stages = []
    for s in STEPS:
        stages.append(Stage(f"export-{s}", "export-head", {"model_dir": TRAINING, "step": s}, resources=GENX))
        stages.append(Stage(f"arms-{s}", "production-is",
                            {**SELECTION, "head": f"{NAME}/export-{s}/model.eqx", "indices": ",".join(map(str, SUBSET)),
                             "head_draws": 512, "is_draws": "1024,4096,16384", "flow_draws": "1024,4096",
                             "flow_forms": "tmpd"},
                            count=len(SUBSET), resources=GPU, depends_on=(f"export-{s}",)))
    return Run(NAME, tuple(stages),
               description="Study 90: NPE-IS and S1 at five checkpoints of production's head, 30 gold stars")
