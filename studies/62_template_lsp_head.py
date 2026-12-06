"""
Study 62: the posterior head over T1's one model, the nested template plus a long secondary period, on the G band alone:
the proposal of T1.15's importance-sampling arms for the DR4 run (T1.13, T1.15 (c); lab notebook A44, A45).

Study 58's head (``template-head-v0``) was designed before T1.13's one-model decision (2026-11-24): its training stars
have no LSP, so on an LSP star it would read the LSP's power as a low ν_max (the trap study 56 showed for the grid), and
it infers no LSP parameter. It also reads G, BP and RP, while the likelihood it proposes for uses G only: a proposal
narrower than its target, whose weights are heavy-tailed (your call, 2026-11-24: G only until the whole chain moves to
three bands). This run trains the head T1 needs:

* every training star carries an LSP drawn from its prior (``TemplatePrior(lsp=True)``: e^{−|φ|⁴} with cores σ_L
  10⁻⁴–0.5, P_L 300–2000 d, Q_L 1–30, σ_L reaching far below the noise so that a star without an LSP is the corner of
  small σ_L), seen at the template's band ratios;
* the stars have G rows only (the simulator's ``bands=(0,)``), and the head infers (A, ν_c, Γ, s, c, σ_L, ν_L, Q_L)
  (``parameters.TEMPLATE_G_LSP``), no band ratios;
* otherwise study 58's configuration: T1's domain, E4's architecture, 4 × 10⁶ steps, checkpoints every 10⁵, post-hoc
  snapshots every 2.5 × 10⁴.

Stages:
  library     one task (``epoch-library``): the epoch library (the same seed and size as m10-heldout-v2 and study 58:
              the same train, validation and test lunes). 1 CPU, 8 GB, 30 min. Writes library/ (~100 MB).
  validation  10 tasks (``training-set --lsp --g-only``): 10⁴ stars each from the validation lune, the template with its
              LSP, G only, the calibrated preset (the held-out loss). 1 CPU, 8 GB, 15 min. Writes
              validation-lsp/shard_<i> (~40 MB each: a third of the rows).
  train       one task (``train-posterior --template --lsp --g-only``): 4 × 10⁶ steps; 1 A100, 13 CPUs (12 loader
              workers), 24 GB, 48 h; it stops itself at 47 h with a checkpoint and ends successfully (``--partial-ok``).
              Writes train/model_00/ (40 checkpoints and 320 snapshots of ~23 MB: ~8 GB, 360 files).
  train-more  one task, after train: the same training resumed from train's checkpoint to 4 × 10⁶ steps, the same
              resources; writes train/model_00.eqx at the end. Two 47 h jobs give 94 h for the ~72 expected (G only
              shortens the rows to a third, so likely less); were it still short, a ``resubmit`` continues it.

As study 58's, the head need not wait for the end: ``export-head`` takes any checkpoint (the learning rate is constant
after the warm-up, every checkpoint the running average), so the arms and the rehearsal can run on the 10⁶-step head.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/62_template_lsp_head.py --machine rusty
    gaia-seismo-jobs submit template-head-lsp-gband-v0 --context --resources      (both training jobs, chained)
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "template-head-lsp-gband-v0"
STEPS, CHECKPOINT_EVERY = 4_000_000, 100_000
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # as m10-heldout-v2 and study 58
SNAPSHOT_EVERY = 25_000
MODEL = {"prior": "t1-v1", "template": True, "lsp": True, "g_only": True}
TRAIN = {**MODEL, "library_stage": "library", "validation_stage": "validation-lsp", "steps": STEPS,
         "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1-box", "max_minutes": 2820.0}
TINY_TRAIN = {**MODEL, "library_stage": "library", "validation_stage": "validation-lsp", "steps": 8,
              "checkpoint_every": 4, "batch": 4, "n_workers": 0, "head_width": 16, "head_blocks": 1,
              "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "warmup": 2, "domain": "t1-box",
              "validation_batches": 1}
LIBRARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
SET = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "48:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(local: bool = False) -> Run:
    res = (lambda r: {}) if local else (lambda r: r)
    n_positions, count, n_stars = (200, 1, 8) if local else (N_POSITIONS, N_SHARDS, N_PER_SHARD)
    stages = (
        Stage("library", "epoch-library", {"n_positions": n_positions, "seed": SEED}, resources=res(LIBRARY)),
        Stage("validation-lsp", "training-set",
              {"n_stars": n_stars, "seed": SEED + 101, "split": "validation", "library_stage": "library",
               "preset": "calibrated", "lsp": True, "g_only": True, "prior": "t1-v1"},
              count=count, resources=res(SET), depends_on=("library",)),
        Stage("train", "train-posterior", {**(TINY_TRAIN if local else TRAIN), "partial_ok": True},
              resources=res(TRAIN_GPU), depends_on=("library", "validation-lsp")),
        Stage("train-more", "train-posterior", {**(TINY_TRAIN if local else TRAIN), "model_stage": "train"},
              resources=res(TRAIN_GPU), depends_on=("train",)),
    )
    return Run(NAME, stages, description="Study 62: the posterior head over the template plus an LSP, G only")


def figures(summary_dir, write_numbers: bool = False):
    """Nothing is fetched: the head is judged where it is used (the arms, the rehearsal)."""
    print("template-head-lsp-gband-v0 trains the head on the cluster; the arms and the rehearsal measure it.")
