"""
Study 58: a posterior head over the whole nested template, the proposal of T1.15's importance-sampling and hybrid arms
(T1.15 (c); lab notebook A44, A32).

Study 55 showed that the grid's deterministic error cannot be bounded by averaging (A44, "The grid's arms against the
budget"): the arms to compare next are random by construction, importance sampling of each star's term with the
network's posterior as proposal, and a hybrid whose proposal is a small grid placed where the network points. They
integrate the grid's own likelihood over (ν_c, Δν, Q, s) (``CellEvaluator.likelihoods``, the amplitude by Laplace), so
the proposal must cover all four. The one head trained so far (study 39) is the one-mode slice (A, ν_c, Γ and the band
ratios, s = 0): it proposes neither Δν nor the template's shape. This run trains the head over the whole template
(``train-posterior --template``: A, ν_c, Γ, s, c and the two band ratios), E4's configuration otherwise, on T1's domain
(decided 2026-11-23: train the template head first, rather than a broad proposal in Δν and s).

  library     one task (``epoch-library``): m10-heldout-v2's library regenerated (same seed and size: the same train,
              validation and test lunes). 1 CPU, 8 GB, 30 min. Writes library/ (~100 MB).
  validation  10 tasks (``training-set``): 10⁴ stars each from the validation lune over the whole template, the calibrated
              preset (the held-out loss). 1 CPU, 8 GB, 15 min. Writes validation-template/shard_<i> (~100 MB each).
  train       one task (``train-posterior --template``): 4 × 10⁶ steps (your call, 2026-11-24: study 39's head still
              improved at 2 × 10⁶; 0.065 s a step for the one-mode head there: ~72 h, the template's seven parameters
              cost the head little, the encoder dominates), checkpoints every 10⁵ steps, post-hoc averages tracked;
              1 A100, 13 CPUs (12 loader workers), 24 GB, 48 h: it stops itself at 47 h with a checkpoint and ends
              successfully (``--partial-ok``). Post-hoc snapshots of the two tracked
              widths (0.05, 0.10) every 2.5 × 10⁴ steps, 2.5 % of 10⁶, so that the averaging width can be swept at the
              10⁶-step export as study 39 swept it at its end (A32). Writes train/model_00/ (40 checkpoints and 320
              snapshots of ~23 MB: ~8 GB, 360 files).
  train-more  one task, after train: the same training resumed from train's checkpoint in train/model_00/ (``--model-stage
              train``) to 4 × 10⁶ steps, the same resources; writes train/model_00.eqx at the end. Two 47 h jobs give
              94 h for the ~72 needed; were it still short, this stage fails as before and a ``resubmit`` continues it.

The arms need not wait for the end: the learning rate is constant after the warm-up and every checkpoint is the
running average, so study 59 exports the checkpoint at 10⁶ steps (``export-head``) and runs on it while the training
goes on; a later version reruns the arms on the final head, to show what the longer training buys.

No probe during training: study 39's probe stars and chains are the one-mode slice's. The head is judged where it is
used, by the importance weights' efficiency and k̂ on study 55's stars (the arms' study).

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/58_template_head.py --machine rusty
    gaia-seismo-jobs submit template-head-v0 --context --resources      (both training jobs, chained)
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "template-head-v0"
STEPS, CHECKPOINT_EVERY = 4_000_000, 100_000
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # as m10-heldout-v2
SNAPSHOT_EVERY = 25_000         # 2.5 % of 10⁶: the averaging width can be swept at study 59's export (as study 39's)
TRAIN = {"prior": "t1-v1", "template": True, "library_stage": "library", "validation_stage": "validation-template", "steps": STEPS,
         "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1-box", "max_minutes": 2820.0}
TINY_TRAIN = {"prior": "t1-v1", "template": True, "library_stage": "library", "validation_stage": "validation-template", "steps": 8,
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
        Stage("validation-template", "training-set",
              {"n_stars": n_stars, "seed": SEED + 101, "split": "validation", "library_stage": "library",
               "preset": "calibrated", "one_mode": False, "prior": "t1-v1"},
              count=count, resources=res(SET), depends_on=("library",)),
        Stage("train", "train-posterior", {**(TINY_TRAIN if local else TRAIN), "partial_ok": True},
              resources=res(TRAIN_GPU), depends_on=("library", "validation-template")),
        Stage("train-more", "train-posterior", {**(TINY_TRAIN if local else TRAIN), "model_stage": "train"},
              resources=res(TRAIN_GPU), depends_on=("train",)),
    )
    return Run(NAME, stages, description="Study 58: the posterior head over the whole template, the arms' proposal")


def figures(summary_dir, write_numbers: bool = False):
    """Nothing is fetched: the arms' study reads the head on the cluster and judges it there."""
    print("template-head-v0 trains the head on the cluster; the arms' study measures it.")
