"""
M10.3 v0: the epoch library and the first held-out sets of the amortized pipeline, on the cluster's CPU nodes.

Training draws its stars while it runs and stores none (``amortized.loader``; lab notebook A18). What is stored is
drawn here, once:

  library               the DR4 epochs at 10⁵ sky positions (``simulation.epoch_library``): validation and test are
                        each one contiguous lune of ecliptic longitude, 36° wide, pole to pole, facing each other;
                        training draws from the other 80 % of the sky
  validation-one-mode   10⁵ stars from the validation lune, on the slice s = 0 (experiment 1 of A18)
  test-one-mode         10⁵ stars from the test lune, s = 0
  validation-template   10⁵ stars from the validation lune, over the whole template (experiment 2)
  test-template         10⁵ stars from the test lune, over the whole template

Every star's context (G, L, T_eff, noise, the default preset's blends, drift, outliers and unusable rows) comes from the
self-challenge's generative model and its signal from the nested template's broad training prior, through the training
stream's own code, from random streams the training stream never uses. Validation serves training (stopping, model
choice); the test sets only the final evaluation. Each set task writes a clean-layout ``lightcurves.h5`` and a
``params.h5`` per shard: 81 files, about 2 GB with the library (170 MB). Nothing comes back by ``fetch``.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/m10_heldout_v0.py --machine <profile>
    gaia-seismo-jobs submit m10-heldout-v0 --context --resources
    gaia-seismo-jobs status m10-heldout-v0

``run(local=True)`` is the same graph with a 200-position library and 2 shards of 5 stars, for tests on the laptop.
"""
from gaia_asteroseismology.tasks import Run, Stage

NAME = "m10-heldout-v0"
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026

# The library: ~2 ms a position (measured), 10⁵ positions in ~4 min. A set's task: ~0.5 ms a star to draw (measured),
# 10⁴ stars in seconds, plus writing.
LIBRARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
SET = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    lib, cpu = ({}, {}) if local else (LIBRARY, SET)
    n_positions, count, n_stars = (200, 2, 5) if local else (N_POSITIONS, N_SHARDS, N_PER_SHARD)
    stages = [Stage("library", "epoch-library", {"n_positions": n_positions, "seed": SEED}, resources=lib)]
    for k, (split, one_mode) in enumerate([("validation", True), ("test", True), ("validation", False),
                                           ("test", False)]):
        stages.append(Stage(f"{split}-{'one-mode' if one_mode else 'template'}", "training-set",
                            {"n_stars": n_stars, "seed": SEED + 1 + k, "split": split, "library_stage": "library",
                             "preset": "default", "one_mode": one_mode, "prior": "t1-v1"},
                            count=count, resources=cpu, depends_on=("library",)))
    return Run(NAME, tuple(stages), description="M10.3 v0: the epoch library and the held-out sets (validation, test)")


def figures(summary_dir):
    """Nothing comes back: the training reads the held-out sets on the cluster."""
    print("m10-heldout-v0 writes the epoch library and the held-out sets on the cluster; there is no summary to draw.")
