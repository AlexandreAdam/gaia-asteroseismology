"""
M10.4i: the held-out sets of the amortized pipeline under the calibrated instrument, on the cluster's CPU nodes (lab
notebook A27).

v0 (``m10_heldout_v0.py``) drew its stars with the default preset: the full drift in the data, the bad epochs' rows
kept, every star with the same band ratios. The training stream now draws with the ``calibrated`` preset, the instrument
applied to the input as on real data (A27): the drift subtracted with a residual of rms 10⁻⁴ left, the rows of the shared
bad epochs removed, each star's band ratios about the law in T_eff with a 15 % scatter; blends, outliers and unusable
rows kept. Validation must be drawn the same way. v1 redraws the one-mode sets (E4's), and keeps each draw's instrument.
v2 is v1 drawn again from the current code: v1 was planned on 2026-11-16, before the soft prior (64fd1eb), and is not
known to have run with it. The stars come from the training prior as it stands since 2026-11-17 (A28, A30: super-Gaussian shoulders, the amplitude's
cut at 0.5, Δν in orders); every star is stored, those outside T1's domain too: the domain is a selection on the data,
applied when a set is evaluated (``amortized.domain.select``), so the same sets serve the later goals.

  library               the DR4 epochs at 10⁵ sky positions (``simulation.epoch_library``), the same split as v0
                        (seed 2026): validation and test each one lune of ecliptic longitude, 36° wide
  validation-one-mode   10⁵ stars from the validation lune, on the slice s = 0, 10 shards
  test-one-mode         10⁵ stars from the test lune, s = 0, 10 shards

Each set task writes, per shard, the clean-layout ``lightcurves.h5``, ``params.h5`` (θ with the star's own band ratios,
and its context) and ``instrument.h5`` (the residual drift on its grid, the bad epochs, the preset's instrument
settings: what the exact likelihood needs). On ceph: 61 files, about 1 GB with the library (170 MB). Nothing comes back
by ``fetch``. The whole template's sets (E5) are drawn later.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/m10_heldout_v2.py --machine <profile>
    gaia-seismo-jobs submit m10-heldout-v2 --context --resources
    gaia-seismo-jobs status m10-heldout-v2

``run(local=True)`` is the same graph with a 200-position library and 2 shards of 5 stars, for tests on the laptop.
"""
from gaia_asteroseismology.tasks import Run, Stage

NAME = "m10-heldout-v2"
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026

# As v0: the library ~2 ms a position (10⁵ in ~4 min); a set's task ~0.5 ms a star to draw, plus writing.
LIBRARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
SET = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    lib, cpu = ({}, {}) if local else (LIBRARY, SET)
    n_positions, count, n_stars = (200, 2, 5) if local else (N_POSITIONS, N_SHARDS, N_PER_SHARD)
    stages = [Stage("library", "epoch-library", {"n_positions": n_positions, "seed": SEED}, resources=lib)]
    for k, split in enumerate(("validation", "test")):
        stages.append(Stage(f"{split}-one-mode", "training-set",
                            {"n_stars": n_stars, "seed": SEED + 101 + k, "split": split, "library_stage": "library",
                             "preset": "calibrated", "one_mode": True, "prior": "t1-v1"},
                            count=count, resources=cpu, depends_on=("library",)))
    return Run(NAME, tuple(stages), description="M10.4i: the one-mode held-out sets under the calibrated instrument")


def figures(summary_dir):
    """Nothing comes back: the training reads the held-out sets on the cluster."""
    print("m10-heldout-v2 writes the epoch library and the one-mode held-out sets on the cluster; nothing to draw.")
