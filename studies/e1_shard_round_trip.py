"""
E1: study 17's 40 stars through the jobs layer as GPU shards: does a sharded cluster run give study 17's answers?

Not a study of the model (no lab-notebook chapter of its own; its numbers go into the profiling chapter, M5d.4):
the round trip of design/M5d_compute.md, experiment E1, after E0 passed (2026-11-13). The run:

  set       study 17's self-challenge set: 40 stars drawn from the inference's own model
            (``matching_inference``, seed 1700), on a CPU
  shards    the pipeline on the set in 4 array tasks of 10 stars, each batched in one compiled call on one A100,
            with study 17's default cells (about 12 300 one-mode and 35 000 solar-like per star); each records
            its seconds, its compile seconds and the GPU's memory peak
  merge     the 4 shards into the set's estimates and likelihood files (CPU)
  summary   estimates, truth and summary.json (stars per status, seconds per star, and per shard: seconds,
            compile seconds, memory): what comes back

What it settles: the array tasks, provenance and merge on the cluster (M5d.2), the batched step at study 17's
grid on a GPU, and the first GPU seconds per star at that grid (untuned; E2 tunes). ``figures`` compares the
merged estimates with study 17's own (``data/pipeline_run/out/estimates.h5``, if present on this machine): the same
stars, the same classes, and the largest differences of the class evidences and of νmax.

Usage (on rusty with a local profile, or on the laptop with a remote one; Alexandre submits):

    gaia-seismo-jobs plan studies/e1_shard_round_trip.py --machine <profile>
    gaia-seismo-jobs show e1-shard-round-trip
    gaia-seismo-jobs submit e1-shard-round-trip --context --resources
    gaia-seismo-jobs status e1-shard-round-trip [--logs]
    gaia-seismo-jobs fetch e1-shard-round-trip
    gaia-seismo-jobs figures studies/e1_shard_round_trip.py

``run(local=True)`` is the same graph on CPUs with 4 stars and a tiny grid, for tests on the laptop.
"""
import json
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e1-shard-round-trip"
STUDY_17 = Path(__file__).resolve().parents[1] / "data" / "pipeline_run" / "out" / "estimates.h5"

# One A100 per shard on rusty's gpu partition (test jobs; H200s after profiling). 10 stars at study 17's grid:
# E0 ran 16 s per star at about a third of these cells, so a shard should take minutes; 30 min is the cap.
GPU = {"partition": "gpu", "constraint": "a100", "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G",
       "time": "00:30:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
CPU = {"cpus_per_task": 4, "mem": "16G", "time": "00:15:00"}

N_STARS, SEED, N_SHARDS = 40, 1700, 4          # study 17's set (N_STARS, SEED of studies/17_pipeline_run.py)
TINY_GRID = {"solar_width": 2.0, "solar_ln_step": 0.08, "solar_n_linewidth": 2, "solar_n_dnu_factor": 3,
             "solar_tail_step": 0.3, "mode_ln_step": 1.2, "mode_oversample": 0.25}


def run(local: bool = False) -> Run:
    gpu, cpu = ({}, {}) if local else (GPU, CPU)
    grid = TINY_GRID if local else {}             # study 17's default cells on the cluster
    n_stars, n_shards = (4, 2) if local else (N_STARS, N_SHARDS)
    return Run(NAME, (
        Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": SEED},
              resources=cpu),
        Stage("shards", "pipeline-shard", {"lightcurves_stage": "set", "batch": n_stars // n_shards, **grid},
              count=n_shards, resources=gpu, depends_on=("set",)),
        Stage("merge", "pipeline-merge", {"shards_stage": "shards", "n_shards": n_shards}, resources=cpu,
              depends_on=("shards",)),
        Stage("summary", "pipeline-summary", {"merge_stage": "merge", "set_stage": "set",
                                              "shards_stage": "shards"},
              resources=cpu, depends_on=("merge", "set")),
    ), description="E1: study 17's set as 4 GPU shards + merge, against study 17's estimates")


def read_estimates(path) -> dict:
    from gaia_asteroseismology.observations.hdf5_files import read_estimates as read
    return read(path)["estimates"]


def figures(summary_dir):
    """No figure: print what E1 settles, and the comparison with study 17 when its estimates are here."""
    summary = json.loads((summary_dir / "summary.json").read_text())
    print(f"code {summary['code_id']}: {summary['n_stars']} stars, status {summary['status']}, "
          f"seconds per star {summary['seconds_per_star']}, cells {summary['cells_per_class']}")
    for s in summary.get("shards", []):
        peak = s.get("device_peak_bytes")
        print(f"  shard {s['index']} on {s['host']}: {s['n_stars']} stars in {s['seconds']:.0f} s "
              f"({s['compile_seconds']:.0f} s compiling), GPU peak "
              f"{'n/a' if peak is None else f'{peak / 2**30:.1f} GiB'}")
    if not STUDY_17.exists():
        print(f"(no {STUDY_17}: run study 17 here to compare)")
        return
    ours, ref = read_estimates(summary_dir / "estimates.h5"), read_estimates(STUDY_17)
    same = np.array_equal(np.asarray(ours["source_id"]), np.asarray(ref["source_id"]))
    print(f"against study 17: same stars {same}")
    if not same:
        return
    classes = ("constant", "mode", "solar_like")
    best = lambda t: np.argmax(np.stack([np.asarray(t[f"p_{k}"]) for k in classes]), axis=0)
    print(f"  same class for {int(np.sum(best(ours) == best(ref)))}/{len(best(ref))} stars")
    for k in classes:
        d = np.abs(np.asarray(ours[f"log_z_{k}"]) - np.asarray(ref[f"log_z_{k}"]))
        print(f"  max |Δ log Z_{k}| = {np.nanmax(d):.2e} nats")
    nu = np.log10(np.asarray(ours["numax"]) / np.asarray(ref["numax"]))
    print(f"  max |Δ log10 νmax| = {np.nanmax(np.abs(nu)):.2e} dex (where both have one)")
