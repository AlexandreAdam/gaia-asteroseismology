"""
E4 smoke run: does the training stream keep a GPU busy, and how many CPUs does it need? (M10.4f; lab notebook A26.)

The posterior model trains on stars drawn while it runs: loader workers (one CPU each) simulate light curves from the
epoch library of ``m10-heldout-v0`` while the GPU takes steps. The one job of the project that genuinely needs several
CPUs per GPU; this run sizes it by measurement. Three short trainings of the real model (encoder width 128, depth 4;
score head width 512, cosine SDE, first order; batches of 256 stars; the default training configuration), identical
but for the number of loader workers W:

  w2, w4, w8   one task each (``train-posterior``): 3000 steps (or 45 minutes), W = 2, 4, 8 workers, W + 1 CPUs.
               Each records the time the step waits for a batch (its share of the training time), the stars a second
               consumed, the seconds a step, and the validation loss at 1000, 2000 and 3000 steps on 8 batches of the
               validation lune. No post-hoc snapshots. Checkpoints in model_00/ (about 15 MB each).
  summary      the three results and validation histories in summary.json (``train-summary``): what is fetched.

The answer: the smallest W whose waiting share is a few percent; E4's training asks for W + 1 CPUs.

Usage (Alexandre submits; needs m10-heldout-v0's library on ceph):

    gaia-seismo-jobs plan studies/e4_loader_smoke.py --machine <profile>
    gaia-seismo-jobs submit e4-loader-smoke --context --resources
    gaia-seismo-jobs fetch e4-loader-smoke
    gaia-seismo-jobs figures studies/e4_loader_smoke.py

``run(local=True)``: a tiny model, 12 steps, no workers, reading a local held-out run (tests).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e4-loader-smoke"
WORKERS = (2, 4, 8)
STEPS = 3000
MODEL = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "steps": STEPS, "batch": 256, "sde": "cosine", "parameterization": "score",
         "checkpoint_every": 1000, "max_minutes": 45.0, "validation_batches": 8, "no_posthoc": True}
TINY = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "steps": 12, "batch": 4, "head_width": 16, "head_blocks": 1,
        "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "checkpoint_every": 6,
        "validation_batches": 1, "warmup": 2, "no_posthoc": True}


def gpu(workers: int) -> dict:
    # One CPU for the training loop and one per loader worker; each worker holds the library (~0.2 GB) and its pool.
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": workers + 1,
            "mem": "16G", "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(local: bool = False) -> Run:
    stages = []
    for w in WORKERS:
        options = {**TINY, "n_workers": 0} if local else {**MODEL, "n_workers": w}
        stages.append(Stage(f"w{w}", "train-posterior", options, resources={} if local else gpu(w)))
    names = ",".join(s.name for s in stages)
    stages.append(Stage("summary", "train-summary", {"stages": names},
                        resources={} if local else {"cpus_per_task": 1, "mem": "2G", "time": "00:10:00"},
                        depends_on=tuple(s.name for s in stages)))
    return Run(NAME, tuple(stages), description="E4 smoke run: the training stream's loader workers against one A100")


def figures(summary_dir, write_numbers: bool = True):
    """The table: workers, steps, seconds a step, the waiting share, stars a second; and the recommendation."""
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    print(f"{'stage':6s} {'steps':>6s} {'s/step':>8s} {'waiting':>8s} {'stars/s':>8s}  validation loss")
    ok = []
    for r in rows:
        res = r["result"] or {}
        if not res:
            print(f"{r['stage']:6s} (no result: not finished, or out of time)")
            continue
        per_step = res["seconds"] / max(res["step"], 1)
        val = ", ".join(f"{v['validation_loss']:.3f}" for v in r["validation"] if v["validation_loss"] is not None)
        print(f"{r['stage']:6s} {res['step']:6d} {per_step:8.3f} {100 * res['wait_share']:7.1f}% "
              f"{res['stars_per_second']:8.0f}  {val}")
        ok.append((int(r["stage"][1:]), res["wait_share"]))
    good = sorted(w for w, share in ok if share < 0.05)
    print(f"smallest worker count waiting under 5%: {good[0] if good else 'none of these'}")
    num = sizing(rows)
    for k, v in num.items():
        print(f"{k:22s} {v}")
    support = study_support()
    if write_numbers and support is not None:
        support.replace_numbers("lsm", num)
    return rows


def sizing(rows) -> dict:
    """What the GPU asks and a worker gives. The step's own time is the measured time less the waiting; a worker's rate
    is read where the loader limits (the GPU waits most), stars a second over workers; the GPU's demand is stars a step
    over the step's own time. Workers needed for no waiting: demand over a worker's rate."""
    done = {int(r["stage"][1:]): r["result"] for r in rows if r["result"]}
    num = {}
    words = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 12: "Twelve", 16: "Sixteen"}    # macro names: no digits
    for w, res in sorted(done.items()):
        per_step = res["seconds"] / res["step"]
        name = words.get(w, f"W{chr(ord('A') + w)}")
        num[f"lsmStep{name}"] = f"{per_step:.3f}"
        num[f"lsmWait{name}"] = f"{100 * res['wait_share']:.0f}"
        num[f"lsmStars{name}"] = f"{res['stars_per_second']:.0f}"
        num[f"lsmVal{name}"] = f"{res['validation_loss']:.3f}"
    w_max = max(done)
    best = done[w_max]
    gpu_step = best["seconds"] / best["step"] * (1 - best["wait_share"])
    demand = best["stars_per_second"] * best["seconds"] / best["step"] / gpu_step
    loader_bound = [w for w in done if done[w]["wait_share"] > 0.3]
    rate = np.mean([done[w]["stars_per_second"] / w for w in loader_bound]) if loader_bound else np.nan
    num.update({"lsmGpuStep": f"{gpu_step:.3f}", "lsmDemand": f"{demand:.0f}", "lsmWorkerRate": f"{rate:.0f}",
                "lsmWorkersNeeded": f"{demand / rate:.1f}",
                "lsmTrainingHours": f"{2e5 * gpu_step / 3600:.1f}"})
    return num


def study_support():
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    except ImportError:
        return None
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support
