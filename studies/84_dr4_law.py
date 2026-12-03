"""
Study 84: the law from DR4's pilot. The rehearsal v1's last stages, run on the first look's merged pilot (study 83's
bright grid run, ``dr4-bright-grid-v0/merge``, decided 2026-12-02: S/N ≥ 3, the grid; a check, not the result: a
stratified bright pilot is not a population sample) with the campaign's thermometer's measurements: the population fit, its arms, the S/N split by G bins and
the held-out predictive check (lab notebook A49, "The rehearsal v1"; the DR4 runbook §4, D2 to D4; the DR4 result book).

What changes from the rehearsal: real data have no truth. The held-out stars are a fixed tenth chosen by a hash of their
source_id (``population-fit --hold-out-share``, ``rehearsal.held_out_by_id``), the same for the fit and the check, spread
over the sky; the check keeps those inside T1's (ℓ̂, τ̂) domain, as the fit's are; there are no pulls and no truth
fit. The fit's iteration limit is raised to 10 000 (the rehearsal's pilot r2 stopped at 3 000 unconverged).

  fit          ``population-fit --domain t1 --hold-out-share 0.1``: the law from the stage's draws.
  fit-nosel    the same without the selection term (an arm: what ignoring the cut costs).
  fit-contam   the same with the contamination component (``baseline+contamination``).
  fit-g<k>     the fit on the k-th of 4 equal-count bins in G, brightest first (the S/N split, A49; the runbook's
               "law by G bins": start from the bright bins, add a fainter one where it agrees).
  predictive   ``population-predictive``: each held-out star's (log νmax, log Δν) predicted from its (ℓ̂, τ̂, φ̂)
               by the fitted law, scored against its own likelihood (the log score; no truth, so no PIT).
  pred-contam  the same for the contamination model: the two models ranked on stars neither saw.

Nine tasks, one A100 80 GB, 1 CPU, 64 GB each; 4 hours (the rehearsal's law size, 2 000 stars, is sized at 4). Worst case
36 A100-hours, expected a few (the pilot r2's fits took minutes on 25 stars; 2 000 stars, about an hour at most). On
ceph: nine small folders (``fit.json``, ``fit.npz``, ``predictive.json``, ``per_star.npz``).

``DRY`` points the same stages at the rehearsal's pilot r2 (``rehearsal-v1-pilot-r2``, its merged stage and its
thermometer stand-in) to test the run and the result book before DR4's data exist: ``run(dry=True)``, run locally.

**The reading** is the DR4 result book's (``studies/85_dr4_book.py``): the law's exponents and the budget parameters with
their errors, the arms beside the fit, the G bins against the brightest, the held-out stars' log scores for the two
models.

Usage (Alexandre submits, after ``dr4-bright-grid-v0``'s ``merge``; plan on the machine that submits):

    gaia-seismo-jobs plan studies/84_dr4_law.py --machine rusty
    gaia-seismo-jobs submit dr4-law-v0 --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

NAME = "dr4-law-v0"
SOURCE = {"stars": "dr4-bright-grid-v0/merge/stars.h5", "measurements": "dr4-thermometer-v2/thermo-summary/thermometer.npz"}
DRY = {"stars": "rehearsal-v1-pilot-r2/merge1/stars.h5", "measurements": "rehearsal-v1-pilot-r2/survey/thermometer.npz"}
G_BINS = 4
HOLD_OUT = 0.1
FIT = {"domain": "t1", "hold_out_share": HOLD_OUT, "max_draws": 1024, "maxiter": 10_000}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "64G",
       "time": "04:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(dry: bool = False, root: str = ""):
    """The run (module docstring); ``dry``: on the rehearsal's pilot r2, no resources (run locally, ``root`` the runs'
    folder)."""
    from gaia_asteroseismology.tasks import Run, Stage
    src = DRY if dry else SOURCE
    name = NAME + ("-dry" if dry else "")
    res = {} if dry else GPU
    fit = {**FIT, **src}
    pred = {**src, "domain": "t1", "hold_out_share": HOLD_OUT, "max_draws": FIT["max_draws"], "n_theta": 64}
    stages = [Stage("fit", "population-fit", fit, resources=res),
              Stage("fit-nosel", "population-fit", {**fit, "domain": ""}, resources=res),
              Stage("fit-contam", "population-fit", {**fit, "model": "baseline+contamination"}, resources=res)]
    stages += [Stage(f"fit-g{k}", "population-fit", {**fit, "g_bin": f"{k}/{G_BINS}"}, resources=res)
               for k in range(1, G_BINS + 1)]
    stages += [Stage("predictive", "population-predictive", {**pred, "fit": f"{name}/fit/fit.npz"}, resources=res,
                     depends_on=("fit",)),
               Stage("pred-contam", "population-predictive", {**pred, "fit": f"{name}/fit-contam/fit.npz",
                                                               "model": "baseline+contamination"},
                     resources=res, depends_on=("fit-contam",))]
    return Run(name, tuple(stages), description="Study 84: the law from DR4's pilot (the fit, its arms, the G bins, "
                                                "the held-out check)" + (", dry run on the rehearsal" if dry else ""))
