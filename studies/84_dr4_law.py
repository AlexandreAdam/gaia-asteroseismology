"""
Study 84: the law from DR4's pilot. The rehearsal v1's last stages, run on the first look's merged pilot (study 83's
bright grid run, ``dr4-bright-grid-v0/merge``, decided 2026-12-02: S/N ≥ 3, the grid; a check, not the result: a
stratified bright pilot is not a population sample) with the campaign's thermometer's measurements: the population fit, its arms, the S/N split by G bins and
the held-out predictive check (lab notebook A49, "The rehearsal v1"; the DR4 runbook §4, D2 to D4; the DR4 result book).

What changes from the rehearsal: real data have no truth. The held-out stars are a region of the sky (Alexandre,
2026-12-02): the network's test lune, ecliptic longitude 132°–168° pole to pole (``population-fit --hold-out-sky test``,
``held_out_sky.held_out_by_sky``, from each star's source_id), the same for the fit and the check, so that nothing that varies
across the sky (the scanning law, the jitter's map, crowding) is shared with their neighbours in the fit; the check keeps those inside T1's (ℓ̂, τ̂) domain, as the fit's are; there are no pulls and no truth
fit. The fit's iteration limit is raised to 10 000 (the rehearsal's pilot r2 stopped at 3 000 unconverged).

  fit          ``population-fit --domain t1 --hold-out-sky test``: the law from the stage's draws.
  fit-nosel    the same stars without the selection term (``--no-selection-term``; an arm: what ignoring the cut costs).
  fit-contam   the same with the contamination component (``baseline+contamination``).
  fit-g<k>     the fit on the k-th of 4 equal-count bins in G, brightest first (the S/N split, A49; the runbook's
               "law by G bins": start from the bright bins, add a fainter one where it agrees).
  (the two checks below only with ``DR4_LAW_UNVEIL=1``, 2026-12-03: they score the held-out lune, which is done
  once, after the model is frozen, as a run of its own; without it the run fits outside the lune and reads nothing in it)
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

**The quality flags** (2026-12-06, study 129, ``dr4_inputs.QUALITY``): both runs pass ``--quality``, so the stars with
no colour, an unconstrained extinction or the signs of a blend (RUWE > 1.4, two image peaks in > 10 % of transits, a DR4
resolved pair; ~3 % of T1) are left out of the fit and of the predictive check. An arm with them in is the same run
without ``--quality``. The flags cover T1 outside the held-out sky; before the unveil the held-out stars need theirs.

**v1, the law on the grid pilot** (``DR4_LAW_RUN=v1``, ``dr4-law-v1``; staged 2026-12-04, Alexandre: "it's ok if it
comes out biased, it's a pilot"): the same stages on study 83's ``dr4-grid-pilot-v0`` (300 stars at S/N 3–10 and ≥ 10,
the grid under ``t1-dr4``) with the current thermometer's measurements (``dr4_inputs.CURRENT``: v5 since 2026-12-05, R2; it had read v4; its
domain cut drops the stars v5 puts outside T1's band; the pilot was selected on v3). **Biased by design**: the pilot is selected on measured S/N, which follows the
amplitude and so ν_max at fixed (ℓ, τ); the fit models only the cut on (ℓ̂, τ̂). Expect ν_max's normalization (and the
mass that carries it) low; the exponents less affected. No held-out stars in the pilot: no predictive stages. Seven
tasks, one A100, 1 CPU, 64 GB, 1 h each (300 stars: minutes): worst 7 A100-hours. Submit after both the grid pilot's
``merge/stars.h5`` and thermometer v5's summary exist (both do).

Usage (Alexandre submits, after ``dr4-bright-grid-v0``'s ``merge``; plan on the machine that submits):

    gaia-seismo-jobs plan studies/84_dr4_law.py --machine rusty
    gaia-seismo-jobs submit dr4-law-v0 --context --resources
    DR4_LAW_RUN=v1 gaia-seismo-jobs plan studies/84_dr4_law.py --machine rusty    # the grid pilot's law (v1)
    gaia-seismo-jobs submit dr4-law-v1 --context --resources
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import dr4_inputs  # noqa: E402

NAME = "dr4-law-v0"
NAME_V1 = "dr4-law-v1"


def _source(name: str) -> dict:
    """A law run's stars and measurements (``dr4_inputs``)."""
    i = dr4_inputs.inputs_of(name)
    return {"stars": i["stars"], "measurements": i["thermometer"], "quality": i["quality"]}


SOURCE = _source(NAME)
DRY = {"stars": "rehearsal-v1-pilot-r2/merge1/stars.h5", "measurements": "rehearsal-v1-pilot-r2/survey/thermometer.npz"}
V1 = _source(NAME_V1)
G_BINS = 4
HOLD_OUT_SKY = "test"          # the network's test lune (held_out_sky.held_out_by_sky), not a random share
FIT = {"domain": "t1", "hold_out_sky": HOLD_OUT_SKY, "max_draws": 1024, "maxiter": 10_000}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "64G",
       "time": "04:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(dry: bool = False, root: str = ""):
    """The run (module docstring); ``dry``: on the rehearsal's pilot r2, no resources (run locally, ``root`` the runs'
    folder)."""
    from gaia_asteroseismology.tasks import Run, Stage
    v1 = not dry and os.environ.get("DR4_LAW_RUN") == "v1"
    src = DRY if dry else (V1 if v1 else SOURCE)
    name = "dr4-law-v1" if v1 else NAME + ("-dry" if dry else "")
    res = {} if dry else ({**GPU, "time": "01:00:00"} if v1 else GPU)
    fit = {**FIT, **src}
    pred = {**src, "domain": "t1", "hold_out_sky": HOLD_OUT_SKY, "max_draws": FIT["max_draws"], "n_theta": 64}
    stages = [Stage("fit", "population-fit", fit, resources=res),
              Stage("fit-nosel", "population-fit", {**fit, "no_selection_term": True}, resources=res),
              Stage("fit-contam", "population-fit", {**fit, "model": "baseline+contamination"}, resources=res)]
    stages += [Stage(f"fit-g{k}", "population-fit", {**fit, "g_bin": f"{k}/{G_BINS}"}, resources=res)
               for k in range(1, G_BINS + 1)]
    if (dry or os.environ.get("DR4_LAW_UNVEIL") == "1") and not v1:   # the held-out lune: once, the model frozen
        stages += [Stage("predictive", "population-predictive", {**pred, "fit": f"{name}/fit/fit.npz"}, resources=res,
                         depends_on=("fit",)),
                   Stage("pred-contam", "population-predictive", {**pred, "fit": f"{name}/fit-contam/fit.npz",
                                                                   "model": "baseline+contamination"},
                         resources=res, depends_on=("fit-contam",))]
    what = ("the law from the grid pilot (S/N-selected: biased by design), thermometer v5" if v1 else
            "the law from DR4's pilot (the fit, its arms, the G bins, the held-out check)")
    return Run(name, tuple(stages), description="Study 84: " + what + (", dry run on the rehearsal" if dry else ""))
