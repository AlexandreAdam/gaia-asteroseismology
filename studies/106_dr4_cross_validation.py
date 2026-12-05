"""
Study 106: cross-validation of the law on DR4's pilot (the DR4 runbook's D2 rule, Alexandre 2026-12-02). The held-out
stars are two regions of the sky, pole to pole (``held_out_sky.held_out_by_sky``): a lune of ecliptic longitude
96°–168° (the network's test lune inside it) and a wedge of 9° on the Galactic centre (262.3°–271.3°), scored once,
after the model is frozen; meanwhile every look at the
law's predictions uses the rest of the sky, cut into K sectors of ecliptic longitude pole to pole
(``held_out_sky.fold_by_sky``; with K = 8, 36° each, one of them the network's validation lune; the bulge wedge cut out of the sector that holds it): each sector's stars predicted by a fit on the other sectors, so
every star outside the test lune is predicted once by a law that saw none of its part of the sky. Sectors, not a random
split: what varies across the sky (the scanning law, the jitter's map, crowding, blends) would otherwise be shared
between a star and its neighbours in the fit. The sectors hold unequal numbers of stars (the Galaxy is not uniform on
the sky); ``cv.json`` lists each.

What it measures, per model (the baseline law and the law with the contamination component):
  * the calibration on the data: each star's measured (log νmax, log Δν), the mean of its own likelihood, against the
    law's prediction from its (ℓ̂, τ̂, φ̂) widened by the measurement's error (``predictive.calibration_pit``), uniform
    when the law and its scatter are right; coverage at 50 and 90 % and the Kolmogorov–Smirnov distance, over all the
    stars and by G third, ℓ̂ third and informativeness (r, the likelihood's width over the prediction's: the check
    has power where r < 1; from ℓ̂ and τ̂ alone the prediction is about 0.12 dex wide in νmax, so it sees errors of the
    law or of the likelihoods at that level, not a 20 % misstatement of a sharp star's error);
  * the log predictive score summed over the stars: the two models ranked on stars neither fit saw.

  fit-f<k>       ``population-fit --fold k/K``: the law without sector k and without the held-out sky (the same
                 options as study 84's fit otherwise).
  pred-f<k>      ``population-predictive --fold k/K``: sector k's stars predicted by fit-f<k>.
  cv             ``population-cv``: the K folds pooled (``cv.json``, ``per_star.npz``).
  …-contam       the same three for the contamination model.

K = 8: 2 × (8 + 8) GPU tasks (A100 80 GB, 1 CPU, 64 GB, 2 h; a fold's fit is study 84's on most of its stars, minutes
on the pilot) and 2 genx tasks (1 core, 4 GB, 15 min). 34 jobs, worst case 64 A100-hours, expected 2–4. The sectors
towards the Galactic centre (234°–306°) hold a third of T1's band; the anticentre's few. The
sources are study 84's (``SOURCE``, ``DRY``), read from it so the two never part. ``run(dry=True)`` runs on the
rehearsal's pilot r2 locally.

Usage (Alexandre submits, after ``dr4-bright-grid-v0``'s ``merge`` and the thermometer study 84 reads; plan on the
machine that submits):

    gaia-seismo-jobs plan studies/106_dr4_cross_validation.py --machine rusty
    gaia-seismo-jobs submit dr4-cv-v0 --context --resources

Reading: ``cv/cv.json`` and ``cv-contam/cv.json`` (fetch the two folders; the fold folders are not needed).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

NAME = "dr4-cv-v0"
FOLDS = 8
MODELS = (("", ""), ("-contam", "baseline+contamination"))
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "64G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00",
       "environment": {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}


def run(dry: bool = False, root: str = ""):
    """The run (module docstring); ``dry``: on the rehearsal's pilot r2, no resources (run locally)."""
    from gaia_asteroseismology.tasks import Run, Stage
    law = importlib.import_module("84_dr4_law")
    src = law.DRY if dry else law.SOURCE
    name = NAME + ("-dry" if dry else "")
    gpu, cpu = ({}, {}) if dry else (GPU, CPU)
    fit = {**{k: v for k, v in law.FIT.items() if k not in ("hold_out_share", "hold_out_sky")}, **src}
    pred = {**src, "domain": law.FIT["domain"], "max_draws": law.FIT["max_draws"], "n_theta": 64}
    stages = []
    for suffix, model in MODELS:
        extra = {"model": model} if model else {}
        for k in range(1, FOLDS + 1):
            fold = f"{k}/{FOLDS}"
            stages += [Stage(f"fit-f{k}{suffix}", "population-fit", {**fit, **extra, "fold": fold}, resources=gpu),
                       Stage(f"pred-f{k}{suffix}", "population-predictive",
                             {**pred, **extra, "fold": fold, "fit": f"{name}/fit-f{k}{suffix}/fit.npz"},
                             resources=gpu, depends_on=(f"fit-f{k}{suffix}",))]
        preds = tuple(f"pred-f{k}{suffix}" for k in range(1, FOLDS + 1))
        stages.append(Stage(f"cv{suffix}", "population-cv", {"predictive": ",".join(f"{name}/{p}" for p in preds)},
                            resources=cpu, depends_on=preds))
    return Run(name, tuple(stages), description=f"Study 106: {FOLDS}-fold cross-validation of the law on DR4's pilot "
                                                "(calibration and scores, the held-out sky untouched)"
                                                + (", dry run on the rehearsal" if dry else ""))
