"""The full rehearsal's own tasks: the simulated survey and the population fit on the per-star stage's output (study 66;
lab notebook A49; PLAN T1.14f).

* ``rehearsal-survey --n-stars N``: N giants from the population model (``population_model.default_population``: T1's
  luminosities, metallicity and the mass's dependence on it, an LSP in a share of them, the textbook relations), their
  nested-template light curves on DR4's sampling (an epoch library, G only, the calibrated preset's systematics, a planted
  jitter ``jitter``) through the simulator (``validation.self_challenge``). Writes ``lightcurves.h5`` (the clean
  light-curve file the per-star stage reads), ``truth.npz`` (per star: source_id, the true m, l, τ, [Fe/H] and
  (log νmax, log Δν), the measured l̂, τ̂, m̂ (NaN: no anchor), [Fe/H]^, and the LSP's rms, 0 for none), ``instrument.npz``
  (the planted instrument as the per-star stage takes it) and ``survey.json`` (the population's true θ).
* ``population-fit --stars S --truth T``: the population fit (``population_inference.exponent_fit``) on the per-star
  stage's merged file S (each star's cells as a mixture) with T's measurements, and the same fit on the true
  (log νmax, log Δν) beside it; writes ``fit.json``: both fits, the truth, each parameter's pull, and per star the stage's
  νmax against the truth (with and without an LSP).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_stars``         N           the survey's giants
``jitter``          j           the planted jitter [relative flux]
``lsp_fraction``    —           the share of giants with an LSP
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A49, "The full rehearsal"; PLAN T1.14f.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .registry import task


def survey_population(lsp_fraction: float = 0.4):
    from ..population_inference.population_model import default_population
    return default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True,
                              lsp_fraction=lsp_fraction)


@task("rehearsal-survey")
def rehearsal_survey(ctx, n_stars: int = 400, seed: int = 66, jitter: float = 1e-3, lsp_fraction: float = 0.4,
                     n_positions: int = 2000):
    """The survey of the module docstring."""
    from ..observations.hdf5_files import read_lightcurves, write_clean
    from ..population_inference import exponent_fit as ef
    from ..population_inference.scaling_relations import LOG_TEFF_SUN
    from ..simulation.epoch_library import build_epoch_library
    from ..star_inference.instrument_fit import NPIX, InstrumentFit
    from ..validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    pop = survey_population(lsp_fraction)
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    config = ChallengeConfig.calibrated(n_stars=n_stars, population=pop, epoch_library=library, bands=(0,),
                                        error_jitter=jitter)
    ch = draw_challenge(config, np.random.default_rng(seed + 1))
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:            # node-local, not ceph
        lcf = read_lightcurves(write_challenge_lightcurves(ch, Path(tmp) / "exchange.h5"))
        write_clean(out / "lightcurves.h5", lcf, producer="rehearsal-survey")
    t, src = ch.truth, ch.sources
    by = {int(s): i for i, s in enumerate(src["source_id"])}
    row = np.array([by[int(s)] for s in t["source_id"]])
    anchor = np.asarray(t["mass_anchor"], float)
    np.savez(out / "truth.npz", source_id=np.asarray(t["source_id"], np.int64),
             m=np.asarray(t["log_mass"], float), l=np.asarray(t["log_luminosity"], float),
             tau=np.asarray(t["log_teff"], float), feh=np.asarray(t["feh"], float),
             logy=np.stack([np.log10(np.asarray(t["numax"], float)), np.log10(np.asarray(t["dnu"], float))], -1),
             L_obs=np.log10(np.asarray(src["L"], float)[row]),
             T_obs=np.log10(np.asarray(src["Teff"], float)[row]) - LOG_TEFF_SUN,
             M_obs=np.where(np.isfinite(anchor), np.log10(anchor), np.nan), F_obs=np.asarray(t["feh_obs"], float),
             F_err=np.full(len(row), pop.feh_error),
             lsp_sigma=np.nan_to_num(np.asarray(t.get("lsp_sigma", np.zeros(len(row))), float)))
    InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, np.inf]), np.array([[jitter]]), np.zeros((1, 1)),
                  np.array([[config.outlier_rate]]), np.array([[n_stars]]), np.zeros(NPIX), np.zeros(NPIX),
                  np.zeros(NPIX, np.int64)).to_npz(out / "instrument.npz")
    truth = ef.truth_theta(pop.hyper, population=pop)
    (out / "survey.json").write_text(json.dumps({"truth": truth, "n_stars": n_stars, "jitter": jitter,
                                                 "lsp_fraction": lsp_fraction, "seed": seed}, indent=1))
    return {"stars": int(len(row)), "with_lsp": int(np.sum(np.nan_to_num(np.asarray(t.get("lsp_sigma", [0]), float)) > 0))}


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


@task("population-fit")
def population_fit(ctx, stars: str = "", truth: str = "", survey: str = "", maxiter: int = 3000):
    """The fits of the module docstring."""
    from ..population_inference import exponent_fit as ef
    from ..star_inference import star_stage as ss
    if not stars or not truth:
        raise ValueError("population-fit needs --stars and --truth")
    stage = ss.read(_path(ctx, stars))
    with np.load(_path(ctx, truth)) as f:
        tr = {k: f[k] for k in f.files}
    index = {int(s): i for i, s in enumerate(tr["source_id"])}
    status = np.char.decode(np.asarray(stage["stars"]["status"]).astype("S8"))
    use = [i for i, s in enumerate(stage["stars"]["source_id"]) if status[i] in ("ok", "time") and int(s) in index]
    rows = np.array([index[int(stage["stars"]["source_id"][i])] for i in use], int)
    pieces = [ef.pieces_from_cells(ss.star_cells(stage, i), stage["attrs"]["u_edges"]) for i in use]
    meas = {k: tr[k][rows] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")}
    fit_cells = ef.fit(ef.Survey.from_cells(pieces, meas["L_obs"], meas["T_obs"], meas["M_obs"], meas["F_obs"],
                                            meas["F_err"]), maxiter=maxiter)
    truth_comps = [ef.components_from_truth(y, 1e-3) for y in tr["logy"][rows]]
    fit_truth = ef.fit(ef.Survey.build(truth_comps, meas["L_obs"], meas["T_obs"], meas["M_obs"], meas["F_obs"],
                                       meas["F_err"]), maxiter=maxiter)
    theta_true = json.loads(_path(ctx, survey).read_text())["truth"] if survey else None

    def pulls(fit):
        if theta_true is None:
            return None
        return {k: (fit["theta"][k] - theta_true[k]) / fit["error"][k] if fit["error"][k] > 0 else None
                for k in ef.NAMES}
    st = stage["stars"]
    numax_err = (st["numax_50"][use] - tr["logy"][rows, 0]) / np.maximum((st["numax_84"][use] - st["numax_16"][use]) / 2,
                                                                         1e-9)
    has_lsp = tr["lsp_sigma"][rows] > 0
    out = {"stars_used": len(use), "stars_in_stage": int(len(status)), "statuses": {s: int(np.sum(status == s))
                                                                                     for s in np.unique(status)},
           "fit_cells": {k: v for k, v in fit_cells.items() if k != "covariance"}, "pulls_cells": pulls(fit_cells),
           "fit_truth": {k: v for k, v in fit_truth.items() if k != "covariance"}, "pulls_truth": pulls(fit_truth),
           "truth": theta_true,
           "numax_pull": {"with_lsp": {"n": int(has_lsp.sum()), "median_abs": float(np.median(np.abs(numax_err[has_lsp])))
                                       if has_lsp.any() else None},
                          "without_lsp": {"n": int((~has_lsp).sum()), "median_abs": float(np.median(np.abs(numax_err[~has_lsp])))
                                          if (~has_lsp).any() else None}}}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "fit.json").write_text(json.dumps(out, indent=1))
    np.savez(ctx.output_dir / "per_star.npz", source_id=st["source_id"][use], numax_pull=numax_err, has_lsp=has_lsp)
    return {"stars": len(use), "a_g": fit_cells["theta"]["a_g"], "a_g_truth_fit": fit_truth["theta"]["a_g"]}
