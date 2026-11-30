"""The full rehearsal's own tasks: the simulated survey and the population fit on the per-star stage's output (study 66;
lab notebook A49; PLAN T1.14f).

* ``rehearsal-survey --n-stars N``: N giants from the population model (``population_model.default_population``: T1's
  luminosities, metallicity and the mass's dependence on it, an LSP in a share of them, the textbook relations), their
  nested-template light curves on DR4's sampling (an epoch library, G only, the calibrated preset's systematics, a planted
  jitter ``jitter``) through the simulator (``validation.self_challenge``). Writes ``lightcurves.h5`` (the clean
  light-curve file the per-star stage reads), ``truth.npz`` (per star: source_id, the true m, l, τ, [Fe/H] and
  (log νmax, log Δν), the measured l̂, τ̂, m̂ (NaN: no anchor), [Fe/H]^, and the LSP's rms, 0 for none), ``instrument.npz``
  (the planted instrument as the per-star stage takes it) and ``survey.json`` (the population's true θ). With ``--t1``
  (audit B3c) the survey is T1's: the population's ``t1_list`` and ``large_amplitudes`` (the December list's luminosity
  function over 2.2–4.0, each star's G and parallax quality from a list star of its luminosity, its own (ℓ̂, τ̂, φ̂)
  errors, T1's share of large-amplitude stars, their amplitude ∝ νmax^b, b = ``large_amplitude_slope``), and only the
  stars passing T1's cut on measured values (``amortized.domain.T1``: log L̂, T̂_eff, G, G rows, and ŝ_G from the rows,
  ``t1_cut``) are written; ``truth.npz`` adds each star's covariance ``R_obs``, G, parallax S/N, ŝ_G and rows, and
  ``survey.json`` the cut's counts. ``population-fit`` then reads ``R_obs`` and, with ``--domain t1``, the cut.
* ``population-fit --stars S --truth T``: the population fit (``population_inference.exponent_fit``) on the per-star
  stage's merged file S (each star in the form the stage stored: its grid cells, or NPE-IS's weighted draws, at most
  ``--max-draws`` a star, ``exponent_fit.draws_from_stage``; a file may mix them; stars the stage flagged, k̂ above
  its threshold, are left out: the fallback ladder retries them first, ``star-stage --fallback-from``) with T's
  measurements, and the same fit on the true (log νmax, log Δν) beside it; writes ``fit.json``: both fits, the
  truth, each parameter's pull, and per star the stage's νmax against the truth (with and without an LSP). With ``--measurements M`` (``thermometer-summary``'s
  ``thermometer.npz``; audit B2), the measurements are M's instead, each star's (l̂, τ̂, φ̂) with its own covariance
  (``exponent_fit.measurements_from_thermometer``), and T is optional (real data have none). Every star left out is
  counted in ``fit.json`` by why: the stage's status (failed, short, flagged), no thermometer row, the thermometer's
  status; ``forms`` counts the stars by form, ``rungs`` the stars used by the fallback ladder's rung they came from.
  With ``--domain D`` (``amortized.domain.DOMAINS``: ``t1``), D's cut on the measured (l̂, τ̂), log L and T_eff, is
  applied (the stars outside counted, ``outside_domain``) and its probability enters the fit (``Survey.box``; audit
  B3): a cut on measured values lets errors carry stars in across its edges, and the fit must know where it was.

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


def survey_population(lsp_fraction: float = 0.4, t1: bool = False, large_amplitude_slope: float = -0.71):
    from ..population_inference.population_model import default_population
    return default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True,
                              lsp_fraction=lsp_fraction, t1_list=t1, large_amplitudes=t1,
                              large_amplitude_slope=large_amplitude_slope)


def t1_cut(lcf, jitter: float, domain) -> dict:
    """Each star's measured quantities and T1's cut on them (module docstring): log L̂, T̂_eff, G, the number of G rows
    and ŝ_G (``dr4_campaign.excess_scale``, the pilot's, with the planted jitter); ``keep`` and the counts of each reason
    (a star counted under its first failed cut)."""
    from .dr4_campaign import excess_scale
    n = len(lcf.sources)
    out = {k: np.zeros(n) for k in ("L", "Teff", "G", "n_g", "scale")}
    for j, (lc, src) in enumerate(zip(lcf.lightcurves, lcf.sources, strict=True)):
        g = lc.in_band("G")
        out["L"][j], out["Teff"][j], out["G"][j], out["n_g"][j] = np.log10(src.L), src.Teff, src.G, len(g)
        if len(g):
            r = g.to("relative_flux")
            out["scale"][j] = excess_scale(r.value, r.error, jitter)[0]
        else:
            out["scale"][j] = np.nan
    cuts = (("luminosity", (out["L"] >= domain.log_l[0]) & (out["L"] <= domain.log_l[1])),
            ("teff", (out["Teff"] >= domain.teff[0]) & (out["Teff"] <= domain.teff[1])),
            ("g", (out["G"] >= domain.g[0]) & (out["G"] <= domain.g[1])),
            ("rows", out["n_g"] >= domain.min_rows), ("scale", out["scale"] <= domain.max_scale))
    keep, reasons = np.ones(n, bool), {}
    for name, ok in cuts:
        reasons[name] = int(np.sum(keep & ~ok))
        keep &= ok
    return {**out, "keep": keep, "reasons": reasons}


@task("rehearsal-survey")
def rehearsal_survey(ctx, n_stars: int = 400, seed: int = 66, jitter: float = 1e-3, lsp_fraction: float = 0.4,
                     n_positions: int = 2000, t1: bool = False, large_amplitude_slope: float = -0.71):
    """The survey of the module docstring."""
    from ..observations.hdf5_files import gather_stars, read_lightcurves, write_clean
    from ..population_inference import exponent_fit as ef
    from ..population_inference.scaling_relations import LOG_TEFF_SUN
    from ..simulation.epoch_library import build_epoch_library
    from ..star_inference.instrument_fit import NPIX, InstrumentFit
    from ..validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    pop = survey_population(lsp_fraction, t1, large_amplitude_slope)
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    config = ChallengeConfig.calibrated(n_stars=n_stars, population=pop, epoch_library=library, bands=(0,),
                                        error_jitter=jitter)
    ch = draw_challenge(config, np.random.default_rng(seed + 1))
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    selection = None
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:            # node-local, not ceph
        lcf = read_lightcurves(write_challenge_lightcurves(ch, Path(tmp) / "exchange.h5"))
        if t1:                                      # T1's cut on the measured values (audit B3c)
            from ..amortized.domain import T1
            selection = t1_cut(lcf, jitter, T1)
            write_clean(Path(tmp) / "all.h5", lcf, producer="rehearsal-survey")
            lcf = gather_stars([(Path(tmp) / "all.h5", np.flatnonzero(selection["keep"]))])
        write_clean(out / "lightcurves.h5", lcf, producer="rehearsal-survey")
    t, src = ch.truth, ch.sources
    by = {int(s): i for i, s in enumerate(src["source_id"])}
    row = np.array([by[int(s)] for s in t["source_id"]])
    sel = np.ones(len(row), bool) if selection is None else selection["keep"][row]
    anchor = np.asarray(t["mass_anchor"], float)
    columns = dict(source_id=np.asarray(t["source_id"], np.int64),
                   m=np.asarray(t["log_mass"], float), l=np.asarray(t["log_luminosity"], float),
                   tau=np.asarray(t["log_teff"], float), feh=np.asarray(t["feh"], float),
                   logy=np.stack([np.log10(np.asarray(t["numax"], float)), np.log10(np.asarray(t["dnu"], float))], -1),
                   L_obs=np.log10(np.asarray(src["L"], float)[row]),
                   T_obs=np.log10(np.asarray(src["Teff"], float)[row]) - LOG_TEFF_SUN,
                   M_obs=np.where(np.isfinite(anchor), np.log10(anchor), np.nan), F_obs=np.asarray(t["feh_obs"], float),
                   F_err=np.full(len(row), pop.feh_error),
                   lsp_sigma=np.nan_to_num(np.asarray(t.get("lsp_sigma", np.zeros(len(row))), float)))
    if t1:                                          # each star's own covariance, its G, its measured scale
        R = np.zeros((len(row), 3, 3))
        R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = (np.asarray(t[k], float) for k in ("R_ll", "R_tt", "R_ff"))
        R[:, 0, 1] = R[:, 1, 0] = np.asarray(t["R_lt"], float)
        columns.update(R_obs=R, G=np.asarray(src["G"], float)[row], parallax_snr=np.asarray(t["parallax_snr"], float),
                       large_amplitude=np.asarray(t["large_amplitude"], bool),
                       scale=selection["scale"][row], n_g=selection["n_g"][row])
    np.savez(out / "truth.npz", **{k: v[sel] for k, v in columns.items()})
    InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, np.inf]), np.array([[jitter]]), np.zeros((1, 1)),
                  np.array([[config.outlier_rate]]), np.array([[n_stars]]), np.zeros(NPIX), np.zeros(NPIX),
                  np.zeros(NPIX, np.int64)).to_npz(out / "instrument.npz")
    truth = ef.truth_theta(pop.hyper, population=pop)
    summary = {"truth": truth, "n_stars": n_stars, "jitter": jitter, "lsp_fraction": lsp_fraction, "seed": seed,
               "t1": t1, "kept": int(sel.sum())}
    if t1:
        summary.update(large_amplitude_slope=large_amplitude_slope, cut=selection["reasons"])
    (out / "survey.json").write_text(json.dumps(summary, indent=1))
    return {"stars": int(sel.sum()),
            "with_lsp": int(np.sum(columns["lsp_sigma"][sel] > 0))}


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def stage_likelihood(stage: dict, i: int, max_draws: int):
    """Star i of a stage file in the population fit's form: its NPE-IS draws (``exponent_fit.draws_from_stage``, at
    most ``max_draws``, resampled with the star's row as seed) when it has them, else its grid cells."""
    from ..population_inference import exponent_fit as ef
    from ..star_inference import star_stage as ss
    st = stage["stars"]
    if "draws_count" in st and int(st["draws_count"][i]) > 0:
        return "draws", ef.draws_from_stage(ss.star_draws(stage, i), max_draws, np.random.default_rng(i))
    return "cells", ef.pieces_from_cells(ss.star_cells(stage, i), stage["attrs"]["u_edges"])


@task("population-fit")
def population_fit(ctx, stars: str = "", truth: str = "", survey: str = "", measurements: str = "",
                   domain: str = "", maxiter: int = 3000, max_draws: int = 1024):
    """The fits of the module docstring."""
    from ..population_inference import exponent_fit as ef
    from ..star_inference import star_stage as ss
    if not stars or not (truth or measurements):
        raise ValueError("population-fit needs --stars and --truth or --measurements")
    stage = ss.read(_path(ctx, stars))
    st = stage["stars"]
    status = np.char.decode(np.asarray(st["status"]).astype("S8"))
    sid = np.asarray(st["source_id"], np.int64)
    rung = np.asarray(st.get("rung", np.zeros(len(sid))), np.int64)
    left_out = {f"stage_{s}": int(np.sum(status == s)) for s in np.unique(status) if s not in ("ok", "time")}
    usable = np.isin(status, ("ok", "time"))
    tr = None
    if truth:
        with np.load(_path(ctx, truth)) as f:
            tr = {k: f[k] for k in f.files}
        t_index = {int(s): i for i, s in enumerate(tr["source_id"])}
        usable &= np.array([int(s) in t_index for s in sid], bool)
    if measurements:
        with np.load(_path(ctx, measurements)) as f:
            th = {k: f[k] for k in f.files}
        m_index = {int(s): i for i, s in enumerate(th["source_id"])}
        has_row = np.array([int(s) in m_index for s in sid], bool)
        fitted = np.array([has_row[i] and th["status"][m_index[int(s)]] == 0 for i, s in enumerate(sid)], bool)
        left_out["no_thermometer_row"] = int(np.sum(usable & ~has_row))
        left_out["thermometer_not_fitted"] = int(np.sum(usable & has_row & ~fitted))
        usable &= fitted
    use = np.flatnonzero(usable)
    likelihoods = [stage_likelihood(stage, i, max_draws) for i in use]
    if measurements:
        r = np.array([m_index[int(s)] for s in sid[use]], int)
        m = ef.measurements_from_thermometer(th["ell"][r], th["tau"][r], th["cov"][r], th["feh_measured"][r])
        meas = {"L_obs": m["L_obs"], "T_obs": m["T_obs"], "M_obs": np.full(use.size, np.nan), "F_obs": m["F_obs"],
                "F_err": m["F_err"], "R_obs": m["R_obs"]}
    else:
        rows = np.array([t_index[int(s)] for s in sid[use]], int)
        meas = {k: tr[k][rows] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")}
        meas["R_obs"] = tr["R_obs"][rows] if "R_obs" in tr else None     # T1's survey: each star's own (audit B3c)
    box = None
    if domain:                                     # T1's cut on (l̂, τ̂), and its probability in the fit (audit B3)
        from ..amortized.domain import DOMAINS
        from ..population_inference.scaling_relations import LOG_TEFF_SUN
        d = DOMAINS[domain]
        box = np.array([*d.log_l, *(np.log10(d.teff) - LOG_TEFF_SUN)])
        inside = (meas["L_obs"] >= box[0]) & (meas["L_obs"] <= box[1]) & (meas["T_obs"] >= box[2]) & \
            (meas["T_obs"] <= box[3])
        left_out["outside_domain"] = int(np.sum(~inside))
        use, likelihoods = use[inside], [q for q, k in zip(likelihoods, inside, strict=True) if k]
        meas = {k: None if v is None else v[inside] for k, v in meas.items()}
    args = (meas["L_obs"], meas["T_obs"], meas["M_obs"], meas["F_obs"], meas["F_err"])
    fit_cells = ef.fit(ef.Survey.from_stars(likelihoods, *args, R_obs=meas["R_obs"], box=box), maxiter=maxiter)
    theta_true = json.loads(_path(ctx, survey).read_text())["truth"] if survey else None

    def pulls(fit):
        if theta_true is None:
            return None
        return {k: (fit["theta"][k] - theta_true[k]) / fit["error"][k] if fit["error"][k] > 0 else None
                for k in ef.NAMES}
    out = {"stars_used": int(use.size), "stars_in_stage": int(len(status)),
           "statuses": {s: int(np.sum(status == s)) for s in np.unique(status)}, "left_out": left_out,
           "measurements": "thermometer" if measurements else "truth",
           "selection": None if box is None else {"domain": domain, "box": box.tolist()},
           "forms": {f: sum(k == f for k, _ in likelihoods) for f in ("cells", "draws")}, "max_draws": max_draws,
           "rungs": {str(r): int(np.sum(rung[use] == r)) for r in np.unique(rung[use])},
           "fit_cells": {k: v for k, v in fit_cells.items() if k != "covariance"}, "pulls_cells": pulls(fit_cells),
           "truth": theta_true}
    result = {"stars": int(use.size), "a_g": fit_cells["theta"]["a_g"]}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    if tr is not None:
        rows = np.array([t_index[int(s)] for s in sid[use]], int)
        truth_comps = [ef.components_from_truth(y, 1e-3) for y in tr["logy"][rows]]
        fit_truth = ef.fit(ef.Survey.build(truth_comps, *args, R_obs=meas["R_obs"], box=box), maxiter=maxiter)
        numax_err = (st["numax_50"][use] - tr["logy"][rows, 0]) / np.maximum(
            (st["numax_84"][use] - st["numax_16"][use]) / 2, 1e-9)
        has_lsp = tr["lsp_sigma"][rows] > 0
        out.update({"fit_truth": {k: v for k, v in fit_truth.items() if k != "covariance"},
                    "pulls_truth": pulls(fit_truth),
                    "numax_pull": {name: {"n": int(sel.sum()), "median_abs": float(np.median(np.abs(numax_err[sel])))
                                          if sel.any() else None}
                                   for name, sel in (("with_lsp", has_lsp), ("without_lsp", ~has_lsp))}})
        np.savez(ctx.output_dir / "per_star.npz", source_id=sid[use], numax_pull=numax_err, has_lsp=has_lsp)
        result["a_g_truth_fit"] = fit_truth["theta"]["a_g"]
    (ctx.output_dir / "fit.json").write_text(json.dumps(out, indent=1))
    return result
