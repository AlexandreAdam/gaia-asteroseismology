"""The per-star stage's posterior predictive checks as tasks (PLAN T1.15 (f); ``star_inference.predictive_checks``).

* ``star-checks --stars S``: index i of N takes its slice of the stage's merged file S (``stars.h5``), the stars whose
  status is ``ok`` or ``time``, reads each star's light curve where the stage recorded it (``lightcurve_file``,
  ``lightcurve_row``; ``--lightcurves`` the file or directory, by default the stage's own, from S's header), rebuilds
  its likelihood as the stage did (its instrument from ``--instrument``, by default the stage's; the grid's priors
  ``--n-q``, ``--n-s``; the LSP if the stage ran it; ``--blend-prior`` and ``--thermometer`` as the stage's) and runs
  the checks: ``checks_<i>.npz``, one row per star (source_id, ppc_chi2, ppc_p, each statistic's p-value and its value
  averaged over the draws, the inlier rows, whether the row is held out). A star that fails is recorded with NaN and its
  error, not dropped.
* Each check is computed twice (unless ``--skip-dimming-reading``): on every epoch the stage used, and outside DR4's
  common windows (``observations.common_dimming.in_common_windows``: the five dimming windows and the bright-scatter window, in
  which many stars move at once, unflagged; the ``_clean`` columns), so that the windows' share of the failures can be
  read off. It guards the rate, it does not detect a dimming: on a simulated star a 45 ppt dimming over 16 of its 58 epochs
  was absorbed by the model's slow terms (log Z 2.4 nat lower, ν_max unchanged) and neither reading flagged it.
* ``star-checks-merge --from-stage C --from-count N``: the N files into ``checks.npz`` and ``summary.json``: the share
  of stars under p = 0.01 and 0.05 per statistic and for ``ppc_p``, over the stars **not held out** only (those
  outside DR4's held-out sky, the lune and the bulge wedge, ``held_out_sky.held_out_by_sky``: the DR4 runbook's D2
  rule), and by G
  third; the held-out stars' rows stay in the file,
  unread by the summary.

The checks run on CPU (``genx``, one core): a few posterior draws a star, each a dense Cholesky of the inlier rows and a
few hundred replicate periodograms.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ppc_chi2``        χ²/(n − p)  the whitened residuals' χ² per degree of freedom, mean over the draws
``ppc_p``           —           the smallest of the four p-values times four, capped at 1
``p_<statistic>``   —           each statistic's posterior predictive p-value (``predictive_checks.STATS``)
``held_out``        —           in DR4's held-out sky (``held_out_sky.held_out_by_sky``): unread by the summary
``*_clean``         —           the same column outside DR4's common windows; ``rows_in_dips`` the rows left out
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "Checking the model against the data"; the DR4
runbook (design/dr4_runbook.md), D2.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..validation.held_out_sky import HELD_OUT
from .registry import task

_STATS = ("chi2", "ls_low", "ls_high", "outliers")
_READING = ("ppc_chi2", "ppc_p") + tuple(f"p_{k}" for k in _STATS) + tuple(f"value_{k}" for k in _STATS) + ("rows_in",)
COLUMNS = _READING + tuple(f"{c}_clean" for c in _READING) + ("rows_in_dips", "G", "seconds")


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


@task("star-checks")
def star_checks(ctx, stars: str = "", lightcurves: str = "", instrument: str = "", n_q: int = 9, n_s: int = 7,
                n_draws: int = 4, n_rep: int = 200, seed: int = 0, blend_prior: str = "", thermometer: str = "",
                hold_out_sky: str = HELD_OUT, skip_dimming_reading: bool = False, prior: str = ""):
    """The checks of the module docstring for this index's slice of the stage's stars. ``prior``: the seismic prior's
    version, by default the one the stage recorded (``attrs["prior"]``); a stage file without one needs it named."""
    from ..observations.common_dimming import in_common_windows
    from ..observations.hdf5_files import read_lightcurves
    from ..population_inference.exponent_fit import pieces_from_cells
    from ..star_inference import predictive_checks as pc
    from ..star_inference import star_stage as ss
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors, forget_compiled
    from ..star_inference.instrument_fit import InstrumentFit
    from ..star_inference.instrument_model import likelihood_instrument
    from ..validation.held_out_sky import leave_out
    from .pipeline import star_slice
    from .star_stage import lightcurve_file, star_blend
    if not stars:
        raise ValueError("star-checks needs --stars: the stage's merged stars.h5")
    stage = ss.read(_path(ctx, stars))
    attrs, st = stage["attrs"], stage["stars"]
    status = np.char.decode(np.asarray(st["status"]).astype("S8"))
    rows = np.flatnonzero(np.isin(status, ("ok", "time")))
    mine = rows[star_slice(ctx.index, ctx.count, rows.size)]
    lc_path = _path(ctx, lightcurves or str(attrs.get("lightcurves", "")))
    inst_path = instrument or str(attrs.get("instrument", ""))
    if not inst_path:
        raise ValueError("star-checks needs the stage's instrument (--instrument, or the stage file's header)")
    fitted = InstrumentFit.from_npz(_path(ctx, inst_path))
    blend = blend_prior or str(attrs.get("blend_prior", "fixed"))
    thermo = None
    if thermometer:
        with np.load(_path(ctx, thermometer)) as f:
            thermo = {int(s): (float(e), float(t)) for s, e, t in zip(f["source_id"], f["ell"], f["tau"], strict=True)}
    lsp = bool(attrs.get("lsp", True))
    from ..stars.seismic_prior import seismic_prior
    recorded = str(attrs.get("prior", ""))
    if prior and recorded and prior != recorded:
        raise ValueError(f"the stage ran under prior {recorded!r}, not {prior!r}")
    priors = GridPriors.from_seismic(seismic_prior(prior or recorded), n_q=n_q, n_s=n_s)
    base = likelihood_instrument()
    sid_all = np.asarray(st["source_id"], np.int64)
    out = {k: np.full(mine.size, np.nan) for k in COLUMNS}
    errors = np.full(mine.size, "", dtype=object)
    for j, i in enumerate(mine):
        t0 = time.time()
        sid = int(sid_all[i])
        try:
            name = st["lightcurve_file"][i]
            name = name.decode() if isinstance(name, bytes) else str(name)
            row = int(st["lightcurve_row"][i])
            if row < 0:
                raise ValueError("the stage did not record where this star's light curve was read")
            lcf = read_lightcurves(lightcurve_file(lc_path, name), stars=slice(row, row + 1))
            lc, src = lcf.lightcurves[0], lcf.sources[0]
            if int(src.source_id) != sid:
                raise ValueError(f"row {row} of {name} holds star {src.source_id}, not {sid}")
            inst = fitted.instrument_for(sid, src.G, src.bp_rp, base)
            star = star_data(lc, src, instrument=inst, bands=("G",), blend=star_blend(src, thermo, blend))
            ev = CellEvaluator(star, priors, lsp_model=lsp)
            pieces = None
            if not (int(st["draws_count"][i]) if "draws_count" in st else 0):
                pieces = pieces_from_cells(ss.star_cells(stage, int(i)), attrs["u_edges"])
            dimming = None if skip_dimming_reading else in_common_windows(star.t)
            res = pc.check_star(ev, stage, int(i), n_draws=n_draws, n_rep=n_rep,
                                rng=np.random.default_rng([seed, sid]), lsp=lsp, pieces=pieces, exclude=dimming)
            for suffix, r in (("", res), ("_clean", res.get("clean"))):
                if r is None:
                    continue
                out[f"ppc_chi2{suffix}"][j], out[f"ppc_p{suffix}"][j] = r["ppc_chi2"], r["ppc_p"]
                for k in pc.STATS:
                    out[f"p_{k}{suffix}"][j] = r["p"][k]
                    out[f"value_{k}{suffix}"][j] = float(np.mean(r["values"][k]))
                out[f"rows_in{suffix}"][j] = float(np.mean(r["rows_in"]))
            out["rows_in_dips"][j] = float(res.get("excluded", 0))
            print(f"star {sid}: ppc_p {res['ppc_p']:.3g}, χ²/n {res['ppc_chi2']:.2f}, "
                  + ", ".join(f"p_{k} {res['p'][k]:.3g}" for k in pc.STATS), flush=True)
        except Exception as error:                     # noqa: BLE001  (one star's failure must not stop the task)
            errors[j] = f"{error!r:.200}"
            print(f"star {sid}: failed, {errors[j]}", flush=True)
        finally:
            forget_compiled()                          # each star compiles its own likelihood: free it
        out["G"][j] = float(st["G"][i]) if "G" in st else np.nan
        out["seconds"][j] = time.time() - t0
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    held = leave_out(sid_all[mine], hold_out_sky)
    np.savez(ctx.output_dir / f"checks_{ctx.index:04d}.npz", source_id=sid_all[mine], held_out=held,
             error=errors.astype(str), **out)
    return {"stars": int(mine.size), "failed": int(np.sum(errors != "")),
            "seconds": float(np.nansum(out["seconds"]))}


def summarize(checks: dict, levels=(0.01, 0.05)) -> dict:
    """The summary of the module docstring from the merged columns: over the stars checked and not held out; each rate
    on all epochs and, where computed, outside DR4's common dimming (``_clean``)."""
    ok = np.isfinite(checks["ppc_p"]) & ~np.asarray(checks["held_out"], bool)
    keys = ("ppc_p",) + tuple(k for k in checks if k.startswith("p_") and not k.endswith("_clean"))
    keys += tuple(f"{k}_clean" for k in keys if f"{k}_clean" in checks and np.isfinite(checks[f"{k}_clean"]).any())

    def rates(sel):
        return {"n": int(sel.sum()),
                **{k: {f"below_{lv}": float(np.mean(checks[k][sel] < lv)) if sel.any() else None for lv in levels}
                   for k in keys},
                "rows_in_dips_median": (float(np.median(checks["rows_in_dips"][sel])) if "rows_in_dips" in checks
                                        and sel.any() else None),
                "chi2_per_row_median": float(np.median(checks["ppc_chi2"][sel])) if sel.any() else None}
    out = {"stars": int(len(checks["source_id"])), "failed": int(np.sum(np.asarray(checks["error"]) != "")),
           "held_out_unread": int(np.sum(np.asarray(checks["held_out"], bool))), "all": rates(ok)}
    g = np.asarray(checks["G"], float)
    if np.isfinite(g[ok]).all() and ok.sum() >= 3:
        lo, hi = np.quantile(g[ok], [1 / 3, 2 / 3])
        out.update(g1=rates(ok & (g < lo)), g2=rates(ok & (g >= lo) & (g < hi)), g3=rates(ok & (g >= hi)))
    return out


@task("star-checks-merge")
def star_checks_merge(ctx, from_stage: str = "", from_count: int = 0):
    """The merge of the module docstring."""
    if not from_stage or from_count < 1:
        raise ValueError("star-checks-merge needs --from-stage and --from-count")
    parts = []
    for i in range(from_count):
        f = ctx.stage_dir(from_stage) / f"checks_{i:04d}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f}: index {i} of {from_stage} has not run")
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "checks.npz", **merged)
    summary = summarize(merged)
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"stars": summary["stars"], "failed": summary["failed"]}
