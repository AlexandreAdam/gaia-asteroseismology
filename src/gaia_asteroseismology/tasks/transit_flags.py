"""DR4's per-transit flags against the large-error epochs, over the quiet stars' raw batches (study 124's transit-flags
run; DR4 book, "Inside a transit: the per-CCD photometry").

A transit's G is the inverse-variance weighted mean of its AF CCDs' fluxes and its error their scatter over √n (the
per-CCD pilot), so a large-error epoch is a transit whose CCDs disagree. At G ≈ 11 such transits come in runs of days
and lose light: the day-scale excess of the noise model. This task asks, over every quiet star, which of the flags the
epoch table keeps mark them.

* ``transit-flags --batches B --n-batches K --per-task P``: index i takes the raw batches ``B/batch_<k>.npz`` (the
  mirror's, ``tasks.dr4_mirror``: one row per transit, every epoch column under ``e_``) for k = iP … min((i + 1)P, K) − 1.
  For each star with at least ``min_transits`` usable G transits (flux and error finite and positive, ``g_n_obs`` > 0,
  outside the common windows ``windows``; with ``--ids F``, only the stars of F, an ``.npz`` with ``source_id``, e.g.
  the pre-cut stars among the list's), each transit's relative error r and flux deviation δ,

      r = σ_G / F_G,   large ⇔ r > f · median(r),   δ = F_G / median(F_G) − 1,

  its G bin (the star's median ``g_mag``, ``g_step`` wide over [``g_lo``, ``g_hi``)), and each flag feature (below) on
  or off. Accumulated by G bin, for large and normal transits apart: the transits, those with each feature on, and the
  sums of δ and δ² with the feature on and off; the transits' ``g_n_obs`` (0–9); and runs, as the chance that a transit
  is large when the star's previous transit, at most ``run_days`` before, was large and when it was normal. Writes
  ``flags_<i>.npz`` and ``summary_<i>.json`` (the counts; written last: a task whose summary exists is done).
* ``transit-flags-merge --from-stage S --from-count N``: the N tasks' arrays summed into ``flags.npz`` and
  ``summary.json``, with each feature's share of large and of normal transits and their mean δ, by G bin.

The features (``FEATURES``): ``phot_ccd_proc_flags`` bits 0–8 on any AF CCD (``pproc_af_b<k>``: 0 a saturation
correction applied, 1 the predicted position failed, 2 the AC centring clamped, 3 no calibration, 4 a neighbouring
calibration, 5 calibration failed, 6 excluded from the mean photometry by its flags, 7 rejected as an outlier, 8 a
satellite event) and on the Sky Mapper (``pproc_sm_b<k>``); ``transit_acq_flags`` bits 0–15 (``acq_b<k>``: 4–6 the AF
window's type and size) and ``transit_proc_flags`` bits 0–15 (``proc_b<k>``) (DR4 data model §11.1). A masked flag
(−1) counts as off. Each task opens only its own batches; nothing is listed.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``r``               r           a transit's relative error σ_G / F_G
``large_factor``    f           a transit is large when r exceeds f times its star's median r
``delta``           δ           the transit's flux over its star's median flux, minus 1
``g_step``          ΔG          the G bins' width
``run_days``        Δt_run      the longest gap to the previous transit for the runs' statistic
``per_task``        P           batches a task takes
``n_batches``       K           batches in all
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "Inside a transit: the per-CCD photometry"; PLAN T1.30 (i).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..observations.common_dimming import CURRENT_WINDOWS
from .registry import task

PPROC_BITS = 9
FEATURES = tuple([f"pproc_af_b{k}" for k in range(PPROC_BITS)] + [f"pproc_sm_b{k}" for k in range(PPROC_BITS)]
                 + [f"acq_b{k}" for k in range(16)] + [f"proc_b{k}" for k in range(16)])
N_OBS = 10                                     # g_n_obs: 0 … 9 AF CCDs kept


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _bits(x, n: int) -> np.ndarray:
    """(m, n) booleans: bit k of each value (a masked −1 counts as no bit set)."""
    x = np.asarray(x, np.int64)
    x = np.where(x < 0, 0, x)
    return ((x[:, None] >> np.arange(n)) & 1).astype(bool)


def features(cols: dict) -> np.ndarray:
    """(m, len(FEATURES)) booleans for m transits' epoch columns (names as served, no ``e_``)."""
    pp = np.asarray(cols["phot_ccd_proc_flags"], np.int64)
    if pp.ndim != 2 or pp.shape[1] < 10:
        raise ValueError(f"phot_ccd_proc_flags of shape {pp.shape}: expected (transits, 12)")
    af = np.where(pp[:, 1:10] < 0, 0, pp[:, 1:10])
    af_any = np.bitwise_or.reduce(af, axis=1)
    return np.hstack([_bits(af_any, PPROC_BITS), _bits(pp[:, 0], PPROC_BITS),
                      _bits(cols["transit_acq_flags"], 16), _bits(cols["transit_proc_flags"], 16)])


def empty(n_bins: int) -> dict:
    nf = len(FEATURES)
    return {"transits": np.zeros((n_bins, 2), np.int64), "on": np.zeros((n_bins, nf, 2), np.int64),
            "delta_on": np.zeros((n_bins, nf, 2)), "delta2_on": np.zeros((n_bins, nf, 2)),
            "delta_all": np.zeros((n_bins, 2)), "delta2_all": np.zeros((n_bins, 2)),
            "n_obs": np.zeros((n_bins, N_OBS, 2), np.int64), "after": np.zeros((n_bins, 2, 2), np.int64),
            "stars": np.zeros(n_bins, np.int64)}


def accumulate(acc: dict, cols: dict, g_edges: np.ndarray, large_factor: float = 2.0, min_transits: int = 30,
               run_days: float = 5.0, windows: str = CURRENT_WINDOWS) -> int:
    """Add one batch's transits to ``acc`` (``empty``'s arrays; module docstring). ``after[b, p, c]`` counts transits
    whose previous transit (at most ``run_days`` before) was large (p = 1) or normal (p = 0), by whether they are
    large themselves (c = 1, 0). Returns the stars used."""
    from ..observations.common_dimming import KEPT, in_common_windows
    sid = np.asarray(cols["source_id"], np.int64)
    t, f, e = (np.asarray(cols[k], float) for k in ("g_obs_time", "g_flux", "g_flux_error"))
    nobs = np.asarray(cols["g_n_obs"], np.int64)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0) & (nobs > 0)
    if windows not in ("", KEPT):
        ok &= ~in_common_windows(np.where(np.isfinite(t), t, 0.0), windows)
    feat = features(cols)
    mag = np.asarray(cols["g_mag"], float) if "g_mag" in cols else -2.5 * np.log10(np.where(f > 0, f, np.nan))
    order = np.lexsort((t, sid))
    sid, t, f, e, nobs, ok, feat, mag = sid[order], t[order], f[order], e[order], nobs[order], ok[order], \
        feat[order], mag[order]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    stops = np.r_[starts[1:], sid.size]
    used = 0
    for a, z in zip(starts, stops, strict=True):
        k = np.arange(a, z)[ok[a:z]]
        if k.size < min_transits:
            continue
        b = int(np.floor((np.nanmedian(mag[k]) - g_edges[0]) / (g_edges[1] - g_edges[0])))
        if not 0 <= b < len(g_edges) - 1:
            continue
        r = e[k] / f[k]
        large = (r > large_factor * np.median(r)).astype(int)
        delta = f[k] / np.median(f[k]) - 1
        used += 1
        acc["stars"][b] += 1
        for c in (0, 1):
            m = large == c
            acc["transits"][b, c] += int(m.sum())
            acc["delta_all"][b, c] += delta[m].sum()
            acc["delta2_all"][b, c] += (delta[m] ** 2).sum()
            fm = feat[k][m]
            acc["on"][b, :, c] += fm.sum(0)
            acc["delta_on"][b, :, c] += (fm * delta[m][:, None]).sum(0)
            acc["delta2_on"][b, :, c] += (fm * (delta[m] ** 2)[:, None]).sum(0)
            acc["n_obs"][b, :, c] += np.bincount(np.clip(nobs[k][m], 0, N_OBS - 1), minlength=N_OBS)
        close = np.diff(t[k]) <= run_days
        np.add.at(acc["after"][b], (large[:-1][close], large[1:][close]), 1)
    return used


@task("transit-flags")
def transit_flags(ctx, batches: str = "", n_batches: int = 0, per_task: int = 1, g_lo: float = 9.0,
                  g_hi: float = 14.0, g_step: float = 0.1, large_factor: float = 2.0, min_transits: int = 30,
                  run_days: float = 5.0, windows: str = CURRENT_WINDOWS, ids: str = ""):
    """This index's raw batches' transits against their flags (module docstring)."""
    if not batches or n_batches <= 0:
        raise ValueError("transit-flags needs --batches and --n-batches")
    first = ctx.index * per_task
    if first >= n_batches:
        raise ValueError(f"index {ctx.index} takes no batch: the stage has more tasks than ⌈{n_batches}/{per_task}⌉")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    summary = ctx.output_dir / f"summary_{ctx.index:04d}.json"
    if summary.exists():
        return json.loads(summary.read_text())
    g_edges = np.arange(g_lo, g_hi + g_step / 2, g_step)
    keep = None
    if ids:
        with np.load(_path(ctx, ids), allow_pickle=False) as fz:
            keep = np.asarray(fz["source_id"], np.int64)
    acc = empty(len(g_edges) - 1)
    t0, used, read = time.time(), 0, []
    for kb in range(first, min(first + per_task, n_batches)):
        path = _path(ctx, batches) / f"batch_{kb:04d}.npz"
        with np.load(path, allow_pickle=False) as fz:
            need = ("source_id", "g_obs_time", "g_flux", "g_flux_error", "g_n_obs", "g_mag", "phot_ccd_proc_flags",
                    "transit_acq_flags", "transit_proc_flags")
            cols = {k: fz[f"e_{k}"] for k in need if f"e_{k}" in fz.files}
        missing = [k for k in need if k not in cols and k != "g_mag"]
        if missing:
            raise KeyError(f"{path}: no {missing}")
        if keep is not None:
            m = np.isin(np.asarray(cols["source_id"], np.int64), keep)
            cols = {k: v[m] for k, v in cols.items()}
        used += accumulate(acc, cols, g_edges, large_factor, min_transits, run_days, windows)
        read.append(path.name)
    np.savez(ctx.output_dir / f"flags_{ctx.index:04d}.npz", g_edges=g_edges, features=np.array(FEATURES), **acc)
    out = {"index": ctx.index, "batches": read, "stars": used, "transits": acc["transits"].sum(0).tolist(),
           "seconds": round(time.time() - t0, 1)}
    summary.write_text(json.dumps(out))
    return out


@task("transit-flags-merge")
def transit_flags_merge(ctx, from_stage: str = "flags", from_count: int = 0):
    """The tasks' arrays summed, with each feature's shares and mean δ (module docstring)."""
    src = ctx.stage_dir(from_stage)
    total, g_edges = None, None
    for i in range(from_count):
        with np.load(src / f"flags_{i:04d}.npz", allow_pickle=False) as fz:
            part = {k: fz[k] for k in fz.files if k not in ("g_edges", "features")}
            g_edges = fz["g_edges"]
        total = part if total is None else {k: total[k] + v for k, v in part.items()}
    n = np.maximum(total["transits"][:, None, :], 1)
    share = total["on"] / n
    mean_on = total["delta_on"] / np.maximum(total["on"], 1)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "flags.npz", g_edges=g_edges, features=np.array(FEATURES), share=share,
             mean_delta_on=mean_on, **total)
    out = {"tasks": from_count, "stars": int(total["stars"].sum()), "transits": total["transits"].sum(0).tolist(),
           "large_share": float(total["transits"][:, 1].sum() / max(total["transits"].sum(), 1))}
    (ctx.output_dir / "summary.json").write_text(json.dumps(out))
    return out
