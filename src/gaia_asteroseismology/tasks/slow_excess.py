"""The slow term in the pre-cut giants, by luminosity (study 124's slow-excess run; DR4 book, "Where the slow term comes
from").

A luminous giant's own signal swamps the slow term (κ² ≈ 0.3–0.8 ppt²) and varies on the same times, but a red-clump or
lower-RGB giant varies over hours by tens of ppm: past a few days it is as quiet as a dwarf, at the giants' colours and
in the giants' class. This task measures the excess beyond the reported errors by lag (``observations.slow_excess``)
over every pre-cut star of the list's raw batches, binned by G, BP − RP and FLAME's luminosity, so that the luminosity
at which the stars' own signal takes over shows, and with the scan-angle difference kept, so that the part tied to the
star's path through the focal plane shows too.

* ``slow-excess --batches B --n-batches K --per-task P --sources F --scan-law L``: index i takes the raw batches
  ``B/batch_<k>.npz`` (one row per transit, every epoch column under ``e_``) for k = iP … min((i + 1)P, K) − 1, keeps the
  stars of F (an ``.npz`` with ``source_id``, ``phot_g_mean_mag``, ``bp_rp``, ``lum_flame``, ``ra``, ``dec``: the pre-cut
  file), their transits with a finite positive flux and error outside the common windows ``windows``, and stars with at
  least ``min_transits``. Per star, y = F/median(F) − 1 and σ = σ_F/median(F); its own signal variance

      s² = max(0, (1.4826 MAD(y))² − median(σ)²),

  enters the pair weights and the clip (module ``observations.slow_excess``); its cell (``g_edges`` × ``colour_edges`` ×
  ``lum_edges`` and one luminosity bin more for stars without FLAME); its subset (``subsets``: a hash of the source_id); and each transit's
  scan angle ψ from DR4's commanded scan law (``observations.scan_law``; ψ unset where the star is off the scan circle,
  whose pairs are left out). Writes ``sums_<i>.npz`` (the pair sums, the edges, the stars per cell) and ``summary_<i>.json``
  (written last: a task whose summary exists is done). Each task opens only its own batches and F; nothing is listed.
* ``slow-excess-merge --from-stage S --from-count N``: the N tasks' sums added into ``sums.npz`` and their excess, rise
  and jackknife errors into ``excess.npz``, by Δψ bin and (``*_all``) with every Δψ together, with ``summary.json``.

Symbols
-------
==================  ==========  ================================================================================
code                math        meaning
==================  ==========  ================================================================================
``y``               y           a transit's flux over its star's median, minus 1
``sigma``           σ           the transit's reported error over the star's median flux
``signal``          s²          the star's own signal variance beyond its errors
``g_edges``         —           the cells' G bins (none straddling 13, the 2D/1D window boundary)
``colour_edges``    —           the cells' BP − RP bins
``lum_edges``       —           the cells' luminosity bins [L☉], FLAME's ``lum_flame``
``per_task``        P           batches a task takes
``n_batches``       K           batches in all
==================  ==========  ================================================================================

Reference: the DR4 book (notes/dr4_book), "Where the slow term comes from"; PLAN T1.30 (i).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..observations import slow_excess as slow
from ..observations.common_dimming import CURRENT_WINDOWS
from .registry import task

G_EDGES = "9.0,10.0,10.8,11.0,11.25,11.6,12.0,12.5,12.75,12.9,13.0,13.1,13.25,13.5,14.0"
COLOUR_EDGES = "0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.5,3.0,6.0"
LUM_EDGES = "0,20,40,70,120,250,500,1000,1e7"
BLOCK = 2000                                     # stars per padded block (sorted by their number of transits)


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _edges(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split(",")])


def cells(g, colour, lum, g_edges, colour_edges, lum_edges) -> np.ndarray:
    """Each star's cell, (G bin × colour bin) × (luminosity bin, and one more for no FLAME), −1 outside the edges."""
    ig = np.searchsorted(g_edges, g, side="right") - 1
    ic = np.searchsorted(colour_edges, colour, side="right") - 1
    nl = len(lum_edges) - 1
    il = np.where(np.isfinite(lum), np.searchsorted(lum_edges, np.nan_to_num(lum), side="right") - 1, nl)
    ok = (ig >= 0) & (ig < len(g_edges) - 1) & (ic >= 0) & (ic < len(colour_edges) - 1) & (il >= 0) & (il <= nl)
    return np.where(ok, (ig * (len(colour_edges) - 1) + ic) * (nl + 1) + il, -1)


def subsets(source_id) -> np.ndarray:
    """Each star's jackknife subset, 0 … ``slow.SUBSETS`` − 1, by Knuth's multiplicative hash of its source_id: the
    source_id's low bits are not random (``sid % 16`` put every star of ``dr4-slow-excess-v0`` in subset 0)."""
    sid = np.asarray(source_id, np.uint64)
    return ((sid * np.uint64(2654435761) >> np.uint64(20)) % np.uint64(slow.SUBSETS)).astype(np.int64)


def scan_angles(law, t, u) -> np.ndarray:
    """ψ [rad] at transits ``t`` of stars ``u`` (one row each), NaN where the time is outside the law or the star is
    off the scan circle (``scan_law.CIRCLE_TOLERANCE_DEG``). Both fields scan one great circle, so field 1's axis
    serves every transit."""
    from ..observations.scan_law import CIRCLE_TOLERANCE_DEG, scan_angle_at
    out = np.full(t.shape, np.nan)
    fov = np.ones(t.shape, np.int64)
    inside = law.covers(t, fov)
    if not inside.any():
        return out
    z = law.axis_at(t[inside], fov[inside])
    off = np.rad2deg(np.abs(np.arcsin(np.clip(np.sum(z * u[inside], -1), -1, 1))))
    psi = scan_angle_at(z, u[inside])
    out[inside] = np.where(off <= CIRCLE_TOLERANCE_DEG, psi, np.nan)
    return out


def accumulate(acc: dict, stars: np.ndarray, cols: dict, src: dict, law, edges, min_transits: int = 30,
               windows: str = CURRENT_WINDOWS) -> int:
    """Add one batch's pairs to ``acc`` (``observations.slow_excess.empty``'s arrays, with Δψ bins) and its stars to
    ``stars`` (per cell). ``src`` holds the sources' columns, sorted by source_id. Returns the stars used."""
    from ..coordinates import radec_to_ecliptic_unit_vector
    from ..observations.common_dimming import KEPT, in_common_windows
    sid = np.asarray(cols["source_id"], np.int64)
    t, f, e = (np.asarray(cols[k], float) for k in ("g_obs_time", "g_flux", "g_flux_error"))
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0)
    if windows not in ("", KEPT):
        ok &= ~in_common_windows(np.where(np.isfinite(t), t, 0.0), windows)
    j = np.searchsorted(src["source_id"], sid)
    j = np.clip(j, 0, len(src["source_id"]) - 1)
    ok &= src["source_id"][j] == sid
    sid, t, f, e, j = sid[ok], t[ok], f[ok], e[ok], j[ok]
    order = np.lexsort((t, sid))
    sid, t, f, e, j = sid[order], t[order], f[order], e[order], j[order]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]]) if sid.size else np.zeros(0, int)
    counts = np.diff(np.r_[starts, sid.size])
    keep = counts >= min_transits
    starts, counts = starts[keep], counts[keep]
    if not starts.size:
        return 0
    js = j[starts]
    cell = cells(src["phot_g_mean_mag"][js], src["bp_rp"][js], src["lum_flame"][js], *edges)
    u_star = radec_to_ecliptic_unit_vector(src["ra"][js], src["dec"][js])
    used = cell >= 0
    np.add.at(stars, cell[used], 1)
    by_n = np.argsort(counts)
    for a in range(0, by_n.size, BLOCK):
        blk = by_n[a:a + BLOCK]
        width = int(counts[blk].max())
        shape = (blk.size, width)
        T, Y, S, P = (np.zeros(shape) for _ in range(4))
        M = np.zeros(shape, bool)
        sig = np.zeros(blk.size)
        for r, k in enumerate(blk):
            sl = slice(starts[k], starts[k] + counts[k])
            n = counts[k]
            med = np.median(f[sl])
            y, s = f[sl] / med - 1, e[sl] / med
            T[r, :n], Y[r, :n], S[r, :n], M[r, :n] = t[sl], y, s, True
            mad = 1.4826 * np.median(np.abs(y - np.median(y)))
            sig[r] = max(0.0, mad ** 2 - np.median(s) ** 2)
            P[r, :n] = scan_angles(law, t[sl], np.repeat(u_star[k][None], n, 0))
        P[~M] = np.nan
        slow.pair_sums(acc, T, Y, S, M, cell[blk], subsets(sid[starts[blk]]), P, sig)
    return int(used.sum())


@task("slow-excess")
def slow_excess(ctx, batches: str = "", n_batches: int = 0, per_task: int = 1, sources: str = "",
                scan_law: str = "", g_edges: str = G_EDGES, colour_edges: str = COLOUR_EDGES,
                lum_edges: str = LUM_EDGES, min_transits: int = 30, windows: str = CURRENT_WINDOWS):
    """This index's raw batches' pair sums by cell (module docstring)."""
    from ..observations.scan_law import ScanLaw
    if not batches or n_batches <= 0 or not sources or not scan_law:
        raise ValueError("slow-excess needs --batches, --n-batches, --sources and --scan-law")
    first = ctx.index * per_task
    if first >= n_batches:
        raise ValueError(f"index {ctx.index} takes no batch: the stage has more tasks than ⌈{n_batches}/{per_task}⌉")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    summary = ctx.output_dir / f"summary_{ctx.index:04d}.json"
    if summary.exists():
        return json.loads(summary.read_text())
    edges = (_edges(g_edges), _edges(colour_edges), _edges(lum_edges))
    n_cells = (len(edges[0]) - 1) * (len(edges[1]) - 1) * len(edges[2])
    with np.load(_path(ctx, sources), allow_pickle=False) as fz:
        src = {k: np.asarray(fz[k]) for k in ("source_id", "phot_g_mean_mag", "bp_rp", "lum_flame", "ra", "dec")}
    o = np.argsort(src["source_id"])
    src = {k: v[o].astype(np.int64 if k == "source_id" else float) for k, v in src.items()}
    law = ScanLaw.read(_path(ctx, scan_law))
    acc = slow.empty(n_cells, len(slow.DPSI_EDGES) - 1)
    stars = np.zeros(n_cells, np.int64)
    t0, used, read = time.time(), 0, []
    for kb in range(first, min(first + per_task, n_batches)):
        path = _path(ctx, batches) / f"batch_{kb:04d}.npz"
        with np.load(path, allow_pickle=False) as fz:
            need = ("source_id", "g_obs_time", "g_flux", "g_flux_error")
            missing = [k for k in need if f"e_{k}" not in fz.files]
            if missing:
                raise KeyError(f"{path}: no {missing}")
            cols = {k: fz[f"e_{k}"] for k in need}
        used += accumulate(acc, stars, cols, src, law, edges, min_transits, windows)
        read.append(path.name)
    np.savez(ctx.output_dir / f"sums_{ctx.index:04d}.npz", g_edges=edges[0], colour_edges=edges[1],
             lum_edges=edges[2], stars=stars, **acc)
    out = {"index": ctx.index, "batches": read, "stars": used, "pairs": int(acc["pairs"].sum()),
           "seconds": round(time.time() - t0, 1)}
    summary.write_text(json.dumps(out))
    return out


@task("slow-excess-merge")
def slow_excess_merge(ctx, from_stage: str = "giants", from_count: int = 0):
    """The tasks' sums added, and their excess by cell (module docstring)."""
    src = ctx.stage_dir(from_stage)
    total, meta = None, {}
    for i in range(from_count):
        with np.load(src / f"sums_{i:04d}.npz", allow_pickle=False) as fz:
            part = {k: fz[k] for k in ("sum", "n", "pairs", "stars")}
            meta = {k: fz[k] for k in ("g_edges", "colour_edges", "lum_edges")}
        total = part if total is None else {k: total[k] + v for k, v in part.items()}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "sums.npz", **meta, **total)
    ex = slow.excess(total)
    every = slow.excess({k: total[k].sum(2, keepdims=True) for k in ("sum", "n", "pairs")})   # all Δψ together
    np.savez(ctx.output_dir / "excess.npz", **meta, stars=total["stars"], dpsi_edges=slow.DPSI_EDGES, **ex,
             **{f"{k}_all": v[:, 0] for k, v in every.items() if k != "lag_edges"})
    out = {"tasks": from_count, "stars": int(total["stars"].sum()), "pairs": int(total["pairs"].sum())}
    (ctx.output_dir / "summary.json").write_text(json.dumps(out))
    return out
