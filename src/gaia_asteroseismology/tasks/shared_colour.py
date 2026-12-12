"""The calibration term shared by all stars and linear in colour: its table from the quiet stars, and the giants'
check (study 133; ``star_inference.shared_colour``).

* ``shared-colour-table --epochs E``: the quiet stars of ``epochs`` (``quiet-epochs``' file) with G in [``g_lo``,
  ``g_hi``) and BP − RP in [``min_colour``, ``max_colour``), fields 1 and 2 only; their residuals (each star's median
  removed, ``clip`` σ) give δ per field and ``bin_days`` bin (``SharedColour.measure``), and the colourless mean
  of each G range of ``g_ranges`` (contiguous) beside it (``with_mean_by_g``). Writes ``shared_colour.npz``
  and ``checks.json``: the halves' agreement and memory (``split_halves``, a random half per star, ``seed``), the
  shape in colour (``class_response`` in the classes of ``class_edges``), and δ from each G range of ``g_ranges``
  correlated per field.
* ``shared-colour-giants --table T --lightcurves L``: the giants of L (a comma list of light-curve files), G band:
  each giant's centred flux regressed on the table's colourless mean and its shared term, the giants of each colour
  class of ``colour_edges`` together, the colourless mean of each giant's G range (``shared_colour.response``):
  κ = 1 if the term carries to the giants' colours
  as a straight line. Writes ``giants.json``.

Symbols
-------
==============  ==========  ===============================================================
symbol          code        meaning
==============  ==========  ===============================================================
δ, c̄, m         table       ``shared_colour.SharedColour`` (that module's symbols)
x_k             ``x``       the table's shared term at a giant's epoch [relative flux]
κ               ``kappa``   the giants' response to it in a colour class (1: linear)
a               ``a``       their response to the colourless mean
==============  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level" (the one noise model).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .registry import task

G_RANGES = "9.5:11.25,11.25:12,12:12.85,12.85:13,13:13.5"
COLOUR_EDGES = "0.8,1.4,1.8,2.2,2.6,4.0"
CLASS_EDGES = "0.4,0.7,0.85,1.0,1.2,1.4,1.6,1.8"


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _flat(r, m, s, t, fov, colour, rows):
    """The masked epochs of ``rows`` as flat arrays, and each epoch's star index."""
    k, j = np.nonzero(m[rows])
    return t[rows][k, j], fov[rows][k, j], r[rows][k, j], s[rows][k, j], colour[rows][k], rows[k]


@task("shared-colour-table")
def shared_colour_table(ctx, epochs: str = "", g_lo: float = 9.5, g_hi: float = 13.5, min_colour: float = 0.4,
                        max_colour: float = 1.8, bin_days: float = 1.0, min_epochs: int = 30, clip: float = 5.0,
                        g_ranges: str = G_RANGES, class_edges: str = CLASS_EDGES, seed: int = 133):
    """The table and its checks (module docstring)."""
    from ..star_inference import shared_colour as sc
    if not epochs:
        raise ValueError("shared-colour-table needs --epochs")
    t_start = time.time()
    with np.load(_path(ctx, epochs), allow_pickle=False) as f:
        G, C = np.asarray(f["G"], float), np.asarray(f["bp_rp"], float)
        rows = np.flatnonzero((G >= g_lo) & (G < g_hi) & np.isfinite(C) & (C >= min_colour) & (C < max_colour))
        y, s, m, t, fov = (f[k][rows] for k in ("y", "sigma", "mask", "t", "fov"))
    G, C = G[rows], C[rows]
    m = m & np.isin(fov, sc.FIELDS)
    r, m = sc.residuals(y, s, m, clip)
    del y
    every = np.arange(rows.size)
    tt, ff, rr, ss, cc, star = _flat(r, m, s, t, fov, C, every)
    del r, s, t, fov, m
    t0 = float(np.floor(tt.min()))
    table = sc.SharedColour.measure(tt, ff, rr, ss, cc, bin_days, min_epochs, t0)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    half = np.random.default_rng(seed).integers(0, 2, rows.size)[star]
    checks = {"stars": int(rows.size), "epochs": int(tt.size), "t0": t0, "bin_days": bin_days,
              "g": [g_lo, g_hi], "colour": [min_colour, max_colour],
              "bins_with_slope": {str(f): int(np.isfinite(table.delta[i]).sum()) for i, f in enumerate(sc.FIELDS)},
              "delta_rms": {str(f): float(np.nanstd(table.delta[i])) for i, f in enumerate(sc.FIELDS)},
              "halves": {str(k): v for k, v in sc.split_halves(tt, ff, rr, ss, cc, half, bin_days, min_epochs).items()}}
    checks["by_colour"] = {str(k): v for k, v in sc.class_response(
        tt, ff, rr, ss, cc, table, [float(v) for v in class_edges.split(",")]).items()}
    ranges = [tuple(float(v) for v in x.split(":")) for x in g_ranges.split(",") if x.strip()]
    by_g = []
    for lo, hi in ranges:
        sel = (G[star] >= lo) & (G[star] < hi)
        by_g.append(sc.SharedColour.measure(tt[sel], ff[sel], rr[sel], ss[sel], cc[sel], bin_days, min_epochs, t0))
    if any(lo != prev for (lo, _), (_, prev) in zip(ranges[1:], ranges[:-1], strict=True)):
        raise ValueError(f"--g-ranges {g_ranges}: not contiguous")
    table = table.with_mean_by_g([lo for lo, _ in ranges] + [ranges[-1][1]], by_g)
    table.to_npz(ctx.output_dir / "shared_colour.npz")
    checks["by_g"] = _agreement(by_g, [f"{lo}-{hi}" for lo, hi in ranges])
    checks["seconds"] = round(time.time() - t_start, 1)
    (ctx.output_dir / "checks.json").write_text(json.dumps(checks, indent=1))
    return {"stars": int(rows.size), "seconds": checks["seconds"]}


def _agreement(tables, names) -> dict:
    """Per field, the correlation and covariance of δ between every pair of ``tables``."""
    from ..star_inference.shared_colour import FIELDS
    nb = min(x.delta.shape[1] for x in tables)
    out = {}
    for i, f in enumerate(FIELDS):
        for p in range(len(tables)):
            for q in range(p + 1, len(tables)):
                a, b = tables[p].delta[i, :nb], tables[q].delta[i, :nb]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 3:
                    continue
                out[f"{f}:{names[p]}~{names[q]}"] = {
                    "corr": float(np.corrcoef(a[ok], b[ok])[0, 1]),
                    "cov": float(np.mean((a[ok] - a[ok].mean()) * (b[ok] - b[ok].mean()))), "bins": int(ok.sum())}
    return out


@task("shared-colour-giants")
def shared_colour_giants(ctx, table: str = "", lightcurves: str = "", colour_edges: str = COLOUR_EDGES,
                         min_rows: int = 20):
    """The giants' response to the shared term, by colour class (module docstring)."""
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference.evidence_pipeline import centred_rows
    from ..star_inference.shared_colour import SharedColour, response
    if not (table and lightcurves):
        raise ValueError("shared-colour-giants needs --table and --lightcurves")
    tab = SharedColour.from_npz(_path(ctx, table))
    edges = [float(v) for v in colour_edges.split(",")]
    stars = []
    for path in (p for p in lightcurves.split(",") if p.strip()):
        lcf = read_lightcurves(_path(ctx, path))
        for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
            g = lc.in_bands(("G",))
            if g.n >= min_rows:
                t, _, y, _, fov, _ = centred_rows(g)
                stars.append((float(src.bp_rp), t, y, np.asarray(fov), float(src.G)))
    out = {"giants": len(stars), "colour_edges": edges, "classes": response(stars, tab, edges, min_rows)}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "giants.json").write_text(json.dumps(out, indent=1))
    return {"giants": len(stars)}
