"""The quiet stars' noise in three parts, one G bin per task (study 124's noise-parts run; model in
``star_inference.noise_parts``).

* ``quiet-noise-parts --epochs E --flags F --instrument I --g-edges G``: index i takes G bin i of ``g_edges`` (the
  stars bluer than ``max_colour``, M dwarfs carrying a slow signal of their own), from the quiet stars' epochs E
  (``quiet-epochs``' file), the held-out sky and the stars ``quality_flags.binary_or_blend`` flags in F (a
  ``mirror-match-merge`` directory) left out, the drift of instrument I removed. The stars are split in two halves by
  a hash of the source_id (its low bits are not random); on half 0 the parts are fitted (``noise_parts.fit_parts``, at most ``max_stars`` stars and
  ``per_bin`` pairs per lag bin per star), with one slow term and with two (``slow1``, ``slow2``), each bootstrapped
  over stars (``n_boot``); on half 1 the held-out var z (``z_by_lag``) by lag, and by σ quartile and colour
  (``COLOUR_EDGES``) at short and long lags, under both, under the white part alone, and under the two error models
  the calibration is reported against: Gaia's published σ and the renormalised σ² + a(G)² (``error_models``). Writes ``bin_<i>.json``.

Symbols: ``noise_parts``'s; G_k, the bin's edges.

Reference: the DR4 book (notes/dr4_book), "The calibration run".
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..validation.held_out_sky import HELD_OUT
from .registry import task

MAX_COLOUR = 1.8         # BP − RP: redder quiet stars (M dwarfs) add a slow signal of their own (2026-12-07)
COLOUR_EDGES = (-1.0, 0.85, 1.0, 1.3, 1.8)    # the held-out check's colour bins


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


@task("quiet-noise-parts")
def quiet_noise_parts(ctx, epochs: str = "", flags: str = "", instrument: str = "", g_edges: str = "",
                      max_colour: float = MAX_COLOUR, hold_out_sky: str = HELD_OUT, max_stars: int = 4000,
                      per_bin: int = 40, n_boot: int = 8, seed: int = 0):
    """One G bin's parts and their held-out check (module docstring)."""
    from ..star_inference import noise_parts as npt
    from ..star_inference.instrument_fit import InstrumentFit
    from ..stars.quality_flags import binary_or_blend
    from ..validation.held_out_sky import leave_out
    if not (epochs and flags and instrument and g_edges):
        raise ValueError("quiet-noise-parts needs --epochs, --flags, --instrument and --g-edges")
    edges = [float(x) for x in g_edges.split(",")]
    if ctx.index >= len(edges) - 1:
        raise ValueError(f"index {ctx.index}: {len(edges) - 1} G bins")
    lo, hi = edges[ctx.index], edges[ctx.index + 1]
    t0 = time.time()
    with np.load(_path(ctx, epochs), allow_pickle=False) as f:
        sid, G, C = np.asarray(f["source_id"], np.int64), f["G"], f["bp_rp"]
        fl = binary_or_blend(sid, _path(ctx, flags))
        ok = (~leave_out(sid, hold_out_sky) & fl["matched"] & ~fl["flagged"] & (G >= lo) & (G < hi)
              & (C < max_colour))
        rows = np.flatnonzero(ok)
        y, s, m, t = (f[k][rows] for k in ("y", "sigma", "mask", "t"))
    sid, G, C = sid[rows], G[rows], C[rows]
    drift = InstrumentFit.from_npz(_path(ctx, instrument)).drift_curve()
    rng = np.random.default_rng(seed + ctx.index)
    halves = {0: [], 1: []}
    for k in range(rows.size):
        h = int((int(sid[k]) * 2654435761 >> 20) & 1)         # Knuth's multiplicative hash
        if len(halves[h]) < max_stars:
            halves[h].append(k)
    tables = {}
    for h, ks in halves.items():
        cols = [[], [], [], [], [], [], []]
        for n_star, k in enumerate(ks):
            mk = m[k]
            if mk.sum() < 30:
                continue
            tt = t[k][mk]
            yy = y[k][mk] - (drift(tt, np.zeros(tt.size, int)) if drift is not None else 0.0)
            d, v0, lag, p = npt.star_pairs(tt, yy, s[k][mk], rng, per_bin=per_bin)
            for c, v in zip(cols, (d, v0, lag, p, np.full(d.size, n_star), np.full(d.size, G[k]),
                                   np.full(d.size, C[k])), strict=True):
                c.append(v)
        tables[h] = [np.concatenate(c) for c in cols]
    read_s = time.time() - t0
    d, v0, lag, p, star = tables[0][:5]
    thetas = {f"slow{n}": npt.fit_parts(d, v0, lag, p, n_slow=n) for n in (1, 2)}
    fit_s = time.time() - t0 - read_s
    errors = {k: npt.bootstrap_parts(d, v0, lag, p, star, th, n_boot, seed + 100 + ctx.index) for k, th in thetas.items()} \
        if n_boot else {}
    hd, hv0, hlag, hp, _, hG, hC = tables[1]
    q = np.quantile(hv0, [0.25, 0.5, 0.75])
    groups = {"sigma_quartile": np.searchsorted(q, hv0),
              "colour": np.clip(np.searchsorted(COLOUR_EDGES, hC, side="right") - 1, -1, len(COLOUR_EDGES) - 2)}
    check = npt.z_by_lag(hd, hv0, hlag, hp, {**thetas, **npt.error_models(hG)}, groups)
    theta = thetas["slow1"]
    out = {"bin": ctx.index, "g_range": [lo, hi], "max_colour": max_colour, "stars_in_bin": int(rows.size),
           "stars_fitted": int(np.unique(star).size), "pairs_fitted": int(d.size),
           "stars_held_out": int(np.unique(tables[1][4]).size), "pairs_held_out": int(tables[1][0].size),
           "parts": thetas, "errors": errors, "heldout": check, "lag_edges": list(npt.LAG_EDGES),
           "colour_edges": list(COLOUR_EDGES), "sigma_quartile_edges": np.sqrt(q / 2).tolist(),
           "seconds": {"read": round(read_s, 1), "fit": round(fit_s, 1), "total": round(time.time() - t0, 1)}}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / f"bin_{ctx.index:04d}.json").write_text(json.dumps(out, indent=1))
    return {"bin": ctx.index, "stars": out["stars_fitted"], "ell": theta["ell"]}
