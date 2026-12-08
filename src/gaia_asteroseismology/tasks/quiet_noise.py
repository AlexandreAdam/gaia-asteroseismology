"""The quiet stars' noise in three parts, one G bin per task (study 124's noise-parts run; model in
``star_inference.noise_parts``).

* ``quiet-noise-parts --epochs E --flags F --instrument I --g-edges G [--bins B]``: index i takes G bin i of ``g_edges``
  (or the i-th of the comma-separated bins B, to rerun some) (the
  stars bluer than ``max_colour``, M dwarfs carrying a slow signal of their own, and not bluer than ``min_colour``: a
  colour bin, to test whether the parts depend on colour, 2026-12-08), from the quiet stars' epochs E
  (``quiet-epochs``' file), the held-out sky and the stars ``quality_flags.binary_or_blend`` flags in F (a
  ``mirror-match-merge`` directory) left out, the epochs in the common windows ``windows`` dropped (the quiet epochs
  file keeps them: 1.4 % of its epochs; v0 of the run did not drop them), the drift of instrument I removed. The stars are split in two halves by
  a hash of the source_id (its low bits are not random); on half 0 the parts are fitted (``noise_parts.fit_parts``, at most ``max_stars`` stars and
  ``per_bin`` pairs per lag bin per star), with one slow term and with two (``slow1``, ``slow2``), the first bootstrapped
  over stars (the second, degenerate in every bin of v0, at its point only) (``n_boot``; ``bin_<i>.json`` is written once the fits and the check are done and again after each
  bootstrap draw, so a task that runs out of time keeps them, ``boot_draws`` saying how many); on half 1 the held-out var z (``z_by_lag``) by lag, and by σ quartile and colour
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

from ..observations.common_dimming import CURRENT_WINDOWS
from ..validation.held_out_sky import HELD_OUT
from .registry import task

MAX_COLOUR = 1.8         # BP − RP: redder quiet stars (M dwarfs) add a slow signal of their own (2026-12-07)
MIN_COLOUR = -10.0       # BP − RP: no lower bound unless a colour bin is asked for
COLOUR_EDGES = (-1.0, 0.85, 1.0, 1.3, 1.8)    # the held-out check's colour bins


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def bin_tables(epochs, flags, instrument, lo: float, hi: float, b: int, max_colour: float = MAX_COLOUR,
               hold_out_sky: str = HELD_OUT, max_stars: int = 4000, per_bin: int = 40, seed: int = 0,
               windows: str = CURRENT_WINDOWS, min_colour: float = MIN_COLOUR):
    """G bin b's pairs (module docstring), the two halves' tables: difference, σ_i² + σ_j², lag, p_×, star, G and
    colour per pair; deterministic in ``seed`` + b, so a reader rebuilds the held-out half a task judged. The epochs in
    ``windows``' common windows are dropped (``observations.common_dimming``; the quiet epochs file keeps them; "kept"
    keeps them). Returns the bin's star count and {0: the fitted half, 1: the held-out half}."""
    from ..observations.common_dimming import KEPT, in_common_windows
    from ..star_inference import noise_parts as npt
    from ..star_inference.instrument_fit import InstrumentFit
    from ..stars.quality_flags import binary_or_blend
    from ..validation.held_out_sky import leave_out
    with np.load(epochs, allow_pickle=False) as f:
        sid, G, C = np.asarray(f["source_id"], np.int64), f["G"], f["bp_rp"]
        fl = binary_or_blend(sid, flags)
        ok = (~leave_out(sid, hold_out_sky) & fl["matched"] & ~fl["flagged"] & (G >= lo) & (G < hi)
              & (C < max_colour) & (C >= min_colour))
        rows = np.flatnonzero(ok)
        y, s, m, t = (f[k][rows] for k in ("y", "sigma", "mask", "t"))
    sid, G, C = sid[rows], G[rows], C[rows]
    drift = InstrumentFit.from_npz(instrument).drift_curve()
    rng = np.random.default_rng(seed + b)
    halves = {0: [], 1: []}
    for k in range(rows.size):
        h = int((int(sid[k]) * 2654435761 >> 20) & 1)         # Knuth's multiplicative hash
        if len(halves[h]) < max_stars:
            halves[h].append(k)
    tables = {}
    for h, ks in halves.items():
        cols = [[], [], [], [], [], [], []]
        for n_star, k in enumerate(ks):
            mk = m[k] if windows in ("", KEPT) else m[k] & ~in_common_windows(t[k], windows)
            if mk.sum() < 30:
                continue
            tt = t[k][mk]
            yy = y[k][mk] - (drift(tt, np.zeros(tt.size, int)) if drift is not None else 0.0)
            d, v0, lag, p = npt.star_pairs(tt, yy, s[k][mk], rng, per_bin=per_bin)
            for c, v in zip(cols, (d, v0, lag, p, np.full(d.size, n_star), np.full(d.size, G[k]),
                                   np.full(d.size, C[k])), strict=True):
                c.append(v)
        tables[h] = [np.concatenate(c) for c in cols]
    return int(rows.size), tables


def heldout_check(tables, thetas: dict):
    """The held-out half's check (``noise_parts.z_by_lag``) under ``thetas`` and the two error models, by lag, and by
    σ quartile and colour (``COLOUR_EDGES``) at short and long lags; returns it and the σ quartiles' edges."""
    from ..star_inference import noise_parts as npt
    hd, hv0, hlag, hp, _, hG, hC = tables[1]
    q = np.quantile(hv0, [0.25, 0.5, 0.75])
    groups = {"sigma_quartile": np.searchsorted(q, hv0),
              "colour": np.clip(np.searchsorted(COLOUR_EDGES, hC, side="right") - 1, -1, len(COLOUR_EDGES) - 2)}
    return npt.z_by_lag(hd, hv0, hlag, hp, {**thetas, **npt.error_models(hG)}, groups), np.sqrt(q / 2).tolist()


@task("quiet-noise-parts")
def quiet_noise_parts(ctx, epochs: str = "", flags: str = "", instrument: str = "", g_edges: str = "",
                      max_colour: float = MAX_COLOUR, hold_out_sky: str = HELD_OUT, max_stars: int = 4000,
                      per_bin: int = 40, n_boot: int = 8, seed: int = 0, bins: str = "",
                      windows: str = CURRENT_WINDOWS, min_colour: float = MIN_COLOUR):
    """One G bin's parts and their held-out check (module docstring)."""
    from ..star_inference import noise_parts as npt
    if not (epochs and flags and instrument and g_edges):
        raise ValueError("quiet-noise-parts needs --epochs, --flags, --instrument and --g-edges")
    edges = [float(x) for x in g_edges.split(",")]
    chosen = [int(b) for b in bins.split(",")] if bins else list(range(len(edges) - 1))
    if ctx.index >= len(chosen) or chosen[ctx.index] >= len(edges) - 1:
        raise ValueError(f"index {ctx.index}: bins {chosen} of {len(edges) - 1}")
    b = chosen[ctx.index]
    lo, hi = edges[b], edges[b + 1]
    t0 = time.time()
    n_in_bin, tables = bin_tables(_path(ctx, epochs), _path(ctx, flags), _path(ctx, instrument), lo, hi, b,
                                  max_colour=max_colour, hold_out_sky=hold_out_sky, max_stars=max_stars,
                                  per_bin=per_bin, seed=seed, windows=windows, min_colour=min_colour)
    read_s = time.time() - t0
    d, v0, lag, p, star = tables[0][:5]
    thetas = {f"slow{n}": npt.fit_parts(d, v0, lag, p, n_slow=n) for n in (1, 2)}
    fit_s = time.time() - t0 - read_s
    check, q_edges = heldout_check(tables, thetas)
    theta = thetas["slow1"]
    out = {"bin": b, "g_range": [lo, hi], "max_colour": max_colour, "min_colour": min_colour, "windows_dropped": windows, "stars_in_bin": n_in_bin,
           "stars_fitted": int(np.unique(star).size), "pairs_fitted": int(d.size),
           "stars_held_out": int(np.unique(tables[1][4]).size), "pairs_held_out": int(tables[1][0].size),
           "parts": thetas, "errors": {}, "boot_draws": 0, "heldout": check, "lag_edges": list(npt.LAG_EDGES),
           "colour_edges": list(COLOUR_EDGES), "sigma_quartile_edges": q_edges,
           "seconds": {"read": round(read_s, 1), "fit": round(fit_s, 1), "total": round(time.time() - t0, 1)}}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    path = ctx.output_dir / f"bin_{b:04d}.json"
    path.write_text(json.dumps(out, indent=1))          # the fit and its check first: a timeout keeps them
    boot_rng = np.random.default_rng(seed + 100 + b)
    draws = {"slow1": []}           # the two-term fit is degenerate in every bin (κ₂ → 0 or ℓ at a bound): its point only
    for _ in range(n_boot):                              # then the bootstrap, the file rewritten after each draw
        for k in draws:
            draws[k].append(npt.bootstrap_draw(d, v0, lag, p, star, thetas[k], boot_rng))
        out.update(errors={k: npt.spread(v) for k, v in draws.items()}, boot_draws=len(draws["slow1"]))
        out["seconds"]["total"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(out, indent=1))
    return {"bin": b, "stars": out["stars_fitted"], "ell": theta["ell"]}
