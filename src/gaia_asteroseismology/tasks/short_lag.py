"""The giants' own white noise from their short-lag pairs, over T1's candidates (study 124; PLAN T1.25; lab notebook A75).

The instrument fit (``instrument_fit``) learns the jitter j from quiet dwarfs and subgiants; T1's giants are redder and
many brighter, where quiet stars are few. Gaia sees a star in its two fields of view 106.5 minutes apart and again,
after the spin, 253.5 minutes later; a T1 giant's signal (days) barely changes over either lag, so the pairs' differences
are its white noise at its own G, colour and place (``instrument_fit.short_lag_pairs``, ``short_lag_jitter``):

    d = y(FoV 1) − y(FoV 2) ~ N(o_k, σ₁² + σ₂² + 2 j(λ)²),

with the outlier mixture and o_k the star's fields' offset. What the signal adds over the lag λ grows with it, so j(λ)
at the two lags gives the white noise at zero lag,

    j(0)² = j₁² − (j₂² − j₁²) λ₁ / (λ₂ − λ₁)          (the signal's variance linear in λ: exact for a random walk)
    j(0)² = j₁² − (j₂² − j₁²) λ₁² / (λ₂² − λ₁²)       (quadratic: exact for a signal smooth over hours, the oscillations);

they bracket j(0) when the signal's correlation time is long against the lags (most T1 giants); a signal decorrelating
within a few hours (granulation of the least luminous) makes both read it high,

to set beside the jitter the stage applies (``InstrumentFit.jitter``) and Gaia's reported σ.

* ``short-lag --clean C --batches B --thermometer T --instrument I``: index i of N takes clean files i, i + N, … of C;
  every star in T1's band by T (status 0, ``amortized.domain.T1``) and G range (``star_list.G_T1``) with at least
  ``min_pairs`` pairs at the short lag gives its pairs at both lags, its median reported σ and the jitter I applies.
  Writes ``short_lag_<i>.npz``: per star source_id, G, bp_rp, σ, j_applied and, per lag, the pairs (d, s²) flattened
  with each star's start and count.
* ``short-lag-summary … --from-dir D --hold-out-sky test --folds K`` (2026-12-04, Alexandre: the held-out sky is kept
  even from the noise model): the shards read from another run's stage D (``dr4-short-lag-v0/short-lag``), the stars of
  DR4's held-out sky (``rehearsal.held_out_by_sky``: the lune and the bulge wedge) dropped before anything is fitted,
  and with K the table fitted again K times, each sky sector of ``rehearsal.fold_by_sky`` left out in turn
  (``short_lag_folds.npz``: j(0) per bin per fold; the summary's largest relative departure from the full table): the
  table's stability across the sky, by cross-validation instead of a held-out set.
* ``short-lag-errors --from-dir D --from-count N --hold-out-sky test --folds K`` (the calibrated error table; T1.25 (e)):
  in each (G, colour) bin the pairs split into ``N_CELLS`` cells by the pair's reported variance σ̄² = (σ₁² + σ₂²)/2
  (quantiles), each cell's per-epoch variance measured at both lags, V(λ) = median σ̄² + j(λ)², and extrapolated to
  zero lag as j is (``zero_lag``); then per bin the line V(0) = s σ̄² + j² through its cells (weighted by their pairs):
  the error scale s and the floor j (``error_table``). No form is assumed in the cells; the line is the likelihood's
  form, and the cross-validation tests it: with K, for each sky sector the table refitted on the others and the left-out
  sector's pairs at the short lag standardised by it, (d − o_k)/√(s₁ (σ₁² + σ₂²) + 2 j₁²) (the line fitted at that lag),
  their robust width per cell (``error_folds.npz``; 1 where the model is right). Where the floor dominates (the blue
  bins), s and j trade off: each is loose, the variance they predict tight, and the pulls judge the variance. Writes
  ``error_table.npz``, ``summary.json``.
* ``instrument-errors --instrument I --errors E``: the instrument file I with the calibrated error model E
  (``InstrumentFit.with_error_model``): every star's noise s(G, colour) σ² + (j(G, colour) e^η)².
* ``instrument-giants --instrument I --table S``: the instrument file I with the giants' floor from the summary's
  table S (``InstrumentFit.with_giants``: each bin's j(0), the linear extrapolation): ``instrument.npz``, every star's
  jitter max(j₀ e^η, j_g(G, colour)), and ``summary.json`` (the floor per bin and the share of T1's stars it raises).
* ``short-lag-summary --from-stage S --from-count N``: per (G, colour) bin (``G_EDGES``, ``COLOUR_EDGES``), at most
  ``max_stars`` stars drawn at random, j at both lags with its interval and ε, j(0) both ways, the median σ and
  j_applied: ``short_lag.npz`` (the table) and ``summary.json``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lag``             λ           the pairs' separation [d]: 106.5 min (``LAGS["short"]``), 253.5 min (``"next"``)
``d``, ``s2``       d, s²       a pair's difference and its reported variance σ₁² + σ₂² [relative flux]
``j``               j(λ)        the white noise beyond σ measured at lag λ [relative flux]
``j0``              j(0)        extrapolated to zero lag (linear and quadratic)
``j_applied``       —           the instrument fit's jitter for the star
``sigma``           σ           the star's median reported error [relative flux]
``scale``           s           the reported errors' variance scale per bin (the error table)
``n_cells``         —           the cells per bin in the reported variance
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A75, "The giants' own white noise"; Chapter A46, "The giants
as their own calibrators".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task

LAGS = {"short": 106.5 / 1440.0, "next": (360.0 - 106.5) / 1440.0}
G_EDGES = (8.0, 9.5, 10.8, 11.6, 12.5, 13.0)              # 10.8 and 11.6: the gate feature's bin of its own (runbook)
COLOUR_EDGES = (1.0, 1.6, 2.0, 2.5, 3.2, 6.0)


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def star_pairs(t, y, sigma, fov) -> dict:
    """{lag name: (d, s²)} of one star's G epochs (relative flux) at each of ``LAGS``."""
    from ..star_inference.instrument_fit import short_lag_pairs
    return {name: short_lag_pairs(t, y, sigma, fov, lag) for name, lag in LAGS.items()}


def zero_lag(j1: float, j2: float) -> tuple[float, float]:
    """j(0) from j at the two lags (module docstring): (linear, quadratic); 0 where the extrapolation goes below."""
    l1, l2 = LAGS["short"], LAGS["next"]
    v1, v2 = j1**2, j2**2
    lin = v1 - (v2 - v1) * l1 / (l2 - l1)
    quad = v1 - (v2 - v1) * l1**2 / (l2**2 - l1**2)
    return float(np.sqrt(max(lin, 0.0))), float(np.sqrt(max(quad, 0.0)))


def fit_bins(stars: dict, g_edges=G_EDGES, colour_edges=COLOUR_EDGES, max_stars: int = 20000, seed: int = 0,
             min_stars: int = 20) -> dict:
    """The table (module docstring) from ``stars``: arrays G, bp_rp, sigma, j_applied and, per lag name, a list of
    (d, s²) per star."""
    from ..star_inference.instrument_fit import short_lag_jitter
    rng = np.random.default_rng(seed)
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    rows = []
    for a, b in zip(g_edges[:-1], g_edges[1:], strict=True):
        for p, q in zip(colour_edges[:-1], colour_edges[1:], strict=True):
            idx = np.flatnonzero((G >= a) & (G < b) & (c >= p) & (c < q))
            row = {"G_lo": a, "G_hi": b, "c_lo": p, "c_hi": q, "stars": int(idx.size)}
            if idx.size < min_stars:
                rows.append({**row, **{k: np.nan for k in ("j_short", "j_short_lo", "j_short_hi", "eps_short",
                                                             "j_next", "j_next_lo", "j_next_hi", "eps_next",
                                                             "j0_linear", "j0_quadratic", "sigma", "j_applied")},
                             "pairs_short": 0, "pairs_next": 0})
                continue
            if idx.size > max_stars:
                idx = np.sort(rng.choice(idx, max_stars, replace=False))
            out = {}
            for name in LAGS:
                r = short_lag_jitter([stars[name][i] for i in idx if stars[name][i][0].size >= 2])
                out.update({f"j_{name}": r["j"], f"j_{name}_lo": r["lo"], f"j_{name}_hi": r["hi"],
                            f"eps_{name}": r["eps"], f"pairs_{name}": r["pairs"]})
            lin, quad = zero_lag(out["j_short"], out["j_next"])
            rows.append({**row, **out, "used": int(idx.size), "j0_linear": lin, "j0_quadratic": quad,
                         "sigma": float(np.median(np.asarray(stars["sigma"])[idx])),
                         "j_applied": float(np.nanmedian(np.asarray(stars["j_applied"], float)[idx]))})
    keys = sorted({k for r in rows for k in r})
    return {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}


@task("short-lag")
def short_lag(ctx, clean: str = "", batches: int = 0, thermometer: str = "", instrument: str = "",
              min_pairs: int = 3):
    """This index's clean files: every T1 star's short-lag pairs (module docstring)."""
    from ..amortized.domain import T1
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference.instrument_fit import InstrumentFit
    from ..stars.star_list import G_T1
    from .epoch_files import clean_file_of
    if not clean or batches <= 0 or not thermometer or not instrument:
        raise ValueError("short-lag needs --clean, --batches, --thermometer and --instrument")
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        ok = np.asarray(f["status"]) == 0
        inside = ok & T1.inside(np.asarray(f["ell"], float), 10 ** np.asarray(f["tau"], float))
        band = set(np.asarray(f["source_id"], np.int64)[inside].tolist())
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    rec = {k: [] for k in ("source_id", "G", "bp_rp", "sigma", "j_applied")}
    flat = {name: {"d": [], "s2": [], "count": []} for name in LAGS}
    counts = {"files": 0, "stars": 0, "outside": 0, "few_pairs": 0, "kept": 0}
    for k in range(ctx.index, batches, ctx.count):
        path = clean_file_of(_path(ctx, clean), k)
        if path is None:
            continue
        counts["files"] += 1
        lcf = read_lightcurves(path)
        for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
            counts["stars"] += 1
            if int(src.source_id) not in band or not (G_T1[0] <= src.G <= G_T1[1]):
                counts["outside"] += 1
                continue
            g = lc.in_band("G").to("relative_flux")
            if g.epochs.fov is None:
                raise ValueError(f"{path}: no field of view per epoch (the short-lag pairs need it)")
            y = np.asarray(g.value, float)
            y = y / np.median(y) - 1.0 if np.median(y) > 0.5 else y      # relative flux about 0
            pairs = star_pairs(g.epochs.t, y, np.asarray(g.error, float), g.epochs.fov)
            if pairs["short"][0].size < min_pairs:
                counts["few_pairs"] += 1
                continue
            counts["kept"] += 1
            try:
                jit = float(fitted.jitter(src.source_id, src.G, src.bp_rp)[0])
            except ValueError:
                jit = np.nan
            for name, v in (("source_id", int(src.source_id)), ("G", src.G), ("bp_rp", src.bp_rp),
                            ("sigma", float(np.median(g.error))), ("j_applied", jit)):
                rec[name].append(v)
            for name, (d, s2) in pairs.items():
                flat[name]["d"].append(d)
                flat[name]["s2"].append(s2)
                flat[name]["count"].append(d.size)
    out = {k: np.asarray(v) for k, v in rec.items()}
    for name, f in flat.items():
        cnt = np.asarray(f["count"], np.int64)
        out[f"{name}_count"] = cnt
        out[f"{name}_start"] = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64) if cnt.size else cnt
        out[f"{name}_d"] = np.concatenate(f["d"]) if f["d"] else np.zeros(0)
        out[f"{name}_s2"] = np.concatenate(f["s2"]) if f["s2"] else np.zeros(0)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / f"short_lag_{ctx.index:04d}.part.npz"
    np.savez(part, **out)
    part.replace(ctx.output_dir / f"short_lag_{ctx.index:04d}.npz")
    return counts


def read_shards(paths) -> dict:
    """The shards' stars as ``fit_bins`` takes them."""
    stars = {k: [] for k in ("source_id", "G", "bp_rp", "sigma", "j_applied")}
    pairs = {name: [] for name in LAGS}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for k in stars:
                stars[k].append(z[k])
            for name in LAGS:
                d, s2, st, ct = (z[f"{name}_{x}"] for x in ("d", "s2", "start", "count"))
                pairs[name].extend((d[a:a + n], s2[a:a + n]) for a, n in zip(st, ct, strict=True))
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in stars.items()}
    out.update(pairs)
    return out


@task("short-lag-summary")
def short_lag_summary(ctx, from_stage: str = "short-lag", from_count: int = 0, max_stars: int = 20000,
                      from_dir: str = "", hold_out_sky: str = "", folds: int = 0):
    """The shards into the table (module docstring); with ``from_dir``, another run's shards; with ``hold_out_sky``,
    those stars dropped first; with ``folds``, the table refitted with each sky sector left out."""
    from .rehearsal import fold_by_sky, held_out_by_sky
    from .runner import missing_indices
    if from_count < 1:
        raise ValueError("short-lag-summary needs --from-count")
    if from_dir:
        stage_dir = _path(ctx, from_dir)
        missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    else:
        stage_dir = ctx.stage_dir(from_stage)
        missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    stars = read_shards([stage_dir / f"short_lag_{i:04d}.npz" for i in range(from_count)])
    n_read = int(stars["G"].size)
    if hold_out_sky:
        keep = ~held_out_by_sky(np.asarray(stars["source_id"], np.int64), hold_out_sky)
        stars = subset(stars, keep)
    table = fit_bins(stars, max_stars=max_stars)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "short_lag.npz", **table)
    summary = {"stars_read": n_read, "stars": int(stars["G"].size), "held_out_dropped": n_read - int(stars["G"].size),
               "bins": int(table["stars"].size), "fitted_bins": int(np.isfinite(table["j_short"]).sum())}
    if folds:
        fold = fold_by_sky(np.asarray(stars["source_id"], np.int64), folds)
        j0 = np.full((folds, table["stars"].size), np.nan)
        for k in range(folds):
            t = fit_bins(subset(stars, fold != k), max_stars=max_stars)
            j0[k] = t["j0_linear"]
        np.savez(ctx.output_dir / "short_lag_folds.npz", j0_linear=j0, fold_stars=np.bincount(fold[fold >= 0],
                                                                                             minlength=folds))
        ref = table["j0_linear"]
        ok = np.isfinite(ref) & (ref > 0)
        dev = np.abs(j0[:, ok] / ref[ok] - 1.0)
        summary.update({"folds": folds, "fold_max_relative_departure": float(np.nanmax(dev)) if dev.size else None,
                        "fold_median_relative_departure": float(np.nanmedian(dev)) if dev.size else None})
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


def subset(stars: dict, keep) -> dict:
    """The stars ``keep`` selects (``read_shards``'s layout: arrays and per-lag lists)."""
    keep = np.asarray(keep, bool)
    idx = np.flatnonzero(keep)
    return {k: (np.asarray(v)[keep] if not isinstance(v, list) else [v[i] for i in idx]) for k, v in stars.items()}


def giant_table(table: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(G edges, colour edges, j(0) on them) from the summary's flat table (``fit_bins``)."""
    ge = np.unique(np.concatenate([table["G_lo"], table["G_hi"]]))
    ce = np.unique(np.concatenate([table["c_lo"], table["c_hi"]]))
    j = np.full((ge.size - 1, ce.size - 1), np.nan)
    for a, b, v in zip(table["G_lo"], table["c_lo"], table["j0_linear"], strict=True):
        j[np.searchsorted(ge, a), np.searchsorted(ce, b)] = v
    return ge, ce, j


@task("instrument-giants")
def instrument_giants(ctx, instrument: str = "", table: str = ""):
    """The instrument with the giants' floor (module docstring)."""
    from ..star_inference.instrument_fit import InstrumentFit
    if not instrument or not table:
        raise ValueError("instrument-giants needs --instrument and --table")
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    with np.load(_path(ctx, table), allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    ge, ce, j = giant_table(t)
    floored = fitted.with_giants(ge, ce, j)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "instrument.part.npz"
    floored.to_npz(part)
    part.replace(ctx.output_dir / "instrument.npz")
    summary = {"g_edges": ge.tolist(), "colour_edges": ce.tolist(), "giant_j0_ppt": np.round(1e3 * j, 3).tolist()}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"bins": int(np.isfinite(j).sum())}


N_CELLS = 5


def _cell_variance(pairs_by_star, which, lag_name):
    """One cell's per-epoch variance at a lag: (median σ̄², j², pairs). Each star's fields' offset is its mean over
    all its pairs at that lag (a star has ~3 pairs in a cell: centring on those few biases the variance; a median's
    centring shrinks the residuals more than √(n/(n − 1)) restores; 2026-12-04), its residuals scaled by √(n/(n − 1)); the cell's residuals are then pooled as one sample and its total
    variance fitted with the outlier mixture, every pair given the cell's median reported variance (no form assumed:
    with each pair's own s², a scale ≠ 1 would bias j through the weights)."""
    from ..star_inference.instrument_fit import short_lag_jitter
    res, s2s = [], []
    for (d, s2), m in zip(pairs_by_star[lag_name], which[lag_name], strict=True):
        if d.size < 3 or not m.any():
            continue
        r = (d - np.mean(d)) * np.sqrt(d.size / (d.size - 1.0))      # the mean's exact correction (the median's is not)
        res.append(r[m])
        s2s.append(s2[m])
    if not res:
        return np.nan, np.nan, 0
    r, s2 = np.concatenate(res), np.concatenate(s2s)
    med = float(np.median(s2))
    pooled = np.concatenate([r, -r])          # one sample of median ~0, so the fitter's own centring removes nothing
    fit = short_lag_jitter([(pooled, np.full(pooled.size, med))], interval=False)
    return med / 2.0, float(fit["j"] ** 2), int(r.size)


def error_table(stars: dict, g_edges=G_EDGES, colour_edges=COLOUR_EDGES, n_cells: int = N_CELLS,
                max_stars: int = 3000, seed: int = 0, min_pairs: int = 200, edges_from: dict | None = None) -> dict:
    """The calibrated error table (module docstring): per bin and cell, median σ̄², V at both lags and V(0); per bin
    the line's s and j at zero lag and at the short lag, and the cells' edges in σ̄² (``edges_from``: another table's
    edges, for a fold scored against its training table)."""
    rng = np.random.default_rng(seed)
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    nG, nC = len(g_edges) - 1, len(colour_edges) - 1
    out = {k: np.full((nG, nC, n_cells), np.nan) for k in ("sig2", "v_short", "v_next", "v0", "pairs")}
    out.update({k: np.full((nG, nC), np.nan) for k in ("scale", "floor", "scale_short", "floor_short")})
    out["cell_edges"] = np.full((nG, nC, n_cells + 1), np.nan)
    for gi, (a, b) in enumerate(zip(g_edges[:-1], g_edges[1:], strict=True)):
        for ci, (p, q) in enumerate(zip(colour_edges[:-1], colour_edges[1:], strict=True)):
            idx = np.flatnonzero((G >= a) & (G < b) & (c >= p) & (c < q))
            if idx.size > max_stars:
                idx = np.sort(rng.choice(idx, max_stars, replace=False))
            if idx.size < 20:
                continue
            sub = {name: [stars[name][i] for i in idx] for name in LAGS}
            all_s2 = np.concatenate([s2 for _, s2 in sub["short"]]) / 2.0
            if all_s2.size < min_pairs * n_cells:
                continue
            edges = (edges_from["cell_edges"][gi, ci] if edges_from is not None
                     else np.quantile(all_s2, np.linspace(0, 1, n_cells + 1)))
            if not np.all(np.isfinite(edges)):
                continue
            out["cell_edges"][gi, ci] = edges
            for k in range(n_cells):
                lo, hi = edges[k], edges[k + 1] if k < n_cells - 1 else np.inf
                which = {name: [((s2 / 2.0) >= lo) & ((s2 / 2.0) < hi) for _, s2 in sub[name]] for name in LAGS}
                sig2, j2s, n = _cell_variance(sub, which, "short")
                _, j2n, _ = _cell_variance(sub, which, "next")
                if n < min_pairs or not (np.isfinite(j2s) and np.isfinite(j2n)):
                    continue
                lin, _ = zero_lag(np.sqrt(j2s), np.sqrt(j2n))
                out["sig2"][gi, ci, k], out["pairs"][gi, ci, k] = sig2, n
                out["v_short"][gi, ci, k], out["v_next"][gi, ci, k] = sig2 + j2s, sig2 + j2n
                out["v0"][gi, ci, k] = sig2 + lin**2
            for key, s_key, f_key in (("v0", "scale", "floor"), ("v_short", "scale_short", "floor_short")):
                x, y, w = out["sig2"][gi, ci], out[key][gi, ci], out["pairs"][gi, ci]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 3:
                    slope, icpt = np.polyfit(x[ok], y[ok], 1, w=np.sqrt(w[ok]))
                    out[s_key][gi, ci] = slope
                    out[f_key][gi, ci] = np.sqrt(max(icpt, 0.0))
    out["g_edges"], out["colour_edges"] = np.asarray(g_edges, float), np.asarray(colour_edges, float)
    return out


def fold_pulls(stars: dict, table: dict, n_cells: int = N_CELLS) -> np.ndarray:
    """The robust width of a sample's short-lag pulls in each (G, colour, cell), against a table fitted without it:
    (d − o_k) / √(s₁ (σ₁² + σ₂²) + 2 j₁²), s₁ and j₁ the table's line at the short lag, o_k the star's mean difference
    (its residuals scaled by √(n/(n − 1))) (module docstring)."""
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    ge, ce = table["g_edges"], table["colour_edges"]
    nG, nC = len(ge) - 1, len(ce) - 1
    acc = [[[[] for _ in range(n_cells)] for _ in range(nC)] for _ in range(nG)]
    gi = np.searchsorted(ge, G, side="right") - 1
    ci = np.searchsorted(ce, c, side="right") - 1
    for i, (d, s2) in enumerate(stars["short"]):
        g, k = gi[i], ci[i]
        if not (0 <= g < nG and 0 <= k < nC) or d.size < 2 or not np.isfinite(table["scale_short"][g, k]):
            continue
        r = (d - np.mean(d)) * np.sqrt(d.size / (d.size - 1.0))     # the star's offset, its exact correction
        pull = r / np.sqrt(table["scale_short"][g, k] * s2 + 2 * table["floor_short"][g, k] ** 2)
        cell = np.clip(np.searchsorted(table["cell_edges"][g, k], s2 / 2.0, side="right") - 1, 0, n_cells - 1)
        for m in range(n_cells):
            acc[g][k][m].extend(pull[cell == m].tolist())
    width = np.full((nG, nC, n_cells), np.nan)
    for g in range(nG):
        for k in range(nC):
            for m in range(n_cells):
                v = np.asarray(acc[g][k][m])
                if v.size >= 50:
                    width[g, k, m] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return width


@task("short-lag-errors")
def short_lag_errors(ctx, from_dir: str = "", from_count: int = 0, hold_out_sky: str = "", folds: int = 0,
                     n_cells: int = N_CELLS, max_stars: int = 3000):
    """The calibrated error table and its cross-validation (module docstring)."""
    from .rehearsal import fold_by_sky, held_out_by_sky
    from .runner import missing_indices
    if not from_dir or from_count < 1:
        raise ValueError("short-lag-errors needs --from-dir and --from-count")
    stage_dir = _path(ctx, from_dir)
    missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    stars = read_shards([stage_dir / f"short_lag_{i:04d}.npz" for i in range(from_count)])
    n_read = int(stars["G"].size)
    if hold_out_sky:
        stars = subset(stars, ~held_out_by_sky(np.asarray(stars["source_id"], np.int64), hold_out_sky))
    table = error_table(stars, n_cells=n_cells, max_stars=max_stars)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "error_table.npz", **table)
    summary = {"stars_read": n_read, "stars": int(stars["G"].size), "held_out_dropped": n_read - int(stars["G"].size),
               "fitted_bins": int(np.isfinite(table["scale"]).sum()),
               "scale": np.round(table["scale"], 3).tolist(), "floor_ppt": np.round(1e3 * table["floor"], 3).tolist()}
    if folds:
        fold = fold_by_sky(np.asarray(stars["source_id"], np.int64), folds)
        widths = np.full((folds, *table["v0"].shape), np.nan)
        for k in range(folds):
            train = error_table(subset(stars, fold != k), n_cells=n_cells, max_stars=max_stars,
                                edges_from=table)
            widths[k] = fold_pulls(subset(stars, fold == k), train, n_cells)
        np.savez(ctx.output_dir / "error_folds.npz", width=widths)
        ok = np.isfinite(widths)
        summary.update({"folds": folds, "pull_width_median": float(np.median(widths[ok])) if ok.any() else None,
                        "pull_width_5_95": np.round(np.percentile(widths[ok], [5, 95]), 3).tolist() if ok.any()
                        else None})
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("scale", "floor_ppt")}), flush=True)
    return {k: v for k, v in summary.items() if k not in ("scale", "floor_ppt")}


@task("instrument-errors")
def instrument_errors(ctx, instrument: str = "", errors: str = ""):
    """The instrument with the calibrated error model (module docstring)."""
    from ..star_inference.instrument_fit import InstrumentFit
    if not instrument or not errors:
        raise ValueError("instrument-errors needs --instrument and --errors")
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    with np.load(_path(ctx, errors), allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    model = fitted.with_error_model(t["g_edges"], t["colour_edges"], t["scale"], t["floor"])
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "instrument.part.npz"
    model.to_npz(part)
    part.replace(ctx.output_dir / "instrument.npz")
    return {"bins": int(np.isfinite(t["scale"]).sum())}
