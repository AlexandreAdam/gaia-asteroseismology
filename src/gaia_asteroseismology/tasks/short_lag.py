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
  every star in T1's band by T (status 0) and G range (``stars.selection.T1``) with at least
  ``min_pairs`` pairs at the short lag gives its pairs at both lags, its median reported σ and the jitter I applies.
  Writes ``short_lag_<i>.npz``: per star source_id, G, bp_rp, σ, j_applied and, per lag, the pairs (d, s²) flattened
  with each star's start and count; since 2026-12-05 also each pair's two epochs' own reported error, time, scan
  angle ψ, flag and transit id (``<lag>_sigma1``, ``<lag>_sigma2``, …, 1 for FoV 1's epoch, 2 for FoV 2's;
  ``star_pair_epochs``), for the per-epoch noise fit (design ``giants_noise_v2.md``: is σ informative epoch by
  epoch, within a star, and does the white noise follow the scan angle, the field or the flags?). ``read_pair_rows``
  reads them as one table.
* ``short-lag-summary … --from-dir D --hold-out-sky test --folds K`` (2026-12-04, Alexandre: the held-out sky is kept
  even from the noise model): the shards read from another run's stage D (``dr4-short-lag-v0/short-lag``), the stars of
  DR4's held-out sky (``held_out_sky.held_out_by_sky``: the lune and the bulge wedge) dropped before anything is fitted
  (the default of all three summaries, ``held_out_sky.HELD_OUT``; ``none`` takes every star, T1.28 R1),
  and with K the table fitted again K times, each fold of ``held_out_sky.fold_by_sky`` left out in turn
  (``short_lag_folds.npz``: j(0) per bin per fold; the summary's largest relative departure from the full table): the
  table's stability across the sky, by cross-validation instead of a held-out set.
* ``short-lag-errors --from-dir D --from-count N --hold-out-sky test --folds K [--instrument I]`` (the giants' noise curves; T1.25 (e)):
  in each (G, colour) bin the pairs split into ``N_CELLS`` = 8 cells by the pair's reported variance
  σ̄² = (σ₁² + σ₂²)/2 (quantiles ``QUANTILES``, finer in the tail), each cell's per-epoch variance measured at both lags,
  V(λ) = median σ̄² + j(λ)², and extrapolated to zero lag as j is (``zero_lag``). Each bin's **noise curve** is then its
  cells' variance against σ̄, log-linear between them and along the end segments beyond, on the common grid
  ``CURVE_LOG_SIGMA`` (``curve_on_grid``): at zero lag (the model) and at the short lag (its test). No form is assumed;
  the cross-validation judges it: with K, for each fold the table refitted on the others and the left-out
  fold's pairs at the short lag standardised by its short-lag curve, (d − o_k)/√(2 v₁(σ̄)), their robust width per
  cell (``error_folds.npz``; 1 where the curve is right). The line s σ̄² + j² through the cells is kept as a record (it
  failed: its top cell drags it steep, 2026-12-04). Writes ``error_table.npz``, ``summary.json``.
* ``short-lag-luminosity --from-dir D --from-count N --thermometer T --hold-out-sky test`` (study 124's experiment 1,
  2026-12-04: is the white noise the instrument's?): at fixed G and colour the instrument sees the same thing (the
  same brightness, the same spectrum on the detector); stars of the same G and colour but different luminosity
  (nearer and fainter, or farther and brighter) differ only in their physics. In each (G, colour) bin the stars split
  into ``N_LUMINOSITY`` quantiles of ℓ (thermometer T's, status 0), and j at both lags and at zero lag fitted in each,
  with its profile interval (``fit_by_luminosity``). If the white noise is the instrument's, j(0) does not change with ℓ
  within a bin; a trend is the stars' share. Writes ``short_lag_luminosity.npz`` and ``summary.json`` (per bin the
  trend, d ln j(0)/dℓ, and its error from the quantiles' intervals).
* ``instrument-errors --instrument I --errors E [--drift D]``: the instrument file I with the noise curves E
  (``InstrumentFit.with_noise_curves``): every star's per-epoch variance v(σ), its bin's curve at zero lag, with the
  sky term on it where E holds ``sky_j2`` (``short-lag-errors --instrument``, or study 124's noise-scale table); with D,
  D's drift in place of I's (``InstrumentFit.with_drift``; the drift the quiet stars' noise model was fitted around).
* ``instrument-giants --instrument I --table S``: the instrument file I with the giants' floor from the summary's
  table S (``InstrumentFit.with_giants``: each bin's j(0), the linear extrapolation): ``instrument.npz``, every star's
  jitter max(j₀ e^η, j_g(G, colour)), and ``summary.json`` (the floor per bin and the share of T1's stars it raises).
  With ``--from-instrument F`` in place of ``--table``, F's floor (``giant_j0`` on its edges) is copied (study 131's
  giants' floor check: the floor the simulated survey planted).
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
``sigma1``, ``2``   σ₁, σ₂      a pair's FoV 1 and FoV 2 epoch's own reported error [relative flux]
``psi1``, ``2``     ψ₁, ψ₂      the two epochs' scan angles [rad]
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

from ..validation.held_out_sky import HELD_OUT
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


EPOCH_COLUMNS = ("sigma", "t", "psi", "flag", "transit")     # kept per epoch of a pair: 1 = FoV 1's, 2 = FoV 2's


def star_pair_epochs(t, fov, sigma, psi=None, flag=None, transit=None) -> dict:
    """{lag name: {column + "1"/"2": each pair's FoV 1 and FoV 2 epoch's value}} of one star's G epochs, in the order
    of ``star_pairs``' pairs (``instrument_fit.short_lag_pair_epochs``): the reported error σ (relative flux), the time,
    the scan angle ψ (NaN if absent), the epoch's flag and transit id (−1 if absent); σ and ψ in float32."""
    from ..star_inference.instrument_fit import short_lag_pair_epochs
    n = len(t)
    cols = {"sigma": np.asarray(sigma, np.float32), "t": np.asarray(t, float),      # compact: ~56 bytes a pair
            "psi": np.full(n, np.nan, np.float32) if psi is None else np.asarray(psi, np.float32),
            "flag": np.full(n, -1, np.int32) if flag is None else np.asarray(flag, np.int32),
            "transit": np.full(n, -1, np.int64) if transit is None else np.asarray(transit, np.int64)}
    out = {}
    for name, lag in LAGS.items():
        i1, i2 = short_lag_pair_epochs(t, fov, lag)
        out[name] = {f"{c}{e}": cols[c][i] for c in EPOCH_COLUMNS for e, i in (("1", i1), ("2", i2))}
    return out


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
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference.instrument_fit import InstrumentFit
    from ..stars.selection import T1
    from .epoch_files import clean_file_of
    if not clean or batches <= 0 or not thermometer or not instrument:
        raise ValueError("short-lag needs --clean, --batches, --thermometer and --instrument")
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        ok = np.asarray(f["status"]) == 0
        inside = ok & T1.inside(np.asarray(f["ell"], float), 10 ** np.asarray(f["tau"], float))
        band = set(np.asarray(f["source_id"], np.int64)[inside].tolist())
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    rec = {k: [] for k in ("source_id", "G", "bp_rp", "sigma", "j_applied")}
    per = [f"{c}{e}" for c in EPOCH_COLUMNS for e in "12"]
    flat = {name: {"d": [], "s2": [], "count": [], **{c: [] for c in per}} for name in LAGS}
    counts = {"files": 0, "stars": 0, "outside": 0, "few_pairs": 0, "kept": 0}
    for k in range(ctx.index, batches, ctx.count):
        path = clean_file_of(_path(ctx, clean), k)
        if path is None:
            continue
        counts["files"] += 1
        lcf = read_lightcurves(path)
        for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
            counts["stars"] += 1
            if int(src.source_id) not in band or not T1.in_g(src.G):
                counts["outside"] += 1
                continue
            g = lc.in_band("G").to("relative_flux")
            if g.epochs.fov is None:
                raise ValueError(f"{path}: no field of view per epoch (the short-lag pairs need it)")
            y = np.asarray(g.value, float)
            y = y / np.median(y) - 1.0 if np.median(y) > 0.5 else y      # relative flux about 0
            err = np.asarray(g.error, float)
            pairs = star_pairs(g.epochs.t, y, err, g.epochs.fov)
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
            epochs = star_pair_epochs(g.epochs.t, g.epochs.fov, err, g.epochs.psi, g.flag, g.transit_id)
            for name, (d, s2) in pairs.items():
                flat[name]["d"].append(d)
                flat[name]["s2"].append(s2)
                flat[name]["count"].append(d.size)
                for c in per:
                    flat[name][c].append(epochs[name][c])
    out = {k: np.asarray(v) for k, v in rec.items()}
    for name, f in flat.items():
        cnt = np.asarray(f["count"], np.int64)
        out[f"{name}_count"] = cnt
        out[f"{name}_start"] = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64) if cnt.size else cnt
        out[f"{name}_d"] = np.concatenate(f["d"]) if f["d"] else np.zeros(0)
        out[f"{name}_s2"] = np.concatenate(f["s2"]) if f["s2"] else np.zeros(0)
        for c in per:
            out[f"{name}_{c}"] = np.concatenate(f[c]) if f[c] else np.zeros(0)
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


def read_pair_rows(paths, lag: str = "short") -> dict:
    """The shards' pairs at ``lag`` as one flat table, one row per pair (the per-epoch noise fit, design
    ``giants_noise_v2.md``): each pair's star (its index into the stars, and source_id, G, bp_rp), d, and each
    epoch's ``EPOCH_COLUMNS`` (1: FoV 1's epoch, 2: FoV 2's). Raises on shards written before the epochs were kept
    (2026-12-05)."""
    rows, star = {}, {k: [] for k in ("source_id", "G", "bp_rp")}
    cols = ["d"] + [f"{c}{e}" for c in EPOCH_COLUMNS for e in "12"]
    offset = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if f"{lag}_sigma1" not in z.files:
                raise ValueError(f"{p}: no per-epoch columns (a shard from before 2026-12-05): rerun short-lag")
            for k in star:
                star[k].append(z[k])
            n = z[f"{lag}_count"]
            rows.setdefault("star", []).append(offset + np.repeat(np.arange(n.size), n))
            for c in cols:
                rows.setdefault(c, []).append(z[f"{lag}_{c}"])
            offset += n.size
    out = {k: np.concatenate(v) for k, v in rows.items()} if rows else {}
    out.update({k: np.concatenate(v) for k, v in star.items()} if star["G"] else {})
    return out


@task("short-lag-summary")
def short_lag_summary(ctx, from_stage: str = "short-lag", from_count: int = 0, max_stars: int = 20000,
                      from_dir: str = "", hold_out_sky: str = HELD_OUT, folds: int = 0):
    """The shards into the table (module docstring); with ``from_dir``, another run's shards; with ``hold_out_sky``,
    those stars dropped first (``held_out_sky.leave_out``); with ``folds``, the table refitted with each fold left
    out."""
    from ..validation.held_out_sky import fold_by_sky, leave_out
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
    stars = subset(stars, ~leave_out(stars["source_id"], hold_out_sky))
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
def instrument_giants(ctx, instrument: str = "", table: str = "", from_instrument: str = ""):
    """The instrument with the giants' floor (module docstring): from the summary's table (``table``), or copied from
    another instrument file's floor (``from_instrument``; the method ladder's check with the floor its survey planted)."""
    from ..star_inference.instrument_fit import InstrumentFit
    if not instrument or bool(table) == bool(from_instrument):
        raise ValueError("instrument-giants needs --instrument and one of --table or --from-instrument")
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    if table:
        with np.load(_path(ctx, table), allow_pickle=False) as z:
            t = {k: z[k] for k in z.files}
        ge, ce, j = giant_table(t)
    else:
        with np.load(_path(ctx, from_instrument), allow_pickle=False) as z:
            if "giant_j0" not in z.files:
                raise ValueError(f"{from_instrument} has no giants' floor (giant_j0)")
            ge, ce, j = (np.asarray(z[k], float) for k in ("giant_g_edges", "giant_colour_edges", "giant_j0"))
    floored = fitted.with_giants(ge, ce, j)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "instrument.part.npz"
    floored.to_npz(part)
    part.replace(ctx.output_dir / "instrument.npz")
    summary = {"g_edges": ge.tolist(), "colour_edges": ce.tolist(), "giant_j0_ppt": np.round(1e3 * j, 3).tolist()}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"bins": int(np.isfinite(j).sum())}


QUANTILES = (0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97, 1.0)   # the cells' edges in reported σ: finer in the tail
N_CELLS = len(QUANTILES) - 1
N_LUMINOSITY = 3                                                  # ℓ quantiles per bin (experiment 1)
CURVE_LOG_SIGMA = np.log(np.geomspace(1.5e-4, 1.5e-2, 16))      # the curves' common grid: σ 0.15–15 ppt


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
                max_stars: int = 3000, seed: int = 0, min_pairs: int = 200, edges_from: dict | None = None,
                jq2=None) -> dict:
    """The calibrated error table (module docstring): per bin and cell, median σ̄², V at both lags and V(0); per bin
    the line's s and j at zero lag and at the short lag, and the cells' edges in σ̄² (``edges_from``: another table's
    edges, for a fold scored against its training table). With ``jq2`` (each star's j_q², the quiet stars' jitter at
    its place), each bin's ``sky_j2``: its mean over the bin's stars weighted by their short-lag pairs, so that
    ``instrument-errors`` keeps the sky term on the curves."""
    rng = np.random.default_rng(seed)
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    nG, nC = len(g_edges) - 1, len(colour_edges) - 1
    out = {k: np.full((nG, nC, n_cells), np.nan) for k in ("sig2", "v_short", "v_next", "v0", "pairs")}
    out.update({k: np.full((nG, nC), np.nan) for k in ("scale", "floor", "scale_short", "floor_short")})
    out.update({k: np.full((nG, nC, CURVE_LOG_SIGMA.size), np.nan) for k in ("curve_v0", "curve_short")})
    out["cell_edges"] = np.full((nG, nC, n_cells + 1), np.nan)
    if jq2 is not None:
        jq2 = np.asarray(jq2, float)
        out["sky_j2"] = np.full((nG, nC), np.nan)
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
                     else np.quantile(all_s2, QUANTILES if n_cells == N_CELLS else np.linspace(0, 1, n_cells + 1)))
            if not np.all(np.isfinite(edges)):
                continue
            out["cell_edges"][gi, ci] = edges
            if jq2 is not None:
                n_pairs = np.array([d.size for d, _ in sub["short"]], float)
                if n_pairs.sum() > 0:
                    out["sky_j2"][gi, ci] = float(np.sum(n_pairs * jq2[idx]) / n_pairs.sum())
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
            for key, c_key in (("v0", "curve_v0"), ("v_short", "curve_short")):
                out[c_key][gi, ci] = curve_on_grid(out["sig2"][gi, ci], out[key][gi, ci])
            for key, s_key, f_key in (("v0", "scale", "floor"), ("v_short", "scale_short", "floor_short")):
                x, y, w = out["sig2"][gi, ci], out[key][gi, ci], out["pairs"][gi, ci]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 3:
                    slope, icpt = np.polyfit(x[ok], y[ok], 1, w=np.sqrt(w[ok]))
                    out[s_key][gi, ci] = slope
                    out[f_key][gi, ci] = np.sqrt(max(icpt, 0.0))
    out["g_edges"], out["colour_edges"] = np.asarray(g_edges, float), np.asarray(colour_edges, float)
    out["curve_log_sigma"] = CURVE_LOG_SIGMA
    return out


def curve_on_grid(sig2, v, min_cells: int = 4) -> np.ndarray:
    """One bin's noise curve (log v) on ``CURVE_LOG_SIGMA`` from its cells (median σ̄², variance): log-linear between
    the cells, along the end segments beyond (``instrument_model.error_curve_variance``); NaN with fewer than
    ``min_cells`` cells."""
    from ..star_inference.instrument_model import error_curve_variance
    sig2, v = np.asarray(sig2, float), np.asarray(v, float)
    ok = np.isfinite(sig2) & np.isfinite(v) & (sig2 > 0) & (v > 0)
    if ok.sum() < min_cells:
        return np.full(CURVE_LOG_SIGMA.size, np.nan)
    x, y = 0.5 * np.log(sig2[ok]), np.log(v[ok])
    o = np.argsort(x)
    return np.log(error_curve_variance((x[o], y[o]), np.exp(CURVE_LOG_SIGMA)))


def fold_pulls(stars: dict, table: dict, n_cells: int = N_CELLS) -> np.ndarray:
    """The robust width of a sample's short-lag pulls in each (G, colour, cell), against a table fitted without it:
    (d − o_k) / √(2 v₁(σ̄)), v₁ the table's noise curve at the short lag, σ̄ the pair's reported error, o_k the star's
    mean difference (its residuals scaled by √(n/(n − 1))) (module docstring)."""
    from ..star_inference.instrument_model import error_curve_variance
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    ge, ce = table["g_edges"], table["colour_edges"]
    nG, nC = len(ge) - 1, len(ce) - 1
    acc = [[[[] for _ in range(n_cells)] for _ in range(nC)] for _ in range(nG)]
    gi = np.searchsorted(ge, G, side="right") - 1
    ci = np.searchsorted(ce, c, side="right") - 1
    for i, (d, s2) in enumerate(stars["short"]):
        g, k = gi[i], ci[i]
        if not (0 <= g < nG and 0 <= k < nC) or d.size < 2 or not np.all(np.isfinite(table["curve_short"][g, k])):
            continue
        r = (d - np.mean(d)) * np.sqrt(d.size / (d.size - 1.0))     # the star's offset, its exact correction
        v = error_curve_variance((table["curve_log_sigma"], table["curve_short"][g, k]), np.sqrt(s2 / 2.0))
        pull = r / np.sqrt(2.0 * v)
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
def short_lag_errors(ctx, from_dir: str = "", from_count: int = 0, hold_out_sky: str = HELD_OUT, folds: int = 0,
                     n_cells: int = N_CELLS, max_stars: int = 3000, instrument: str = ""):
    """The calibrated error table and its cross-validation (module docstring); with ``instrument`` (the quiet stars'
    fit), each bin's ``sky_j2`` from its j₀ e^η at the stars' places (``InstrumentFit.sky_jitter``)."""
    from ..validation.held_out_sky import fold_by_sky, leave_out
    from .runner import missing_indices
    if not from_dir or from_count < 1:
        raise ValueError("short-lag-errors needs --from-dir and --from-count")
    stage_dir = _path(ctx, from_dir)
    missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    stars = read_shards([stage_dir / f"short_lag_{i:04d}.npz" for i in range(from_count)])
    n_read = int(stars["G"].size)
    stars = subset(stars, ~leave_out(stars["source_id"], hold_out_sky))
    jq2 = None
    if instrument:
        from ..star_inference.instrument_fit import InstrumentFit
        jq2 = InstrumentFit.from_npz(_path(ctx, instrument)).sky_jitter(stars["source_id"], stars["G"],
                                                                        stars["bp_rp"]) ** 2
    table = error_table(stars, n_cells=n_cells, max_stars=max_stars, jq2=jq2)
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
def instrument_errors(ctx, instrument: str = "", errors: str = "", drift: str = ""):
    """The instrument with the calibrated error model (module docstring); with ``drift``, another instrument file's
    drift in place of its own (``InstrumentFit.with_drift``: the drift the noise model was fitted around)."""
    from ..star_inference.instrument_fit import InstrumentFit
    if not instrument or not errors:
        raise ValueError("instrument-errors needs --instrument and --errors")
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    with np.load(_path(ctx, errors), allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    model = fitted.with_noise_curves(t["g_edges"], t["colour_edges"], t["curve_log_sigma"], t["curve_v0"],
                                     sky_j2=t.get("sky_j2"))           # the sky term on the curves, where measured
    if drift:
        model = model.with_drift(InstrumentFit.from_npz(_path(ctx, drift)), drift)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "instrument.part.npz"
    model.to_npz(part)
    part.replace(ctx.output_dir / "instrument.npz")
    return {"bins": int(np.isfinite(t["scale"]).sum()), "curves": int(np.all(np.isfinite(t["curve_v0"]), axis=2).sum()),
            "sky_term": "sky_j2" in t, "drift_source": model.drift_source or "own"}


def fit_by_luminosity(stars: dict, ell, n_l: int = N_LUMINOSITY, g_edges=G_EDGES, colour_edges=COLOUR_EDGES,
                      max_stars: int = 20000, seed: int = 0, min_stars: int = 200) -> dict:
    """Experiment 1's table (module docstring): per (G, colour) bin and ℓ quantile, the median ℓ, j at both lags with
    their intervals and j(0) (linear); per bin the trend d ln j(0)/dℓ and its error, a weighted line through the
    quantiles (each j(0)'s error propagated from its two lags' intervals)."""
    from ..star_inference.instrument_fit import short_lag_jitter
    rng = np.random.default_rng(seed)
    G, c, ell = (np.asarray(a, float) for a in (stars["G"], stars["bp_rp"], ell))
    nG, nC = len(g_edges) - 1, len(colour_edges) - 1
    out = {k: np.full((nG, nC, n_l), np.nan) for k in ("ell", "j_short", "j_short_lo", "j_short_hi", "j_next",
                                                        "j_next_lo", "j_next_hi", "j0", "j0_err", "stars")}
    out.update({k: np.full((nG, nC), np.nan) for k in ("trend", "trend_err", "ell_span")})
    for gi, (a, b) in enumerate(zip(g_edges[:-1], g_edges[1:], strict=True)):
        for ci, (p, q) in enumerate(zip(colour_edges[:-1], colour_edges[1:], strict=True)):
            idx = np.flatnonzero((G >= a) & (G < b) & (c >= p) & (c < q) & np.isfinite(ell))
            if idx.size < min_stars * n_l:
                continue
            edges = np.quantile(ell[idx], np.linspace(0, 1, n_l + 1))
            for k in range(n_l):
                sel = idx[(ell[idx] >= edges[k]) & ((ell[idx] < edges[k + 1]) if k < n_l - 1 else True)]
                if sel.size > max_stars:
                    sel = np.sort(rng.choice(sel, max_stars, replace=False))
                rs = short_lag_jitter([stars["short"][i] for i in sel if stars["short"][i][0].size >= 2])
                rn = short_lag_jitter([stars["next"][i] for i in sel if stars["next"][i][0].size >= 2])
                lin, _ = zero_lag(rs["j"], rn["j"])
                # j(0)'s error: each lag's half-interval in ln j, propagated through the linear extrapolation
                l1, l2 = LAGS["short"], LAGS["next"]
                w1, w2 = 1 + l1 / (l2 - l1), l1 / (l2 - l1)            # j0² = w1 j1² − w2 j2²
                e1 = 0.5 * np.log(rs["hi"] / rs["lo"]) * 2 * rs["j"] ** 2      # σ(j1²) ≈ 2 j1² σ(ln j1)
                e2 = 0.5 * np.log(rn["hi"] / rn["lo"]) * 2 * rn["j"] ** 2
                var_j02 = (w1 * e1) ** 2 + (w2 * e2) ** 2
                out["ell"][gi, ci, k], out["stars"][gi, ci, k] = float(np.median(ell[sel])), sel.size
                for name, r in (("j_short", rs), ("j_next", rn)):
                    out[name][gi, ci, k], out[f"{name}_lo"][gi, ci, k], out[f"{name}_hi"][gi, ci, k] = (
                        r["j"], r["lo"], r["hi"])
                out["j0"][gi, ci, k] = lin
                out["j0_err"][gi, ci, k] = np.sqrt(var_j02) / (2 * lin**2) if lin > 0 else np.nan   # σ(ln j0)
            x, y, e = out["ell"][gi, ci], np.log(out["j0"][gi, ci]), out["j0_err"][gi, ci]
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (e > 0)
            if ok.sum() >= 2:
                wts = 1 / e[ok] ** 2
                xm = np.sum(wts * x[ok]) / wts.sum()
                sxx = np.sum(wts * (x[ok] - xm) ** 2)
                out["trend"][gi, ci] = np.sum(wts * (x[ok] - xm) * (y[ok] - np.sum(wts * y[ok]) / wts.sum())) / sxx
                out["trend_err"][gi, ci] = 1 / np.sqrt(sxx)
                out["ell_span"][gi, ci] = float(x[ok].max() - x[ok].min())
    out["g_edges"], out["colour_edges"] = np.asarray(g_edges, float), np.asarray(colour_edges, float)
    out.update(luminosity_trends(out))
    return out


B_EDGES = (0.0, 10.0, 20.0, 90.0)          # |b| [deg]: experiment 1b's latitude bins (the plane, its edge, above)
_ICRS_TO_GALACTIC = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                              [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
                              [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669]])


def galactic_latitude_of(source_id) -> np.ndarray:
    """Each Gaia source's Galactic latitude b [deg], from its source_id's level-12 HEALPix pixel centre (0.01°) and
    the ICRS-to-Galactic rotation (no astropy needed on the cluster)."""
    from ..star_inference.instrument_fit import pixel_of
    from ..validation.held_out_sky import HEALPIX_LEVEL, healpix_nested_radec
    ra, dec = (np.deg2rad(a) for a in healpix_nested_radec(pixel_of(source_id, HEALPIX_LEVEL)))
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return np.rad2deg(np.arcsin(np.clip((_ICRS_TO_GALACTIC @ u)[2], -1, 1)))


def fit_by_luminosity_and_latitude(stars: dict, ell, b, b_edges=B_EDGES, **kw) -> dict:
    """Experiment 1b: ``fit_by_luminosity`` within each bin of |b| (``b_edges``, deg). At fixed G and colour a more
    luminous star is farther and so, on average, lower in latitude, more crowded and more reddened; within a latitude
    bin that confound is mostly gone, and a trend that survives is the stars'. Every array gains a leading |b| axis."""
    ab = np.abs(np.asarray(b, float))
    parts = []
    for lo, hi in zip(b_edges[:-1], b_edges[1:], strict=True):
        m = (ab >= lo) & (ab < hi)
        sub = subset(stars, m)
        parts.append(fit_by_luminosity(sub, np.asarray(ell, float)[m], **kw))
    out = {k: np.stack([p[k] for p in parts]) for k in parts[0] if k not in ("g_edges", "colour_edges")}
    out.update({"g_edges": parts[0]["g_edges"], "colour_edges": parts[0]["colour_edges"],
                "b_edges": np.asarray(b_edges, float)})
    return out


EXTINCTION_MASS = 1.2           # [M_sun]: only for log g in each star's E(BP − RP)


def extinction_colour_excess(a0, teff, ell, feh, grid=None) -> np.ndarray:
    """Each star's E(BP − RP) = A_BP − A_RP for its own spectrum (``SyntheticPhotometry.extinction``, extrapolated
    beyond the grid's E(B − V)), E(B − V) = A₀/3.1, log g = log M + 4 log(T_eff/5772 K) − ℓ + 4.438 with
    M = ``EXTINCTION_MASS``; NaN outside the grid."""
    from ..stars.synthetic_photometry import SyntheticPhotometry
    sp = SyntheticPhotometry(grid)
    logg = np.log10(EXTINCTION_MASS) + 4 * np.log10(np.asarray(teff, float) / 5772.0) - np.asarray(ell, float) + 4.438
    ebv = np.asarray(a0, float) / 3.1
    return (sp.extinction("BP", teff, logg, feh, ebv, extrapolate=True)
            - sp.extinction("RP", teff, logg, feh, ebv, extrapolate=True))


def fit_by_extinction(stars: dict, a0, e_bprp, ell, **kw) -> dict:
    """Experiment 2: ``fit_by_luminosity`` with A₀ in ℓ's place (thirds of A₀ in each (G, colour) bin), and in each
    third the median E(BP − RP), intrinsic colour (BP − RP)₀ = BP − RP − E(BP − RP), observed colour and ℓ. At fixed
    observed colour a dustier star is intrinsically bluer: a noise that follows the observed colour (the instrument)
    does not change across the thirds, one that follows the intrinsic colour (the stars) does."""
    a0, e_bprp, ell = (np.asarray(x, float) for x in (a0, e_bprp, ell))
    t = fit_by_luminosity(stars, a0, **kw)
    G, c = np.asarray(stars["G"], float), np.asarray(stars["bp_rp"], float)
    shape = t["j0"].shape
    extra = {k: np.full(shape, np.nan) for k in ("e_bprp", "c0", "colour", "ell_star")}
    g_edges, c_edges = t["g_edges"], t["colour_edges"]
    for gi, (lo, hi) in enumerate(zip(g_edges[:-1], g_edges[1:], strict=True)):
        for ci, (p, q) in enumerate(zip(c_edges[:-1], c_edges[1:], strict=True)):
            if not np.isfinite(t["j0"][gi, ci]).any():
                continue
            idx = np.flatnonzero((G >= lo) & (G < hi) & (c >= p) & (c < q) & np.isfinite(a0))
            edges = np.quantile(a0[idx], np.linspace(0, 1, shape[2] + 1))
            for k in range(shape[2]):
                sel = idx[(a0[idx] >= edges[k]) & ((a0[idx] < edges[k + 1]) if k < shape[2] - 1 else True)]
                extra["e_bprp"][gi, ci, k] = np.median(e_bprp[sel])
                extra["c0"][gi, ci, k] = np.median(c[sel] - e_bprp[sel])
                extra["colour"][gi, ci, k] = np.median(c[sel])
                extra["ell_star"][gi, ci, k] = np.nanmedian(ell[sel])
    return {**t, **extra, "a0": t["ell"]}


def luminosity_trends(t: dict) -> dict:
    """Per (G, colour) bin, the trend d ln j(0)/dℓ: the ordinary least-squares line through the quantiles' (ℓ, ln j(0))
    where j(0) > 0, its error propagated from each quantile's σ(ln j(0)) (``j0_err``), and ℓ's span. Unweighted: the
    quantiles hold equal numbers of stars, and their profile intervals collapse to a point with ten thousand stars
    (2026-12-04, ``dr4-short-lag-luminosity-v0``: weights 1/σ² of zero left 22 of 25 bins without a trend)."""
    x = np.asarray(t["ell"], float)
    j0 = np.asarray(t["j0"], float)
    e = np.asarray(t["j0_err"], float)
    shape = x.shape[:2]
    out = {k: np.full(shape, np.nan) for k in ("trend", "trend_err", "ell_span")}
    for gi in range(shape[0]):
        for ci in range(shape[1]):
            ok = np.isfinite(x[gi, ci]) & np.isfinite(j0[gi, ci]) & (j0[gi, ci] > 0)
            if ok.sum() < 2:
                continue
            xx, yy = x[gi, ci][ok], np.log(j0[gi, ci][ok])
            dx = xx - xx.mean()
            sxx = np.sum(dx**2)
            if sxx <= 0:
                continue
            out["trend"][gi, ci] = np.sum(dx * (yy - yy.mean())) / sxx
            out["trend_err"][gi, ci] = np.sqrt(np.sum((dx / sxx) ** 2 * np.nan_to_num(e[gi, ci][ok]) ** 2))
            out["ell_span"][gi, ci] = float(xx.max() - xx.min())
    return out


@task("short-lag-luminosity")
def short_lag_luminosity(ctx, from_dir: str = "", from_count: int = 0, thermometer: str = "",
                         hold_out_sky: str = HELD_OUT, n_l: int = N_LUMINOSITY, max_stars: int = 20000,
                         b_edges: str = "", split: str = "ell", bc_grid: str = ""):
    """Experiment 1 (module docstring); with ``b_edges`` (|b| edges in degrees, comma-separated), experiment 1b: the same
    within each latitude bin (``fit_by_luminosity_and_latitude``), written to ``short_lag_luminosity_b.npz``; with
    ``split="a0"``, experiment 2: thirds of A₀ instead of ℓ (``fit_by_extinction``; ``bc_grid``, MARCS's tables for
    each star's E(BP − RP)), written to ``short_lag_extinction.npz``."""
    from ..validation.held_out_sky import leave_out
    from .runner import missing_indices
    if not from_dir or from_count < 1 or not thermometer:
        raise ValueError("short-lag-luminosity needs --from-dir, --from-count and --thermometer")
    stage_dir = _path(ctx, from_dir)
    missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    stars = read_shards([stage_dir / f"short_lag_{i:04d}.npz" for i in range(from_count)])
    n_read = int(stars["G"].size)
    stars = subset(stars, ~leave_out(stars["source_id"], hold_out_sky))
    sid = np.asarray(stars["source_id"], np.int64)
    if split not in ("ell", "a0"):
        raise ValueError(f"split must be 'ell' or 'a0', not {split!r}")
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        th_sid, th_ok = np.asarray(f["source_id"], np.int64), np.asarray(f["status"]) == 0
        cols = {k: np.asarray(f[k], float) for k in (("ell",) if split == "ell" else ("ell", "a0", "teff", "feh"))}
    o = np.argsort(th_sid)
    pos = np.clip(np.searchsorted(th_sid[o], sid), 0, th_sid.size - 1)
    hit = (th_sid[o][pos] == sid) & th_ok[o][pos]
    star_cols = {k: np.where(hit, v[o][pos], np.nan) for k, v in cols.items()}
    ell = star_cols["ell"]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    if split == "a0":
        e_bprp = extinction_colour_excess(star_cols["a0"], star_cols["teff"], ell, star_cols["feh"],
                                          str(_path(ctx, bc_grid)) if bc_grid else None)
        a0 = np.where(np.isfinite(e_bprp), star_cols["a0"], np.nan)
        table = fit_by_extinction(stars, a0, e_bprp, ell, n_l=n_l, max_stars=max_stars)
        np.savez(ctx.output_dir / "short_lag_extinction.npz", **table)
        ell = a0                                                         # the summary counts stars with the split
    elif b_edges:
        edges = tuple(float(x) for x in b_edges.split(","))
        table = fit_by_luminosity_and_latitude(stars, ell, galactic_latitude_of(sid), edges, n_l=n_l,
                                               max_stars=max_stars)
        np.savez(ctx.output_dir / "short_lag_luminosity_b.npz", **table)
    else:
        table = fit_by_luminosity(stars, ell, n_l=n_l, max_stars=max_stars)
        np.savez(ctx.output_dir / "short_lag_luminosity.npz", **table)
    ok = np.isfinite(table["trend"])
    summary = {"stars_read": n_read, "stars": int(sid.size), "split": split, "with_ell": int(np.isfinite(ell).sum()),
               "bins": int(ok.sum()),
               "trend": np.round(table["trend"], 3).tolist(), "trend_err": np.round(table["trend_err"], 3).tolist(),
               "trend_significance_median": float(np.median(np.abs(table["trend"][ok] / table["trend_err"][ok])))
               if ok.any() else None}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("stars", "with_ell", "bins", "trend_significance_median")}), flush=True)
    return {k: summary[k] for k in ("stars", "with_ell", "bins", "trend_significance_median")}
