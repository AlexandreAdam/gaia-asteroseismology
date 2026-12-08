"""The instrument (jitter, outliers, drift) fitted on the quiet stars, as a task beside their epochs on the cluster (T1.16; lab notebook
A46; T1.18's campaign).

* ``instrument-fit --epochs F --drift-bin D``: the quiet stars' epochs in F (an ``.npz`` of ``source_id``, ``G``,
  ``bp_rp`` (K,) and ``y``, ``sigma``, ``mask``, ``t`` (K, n): relative fluxes, their errors and times, the bad epochs
  removed; a relative path is under the project's folder of the results root), fitted by
  ``star_inference.instrument_fit.fit_instrument``: j₀ per (G, colour) bin, the sky factor e^{η_p} per level-4 pixel, ε
  per bin, and the drift d(t) in bins of D days (0: none); with ``--star-excess``, the quiet stars' own variability as a
  mixture (``fit_instrument``'s docstring), each bin's share of variable stars in the summary. Writes ``instrument.npz`` (the likelihood's input,
  ``InstrumentFit.from_npz``) and ``summary.json``, both recording the common windows' version the epochs' clean-up dropped
  (``common_windows``: the epochs file's, or read from its times for a file from before T1.28 R5; a file that kept
  them has them dropped here, unless ``--keep-common-windows``); ``--no-sky`` fits j₀ alone. Unless ``--no-scale-check``, a second fit with the error
  scale s free per bin, the check A46 keeps; its s and σ(log s) go to the summary only. ``--leave-out-flagged M``: the
  stars ``stars.quality_flags.binary_or_blend`` flags in the merged DR4 flags M are left out (their count in the summary).

* ``quiet-epochs --clean D --batches N``: DR4's quiet stars' clean files (``epochs-to-clean`` over the quiet sample's
  raw batches, k = 0 … N − 1; batches with no clean file are skipped by their summary, none is listed) into the format
  above (``QuietStars.from_lightcurve_files``: the G rows in relative flux as the giants' are made, at least
  ``min_epochs`` of them). Writes ``epochs.npz`` (``instrument-fit``'s ``--epochs``) and ``summary.json``, the counts;
  both record the common windows' version the clean files dropped (``common_windows``), and files of two versions are
  refused (R5).
  One job; it opens N files once each (T1.16 (h); T1.18 item 5).

* ``instrument-rehearsal --scenarios S``: index i rehearses the fit on quiet stars simulated with scenario i's planted
  instrument (``simulation.quiet_stars``; study 63): the stars written in the format above, fitted by
  ``instrument-fit`` itself, scored against the truth (the jitter at simulated giants, the drift, ε), and checked for a
  sky factor shared across G (``instrument_fit.sky_halves``).

One job: 10⁶ stars of 70 epochs are some 0.6 GB per array, held in memory; the fit's cost is the pixel step's grid,
``len(eta_grid)`` passes over all epochs per iteration.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``epochs``          —           the quiet stars' epochs file
``iterations``      —           the alternation's passes
``tau``             τ           prior width of each pixel's η
``drift_bin``       —           the drift's time bin [d]
``clean``           —           the directory of the quiet stars' clean files
``batches``         —           how many raw batches (and so clean files) there are
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "How we will fit it on DR4 (T1.16)" and "No error scale";
PLAN T1.16.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..validation.held_out_sky import TAKE_ALL
from .registry import task


@task("instrument-fit")
def instrument_fit(ctx, epochs: str = "", iterations: int = 4, tau: float = 0.5, no_sky: bool = False,
                   no_scale_check: bool = False, min_stars: int = 20, drift_bin: float = 30.0,
                   star_excess: bool = False, g_edges: str = "", hold_out_sky: str = TAKE_ALL, leave_out_flagged: str = "",
                   keep_common_windows: bool = False):
    """The fit of the module docstring. ``g_edges``: the G bins' edges, comma-separated (default ``G_EDGES``; DR4's
    refit splits G 10.5–11.5 at 10.8 and 11.6 around the window-and-gating feature, 2026-12-03). ``hold_out_sky``: the
    quiet stars of that region left out (``held_out_sky.leave_out``). Its default takes the whole sky (Alexandre,
    2026-12-05): the fit calibrates the instrument, not the stars, so it leaks nothing about the law; the held-out
    pixels need their own calibration; and the jitter map still carries some physics, which the whole sky helps to
    separate from the instrument (design/single_source_of_truth.md, decision 4). Every task that measures or fits
    the stars leaves the held-out sky out by default. ``leave_out_flagged``: a ``mirror-match-merge`` directory of the
    quiet stars' DR4 flags; the stars ``quality_flags.binary_or_blend`` flags are left out (study 124, 2026-12-07).
    Epochs inside the common windows (``observations.common_dimming.CURRENT_WINDOWS``) are dropped here when the
    epochs file's clean-up kept them (2026-12-07: DR4's quiet epochs file keeps them, 1.4 % of its epochs), and the
    fit records the current version; ``keep_common_windows`` keeps them (the summary's ``windows_dropped``)."""
    from ..star_inference import instrument_fit as fit
    from ..validation.held_out_sky import leave_out
    if not epochs:
        raise ValueError("instrument-fit needs --epochs")
    path = Path(epochs) if Path(epochs).is_absolute() else Path(ctx.output_root).parent / epochs
    from ..observations.common_dimming import CURRENT_WINDOWS, in_common_windows
    with np.load(path, allow_pickle=False) as f:
        mask, t = f["mask"].astype(bool), (f["t"] if "t" in f.files else None)
        windows, dropped = epochs_windows(f), 0
        if not keep_common_windows and windows != CURRENT_WINDOWS and t is not None:
            inside = mask & in_common_windows(t)
            mask, windows, dropped = mask & ~inside, CURRENT_WINDOWS, int(inside.sum())
        stars = fit.QuietStars(f["source_id"], f["G"], f["bp_rp"], f["y"], f["sigma"], mask, t)
    held = leave_out(stars.source_id, hold_out_sky)
    flagged = np.zeros(held.size, bool)
    if leave_out_flagged:
        from ..stars.quality_flags import binary_or_blend
        flag_dir = Path(leave_out_flagged) if Path(leave_out_flagged).is_absolute() else \
            Path(ctx.output_root).parent / leave_out_flagged
        flagged = binary_or_blend(stars.source_id, flag_dir)["flagged"] & ~held
        held = held | flagged
    if held.any():
        stars = fit.QuietStars(*(None if a is None else np.asarray(a)[~held] for a in (
            stars.source_id, stars.G, stars.colour, stars.y, stars.sigma, stars.mask, stars.t)))
    log = lambda m: print(m, flush=True)   # noqa: E731
    edges = tuple(float(x) for x in g_edges.split(",")) if g_edges else fit.G_EDGES
    m = fit.fit_instrument(stars, g_edges=edges, iterations=iterations, tau=tau, sky=not no_sky, min_stars=min_stars,
                           drift_bin=drift_bin, star_excess=star_excess, log=log)
    m = replace(m, common_windows=windows)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    m.to_npz(ctx.output_dir / "instrument.npz")
    lists = lambda a: np.where(np.isfinite(a), a, None).tolist()   # noqa: E731
    out = {"stars": int(stars.source_id.size), "common_windows": windows, "held_out": int((held & ~flagged).sum()),
           "windows_dropped": dropped, "flagged_left_out": int(flagged.sum()), "leave_out_flagged": leave_out_flagged, "hold_out_sky": hold_out_sky, "g_edges": m.g_edges.tolist(), "colour_edges": lists(m.colour_edges),
           "j0": lists(m.j0), "j0_error_log": lists(m.j0_error), "eps": lists(m.eps), "n_bin": m.n_bin.tolist(),
           "pixels_with_stars": int((m.n_pixel > 0).sum()),
           "eta_rms": float(np.sqrt(np.average(m.eta**2, weights=np.maximum(m.n_pixel, 1e-12)))),
           "eta_error_median": float(np.median(m.eta_error[m.n_pixel > 0])) if (m.n_pixel > 0).any() else None,
           "variable": None if m.variable is None else lists(m.variable),
           "drift_bins": None if m.drift is None else int(m.drift.size),
           "drift_rms": None if m.drift is None else float(np.std(m.drift)),
           "drift_error_median": None if m.drift is None else float(np.median(m.drift_error))}
    if not no_scale_check:
        c = fit.fit_instrument(stars, iterations=max(2, iterations // 2), tau=tau, sky=not no_sky, min_stars=min_stars,
                               drift_bin=drift_bin, star_excess=star_excess, fit_scale=True, log=log)
        out["scale_check"] = {"scale": lists(c.scale), "scale_error_log": lists(c.scale_error), "j0": lists(c.j0)}
    (ctx.output_dir / "summary.json").write_text(json.dumps(out, indent=1))
    return {"stars": out["stars"], "eta_rms": out["eta_rms"]}


def epochs_windows(f) -> str:
    """The windows' version of an ``epochs.npz`` (``quiet-epochs``' record; a file from before R5: read from its times)."""
    from ..observations.common_dimming import windows_from_times
    if "common_windows" in f.files:
        return str(f["common_windows"])
    return windows_from_times(np.where(f["mask"], f["t"], np.nan)) if "t" in f.files else "unknown"


@task("quiet-epochs")
def quiet_epochs(ctx, clean: str = "", batches: int = 0, min_epochs: int = 30):
    """The quiet stars' clean files into ``instrument-fit``'s input (module docstring)."""
    from ..observations.common_dimming import one_version
    from ..star_inference.instrument_fit import QuietStars
    from .epoch_files import clean_file_of
    if not clean or batches <= 0:
        raise ValueError("quiet-epochs needs --clean and --batches")
    directory = Path(clean) if Path(clean).is_absolute() else Path(ctx.output_root).parent / clean
    paths = [p for p in (clean_file_of(directory, k) for k in range(batches)) if p is not None]
    stars, counts = QuietStars.from_lightcurve_files(paths, min_epochs=min_epochs)
    counts["common_windows_version"] = windows = one_version(counts["common_windows"], str(directory))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "epochs.part.npz"
    np.savez(part, **stars.arrays(), common_windows=np.str_(windows))
    part.replace(ctx.output_dir / "epochs.npz")
    counts.update({"batches": batches, "batches_without_file": batches - len(paths),
                   "epochs_median": float(np.median(stars.mask.sum(1)))})
    (ctx.output_dir / "summary.json").write_text(json.dumps(counts, indent=1))
    print(counts, flush=True)
    return counts


def _score(fit_dir, instrument, library, rng, t=None, mask=None, n_giants: int = 5000) -> dict:
    """The fitted instrument against the planted one: the jitter at giants' positions, G and colours; the drift, each
    bin's truth the planted drift averaged over the quiet stars' epochs in it (``t``, ``mask``), as the fit averages."""
    from ..simulation.quiet_stars import SOURCE_ID_PER_LEVEL12, ecliptic_to_icrs_unit, level12_pixel
    from ..star_inference.instrument_fit import InstrumentFit
    m = InstrumentFit.from_npz(fit_dir / "instrument.npz")
    where = rng.integers(0, len(library), n_giants)          # the whole sky, as the quiet stars (DR4's cover it)
    u = ecliptic_to_icrs_unit(library.lon[where], library.lat[where])
    sid = level12_pixel(u) * SOURCE_ID_PER_LEVEL12 + 1
    G = rng.uniform(8.0, 13.0, n_giants)
    out = {}
    for name, colour in (("giants", rng.uniform(1.3, 3.0, n_giants)), ("quiet_colours", np.full(n_giants, 1.0))):
        ratio = np.log(m.jitter(sid, G, colour) / instrument.jitter(u, G, colour))
        out[name] = {"median_log_ratio": float(np.median(ratio)), "rms_log_ratio": float(np.sqrt(np.mean(ratio**2))),
                     "p05": float(np.percentile(ratio, 5)), "p95": float(np.percentile(ratio, 95))}
        out[name + "_arrays"] = {"G": G, "colour": colour, "log_ratio": ratio}
    if m.drift is not None:
        edges = m.drift_edges
        times = np.asarray(t)[np.asarray(mask, bool)]
        k = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, m.drift.size - 1)
        count = np.bincount(k, minlength=m.drift.size)
        truth = np.bincount(k, weights=instrument.drift_at(times), minlength=m.drift.size) / np.maximum(count, 1)
        ok = np.isfinite(m.drift_error)
        truth = truth - np.average(truth[ok], weights=1 / m.drift_error[ok] ** 2)
        fitted = m.drift - np.average(m.drift[ok], weights=1 / m.drift_error[ok] ** 2)
        pull = (fitted[ok] - truth[ok]) / m.drift_error[ok]
        out["drift"] = {"rms_truth": float(np.std(truth[ok])), "rms_error": float(np.sqrt(np.mean((fitted - truth)[ok] ** 2))),
                        "pull_rms": float(np.sqrt(np.mean(pull**2))), "median_error_bar": float(np.median(m.drift_error[ok]))}
        out["drift_arrays"] = {"edges": edges, "fitted": fitted, "truth": truth, "error": m.drift_error}
    out["eps"] = {"fitted_median": float(np.nanmedian(m.eps)), "planted": instrument.outlier_rate}
    if m.variable is not None:
        out["variable_fitted_median"] = float(np.nanmedian(m.variable))
    return out


@task("instrument-rehearsal")
def instrument_rehearsal(ctx, scenarios: str = "nominal,sky_by_g,red_excess", n_stars: int = 100_000,
                         n_positions: int = 20_000, seed: int = 0, drift_bin: float = 30.0, iterations: int = 4,
                         split_g: float = 10.5, star_excess: bool = False):
    """The instrument's fit rehearsed on simulated quiet stars (study 63): index i runs scenario i of ``scenarios``
    (``simulation.quiet_stars.SCENARIOS``): the stars drawn with the planted instrument, written as DR4's reader must
    write them, fitted by the ``instrument-fit`` task itself, scored against the truth (the jitter at simulated giants'
    positions, magnitudes and colours; the drift; ε) and checked for a sky factor shared across G (``sky_halves``).
    ``star_excess``: the fit with the stars' own variability as a mixture. Writes <scenario>/instrument.npz, <scenario>/summary.json (the fit's), score_<i>.json and arrays_<i>.npz."""
    import os
    import tempfile
    import time

    from ..simulation.epoch_library import build_epoch_library
    from ..simulation.quiet_stars import SCENARIOS, draw_quiet_stars
    from ..star_inference.instrument_fit import QuietStars, sky_halves
    from .registry import TaskContext
    names = [s.strip() for s in scenarios.split(",") if s.strip()]
    name = names[ctx.index]
    planted = SCENARIOS[name]
    rng = np.random.default_rng([seed, ctx.index])
    t0 = time.time()
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    arrays, truth = draw_quiet_stars(n_stars, library, planted, rng)
    t_sim = time.time() - t0
    sub = TaskContext(ctx.run, f"{ctx.stage}/{name}", ctx.index, ctx.count, ctx.output_root)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:      # node-local, not ceph
        path = os.path.join(tmp, "epochs.npz")
        np.savez(path, **arrays)
        t1 = time.time()
        instrument_fit(sub, epochs=path, iterations=iterations, drift_bin=drift_bin, star_excess=star_excess)
        t_fit = time.time() - t1
    stars = QuietStars(arrays["source_id"], arrays["G"], arrays["bp_rp"], arrays["y"], arrays["sigma"],
                       arrays["mask"], arrays["t"])
    t2 = time.time()
    halves = sky_halves(stars, split_g=split_g, iterations=max(2, iterations // 2), drift_bin=drift_bin,
                        star_excess=star_excess)
    t_halves = time.time() - t2
    score = _score(sub.output_dir, planted, library, np.random.default_rng([seed, 99]), arrays["t"], arrays["mask"])
    flat = {k: v for k, v in score.items() if not k.endswith("_arrays")}
    flat.update({"scenario": name, "star_excess": star_excess, "stars": int(arrays["source_id"].size),
                 "variable_true": float(np.mean(truth["excess"] > 0)),
                 "epochs_median": float(np.median(arrays["mask"].sum(1))),
                 "sky_halves": {k: v for k, v in halves.items() if not isinstance(v, np.ndarray)},
                 "seconds": {"simulate": t_sim, "fit_with_scale_check": t_fit, "sky_halves": t_halves},
                 "jitter_true_median": float(np.median(truth["jitter"])),
                 "sigma_median": float(np.median(arrays["sigma"][:, 0]))})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / f"score_{ctx.index}.json").write_text(json.dumps(flat, indent=1))
    np.savez(ctx.output_dir / f"arrays_{ctx.index}.npz",
             **{f"{k}/{a}": v for k, d in score.items() if k.endswith("_arrays") for a, v in d.items()},
             **{f"halves/{k}": v for k, v in halves.items() if isinstance(v, np.ndarray)})
    print(json.dumps(flat, indent=1, default=float)[:1500], flush=True)
    return {"scenario": name, "giants_rms_log_ratio": flat["giants"]["rms_log_ratio"],
            "sky_chi2": halves["chi2_per_dof"]}
