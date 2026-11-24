"""The instrument (jitter, outliers, drift) fitted on the quiet stars, as a task beside their epochs on the cluster (T1.16; lab notebook
A46; T1.18's campaign).

* ``instrument-fit --epochs F --drift-bin D``: the quiet stars' epochs in F (an ``.npz`` of ``source_id``, ``G``,
  ``bp_rp`` (K,) and ``y``, ``sigma``, ``mask``, ``t`` (K, n): relative fluxes, their errors and times, the bad epochs
  removed; a relative path is under the project's folder of the results root), fitted by
  ``star_inference.instrument_fit.fit_instrument``: j₀ per (G, colour) bin, the sky factor e^{η_p} per level-4 pixel, ε
  per bin, and the drift d(t) in bins of D days (0: none). Writes ``instrument.npz`` (the likelihood's input,
  ``InstrumentFit.from_npz``) and ``summary.json``; ``--no-sky`` fits j₀ alone. Unless ``--no-scale-check``, a second fit with the error
  scale s free per bin, the check A46 keeps; its s and σ(log s) go to the summary only.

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
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "How we will fit it on DR4 (T1.16)" and "No error scale";
PLAN T1.16.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task


@task("instrument-fit")
def instrument_fit(ctx, epochs: str = "", iterations: int = 4, tau: float = 0.5, no_sky: bool = False,
                   no_scale_check: bool = False, min_stars: int = 20, drift_bin: float = 30.0):
    """The fit of the module docstring."""
    from ..star_inference import instrument_fit as fit
    if not epochs:
        raise ValueError("instrument-fit needs --epochs")
    path = Path(epochs) if Path(epochs).is_absolute() else Path(ctx.output_root).parent / epochs
    with np.load(path, allow_pickle=False) as f:
        stars = fit.QuietStars(f["source_id"], f["G"], f["bp_rp"], f["y"], f["sigma"], f["mask"].astype(bool),
                               f["t"] if "t" in f.files else None)
    log = lambda m: print(m, flush=True)   # noqa: E731
    m = fit.fit_instrument(stars, iterations=iterations, tau=tau, sky=not no_sky, min_stars=min_stars,
                           drift_bin=drift_bin, log=log)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    m.to_npz(ctx.output_dir / "instrument.npz")
    lists = lambda a: np.where(np.isfinite(a), a, None).tolist()   # noqa: E731
    out = {"stars": int(stars.source_id.size), "g_edges": m.g_edges.tolist(), "colour_edges": lists(m.colour_edges),
           "j0": lists(m.j0), "j0_error_log": lists(m.j0_error), "eps": lists(m.eps), "n_bin": m.n_bin.tolist(),
           "pixels_with_stars": int((m.n_pixel > 0).sum()),
           "eta_rms": float(np.sqrt(np.average(m.eta**2, weights=np.maximum(m.n_pixel, 1e-12)))),
           "eta_error_median": float(np.median(m.eta_error[m.n_pixel > 0])) if (m.n_pixel > 0).any() else None,
           "drift_bins": None if m.drift is None else int(m.drift.size),
           "drift_rms": None if m.drift is None else float(np.std(m.drift)),
           "drift_error_median": None if m.drift is None else float(np.median(m.drift_error))}
    if not no_scale_check:
        c = fit.fit_instrument(stars, iterations=max(2, iterations // 2), tau=tau, sky=not no_sky, min_stars=min_stars,
                               drift_bin=drift_bin, fit_scale=True, log=log)
        out["scale_check"] = {"scale": lists(c.scale), "scale_error_log": lists(c.scale_error), "j0": lists(c.j0)}
    (ctx.output_dir / "summary.json").write_text(json.dumps(out, indent=1))
    return {"stars": out["stars"], "eta_rms": out["eta_rms"]}
