"""The per-star stage as tasks: a shard of stars from an exchange file to their stored likelihoods (T1.14b; PLAN T1.14).

* ``star-stage --lightcurves F --instrument I``: index i of a stage of N takes its slice of the light-curve file F (a
  clean-layout file, simulated DR4 or real, read by ``observations.hdf5_files``; a relative path is under the
  project's folder of the results root). With ``--splits S``, F is a directory of ``epochs-to-clean``'s files: index i
  takes split i mod S of ``clean_<k>.h5``, k = ⌊i/S⌋, so N = S × the number of batches; a batch without a clean file
  (no listed star with epochs: its ``summary_<k>.json`` says so) gives an empty task. The task applies each star's instrument from I (``instrument-fit``'s
  ``instrument.npz``: ``InstrumentFit.instrument_for``, by its source_id, G and BP − RP), and writes each star's stored
  likelihood (``star_inference.star_stage.analyse``, the method ``--method``) to ``shard_<i>.h5``, star by star: a
  resubmitted task skips the stars its shard already holds. On real Gaia epochs (a file recording its
  ``gaia_release``) it refuses to run without an instrument file (design/dr4_assumptions.md F1) unless
  ``--allow-neutral-instrument``. ``--max-minutes`` bounds each star's grid; ``--task-minutes`` the task: it starts a
  star only if the budget left covers the longest star it has done (``stop_before``), and otherwise stops between
  stars and fails, so that ``resubmit`` continues the shard; a star cut by Slurm's limit would be lost and redone
  (2026-11-26: the rehearsal's stars took 23–45 minutes, not the 25 planned, and tasks were killed mid-star).
* ``star-merge --from-stage S --from-count N``: the N shards into ``stars.h5`` (``star_stage.merge``), what T1.8 reads;
  every index must be done, and a done index with no shard file (no star) is skipped.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lightcurves``     —           the light-curve file of the stars (with ``splits``: the directory of clean files)
``splits``          S           tasks per clean file (0: one file, sliced over the stage)
``instrument``      —           the fitted instrument (``instrument.npz``)
``max_minutes``     —           a star's grid's time budget
``task_minutes``    —           the task's time budget (0: none)
``n_q``, ``n_s``    —           the grid's nodes in log Q and in s (``GridPriors``)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BC, "The per-star stage"; PLAN T1.14b.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .pipeline import refuse_neutral_on_real_data, star_slice
from .registry import task


def stop_before(elapsed: float, durations, budget: float) -> bool:
    """Whether a task with ``budget`` seconds (0: none), ``elapsed`` already spent and its stars' ``durations`` so far
    should stop before its next star: when the longest star it has done would no longer fit."""
    if budget <= 0:
        return False
    return elapsed + (max(durations) if len(durations) else 0.0) > budget


class ShardIncomplete(RuntimeError):
    """The task's time ran out between stars: the shard so far is saved; the task fails so that it is resubmitted."""


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def clean_file_split(directory: Path, index: int, splits: int) -> tuple[Path | None, int]:
    """(``clean_<k>.h5``, its split) for index i: k = ⌊i/S⌋, split i mod S; None for a batch whose summary records no
    clean file. Raises if neither the file nor such a summary exists (``epochs-to-clean`` not done for that batch)."""
    import json
    k, part = divmod(index, splits)
    path = directory / f"clean_{k:04d}.h5"
    if path.exists():
        return path, part
    summary = directory / f"summary_{k:04d}.json"
    if summary.exists() and json.loads(summary.read_text()).get("clean_file") is None:
        return None, part
    raise FileNotFoundError(f"{path}: no clean file and no summary saying the batch has none (epochs-to-clean {k} "
                            f"not done?)")


@task("star-stage")
def star_stage(ctx, lightcurves: str = "", instrument: str = "", method: str = "grid", no_lsp: bool = False,
               lsp_points: int = 256, lsp_bands: int = 8, lsp_merge: float = 1.0, max_cells: int = 20_000, max_minutes: float = 10.0, task_minutes: float = 0.0,
               chunk: int = 16384, allow_neutral_instrument: bool = False, n_q: int = 9, n_s: int = 7,
               splits: int = 0):
    """The stage of the module docstring for this index's slice of stars."""
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference import star_stage as ss
    from ..star_inference.evidence_pipeline import star_data
    from ..star_inference.grid_evaluator import GridPriors
    from ..star_inference.instrument_fit import InstrumentFit
    from .pipeline import n_stars_in
    if not lightcurves:
        raise ValueError("star-stage needs --lightcurves")
    path = _path(ctx, lightcurves)
    if splits < 0:
        raise ValueError("--splits must be ≥ 0")
    if splits:
        path, part = clean_file_split(path, ctx.index, splits)
        if path is None:
            return {"stars": 0, "new": 0, "skipped_done": 0, "seconds": 0.0, "lightcurves": None}
        stars = star_slice(part, splits, n_stars_in(path))
    else:
        stars = star_slice(ctx.index, ctx.count, n_stars_in(path))
    if instrument:
        fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    else:
        refuse_neutral_on_real_data(path, allow_neutral_instrument)
        fitted = None
    lcf = read_lightcurves(path, stars=stars)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    out = ctx.output_dir / f"shard_{ctx.index:04d}.h5"
    have = ss.done(out)
    attrs = {"method": method, "lsp": not no_lsp, "lightcurves": str(lightcurves), "instrument": str(instrument),
             "first_star": stars.start, "lightcurve_file": path.name}
    t0, n_new, statuses, durations = time.time(), 0, {}, []
    base = ss.base_instrument()
    priors = GridPriors(n_q=n_q, n_s=n_s)
    for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
        sid = int(src.source_id)
        if sid in have:
            continue
        if stop_before(time.time() - t0, durations, 60 * task_minutes):
            raise ShardIncomplete(f"time budget reached after {n_new} new stars (the longest "
                                  f"{max(durations, default=0) / 60:.0f} min would not fit); shard saved in {out}: "
                                  "resubmit")
        t_star = time.time()
        inst = None
        try:                                           # the instrument too: a star it cannot serve fails alone (D3)
            inst = fitted.instrument_for(sid, src.G, src.bp_rp, base) if fitted is not None else base
            star = star_data(lc, src, instrument=inst, bands=("G",))
            result = ss.analyse(star, sid, method=method, priors=priors, lsp=not no_lsp, lsp_points=lsp_points,
                                lsp_bands=lsp_bands, lsp_merge=lsp_merge, max_cells=max_cells,
                                max_seconds=60 * max_minutes if max_minutes > 0 else None, chunk=chunk,
                                log=lambda m: print(m, flush=True))
        except Exception as error:                     # noqa: BLE001  (one star's failure must not stop the shard)
            print(f"star {sid}: failed, {error!r:.200}", flush=True)
            result = ss.StarResult(sid, "failed", {"jitter": float(inst.jitter) if inst is not None else np.nan,
                                                   "eps": float(inst.outlier_rate) if inst is not None else np.nan})
        ss.append(out, result, {"G": float(src.G), "bp_rp": float(src.bp_rp)}, attrs)
        statuses[result.status] = statuses.get(result.status, 0) + 1
        durations.append(time.time() - t_star)
        n_new += 1
    return {"stars": len(lcf.lightcurves), "new": n_new, "skipped_done": len(have), **statuses,
            "seconds": time.time() - t0}


@task("star-merge")
def star_merge(ctx, from_stage: str = "stars", from_count: int = 0):
    """The shards of ``from_stage`` into ``stars.h5`` (module docstring)."""
    from ..star_inference import star_stage as ss
    from .runner import missing_indices
    if from_count < 1:
        raise ValueError("star-merge needs --from-count ≥ 1")
    missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are not done")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    shards = [ctx.stage_dir(from_stage) / f"shard_{i:04d}.h5" for i in range(from_count)]
    n = ss.merge([p for p in shards if p.exists()], ctx.output_dir / "stars.h5")   # done, no star: no shard
    stage = ss.read(ctx.output_dir / "stars.h5")
    status = np.char.decode(stage["stars"]["status"].astype("S8"))
    return {"stars": n, **{s: int(np.sum(status == s)) for s in np.unique(status)}}
