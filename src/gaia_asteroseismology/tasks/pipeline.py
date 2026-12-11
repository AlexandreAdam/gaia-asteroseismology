"""The pipeline as tasks: a set, its shards, their merge, and the summary that comes back (design M5d, D1–D2).

A pipeline run is the stage graph

    set (1) → shards (N) → merge (1) → summary (1),

* ``self-challenge-set --preset matching_inference --n-stars S --seed K``: draws a self-challenge set
  (``validation.self_challenge``; preset ``default`` or ``matching_inference``) and writes it in the clean
  layout, so shards can read star slices.
* ``pipeline-shard --lightcurves-stage set`` (or ``--lightcurves PATH``, a clean-layout file) ``--batch B
  [--solar-ln-step …] [--mode-ln-step …]``: ``run_pipeline`` on stars ⌊iS/N⌋ … ⌊(i+1)S/N⌋ − 1 of the input
  (S stars, N indices), into ``shard_<i>/``. ``--batch``: stars per compiled call (the GPU path; 0 one star at
  a time). The grid options are those of ``solar_like_cells`` (``--solar-*``) and ``one_mode_cells``
  (``--mode-*``); an option left out keeps that function's default. The pipeline version is the code id.
* ``pipeline-merge --shards-stage shards --n-shards N``: ``merge_pipeline_outputs`` over every shard, in order;
  fails naming missing shards.
* ``pipeline-summary --merge-stage merge --set-stage set --include env [--shards-stage shards]``: what travels
  back: the estimates file, the truth file of the set stage if there is one, the JSON files of the stages in
  ``--include`` (comma-separated, prefixed by the stage), and ``summary.json`` (stars per status, seconds per star,
  cells per class; with ``--shards-stage``, each shard's seconds, compile seconds and memory peaks).
  ``pipeline-shard`` records its compile seconds (JAX's monitoring events) and the device's memory peak after its
  work in its done marker. With ``--calibration-stage`` it gathers the calibration values into ``calibration.json``;
  with ``--sources-stage`` it writes ``sources.json`` (source_id, ra, dec, G, number of epochs) from that stage's
  light curves, for maps on the sky.
* ``pipeline-calibration --shards-stage shards --set-stage set``: for each true solar-like star of shard i, where
  its truth falls in its solar-like posterior (the probability integral transform, PIT),

      u = Σ_c w_c [θ_c < θ_true] + ½ Σ_c w_c [θ_c = θ_true],     w_c = P(c | y, solar-like),

  for θ = νmax and Δν (= c Δν_SR(νmax) per cell), the same posterior the estimates' quantiles use. Calibrated
  intervals make u uniform on [0, 1] (the PP plot). Writes ``calibration_<i>.json`` in its own stage directory,
  an array task per shard (the stage's count is the shard stage's), so the likelihood grids never leave the cluster.
* ``prior-ablation --source-run R --shards-stage shards --set-stage set --width W``: in a run of its own, reading the
  shards and truth of an earlier run R (``<output root>/../R``), for each true solar-like star of shard i, the
  solar-like posterior of νmax and Δν under each νmax prior of ``validation.prior_ablation`` (the stored population
  prior, flat in log νmax, a log-normal of width W): quantiles, PIT, and the grid's νmax range; with the star's
  amplitude and G. Writes ``ablation_<i>.json``; no likelihood is recomputed (study 26).
* ``prior-ablation-summary --ablation-stage reweight --n-shards N``: gathers them into ``ablation.npz``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``S``               S           stars in the input file
``N``               N           indices of the shard stage
``i``               i           this shard
``u``               u           the PIT value: posterior mass below the truth
``w_c``             w_c         posterior mass of cell c of the solar-like grid
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BC, "The per-star step" and "The outputs";
design/M5d_compute.md, D1 and D2.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from . import provenance
from .registry import task
from .runner import missing_indices

LIGHTCURVES = "lightcurves.h5"


def star_slice(index: int, count: int, n_stars: int) -> slice:
    return slice(index * n_stars // count, (index + 1) * n_stars // count)


def names(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def n_stars_in(path) -> int:
    with h5py.File(path, "r") as h5:
        if "start" not in h5["sources"]:
            raise ValueError(f"{path} is not in the clean layout; shards read star slices of clean files")
        return int(h5["sources/source_id"].shape[0])


@task("self-challenge-set")
def self_challenge_set(ctx, preset: str = "default", n_stars: int = 0, seed: int = 0):
    """Draw a self-challenge set and write it in the clean layout (lightcurves.h5, truth.h5)."""
    from ..observations.hdf5_files import read_lightcurves, write_clean
    from ..validation.self_challenge import ChallengeConfig, make_self_challenge
    if n_stars < 1:
        raise ValueError("self-challenge-set needs --n-stars ≥ 1")
    if preset not in ("default", "matching_inference"):
        raise ValueError(f"--preset {preset!r}: default or matching_inference")
    config = (ChallengeConfig.matching_inference(n_stars=n_stars) if preset == "matching_inference"
              else ChallengeConfig(n_stars=n_stars))
    lc, truth = make_self_challenge(ctx.output_dir / "exchange", config, seed=seed)
    write_clean(ctx.output_dir / LIGHTCURVES, read_lightcurves(lc), producer="self-challenge-set")
    shutil.copy(truth, ctx.output_dir / "truth.h5")
    return {"n_stars": n_stars_in(ctx.output_dir / LIGHTCURVES)}


def refuse_neutral_on_real_data(path, allow: bool = False):
    """Raise if ``path`` holds real Gaia epochs (its ``gaia_release`` attribute) and the pipeline would run them with
    the neutral instrument model, unless ``allow`` (design/dr4_assumptions.md F1)."""
    import h5py
    with h5py.File(path, "r") as f:
        release = f.attrs.get("gaia_release")
    if release is not None and not allow:
        release = release.decode() if isinstance(release, bytes) else str(release)
        raise ValueError(f"{path} holds real Gaia {release} epochs and the pipeline's instrument model is neutral "
                         f"(error scale 1, no jitter, no outliers): fit the instrument first, or pass "
                         f"--allow-neutral-instrument (design/dr4_assumptions.md F1)")


def refuse_no_window(path, allow: bool = False):
    """Raise if ``path`` holds real DR4 epochs without each row's AF window field (``af_window``: files cleaned before
    2026-12-10), unless ``allow``: the likelihood would then miss the fainter window's offset, the G ≈ 13 step
    (``object_nuisance.window_offsets``; design/dr4_assumptions.md A10). DR3 and simulated files have no such field."""
    import h5py
    with h5py.File(path, "r") as f:
        release = f.attrs.get("gaia_release")
        has = "lightcurves" in f and "af_window" in f["lightcurves"]
    release = release.decode() if isinstance(release, bytes) else release
    if release == "DR4" and not has and not allow:
        raise ValueError(f"{path} holds DR4 epochs without the AF window field (cleaned before 2026-12-10): the "
                         f"likelihood would miss the G ≈ 13 window step; clean the epochs again, or pass "
                         f"--allow-no-window (design/dr4_assumptions.md A10)")


@task("pipeline-shard")
def pipeline_shard(ctx, lightcurves_stage: str = "", lightcurves: str = "", batch: int = 0,
                   solar_width: float | None = None, solar_ln_step: float | None = None,
                   solar_n_linewidth: int | None = None, solar_n_dnu_factor: int | None = None,
                   solar_tail_width: float | None = None, solar_tail_step: float | None = None,
                   mode_frequency_max: float | None = None, mode_ln_step: float | None = None,
                   mode_oversample: float | None = None, allow_neutral_instrument: bool = False):
    """Run the pipeline on this index's slice of stars, into shard_<index>/. On real Gaia epochs (a file that records
    its ``gaia_release``) it refuses to run with the neutral instrument model (DR4's errors taken as exact, no outliers:
    design/dr4_assumptions.md F1) unless ``allow_neutral_instrument`` says so."""
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.pipeline_files import run_pipeline
    from .diagnostics import compile_clock, device_memory
    if bool(lightcurves_stage) == bool(lightcurves):
        raise ValueError("pipeline-shard needs exactly one of --lightcurves-stage and --lightcurves")
    path = ctx.stage_dir(lightcurves_stage) / LIGHTCURVES if lightcurves_stage else Path(lightcurves)
    refuse_neutral_on_real_data(path, allow_neutral_instrument)
    opts = ctx.options
    grid = {cls: {k[len(cls) + 1:]: v for k, v in opts.items() if k.startswith(cls + "_") and v is not None}
            for cls in ("solar", "mode")}
    stars = star_slice(ctx.index, ctx.count, n_stars_in(path))
    with compile_clock() as clock:
        out = run_pipeline(path, ctx.output_dir / f"shard_{ctx.index:04d}", PopulationPriors(),
                           pipeline_version=provenance.code_id(), grid={k: v for k, v in grid.items() if v},
                           stars=stars, batch=batch)
    sec = out["star_seconds"]
    memory = device_memory()
    return {"n_stars": int(sec.size), "first_star": stars.start,
            "seconds_per_star_median": float(np.median(sec)) if sec.size else None,
            "compile_seconds": clock["seconds"],
            "device_peak_bytes": memory.get("peak_bytes_in_use") if memory else None}


@task("pipeline-merge")
def pipeline_merge(ctx, shards_stage: str = "shards", n_shards: int = 0):
    """Merge every shard into one estimates file and one likelihood file."""
    from ..star_inference.pipeline_files import merge_pipeline_outputs
    if n_shards < 1:
        raise ValueError("pipeline-merge needs --n-shards ≥ 1")
    missing = missing_indices(ctx.output_root, shards_stage, n_shards)
    if missing:
        raise RuntimeError(f"stage {shards_stage}: shards {missing} are not done")
    out = merge_pipeline_outputs([ctx.stage_dir(shards_stage) / f"shard_{i:04d}" for i in range(n_shards)],
                                 ctx.output_dir)
    return {"n_stars": out["n_stars"]}


def likelihood_overview(path) -> dict:
    """The star table and each class's cell counts of a likelihood file, without its cells (which can be GBs)."""
    with h5py.File(path, "r") as h5:
        stars = {k: v[()] for k, v in h5["stars"].items()}
        counts = {k: h5[k]["count"][()] for k in h5 if k != "stars" and "count" in h5[k]}
        version = str(h5.attrs["pipeline_version"])
    stars["status"] = np.array([s.decode() if isinstance(s, bytes) else str(s) for s in stars["status"]])
    return {"stars": stars, "counts": counts, "pipeline_version": version}


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


@task("pipeline-summary")
def pipeline_summary(ctx, merge_stage: str = "merge", set_stage: str = "", include: str = "",
                     shards_stage: str = "", calibration_stage: str = "", sources_stage: str = ""):
    """Collect what travels back: estimates, truth, included JSON files, calibration, sources, summary.json."""
    merged = ctx.stage_dir(merge_stage)
    shutil.copy(merged / "estimates.h5", ctx.output_dir / "estimates.h5")
    if set_stage and (ctx.stage_dir(set_stage) / "truth.h5").exists():
        shutil.copy(ctx.stage_dir(set_stage) / "truth.h5", ctx.output_dir / "truth.h5")
    for name in names(include):                                 # small JSON outputs of other stages
        for f in ctx.stage_dir(name).glob("*.json"):
            shutil.copy(f, ctx.output_dir / f"{name}_{f.name}")
    if calibration_stage:
        files = sorted(ctx.stage_dir(calibration_stage).glob("calibration_*.json"))
        rows = [r for f in files for r in json.loads(f.read_text())]
        write_json_atomic(ctx.output_dir / "calibration.json", rows)
    if sources_stage:
        with h5py.File(ctx.stage_dir(sources_stage) / LIGHTCURVES, "r") as h5:
            src = h5["sources"]
            table = {k: src[k][()].tolist() for k in ("source_id", "ra", "dec", "G", "count")}
        write_json_atomic(ctx.output_dir / "sources.json", table)
    lf = likelihood_overview(merged / "likelihoods.h5")
    status, counts = np.unique(lf["stars"]["status"], return_counts=True)
    sec = lf["stars"]["seconds"]
    summary = {"n_stars": int(sec.size), "status": dict(zip(status.tolist(), counts.tolist(), strict=True)),
               "seconds_per_star": {"median": float(np.median(sec)), "max": float(np.max(sec)),
                                    "total": float(np.sum(sec))},
               "cells_per_class": {k: int(np.median(c[c > 0])) if np.any(c > 0) else 0
                                   for k, c in lf["counts"].items()},
               "code_id": provenance.code_id(), "pipeline_version": lf["pipeline_version"],
               "run": ctx.run}
    if shards_stage:                                            # each shard's done marker: time, compile, memory
        keep = ("n_stars", "compile_seconds", "device_peak_bytes", "seconds_per_star_median")
        summary["shards"] = [
            {"index": m["index"], "host": m.get("host"), "seconds": m.get("seconds"),
             "peak_memory_bytes": m.get("peak_memory_bytes"),
             **{k: (m.get("result") or {}).get(k) for k in keep}}
            for m in sorted((json.loads(f.read_text()) for f in (ctx.stage_dir(shards_stage) / "done").glob("*.json")),
                            key=lambda m: m["index"])]
    tmp = ctx.output_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    tmp.replace(ctx.output_dir / "summary.json")
    return {"n_stars": int(sec.size)}


def pit(values, weights, truth) -> float:
    """Posterior mass below ``truth`` (half the mass at it): the probability integral transform."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    return float(weights[values < truth].sum() + 0.5 * weights[values == truth].sum())


@task("pipeline-calibration")
def pipeline_calibration(ctx, shards_stage: str = "shards", set_stage: str = "set"):
    """PIT values of νmax and Δν for the true solar-like stars of shard i (module docstring)."""
    from ..observations.hdf5_files import read_truth
    from ..star_inference.pipeline_files import read_likelihoods
    from ..stars.solar_like import large_separation
    truth = read_truth(ctx.stage_dir(set_stage) / "truth.h5")["truth"]
    classes = [c.decode() if isinstance(c, bytes) else str(c) for c in truth["variability_class"]]
    index = {int(s): i for i, s in enumerate(truth["source_id"])}
    lf = read_likelihoods(ctx.stage_dir(shards_stage) / f"shard_{ctx.index:04d}" / "likelihoods.h5")
    rows = []
    for j, source in enumerate(lf.stars["source_id"]):
        i = index[int(source)]
        row = {"source_id": int(source), "true_class": classes[i], "u_numax": None, "u_dnu": None}
        grid = lf.grid("solar_like", j)
        if classes[i] == "solar_like" and grid is not None:
            numax, c, _ = grid.values.T
            w = grid.posterior()
            row["u_numax"] = pit(numax, w, float(truth["numax"][i]))
            row["u_dnu"] = pit(c * large_separation(numax), w, float(truth["dnu"][i]))
        rows.append(row)
    write_json_atomic(ctx.output_dir / f"calibration_{ctx.index:04d}.json", rows)
    return {"n_stars": len(rows), "n_solar_like": sum(r["u_numax"] is not None for r in rows)}


@task("prior-ablation")
def prior_ablation(ctx, source_run: str = "e3-mixture-10k", shards_stage: str = "shards", set_stage: str = "set",
                   width: float = 0.3):
    """Posterior quantiles under each νmax prior for the true solar-like stars of shard i (module docstring)."""
    from ..observations.hdf5_files import read_truth
    from ..star_inference.pipeline_files import read_likelihoods, weighted_quantiles
    from ..stars.solar_like import large_separation
    from ..validation.prior_ablation import PRIORS, posterior
    source = ctx.output_root.parent / source_run
    truth = read_truth(source / set_stage / "truth.h5")["truth"]
    classes = [c.decode() if isinstance(c, bytes) else str(c) for c in truth["variability_class"]]
    index = {int(s): i for i, s in enumerate(truth["source_id"])}
    lf = read_likelihoods(source / shards_stage / f"shard_{ctx.index:04d}" / "likelihoods.h5")
    rows = []
    for j, sid in enumerate(lf.stars["source_id"]):
        i = index[int(sid)]
        grid = lf.grid("solar_like", j)
        if classes[i] != "solar_like" or grid is None:
            continue
        numax, c, _ = grid.values.T
        dnu = c * large_separation(numax)
        row = {"source_id": int(sid), "true_numax": float(truth["numax"][i]), "true_dnu": float(truth["dnu"][i]),
               "amplitude": float(truth["amplitude"][i]), "G": float(truth["G"][i]),
               "log10_numax_range": [float(np.log10(numax.min())), float(np.log10(numax.max()))]}
        for prior in PRIORS:
            w = posterior(grid, prior, width)
            row[f"{prior}_numax"] = [float(v) for v in weighted_quantiles(numax, w)]
            row[f"{prior}_dnu"] = [float(v) for v in weighted_quantiles(dnu, w)]
            row[f"{prior}_u_numax"] = pit(numax, w, row["true_numax"])
        rows.append(row)
    write_json_atomic(ctx.output_dir / f"ablation_{ctx.index:04d}.json", rows)
    return {"n_solar_like": len(rows)}


@task("prior-ablation-summary")
def prior_ablation_summary(ctx, ablation_stage: str = "reweight", n_shards: int = 100):
    """The ablation rows of every shard as arrays (``ablation.npz``; quantile columns median, 16 %, 84 %)."""
    from ..validation.prior_ablation import PRIORS
    rows, missing = [], []
    for i in range(n_shards):
        path = ctx.stage_dir(ablation_stage) / f"ablation_{i:04d}.json"
        if not path.exists():
            missing.append(i)
            continue
        rows += json.loads(path.read_text())
    if not rows:
        raise FileNotFoundError(f"no ablation rows (missing shards {missing})")
    out = {k: np.array([r[k] for r in rows], float) for k in ("true_numax", "true_dnu", "amplitude", "G",
                                                                   "log10_numax_range")}
    out["source_id"] = np.array([r["source_id"] for r in rows], np.int64)
    for prior in PRIORS:
        for k in ("numax", "dnu", "u_numax"):
            out[f"{prior}_{k}"] = np.array([r[f"{prior}_{k}"] for r in rows], float)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "ablation.npz", missing=np.array(missing, np.int64), **out)
    return {"n_stars": len(rows), "missing": missing}
