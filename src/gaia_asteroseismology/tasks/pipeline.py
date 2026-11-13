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
  work in its done marker.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``S``               S           stars in the input file
``N``               N           indices of the shard stage
``i``               i           this shard
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The per-star step" and "The outputs";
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


@task("pipeline-shard")
def pipeline_shard(ctx, lightcurves_stage: str = "", lightcurves: str = "", batch: int = 0,
                   solar_width: float | None = None, solar_ln_step: float | None = None,
                   solar_n_linewidth: int | None = None, solar_n_dnu_factor: int | None = None,
                   solar_tail_width: float | None = None, solar_tail_step: float | None = None,
                   mode_frequency_max: float | None = None, mode_ln_step: float | None = None,
                   mode_oversample: float | None = None):
    """Run the pipeline on this index's slice of stars, into shard_<index>/."""
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.pipeline_files import run_pipeline
    from .diagnostics import compile_clock, device_memory
    if bool(lightcurves_stage) == bool(lightcurves):
        raise ValueError("pipeline-shard needs exactly one of --lightcurves-stage and --lightcurves")
    path = ctx.stage_dir(lightcurves_stage) / LIGHTCURVES if lightcurves_stage else Path(lightcurves)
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


@task("pipeline-summary")
def pipeline_summary(ctx, merge_stage: str = "merge", set_stage: str = "", include: str = "",
                     shards_stage: str = ""):
    """Collect what travels back: estimates, truth, included JSON files, summary.json."""
    from ..star_inference.pipeline_files import read_likelihoods
    merged = ctx.stage_dir(merge_stage)
    shutil.copy(merged / "estimates.h5", ctx.output_dir / "estimates.h5")
    if set_stage and (ctx.stage_dir(set_stage) / "truth.h5").exists():
        shutil.copy(ctx.stage_dir(set_stage) / "truth.h5", ctx.output_dir / "truth.h5")
    for name in names(include):                                 # small JSON outputs of other stages
        for f in ctx.stage_dir(name).glob("*.json"):
            shutil.copy(f, ctx.output_dir / f"{name}_{f.name}")
    lf = read_likelihoods(merged / "likelihoods.h5")
    status, counts = np.unique(lf.stars["status"].astype(str), return_counts=True)
    sec = lf.stars["seconds"]
    summary = {"n_stars": len(lf), "status": dict(zip(status.tolist(), counts.tolist(), strict=True)),
               "seconds_per_star": {"median": float(np.median(sec)), "max": float(np.max(sec)),
                                    "total": float(np.sum(sec))},
               "cells_per_class": {k: int(np.median(c["count"][c["count"] > 0])) if np.any(c["count"] > 0) else 0
                                   for k, c in lf.classes.items()},
               "code_id": provenance.code_id(), "pipeline_version": str(lf.attrs["pipeline_version"]),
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
    return {"n_stars": len(lf)}
