"""The pipeline as tasks: a set, its shards, their merge, and the summary that comes back (design M5d, D1–D2).

A pipeline run is the stage graph

    set (1) → shards (N) → merge (1) → summary (1),

* ``self_challenge_set``: draws a self-challenge set (``validation.self_challenge``) and writes it in the clean
  layout, so shards can read star slices. Config: ``preset`` (``"default"`` or ``"matching_inference"``),
  ``n_stars``, ``seed``, ``overrides`` (fields of ``ChallengeConfig``).
* ``pipeline_shard``: ``run_pipeline`` on stars ⌊iS/N⌋ … ⌊(i+1)S/N⌋ − 1 of the input (S stars, N indices),
  into ``shard_<i>/``. Config: ``input`` (``{"stage": name}``: that stage's ``lightcurves.h5``; or ``{"path":
  p}``: a clean-layout file), ``grid`` (the cells' options, as in ``run_pipeline``), ``batch`` (stars per compiled call: the GPU path; 0 one
  star at a time). The pipeline version is the code id.
* ``pipeline_merge``: ``merge_pipeline_outputs`` over every shard, in order; fails naming missing shards.
* ``pipeline_summary``: what travels back: the estimates file, the truth file if there is one, the JSON files of
  the stages in ``config["include"]`` (prefixed by the stage), and ``summary.json`` (stars per status, seconds per
  star, cells per class).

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


def input_path(ctx) -> Path:
    spec = ctx.config.get("input", {})
    if "stage" in spec:
        return ctx.inputs[spec["stage"]] / LIGHTCURVES
    if "path" in spec:
        return Path(spec["path"])
    raise ValueError("pipeline_shard needs config.input = {'stage': name} or {'path': file}")


def n_stars_in(path) -> int:
    with h5py.File(path, "r") as h5:
        if "start" not in h5["sources"]:
            raise ValueError(f"{path} is not in the clean layout; shards read star slices of clean files")
        return int(h5["sources/source_id"].shape[0])


@task("self_challenge_set")
def self_challenge_set(ctx):
    from ..observations.hdf5_files import read_lightcurves, write_clean
    from ..validation.self_challenge import ChallengeConfig, make_self_challenge
    c = ctx.config
    kw = dict(c.get("overrides", {}), n_stars=int(c["n_stars"]))
    config = ChallengeConfig.matching_inference(**kw) if c.get("preset") == "matching_inference" \
        else ChallengeConfig(**kw)
    raw = ctx.output_dir / "exchange"
    lc, truth = make_self_challenge(raw, config, seed=int(c["seed"]))
    write_clean(ctx.output_dir / LIGHTCURVES, read_lightcurves(lc), producer="self_challenge_set")
    shutil.copy(truth, ctx.output_dir / "truth.h5")
    return {"n_stars": n_stars_in(ctx.output_dir / LIGHTCURVES)}


@task("pipeline_shard")
def pipeline_shard(ctx):
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.pipeline_files import run_pipeline
    path = input_path(ctx)
    stars = star_slice(ctx.index, ctx.count, n_stars_in(path))
    out = run_pipeline(path, ctx.output_dir / f"shard_{ctx.index:04d}", PopulationPriors(),
                       pipeline_version=provenance.code_id(), grid=ctx.config.get("grid", {}),
                       stars=stars, batch=int(ctx.config.get("batch", 0)))
    sec = out["star_seconds"]
    return {"n_stars": int(sec.size), "first_star": stars.start,
            "seconds_per_star_median": float(np.median(sec)) if sec.size else None}


@task("pipeline_merge")
def pipeline_merge(ctx):
    from ..star_inference.pipeline_files import merge_pipeline_outputs
    (shards,) = ctx.stage.depends_on
    missing = missing_indices(ctx.run, shards, ctx.output_dir.parent)
    if missing:
        raise RuntimeError(f"stage {shards}: shards {missing} are not done")
    n = ctx.run.stage(shards).count
    out = merge_pipeline_outputs([ctx.inputs[shards] / f"shard_{i:04d}" for i in range(n)], ctx.output_dir)
    return {"n_stars": out["n_stars"]}


@task("pipeline_summary")
def pipeline_summary(ctx):
    from ..star_inference.pipeline_files import read_likelihoods
    merged = ctx.inputs[ctx.config.get("merge", "merge")]
    shutil.copy(merged / "estimates.h5", ctx.output_dir / "estimates.h5")
    if "set" in ctx.config and (ctx.inputs[ctx.config["set"]] / "truth.h5").exists():
        shutil.copy(ctx.inputs[ctx.config["set"]] / "truth.h5", ctx.output_dir / "truth.h5")
    for name in ctx.config.get("include", []):                 # small JSON outputs of other stages
        for f in ctx.inputs[name].glob("*.json"):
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
               "run_hash": ctx.run.run_hash}
    tmp = ctx.output_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    tmp.replace(ctx.output_dir / "summary.json")
    return {"n_stars": len(lf)}
