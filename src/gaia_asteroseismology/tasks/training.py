"""Training sets for the amortized pipeline: simulated stars with known parameters, in shards (M10.3; lab notebook A18).

``training-set --n-stars K --seed S [--preset default] [--one-mode]``: index i of the stage draws K stars with the self-challenge's
generative model (``validation.self_challenge.draw_challenge``: sky position, G, L, T_eff, Gaia DR4 epochs at that
position, the noise model and, with the ``default`` preset, blends, drift, outliers and unusable rows), each star's
signal drawn from the nested template's training prior (``simulation.template_prior.TemplatePrior``) instead of the
population's classes (with ``--one-mode``, the slice s = 0: experiment 1 of A18). Its random stream is seeded by (S, i), so every shard is reproducible and independent of the
others, and its source ids are 10⁷ + i K + j, unique across shards. It writes, in ``shard_<i>/``:

* ``lightcurves.h5``: the light curves in the clean layout (the file format the pipeline and the training loader read),
  cleaned as real files are;
* ``params.h5``: per star, aligned with the light curves' sources, θ = (A, ν_c, Γ, s, c) in d⁻¹, and the context the
  networks are conditioned on (ra, dec, G, bp_rp, L, T_eff, the number of rows n and the start time t₀ = the first
  epoch), with a few nuisance truths (blended, n_outliers) for diagnostics.

The exchange file is written to node-local temporary storage (``$TMPDIR``), not to ceph. The prior's settings, the
preset, the seed and the code id are recorded in ``params.h5``'s header.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_stars``         K           stars per shard
``seed``            S           the base seed; shard i uses (S, i)
``amplitude``       A           total rms of the signal [relative flux]
``frequency``       ν_c         natural frequency of the central mode [d⁻¹]
``linewidth``       Γ           its linewidth ν_c / Q [d⁻¹]
``shape``           s           one mode (0) to solar-like (1)
``dnu_factor``      c           Δν / Δν_SR(ν_c)
``t0``              t₀          the star's first epoch [TCB d since 2010.0]
``n_rows``          n           the star's rows after cleaning
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A18, "The star encoder: epochs as tokens" and "The first
paper: the plan"; the model and the code (notes/model), Chapter B2, "One family: the nested template".
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from . import provenance
from .registry import task

ID_BASE = 10_000_000
PARAMS = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor")
CONTEXT = ("ra", "dec", "G", "bp_rp", "L", "Teff")


def shard_dir(ctx) -> Path:
    return ctx.output_dir / f"shard_{ctx.index:04d}"


@task("training-set")
def training_set(ctx, n_stars: int = 0, seed: int = 0, preset: str = "default", one_mode: bool = False):
    """Draw one shard of a training set: light curves and their parameters (module docstring)."""
    from ..observations.hdf5_files import read_lightcurves, write_clean
    from ..simulation.template_prior import TemplatePrior
    from ..validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    if n_stars < 1:
        raise ValueError("training-set needs --n-stars ≥ 1")
    if preset not in ("default", "matching_inference"):
        raise ValueError(f"--preset {preset!r}: default or matching_inference")
    prior = TemplatePrior(shape_range=(0.0, 0.0)) if one_mode else TemplatePrior()
    make = ChallengeConfig.matching_inference if preset == "matching_inference" else ChallengeConfig
    config = make(n_stars=n_stars, signal_prior=prior)
    challenge = draw_challenge(config, np.random.default_rng([seed, ctx.index]))

    new_id = {int(s): ID_BASE + ctx.index * n_stars + j for j, s in enumerate(challenge.sources["source_id"])}
    for table in (challenge.sources, challenge.rows, challenge.truth):
        table["source_id"] = np.array([new_id[int(s)] for s in table["source_id"]], np.int64)

    out = shard_dir(ctx)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:       # node-local, not ceph
        exchange = write_challenge_lightcurves(challenge, Path(tmp) / "exchange.h5")
        lcf = read_lightcurves(exchange)
        write_clean(out / "lightcurves.h5", lcf, producer="training-set")

    truth = challenge.truth
    row_of = {int(s): j for j, s in enumerate(truth["source_id"])}
    order = [row_of[int(src.source_id)] for src in lcf.sources]
    q = np.asarray(truth["Q"], float)[order]
    nu_c = np.asarray(truth["numax"], float)[order]                   # d⁻¹ in memory (files hold µHz)
    columns = {"source_id": np.array([src.source_id for src in lcf.sources], np.int64),
               "amplitude": np.asarray(truth["nested_template_total_rms"], float)[order],
               "frequency": nu_c, "linewidth": nu_c / q,
               "shape": np.asarray(truth["nested_template_shape"], float)[order],
               "dnu_factor": np.asarray(truth["nested_template_dnu_factor"], float)[order],
               "n_rows": np.array([lc.t.size for lc in lcf.lightcurves], np.int64),
               "t0": np.array([float(np.min(lc.t)) if lc.t.size else np.nan for lc in lcf.lightcurves]),
               "blended": np.asarray(truth.get("blended", np.zeros(len(order), bool)), bool)[order],
               "n_outliers": np.asarray(truth.get("n_outliers", np.zeros(len(order))), float)[order]}
    sid = {int(s): j for j, s in enumerate(challenge.sources["source_id"])}
    src_order = [sid[int(s)] for s in columns["source_id"]]
    for k in CONTEXT:
        columns[k] = np.asarray(challenge.sources[k], float)[src_order]
    tmp_path = out / "params.h5.tmp"
    with h5py.File(tmp_path, "w") as h5:
        group = h5.create_group("params")
        for k, v in columns.items():
            group.create_dataset(k, data=v)
        h5.attrs.update(file_kind="training_params", parameters=json.dumps(PARAMS), context=json.dumps(CONTEXT),
                        prior=json.dumps(dataclasses.asdict(prior)), preset=preset, seed=seed, index=ctx.index,
                        code_id=provenance.code_id())
    tmp_path.replace(out / "params.h5")
    return {"n_stars": int(columns["source_id"].size), "rows_median": float(np.median(columns["n_rows"]))}


def read_params(path) -> dict:
    """A shard's params.h5: the columns, and the header (prior settings, preset, seed)."""
    with h5py.File(path, "r") as h5:
        columns = {k: v[()] for k, v in h5["params"].items()}
        attrs = dict(h5.attrs)
    attrs["prior"] = json.loads(attrs["prior"])
    return {"columns": columns, "attrs": attrs}
