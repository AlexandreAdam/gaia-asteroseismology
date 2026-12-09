"""The amortized pipeline's stored data on the cluster: the epoch library and the held-out sets (M10.3; lab notebook A18).

Training draws its stars while it runs (``amortized.loader``) and stores nothing; what is stored is drawn here.

* ``epoch-library --n-positions M --seed S [--guard g]``: the DR4 epochs at M sky positions, split train /
  validation / test (``simulation.epoch_library``: validation and test are each one contiguous lune of ecliptic
  longitude, 36° wide, pole to pole, facing each other; their position drawn from S; positions within g degrees of a
  lune's edge unused), into ``library.h5``. One task; ~2 ms a position.
* ``training-set --n-stars K --seed S [--split validation] [--library-stage library] [--preset calibrated] [--one-mode]``:
  index i of the stage draws K stars of one split through the training stream's own code (``amortized.stream``:
  positions and epochs from the library's split, the preset's noise and systematics, the nested template's prior, the
  slice s = 0 with ``--one-mode``), from the stream ``stream_rng(S, split, i)``, so stored sets and the training stream
  never overlap. Source ids are 10⁷ + i K + j. It writes, in ``shard_<i>/``, the light curves in the clean layout and
  ``params.h5``: θ = (A, ν_c, Γ, s, c, r_BP, r_RP) in d⁻¹, the context (ra, dec, G, bp_rp, L, T_eff, the rows n; and
  the first epoch t₀, kept for bookkeeping, not read by the network), with the prior's settings, the split, the preset,
  the seed and the code id in its header; and ``instrument.h5``: the draw's drift left in the data, its shared bad epochs
  and the preset's instrument settings, which the exact likelihood needs (``stream.write_instrument``). The exchange file
  goes to node-local storage (``$TMPDIR``), not ceph. These are the held-out sets of A18's convention: validation
  serves training, the test set only the final evaluation. ``--domain t1`` keeps only the stars in T1's domain
  (``amortized.domain``), judged on the same tokens as the training loader's, so the held-out loss is T1's; under the
  v2 stream (``--preset calibrated_v2``) ``params.h5`` also holds each star's instrument draw (``jitter``,
  ``jitter_fit``, ``outlier_rate``, ``error_factor``), which the held-out tokens (``jitter_fit``, folded into σ) and
  the exact likelihood need.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_positions``     M           positions in the epoch library
``n_stars``         K           stars per shard
``seed``            S           the base seed of a stream
``split``           —           train, validation or test (the library's split, and the stream's)
``t0``              t₀          the star's first epoch [TCB d since 2010.0]
``n_rows``          n           the star's rows after cleaning
``domain``          S           keep only the stars of this domain ("t1"; "": all)
``jitter_fit``      ĵ           the v2 stream's fitted jitter of a star (folded into its tokens' σ)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A18, "The star encoder: epochs as tokens" and "The first
paper: the plan"; the model and the code (notes/model), Chapter B2, "One family: the nested template".
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
from pathlib import Path

import numpy as np

from . import provenance
from .registry import task

ID_BASE = 10_000_000
LIBRARY = "library.h5"


@task("epoch-library")
def epoch_library(ctx, n_positions: int = 0, seed: int = 0, guard: float = 0.0):
    """Compute the epoch library: DR4 epochs at sky positions split train / validation / test."""
    from ..simulation.epoch_library import build_epoch_library, write_epoch_library
    if n_positions < 3:
        raise ValueError("epoch-library needs --n-positions ≥ 3")
    library = build_epoch_library(n_positions, np.random.default_rng([seed, ctx.index]), split_seed=seed, guard=guard)
    write_epoch_library(ctx.output_dir / LIBRARY, library, seed=seed, code_id=provenance.code_id())
    return {"n_positions": len(library), "transits_median": float(np.median(library.count))}


@task("training-set")
def training_set(ctx, n_stars: int = 0, seed: int = 0, split: str = "validation", library_stage: str = "",
                 preset: str = "calibrated", one_mode: bool = False, lsp: bool = False, g_only: bool = False,
                 domain: str = "", prior: str = ""):
    """Draw one shard of a stored set of one split: light curves and their parameters (module docstring)."""
    from ..amortized.stream import (
        CONTEXT,
        PARAMS,
        challenge_config,
        stream_rng,
        theta_by_source,
        write_instrument,
        write_params,
    )
    from ..observations.hdf5_files import read_lightcurves, write_clean
    from ..simulation.epoch_library import SPLITS, read_epoch_library
    from ..validation.self_challenge import draw_challenge, write_challenge_lightcurves
    if n_stars < 1:
        raise ValueError("training-set needs --n-stars ≥ 1")
    if split not in SPLITS:
        raise ValueError(f"--split {split!r}: one of {sorted(SPLITS)}")
    library = read_epoch_library(ctx.stage_dir(library_stage) / LIBRARY) if library_stage else None
    if one_mode and lsp:
        raise ValueError("--lsp draws the whole template with its LSP, not the one-mode slice")
    from .posterior_training import template_prior
    prior_name = prior
    prior = template_prior(not one_mode, lsp, prior_name)       # ``prior``: a ``stars.seismic_prior`` version (T1.22)
    from ..amortized.stream import G_ONLY
    config = challenge_config(n_stars, library=library, split=split, prior=prior, preset=preset,
                              overrides=G_ONLY if g_only else None)
    challenge = draw_challenge(config, stream_rng(seed, split, ctx.index))
    if domain:                                   # the stars the training loader would keep (amortized.domain)
        from ..amortized.domain import select
        from ..amortized.stream import draw_tokens
        from ..stars.selection import DOMAINS
        keep = {int(t.source_id) for t in select(draw_tokens(challenge), DOMAINS[domain])}
        challenge = dataclasses.replace(challenge, **{
            name: {k: np.asarray(v)[np.isin(np.asarray(table["source_id"], np.int64), list(keep))]
                   for k, v in table.items()}
            for name, table in (("sources", challenge.sources), ("rows", challenge.rows), ("truth", challenge.truth))})

    new_id = {int(s): ID_BASE + ctx.index * n_stars + j for j, s in enumerate(challenge.sources["source_id"])}
    for table in (challenge.sources, challenge.rows, challenge.truth):
        table["source_id"] = np.array([new_id[int(s)] for s in table["source_id"]], np.int64)
    out = ctx.output_dir / f"shard_{ctx.index:04d}"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:       # node-local, not ceph
        lcf = read_lightcurves(write_challenge_lightcurves(challenge, Path(tmp) / "exchange.h5"))
        write_clean(out / "lightcurves.h5", lcf, producer="training-set")

    theta = theta_by_source(challenge.truth)
    ids = [int(src.source_id) for src in lcf.sources]
    columns = {"source_id": np.array(ids, np.int64),
               **{k: np.array([theta[i][j] for i in ids]) for j, k in enumerate(PARAMS)},
               "n_rows": np.array([lc.t.size for lc in lcf.lightcurves], np.int64),
               "t0": np.array([float(np.min(lc.t)) if lc.t.size else np.nan for lc in lcf.lightcurves])}
    for k in ("ra", "dec", "G", "bp_rp", "L", "Teff"):
        columns[k] = np.array([getattr(src, k) for src in lcf.sources], float)
    truth_row = {int(s): j for j, s in enumerate(challenge.truth["source_id"])}
    drawn = {"jitter_fit": "jitter_fit", "outlier_rate": "outlier_rate", "error_factor": "error_factor"}
    if "jitter_fit" in challenge.truth:            # a jitter drawn per star: its true value too
        drawn["jitter"] = "error_jitter"
    for k, name in drawn.items():
        if name in challenge.truth:
            columns[k] = np.array([float(challenge.truth[name][truth_row[i]]) for i in ids])
    write_params(out / "params.h5", columns, file_kind="training_params", parameters=list(PARAMS),
                 context=list(CONTEXT), prior=dataclasses.asdict(prior), split=split, preset=preset, seed=seed,
                 index=ctx.index, library=library_stage, code_id=provenance.code_id())
    write_instrument(out / "instrument.h5", challenge, config)
    return {"n_stars": len(ids), "rows_median": float(np.median(columns["n_rows"]))}
