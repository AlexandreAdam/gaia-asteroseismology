"""The instrument's calibration as tasks: how much each simulated star tells about the drift (study 28; A27).

* ``drift-information --kind template|population --n-stars S --n-positions P --seed K --ratio-scatter s``: index i
  builds the epoch library of P positions (the same for every index: its seed is K) and draws S stars of the
  self-challenge with the default preset, from the stream ``stream_rng(K, "train", set code, i)``: over the nested
  template's training prior (``template``) or the population's classes (``population``). Each star's information on a
  G-band drift against its quiet twin, in four readings (``validation.drift_calibration``), into
  ``drift_<i>.npz``. One CPU; the likelihood's solvers run eagerly, about 2 s a star.
* ``drift-information-summary --stages template,population --counts 10,20``: every index's file of each stage,
  concatenated per stage, into ``drift_information.npz`` (keys ``<stage>/<column>``, and ``periods``): what is
  fetched.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_stars``         S           stars drawn by one index
``n_positions``     P           positions of the epoch library
``ratio_scatter``   s_r         scatter of the band ratios about their law
``R_*``             R(P)        a reading's information over the quiet twin's (per drift period)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A27, "Study 28".
"""
from __future__ import annotations

import numpy as np

from .registry import task

SETS = {"template": 0, "population": 1}


@task("drift-information")
def drift_information_task(ctx, kind: str = "population", n_stars: int = 200, n_positions: int = 2000, seed: int = 28,
                           ratio_scatter: float = 0.15, prior: str = ""):
    """Each star's information on the drift against its quiet twin, for index i (module docstring); ``prior``: the
    seismic prior's version, required for ``kind`` "template"."""
    prior_name = prior
    from ..amortized.stream import stream_rng
    from ..simulation.epoch_library import build_epoch_library
    from ..simulation.template_prior import TemplatePrior
    from ..validation.drift_calibration import PERIODS, draw, measure
    if kind not in SETS:
        raise ValueError(f"kind {kind!r}: one of {sorted(SETS)}")
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    from ..stars.seismic_prior import seismic_prior
    prior = TemplatePrior.from_seismic(seismic_prior(prior_name)) if kind == "template" else None
    stars = draw(n_stars, library, stream_rng(seed, "train", SETS[kind], ctx.index), prior=prior)
    out = measure(stars, seed=seed, ratio_scatter=ratio_scatter)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.output_dir / f"drift_{ctx.index:04d}.tmp.npz"
    np.savez(tmp, periods=PERIODS, **out)
    tmp.replace(ctx.output_dir / f"drift_{ctx.index:04d}.npz")
    return {"n_stars": int(len(out.get("nu", [])))}


@task("drift-information-summary")
def drift_information_summary(ctx, stages: str = "template,population", counts: str = "10,20"):
    """The per-index files of each stage concatenated into ``drift_information.npz`` (module docstring)."""
    names = [s for s in stages.split(",") if s]
    numbers = [int(c) for c in counts.split(",")]
    out, missing, periods = {}, [], None
    for name, count in zip(names, numbers, strict=True):
        parts = []
        for i in range(count):
            path = ctx.stage_dir(name) / f"drift_{i:04d}.npz"
            if not path.exists():
                missing.append(f"{name}/{i}")
                continue
            with np.load(path, allow_pickle=False) as f:
                if "nu" in f.files:
                    parts.append({k: f[k] for k in f.files if k != "periods"})
                periods = f["periods"]
        for key in (parts[0] if parts else {}):
            out[f"{name}/{key}"] = np.concatenate([p[key] for p in parts])
    if periods is None:
        raise FileNotFoundError(f"no drift files (missing {missing})")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "drift_information.npz", periods=periods, missing=np.array(missing), **out)
    return {"stars": {n: int(out[f"{n}/nu"].size) if f"{n}/nu" in out else 0 for n in names}, "missing": missing}
