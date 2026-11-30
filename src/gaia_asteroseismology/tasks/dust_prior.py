"""Each star's prior on A₀ from the dust maps, over a star list in shards (T1.7; lab notebook A34).

* ``dust-prior --star-file F --map-dir M``: index i of N takes the stars i, i + N, i + 2N, … of ``F`` (an ``.npz``
  with ``source_id``, ``l``, ``b``, ``dec`` [deg], ``parallax``, ``parallax_error`` [mas]) and writes
  ``prior_<i>.npz``: their source_id and ``stars.dust_prior.DustMaps(M).prior`` (mean, sd, region, a0_sfd, distance),
  stars of ``chunk`` at a time. The zero point is always stated, never assumed (design/dr4_assumptions.md C2):
  ``zero_point`` a number in mas (ϖ − zero_point is used; Lindegren et al. 2021's DR3 mean, −0.017 mas, until the
  per-star correction is wired), or ``corrected`` (the file's ``parallax_corrected`` column, as study 50's list has, or
  its parallax as given); empty raises. Relative paths are under the
  project's folder of the results root, beside the runs.
* ``dust-prior-summary --from-stage S --from-count N``: every shard into one ``dust_prior.npz`` (sorted by
  source_id) and ``summary.json``: stars per region, the prior's median mean and sd per region (what is fetched; the
  thermometer reads the npz by source_id).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``mean``, ``sd``    μ, σ        the prior on A₀ [mag] (``stars.dust_prior``)
``region``          —           which map gave it, 1–5 (``stars.dust_prior.REGIONS``)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "The prior on the extinction"; the lab notebook
(notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together".
"""
from __future__ import annotations

import json

import numpy as np

from .registry import task

COLUMNS = ("source_id", "l", "b", "dec", "parallax", "parallax_error")
FIELDS = ("mean", "sd", "region", "a0_sfd", "distance")


@task("dust-prior")
def dust_prior(ctx, star_file: str = "", map_dir: str = "", zero_point: str = "", chunk: int = 20000):
    """The prior on A₀ for this index's share of the star list (module docstring)."""
    from pathlib import Path

    from ..stars.dust_prior import DustMaps
    if not star_file or not map_dir:
        raise ValueError("dust-prior needs --star-file and --map-dir")
    if not zero_point.strip():
        raise ValueError("dust-prior needs --zero-point: a number in mas, or 'corrected' (design/dr4_assumptions.md C2)")
    base = Path(ctx.output_root).parent if hasattr(ctx, "output_root") else Path(".")
    star_file, map_dir = (str(p if Path(p).is_absolute() else base / p) for p in (star_file, map_dir))
    with np.load(star_file) as z:
        missing = [c for c in COLUMNS if c not in z.files]
        if missing:
            raise ValueError(f"{star_file} lacks {missing}")
        rows = slice(ctx.index, None, ctx.count)
        stars = {c: np.asarray(z[c])[rows] for c in COLUMNS}
        corrected = np.asarray(z["parallax_corrected"])[rows] if "parallax_corrected" in z.files else None
    if zero_point.strip() == "corrected":
        stars["parallax"] = corrected if corrected is not None else stars["parallax"]
    else:
        stars["parallax"] = stars["parallax"] - float(zero_point)
    maps = DustMaps(map_dir)
    n = stars["l"].size
    out = {f: [] for f in FIELDS}
    for start in range(0, n, chunk):
        s = slice(start, start + chunk)
        part = maps.prior(stars["l"][s], stars["b"][s], stars["dec"][s], stars["parallax"][s],
                          stars["parallax_error"][s])
        for f in FIELDS:
            out[f].append(part[f])
        print(f"{min(start + chunk, n)} of {n} stars", flush=True)
    arrays = {f: np.concatenate(v) if v else np.zeros(0) for f, v in out.items()}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.output_dir / f"prior_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, source_id=stars["source_id"], **arrays)
    tmp.replace(ctx.output_dir / f"prior_{ctx.index:03d}.npz")
    return {"stars": int(n), **{f"region_{r}": int(np.sum(arrays["region"] == r)) for r in range(1, 6)}}


@task("dust-prior-summary")
def dust_prior_summary(ctx, from_stage: str = "prior", from_count: int = 0):
    """Every shard into ``dust_prior.npz`` and ``summary.json`` (module docstring)."""
    from ..stars.dust_prior import REGIONS
    if from_count < 1:
        raise ValueError("dust-prior-summary needs --from-count")
    files = [ctx.stage_dir(from_stage) / f"prior_{i:03d}.npz" for i in range(from_count)]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are missing")
    parts = [dict(np.load(f)) for f in files]
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in ("source_id", *FIELDS)}
    order = np.argsort(arrays["source_id"])
    arrays = {k: v[order] for k, v in arrays.items()}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "dust_prior.npz", **arrays)
    summary = {}
    for r, name in REGIONS.items():
        sel = arrays["region"] == r
        summary[name] = {"stars": int(sel.sum()),
                         "median_mean": float(np.median(arrays["mean"][sel])) if sel.any() else None,
                         "median_sd": float(np.median(arrays["sd"][sel])) if sel.any() else None}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"stars": int(order.size)}
