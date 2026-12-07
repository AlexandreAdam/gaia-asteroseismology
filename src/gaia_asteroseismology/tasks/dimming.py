"""One-sided dimming flagged on every T1 candidate (study 125; PLAN T1.26; lab notebook A76; ``observations.dimming``).

* ``dip-flags --clean C --batches B --thermometer T``: index i of N takes clean files i, i + N, … of C; every star in
  T1's band by T (status 0, ``amortized.domain.T1``) and G range (``star_list.G_T1``) gets the statistic of its G epochs
  (``observations.dimming.one_sided``: n₋, n₊, the robust scale, the deepest residual, ρ, the binomial tail p, the flag,
  0 none, 1 candidate, 2 clear, and the mirror's flag). Writes ``dips_<i>.npz``, one row a star.
* ``dip-flags-summary --from-stage S --from-count N [--from-dir D --hold-out-sky test]``: the shards into ``dips.npz`` (sorted by source_id) and
  ``summary.json`` (stars, candidates, clear; the mirror's counts, the same rules on the light curves turned upside
  down, as the chance level). With D, another run's shards; with ``--hold-out-sky``, DR4's held-out sky's stars dropped
  (2026-12-04: v0 counted them; the held-out sky is kept from every measurement until the unveil).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_low``           n₋          epochs more than k s below the running median
``n_high``          n₊          epochs more than k s above
``p``               p           the binomial tail of n₋ among n₋ + n₊
``ratio``           ρ           the third-deepest residual over the third-highest
``mirror``          —           the flag of the light curve turned upside down: the chance level
``flag``            —           0 none, 1 candidate, 2 clear
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A76, "One-sided dimming".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..validation.held_out_sky import HELD_OUT
from .registry import task

COLUMNS = ("n_low", "n_high", "scale", "deepest", "ratio", "p", "flag", "mirror", "epochs")


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


@task("dip-flags")
def dimming_flags(ctx, clean: str = "", batches: int = 0, thermometer: str = ""):
    """This index's clean files: every T1 star's one-sided-dimming statistic (module docstring)."""
    from ..amortized.domain import T1
    from ..observations.dimming import one_sided
    from ..observations.hdf5_files import read_lightcurves
    from ..stars.star_list import G_T1
    from .epoch_files import clean_file_of
    if not clean or batches <= 0 or not thermometer:
        raise ValueError("dip-flags needs --clean, --batches and --thermometer")
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        ok = np.asarray(f["status"]) == 0
        inside = ok & T1.inside(np.asarray(f["ell"], float), 10 ** np.asarray(f["tau"], float))
        band = set(np.asarray(f["source_id"], np.int64)[inside].tolist())
    rec = {k: [] for k in ("source_id", "G", "bp_rp", *COLUMNS)}
    counts = {"files": 0, "stars": 0, "outside": 0, "kept": 0}
    for k in range(ctx.index, batches, ctx.count):
        path = clean_file_of(_path(ctx, clean), k)
        if path is None:
            continue
        counts["files"] += 1
        lcf = read_lightcurves(path)
        for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
            counts["stars"] += 1
            if int(src.source_id) not in band or not (G_T1[0] <= src.G <= G_T1[1]):
                counts["outside"] += 1
                continue
            g = lc.in_band("G").to("relative_flux")
            y = np.asarray(g.value, float)
            y = y / np.median(y) - 1.0 if np.median(y) > 0.5 else y
            r = one_sided(g.epochs.t, y)
            counts["kept"] += 1
            for name, v in (("source_id", int(src.source_id)), ("G", src.G), ("bp_rp", src.bp_rp),
                            *((c, r[c]) for c in COLUMNS)):
                rec[name].append(v)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / f"dips_{ctx.index:04d}.part.npz"
    np.savez(part, **{k: np.asarray(v) for k, v in rec.items()})
    part.replace(ctx.output_dir / f"dips_{ctx.index:04d}.npz")
    return counts


@task("dip-flags-summary")
def dimming_flags_summary(ctx, from_stage: str = "dip-flags", from_count: int = 0, from_dir: str = "",
                      hold_out_sky: str = HELD_OUT, quality: str = ""):
    """The shards into ``dips.npz`` and ``summary.json`` (module docstring); with ``from_dir``, another run's shards;
    the stars of ``hold_out_sky`` dropped (DR4's held-out sky by default, kept from every measurement until the
    unveil; ``none`` keeps every star: ``held_out_sky.leave_out``). ``quality``: a quality-flags file; each star's
    flags are kept in ``dips.npz`` (``quality``) and the summary counts the clear and candidate stars without a flag for
    the law (no colour, unconstrained extinction, a blend: study 129 found 37 % of the clear stars blended)."""
    from ..observations.dimming import FLAGS
    from ..validation.held_out_sky import leave_out
    from .runner import missing_indices
    if from_count < 1:
        raise ValueError("dip-flags-summary needs --from-count")
    if from_dir:
        stage_dir = _path(ctx, from_dir)
        missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    else:
        stage_dir = ctx.stage_dir(from_stage)
        missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    parts = [dict(np.load(stage_dir / f"dips_{i:04d}.npz")) for i in range(from_count)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n_read = int(out["source_id"].size)
    keep = ~leave_out(np.asarray(out["source_id"], np.int64), hold_out_sky)
    out = {k: v[keep] for k, v in out.items()}
    order = np.argsort(out["source_id"])
    out = {k: v[order] for k, v in out.items()}
    blend = None
    if quality:
        from ..stars.quality_flags import LAW_EXCLUDE, row_of
        with np.load(_path(ctx, quality)) as f:
            q = {k: f[k] for k in ("source_id", "flags")}
        r = row_of(out["source_id"], q["source_id"])
        out["quality"] = np.where(r >= 0, np.asarray(q["flags"], np.int64)[np.maximum(r, 0)], 0)
        blend = (out["quality"] & LAW_EXCLUDE) > 0
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "dips.npz", **out)
    summary = {"stars_read": n_read, "stars": int(out["source_id"].size),
               "candidate": int(np.sum(out["flag"] == FLAGS["candidate"])),
               "clear": int(np.sum(out["flag"] == FLAGS["clear"])),
               "mirror_candidate": int(np.sum(out["mirror"] == FLAGS["candidate"])),
               "mirror_clear": int(np.sum(out["mirror"] == FLAGS["clear"]))}
    if blend is not None:
        summary.update({"clear_unflagged": int(np.sum((out["flag"] == FLAGS["clear"]) & ~blend)),
                        "candidate_unflagged": int(np.sum((out["flag"] == FLAGS["candidate"]) & ~blend)),
                        "mirror_clear_unflagged": int(np.sum((out["mirror"] == FLAGS["clear"]) & ~blend))})
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary
