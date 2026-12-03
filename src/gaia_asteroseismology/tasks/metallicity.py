"""The metallicity validation as a task, beside the catalogues on the cluster (T1.17; study 61; lab notebook A47).

* ``metallicity-validation --candidates F --list-file L --apogee A --galah G``: each candidate source in F (an ``.npz``
  of source_id and columns, study 60's for DR3, the same for DR4's) compared with each reference survey
  (``stars.metallicity.compare``: offset, robust scatter, outliers and pull per bin of the reference's T_eff), on the
  stars of the list L; relative paths under the project's folder of the results root. The candidates are named by
  ``sources``: each a column stem with ``_lower``/``_upper`` percentiles beside it (``mh_gspspec``, ``mh_gspphot``),
  and ``mh_gspspec_clean`` for GSP-Spec with its first 13 flags zero. Writes ``summary.json``: the comparison per source
  and survey, and the coverage of the list by each source.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``candidates``      —           the candidate catalogue file (study 60's query.npz)
``sources``         —           the candidate columns compared, comma-separated
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "Validating the metallicity"; the lab notebook
(notes/lab_notebook), Chapter A47, "How the source is chosen"; PLAN T1.17.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task

GSPSPEC_FLAG_LENGTH = 59      # DR4's flags_gspspec, characters (2026-12-03: the pre-cut's values reach 59 digits, the
                              # largest 9.9999999e58, all nines; DR3's: 41); register row C6


def clean_gspspec(flags, length: int = GSPSPEC_FLAG_LENGTH) -> np.ndarray:
    """GSP-Spec's stars whose first 13 quality flags are all zero (A47; to refine against Recio-Blanco et al. 2023).

    ``flags`` as text, or as the numbers a reader made of the digit strings (DR4's pre-cut, 2026-12-03: leading zeros
    and digits past the 16th lost): a string of ``length`` digits starts with 13 zeros exactly when its value is below
    10^(length − 13), whatever the lost digits were. A value of more than ``length`` digits raises (the length is
    wrong, register row C6)."""
    a = np.asarray(flags)
    if a.dtype.kind in "fiu":
        v = a.astype(float)
        finite = np.isfinite(v)
        if np.any(v[finite] > 10.0 ** length) or np.any(v[finite] < 0):   # all nines may round to 10^L
            raise ValueError(f"flags_gspspec has values beyond {length} digits: the flags' length is not {length}")
        return finite & (v < 10.0 ** (length - 13))
    return np.array([len(f) >= 13 and set(str(f)[:13]) <= {"0"} for f in np.asarray(a, str)])


@task("metallicity-validation")
def metallicity_validation(ctx, candidates: str = "", list_file: str = "", apogee: str = "", galah: str = "",
                           sources: str = "mh_gspspec,mh_gspspec_clean,mh_gspphot"):
    """The comparison of every source with every survey (module docstring)."""
    from ..stars import metallicity as mt
    if not candidates or not list_file:
        raise ValueError("metallicity-validation needs --candidates and --list-file")
    base = Path(ctx.output_root).parent
    path = lambda p: Path(p) if Path(p).is_absolute() else base / p   # noqa: E731
    with np.load(path(candidates), allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    with np.load(path(list_file), allow_pickle=False) as f:
        keep = f["source_id"]
    refs = {}
    if apogee:
        refs["apogee"] = mt.read_apogee(path(apogee))
    if galah:
        refs["galah"] = mt.read_galah(path(galah))
    if not refs:
        raise ValueError("metallicity-validation needs at least one of --apogee and --galah")
    listed = np.isin(z["source_id"], keep)
    out = {"list": int(listed.sum()), "references": {k: int(v.source_id.size) for k, v in refs.items()}, "sources": {}}
    for name in (s.strip() for s in sources.split(",") if s.strip()):
        stem = name.removesuffix("_clean")
        m = np.asarray(z[stem], float).copy()
        if name.endswith("_clean"):
            m[~clean_gspspec(z["flags_gspspec"])] = np.nan
        cand = mt.candidate(z["source_id"], m, lower=z[f"{stem}_lower"], upper=z[f"{stem}_upper"], name=name)
        usable = np.isfinite(cand.m) & np.isfinite(cand.sigma)
        out["sources"][name] = {"coverage": float(np.mean(usable[listed])),
                                "against": {r: mt.compare(cand, ref, keep=keep) for r, ref in refs.items()}}
        print(name, json.dumps(out["sources"][name]["against"], default=float)[:400], flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    return {"list": out["list"], **{k: v["coverage"] for k, v in out["sources"].items()}}
