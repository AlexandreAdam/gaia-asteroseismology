"""DR4's sample from the Gaia mirror on rusty, as Slurm tasks: the cuts, the stars' rows and their raw epochs on ceph,
for the campaign (runbook D0; study 102; replacing study 81's archive queries and study 82's DataLink fetch).

The mirror (``observations.gaia_mirror``) holds DR4's bulk tables as directories of files, each over a range of HEALPix
pixels. Its paths are given when the run is planned (options ``gaia_source``, ``astrophysical_parameters``,
``neighbourhood``, ``epochs``, ``scan_law``: absolute paths on the cluster).

* ``mirror-check``: the first file of each table, read, its rows and columns written to ``check.json``, the columns the
  later tasks need checked (a renamed column fails here, in a minute, not after hours). One task.
* ``mirror-extract``: index i of N takes gaia_source's files i, i + N, … and, file by file:

  1. **the list** (decided 2026-12-01, selected in DR4 itself): study 50's query cuts on DR4's own columns
     (``star_list.query_mask``), then **the pre-cut** (``star_list.precut_dr4``: T1's G range and the bright-end bound with
     SFD's A₀ at the star's (l, b) and the stated parallax zero point ``zero_point``, register C2);
  2. **the quiet stars**: ``instrument_fit.quiet_query_mask``, thinned to a share ``quiet_share`` of them by DR4's
     ``random_index`` (kept where random_index mod 10⁶ < 10⁶ × share: random_index is a random permutation, so this is
     a random subset of any size);
  3. their **astrophysical parameters** and **DR3 counterparts** (``dr3_neighbourhood``'s probable match, ``dr3_source_id``,
     −1 where none: the thermometer joins DR3's photometry by it), from those tables' files over the same pixels;
  4. their **epochs**, from the epoch-photometry files over the same pixels, as one row per transit
     (``gaia_mirror.per_transit``), every column kept.

  Writes ``rows_<i>.npz`` (the list's rows after the query cuts, with ``a0_sfd``, ``m_g_bright`` and ``precut``; the
  quiet stars' rows under a ``quiet_`` prefix), ``list/batch_<i>.npz`` and ``quiet/batch_<i>.npz`` (``asked``: the
  stars whose epochs were looked for; ``no_epochs``; every epoch column under an ``e_`` prefix; the batch format
  ``epochs-to-clean`` reads beside DataLink's zips), and ``summary_<i>.json`` last (a task whose summary exists is done).
* ``mirror-merge --from-stage S --from-count N``: the N tasks' rows into ``sources.npz`` (the list after the query cuts),
  ``precut.npz`` (after the pre-cut: what every later stage reads), ``quiet_sources.npz``, and ``summary.json``: the
  extract's totals (``files``, ``rows``, ``query``, ``quiet_candidates``, ``quiet``, ``no_epochs_*``, ``transits_*``),
  ``listed`` and ``identified`` (both the stars after the query cuts: no DR3 list in between), ``identity``
  (``dr3_matched``, ``no_dr3``), ``precut`` (``outside_g``, ``too_faint``, ``kept``) as ``dr4-list``'s summary has them,
  ``precut_stars``, ``quiet_stars``; with ``list_file``, ``precut_dr3_in_list`` and ``precut_no_dr3`` (the pre-cut stars
  whose DR3 counterpart is in study 50's list, whose DR3 photometry the thermometer uses, and those without one).
* ``mirror-scan-law``: ``commanded_scan_law``'s files, one sample in each 10 minutes kept (the first 10 s of each
  10-minute interval of ``bjd_fov1``, as study 81's query), to ``scan_law.npz`` (``ScanLaw.write``). One task.

* ``mirror-match --ids F --tables T1,T2,…``: the rows of other DR4 tables (variability, non-single stars, alerts:
  absolute paths of the mirror's table directories) for the stars of ``F`` (an ``.npz`` with ``source_id``, under the
  project's folder: a catalogue to classify, study 111), or of ``--source-ids I1,I2,…`` (a few stars named in the
  bundle itself, nothing to copy to ceph: study 120). Index i of N takes the cells i, i + N, … of those that hold the
  stars (``gaia_mirror.ids_by_region``: pyia's table of DR4's cells, no listing; a flat table's files i, i + N, …) and,
  in each table, reads only the files whose source_id range holds some (``gaia_mirror.files_with_ids``), each for its
  own stars (every column, or ``columns``; a table without ``source_id`` is skipped
  and its first columns reported), and writes ``match_<i>.npz`` per table
  (``<table>__<column>``) and ``summary_<i>.json``. ``mirror-match-merge --from-stage S --from-count N``: one
  ``<table>.npz`` per table and ``summary.json`` (rows and distinct stars per table). ``--max-cells K``: only the
  first K cells of each task's share, to measure a run's cost before sizing it (study 129).
* ``quality-flags --ids F --thermometer T --labels L --rv R --orbits O``: each star's quality flags
  (``stars.quality_flags``: no colour, unconstrained extinction, RUWE, two image peaks, a DR4 resolved pair) from the
  thermometer, the RVS/XP labels and study 129's merged labels: ``quality.npz`` for the law and the dimming flag.
* ``t1-ids --thermometer T --hold-out-sky R``: T1's stars (thermometer status 0, inside T1's band) outside the held-out
  sky, as ``ids.npz`` for ``mirror-match`` (study 129's labels).
* ``labels-cut --table P --ids F``: one large Parquet file of labels from outside (2026-12-03: RVS and XP spectra fits,
  ``gaia_dr4_rvsxp_labels.parquet``, 20 GB) cut to the stars of ``F`` (``precut.npz``: DR4's ``source_id`` and
  ``dr3_source_id``) and to its label columns, as one small file to fetch. Its footer (no data read) gives the schema,
  rows and row groups, written to ``schema.json``; the key is ``--id-column`` or the first of ``source_id``,
  ``dr4_source_id``, ``dr3_source_id`` it has, matched to F's ids of the same release (a name holding "dr3" to
  ``dr3_source_id``); the columns are ``--columns`` or every numeric one whose name starts with ``--prefix``
  (``rvsxp_``). Rows are read through ``gaia_mirror.read_parquet`` (a reader with zstd, filtered as it reads); writes
  ``labels.npz`` (floats as float32) and prints the rows matched.

No directory is listed more than once a task, nothing recursively; each task writes four files.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``level``           —           the HEALPix level of the mirror files' ranges
``zero_point``      ZP          DR4's parallax zero point, stated [mas] (register C2)
``quiet_share``     —           the share of the quiet candidates whose epochs are kept
``a0_sfd``          A₀^SFD      SFD's A₀ at the star's position [mag] (the pre-cut's bound)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; design/dr4_runbook.md,
D0; PLAN T1.18.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task

SOURCE_COLUMNS = ("source_id", "ra", "dec", "l", "b", "ref_epoch", "parallax", "parallax_error", "pmra", "pmdec", "ruwe",
                  "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "phot_g_n_obs",
                  "phot_variable_flag", "phot_g_mean_flux", "phot_g_mean_flux_error", "ipd_gof_harmonic_amplitude",
                  "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat", "astrometric_params_solved", "random_index")
AP_COLUMNS = ("source_id", "mh_gspspec", "mh_gspspec_lower", "mh_gspspec_upper", "alphafe_gspspec", "fem_gspspec",
              "teff_gspspec", "logg_gspspec", "flags_gspspec", "mh_gspphot", "mh_gspphot_lower", "mh_gspphot_upper",
              "teff_gspphot", "teff_gspphot_lower", "teff_gspphot_upper", "logg_gspphot", "azero_gspphot",
              "libname_gspphot", "lum_flame", "lum_flame_lower", "lum_flame_upper", "radius_flame", "mass_flame")
NEIGHBOURHOOD_COLUMNS = ("source_id", "dr3_source_id", "angular_distance", "magnitude_difference", "probable_match")
QUIET_COLUMNS = ("source_id", "ra", "dec", "l", "b", "parallax", "parallax_error", "ruwe", "phot_g_mean_mag", "bp_rp",
                 "phot_variable_flag", "random_index")
TABLES = ("gaia_source", "astrophysical_parameters", "neighbourhood", "epochs", "scan_law")
# DR4's names for the reader's columns where they differ (the All-source tables, 2026-12-02): the reader's → DR4's
DR4_ALIASES = {"random_index": "random_index_as", "astrometric_params_solved": "astrometric_params"}


def _tables(spec: str) -> list[str]:
    """A table option: one directory, or several separated by commas (DR4's All-source tables read as one)."""
    return [t.strip() for t in str(spec).split(",") if t.strip()]
QUIET_SHARE = 0.06            # of the quiet candidates: ~300 000 if DR4 has DR3's ~5 × 10⁶ (provisional)
RANDOM_MODULUS = 1_000_000


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _save(path: Path, arrays: dict) -> None:
    """Arrays to ``path`` through a temporary name; text columns as fixed-width strings (no pickles)."""
    part = path.with_name(path.stem + ".part.npz")
    np.savez(part, **{k: (np.asarray(v).astype(str) if np.asarray(v).dtype.kind == "O" else np.asarray(v))
                      for k, v in arrays.items()})
    part.replace(path)


def _need(**paths) -> None:
    missing = [k for k, v in paths.items() if not v]
    if missing:
        raise ValueError(f"the mirror's paths are given when the run is planned: --{', --'.join(missing)} missing")


# ----------------------------------------------------------------------------------------------------------- check
@task("mirror-check")
def mirror_check(ctx, gaia_source: str = "", astrophysical_parameters: str = "", neighbourhood: str = "",
                 epochs: str = "", scan_law: str = ""):
    """The first file of each table (module docstring)."""
    from ..observations.gaia_epochs import DR4_FLAG_COLUMNS, RELEASES
    from ..observations.scan_law import COLUMNS as SCAN_COLUMNS
    _need(gaia_source=gaia_source, neighbourhood=neighbourhood, epochs=epochs)
    epoch_cols = ["source_id", "transit_id", *[c for b in ("G", "BP", "RP") for c in RELEASES["DR4"][b]],
                  RELEASES["DR4"]["g_n_obs"], *DR4_FLAG_COLUMNS]
    needed = {"gaia_source": SOURCE_COLUMNS, "astrophysical_parameters": AP_COLUMNS,
              "neighbourhood": NEIGHBOURHOOD_COLUMNS, "epochs": tuple(epoch_cols), "scan_law": tuple(SCAN_COLUMNS)}
    report, problems = {}, []
    for name, directory in zip(TABLES, (gaia_source, astrophysical_parameters, neighbourhood, epochs, scan_law),
                               strict=True):
        if not directory:                                 # left out (study 102's GAIA_DR4_MIRROR_WITHOUT)
            report[name] = {"left_out": True}
            continue
        try:
            report[name], issues = _check_one(name, directory, needed[name])
        except Exception as error:                        # noqa: BLE001 - every table reported in one run
            report[name] = {"error": f"{type(error).__name__}: {error}", "listing": _listing(directory)}
            issues = [f"{name}: {type(error).__name__}: {error}"]
        problems += issues
    report["problems"] = problems
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: (v if k == "problems" else {x: v[x] for x in ("files", "first", "rows_first", "missing",
                                                                         "aliases_used", "astrometric_params_values")
                                                     if x in v})
                      for k, v in report.items()}, indent=1), flush=True)
    if problems:
        raise RuntimeError("the mirror does not have what the extraction needs: " + "; ".join(problems))
    return {"tables": len(TABLES)}


def _listing(directory: str) -> dict:
    """What is in each of a role's folders, one level (for a layout the reader does not know)."""
    import os
    out = {}
    for t in _tables(directory):
        try:
            out[t] = sorted(os.listdir(t))[:30]
        except OSError as error:
            out[t] = f"{type(error).__name__}: {error}"
    return out


def _flat_files(directory: str) -> list:
    """A table not split over the sky (the scan law): its files in its folder, or in its ``data/`` if it has one, and
    one level of folders below that (each listed once)."""
    import os

    from ..observations import gaia_mirror as gm
    data = Path(directory) / "data"
    top = data if data.is_dir() else Path(directory)
    found = []
    for name in sorted(os.listdir(top)):
        p = top / name
        if p.is_dir():
            found += [p / n for n in sorted(os.listdir(p)) if n.lower().endswith(gm.SUFFIXES)]
        elif name.lower().endswith(gm.SUFFIXES):
            found.append(p)
    if not found:
        raise FileNotFoundError(f"{top}: no table file ({', '.join(gm.SUFFIXES)})")
    return found


def _check_one(name: str, directory: str, needed) -> tuple[dict, list]:
    """One role's table(s): DR4's layout or DR3's bulk files (module docstring)."""
    from ..observations import gaia_mirror as gm
    tables = _tables(directory)
    if name != "scan_law" and gm.partitioned(tables[0]):
        return _check_partitioned(name, tables, needed)
    problems = []
    paths = _flat_files(directory) if name == "scan_law" else gm.files(directory)
    first = gm.read_table(paths[0])
    ranges = None
    try:
        ranges = [list(gm.healpix_range(paths[0])), list(gm.healpix_range(paths[-1]))]
    except ValueError as error:
        if name != "scan_law":
            problems.append(f"{name}: {error}")
    missing = sorted(set(needed) - set(first))
    if missing:
        problems.append(f"{name}: missing columns {missing}")
    return {"files": len(paths), "first": paths[0].name, "last": paths[-1].name, "ranges": ranges,
            "rows_first": int(len(next(iter(first.values())))), "columns": sorted(first),
            "bytes_first": int(paths[0].stat().st_size), "missing": missing,
            "per_source_epochs": bool(name == "epochs" and any(gm._is_array_column(v) for v in first.values()))}, \
        problems


def _check_partitioned(name: str, tables: list, needed) -> tuple[dict, list]:
    """One role's tables in DR4's layout (``gaia_mirror.partitioned``): cells, the first cell's files, each table's
    columns, where each needed column comes from (aliases stated), and for the sources the values of the renamed
    astrometric_params and the share in gaia_source (what the pre-cut's zero point and the selection rely on)."""
    from ..observations import gaia_mirror as gm
    issues, out = [], {"tables": tables, "per_table": {}}
    known = []
    for t in tables:
        if not gm.partitioned(t):
            issues.append(f"{name}: {t} is not in DR4's layout (no data/region=…)")
            known.append([])
            continue
        cells = gm.regions(t)
        first = gm.region_files(t, cells[0])
        cols = gm.parquet_columns(first[0]) if first else []
        known.append(cols)
        rows = int(gm.read_parquet(first[0], ["source_id"])["source_id"].size) if first and "source_id" in cols else 0
        out["per_table"][t] = {"cells": len(cells), "first_cell": cells[0], "last_cell": cells[-1],
                               "files_first_cell": len(first), "first": str(first[0]) if first else "",
                               "rows_first": rows, "bytes_first": int(first[0].stat().st_size) if first else 0,
                               "columns": cols}
    plan, missing = gm.plan_columns(tables, needed, DR4_ALIASES, known=known)
    out["from"] = {c: t for t, share in zip(tables, plan, strict=True) for c in share.values()}
    out["aliases_used"] = {dr4: mine for share in plan for dr4, mine in share.items() if dr4 != mine}
    out["missing"] = missing
    if missing:
        issues.append(f"{name}: missing columns {missing}")
    if name == "gaia_source" and not missing:
        t = next(t for t, share in zip(tables, plan, strict=True) if "astrometric_params_solved" in share.values())
        dr4 = next(k for k, v in plan[tables.index(t)].items() if v == "astrometric_params_solved")
        first = gm.region_files(t, gm.regions(t)[0])[0]
        v, n = np.unique(gm.read_parquet(first, [dr4])[dr4], return_counts=True)
        out["astrometric_params_values"] = {str(a): int(b) for a, b in zip(v, n, strict=True)}
        if not set(v.tolist()) & {31, 95}:
            issues.append(f"gaia_source: {dr4} has no 31 or 95 (DR3's 5- and 6-parameter codes, the zero point's "
                          f"key): values {out['astrometric_params_values']}")
    return out, issues


# --------------------------------------------------------------------------------------------------------- extract
def select_file(src: dict, sfd, zero_point: float, quiet_share: float) -> tuple[dict, dict, dict]:
    """One gaia_source file's list rows (after the query cuts, ``a0_sfd``, ``m_g_bright``, ``precut``), quiet rows (thinned),
    and the counts (module docstring, steps 1–2)."""
    from ..star_inference.instrument_fit import quiet_query_mask
    from ..stars.star_list import precut_dr4, query_mask
    n = len(src["source_id"])
    q = query_mask(src)
    rows = {k: np.asarray(v)[q] for k, v in src.items()}
    a0, _ = sfd(rows["l"], rows["b"]) if q.any() else (np.zeros(0), None)
    keep, reasons, m = precut_dr4(rows, a0, zero_point)
    rows.update({"a0_sfd": np.asarray(a0, float), "m_g_bright": np.asarray(m, float), "precut": keep})
    quiet = quiet_query_mask(src)
    ri = np.asarray(src["random_index"], np.int64)
    thinned = quiet & (ri % RANDOM_MODULUS < quiet_share * RANDOM_MODULUS)
    qrows = {k: np.asarray(src[k])[thinned] for k in QUIET_COLUMNS}
    counts = {"rows": n, "query": int(q.sum()), "precut": int(keep.sum()), "outside_g": reasons["outside_g"],
              "too_faint": reasons["too_faint"], "quiet_candidates": int(quiet.sum()), "quiet": int(thinned.sum())}
    return rows, qrows, counts


INT_FILL = {"dr3_source_id": -1}


def _join(rows: dict, other: dict, columns) -> None:
    """``other``'s ``columns`` onto ``rows`` by source_id: NaN where a star has no row (−1 for an identifier, '' for a
    string, False for a flag)."""
    sid = np.asarray(rows["source_id"], np.int64)
    osid = np.asarray(other.get("source_id", np.zeros(0)), np.int64)
    order = np.argsort(osid)
    pos = np.clip(np.searchsorted(osid[order], sid), 0, max(osid.size - 1, 0))
    hit = osid[order][pos] == sid if osid.size else np.zeros(sid.size, bool)
    for c in columns:
        if c == "source_id":
            continue
        v = np.asarray(other[c]) if c in other and osid.size else None
        if c in INT_FILL or (v is not None and v.dtype.kind in "iu"):
            out = np.full(sid.size, INT_FILL.get(c, -1), np.int64)
        elif v is not None and v.dtype.kind == "b":
            out = np.zeros(sid.size, bool)
        elif v is not None and v.dtype.kind in "OUS":
            out = np.full(sid.size, "", dtype=object)
        else:
            out = np.full(sid.size, np.nan)
        if hit.any():
            out[hit] = v[order][pos[hit]]
        rows[c] = out.astype(str) if out.dtype == object else out


def _neighbours(paths, ids: np.ndarray) -> dict:
    """DR4 id → DR3 probable match, from the neighbourhood files ``paths``, for ``ids``."""
    from ..observations import gaia_mirror as gm
    from ..observations.source_identity import probable
    parts = []
    for p in paths:
        t = gm.read_table(p, NEIGHBOURHOOD_COLUMNS)
        mine = np.isin(np.asarray(t["source_id"], np.int64), ids) & probable(t["probable_match"])
        parts.append(gm.take(t, mine))
    if not parts:
        return {c: np.zeros(0) for c in NEIGHBOURHOOD_COLUMNS}
    t = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    sid = np.asarray(t["source_id"], np.int64)
    _, first = np.unique(sid, return_index=True)               # one DR3 match a DR4 star (the closest listed first)
    return gm.take(t, np.sort(first))


def _epochs(paths, ids: np.ndarray) -> dict:
    """The epochs of ``ids`` from the epoch-photometry files ``paths``, one row per transit."""
    from ..observations import gaia_mirror as gm
    parts = []
    for p in paths:
        t = gm.read_table(p)
        mine = np.isin(np.asarray(t["source_id"], np.int64), ids)
        if mine.any():
            parts.append(gm.per_transit(gm.take(t, mine)))
    if not parts:
        return {}
    names = list(parts[0])
    if any(list(x) != names for x in parts):
        raise ValueError("epoch files with different columns")
    return {c: np.concatenate([x[c] for x in parts]) for c in names}


def _write_batch(path: Path, asked: np.ndarray, cols: dict) -> int:
    have = np.unique(np.asarray(cols.get("source_id", np.zeros(0)), np.int64))
    no_epochs = np.setdiff1d(np.asarray(asked, np.int64), have)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path, {"asked": np.asarray(asked, np.int64), "no_epochs": no_epochs,
                 **{f"e_{k}": np.asarray(v) for k, v in cols.items()}})
    return int(no_epochs.size)


def _file_units(ctx, gaia_source, astrophysical_parameters, neighbourhood, epochs, level):
    """DR3's bulk layout: gaia_source's files i, i + N, …, the other tables' files over the same pixel range."""
    from ..observations import gaia_mirror as gm
    tables = {"ap": gm.files(astrophysical_parameters) if astrophysical_parameters else [],
              "nb": gm.files(neighbourhood), "ep": gm.files(epochs)}
    for p in gm.files(gaia_source)[ctx.index::ctx.count]:
        lo, hi = gm.healpix_range(p, level)
        ap_files, nb_files = gm.overlapping(tables["ap"], lo, hi, level), gm.overlapping(tables["nb"], lo, hi, level)
        ep_files = gm.overlapping(tables["ep"], lo, hi, level)

        def read_ap(ids, ap_files=ap_files):
            parts = [gm.take(t, np.isin(np.asarray(t["source_id"], np.int64), ids))
                     for t in (gm.read_table(f, AP_COLUMNS) for f in ap_files)]
            return {c: np.concatenate([x[c] for x in parts]) for c in AP_COLUMNS} if parts else {}

        yield (gm.read_table(p, SOURCE_COLUMNS), read_ap, lambda ids, f=nb_files: _neighbours(f, ids),
               lambda ids, f=ep_files: _epochs(f, ids))


def _cell_units(ctx, gaia_source, astrophysical_parameters, neighbourhood, epochs):
    """DR4's layout (``gaia_mirror.partitioned``): the sources' cells i, i + N, …, each read in every table (the
    All-source tables joined into gaia_source's columns, ``DR4_ALIASES``)."""
    from ..observations import gaia_mirror as gm
    src_t, ap_t, nb_t, ep_t = (_tables(x) for x in (gaia_source, astrophysical_parameters, neighbourhood, epochs))
    src_plan, missing = gm.plan_columns(src_t, SOURCE_COLUMNS, DR4_ALIASES)
    if missing:
        raise KeyError(f"gaia_source: no table has {missing}")
    ap_plan = gm.plan_columns(ap_t, AP_COLUMNS, DR4_ALIASES)[0] if ap_t else None   # absent ones NaN (``_join``)
    nb_plan, missing = gm.plan_columns(nb_t, NEIGHBOURHOOD_COLUMNS)
    if missing:
        raise KeyError(f"neighbourhood: no table has {missing}")
    ep_cols = [c for c in gm.table_columns(ep_t[0]) if c != "solution_id"]
    ep_plan, _ = gm.plan_columns(ep_t, ep_cols)
    for cell in gm.regions(src_t[0])[ctx.index::ctx.count]:
        def read_nb(ids, cell=cell):
            from ..observations.source_identity import probable
            t = gm.read_region(nb_t, cell, NEIGHBOURHOOD_COLUMNS, ids, plan=nb_plan)
            t = gm.take(t, probable(t["probable_match"])) if len(t["source_id"]) else t
            _, first = np.unique(np.asarray(t["source_id"], np.int64), return_index=True)
            return gm.take(t, np.sort(first))

        def read_ep(ids, cell=cell):
            t = gm.read_region(ep_t, cell, ep_cols, ids, plan=ep_plan)
            return gm.per_transit(t) if len(t.get("source_id", ())) else {}

        yield (gm.read_region(src_t, cell, SOURCE_COLUMNS, plan=src_plan),
               (lambda ids, cell=cell: gm.read_region(ap_t, cell, AP_COLUMNS, ids, plan=ap_plan)) if ap_t
               else (lambda ids: {}), read_nb, read_ep)


@task("mirror-extract")
def mirror_extract(ctx, gaia_source: str = "", astrophysical_parameters: str = "", neighbourhood: str = "",
                   epochs: str = "", map_dir: str = "", zero_point: str = "", quiet_share: float = QUIET_SHARE,
                   level: int = 8, quiet_only: bool = False):
    """This index's share of the mirror (module docstring). ``quiet_only``: the quiet stars' epochs only (the list's
    batches written empty): a rerun at another ``quiet_share`` without reading the list's epochs again."""
    from ..observations import gaia_mirror as gm
    from ..stars.dust_prior import DustMaps
    _need(gaia_source=gaia_source, neighbourhood=neighbourhood, epochs=epochs, map_dir=map_dir)
    if zero_point == "":
        raise ValueError("mirror-extract needs --zero-point (stated, never assumed: register C2)")
    if not 0 < quiet_share <= 1:
        raise ValueError("--quiet-share must be in (0, 1]")
    out = ctx.output_dir
    summary_path = out / f"summary_{ctx.index:04d}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    if gm.partitioned(_tables(gaia_source)[0]):
        units = _cell_units(ctx, gaia_source, astrophysical_parameters, neighbourhood, epochs)
    else:
        units = _file_units(ctx, gaia_source, astrophysical_parameters, neighbourhood, epochs, level)
    sfd = DustMaps(_path(ctx, map_dir)).reader("sfd")
    lists, quiets, epochs_l, epochs_q = [], [], [], []
    counts = {"files": 0}
    for src, read_ap, read_nb, read_ep in units:
        counts["files"] += 1
        rows, qrows, c = select_file(src, sfd, float(zero_point), quiet_share)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        ids = np.asarray(rows["source_id"], np.int64)
        _join(rows, read_ap(ids), AP_COLUMNS)
        _join(rows, read_nb(ids), ("dr3_source_id", "angular_distance", "magnitude_difference"))
        wanted_l = ids[np.asarray(rows["precut"], bool)][:0 if quiet_only else None]
        wanted_q = np.asarray(qrows["source_id"], np.int64)
        ep = read_ep(np.concatenate([wanted_l, wanted_q]))
        esid = np.asarray(ep.get("source_id", np.zeros(0)), np.int64)
        epochs_l.append((wanted_l, {k: v[np.isin(esid, wanted_l)] for k, v in ep.items()}))
        epochs_q.append((wanted_q, {k: v[np.isin(esid, wanted_q)] for k, v in ep.items()}))
        lists.append(rows)
        quiets.append(qrows)
    def cat(parts):
        parts = [x for x in parts if x]
        return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]} if parts else {}
    rows, qrows = cat(lists), cat(quiets)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"rows_{ctx.index:04d}.npz", {**rows, **{f"quiet_{k}": v for k, v in qrows.items()}})
    for kind, parts in (("list", epochs_l), ("quiet", epochs_q)):
        asked = np.concatenate([a for a, _ in parts]) if parts else np.zeros(0, np.int64)
        counts[f"no_epochs_{kind}"] = _write_batch(out / kind / f"batch_{ctx.index:04d}.npz", asked,
                                                   cat([e for _, e in parts]))
        counts[f"transits_{kind}"] = int(sum(len(e.get("source_id", ())) for _, e in parts))
    counts["dr3_matched"] = int(np.sum(np.asarray(rows.get("dr3_source_id", np.zeros(0))) >= 0))
    summary_path.write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)
    return counts


# ------------------------------------------------------------------------- the tables read later (locked on 2026-12-02)
@task("mirror-ap")
def mirror_ap(ctx, gaia_source: str = "", astrophysical_parameters: str = "", from_stage: str = ""):
    """The astrophysical parameters of extract task i's pre-cut stars (``from_stage``'s ``rows_<i>.npz``), from the same
    cells (``gaia_source``'s cells i, i + N, …, N this stage's count, which must be the extract's): ``ap_<i>.npz``
    (source_id and ``AP_COLUMNS``, NaN where a table has none), ``ap_summary_<i>.json`` last."""
    from ..observations import gaia_mirror as gm
    _need(gaia_source=gaia_source, astrophysical_parameters=astrophysical_parameters, from_stage=from_stage)
    out = ctx.output_dir
    summary_path = out / f"ap_summary_{ctx.index:04d}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    stage = _path(ctx, from_stage)
    done = json.loads((stage / f"summary_{ctx.index:04d}.json").read_text())       # the extract task finished
    with np.load(stage / f"rows_{ctx.index:04d}.npz", allow_pickle=False) as f:
        sid = np.asarray(f["source_id"], np.int64)[np.asarray(f["precut"], bool)]
    ap_t = _tables(astrophysical_parameters)
    plan, missing = gm.plan_columns(ap_t, AP_COLUMNS, DR4_ALIASES)
    cells = gm.regions(_tables(gaia_source)[0])[ctx.index::ctx.count]
    if len(cells) != done.get("files", len(cells)):
        raise ValueError(f"task {ctx.index}: {len(cells)} cells here, {done['files']} in the extract: the counts differ")
    parts = [gm.read_region(ap_t, c, AP_COLUMNS, sid, plan=plan) for c in cells]
    rows = {"source_id": sid}
    found = {c: np.concatenate([np.asarray(p[c]) for p in parts if c in p and len(p["source_id"])])
             for c in ["source_id", *[c for c in AP_COLUMNS if c != "source_id"]]
             if any(c in p and len(p["source_id"]) for p in parts)}
    _join(rows, found, AP_COLUMNS)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"ap_{ctx.index:04d}.npz", rows)
    counts = {"stars": int(sid.size), "cells": len(cells), "with_ap": int(found.get("source_id", np.zeros(0)).size),
              "missing_columns": missing}
    summary_path.write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)
    return counts


@task("mirror-ap-merge")
def mirror_ap_merge(ctx, from_stage: str = "", from_count: int = 0, precut: str = "", new_sources: str = ""):
    """The extract's ``precut`` file with the astrophysical parameters of ``from_stage``'s N tasks filled in: this
    stage's ``precut.npz`` (what the campaign reads) and ``summary.json`` (stars with each column). With
    ``new_sources`` (study 105's bridge folder: ``photometry.npz``, ``bridge.npz``, ``new_sources.npz``), the DR3
    identity completed by position and each star's change of mean G between the releases
    (``new_sources.identity_columns``: ``dr3_source_id``, ``dr3_match``, ``dr3_separation_mas``, ``g_change_dr3``)."""
    if not from_stage or from_count < 1 or not precut:
        raise ValueError("mirror-ap-merge needs --from-stage, --from-count and --precut")
    stage = Path(ctx.output_root) / from_stage
    parts = []
    for i in range(from_count):
        if not (stage / f"ap_summary_{i:04d}.json").exists():
            raise FileNotFoundError(f"{stage}/ap_summary_{i:04d}.json: ap task {i} not done")
        with np.load(stage / f"ap_{i:04d}.npz", allow_pickle=False) as f:
            parts.append({k: f[k] for k in f.files})
    ap = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    with np.load(_path(ctx, precut), allow_pickle=False) as f:
        table = {k: f[k] for k in f.files}
    _join(table, ap, AP_COLUMNS)
    identity = {}
    if new_sources:
        from .new_sources import DR3_MATCH, identity_columns, read_bridge
        folder = _path(ctx, new_sources)
        with np.load(folder / "photometry.npz", allow_pickle=False) as f:
            photometry = {k: f[k] for k in ("source_id", "phot_g_mean_mag", "origin")}
        with np.load(folder / "new_sources.npz", allow_pickle=False) as f:
            new = {k: f[k] for k in f.files}
        table.update(identity_columns(table, photometry, read_bridge(folder / "bridge.npz"), new))
        change = np.asarray(table["g_change_dr3"], float)
        identity = {"dr3_match": {k: int(np.sum(table["dr3_match"] == v)) for k, v in DR3_MATCH.items()},
                    "g_change_over_0.3": int(np.sum(change > 0.3)), "g_change_median": float(np.nanmedian(change))}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / "precut.npz", table)
    n = int(table["source_id"].size)
    summary = {"stars": n, **identity,
               **{c: int(np.sum(np.isfinite(np.asarray(table[c], float))))
                  for c in AP_COLUMNS if c != "source_id" and np.asarray(table[c]).dtype.kind in "fiu"}}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return {"stars": n}


# ------------------------------------------------------------------------------------------------------------ slim
SLIM_COLUMNS = ("source_id", "ra", "dec", "l", "b", "ecl_lat", "phot_g_mean_mag", "bp_rp", "parallax", "parallax_error",
                "phot_g_n_obs", "dr3_source_id", "a0_sfd", "m_g_bright")


@task("mirror-slim")
def mirror_slim(ctx, source: str = "", columns: str = ",".join(SLIM_COLUMNS), name: str = ""):
    """A file's chosen columns as a small one to fetch for figures (the D0 checks, the HR diagram): floats as float32,
    identifiers and counts as they are; ``name`` the output's file name (``source``'s by default)."""
    if not source:
        raise ValueError("mirror-slim needs --source")
    wanted = [c.strip() for c in columns.split(",") if c.strip()]
    with np.load(_path(ctx, source), allow_pickle=False) as f:
        missing = [c for c in wanted if c not in f.files]
        if missing:
            raise KeyError(f"{source}: no {missing}")
        cols = {c: (f[c].astype(np.float32) if f[c].dtype.kind == "f" else f[c]) for c in wanted}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    out = ctx.output_dir / (name or Path(source).name)
    _save(out, cols)
    info = {"rows": int(len(cols[wanted[0]])), "columns": wanted, "bytes": int(out.stat().st_size)}
    print(json.dumps(info), flush=True)
    return info


# ----------------------------------------------------------------------------------------------------------- merge
@task("mirror-merge")
def mirror_merge(ctx, from_stage: str = "", from_count: int = 0, list_file: str = ""):
    """The extract's rows into the campaign's sources (module docstring)."""
    if not from_stage or from_count < 1:
        raise ValueError("mirror-merge needs --from-stage and --from-count")
    stage = Path(ctx.output_root) / from_stage
    rows, quiet, summaries = [], [], []
    for i in range(from_count):
        summary = stage / f"summary_{i:04d}.json"
        if not summary.exists():
            raise FileNotFoundError(f"{summary}: extract task {i} not done")
        summaries.append(json.loads(summary.read_text()))
        with np.load(stage / f"rows_{i:04d}.npz", allow_pickle=False) as f:
            rows.append({k: f[k] for k in f.files if not k.startswith("quiet_")})
            quiet.append({k[len("quiet_"):]: f[k] for k in f.files if k.startswith("quiet_")})
    def cat(parts):
        parts = [x for x in parts if x and len(next(iter(x.values())))]
        return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]} if parts else {}
    table, qtable = cat(rows), cat(quiet)
    for t in (table, qtable):                          # sorted by source_id, each star once
        if t:
            _, first = np.unique(np.asarray(t["source_id"], np.int64), return_index=True)
            for k in list(t):
                t[k] = t[k][first]
    keep = np.asarray(table["precut"], bool)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / "sources.npz", table)
    _save(ctx.output_dir / "precut.npz", {k: v[keep] for k, v in table.items() if k != "precut"})
    _save(ctx.output_dir / "quiet_sources.npz", qtable)
    totals = {k: int(sum(s.get(k, 0) for s in summaries)) for k in summaries[0]}
    n_dr3 = int(np.sum(np.asarray(table["dr3_source_id"], np.int64) >= 0))
    summary = {"tasks": from_count, **{k: v for k, v in totals.items() if k not in ("precut", "outside_g", "too_faint")},
               "listed": int(table["source_id"].size), "identified": int(table["source_id"].size),
               "identity": {"dr3_matched": n_dr3, "no_dr3": int(table["source_id"].size) - n_dr3},
               "precut": {"outside_g": totals["outside_g"], "too_faint": totals["too_faint"], "kept": int(keep.sum())},
               "precut_stars": int(keep.sum()), "quiet_stars": int(len(qtable.get("source_id", ())))}
    if list_file:
        with np.load(_path(ctx, list_file), allow_pickle=False) as f:
            dr3 = np.asarray(f["source_id"], np.int64)
        d = np.asarray(table["dr3_source_id"], np.int64)[keep]
        summary["precut_dr3_in_list"] = int(np.isin(d, dr3).sum())
        summary["precut_no_dr3"] = int(np.sum(d < 0))
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return {"precut": summary["precut_stars"], "quiet": summary["quiet_stars"]}


# -------------------------------------------------------------------------------------------------------- scan law
@task("mirror-scan-law")
def mirror_scan_law(ctx, scan_law: str = ""):
    """The commanded scan law, one sample in 10 minutes (module docstring)."""
    from ..observations import gaia_mirror as gm
    from ..observations.scan_law import COLUMNS, ScanLaw
    _need(scan_law=scan_law)
    parts = []
    for p in _flat_files(scan_law):
        t = gm.read_table(p, COLUMNS)
        t0 = np.asarray(t["bjd_fov1"], float) * 144
        parts.append(gm.take(t, (t0 - np.floor(t0)) < 1 / 60))
    cols = {c: np.concatenate([np.asarray(x[c], float) for x in parts]) for c in COLUMNS}
    order = np.argsort(cols["bjd_fov1"])
    cols = {c: v[order] for c, v in cols.items()}
    law = ScanLaw.from_table(cols, every=1, release="Gaia DR4", selection="one sample in 10 min (study 102, mirror)")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    law.write(ctx.output_dir / "scan_law.npz")
    print(f"scan law: {cols['bjd_fov1'].size} samples", flush=True)
    return {"samples": int(cols["bjd_fov1"].size)}


# ------------------------------------------------------------------------------------------------------------ match
def _as_text(values) -> np.ndarray:
    """An object column as text: a cell holding a list or array (DR4's per-row arrays: an eclipsing binary's model, a
    light curve's flags) as "[v1, v2, …]", any other cell as ``str``, a missing one as ""."""
    def one(c):
        if c is None:
            return ""
        if isinstance(c, (list, tuple, np.ndarray)):
            return "[" + ", ".join("" if x is None else str(x) for x in np.asarray(c, dtype=object).ravel()) + "]"
        return str(c)
    return np.array([one(c) for c in values], dtype=str)


def _concat_filled(parts: list) -> dict:
    """Row blocks with possibly different columns, stacked: a block without a column fills it with NaN (numbers) or
    "" (text); object columns as text (``_as_text``: list cells as "[…]"); empty blocks skipped."""
    parts = [p for p in parts if len(p.get("source_id", ()))]
    if not parts:
        return {}
    return {k: _concat_column([(len(p["source_id"]), p.get(k)) for p in parts])
            for k in sorted(set().union(*[set(p) for p in parts]))}


RAGGED_BYTES = 512 * 2**20       # a text column larger than this at fixed width is stored ragged (gaia_mirror.text_column)


def _member_dtype(npz, key: str):
    """An ``.npz`` array's shape and dtype from its header, without reading the data."""
    with npz.zip.open(key + ".npy") as fp:
        version = np.lib.format.read_magic(fp)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(fp)
    return shape, dtype


def _text_bytes(blocks: list) -> int:
    """The bytes a column of ``blocks`` (rows, npz, key or None) takes at fixed width if it is text, else 0."""
    kinds = [_member_dtype(f, k) for _, f, k in blocks if k]
    if not any(d.kind in "US" for _, d in kinds):
        return 0
    width = max([d.itemsize // 4 if d.kind == "U" else d.itemsize if d.kind == "S" else 32 for _, d in kinds] + [3])
    return 4 * width * sum(n for n, _, _ in blocks)


def _ragged_text(blocks: list) -> tuple[np.ndarray, np.ndarray]:
    """A text column of ``blocks`` (rows, npz, key or None) as UTF-8 bytes and offsets, one block in memory at a
    time; a block without the column gives "nan" cells (as ``_concat_column``)."""
    chunks, lengths = [], []
    for n, f, k in blocks:
        cells = [c.encode("utf-8") for c in _concat_column([(n, f[k] if k else None)]).astype(str).tolist()]
        chunks.append(b"".join(cells))
        lengths.append(np.fromiter((len(c) for c in cells), np.int64, len(cells)))
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.int64)
    return np.frombuffer(b"".join(chunks), np.uint8), offsets


def _concat_column(blocks: list) -> np.ndarray:
    """One column of ``_concat_filled``: ``blocks`` of (rows, values or None for a block without the column)."""
    cols = []
    for n, v in blocks:
        if v is None:
            cols.append(np.full(n, np.nan))
        else:
            v = np.asarray(v)
            cols.append(_as_text(v) if v.dtype.kind == "O" else v)
    text = any(c.dtype.kind in "US" for c in cols)
    return np.concatenate([c.astype(str) if text else c for c in cols])


def _flat_parquet(table, index: int, count: int) -> list[Path]:
    """This task's share of a flat (not partitioned) table's Parquet files, i, i + N, …: those in the table's folder, or
    in its ``data/`` (DR4's layout: the Science_Alerts tables, 2026-12-03) and that folder's sub-folders, one level,
    each listed once; none found, an empty list (the table reported, not the task stopped)."""
    import os
    base = Path(table) / "data" if (Path(table) / "data").is_dir() else Path(table)
    found = []
    for name in sorted(os.listdir(base)):
        p = base / name
        if p.is_dir():
            found += [p / n for n in sorted(os.listdir(p)) if n.lower().endswith(".parquet")]
        elif name.lower().endswith(".parquet"):
            found.append(p)
    return found[index::count]


def _match_table(table, cells: dict, cols, wanted, index: int, count: int) -> tuple[list, int, list | None]:
    """One table's rows for the catalogue: DR4's layout through the cells that hold its stars (``cells``, this task's
    share) and, in each, the files whose range holds some (``gaia_mirror.files_with_ids``); a flat table file by file.
    Returns the row blocks, the files read, and a table keyed otherwise's first columns (None if keyed by source_id)."""
    from ..observations import gaia_mirror as gm
    parts, n_files, have = [], 0, None
    split = gm.partitioned(table)
    if split:
        jobs = []
        for cell, sub in cells.items():
            paths = gm.region_files(table, cell)
            if not paths:
                continue
            if have is None:
                have = gm.parquet_columns(paths[0])
                if "source_id" not in have:                  # a table keyed otherwise (a pair, an alert): reported
                    return [], 0, have[:12]
            jobs += list(gm.files_with_ids(paths, sub).items())
    else:
        jobs = [(p, wanted) for p in _flat_parquet(table, index, count)]
    for path, mine in jobs:
        if not split:                                       # a flat table: each file's own columns
            have = gm.parquet_columns(path)
            if "source_id" not in have:
                return [], n_files, have[:12]
        part = gm.read_parquet(path, None if cols is None else ["source_id", *[c for c in cols if c in have]],
                               ids=mine)
        n_files += 1
        if len(part.get("source_id", ())):
            parts.append(part)
    return parts, n_files, None


@task("t1-ids")
def t1_ids(ctx, thermometer: str = "", hold_out_sky: str = ""):
    """T1's stars as a catalogue for ``mirror-match`` (module docstring): thermometer status 0, inside T1's band, the
    held-out sky left out (``held_out_sky.leave_out``; its default region when not given)."""
    from ..amortized.domain import T1
    from ..validation.held_out_sky import HELD_OUT, leave_out
    if not thermometer:
        raise ValueError("t1-ids needs --thermometer")
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        sid = np.asarray(f["source_id"], np.int64)
        inside = (np.asarray(f["status"]) == 0) & T1.inside(np.asarray(f["ell"], float),
                                                            10 ** np.asarray(f["tau"], float))
    out = leave_out(sid, hold_out_sky or HELD_OUT)
    keep = inside & ~out
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / "ids.npz", {"source_id": np.unique(sid[keep])})
    info = {"thermometer": int(sid.size), "in_t1": int(inside.sum()), "held_out": int((inside & out).sum()),
            "kept": int(keep.sum()), "hold_out_sky": hold_out_sky or HELD_OUT}
    (ctx.output_dir / "summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    return info


@task("quality-flags")
def quality_flags_task(ctx, thermometer: str = "", labels: str = "", rv: str = "", orbits: str = "",
                       ids: str = "", rv_method: str = ""):
    """Each star's quality flags (module docstring; ``stars.quality_flags``): ``ids`` the stars (an ``.npz`` with
    source_id, ``t1-ids``'s), the thermometer (σ(A₀)), the RVS/XP labels (``labels-cut``'s file), the RV run's merged
    ``GaiaSourceWithRv.npz`` (RUWE, the image fit) under ``rv``, and ``NssMultiplicity.npz`` under ``orbits``. Without
    ``orbits`` the resolved-pair bit is not evaluated; with it, the file must exist (2026-12-06: v0 ran while the orbit
    merge was still running and silently left the bit out). ``rv_method``: an ``.npz`` with AllSourceRvs's source_id
    and rv_single_method_used (the RV-method bit; required to exist when given). Writes ``quality.npz`` (source_id,
    flags) and ``summary.json``."""
    from ..stars import quality_flags as qf
    if not ids or not thermometer:
        raise ValueError("quality-flags needs --ids and --thermometer")

    def load(path, keys=None):
        with np.load(_path(ctx, path), allow_pickle=False) as f:
            return {k: f[k] for k in (keys or f.files) if k in f.files}
    sid = load(ids, ["source_id"])["source_id"]
    therm = load(thermometer, ["source_id", "a0_sd"])
    lab = load(labels, ["source_id", "rvsxp_has_xp", "rvsxp_gaia_colours_used"]) if labels else None
    gaia = load(str(Path(rv) / "GaiaSourceWithRv.npz"), ["source_id", "ruwe", "ipd_frac_multi_peak"]) if rv else None
    multi = None
    if orbits:
        if not _path(ctx, str(Path(orbits) / "NssMultiplicity.npz")).exists():
            raise FileNotFoundError(f"quality-flags: no NssMultiplicity.npz under {orbits} (is the orbit merge done?)")
        multi = load(str(Path(orbits) / "NssMultiplicity.npz"), ["source_id"])
    rvs = load(rv_method, ["source_id", "rv_single_method_used"]) if rv_method else None
    if rvs is not None and "rv_single_method_used" not in rvs:
        raise KeyError(f"quality-flags: {rv_method} has no rv_single_method_used")
    out = qf.quality_flags(sid, therm, lab, gaia, multi, rvs)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / "quality.npz", {"source_id": out["source_id"], "flags": out["flags"]})
    info = {"stars": int(sid.size), "evaluated": out["evaluated"], "bits": qf.BITS,
            "catalogue_exclude": qf.CATALOGUE_EXCLUDE, "law_exclude": qf.LAW_EXCLUDE, "rv_exclude": qf.RV_EXCLUDE,
            **qf.counts(out["flags"])}
    (ctx.output_dir / "summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    return info


@task("mirror-match")
def mirror_match(ctx, ids: str = "", tables: str = "", columns: str = "", source_ids: str = "", max_cells: int = 0):
    """Other tables' rows for a catalogue's stars (module docstring); ``max_cells`` > 0: only the first so many cells
    of this task's share (a cost check before sizing a run)."""
    from ..observations import gaia_mirror as gm
    if not (ids or source_ids) or not tables:
        raise ValueError("mirror-match needs --ids (or --source-ids) and --tables")
    if source_ids:
        wanted = np.unique(np.array([int(x) for x in source_ids.split(",") if x.strip()], np.int64))
    else:
        with np.load(_path(ctx, ids), allow_pickle=False) as f:
            wanted = np.unique(np.asarray(f["source_id"], np.int64))
    cols = [c.strip() for c in columns.split(",") if c.strip()] or None
    groups = gm.ids_by_region(wanted)                        # DR4's cells holding the stars (pyia's table: no listing)
    cells = {c: groups[c] for c in sorted(groups)[ctx.index::ctx.count]}
    if max_cells > 0:
        cells = dict(list(cells.items())[:max_cells])
    out, info = {}, {"ids": int(wanted.size), "cells": len(cells), "tables": {}}
    for table in (t.strip() for t in tables.split(",") if t.strip()):
        name = Path(table).name
        parts, n_files, skipped = _match_table(table, cells, cols, wanted, ctx.index, ctx.count)
        merged = _concat_filled(parts)
        out.update({f"{name}__{k}": v for k, v in merged.items()})
        sid = np.asarray(merged.get("source_id", np.zeros(0)), np.int64)
        info["tables"][name] = {"files": n_files, "rows": int(sid.size), "stars": int(np.unique(sid).size),
                                **({"no_source_id": skipped} if skipped is not None else {})}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / f"match_{ctx.index:04d}.npz", out)
    (ctx.output_dir / f"summary_{ctx.index:04d}.json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)
    return info


@task("mirror-match-merge")
def mirror_match_merge(ctx, from_stage: str = "", from_count: int = 0):
    """The match tasks' rows into one file per table (module docstring)."""
    if not from_stage or from_count < 1:
        raise ValueError("mirror-match-merge needs --from-stage and --from-count")
    import zipfile
    stage = Path(ctx.output_root) / from_stage
    for i in range(from_count):
        if not (stage / f"summary_{i:04d}.json").exists():
            raise FileNotFoundError(f"match task {i} not done")
    # Streamed, one table and one column at a time, each column written straight into the table's .npz: holding every
    # shard of every table at once ran out of memory at 8 and 32 GB on DR4's orbit tables (their text columns,
    # 2026-12-05/06). np.load reads an .npz's arrays lazily, so only the column being merged is in memory.
    shards = [np.load(stage / f"match_{i:04d}.npz", allow_pickle=False) for i in range(from_count)]
    try:
        tables: dict = {}
        for f in shards:
            for k in f.files:
                name, col = k.split("__", 1)
                tables.setdefault(name, set()).add(col)
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        info = {}
        for name in sorted(tables):
            rows = [len(f[f"{name}__source_id"]) if f"{name}__source_id" in f.files else 0 for f in shards]
            used = [(f, n) for f, n in zip(shards, rows, strict=True) if n]           # empty blocks skipped (``_concat_filled``)
            path = ctx.output_dir / f"{name}.npz"
            part = path.with_name(path.stem + ".part.npz")
            sid = np.zeros(0, np.int64)
            with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
                ragged = []
                for col in (sorted(tables[name]) if used else []):
                    key = f"{name}__{col}"
                    blocks = [(n, f, key if key in f.files else None) for f, n in used]
                    if _text_bytes(blocks) > RAGGED_BYTES:   # stored ragged, one shard at a time (gaia_mirror)
                        ragged.append(col)
                        data, offsets = _ragged_text(blocks)
                        for suffix, arr in (("__utf8", data), ("__offsets", offsets)):
                            with z.open(col + suffix + ".npy", "w", force_zip64=True) as out:
                                np.lib.format.write_array(out, arr, allow_pickle=False)
                        del data, offsets
                        continue
                    v = _concat_column([(n, f[k] if k else None) for n, f, k in blocks])
                    if col == "source_id":
                        sid = np.asarray(v, np.int64)
                    with z.open(col + ".npy", "w", force_zip64=True) as out:
                        np.lib.format.write_array(out, np.asarray(v), allow_pickle=False)
                    del v
            part.replace(path)
            info[name] = {"rows": int(sid.size), "stars": int(np.unique(sid).size)}
            if ragged:
                info[name]["ragged"] = ragged
            print(json.dumps({name: info[name]}), flush=True)
    finally:
        for f in shards:
            f.close()
    (ctx.output_dir / "summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    return info


# ------------------------------------------------------------------------------------------------ outside labels
ID_COLUMNS = ("source_id", "dr4_source_id", "dr3_source_id")


@task("labels-cut")
def labels_cut(ctx, table: str = "", ids: str = "", id_column: str = "", columns: str = "", prefix: str = "rvsxp_",
               name: str = "labels.npz"):
    """A large Parquet file of labels cut to a catalogue's stars and its label columns (module docstring)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ..observations import gaia_mirror as gm
    if not table or not ids:
        raise ValueError("labels-cut needs --table and --ids")
    path = _path(ctx, table)
    meta = pq.ParquetFile(path).metadata                     # the footer only: readable without zstd
    schema = pq.read_schema(path)
    kinds = {f.name: str(f.type) for f in schema}
    key = id_column or next((c for c in ID_COLUMNS if c in kinds), "")
    if key not in kinds:
        raise KeyError(f"{table}: no id column among {ID_COLUMNS} (columns: {list(kinds)[:20]}); give --id-column")
    numeric = {f.name for f in schema
               if pa.types.is_integer(f.type) or pa.types.is_floating(f.type) or pa.types.is_boolean(f.type)}
    wanted = [c.strip() for c in columns.split(",") if c.strip()] or \
        [c for c in kinds if c.startswith(prefix) and c in numeric and c != key]
    missing = [c for c in wanted if c not in kinds]
    if missing or not wanted:
        raise KeyError(f"{table}: no columns {missing or prefix + '*'} (columns: {list(kinds)[:40]})")
    with np.load(_path(ctx, ids), allow_pickle=False) as f:
        release = "dr3_source_id" if "dr3" in key.lower() else "source_id"
        mine = np.unique(np.asarray(f[release], np.int64))
    mine = mine[mine > 0]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    info = {"table": str(path), "rows": int(meta.num_rows), "row_groups": int(meta.num_row_groups),
            "key": key, "matched_to": release, "columns": kinds}
    (ctx.output_dir / "schema.json").write_text(json.dumps(info, indent=1))
    rows = gm.read_parquet(path, [key, *wanted], ids=mine, id_column=key)
    out = {c: (np.asarray(v).astype(np.float32) if np.asarray(v).dtype.kind == "f" else np.asarray(v))
           for c, v in rows.items()}
    _save(ctx.output_dir / name, out)
    sid = np.asarray(out[key], np.int64)
    summary = {"stars_asked": int(mine.size), "rows": int(sid.size), "stars": int(np.unique(sid).size),
               "columns": wanted, "key": key, "bytes": int((ctx.output_dir / name).stat().st_size)}
    print(json.dumps(summary), flush=True)
    return summary
