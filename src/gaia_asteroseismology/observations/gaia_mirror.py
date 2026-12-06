"""Reading a local mirror of Gaia's bulk tables (DR4 on rusty, from December 2): the files, their sky ranges, their
tables and per-source epoch photometry as one row per transit (runbook D0; study 102).

**The layout.** A bulk table is a directory of files, each holding the sources of a contiguous range of HEALPix pixels,
named by that range as Gaia's DR3 bulk download is (``GaiaSource_000000-003111.csv.gz``: level-8 pixels 0–3111). A
source's pixel is in its identifier, so the range gives the file's source_id range,

    h(level) = source_id // 2^(35 + 2 (12 − level)),     file [h₀, h₁] ↔ source_id ∈ [h₀ 2^s, (h₁ + 1) 2^s),
    s = 35 + 2 (12 − level),

and the files of other tables over the same sky (astrophysical parameters, the DR3 neighbourhood, epoch photometry)
are found by overlapping ranges (``overlapping``), with no index of identifiers and no join across the whole sky. A
file whose name carries no range raises (``healpix_range``): the layout then needs a look, not a guess.

**The formats** (``read_table``): CSV or ECSV, gzipped or not (ECSV's YAML header as ``#`` comments; ``null`` and empty
fields as missing), FITS, Parquet. Missing values become NaN in float columns and ``MASKED`` (−1) in integer ones (a flag
of unknown state, which the DR4 epoch reader refuses), as ``gaia_epochs.as_columns`` does for DataLink's tables.

**Epoch photometry per source** (``per_transit``): a bulk file may hold one row per source with an array per transit
column, as DR3's did (strings such as ``[1.2, null, 3.4]`` in CSV); it is flattened to one row per transit, scalar
columns repeated, so that ``gaia_epochs.epoch_rows`` reads it as it reads DataLink's product. A column holding k values
per transit (the 12 CCD flags) is concatenated as stored, transit-major, and ``gaia_epochs.dr4_flag_columns`` checks its
size. Already one row per transit (DR4's own data model): its array cells (the CCD flags) stacked, one row each.

**DR4's own layout** (the Flatiron mirror, 2026-12-02; ``partitioned``): a table is a directory whose ``data/`` holds
one ``region=<cell>`` folder per nested HEALPix cell (the cells' names have 3 to 7 digits: the sky split finer where it
is dense), each with ``sector_<k>/`` folders of VOParquet files (``<Table>_<cell>_<k>_<n>.parquet``). Every table of
the release is split over the same cells, by its sources' ids, so a source's rows in every table are in the cell of
the same name: a task takes a set of cells (``regions``) and reads the same cells in each table (``read_region``), with
no matching across the sky. DR4 has no single gaia_source readable on the mirror; its All-source tables (astrometry,
photometry, flags) together hold its columns: ``read_region`` with several tables reads from each the columns it holds,
joins them on ``source_id`` (inner), keeps ``in_gaia_source`` where a table states it, and renames DR4's names to the
reader's (``aliases``: the reader's name → DR4's).

**Finding a source's files** (``ids_by_region``, ``files_with_ids``; pyia, 2026-12-03): a source's cell is one search
of its level-8 pixel against the cells' first pixels (pyia's table of DR4's 1 788 cells, carried with the package: no
listing), and within a cell the files are sorted by source_id, so the files that hold k of the cell's sources are found
by bisecting on the files' footer ranges, opening ~k log₂(n/k) of the n footers,

    h₈ = source_id // 2^43,     cell = the last cell whose first pixel ≤ h₈,     file f holds the ids in [min_f, max_f],

and only those files are read, each for its own ids. The footers are not compressed, so this works with a pyarrow
built without zstd (rusty's, 2026-12-03); the data are read by ``parquet_reader``'s choice as before.

Directories are listed once each (``files``, ``regions``, ``region_files``), never recursively (ceph's metadata load).

**Long text in merged tables** (``text_column``; 2026-12-06): a fixed-width text array is as wide as its longest cell,
4 bytes a character on every row, so a few long cells (DR4's orbit ``correlations``, ``related_sources``) made one
column tens of GB. A merged table stores such a column ragged, as its cells' UTF-8 bytes and their offsets,

    ``<col>__utf8``: the bytes, concatenated,     ``<col>__offsets``: o₀ = 0, …, o_n,     cell i = bytes[o_i : o_{i+1}],

and ``text_column`` reads either form.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``level``           —           the HEALPix level of the files' ranges (8 for DR3's bulk download)
``h0``, ``h1``      h₀, h₁      a file's first and last pixel
``shift``           s           bits of source_id below the pixel index at ``level``
—                   h₈          a source's level-8 nested HEALPix pixel
—                   min_f, …    a file's least and greatest source_id (its footer's statistics)
—                   o_i         a ragged text column's offset of cell i in its bytes
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; Gaia DR3's
documentation, §14.1 (the bulk download's layout) and §20.7.1 (epoch photometry); design/dr4_runbook.md, D0.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

SUFFIXES = (".csv.gz", ".csv", ".ecsv.gz", ".ecsv", ".fits", ".fits.gz", ".parquet")
MASKED = -1
_RANGE = re.compile(r"(\d+)[-_](\d+)")


def shift(level: int) -> int:
    """Bits of source_id below the HEALPix index at ``level``."""
    return 35 + 2 * (12 - int(level))


def healpix_range(name, level: int = 8) -> tuple[int, int]:
    """(lo, hi): the source_id range [lo, hi) of a bulk file named by its pixels (module docstring)."""
    stem = Path(name).name
    found = _RANGE.findall(stem)
    if not found:
        raise ValueError(f"{stem}: no HEALPix range in the name; the mirror's layout is not the bulk download's")
    h0, h1 = (int(x) for x in found[-1])
    if h1 < h0:
        raise ValueError(f"{stem}: range {h0}-{h1} runs backwards")
    s = shift(level)
    return h0 << s, (h1 + 1) << s


def files(directory) -> list[Path]:
    """The table's files in ``directory``, sorted by name (one listing, not recursive)."""
    directory = Path(directory)
    names = sorted(n for n in os.listdir(directory) if n.lower().endswith(SUFFIXES))
    if not names:
        raise FileNotFoundError(f"{directory}: no table file ({', '.join(SUFFIXES)})")
    return [directory / n for n in names]


def overlapping(paths: Iterable, lo: int, hi: int, level: int = 8) -> list[Path]:
    """The files of ``paths`` whose source_id range meets [lo, hi)."""
    out = []
    for p in paths:
        a, b = healpix_range(p, level)
        if a < hi and lo < b:
            out.append(Path(p))
    return out


def _plain(values) -> np.ndarray:
    """A column as a plain array: floats with NaN, integers with ``MASKED`` where missing, strings as str."""
    a = np.asarray(values)
    if a.dtype.kind == "O":
        flat = a.ravel()
        if any(isinstance(x, (str, bytes)) for x in flat):   # text stays text: a digit string (flags_gspspec) is not
            out = np.empty(a.shape, dtype=object)                  # a number (2026-12-03)
            out.ravel()[:] = ["" if x is None else x.decode() if isinstance(x, bytes) else x for x in flat]
            return out
        try:
            return np.asarray(a, float)
        except (TypeError, ValueError):
            return a
    return a


def read_table(path, columns=None) -> dict:
    """One bulk file as name → array (module docstring); ``columns`` limits what is read (missing ones raise)."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".csv", ".csv.gz", ".ecsv", ".ecsv.gz")):
        import pandas as pd
        names = list(columns) if columns else list(pd.read_csv(path, comment="#", nrows=0).columns)
        frame = pd.read_csv(path, comment="#", usecols=list(columns) if columns else None,
                            dtype={c: str for c in names if c.startswith("flags_")},   # digit strings, kept as text
                            na_values=["null", ""], keep_default_na=True, low_memory=False)
        out = {}
        for c in frame.columns:
            s = frame[c]
            if s.dtype.kind == "f" and c.endswith(("source_id", "_id", "flags", "flag", "index")) and s.isna().any():
                out[c] = np.where(s.isna(), MASKED, s.fillna(MASKED)).astype(np.int64)
            elif s.dtype.kind == "b":
                out[c] = s.to_numpy()
            elif s.dtype.kind == "O" and set(s.dropna().unique()) <= {"true", "false", "True", "False"}:
                out[c] = s.astype(str).str.lower().eq("true").to_numpy()
            else:
                out[c] = _plain(s.to_numpy())
        return out
    if name.endswith(".parquet"):                     # through ``parquet_reader``: rusty's pyarrow has no zstd
        return read_parquet(path, columns)
    if name.endswith((".fits", ".fits.gz")):
        from astropy.table import Table

        from .gaia_epochs import as_columns
        table = Table.read(path)
        if columns:
            table = table[list(columns)]
        return as_columns(table)
    raise ValueError(f"{path.name}: not a format the mirror reader knows ({', '.join(SUFFIXES)})")


def take(cols: dict, mask) -> dict:
    """The rows of ``mask`` of every column."""
    mask = np.asarray(mask)
    return {k: np.asarray(v)[mask] for k, v in cols.items()}


def _as_array(cell) -> np.ndarray:
    """One per-source array cell: a list or array as given, or a CSV string ``[a, b, null]`` (or ``(a, b)``)."""
    if isinstance(cell, str):
        body = cell.strip().lstrip("[(").rstrip(")]")
        if not body.strip():
            return np.zeros(0)
        parts = [p.strip() for p in body.split(",")]
        try:
            return np.array([np.nan if p in ("null", "", "nan", "NaN") else float(p) for p in parts])
        except ValueError:
            return np.array(parts, dtype=object)
    if cell is None or (np.isscalar(cell) and not isinstance(cell, (list, tuple))):
        return np.atleast_1d(np.asarray(cell))
    return np.asarray(cell)


def _is_array_column(values) -> bool:
    a = np.asarray(values)
    if a.dtype.kind != "O" or a.size == 0:
        return a.ndim > 1
    first = next((v for v in a if v is not None and not (isinstance(v, float) and np.isnan(v))), None)
    return isinstance(first, (list, tuple, np.ndarray)) or (isinstance(first, str) and first.strip()[:1] in "[(")


def per_transit(cols: dict, time_column: str = "g_obs_time") -> dict:
    """Per-source epoch photometry as one row per transit (module docstring); one-row-per-transit columns returned as
    they are. The number of transits of a source is the length of its ``time_column`` array."""
    if not any(_is_array_column(v) for v in cols.values()):
        return cols
    if time_column not in cols:
        raise KeyError(f"epoch photometry without {time_column!r}")
    if not _is_array_column(cols[time_column]):                # one row per transit, some cells arrays (CCD flags)
        out = {}
        for k, v in cols.items():
            if _is_array_column(v):
                a = np.stack([_as_array(c) for c in v]) if len(v) else np.zeros((0, 0))
                out[k] = np.where(np.isnan(a), MASKED, a).astype(np.int64) if a.dtype.kind == "f" and \
                    k.endswith(("flags", "flag")) else a
            else:
                out[k] = np.asarray(v)
        return out
    arrays = {k: [_as_array(c) for c in v] for k, v in cols.items() if _is_array_column(v)}
    n = np.array([a.size for a in arrays[time_column]], np.int64)
    out = {}
    for k, v in cols.items():
        if k in arrays:
            parts = arrays[k]
            vals = np.concatenate(parts) if parts else np.zeros(0)
            if vals.dtype.kind == "f" and k.endswith(("flags", "flag", "n_obs", "transit_id")):
                vals = np.where(np.isnan(vals), MASKED, vals).astype(np.int64)
            width = vals.size // max(int(n.sum()), 1)
            out[k] = vals.reshape(-1, width) if width > 1 and vals.size == width * n.sum() else vals
        else:
            out[k] = np.repeat(np.asarray(v), n)
    return out


# ------------------------------------------------------------------------------------- DR4's partitioned layout
REGION = "region="


def partitioned(table) -> bool:
    """Whether ``table`` is in DR4's layout: a ``data/`` folder of ``region=`` cells (module docstring)."""
    data = Path(table) / "data"
    return data.is_dir() and any(n.startswith(REGION) for n in os.listdir(data))


def regions(table) -> list[str]:
    """The cells of a partitioned table, sorted (one listing of its ``data/``)."""
    names = sorted(n[len(REGION):] for n in os.listdir(Path(table) / "data") if n.startswith(REGION))
    if not names:
        raise FileNotFoundError(f"{table}/data: no {REGION}<cell> folder; the layout is not DR4's")
    return names


def region_files(table, region: str) -> list[Path]:
    """The Parquet files of one cell of a partitioned table: its ``sector_`` folders, each listed once; files directly
    in the cell's folder too. An absent cell has none."""
    cell = Path(table) / "data" / f"{REGION}{region}"
    if not cell.is_dir():
        return []
    out = []
    for name in sorted(os.listdir(cell)):
        p = cell / name
        if p.is_dir():
            out += [p / n for n in sorted(os.listdir(p)) if n.lower().endswith(".parquet")]
        elif name.lower().endswith(".parquet"):
            out.append(p)
    return out


def ids_by_region(ids) -> dict[str, np.ndarray]:
    """The ids grouped by their DR4 cell (module docstring; pyia's table of cells), each group sorted and unique."""
    from pyia.io import region_of
    ids = np.unique(np.asarray(ids, np.int64))
    if ids.size == 0:
        return {}
    cells = np.asarray(region_of(ids))
    return {str(c): ids[cells == c] for c in np.unique(cells)}


def id_range(path, column: str = "source_id") -> tuple[int, int] | None:
    """A Parquet file's least and greatest ``column`` from its footer's statistics (no data read, no codec needed);
    None if the file has no such column, (−∞, +∞) as int64 if a row group states none."""
    import pyarrow.parquet as pq
    meta = pq.ParquetFile(path).metadata
    j = meta.schema.to_arrow_schema().get_field_index(column)
    if j < 0:
        return None
    lo, hi = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    for k in range(meta.num_row_groups):
        st = meta.row_group(k).column(j).statistics
        if st is None or not st.has_min_max:
            return np.iinfo(np.int64).min, np.iinfo(np.int64).max
        lo, hi = min(lo, int(st.min)), max(hi, int(st.max))
    return lo, hi


def files_with_ids(paths, ids) -> dict[Path, np.ndarray]:
    """{file: the ids within its range} for files sorted by, and not overlapping in, source_id (one cell's; module
    docstring): bisection on the footers' ranges. A file without source_id raises (the table is keyed otherwise)."""
    paths = list(paths)
    ids = np.unique(np.asarray(ids, np.int64))
    hits: dict[Path, np.ndarray] = {}

    def rec(lo: int, hi: int, sub: np.ndarray) -> None:
        if lo >= hi or sub.size == 0:
            return
        mid = (lo + hi) // 2
        rng = id_range(paths[mid])
        if rng is None:
            raise KeyError(f"{paths[mid]}: no source_id column")
        inside = sub[(sub >= rng[0]) & (sub <= rng[1])]
        if inside.size:
            hits[paths[mid]] = inside
        rec(lo, mid, sub[sub < rng[0]])
        rec(mid + 1, hi, sub[sub > rng[1]])

    rec(0, len(paths), ids)
    return dict(sorted(hits.items()))


def read_ids(table, columns, ids, region: str | None = None, reader: str | None = None) -> dict:
    """A partitioned table's rows for ``ids`` (module docstring): only the cells that hold them (or ``region``'s
    alone, for ids already of that cell) and, in each, only the files whose range holds some, each read for its own."""
    groups = {region: np.unique(np.asarray(ids, np.int64))} if region is not None else ids_by_region(ids)
    wanted = None if columns is None else list(dict.fromkeys(["source_id", *columns]))
    parts = []
    for cell, sub in groups.items():
        for path, mine in files_with_ids(region_files(table, cell), sub).items():
            parts.append(read_parquet(path, wanted, mine, reader))
    return _concat(parts, wanted or ["source_id"])


def parquet_columns(path) -> list[str]:
    """A Parquet file's column names, from its footer (no data read)."""
    import pyarrow.parquet as pq
    return list(pq.read_schema(path).names)


READERS = ("pyarrow", "polars", "duckdb", "fastparquet")


def _pyarrow_has_zstd() -> bool:
    try:
        import pyarrow as pa
    except ImportError:
        return False
    return bool(pa.Codec.is_available("zstd"))


def parquet_reader() -> str:
    """The Parquet reader to use: ``GAIA_PARQUET_READER`` if set, else pyarrow if it was built with zstd (the
    mirror's codec), else the first of polars, duckdb, fastparquet installed (each carries its own zstd). Raises if
    none can read the mirror (2026-12-02: rusty's pyarrow was built without zstd)."""
    chosen = os.environ.get("GAIA_PARQUET_READER", "")
    if chosen:
        if chosen not in READERS:
            raise ValueError(f"GAIA_PARQUET_READER={chosen!r}: one of {READERS}")
        return chosen
    if _pyarrow_has_zstd():
        return "pyarrow"
    import importlib.util
    for name in READERS[1:]:
        if importlib.util.find_spec(name) is not None:
            return name
    raise ImportError("no Parquet reader with zstd: pyarrow was built without it and none of polars, duckdb, "
                      "fastparquet is installed")


def _as_cells(values) -> np.ndarray:
    """A column as a plain array, list cells as an object array of arrays (``per_transit``)."""
    a = np.asarray(values) if not isinstance(values, list) else None
    if a is not None and a.dtype.kind != "O":
        return a
    vals = list(values)
    if any(isinstance(v, (list, tuple, np.ndarray)) for v in vals):
        out = np.empty(len(vals), dtype=object)
        for i, v in enumerate(vals):
            out[i] = np.asarray(v) if v is not None else np.zeros(0)
        return out
    return _plain(np.array(vals, dtype=object))


def read_parquet(path, columns=None, ids=None, reader: str | None = None, id_column: str = "source_id") -> dict:
    """One Parquet file as name → array; ``columns`` limits what is read, ``ids`` the rows (``id_column`` in ids). List
    cells (DR4's per-CCD flags) come as an object array of arrays (``per_transit``). ``reader``: ``parquet_reader``'s
    choice by default."""
    columns = list(columns) if columns else None
    if ids is not None:
        ids = np.unique(np.asarray(ids, np.int64))
        if ids.size == 0:
            return {c: np.zeros(0) for c in (columns or parquet_columns(path))}
    reader = reader or parquet_reader()
    if reader == "pyarrow":
        import pyarrow.parquet as pq
        filters = [(id_column, "in", ids.tolist())] if ids is not None else None
        table = pq.read_table(path, columns=columns, filters=filters)
        out = {}
        for name in table.column_names:
            col = table.column(name)
            try:
                out[name] = _plain(col.to_numpy())
            except Exception:                               # noqa: BLE001 - nested types: one object per row
                out[name] = _as_cells(col.to_pylist())
        return out
    if reader == "polars":
        import polars as pl
        lazy = pl.scan_parquet(str(path))
        if columns:
            lazy = lazy.select(columns)
        if ids is not None:
            lazy = lazy.filter(pl.col(id_column).is_in(ids.tolist()))
        frame = lazy.collect()
        return {c: (_as_cells(frame[c].to_list()) if isinstance(frame[c].dtype, (pl.List, pl.Array))
                    else _plain(frame[c].to_numpy())) for c in frame.columns}
    if reader == "duckdb":
        import duckdb
        con = duckdb.connect()
        con.execute("SET threads TO 1")
        cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        query = f"SELECT {cols} FROM read_parquet(?)"
        args = [str(path)]
        if ids is not None:
            con.register("wanted", __import__("pandas").DataFrame({"sid": ids}))
            query += f' WHERE "{id_column}" IN (SELECT sid FROM wanted)'
        rel = con.execute(query, args)
        names = [d[0] for d in rel.description]
        rows = rel.fetchnumpy()
        con.close()
        return {c: _as_cells(rows[c].tolist()) if np.asarray(rows[c]).dtype.kind == "O" else _plain(np.asarray(rows[c]))
                for c in names}
    if reader == "fastparquet":
        from fastparquet import ParquetFile
        frame = ParquetFile(str(path)).to_pandas(columns=columns)
        if ids is not None:
            frame = frame[np.isin(frame[id_column].to_numpy(np.int64), ids)]
        return {c: _as_cells(frame[c].tolist()) if frame[c].dtype.kind == "O" else _plain(frame[c].to_numpy())
                for c in frame.columns}
    raise ValueError(f"reader {reader!r}: one of {READERS}")


def _concat(parts: list, columns) -> dict:
    parts = [p for p in parts if p and len(next(iter(p.values()))) > 0]
    if not parts:
        return {c: np.zeros(0) for c in columns}
    return {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in parts[0]}


def table_columns(table) -> list[str]:
    """The columns of a partitioned table, from its first cell's first file's footer."""
    for region in regions(table):
        found = region_files(table, region)
        if found:
            return parquet_columns(found[0])
    raise FileNotFoundError(f"{table}: no Parquet file in its first cells")


def plan_columns(tables, columns, aliases=None, known=None) -> tuple[list, list]:
    """Which table gives each wanted column (the first that has it, under its own name or its DR4 alias), and the
    wanted columns no table has. ``known``: each table's columns, if already read (else from its footer)."""
    aliases = aliases or {}
    have = [list(known[i]) if known is not None else table_columns(t) for i, t in enumerate(tables)]
    plan = [{} for _ in tables]                         # per table: DR4's name → the reader's
    missing = []
    for c in columns:
        if c == "source_id":
            continue
        for i, cols in enumerate(have):
            name = c if c in cols else aliases.get(c) if aliases.get(c) in cols else None
            if name is not None:
                plan[i][name] = c
                break
        else:
            missing.append(c)
    for i, cols in enumerate(have):                    # in_gaia_source where a table states it (the first such)
        if "in_gaia_source" in cols and "in_gaia_source" not in columns:
            plan[i]["in_gaia_source"] = "in_gaia_source"
            break
    return plan, missing


def read_region(tables, region: str, columns, ids=None, aliases=None, plan=None) -> dict:
    """One cell of one or several partitioned tables as name → array (module docstring): each table's share of
    ``columns`` (``plan_columns``), joined on source_id (inner), ``in_gaia_source`` kept where stated, DR4's names
    renamed to the reader's. ``ids`` limits the rows, and the files read to those whose range holds some (``files_with_ids``)."""
    tables = [tables] if isinstance(tables, (str, Path)) else list(tables)
    if plan is None:
        plan, missing = plan_columns(tables, columns, aliases)
        if missing:
            raise KeyError(f"no table has {missing} ({', '.join(str(t) for t in tables)})")
    merged = None
    for table, share in zip(tables, plan, strict=True):
        if not share:
            continue
        wanted = ["source_id", *share]
        if ids is None:
            part = _concat([read_parquet(p, wanted) for p in region_files(table, region)], wanted)
        else:                                          # only the files whose range holds some (``files_with_ids``)
            part = read_ids(table, share, ids, region=region)
        part = {share.get(k, k): v for k, v in part.items()}
        if sum(1 for x in plan if x) > 1:              # a join: one row a source (never for one table: the epochs)
            _, first = np.unique(np.asarray(part["source_id"], np.int64), return_index=True)
            part = {k: np.asarray(v)[np.sort(first)] for k, v in part.items()}
        if merged is None:
            merged = part
            continue
        a, b = np.asarray(merged["source_id"], np.int64), np.asarray(part["source_id"], np.int64)
        _, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
        merged = {**{k: np.asarray(v)[ia] for k, v in merged.items()},
                  **{k: np.asarray(v)[ib] for k, v in part.items() if k != "source_id"}}
    if merged is None:
        return {c: np.zeros(0) for c in ("source_id", *columns)}
    if "in_gaia_source" in merged and "in_gaia_source" not in columns:
        keep = np.asarray(merged.pop("in_gaia_source")).astype(bool)
        merged = take(merged, keep)
    return merged


def text_column(arrays, name: str) -> np.ndarray:
    """Column ``name`` of a merged table (an ``np.load`` result or a dict), whether stored plainly or ragged (module
    docstring: ``<name>__utf8`` and ``<name>__offsets``)."""
    keys = arrays.files if hasattr(arrays, "files") else list(arrays)
    if name in keys:
        return np.asarray(arrays[name])
    if f"{name}__utf8" not in keys:
        raise KeyError(name)
    data = np.asarray(arrays[f"{name}__utf8"], np.uint8).tobytes()
    o = np.asarray(arrays[f"{name}__offsets"], np.int64)
    return np.array([data[a:b].decode("utf-8") for a, b in zip(o[:-1], o[1:], strict=True)], dtype=str)
