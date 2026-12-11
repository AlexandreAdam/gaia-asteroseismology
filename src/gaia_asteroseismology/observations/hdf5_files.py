"""Read and write the HDF5 files of the data contract: light curves, truth and estimates.

Reading a light-curve file runs the three steps of design M3, D8:

1. **validate** the structure (``file_validation``); an invalid file raises
   :class:`InvalidFileError` with every issue;
2. **clean** the rows (``cleaning.clean``), for an exchange-layout file;
3. **convert** time to TCB days since 2010.0 (``conventions.to_reference_time``) and build a
   ``LightCurveSet`` and its ``Source``s.

A clean-layout file is already the result of steps 2–3, so it is read directly, and a range of
its stars is one contiguous slice (``stars=slice(j0, j1)``).

Writers produce valid files only: each validates what it wrote and raises if not.

* :func:`write_exchange` writes a ``LightCurveSet`` as an exchange file (our simulator, M4);
  :func:`write_tables` writes arbitrary tables (messy test files, the example kit).
* :func:`write_clean` writes what :func:`read_lightcurves` returned, with its clean-up record.
* :func:`gather_stars` collects chosen stars of several clean files into one :class:`LightCurveFile` (a pilot's
  stars, written with :func:`write_clean`): each row keeps its exchange row (``raw_row``); the files gathered from
  are named in the header's ``source_file``.
* :func:`write_truth`, :func:`write_estimates` take νmax and Δν in d⁻¹ and store µHz
  (design M3, D5); :func:`read_truth`, :func:`read_estimates` convert back,

      f [d⁻¹] = 0.0864 · ν [µHz].

Columns are gzip-compressed with the shuffle filter (design M1, D6).

Symbols
-------
=======================  ======  ================================================================
code                     math    meaning
=======================  ======  ================================================================
``LightCurveFile``       —       what reading a light-curve file returns
``CleaningRecord``       —       the link from clean rows back to the exchange file
``raw_row``              —       row of the exchange file behind each clean row
``sha256``               —       checksum identifying a file in truth and estimates files
``nu``                   ν       frequency [µHz] on disk
``f``                    f       frequency [d⁻¹] in memory
=======================  ======  ================================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np

from ..conventions import (
    TIME_REFERENCE_JD,
    microhertz_to_per_day,
    per_day_to_microhertz,
    to_reference_time,
)
from . import file_schema as fs
from .cleaning import REASONS, clean, same_time
from .file_validation import Report, validate
from .lightcurve_set import LightCurveSet
from .photometric_systems import GAIA_DR3, GAIA_DR4, Band, PhotometricSystem
from .source import Source

SYSTEMS = {GAIA_DR3.name: GAIA_DR3, GAIA_DR4.name: GAIA_DR4}
"""Photometric systems a file may name, by ``PhotometricSystem.name``."""

_COMPRESSION = dict(compression="gzip", shuffle=True)
_SOURCE_FIELDS = ("source_id", "ra", "dec", "G", "bp_rp", "parallax", "parallax_error", "L",
                  "L_error", "Teff", "Teff_error")
_F_REF = tuple(f"f_ref_{b.name}" for b in Band)
_ROW_COLUMNS = ("source_id", "time", "value", "error", "band", "transit_id", "fov", "psi", "flag")


class InvalidFileError(ValueError):
    """A file failed validation; ``report`` lists every issue."""

    def __init__(self, report: Report):
        self.report = report
        super().__init__(str(report))


def sha256(path) -> str:
    """Hex sha256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check(path) -> Report:
    report = validate(path)
    if not report.ok:
        raise InvalidFileError(report)
    return report


def _read(ds: h5py.Dataset, sel=slice(None)) -> np.ndarray:
    if h5py.check_string_dtype(ds.dtype) is not None:
        return np.asarray(ds.asstr()[sel], dtype=object)
    return ds[sel]


def _attr(h5, name, default=None):
    value = h5.attrs.get(name, default)
    return value.decode() if isinstance(value, bytes) else value


# ---------------------------------------------------------------- generic tables
def write_tables(path, attrs: Mapping, tables: Mapping[str, Mapping[str, np.ndarray]],
                 units: Mapping[str, str] | None = None, check: bool = True) -> Path:
    """Write ``tables`` (group → column → 1-D array) and root ``attrs``; validate if ``check``.

    ``units`` maps ``"group/column"`` to a ``units`` attribute to attach.
    """
    path = Path(path)
    with h5py.File(path, "w") as h5:
        for k, v in attrs.items():
            if v is not None:
                h5.attrs[k] = v
        for group, cols in tables.items():
            g = h5.create_group(group.strip("/"))
            for name, values in cols.items():
                values = np.asarray(values)
                kw = _COMPRESSION if values.size else {}
                if values.dtype.kind in "OU":
                    g.create_dataset(name, data=values.astype(object), dtype=h5py.string_dtype(),
                                     **kw)
                else:
                    g.create_dataset(name, data=values, **kw)
        for key, unit in (units or {}).items():
            h5[key].attrs["units"] = unit
    if check:
        _check(path)
    return path


# ---------------------------------------------------------------- light curves
@dataclass(frozen=True)
class CleaningRecord:
    """Where clean rows came from, and what the clean-up dropped (design M3, D8)."""

    source_file: str
    source_sha256: str
    raw_row: np.ndarray            # exchange-file row of each clean row
    dropped_row: np.ndarray        # exchange-file rows dropped
    dropped_reason: np.ndarray     # their reason codes (cleaning.REASONS)
    emptied_source_id: np.ndarray  # stars with no usable row


@dataclass(frozen=True)
class LightCurveFile:
    """A light-curve file read into memory: clean light curves, their stars, and provenance."""

    lightcurves: LightCurveSet
    sources: tuple[Source, ...]           # aligned with lightcurves
    cleaning: CleaningRecord
    attrs: dict
    extra_columns: dict = field(default_factory=dict)   # other row columns, aligned with rows


def _sources_from_columns(cols: Mapping[str, np.ndarray]) -> tuple[Source, ...]:
    skip = {"start", "count", *_F_REF}
    names = [k for k in cols if k not in skip]
    out = []
    for j in range(len(cols["source_id"])):
        rec = {k: (cols[k][j].item() if hasattr(cols[k][j], "item") else cols[k][j])
               for k in names}
        out.append(Source.from_record(rec))
    return tuple(out)


def _f_ref(cols: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    return np.stack([np.asarray(cols[k], float) if k in cols else np.full(n, np.nan)
                     for k in _F_REF], axis=1) if n else np.zeros((0, len(Band)))


def _system(name: str) -> PhotometricSystem:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise ValueError(f"unknown photometric_system {name!r}; known: {sorted(SYSTEMS)}") from None


def read_lightcurves(path, *, stars: slice | None = None, unit=None) -> LightCurveFile:
    """Read a light-curve file (either layout) into clean light curves.

    ``stars`` selects a range of stars, for clean-layout files only. ``unit`` converts the values
    (default: keep the file's unit).
    """
    path = Path(path)
    _check(path)
    with h5py.File(path, "r") as h5:
        attrs = {k: _attr(h5, k) for k in h5.attrs}
        if attrs.get("layout", "exchange") == "clean":
            lcf = _read_clean(h5, path, attrs, stars)
        else:
            if stars is not None:
                raise ValueError("stars= needs a clean-layout file; exchange files are read whole")
            lcf = _read_exchange(h5, path, attrs)
    if unit is not None:
        lcf = LightCurveFile(lcf.lightcurves.to(unit), lcf.sources, lcf.cleaning, lcf.attrs,
                             lcf.extra_columns)
    return lcf


def _one_row_per_transit(rows: Mapping, start, count, cleaning: CleaningRecord):
    """Rule 6 (``cleaning.same_time``): one row per (star, band, time), the smaller error kept; the rows, each star's
    start and count, and the record (the dropped rows listed as ``same_time``)."""
    start, count = np.asarray(start, np.int64), np.asarray(count, np.int64)
    if count.size and not np.array_equal(start, np.r_[0, np.cumsum(count)[:-1]]):
        raise ValueError("the rows are not one contiguous block per star")
    star = np.repeat(np.arange(count.size), count)
    drop = same_time(star, rows["band"], rows["time"], rows["error"])
    if not drop.any():
        return rows, start, count, cleaning
    keep = ~drop
    n = star.size
    rows = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == n else v) for k, v in rows.items()}
    count = np.bincount(star[keep], minlength=count.size)
    start = np.r_[0, np.cumsum(count)[:-1]].astype(np.int64)
    code = next(c for c, name in REASONS.items() if name == "same_time")
    raw = np.asarray(cleaning.raw_row)
    cleaning = replace(cleaning, raw_row=raw[keep],
                       dropped_row=np.r_[np.asarray(cleaning.dropped_row, np.int64), raw[drop]],
                       dropped_reason=np.r_[np.asarray(cleaning.dropped_reason), np.full(drop.sum(), code)].astype(np.uint8))
    return rows, start, count, cleaning


def _build(src: Mapping, rows: Mapping, start, count, attrs, cleaning, has_psi) -> LightCurveFile:
    rows, start, count, cleaning = _one_row_per_transit(rows, start, count, cleaning)
    n = len(src["source_id"])
    columns = {c: rows[c] for c in _ROW_COLUMNS if c != "source_id"}
    extra = {k: v for k, v in rows.items() if k not in _ROW_COLUMNS and k != "raw_row"}
    lcs = LightCurveSet(src["source_id"], start, count, columns, attrs["unit"],
                        system=_system(attrs["photometric_system"]), f_ref=_f_ref(src, n),
                        has_scan_angle=has_psi, window=extra.get("af_window"))   # DR4: each row's AF window
    return LightCurveFile(lcs, _sources_from_columns(src), cleaning, attrs, extra)


def lightcurves_from_exchange(src: Mapping, rows: Mapping, attrs: Mapping, *, source_file: str = "memory",
                              source_sha256: str = "") -> LightCurveFile:
    """Clean light curves from exchange-layout tables held in memory: what :func:`read_lightcurves` does with an
    exchange file after reading it (cleaning, time reference). The training stream (M10) uses it so simulated stars
    reach the networks through the same code as real files."""
    out = clean(src["source_id"], rows, attrs["unit"])
    kept = {k: np.asarray(v)[out.source_index] for k, v in src.items() if k not in ("start", "count")}
    cols = dict(out.columns)
    cols["time"] = to_reference_time(cols["time"], attrs["time_reference_jd"], attrs["time_scale"])
    has_psi = "psi" in rows and bool(np.all(np.isfinite(cols["psi"])))
    record = CleaningRecord(source_file, source_sha256, out.raw_row, out.dropped_row,
                            out.dropped_reason, out.emptied_source_id)
    attrs = {**attrs, "time_scale": "TCB", "time_reference_jd": TIME_REFERENCE_JD}
    return _build(kept, cols, out.start, out.count, attrs, record, has_psi)


def _read_exchange(h5, path, attrs) -> LightCurveFile:
    src = {k: _read(v) for k, v in h5["sources"].items()}
    rows = {k: _read(v) for k, v in h5["lightcurves"].items()}
    return lightcurves_from_exchange(src, rows, attrs, source_file=path.name, source_sha256=sha256(path))


def _read_clean(h5, path, attrs, stars) -> LightCurveFile:
    g = h5["sources"]
    sel = stars if stars is not None else slice(None)
    src = {k: _read(v, sel) for k, v in g.items()}
    start, count = src.pop("start"), src.pop("count")
    r0 = int(start[0]) if start.size else 0
    r1 = int(start[-1] + count[-1]) if start.size else 0
    rows = {k: _read(v, slice(r0, r1)) for k, v in h5["lightcurves"].items()}
    dropped = {k: _read(v) for k, v in h5["cleaning"].items()}
    record = CleaningRecord(attrs["source_file"], attrs["source_sha256"], rows["raw_row"],
                            dropped["row"], dropped["reason"],
                            _read(h5["cleaning_sources/source_id"]))
    has_psi = bool(np.all(np.isfinite(rows["psi"])))
    return _build(src, rows, start - r0, count, attrs, record, has_psi)


def _lightcurve_tables(lcs: LightCurveSet, sources: Sequence[Source]):
    if len(sources) != len(lcs) or any(s.source_id != i for s, i in zip(sources, lcs.source_id, strict=True)):
        raise ValueError("sources must be aligned with the light curves (same source_id order)")
    recs = [s.to_record() for s in sources]
    src = {"source_id": lcs.source_id}
    for k in _SOURCE_FIELDS[1:]:
        values = np.array([r[k] for r in recs], float)
        if k in ("ra", "dec") or np.any(np.isfinite(values)):
            src[k] = values
    for b, name in zip(Band, _F_REF, strict=True):
        if np.any(np.isfinite(lcs.f_ref[:, b])):
            src[name] = lcs.f_ref[:, b]
    extra_keys = set.intersection(*(set(s.extra) for s in sources)) if sources else set()
    for k in sorted(extra_keys):
        src[k] = np.array([s.extra[k] for s in sources])
    src["start"], src["count"] = lcs.start, lcs.count
    rows = {"source_id": np.repeat(lcs.source_id, lcs.count)}
    for c in _ROW_COLUMNS[1:]:
        rows[c] = getattr(lcs, c)
    rows["band"] = rows["band"].astype(np.int8)
    return src, rows


def _lightcurve_attrs(lcs: LightCurveSet, producer: str, layout: str) -> dict:
    return dict(file_kind="lightcurves", schema_version=fs.SCHEMA_VERSION, unit=lcs.unit.value,
                photometric_system=lcs.system.name, time_scale="TCB",
                time_reference_jd=TIME_REFERENCE_JD, producer=producer, layout=layout,
                created=_now())


def write_exchange(path, lightcurves: LightCurveSet, sources: Sequence[Source], *,
                   producer: str, extra_columns: Mapping[str, np.ndarray] | None = None) -> Path:
    """Write light curves as an exchange file (rows grouped, with ``start``/``count``)."""
    src, rows = _lightcurve_tables(lightcurves, sources)
    if not lightcurves.has_scan_angle:
        rows.pop("psi")
    rows.update(extra_columns or {})
    return write_tables(path, _lightcurve_attrs(lightcurves, producer, "exchange"),
                        {"sources": src, "lightcurves": rows}, units={"sources/ra": "deg",
                                                                      "sources/dec": "deg"})


def write_clean(path, lcf: LightCurveFile, *, producer: str, provenance: Mapping[str, str] | None = None) -> Path:
    """Write a clean-layout file from what :func:`read_lightcurves` returned (all its stars); the source file's
    ``gaia_release`` is kept, so that the pipeline's guard against the neutral instrument still sees real epochs.
    ``provenance``: further header attributes (text), e.g. the raw batch a file came from."""
    src, rows = _lightcurve_tables(lcf.lightcurves, lcf.sources)
    rows.update(lcf.extra_columns)
    rows["raw_row"] = lcf.cleaning.raw_row
    attrs = _lightcurve_attrs(lcf.lightcurves, producer, "clean")
    attrs.update(source_file=lcf.cleaning.source_file, source_sha256=lcf.cleaning.source_sha256)
    if "gaia_release" in lcf.attrs:                 # real epochs stay marked as real (design/dr4_assumptions.md F1)
        release = lcf.attrs["gaia_release"]
        attrs["gaia_release"] = release.decode() if isinstance(release, bytes) else str(release)
    for k, v in (provenance or {}).items():
        if k in attrs:
            raise ValueError(f"provenance may not override the header's {k!r}")
        attrs[k] = str(v)
    return write_tables(path, attrs, {
        "sources": src, "lightcurves": rows,
        "cleaning": {"row": lcf.cleaning.dropped_row,
                     "reason": lcf.cleaning.dropped_reason.astype(np.uint8)},
        "cleaning_sources": {"source_id": lcf.cleaning.emptied_source_id.astype(np.int64)},
    })


def common_windows_of(path) -> str:
    """The common windows' version a clean file's clean-up dropped (``common_dimming.windows_of``): its header's
    ``common_windows``, else read from all its rows' times (a file from before T1.28 R5), without reading the rest;
    ``not-dr4`` for a file of no real DR4 epochs (simulated, or another release), which has no such windows."""
    from .common_dimming import windows_of
    with h5py.File(Path(path), "r") as h5:
        attrs = {k: _attr(h5, k) for k in h5.attrs}
        release = attrs.get("gaia_release")
        if (release.decode() if isinstance(release, bytes) else str(release)) != "DR4":
            return "not-dr4"
        if attrs.get("common_windows"):
            return windows_of(attrs, ())
        return windows_of(attrs, _read(h5["lightcurves/time"]))


def gather_stars(picks: Sequence[tuple]) -> LightCurveFile:
    """Stars from several clean-layout files as one ``LightCurveFile``: ``picks`` is a sequence of (path, star indices
    in that file). The files' release and photometric system must agree; the clean-up record keeps each row's
    ``raw_row`` and names the files (``source_file``; ``source_sha256`` empty: there is no single source). The rows'
    extra columns (DR4's ``af_window``, …) follow their rows when every file has them (register A10: a pilot drawn
    without its rows' window would be refused by the stage)."""
    lcs, sources, raw, names, release = [], [], [], [], None
    extra, keys = {}, None
    for path, indices in picks:
        indices = [int(j) for j in indices]
        if not indices:
            continue
        lcf = read_lightcurves(path)
        rel = lcf.attrs.get("gaia_release")
        rel = rel.decode() if isinstance(rel, bytes) else rel
        if release is not None and rel != release:
            raise ValueError(f"{path}: gaia_release {rel!r}, the others {release!r}")
        release = rel
        names.append(Path(path).name)
        keys = set(lcf.extra_columns) if keys is None else keys & set(lcf.extra_columns)
        for j in indices:
            rows = lcf.lightcurves.rows(j)
            lcs.append(lcf.lightcurves[j])
            sources.append(lcf.sources[j])
            raw.append(np.asarray(lcf.cleaning.raw_row)[rows])
            for k, v in lcf.extra_columns.items():
                extra.setdefault(k, []).append(np.asarray(v)[rows])
    if not lcs:
        raise ValueError("no star picked")
    extra = {k: np.concatenate(extra[k]) for k in sorted(keys or ())}
    record = CleaningRecord(",".join(names), "", np.concatenate(raw).astype(np.int64), np.zeros(0, np.int64),
                            np.zeros(0, np.uint8), np.zeros(0, np.int64))
    attrs = {} if release is None else {"gaia_release": release}
    return LightCurveFile(LightCurveSet.from_lightcurves(lcs), tuple(sources), record, attrs, extra)


# ---------------------------------------------------------------- truth and estimates
@dataclass(frozen=True)
class TableFile:
    """A truth or estimates file: header and tables, frequencies in d⁻¹."""

    attrs: dict
    tables: dict

    def __getitem__(self, group: str) -> dict:
        return self.tables[group.strip("/")]


def _frequency_columns(spec: fs.FileSpec):
    return {(t.group.strip("/"), c.name) for t in spec.tables for c in t.columns
            if c.unit == fs.MICROHERTZ}


def _write_table_file(path, spec, attrs, tables, units=None) -> Path:
    freq = _frequency_columns(spec)
    out = {g: {k: (per_day_to_microhertz(v) if (g, k) in freq else v) for k, v in cols.items()}
           for g, cols in tables.items()}
    all_units = {f"{g}/{k}": fs.MICROHERTZ for g, k in freq if g in out and k in out[g]}
    all_units.update(units or {})
    return write_tables(path, {"file_kind": spec.kind, "schema_version": fs.SCHEMA_VERSION,
                               **attrs}, out, all_units)


def _read_table_file(path, kind: str) -> TableFile:
    _check(path)
    with h5py.File(path, "r") as h5:
        attrs = {k: _attr(h5, k) for k in h5.attrs}
        if attrs["file_kind"] != kind:
            raise ValueError(f"{path} holds {attrs['file_kind']!r}, expected {kind!r}")
        freq = _frequency_columns(fs.spec_for(kind))
        tables = {g: {k: (microhertz_to_per_day(_read(v)) if (g, k) in freq else _read(v))
                      for k, v in grp.items()} for g, grp in h5.items()}
    return TableFile(attrs, tables)


def write_truth(path, truth: Mapping[str, np.ndarray], *, lightcurve_sha256: str,
                lightcurve_file: str | None = None, producer: str | None = None,
                outlier_rows: Mapping[str, np.ndarray] | None = None,
                extra_tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
                extra_attrs: Mapping | None = None, units: Mapping[str, str] | None = None) -> Path:
    """Write a truth file; ``numax``, ``dnu`` in d⁻¹ (stored in µHz).

    ``extra_tables`` (group → columns) and ``extra_attrs`` hold anything else the producer wants
    to keep, e.g. population-level systematics and hyperparameters; they are stored as given.
    ``units`` maps ``"group/column"`` of extra columns to a ``units`` attribute.
    """
    tables = {"truth": dict(truth)}
    if outlier_rows is not None:
        tables["truth_rows"] = dict(outlier_rows)
    for group, cols in (extra_tables or {}).items():
        tables[group.strip("/")] = dict(cols)
    attrs = dict(lightcurve_sha256=lightcurve_sha256, lightcurve_file=lightcurve_file,
                 producer=producer, **(extra_attrs or {}))
    return _write_table_file(path, fs.TRUTH, attrs, tables, units)


def read_truth(path) -> TableFile:
    """Read a truth file; ``numax``, ``dnu`` in d⁻¹."""
    return _read_table_file(path, "truth")


def write_estimates(path, estimates: Mapping[str, np.ndarray], *, lightcurve_sha256: str,
                    pipeline_version: str, lightcurve_file: str | None = None,
                    units: Mapping[str, str] | None = None, extra_attrs: Mapping | None = None) -> Path:
    """Write an estimates file; frequencies in d⁻¹ (stored in µHz). ``units`` maps ``"estimates/column"`` of
    extra columns to a ``units`` attribute; ``extra_attrs`` go into the header as given."""
    return _write_table_file(path, fs.ESTIMATES, dict(lightcurve_sha256=lightcurve_sha256,
                                                      pipeline_version=pipeline_version,
                                                      lightcurve_file=lightcurve_file, **(extra_attrs or {})),
                             {"estimates": dict(estimates)}, units)


def read_estimates(path) -> TableFile:
    """Read an estimates file; frequencies in d⁻¹."""
    return _read_table_file(path, "estimates")
