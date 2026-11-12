"""Structural checks of light-curve, truth and estimates files, and the ``gaia-seismo`` CLI.

The validator answers one question: can this file be read without guessing? (design M3, D8,
step 1). It checks the header, the tables, the column kinds and lengths, the codes, and the links
between tables, all against ``file_schema``. Each failure is one :class:`Issue`: what is wrong,
where, and how to fix it. Rows that are readable but unusable (NaN, σ ≤ 0, flux ≤ 0, flagged,
duplicated) are not errors: the clean-up drops them, and the validator reports how many as
warnings, using the clean-up's own rules (``cleaning.row_reasons``).

A file is valid when it has no errors. A clean-layout file must also already satisfy what the
clean-up guarantees: no droppable rows, rows grouped by star with consistent ``start``/``count``,
times sorted within each star, our time origin and scale.

Command line::

    gaia-seismo validate FILE [FILE ...]

prints every issue and exits with status 1 if any file has an error.

Symbols
-------
=============  ======  ==================================================================
code           math    meaning
=============  ======  ==================================================================
``Issue``      —       one finding: level (error or warning), where, what, fix
``Report``     —       the findings for one file; ``ok`` when there is no error
``start``      s_j     first row of star j (clean layout)
``count``      n_j     number of rows of star j (clean layout)
=============  ======  ==================================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from . import file_schema as fs
from .cleaning import REASONS, row_reasons

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    level: str
    where: str
    what: str
    fix: str = ""

    def __str__(self) -> str:
        return f"{self.level.upper():7s} {self.where}: {self.what}" + \
            (f" Fix: {self.fix}" if self.fix else "")


@dataclass
class Report:
    path: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        head = (f"{self.path}: {'valid' if self.ok else 'INVALID'} "
                f"({len(self.errors)} errors, {len(self.warnings)} warnings)")
        return "\n".join([head, *(f"  {i}" for i in self.issues)])


# ---------------------------------------------------------------- kinds
def _value_kind_ok(value, kind: str) -> bool:
    if kind == "string":
        return isinstance(value, (str, bytes))
    if kind == "integer":
        return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    if kind in ("float", "float64"):
        return isinstance(value, (int, float, np.integer, np.floating)) and \
            not isinstance(value, (bool, np.bool_))
    if kind == "bool":
        return isinstance(value, (bool, np.bool_))
    return False


def _dtype_kind_ok(dtype: np.dtype, kind: str) -> bool:
    if kind == "string":
        return h5py.check_string_dtype(dtype) is not None or dtype.kind in "SU"
    if kind == "integer":
        return dtype.kind in "iu"
    if kind == "float":
        return dtype.kind == "f"
    if kind == "float64":
        return dtype == np.float64
    if kind == "bool":
        return dtype.kind == "b"
    return False


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _examples(values) -> str:
    v = np.asarray(values).ravel()
    return ", ".join(map(str, v[:3].tolist())) + (", …" if v.size > 3 else "")


# ---------------------------------------------------------------- the checks
class _Checker:
    def __init__(self, h5: h5py.File):
        self.h5 = h5
        self.issues: list[Issue] = []
        self.columns: dict[str, dict[str, np.ndarray]] = {}

    def error(self, where, what, fix=""):
        self.issues.append(Issue(ERROR, where, what, fix))

    def warn(self, where, what, fix=""):
        self.issues.append(Issue(WARNING, where, what, fix))

    # -------------------------------------------------------- header
    def header(self) -> fs.FileSpec | None:
        attrs = self.h5.attrs
        if "file_kind" not in attrs:
            self.error("/", "no file_kind attribute.",
                       f"set the root attribute file_kind to one of {', '.join(fs.FILE_KINDS)}.")
            return None
        kind = _text(attrs["file_kind"])
        if kind not in fs.FILE_KINDS:
            self.error("/", f"file_kind is {kind!r}.",
                       f"use one of {', '.join(fs.FILE_KINDS)}.")
            return None
        layout = _text(attrs.get("layout", "exchange"))
        if kind == "lightcurves" and layout not in fs.LAYOUTS:
            self.error("/", f"layout is {layout!r}.", "use 'exchange' or leave it out.")
            layout = "exchange"
        spec = fs.spec_for(kind, layout)
        for a in spec.attributes:
            if a.name not in attrs:
                if a.required:
                    self.error("/", f"required attribute {a.name} is missing ({a.description}).",
                               f"add the root attribute {a.name}.")
                continue
            value = attrs[a.name]
            if isinstance(value, np.ndarray) and value.shape == ():
                value = value[()]
            if not _value_kind_ok(value, a.kind):
                self.error("/", f"attribute {a.name} should be a {a.kind}, got {value!r}.",
                           f"store {a.name} as a single {a.kind}.")
                continue
            if a.name == "schema_version" and int(value) != fs.SCHEMA_VERSION:
                self.error("/", f"schema_version is {int(value)}; this validator knows version "
                                f"{fs.SCHEMA_VERSION}.",
                           f"write version {fs.SCHEMA_VERSION}, or use a newer validator.")
            elif a.allowed and a.kind == "string" and _text(value) not in a.allowed:
                self.error("/", f"attribute {a.name} is {_text(value)!r}.",
                           f"use one of {', '.join(map(str, a.allowed))}.")
            elif a.kind in ("float", "float64") and not np.isfinite(float(value)):
                self.error("/", f"attribute {a.name} is not finite.", "give a finite number.")
        return spec

    # -------------------------------------------------------- tables
    def table(self, table: fs.Table) -> dict[str, np.ndarray] | None:
        g = table.group
        if g not in self.h5:
            if table.required:
                self.error(g, "required table is missing.",
                           f"create the group {g} with the columns {', '.join(table.required_names)}.")
            return None
        group = self.h5[g]
        if not isinstance(group, h5py.Group):
            self.error(g, "is a dataset, not a group.", f"make {g} a group of 1-D datasets.")
            return None
        cols, lengths, good = {}, {}, True
        for name, item in group.items():
            if not isinstance(item, h5py.Dataset) or item.ndim != 1:
                self.error(f"{g}/{name}", "is not a 1-D dataset.",
                           "store every column as a 1-D array.")
                good = False
                continue
            lengths[name] = item.shape[0]
            known = name in table.names
            if known:
                c = table.column(name)
                if not _dtype_kind_ok(item.dtype, c.kind):
                    self.error(f"{g}/{name}", f"has dtype {item.dtype}, expected kind {c.kind}.",
                               f"store {name} as {c.dtype}.")
                    good = False
                    continue
                if "units" in item.attrs and c.unit and not c.unit.startswith("(") \
                        and _text(item.attrs["units"]) != c.unit:
                    self.error(f"{g}/{name}", f"units attribute is {_text(item.attrs['units'])!r}, "
                                              f"expected {c.unit!r}.",
                               f"convert to {c.unit}, or remove the units attribute.")
            cols[name] = item[()]
        for name in table.required_names:
            if name not in group:
                self.error(f"{g}/{name}", "required column is missing.",
                           f"add {name} ({table.column(name).description}).")
                good = False
        if len(set(lengths.values())) > 1:
            self.error(g, "columns have different lengths: " +
                       ", ".join(f"{k} {v}" for k, v in lengths.items()) + ".",
                       "every column of a table needs one value per row.")
            return None
        if good and table.key and all(k in cols for k in table.key):
            n_dup = self._duplicates(*(cols[k] for k in table.key))
            if n_dup:
                self.error(g, f"{n_dup} rows repeat the key ({', '.join(table.key)}).",
                           "make the key unique.")
                good = False
        self.columns[g] = cols
        return cols if good else None

    @staticmethod
    def _duplicates(*keys) -> int:
        if keys[0].size == 0:
            return 0
        arr = np.rec.fromarrays([np.asarray(k) for k in keys])
        return int(arr.size - np.unique(arr).size)

    # -------------------------------------------------------- light curves
    def lightcurves(self, spec: fs.FileSpec):
        src = self.table(spec.table("/sources"))
        rows = self.table(spec.table("/lightcurves"))
        clean = spec.layout == "clean"
        for t in spec.tables[2:]:
            self.table(t)
        unit = _text(self.h5.attrs.get("unit", ""))
        if src is not None:
            ra, dec = src["ra"].astype(float), src["dec"].astype(float)
            bad = ~(np.isfinite(ra) & (ra >= 0) & (ra < 360))
            if bad.any():
                self.error("/sources/ra", f"{int(bad.sum())} values outside [0, 360) deg, "
                           f"e.g. source_id {_examples(src['source_id'][bad])}.",
                           "give ICRS right ascension in degrees.")
            bad = ~(np.isfinite(dec) & (np.abs(dec) <= 90))
            if bad.any():
                self.error("/sources/dec", f"{int(bad.sum())} values outside [−90, 90] deg, "
                           f"e.g. source_id {_examples(src['source_id'][bad])}.",
                           "give ICRS declination in degrees.")
        if rows is None:
            return
        band = rows["band"].astype(np.int64)
        bad = ~np.isin(band, list(fs.BAND_CODES.values()))
        if bad.any():
            self.error("/lightcurves/band", f"{int(bad.sum())} rows have codes other than 0, 1, 2 "
                       f"(e.g. {_examples(np.unique(band[bad]))}).", "use 0 = G, 1 = BP, 2 = RP.")
            return
        if "fov" in rows:
            bad = ~np.isin(rows["fov"].astype(np.int64), list(fs.FOV_CODES.values()))
            if bad.any():
                self.error("/lightcurves/fov", f"{int(bad.sum())} rows have codes other than "
                           "1, 2, −1.", "use 1, 2, or −1 when unknown.")
        if "flag" in rows:
            f = rows["flag"].astype(np.int64)
            if np.any((f < 0) | (f > 0xFFFF)):
                self.error("/lightcurves/flag", "values outside 0 … 65535.",
                           "store flag as a 16-bit unsigned mask.")
                return
        if src is None:
            return
        ids = src["source_id"].astype(np.int64)
        unknown = np.setdiff1d(rows["source_id"].astype(np.int64), ids)
        if unknown.size:
            self.error("/lightcurves/source_id", f"{unknown.size} stars have rows but are not in "
                       f"/sources, e.g. {_examples(unknown)}.",
                       "add a /sources row (source_id, ra, dec) for every star.")
            return
        sid = rows["source_id"].astype(np.int64)
        if unit == "relative_flux":
            missing = []
            for b, code in fs.BAND_CODES.items():
                in_band = np.unique(sid[band == code])
                if in_band.size == 0:
                    continue
                name = f"f_ref_{b}"
                if name not in src:
                    missing.append(name)
                    continue
                f_ref = src[name].astype(float)[np.isin(ids, in_band)]
                bad = ~(np.isfinite(f_ref) & (f_ref > 0))
                if bad.any():
                    self.error(f"/sources/{name}", f"{int(bad.sum())} stars with {b} rows have no "
                               "positive reference flux.", "give F_ref > 0 for each.")
            if missing:
                self.error("/sources", f"{', '.join(missing)} required when unit = relative_flux "
                           "(the file has rows in those bands).",
                           "add the reference flux per star and band [gaia_flux].")
        rowless = np.setdiff1d(ids, sid)
        if rowless.size and not clean:
            self.warn("/sources", f"{rowless.size} stars have no rows, e.g. "
                      f"{_examples(rowless)}; they will be reported as not detected.")
        reasons = row_reasons({k: v for k, v in rows.items()
                               if k in ("source_id", "time", "value", "error", "band",
                                        "transit_id", "flag")}, unit) if unit in fs.UNITS else None
        if reasons is not None:
            for code, name in REASONS.items():
                n = int(np.sum(reasons == code))
                if n == 0:
                    continue
                if clean:
                    self.error("/lightcurves", f"{n} rows the clean-up would drop ({name}).",
                               "a clean file holds only usable rows; re-run the clean-up.")
                else:
                    self.warn("/lightcurves", f"{n} rows will be dropped by the clean-up ({name}).")
        if "start" in src or "count" in src or clean:
            self.offsets(src, sid, rows["time"].astype(float))
        if clean:
            if _text(self.h5.attrs.get("time_scale", "")) != "TCB" or \
                    float(self.h5.attrs.get("time_reference_jd", np.nan)) != fs.TIME_REFERENCE_JD:
                self.error("/", "a clean file must use TCB days since JD "
                                f"{fs.TIME_REFERENCE_JD}.", "re-run the reader's time conversion.")

    def offsets(self, src, sid, time):
        if "start" not in src or "count" not in src:
            self.error("/sources", "start and count must be given together.",
                       "add both, or neither (offsets are optional in the exchange layout).")
            return
        start, count = src["start"].astype(np.int64), src["count"].astype(np.int64)
        expected = np.concatenate([[0], np.cumsum(count)[:-1]])
        if np.any(count < 0) or not np.array_equal(start, expected) or count.sum() != sid.size:
            self.error("/sources", "start/count do not tile /lightcurves (start[0] = 0, "
                       "start[j+1] = start[j] + count[j], sum(count) = number of rows).",
                       "recompute them, or remove both and let the reader group the rows.")
            return
        owner = np.repeat(src["source_id"].astype(np.int64), count)
        if not np.array_equal(owner, sid):
            self.error("/sources", "start/count do not match the source_id of the rows.",
                       "recompute them, or remove both and let the reader group the rows.")
            return
        same = owner[1:] == owner[:-1]
        if np.any(np.diff(time)[same] < 0):
            self.error("/lightcurves/time", "rows are not sorted by time within each star.",
                       "sort each star's rows by time, or remove start/count.")

    # -------------------------------------------------------- truth, estimates
    def truth(self, spec: fs.FileSpec):
        cols = self.table(spec.table("/truth"))
        rows = self.table(spec.table("/truth_rows"))
        if cols is not None:
            for q in ("numax", "dnu"):
                if q in cols:
                    v = cols[q].astype(float)
                    bad = np.isfinite(v) & (v <= 0)
                    if bad.any():
                        self.error(f"/truth/{q}", f"{int(bad.sum())} values ≤ 0.",
                                   f"give {q} in µHz, or NaN when it does not apply.")
        if rows is not None and np.any(rows["row"].astype(np.int64) < 0):
            self.error("/truth_rows/row", "negative row indices.",
                       "give 0-based indices into /lightcurves.")

    def estimates(self, spec: fs.FileSpec):
        cols = self.table(spec.table("/estimates"))
        if cols is None:
            return
        for q in ("numax", "dnu"):
            lo, mid, hi = (cols[q + s].astype(float) for s in ("_lo", "", "_hi"))
            with np.errstate(invalid="ignore"):
                bad = np.isfinite(mid) & ~((lo <= mid) & (mid <= hi))
            if bad.any():
                self.error(f"/estimates/{q}", f"{int(bad.sum())} rows where {q}_lo ≤ {q} ≤ "
                           f"{q}_hi fails.", "check the percentiles.")


def validate_file(h5: h5py.File) -> list[Issue]:
    """Issues of an open HDF5 file."""
    checker = _Checker(h5)
    spec = checker.header()
    if spec is not None:
        {"lightcurves": checker.lightcurves, "truth": checker.truth,
         "estimates": checker.estimates}[spec.kind](spec)
    return checker.issues


def validate(path) -> Report:
    """Validate the file at ``path``."""
    report = Report(str(path))
    try:
        with h5py.File(path, "r") as h5:
            report.issues = validate_file(h5)
    except OSError as exc:
        report.issues = [Issue(ERROR, "/", f"cannot open as HDF5 ({exc}).",
                               "write the file with h5py or another HDF5 library.")]
    return report


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gaia-seismo",
                                     description="Tools for Gaia asteroseismology data files.")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check light-curve, truth or estimates files")
    v.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    status = 0
    for path in args.files:
        report = validate(path)
        print(report)
        status |= not report.ok
    return status


if __name__ == "__main__":
    sys.exit(main())
