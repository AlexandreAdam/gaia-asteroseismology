"""Clean-up of raw light-curve rows: drop what no analysis can use, group and sort the rest.

Code downstream of this step (``LightCurveSet`` and everything after it) assumes clean data
(design M3, D8). The clean-up works on plain NumPy arrays, the columns of a ``/lightcurves``
table, so it can be called on any data, not only on our files. It never rejects data: structural
problems (missing columns, unknown stars, bad codes) are the validator's job and raise here.

Rules
-----
Each row gets one reason code r, the first rule that applies, in this order:

====  ======================  ==================================================================
r     reason                  rule
====  ======================  ==================================================================
0     kept                    none of the rules below
1     ``nonfinite``           t, y or σ not finite
2     ``nonpositive_error``   σ ≤ 0
3     ``nonpositive_flux``    implied flux F ≤ 0: y ≤ 0 (absolute flux units); y ≤ −1 (relative
                              flux, y = F/F_ref − 1); magnitudes always imply F > 0
4     ``flagged_unusable``    flag bit 0 set
5     ``duplicate``           same (source_id, transit_id, band), or same (source_id, band, t)
                              when the data have no transit_id, as an earlier row (in input
                              order) that survived rules 1–4; the earlier row is kept
6     ``same_time``           same (star, band, t) as another kept row with a smaller error
                              (applied by the reader, ``hdf5_files.read_lightcurves``, to clean
                              files too; ``same_time``): one transit read twice
====  ======================  ==================================================================

**One transit read twice** (rule 6, 2026-12-11; your words: "keep the one with the smaller error, since it means the
CCD agreed"). DR4 gives some transits two rows with the same time and two transit ids (rule 5 keeps both): adjacent raw
rows, every band, values within their errors (the difference's spread 0.75 of the combined error: largely the same
photons), 20–38 % of giants at G 8–12 against 1 % at 12–13, ten times as often before 2015-06-03 (1.0–1.5 % of G rows)
as after (0.1 %); likely a bright star given two windows in one scan. The row of the smaller error is kept, the other
dropped as ``same_time``. The reader applies it, so files cleaned before it need no rerun.

Then the kept rows are grouped by star, in the order of the given ``source_id`` list, and sorted
by time within each star (a stable sort, so rows at equal times keep their input order). Star j
owns rows s_j … s_j + n_j − 1 with s_0 = 0, s_{j+1} = s_j + n_j. Stars with n_j = 0 are dropped
and listed. When the input has no ``transit_id``, star i's raw rows get 0, 1, … in time order,
counted over *all* its raw rows before any are dropped, so the numbers do not depend on the rules.
Missing optional columns are filled: ``fov`` = −1, ``psi`` = NaN, ``flag`` = 0.

Symbols
-------
=================  =========  ==================================================================
code               math       meaning
=================  =========  ==================================================================
``reason``         r          reason code of a row (0 = kept)
``time``           t          time [d]
``value``          y          measurement, in the data's unit
``error``          σ          its uncertainty
``start, count``   s_j, n_j   rows of kept star j in the clean columns
``raw_row``        —          index of each clean row in the input
=================  =========  ==================================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .file_schema import ABSOLUTE_FLUX_UNITS, BAND_CODES, FLAG_UNUSABLE, UNITS

KEPT = 0
REASONS = {1: "nonfinite", 2: "nonpositive_error", 3: "nonpositive_flux",
           4: "flagged_unusable", 5: "duplicate", 6: "same_time"}
"""Reason code → name, in the order the rules are applied."""

REQUIRED = ("source_id", "time", "value", "error", "band")
FILLED = {"transit_id": np.int64, "fov": np.int8, "psi": np.float64, "flag": np.uint16}


def star_index(source_ids, row_source_id) -> np.ndarray:
    """Position in ``source_ids`` of each row's star. Raises if a row names an unknown star."""
    ids = np.asarray(source_ids, dtype=np.int64)
    rows = np.asarray(row_source_id, dtype=np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError("source_id values of the stars must be unique")
    if rows.size == 0:
        return np.zeros(0, np.int64)
    order = np.argsort(ids, kind="stable")
    pos = np.minimum(np.searchsorted(ids[order], rows), max(ids.size - 1, 0))
    if ids.size == 0 or np.any(ids[order][pos] != rows):
        unknown = np.setdiff1d(rows, ids)
        raise ValueError(f"{unknown.size} source_id value(s) in the rows are not among the stars, "
                         f"e.g. {unknown[:3].tolist()}")
    return order[pos]


def _check(rows: Mapping[str, np.ndarray], unit: str) -> int:
    missing = [c for c in REQUIRED if c not in rows]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")
    n = np.asarray(rows["source_id"]).shape[0]
    for name, col in rows.items():
        if np.shape(col) != (n,):
            raise ValueError(f"column {name} has shape {np.shape(col)}, expected ({n},)")
    bad = ~np.isin(rows["band"], list(BAND_CODES.values()))
    if np.any(bad):
        raise ValueError(f"{int(bad.sum())} rows have a band code outside {set(BAND_CODES.values())}")
    return n


def same_time(star, band, t, error) -> np.ndarray:
    """Rule 6: True for the rows to drop, every row of a (star, band, t) but the one of the smallest error (the first
    in input order on a tie)."""
    star, band, t, error = (np.asarray(a) for a in (star, band, t, error))
    order = np.lexsort((np.arange(t.size), error, t, band, star))
    same = (star[order][1:] == star[order][:-1]) & (band[order][1:] == band[order][:-1]) & (t[order][1:] == t[order][:-1])
    drop = np.zeros(t.size, bool)
    drop[order[1:][same]] = True
    return drop


def _first_occurrence(*keys: np.ndarray) -> np.ndarray:
    """True for the first row (in input order) of every distinct key tuple."""
    n = keys[0].size
    order = np.lexsort((np.arange(n), *reversed(keys)))
    same = np.ones(max(n - 1, 0), bool)
    for k in keys:
        ks = k[order]
        same &= ks[1:] == ks[:-1]
    first = np.ones(n, bool)
    first[order[1:][same]] = False
    return first


def assign_transit_ids(star: np.ndarray, time: np.ndarray) -> np.ndarray:
    """0, 1, … per star in time order (stable), over all the given rows."""
    order = np.lexsort((time, star))
    count = np.bincount(star, minlength=int(star.max(initial=-1)) + 1)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    tid = np.empty(star.size, np.int64)
    tid[order] = np.arange(star.size) - start[star[order]]
    return tid


def row_reasons(rows: Mapping[str, np.ndarray], unit: str, star=None) -> np.ndarray:
    """Reason code of every row (0 = kept), applying the rules in order (module docstring).

    ``star`` is any integer label per row that identifies its star (default: ``source_id``).
    """
    n = _check(rows, unit)
    t = np.asarray(rows["time"], float)
    y = np.asarray(rows["value"], float)
    e = np.asarray(rows["error"], float)
    reason = np.zeros(n, np.uint8)

    def mark(code, where):
        reason[(reason == KEPT) & where] = code

    with np.errstate(invalid="ignore"):
        mark(1, ~(np.isfinite(t) & np.isfinite(y) & np.isfinite(e)))
        mark(2, e <= 0)
        if unit in ABSOLUTE_FLUX_UNITS:
            mark(3, y <= 0)
        elif unit == "relative_flux":
            mark(3, y <= -1)
    if "flag" in rows:
        mark(4, (np.asarray(rows["flag"]).astype(np.int64) & FLAG_UNUSABLE) != 0)
    alive = np.flatnonzero(reason == KEPT)
    star = np.asarray(rows["source_id"] if star is None else star, np.int64)
    band = np.asarray(rows["band"], np.int64)
    if "transit_id" in rows:
        keys = (star[alive], np.asarray(rows["transit_id"], np.int64)[alive], band[alive])
    else:
        keys = (star[alive], band[alive], t[alive])
    reason[alive[~_first_occurrence(*keys)]] = 5
    return reason


@dataclass(frozen=True)
class CleanedRows:
    """Clean rows grouped by star, and a record of everything dropped."""

    input_source_id: np.ndarray   # the stars given, in their order [n_in]
    source_index: np.ndarray      # position in input_source_id of each kept star [n_kept]
    start: np.ndarray             # [n_kept]
    count: np.ndarray             # [n_kept]
    columns: dict                 # clean columns, every input column plus the filled ones
    raw_row: np.ndarray           # input row of each clean row
    dropped_row: np.ndarray       # input rows dropped, ascending
    dropped_reason: np.ndarray    # their reason codes
    dropped_star: np.ndarray      # their star's position in input_source_id
    transit_id_assigned: bool     # True if the input had no transit_id

    @property
    def source_id(self) -> np.ndarray:
        """``source_id`` of the kept stars, in input order."""
        return self.input_source_id[self.source_index]

    @property
    def emptied_source_id(self) -> np.ndarray:
        """Stars of the input with no row left (including stars that had none)."""
        kept = np.zeros(self.input_source_id.size, bool)
        kept[self.source_index] = True
        return self.input_source_id[~kept]

    def summary(self) -> dict[str, int]:
        """Number of rows dropped per reason, and kept."""
        out = {name: int(np.sum(self.dropped_reason == code)) for code, name in REASONS.items()}
        out["kept"] = int(self.raw_row.size)
        return out

    def dropped_per_star(self) -> np.ndarray:
        """``[n_in, len(REASONS)]`` counts of dropped rows per input star and reason."""
        out = np.zeros((self.input_source_id.size, len(REASONS)), np.int64)
        np.add.at(out, (self.dropped_star, self.dropped_reason.astype(np.int64) - 1), 1)
        return out


def clean(source_ids, rows: Mapping[str, np.ndarray], unit: str) -> CleanedRows:
    """Apply the clean-up (module docstring) to the rows of the stars ``source_ids``.

    ``rows`` maps column names to 1-D arrays of equal length; it needs ``source_id``, ``time``,
    ``value``, ``error``, ``band``, and may hold any other column (kept and reordered alike).
    """
    _check(rows, unit)
    ids = np.asarray(source_ids, dtype=np.int64)
    star = star_index(ids, rows["source_id"])
    cols = {k: np.asarray(v) for k, v in rows.items()}
    time = cols["time"].astype(np.float64)
    assigned = "transit_id" not in cols
    if assigned:
        cols["transit_id"] = assign_transit_ids(star, time)
    # without a transit_id in the input, duplicates are judged on (star, band, time)
    reason = row_reasons({k: v for k, v in cols.items() if not (assigned and k == "transit_id")},
                         unit, star=star)

    keep = np.flatnonzero(reason == KEPT)
    order = keep[np.lexsort((time[keep], star[keep]))]
    n_per_star = np.bincount(star[order], minlength=ids.size)
    source_index = np.flatnonzero(n_per_star > 0)
    count = n_per_star[source_index]
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)

    n = time.size
    for name, dtype in FILLED.items():
        if name not in cols:
            fill = {"fov": -1, "psi": np.nan, "flag": 0}[name]
            cols[name] = np.full(n, fill, dtype)
    out = {k: v[order] for k, v in cols.items()}
    out["source_id"] = out["source_id"].astype(np.int64)
    out["time"] = out["time"].astype(np.float64)
    dropped = np.flatnonzero(reason != KEPT)
    return CleanedRows(input_source_id=ids, source_index=source_index, start=start,
                       count=count.astype(np.int64), columns=out, raw_row=order,
                       dropped_row=dropped, dropped_reason=reason[dropped],
                       dropped_star=star[dropped], transit_id_assigned=assigned)
