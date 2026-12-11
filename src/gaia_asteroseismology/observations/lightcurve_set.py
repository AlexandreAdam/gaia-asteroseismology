"""Many light curves in one ragged (CSR) store, and padded batches for vectorised computation.

Storage (design decision D6)
----------------------------
Every per-measurement column is concatenated over stars: star j owns the rows
``start[j] : start[j] + count[j]``, with ``start[0] = 0`` and ``start[j+1] = start[j] + count[j]``.
Nothing is padded in storage; this is the layout of the HDF5 files (M3), so reading a range of
stars is one contiguous slice. ``set[j]`` or ``set.by_id(source_id)`` builds that star's
:class:`~gaia_asteroseismology.observations.lightcurve.LightCurve`.

All stars share one ``unit`` and one photometric ``system``. Reference fluxes F_ref,j,b (per star
and band) are stored as an ``[n_stars, 3]`` array, NaN where not set.

Order and identity
------------------
``sorted_by_length()`` reorders the stars by number of rows. Stars of similar length then sit
together, so a batch wastes little padding. ``original_index[j]`` records where star j was before
any reordering, so every result can be mapped back (decision D4).

Batches
-------
``batches(B)`` yields :class:`Batch` objects of up to B consecutive stars, padded to a common width

    W = 32 ⌈ max_j n_j / 32 ⌉,

so a JIT compiler sees at most a few dozen distinct shapes. Row j of every array holds star j's
n_j measurements in its first n_j cells, then padding. ``mask[j, k]`` is True exactly for real
measurements. Padded cells hold value = 0, error = 1, t = the star's last real time, band = 0,
transit_id = −1, flag = 0: finite numbers, so they cannot poison gradients. Code that consumes a
batch must use ``mask``; padding must never change a result.

Symbols
-------
==================  ===========  ==========================================================
code                math         meaning
==================  ===========  ==========================================================
``start, count``    s_j, n_j     row range of star j in the column arrays
``original_index``  —            position of star j before any reordering
``f_ref``           F_ref,j,b    reference flux of star j in band b; NaN if not set
``B``               B            stars per batch
``W``               W            padded width of a batch (multiple of 32)
``mask``            M_jk         True where cell (j, k) is a real measurement
==================  ===========  ==========================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

import numpy as np

from .epochs import UNKNOWN_FOV, Epochs
from .lightcurve import LightCurve
from .photometric_systems import GAIA_DR3, Band, PhotometricSystem
from .unit_conversions import Unit, from_flux, reference_flux, to_flux

PAD_MULTIPLE = 32
"""Batch widths are rounded up to a multiple of this, bounding the number of shapes."""

COLUMNS = ("time", "value", "error", "band", "fov", "psi", "transit_id", "flag")
_DTYPES = dict(time=np.float64, value=np.float64, error=np.float64, band=np.uint8, fov=np.int8,
               psi=np.float64, transit_id=np.int64, flag=np.uint16)


def _read_only(a, dtype):
    out = np.array(a, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


class LightCurveSet:
    """Light curves of many stars in ragged column storage. Immutable once built."""

    def __init__(self, source_id, start, count, columns: dict, unit, *,
                 system: PhotometricSystem = GAIA_DR3, f_ref=None, original_index=None,
                 has_scan_angle: bool = False, window=None):
        self.unit = Unit(unit)
        self.system = system
        self.has_scan_angle = bool(has_scan_angle)
        self.source_id = _read_only(source_id, np.int64)
        self.start = _read_only(start, np.int64)
        self.count = _read_only(count, np.int64)
        n_src = self.source_id.size
        n_obs = int(self.count.sum())
        if self.start.shape != (n_src,) or self.count.shape != (n_src,):
            raise ValueError("start and count must have one entry per source")
        if np.any(self.count < 0):
            raise ValueError("count must be non-negative")
        expected = np.concatenate([[0], np.cumsum(self.count)[:-1]]) if n_src else self.start
        if not np.array_equal(self.start, expected):
            raise ValueError("start must be contiguous: start[0] = 0, start[j+1] = start[j] + count[j]")
        if np.unique(self.source_id).size != n_src:
            raise ValueError("source_id values must be unique")
        missing = set(COLUMNS) - set(columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        for name in COLUMNS:
            arr = _read_only(columns[name], _DTYPES[name])
            if arr.shape != (n_obs,):
                raise ValueError(f"column {name} has shape {arr.shape}, expected ({n_obs},)")
            setattr(self, name, arr)
        star = np.repeat(np.arange(n_src), self.count)
        same = star[1:] == star[:-1]
        if np.any(np.diff(self.time)[same] < 0):
            raise ValueError("times must be sorted within each star")
        self.f_ref = _read_only(np.full((n_src, len(Band)), np.nan) if f_ref is None else f_ref,
                                np.float64)
        if self.f_ref.shape != (n_src, len(Band)):
            raise ValueError(f"f_ref must have shape ({n_src}, {len(Band)})")
        self.original_index = _read_only(
            np.arange(n_src) if original_index is None else original_index, np.int64)
        self._row_of_id = {int(s): j for j, s in enumerate(self.source_id)}
        self.window = None if window is None else _read_only(window, np.int8)   # the AF window field per row (DR4)
        if self.window is not None and self.window.shape != (n_obs,):
            raise ValueError(f"window has shape {self.window.shape}, expected ({n_obs},)")

    # ------------------------------------------------------------ construction
    @classmethod
    def from_lightcurves(cls, lightcurves: Iterable[LightCurve], unit=None) -> LightCurveSet:
        """Concatenate light curves; all are converted to ``unit`` (default: the first one's)."""
        lcs = list(lightcurves)
        if not lcs:
            raise ValueError("need at least one light curve")
        unit = Unit(unit if unit is not None else lcs[0].unit)
        system = lcs[0].system
        if any(lc.system is not system for lc in lcs):
            raise ValueError("all light curves must share one photometric system")
        lcs = [lc if lc.unit is unit else lc.to(unit) for lc in lcs]
        count = np.array([lc.n for lc in lcs])
        start = np.concatenate([[0], np.cumsum(count)[:-1]])
        has_psi = all(lc.epochs.has_scan_angle for lc in lcs)
        has_window = all(lc.epochs.window is not None for lc in lcs)
        cols = dict(
            time=np.concatenate([lc.t for lc in lcs]),
            value=np.concatenate([lc.value for lc in lcs]),
            error=np.concatenate([lc.error for lc in lcs]),
            band=np.concatenate([lc.band for lc in lcs]),
            fov=np.concatenate([lc.epochs.fov for lc in lcs]),
            psi=np.concatenate([lc.epochs.psi if has_psi else np.full(lc.n, np.nan) for lc in lcs]),
            transit_id=np.concatenate([lc.transit_id for lc in lcs]),
            flag=np.concatenate([lc.flag for lc in lcs]),
        )
        f_ref = np.full((len(lcs), len(Band)), np.nan)
        for j, lc in enumerate(lcs):
            for b, v in lc.f_ref.items():
                f_ref[j, int(b)] = v
        return cls([lc.source_id for lc in lcs], start, count, cols, unit, system=system,
                   f_ref=f_ref, has_scan_angle=has_psi,
                   window=np.concatenate([lc.epochs.window for lc in lcs]) if has_window else None)

    # ------------------------------------------------------------ access
    def __len__(self) -> int:
        return self.source_id.size

    @property
    def n_rows(self) -> int:
        return self.time.size

    def rows(self, j: int) -> slice:
        """Row slice of star j in the column arrays."""
        s = int(self.start[j])
        return slice(s, s + int(self.count[j]))

    def __getitem__(self, j: int) -> LightCurve:
        if not -len(self) <= j < len(self):
            raise IndexError(j)
        j = j % len(self)
        r = self.rows(j)
        f_ref = {Band(b): v for b, v in enumerate(self.f_ref[j]) if np.isfinite(v)}
        epochs = Epochs(self.time[r], self.fov[r], self.psi[r] if self.has_scan_angle else None,
                        None if self.window is None else self.window[r])
        return LightCurve(int(self.source_id[j]), epochs, self.value[r], self.error[r],
                          self.band[r], self.unit, self.system, f_ref, self.transit_id[r],
                          self.flag[r])

    def __iter__(self) -> Iterator[LightCurve]:
        return (self[j] for j in range(len(self)))

    def by_id(self, source_id: int) -> LightCurve:
        return self[self._row_of_id[int(source_id)]]

    def index_of(self, source_id: int) -> int:
        return self._row_of_id[int(source_id)]

    # ------------------------------------------------------------ reordering
    def take(self, order: Sequence[int]) -> LightCurveSet:
        """A new set with stars in ``order`` (indices into this set); rows are moved with them."""
        order = np.asarray(order, dtype=np.int64)
        count = self.count[order]
        start = np.concatenate([[0], np.cumsum(count)[:-1]]) if order.size else count
        # vectorised gather: new row k of star i comes from old row start_old[i] + (k − start_new[i])
        rows = np.repeat(self.start[order] - start, count) + np.arange(int(count.sum()))
        return LightCurveSet(self.source_id[order], start, count,
                             {c: getattr(self, c)[rows] for c in COLUMNS}, self.unit,
                             system=self.system, f_ref=self.f_ref[order],
                             original_index=self.original_index[order],
                             has_scan_angle=self.has_scan_angle,
                             window=None if self.window is None else self.window[rows])

    def sorted_by_length(self) -> LightCurveSet:
        """Stars ordered by number of rows (stable), so batches are tight."""
        return self.take(np.argsort(self.count, kind="stable"))

    # ------------------------------------------------------------ units
    def to(self, unit) -> LightCurveSet:
        """A copy with every value converted to ``unit`` (reference fluxes as in ``LightCurve.to``)."""
        unit = Unit(unit)
        star = np.repeat(np.arange(len(self)), self.count)
        f_ref_rows = self.f_ref[star, self.band]
        flux, flux_err = to_flux(self.value, self.error, self.unit, self.band, self.system,
                                 f_ref_rows if self.unit is Unit.relative_flux else None)
        f_ref = self.f_ref.copy()
        if unit is Unit.relative_flux:
            for j in range(len(self)):
                r = self.rows(j)
                for b in np.unique(self.band[r]):
                    if not np.isfinite(f_ref[j, b]):
                        sel = self.band[r] == b
                        f_ref[j, b] = reference_flux(flux[r][sel], flux_err[r][sel])
            f_ref_rows = f_ref[star, self.band]
        value, error = from_flux(flux, flux_err, unit, self.band, self.system,
                                 f_ref_rows if unit is Unit.relative_flux else None)
        cols = {c: getattr(self, c) for c in COLUMNS}
        cols.update(value=value, error=error)
        return LightCurveSet(self.source_id, self.start, self.count, cols, unit,
                             system=self.system, f_ref=f_ref,
                             original_index=self.original_index,
                             has_scan_angle=self.has_scan_angle, window=self.window)

    # ------------------------------------------------------------ batches
    def batch(self, j0: int, j1: int, multiple: int = PAD_MULTIPLE) -> Batch:
        """Stars j0 … j1−1 as one padded :class:`Batch`."""
        count = self.count[j0:j1]
        B = count.size
        width = int(multiple * max(1, -(-int(count.max(initial=0)) // multiple)))
        r0 = int(self.start[j0]) if B else 0
        r1 = r0 + int(count.sum())
        local_start = self.start[j0:j1] - r0
        row = np.repeat(np.arange(B), count)
        col = np.arange(r1 - r0) - np.repeat(local_start, count)

        def pad(name, fill):
            out = np.full((B, width), fill, dtype=_DTYPES[name])
            out[row, col] = getattr(self, name)[r0:r1]
            return out

        mask = np.zeros((B, width), bool)
        mask[row, col] = True
        t = pad("time", 0.0)
        last = (np.where(count > 0, self.time[np.maximum(self.start[j0:j1] + count - 1, 0)], 0.0)
                if self.n_rows else np.zeros(B))
        t = np.where(mask, t, last[:, None])
        return Batch(index=np.arange(j0, j1), source_id=self.source_id[j0:j1].copy(),
                     n_valid=count.copy(), mask=mask, time=t, value=pad("value", 0.0),
                     error=pad("error", 1.0), band=pad("band", 0), fov=pad("fov", UNKNOWN_FOV),
                     transit_id=pad("transit_id", -1), flag=pad("flag", 0))

    def batches(self, batch_size: int, multiple: int = PAD_MULTIPLE, *,
                split_on_width: bool | None = None) -> Iterator[Batch]:
        """Consecutive stars in batches of at most ``batch_size``.

        With ``split_on_width``, a batch also ends where the padded width would change, so on a
        length-sorted set each batch wastes only the rounding to ``multiple``. By default it is on
        exactly when the set is sorted by length (see :meth:`sorted_by_length`); on an unsorted
        set it would cut batches into slivers.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if split_on_width is None:
            split_on_width = bool(np.all(np.diff(self.count) >= 0))
        width = multiple * np.maximum(1, -(-self.count // multiple))
        j0 = 0
        while j0 < len(self):
            j1 = min(j0 + batch_size, len(self))
            if split_on_width:
                change = np.flatnonzero(width[j0:j1] != width[j0])
                if change.size:
                    j1 = j0 + int(change[0])
            yield self.batch(j0, j1, multiple)
            j0 = j1


@dataclass(frozen=True)
class Batch:
    """Padded arrays of shape ``[B, W]`` for B stars; ``mask`` marks the real measurements."""

    index: np.ndarray        # position of each star in its LightCurveSet [B]
    source_id: np.ndarray    # [B]
    n_valid: np.ndarray      # real measurements per star [B]
    mask: np.ndarray         # [B, W] bool
    time: np.ndarray
    value: np.ndarray
    error: np.ndarray
    band: np.ndarray
    fov: np.ndarray
    transit_id: np.ndarray
    flag: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.mask.shape

    @property
    def padding_fraction(self) -> float:
        """Fraction of cells that are padding."""
        return 1.0 - self.mask.mean() if self.mask.size else 0.0

    def unpad(self, name: str) -> list[np.ndarray]:
        """Column ``name`` as one unpadded array per star."""
        arr = getattr(self, name)
        return [arr[j, : self.n_valid[j]] for j in range(self.mask.shape[0])]
