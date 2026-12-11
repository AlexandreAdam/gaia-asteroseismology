"""The light curve of one star: its epochs, the photometry measured at them, and its units.

A :class:`LightCurve` holds every measurement of one star in every band (design decision D4).
Row i is one measurement, identified by ``(source_id, transit_id[i], band[i])``, at time t_i, with
value v_i ± σ_i in a declared physical ``unit`` (decision D3). The three bands of one transit share
a transit id. ``in_band("G")`` selects one band; ``to(unit)`` converts every row to another unit
and back without loss.

Units and the reference flux
----------------------------
Values are stored in whatever unit they were given in (``Unit``: Gaia flux, Vega or AB magnitude,
Jy, relative flux). Conversions go through Gaia flux F (see ``unit_conversions``).
Relative flux y = F / F_ref,b − 1 needs one reference flux per band b. When converting to relative
flux without one, F_ref,b defaults to the error-weighted median flux of that band. The value is
kept on the light curve, so y can always be turned back into flux or magnitudes.

Flags
-----
``flag`` is a per-row bit mask (uint16; 0 = good). Rows are never deleted by quality cuts.
:meth:`without_flags` returns the rows where none of the given bits is set.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``source_id``       —           identity of the star
``epochs``          t_i         ``Epochs``: time, field of view, scan angle per row
``value``           v_i         measurement in ``unit``
``error``           σ_i         its 1σ uncertainty, same unit
``band``            b_i         band code per row: 0 = G, 1 = BP, 2 = RP
``transit_id``      —           Gaia transit id (or sequential per source if not provided)
``flag``            —           quality bit mask per row
``unit``            —           ``unit_conversions.Unit`` of ``value`` and ``error``
``system``          —           ``PhotometricSystem`` giving the zero points
``f_ref``           F_ref,b     reference flux per band [e⁻ s⁻¹]; needed for relative flux
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .epochs import Epochs
from .photometric_systems import GAIA_DR3, Band, PhotometricSystem
from .unit_conversions import Unit, from_flux, reference_flux, to_flux


def _read_only(a, dtype):
    out = np.array(a, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class LightCurve:
    """All measurements of one star, in every band, with their units. Immutable."""

    source_id: int
    epochs: Epochs
    value: np.ndarray
    error: np.ndarray
    band: np.ndarray
    unit: Unit
    system: PhotometricSystem = GAIA_DR3
    f_ref: Mapping[Band, float] = field(default_factory=dict)
    transit_id: np.ndarray | None = None
    flag: np.ndarray | None = None

    def __post_init__(self):
        sid = self.source_id
        if isinstance(sid, bool) or not isinstance(sid, (int, np.integer)):
            raise TypeError(f"source_id must be an integer, got {type(sid).__name__}")
        object.__setattr__(self, "source_id", int(sid))
        if not isinstance(self.epochs, Epochs):
            raise TypeError("epochs must be an Epochs instance")
        n = self.epochs.n
        object.__setattr__(self, "unit", Unit(self.unit))

        value = _read_only(self.value, np.float64)
        error = _read_only(self.error, np.float64)
        band = _read_only(self.band, np.uint8)
        for name, arr in (("value", value), ("error", error), ("band", band)):
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({n},) to match epochs")
        if np.any(band > max(Band)):
            raise ValueError("band codes must be 0 (G), 1 (BP) or 2 (RP)")
        if np.any(error[np.isfinite(error)] < 0):
            raise ValueError("errors must be non-negative")

        tid = (np.arange(n, dtype=np.int64) if self.transit_id is None
               else _read_only(self.transit_id, np.int64))
        flag = np.zeros(n, np.uint16) if self.flag is None else _read_only(self.flag, np.uint16)
        for name, arr in (("transit_id", tid), ("flag", flag)):
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({n},)")
        pairs = tid.astype(np.int64) * 4 + band
        if np.unique(pairs).size != n:
            raise ValueError("(transit_id, band) must be unique within a light curve")
        tid.flags.writeable = False
        flag.flags.writeable = False

        f_ref = {Band.parse(k): float(v) for k, v in self.f_ref.items()}
        if any(not (np.isfinite(v) and v > 0) for v in f_ref.values()):
            raise ValueError("reference fluxes must be positive and finite")
        if self.unit is Unit.relative_flux:
            missing = set(self.bands_present_in(band)) - set(f_ref)
            if missing:
                raise ValueError(f"relative_flux needs f_ref for bands {sorted(b.name for b in missing)}")

        for name, arr in (("value", value), ("error", error), ("band", band),
                          ("transit_id", tid), ("flag", flag)):
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "f_ref", MappingProxyType(f_ref))

    # ------------------------------------------------------------ construction
    @classmethod
    def from_arrays(cls, source_id, t, value, error, band=Band.G, unit=Unit.gaia_flux, *,
                    fov=None, psi=None, transit_id=None, flag=None, system=GAIA_DR3, f_ref=None, window=None):
        """Build from plain arrays; ``band`` may be one band for all rows. Rows are sorted by t."""
        t = np.asarray(t, dtype=float)
        n = t.size
        band = np.full(n, int(Band.parse(band)), np.uint8) if np.ndim(band) == 0 else np.asarray(band)
        order = np.argsort(t, kind="stable")

        def take(a):
            return None if a is None else np.asarray(a)[order]

        return cls(source_id, Epochs(t[order], take(fov), take(psi), take(window)), take(value), take(error),
                   take(band), unit, system, f_ref or {}, take(transit_id), take(flag))

    # ------------------------------------------------------------ queries
    @property
    def n(self) -> int:
        """Number of measurements (rows), all bands together."""
        return self.epochs.n

    @property
    def t(self) -> np.ndarray:
        return self.epochs.t

    @staticmethod
    def bands_present_in(band_codes) -> tuple[Band, ...]:
        return tuple(Band(int(b)) for b in np.unique(band_codes))

    @property
    def bands(self) -> tuple[Band, ...]:
        """Bands with at least one measurement."""
        return self.bands_present_in(self.band)

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------ selections
    def _rows(self, keep: np.ndarray) -> LightCurve:
        ep = self.epochs
        epochs = Epochs(ep.t[keep], ep.fov[keep], None if ep.psi is None else ep.psi[keep],
                        None if ep.window is None else ep.window[keep])
        return replace(self, epochs=epochs, value=self.value[keep], error=self.error[keep],
                       band=self.band[keep], transit_id=self.transit_id[keep],
                       flag=self.flag[keep], f_ref=dict(self.f_ref))

    def in_band(self, band) -> LightCurve:
        """The rows measured in one band (a new ``LightCurve``)."""
        return self._rows(self.band == Band.parse(band))

    def in_bands(self, bands) -> LightCurve:
        """The rows measured in any of ``bands`` (names or codes; a new ``LightCurve``)."""
        codes = [int(Band.parse(b)) for b in bands]
        return self._rows(np.isin(self.band, codes))

    def without_flags(self, bits: int = 0xFFFF) -> LightCurve:
        """The rows where none of ``bits`` is set in ``flag`` (default: any flag)."""
        return self._rows((self.flag & np.uint16(bits)) == 0)

    # ------------------------------------------------------------ units
    def _f_ref_per_row(self, f_ref: Mapping[Band, float]) -> np.ndarray:
        lookup = np.full(len(Band), np.nan)
        for b, v in f_ref.items():
            lookup[int(b)] = v
        return lookup[self.band]

    def flux(self) -> tuple[np.ndarray, np.ndarray]:
        """(F, σ_F) in Gaia flux [e⁻ s⁻¹], whatever the stored unit."""
        return to_flux(self.value, self.error, self.unit, self.band, self.system,
                       self._f_ref_per_row(self.f_ref) if self.unit is Unit.relative_flux else None)

    def to(self, unit, f_ref: Mapping | None = None) -> LightCurve:
        """A copy with ``value`` and ``error`` converted to ``unit``.

        For relative flux, ``f_ref`` gives the reference flux per band; by default the existing
        one is kept, or the error-weighted median flux of each band is used.
        """
        unit = Unit(unit)
        flux, flux_error = self.flux()
        refs = dict(self.f_ref)
        if f_ref is not None:
            refs.update({Band.parse(k): float(v) for k, v in f_ref.items()})
        if unit is Unit.relative_flux:
            for b in self.bands:
                if b not in refs:
                    rows = self.band == b
                    refs[b] = reference_flux(flux[rows], flux_error[rows])
        value, error = from_flux(flux, flux_error, unit, self.band, self.system,
                                 self._f_ref_per_row(refs) if unit is Unit.relative_flux else None)
        return replace(self, value=value, error=error, unit=unit, f_ref=refs)
