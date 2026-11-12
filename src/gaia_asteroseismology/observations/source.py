"""One star: identity, position, photometry and astrophysical properties.

A :class:`Source` is the star-level record that travels with its light curve through every data
tier (design decisions D4, D5). It maps one-to-one onto a row of the ``/sources`` table of the
HDF5 files. Samplers read its position; priors read its luminosity and temperature.

Only ``source_id``, ``ra`` and ``dec`` are required. Everything else defaults to NaN, meaning
"not measured". Fields a file provides that the code does not use go into ``extra``; any field
the code relies on must be promoted to a real attribute.

Position
--------
The sampler needs the star's direction as an ecliptic unit vector û, computed from ICRS (α, δ)
by ``coordinates.radec_to_ecliptic_unit_vector`` (a rotation by the obliquity of the ecliptic).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``source_id``       —           identity (Gaia DR4 ``source_id`` or the provider's own id)
``ra``, ``dec``     α, δ        ICRS right ascension and declination [deg]
``G``               G           mean G magnitude [mag, Gaia Vega system]
``bp_rp``           G_BP−G_RP   colour [mag]
``parallax``        ϖ           parallax [mas], with ``parallax_error`` σ_ϖ
``L``               L           luminosity [L☉], with ``L_error``
``Teff``            T_eff       effective temperature [K], with ``Teff_error``
``extra``           —           other provider columns, read-only mapping
``u``               û           ecliptic unit vector of the position
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from ..coordinates import ecliptic_to_radec, radec_to_ecliptic_unit_vector

NAN = float("nan")


@dataclass(frozen=True)
class Source:
    """One star. Required: ``source_id``, ``ra``, ``dec``; every other field may be NaN."""

    source_id: int
    ra: float
    dec: float
    G: float = NAN
    bp_rp: float = NAN
    parallax: float = NAN
    parallax_error: float = NAN
    L: float = NAN
    L_error: float = NAN
    Teff: float = NAN
    Teff_error: float = NAN
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        sid = self.source_id
        if isinstance(sid, bool) or not isinstance(sid, (int, np.integer)):
            raise TypeError(f"source_id must be an integer, got {type(sid).__name__}")
        object.__setattr__(self, "source_id", int(sid))
        for name in _FLOAT_FIELDS:
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (math.isfinite(self.ra) and math.isfinite(self.dec)):
            raise ValueError("ra and dec are required and must be finite")
        if not 0.0 <= self.ra < 360.0:
            raise ValueError(f"ra must be in [0, 360) deg, got {self.ra}")
        if not -90.0 <= self.dec <= 90.0:
            raise ValueError(f"dec must be in [-90, 90] deg, got {self.dec}")
        for name in ("parallax_error", "L", "L_error", "Teff", "Teff_error"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative or NaN, got {getattr(self, name)}")
        clash = set(self.extra) & set(_ALL_FIELDS)
        if clash:
            raise ValueError(f"extra repeats real fields: {sorted(clash)}")
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    # ------------------------------------------------------------ queries
    def has(self, name: str) -> bool:
        """True if field ``name`` is measured (not NaN)."""
        return not math.isnan(getattr(self, name))

    @property
    def u(self) -> np.ndarray:
        """Ecliptic unit vector û of the position."""
        return radec_to_ecliptic_unit_vector(self.ra, self.dec)

    # ------------------------------------------------------------ records
    def to_record(self) -> dict[str, Any]:
        """Flat dict of every field, ``extra`` merged in (one row of ``/sources``)."""
        rec = {name: getattr(self, name) for name in _ALL_FIELDS}
        rec.update(self.extra)
        return rec

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> Source:
        """Inverse of :meth:`to_record`: known names become fields, the rest go to ``extra``."""
        known = {k: v for k, v in rec.items() if k in _ALL_FIELDS}
        extra = {k: v for k, v in rec.items() if k not in _ALL_FIELDS}
        return cls(**known, extra=extra)

    @classmethod
    def from_ecliptic(cls, source_id: int, lam: float, beta: float, **kw) -> Source:
        """A source at ecliptic longitude ``lam`` and latitude ``beta`` [deg] (for simulations)."""
        ra, dec = ecliptic_to_radec(lam, beta)
        return cls(source_id, ra, dec, **kw)


_ALL_FIELDS = tuple(f.name for f in fields(Source) if f.name != "extra")
_FLOAT_FIELDS = tuple(n for n in _ALL_FIELDS if n != "source_id")


# ---------------------------------------------------------------- coordinate helpers
def position_unit_vector(position) -> np.ndarray:
    """û from a ``Source`` or from an ecliptic unit vector (returned unchanged)."""
    if isinstance(position, Source):
        return position.u
    u = np.asarray(position, dtype=float)
    if u.shape != (3,):
        raise TypeError("position must be a Source or an ecliptic unit vector of shape (3,)")
    return u
