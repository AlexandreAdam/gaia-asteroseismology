"""Gaia photometric bands and the zero points that tie Gaia fluxes to magnitudes.

Gaia measures a flux F in each band as a photo-electron rate [e⁻ s⁻¹]. A magnitude in a given
system follows from the band's zero point ZP:

    m = −2.5 log₁₀ F + ZP.

Each data release defines its own passbands and zero points (the internal "average instrument"
changes between processing cycles), so zero points belong to a :class:`PhotometricSystem` named
after the release, never to the code. DR4 will add a new system without changing any code.

Two magnitude systems are supported:

* **Vega** (VEGAMAG), the system of the magnitudes in the Gaia archive;
* **AB**, where m_AB = −2.5 log₁₀ f_ν − 48.60 (f_ν in erg s⁻¹ cm⁻² Hz⁻¹; Oke & Gunn 1983), so it
  links to physical flux densities.

Band codes 0, 1, 2 for G, BP, RP are what the HDF5 files store (design decision D6).

Symbols
-------
=====================  ===========  =======================================================
code                   math         meaning
=====================  ===========  =======================================================
``Band.G/BP/RP``       G, BP, RP    Gaia bands; stored as integer codes 0, 1, 2
``zero_point_vega``    ZP_Vega      magnitude of a 1 e⁻ s⁻¹ source, Vega system [mag]
``zero_point_ab``      ZP_AB        same, AB system [mag]
``*_error``            σ_ZP         uncertainty of the zero point [mag]
``pivot_wavelength``   λ_p          pivot wavelength of the passband [nm]
=====================  ===========  =======================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files".
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Mapping

import numpy as np


class Band(IntEnum):
    """Gaia photometric bands, with the integer codes used in files."""

    G = 0
    BP = 1
    RP = 2

    @classmethod
    def parse(cls, value) -> Band:
        """Band from a ``Band``, an integer code, or a name ('G', 'BP', 'RP', any case)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls[value.strip().upper()]
            except KeyError:
                raise ValueError(f"unknown band name {value!r}; expected G, BP or RP") from None
        return cls(int(value))


@dataclass(frozen=True)
class PhotometricSystem:
    """Zero points (and their errors) of one data release, per band."""

    name: str
    zero_point_vega: Mapping[Band, float]
    zero_point_vega_error: Mapping[Band, float]
    zero_point_ab: Mapping[Band, float]
    zero_point_ab_error: Mapping[Band, float]
    pivot_wavelength: Mapping[Band, float]
    reference: str

    def __post_init__(self):
        for attr in ("zero_point_vega", "zero_point_vega_error", "zero_point_ab",
                     "zero_point_ab_error", "pivot_wavelength"):
            table = {Band.parse(k): float(v) for k, v in getattr(self, attr).items()}
            if set(table) != set(Band):
                raise ValueError(f"{attr} must give a value for every band {list(Band.__members__)}")
            object.__setattr__(self, attr, MappingProxyType(table))

    def zero_point(self, band, magnitude_system: str = "vega"):
        """ZP for one band or an array of band codes; ``magnitude_system`` is 'vega' or 'ab'. A system whose zero
        points are not yet known (NaN, ``GAIA_DR4`` until published) raises rather than return a wrong number."""
        table = {"vega": self.zero_point_vega, "ab": self.zero_point_ab}.get(magnitude_system)
        if table is None:
            raise ValueError(f"magnitude_system must be 'vega' or 'ab', got {magnitude_system!r}")
        if any(np.isnan(v) for v in table.values()):
            raise ValueError(f"{self.name}'s {magnitude_system} zero points are not filled in yet "
                             f"(design/dr4_assumptions.md B2): fill them from the release's documentation")
        if np.ndim(band) == 0:
            return table[Band.parse(band.item() if isinstance(band, np.ndarray) else band)]
        lookup = np.array([table[b] for b in Band])
        return lookup[np.asarray(band, dtype=int)]


GAIA_DR3 = PhotometricSystem(
    name="Gaia DR3",
    zero_point_vega={Band.G: 25.6874, Band.BP: 25.3385, Band.RP: 24.7479},
    zero_point_vega_error={Band.G: 0.0028, Band.BP: 0.0028, Band.RP: 0.0028},
    zero_point_ab={Band.G: 25.8010, Band.BP: 25.3540, Band.RP: 25.1040},
    zero_point_ab_error={Band.G: 0.0028, Band.BP: 0.0023, Band.RP: 0.0016},
    pivot_wavelength={Band.G: 621.79, Band.BP: 510.97, Band.RP: 776.91},
    reference="Gaia DR3 documentation §5.4.1, Table 5.4 (Riello et al. 2021, A&A 649, A3); "
              "verified 2026-11-07",
)
"""The Gaia (E)DR3 photometric system. Also used for DR3 epoch photometry."""

_UNKNOWN = {Band.G: float("nan"), Band.BP: float("nan"), Band.RP: float("nan")}
GAIA_DR4 = PhotometricSystem(
    name="Gaia DR4",
    zero_point_vega=_UNKNOWN, zero_point_vega_error=_UNKNOWN, zero_point_ab=_UNKNOWN, zero_point_ab_error=_UNKNOWN,
    pivot_wavelength=_UNKNOWN,
    reference="not yet published (DR4, 2026-12-02): to fill in from DR4's documentation; until then every "
              "conversion through it raises (design/dr4_assumptions.md B2)",
)
"""The Gaia DR4 photometric system: its zero points unknown until the release, so that fluxes pass and any conversion
to magnitudes or janskys raises."""
