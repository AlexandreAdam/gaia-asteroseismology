"""Observation epochs of one star, and the protocol every sampler follows.

A *sampler* turns a star (its sky position) into the times at which Gaia observes it. The Gaia nominal
scanning law, the ESA commanded law, or a collaborator's own simulation are all samplers. Each
returns an :class:`Epochs`, which is what simulators and likelihoods consume.

Epochs
------
For one star, the epochs are the ordered field-of-view (FoV) transit times

    t₁ ≤ t₂ ≤ … ≤ t_n,

each with the FoV that observed it (preceding = 1, following = 2) and, optionally, the scan
position angle ψ_i of the scan direction at the source. ψ is needed for scan-angle systematics,
which scale as cos 2ψ and sin 2ψ. The baseline is T = t_n − t₁. Real DR4 epochs may also carry the
AF window field w_i, whose fainter class (bit 4) reads ~1–2 ppt fainter near G 13 (``object_nuisance``).

Randomness
----------
Real sampling loses transits at random (dead time, flagged data). A sampler therefore takes a
NumPy ``Generator`` as an argument and owns none (design decision D2). The same generator object
passed in the same order gives the same epochs.

Symbols
-------
============  ========  =====================================================
code          math      meaning
============  ========  =====================================================
``t``         t_i       transit time [TCB days since 2010.0]
``fov``       —         field of view of each transit: 1 or 2, −1 if unknown
``psi``       ψ_i       scan position angle [rad], east of ecliptic north
``window``    w_i       the AF window field (DR4 ``transit_acq_flags`` bits 4–6), −1 if unknown; optional
``n``         n         number of epochs
``T``         T         baseline t_n − t₁ [d]
``position``  û         a ``Source``, or the ecliptic unit vector of the star
``rng``       —         ``numpy.random.Generator``
============  ========  =====================================================

Reference: the model and the code (notes/model), Chapter B1, "When Gaia observes a star".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

UNKNOWN_FOV = -1


def _read_only(a, dtype):
    out = np.array(a, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class Epochs:
    """Observation times of one star, with the FoV and (optionally) scan angle of each.

    Arrays are copied and made read-only on construction, so an ``Epochs`` never changes.
    """

    t: np.ndarray
    fov: np.ndarray | None = None
    psi: np.ndarray | None = None
    window: np.ndarray | None = None

    def __post_init__(self):
        t = _read_only(self.t, np.float64)
        if t.ndim != 1:
            raise ValueError(f"t must be 1-D, got shape {t.shape}")
        if not np.all(np.isfinite(t)):
            raise ValueError("t contains non-finite values")
        if np.any(np.diff(t) < 0):
            raise ValueError("t must be sorted in increasing order")
        object.__setattr__(self, "t", t)
        fov = (np.full(t.size, UNKNOWN_FOV, np.int8) if self.fov is None
               else _read_only(self.fov, np.int8))
        if fov.shape != t.shape:
            raise ValueError(f"fov has shape {fov.shape}, expected {t.shape}")
        if not np.all(np.isin(fov, (1, 2, UNKNOWN_FOV))):
            raise ValueError("fov values must be 1, 2 or -1 (unknown)")
        object.__setattr__(self, "fov", fov)
        if self.psi is not None:
            psi = _read_only(self.psi, np.float64)
            if psi.shape != t.shape:
                raise ValueError(f"psi has shape {psi.shape}, expected {t.shape}")
            object.__setattr__(self, "psi", psi)
        if self.window is not None:
            window = _read_only(self.window, np.int8)
            if window.shape != t.shape:
                raise ValueError(f"window has shape {window.shape}, expected {t.shape}")
            object.__setattr__(self, "window", window)

    @property
    def n(self) -> int:
        """Number of epochs."""
        return self.t.size

    @property
    def T(self) -> float:
        """Baseline t_n − t₁ [d]; 0 for fewer than two epochs."""
        return float(self.t[-1] - self.t[0]) if self.n > 1 else 0.0

    def __len__(self) -> int:
        return self.n

    @property
    def has_scan_angle(self) -> bool:
        return self.psi is not None


@runtime_checkable
class Sampler(Protocol):
    """Anything that gives the epochs at which a star is observed.

    ``position`` is a :class:`~gaia_asteroseismology.observations.source.Source` or the star's ecliptic unit
    vector û (``source.position_unit_vector`` accepts both). ``rng`` drives every random
    choice, e.g. lost transits. ``scan_angle=True`` asks for ψ as well, which costs extra time.
    """

    def epochs(self, position, rng: np.random.Generator, *,
               scan_angle: bool = False) -> Epochs: ...
