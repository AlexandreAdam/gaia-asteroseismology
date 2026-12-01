"""A library of Gaia DR4 epochs at fixed sky positions, split into train, validation and test (M10.3; lab notebook A18).

Computing a star's DR4 epochs from the scanning law is two thirds of the cost of simulating it (study of the
generator, 2026-11-14), and depends only on its position. The training stream of the amortized pipeline therefore
draws positions from a library computed once: for M positions, the transit times t, the field of view and the scan
angle ψ of every transit of the nominal scanning law outside the DR3 photometry gaps (``gaia_dr4.GaiaDR4Sampler``
with no transit loss). The random loss of transits is applied at each draw instead,

    keep transit k  with probability  1 − ℓ,        ℓ = ``DEFAULT_TRANSIT_LOSS``,

so two draws at one position differ as two stars there would.

**Splits: one contiguous region each.** The scanning law varies smoothly over the sky, so a held-out position with
training positions next to it would share their sampling almost exactly. Each held-out set is therefore one contiguous
region: a lune, the wedge of ecliptic longitude

    λ_v ≤ λ < λ_v + w   (validation),        λ_t ≤ λ < λ_t + w   (test),   λ_t = λ_v + 180°,

from pole to pole, so that it spans every ecliptic latitude (which mostly sets Gaia's sampling regime: the number of
transits and their spacing), and the two lunes face each other across the sky without touching. Their position λ_v is
drawn from ``split_seed``; with w = 36°, each holds 10 % of the sky and training the other 80 %. Positions within g
degrees of longitude of a lune's edge (the guard, ``guard``; 0 by default) are used by no split (code −1), so that no
training position borders a held-out one. Positions are uniform in λ and in sin β. A held-out star never comes from
where training draws (the held-out convention of A18).

When DR4 is released, the library can hold the real epochs of real sources instead, and the networks then train on
the actual sampling patterns.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``lon``, ``lat``    λ, β        ecliptic longitude and latitude of a position [deg]
``split``           —           0 train, 1 validation, 2 test (``SPLITS``)
``width``           w           longitude width of each held-out lune [deg]
``lon_validation``  λ_v         western edge of the validation lune [deg]; the test lune's is λ_v + 180°
``guard``           g           longitude margin at each lune's edge left unused [deg]
``start``, ``count``  —         the position's rows in ``t``, ``fov``, ``psi``
``t``               t           transit times [TCB d since 2010.0]
``fov``             —           field of view of each transit (1 or 2)
``psi``             ψ           scan angle of each transit [rad]
``transit_loss``    ℓ           probability that a transit is lost, applied at each draw
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data"; the lab notebook (notes/lab_notebook),
Chapter A19 (the held-out convention) and Chapter A1 (Gaia's sampling).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ..coordinates import ecliptic_to_unit_vector
from ..observations.epochs import Epochs
from .gaia_dr4 import DEFAULT_TRANSIT_LOSS, GaiaDR4Sampler

SPLITS = {"train": 0, "validation": 1, "test": 2}
UNUSED = -1
WIDTH = 36.0


def lune_edges(split_seed: int) -> dict:
    """Western edges of the validation and test lunes [deg] (module docstring)."""
    lon_v = float(np.random.default_rng([split_seed, 7]).uniform(0.0, 360.0))
    return {"validation": lon_v, "test": (lon_v + 180.0) % 360.0}


def in_lune(lon, edge: float, width: float, margin: float = 0.0) -> np.ndarray:
    """Whether longitude ``lon`` lies in the lune [edge − margin, edge + width + margin) (circularly)."""
    return (np.asarray(lon) - (edge - margin)) % 360.0 < width + 2 * margin


def sky_split(lon, split_seed: int, width: float = WIDTH, guard: float = 0.0) -> np.ndarray:
    """The split of each position (module docstring): validation or test inside their lune, unused in the guard
    around a lune, train elsewhere."""
    if not (0 < width and 2 * (width + 2 * guard) < 360):
        raise ValueError("the two lunes and their guards must fit on the sky without overlapping")
    edges = lune_edges(split_seed)
    split = np.full(np.shape(lon), SPLITS["train"], np.int8)
    for edge in edges.values():
        split[in_lune(lon, edge, width, guard)] = UNUSED
    for name, edge in edges.items():
        split[in_lune(lon, edge, width)] = SPLITS[name]
    return split


@dataclass(frozen=True)
class EpochLibrary:
    """Positions, their split, and the DR4 transits of each (module docstring)."""

    lon: np.ndarray
    lat: np.ndarray
    split: np.ndarray
    start: np.ndarray
    count: np.ndarray
    t: np.ndarray
    fov: np.ndarray
    psi: np.ndarray
    transit_loss: float = DEFAULT_TRANSIT_LOSS
    split_seed: int = 0
    width: float = WIDTH
    guard: float = 0.0

    def __len__(self) -> int:
        return int(self.lon.size)

    def positions(self, split: str) -> np.ndarray:
        """Indices of the positions of one split; ``"all"``: every split's (the whole sky outside the guard bands, as
        a survey of real stars draws them: the rehearsal v1)."""
        if split == "all":
            return np.flatnonzero(self.split >= 0)
        return np.flatnonzero(self.split == SPLITS[split])

    def sample(self, n: int, split: str, rng) -> np.ndarray:
        """n positions of one split, uniformly with replacement; or of a fixed mix of splits, ``"train:0.9,test:0.1"``:
        exactly round(share × n) from each (the last taking the remainder), uniformly within each, the whole shuffled
        (the rehearsal v1: a held-out sky of a known size, not left to the draws)."""
        if ":" in split:
            parts = [(name.strip(), float(share)) for name, share in (item.split(":") for item in split.split(","))]
            total = sum(share for _, share in parts)
            if not np.isclose(total, 1.0):
                raise ValueError(f"split mix {split!r}: the shares sum to {total}, not 1")
            counts = [int(round(share * n)) for _, share in parts[:-1]]
            counts.append(n - sum(counts))
            out = np.concatenate([self.sample(c, name, rng) for (name, _), c in zip(parts, counts, strict=True)])
            return out[rng.permutation(out.size)]
        pool = self.positions(split)
        if pool.size == 0:
            raise ValueError(f"the library has no {split} positions")
        return pool[rng.integers(0, pool.size, n)]

    def epochs(self, index: int, rng) -> Epochs:
        """The epochs of one draw at position ``index``: its transits, each lost with probability ℓ."""
        s = slice(int(self.start[index]), int(self.start[index] + self.count[index]))
        keep = rng.random(int(self.count[index])) >= self.transit_loss
        return Epochs(self.t[s][keep], self.fov[s][keep], self.psi[s][keep])


def build_epoch_library(n_positions: int, rng, split_seed: int = 0, width: float = WIDTH,
                        guard: float = 0.0) -> EpochLibrary:
    """Compute the library: n positions uniform on the sky, split by two contiguous lunes (module docstring), their
    transits with no loss."""
    lon = rng.uniform(0.0, 360.0, n_positions)
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_positions)))
    split = sky_split(lon, split_seed, width, guard)
    sampler = GaiaDR4Sampler(transit_loss=0.0)
    ts, fovs, psis, count = [], [], [], np.zeros(n_positions, np.int64)
    for j in range(n_positions):
        e = sampler.epochs(ecliptic_to_unit_vector(lon[j], lat[j]), rng, scan_angle=True)
        ts.append(e.t)
        fovs.append(e.fov)
        psis.append(e.psi)
        count[j] = e.t.size
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    return EpochLibrary(lon, lat, split.astype(np.int8), start, count, np.concatenate(ts),
                        np.concatenate(fovs).astype(np.int8), np.concatenate(psis), split_seed=split_seed,
                        width=width, guard=guard)


def write_epoch_library(path, library: EpochLibrary, **attrs) -> Path:
    """Write the library to one HDF5 file (atomically); ``attrs`` go into its header."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(tmp, "w") as h5:
        for k in ("lon", "lat", "split", "start", "count", "t", "fov", "psi"):
            h5.create_dataset(k, data=getattr(library, k))
        h5.attrs.update(file_kind="epoch_library", transit_loss=library.transit_loss, splits=json.dumps(SPLITS),
                        split_seed=library.split_seed, width=library.width, guard=library.guard, **attrs)
    tmp.replace(path)
    return path


def read_epoch_library(path) -> EpochLibrary:
    with h5py.File(path, "r") as h5:
        if h5.attrs.get("file_kind") != "epoch_library":
            raise ValueError(f"{path} is not an epoch library")
        arrays = {k: h5[k][()] for k in ("lon", "lat", "split", "start", "count", "t", "fov", "psi")}
        tiling = {"split_seed": int(h5.attrs["split_seed"]), "width": float(h5.attrs["width"]),
                  "guard": float(h5.attrs["guard"])}
        loss = float(h5.attrs["transit_loss"])
    return EpochLibrary(**arrays, transit_loss=loss, **tiling)
