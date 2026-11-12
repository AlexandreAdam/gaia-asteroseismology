"""Row outliers: measurements that are wrong but look usable (design M4, D4).

Outliers are part of the test: they are never flagged, never dropped by the clean-up, and every
one is recorded so the truth file can list it. They act on rows in relative flux y = F/F_ref − 1,
after the signal, systematics and noise.

Per-row outliers (:class:`RowOutliers`)
    Each row (or each transit, all its bands together) is an outlier with probability ε. Its type
    is drawn with weights w:

    ============  ================================================================================
    type          new value
    ============  ================================================================================
    ``spike``     y + s · |t₃| · σ_rep, positive with probability p₊ (contamination adds light);
                  t₃ a Student-t draw with 3 degrees of freedom, so spikes are heavy-tailed
    ``scaled``    (1 + y) k − 1, with k ~ U(k_lo, k_hi): a wrong calibration of one transit
    ``foreign``   10^(−0.4 Δm) − 1, Δm ~ N(0, σ_Δm²): the flux of another source (e.g. a
                  detection from the other field of view assigned to this star)
    ============  ================================================================================

Clustered outliers (:class:`EpochClusters`, population level)
    A few bad epochs [t_c − w, t_c + w] shared by all stars, each with a shift δ_c per band: a row
    inside a window is shifted by δ_c with probability h. The same windows hit every star, like
    the shared drift S3, but too briefly to be a drift.

Heavy-tailed noise is part of the error model (``systematics.ErrorModel``, degrees of freedom ν).

Symbols
-------
==================  ==========  ===================================================================
code                math        meaning
==================  ==========  ===================================================================
``rate``            ε           outlier probability per row (or per transit)
``weights``         w           probabilities of spike, scaled, foreign
``spike_scale``     s           spike size in units of the reported error
``positive``        p₊          probability that a spike adds flux
``scale_range``     k_lo, k_hi  range of the factor of a scaled outlier
``foreign_mag_rms`` σ_Δm        magnitude scatter of a foreign source [mag]
``centers``         t_c         centres of bad epochs [d]
``half_width``      w           half width of a bad epoch [d]
``shifts``          δ_c         shift per bad epoch and band [relative flux]
``hit_probability`` h           probability that a row inside a bad epoch is shifted
==================  ==========  ===================================================================

Reference: the model and the code (notes/model), Chapter B3, "What the simulator draws".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TYPES = ("spike", "scaled", "foreign", "cluster")
"""Outlier types, as written in ``outlier_type`` of ``/truth_rows``."""


@dataclass(frozen=True)
class Outliers:
    """Where outliers were put in one star's rows and what they did."""

    rows: np.ndarray        # indices into the star's rows, ascending
    types: np.ndarray       # outlier type of each (object array of str)
    delta: np.ndarray       # change of every row's value (0 where not an outlier)

    @staticmethod
    def none(n: int) -> Outliers:
        return Outliers(np.zeros(0, np.int64), np.zeros(0, object), np.zeros(n))

    def merge(self, other: Outliers) -> Outliers:
        """Both sets; a row hit twice keeps the later type, its deltas add."""
        types = dict(zip(self.rows.tolist(), self.types.tolist(), strict=True))
        types.update(zip(other.rows.tolist(), other.types.tolist(), strict=True))
        rows = np.array(sorted(types), np.int64)
        return Outliers(rows, np.array([types[r] for r in rows.tolist()], object),
                        self.delta + other.delta)


@dataclass(frozen=True)
class RowOutliers:
    """Per-row (or per-transit) outliers: spikes, scaled values, foreign sources."""

    rate: float
    weights: tuple = (0.6, 0.2, 0.2)          # spike, scaled, foreign
    spike_scale: float = 10.0
    positive: float = 0.8
    scale_range: tuple = (0.7, 1.3)
    foreign_mag_rms: float = 2.0
    per_transit: bool = False

    def __post_init__(self):
        w = np.asarray(self.weights, float)
        if not 0.0 <= self.rate <= 1.0 or w.shape != (3,) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("need 0 ≤ rate ≤ 1 and three non-negative weights")
        object.__setattr__(self, "weights", tuple(w / w.sum()))

    def apply(self, rows: dict, rng) -> Outliers:
        """Choose outlier rows of one star and compute their change (module docstring)."""
        value = np.asarray(rows["value"], float)
        n = value.size
        if self.per_transit:
            transit = np.asarray(rows["transit_id"])
            ids = np.unique(transit)
            hit_ids = ids[rng.random(ids.size) < self.rate]
            kind_of = dict(zip(hit_ids.tolist(), rng.choice(3, hit_ids.size, p=self.weights).tolist(),
                               strict=True))
            idx = np.flatnonzero(np.isin(transit, hit_ids))
            kind = np.array([kind_of[i] for i in transit[idx].tolist()], np.int64)
        else:
            idx = np.flatnonzero(rng.random(n) < self.rate)
            kind = rng.choice(3, idx.size, p=self.weights)
        delta = np.zeros(n)
        y = value[idx]
        sign = np.where(rng.random(idx.size) < self.positive, 1.0, -1.0)
        spike = sign * np.abs(rng.standard_t(3, idx.size)) * self.spike_scale * \
            np.asarray(rows["error"], float)[idx]
        scaled = (1.0 + y) * rng.uniform(*self.scale_range, idx.size) - 1.0 - y
        foreign = 10 ** (-0.4 * rng.normal(0.0, self.foreign_mag_rms, idx.size)) - 1.0 - y
        delta[idx] = np.choose(kind, [spike, scaled, foreign])
        return Outliers(idx, np.array(TYPES, object)[kind], delta)

    def truth(self) -> dict:
        return {"outlier_rate": self.rate}


@dataclass(frozen=True)
class EpochClusters:
    """Bad epochs shared by all stars (population level)."""

    centers: np.ndarray
    half_width: float
    shifts: np.ndarray               # (n_clusters, 3)
    hit_probability: float = 1.0

    def __post_init__(self):
        c = np.atleast_1d(np.array(self.centers, float))
        s = np.atleast_2d(np.array(self.shifts, float))
        if s.shape != (c.size, 3) or self.half_width <= 0 or not 0 <= self.hit_probability <= 1:
            raise ValueError("need shifts (n_clusters, 3), half_width > 0, 0 ≤ hit_probability ≤ 1")
        object.__setattr__(self, "centers", c)
        object.__setattr__(self, "shifts", s)

    @classmethod
    def draw(cls, rng, n_clusters: int, t_start: float, t_end: float, half_width: float = 0.5,
             shift_rms: float = 0.05, hit_probability: float = 1.0,
             band_ratio=(1.0, 1.0, 1.0)) -> EpochClusters:
        centers = np.sort(rng.uniform(t_start, t_end, n_clusters))
        shifts = rng.normal(0.0, shift_rms, (n_clusters, 1)) * np.asarray(band_ratio)[None, :]
        return cls(centers, half_width, shifts, hit_probability)

    def apply(self, rows: dict, rng) -> Outliers:
        t = np.asarray(rows["time"], float)
        band = np.asarray(rows["band"], np.int64)
        delta = np.zeros(t.size)
        hit = np.zeros(t.size, bool)
        for c, shift in zip(self.centers, self.shifts, strict=True):
            inside = np.abs(t - c) <= self.half_width
            inside &= rng.random(t.size) < self.hit_probability
            delta[inside] += shift[band[inside]]
            hit |= inside
        idx = np.flatnonzero(hit)
        return Outliers(idx, np.full(idx.size, "cluster", object), delta)
