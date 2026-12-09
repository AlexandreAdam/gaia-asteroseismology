"""The excess beyond the reported errors by when an epoch was taken: is the slow growth with lag a property of all
epochs, or of some periods of the mission?

**Against a reference period.** For each star, the reference level μ is the weighted mean of its usable epochs in a
reference period (by default after the 2016-08-22 decontamination), and every usable epoch i gets

    e_i = (y_i − μ)² − σ_i² ∓ σ_μ²,        σ_μ² = 1 / Σ_ref σ⁻²,

(−σ_μ² outside the reference period; +σ_μ² inside it, whose epochs are in their own μ), in ppt², clipped to [−16, 200] ppt² (the giants' excess estimator's clip). ⟨e⟩ by time bin is the epochs' variance
beyond their errors about the quiet years' level: flat in time for a stationary noise without memory beyond the
period, larger where the epochs carry offsets the reference does not share.

**Pairs by period at matched lags.** For every pair i < j of a star's usable epochs, as in ``slow_excess``,

    e_ij = (y_i − y_j)² − σ_i² − σ_j²,        w_ij = (σ_i² + σ_j² + v₀)⁻²,

summed by the periods of its earlier and later epoch and by lag. Two pairs at the same lag differ only by when their
epochs were taken: a stationary noise gives them the same ⟨e⟩ whatever their periods; epochs of one period carrying
offsets (or a larger noise) raise the pairs that include them.

Periods are given by edges in days (TCB since 2010.0); epochs within ``settle`` days after an edge belong to none.
Usable epochs: mask set, finite, σ at most ``good`` times the star's median σ.

Symbols
-------
==================  ==========  ==================================================================================
code                math        meaning
==================  ==========  ==================================================================================
``e``               e_i, e_ij   an epoch's (a pair's) excess beyond the reported errors [ppt²]
``mu``              μ           the star's weighted mean in the reference period [relative flux]
``w``               w_ij        a pair's weight
``floor``           v₀          a variance floor, 1 ppt²
``edges``           —           the periods' edges [d]
``settle``          —           days dropped after each edge
``good``            —           an epoch is usable when σ ≤ good × the star's median σ
==================  ==========  ==================================================================================

Reference: the DR4 book (notes/dr4_book), "The drift lives in the early epochs"; PLAN T1.30.
"""
from __future__ import annotations

import numpy as np

DECONTAMINATION_EDGES = (1726.0, 1979.0, 2425.0)   # 2014-09-23, 2015-06-03, 2016-08-22 (TCB days since 2010.0)
CLIP = (-16.0, 200.0)                               # ppt²
FLOOR = 1e-6                                        # 1 ppt², in relative flux²


def usable(y, sigma, mask, good: float = 1.5) -> np.ndarray:
    """A star's usable epochs: mask set, finite, σ ≤ good × its median σ."""
    ok = np.asarray(mask, bool) & np.isfinite(y) & np.isfinite(sigma) & (np.asarray(sigma) > 0)
    if ok.any():
        ok &= np.asarray(sigma) <= good * np.median(np.asarray(sigma)[ok])
    return ok


def period_of(t, edges=DECONTAMINATION_EDGES, settle: float = 3.0) -> np.ndarray:
    """Each time's period index (0 before the first edge, len(edges) after the last); −1 within ``settle`` days after
    an edge."""
    t = np.asarray(t, float)
    p = np.searchsorted(np.asarray(edges, float), t, side="right")
    for e in edges:
        p[(t >= e) & (t < e + settle)] = -1
    return p


def epoch_profile(T, Y, S, M, time_edges, ref_period: int | None = None, edges=DECONTAMINATION_EDGES,
                  settle: float = 3.0, good: float = 1.5, min_ref: int = 10) -> dict:
    """⟨e_i⟩ by time bin, over stars (rows of T, Y, S, M): ``sum`` and ``n`` per bin, ``stars`` used. The reference
    period is the last by default."""
    ref_period = len(edges) if ref_period is None else ref_period
    nb = len(time_edges) - 1
    out = {"sum": np.zeros(nb), "n": np.zeros(nb), "stars": 0}
    for t, y, s, m in zip(T, Y, S, M, strict=True):
        ok = usable(y, s, m, good)
        t, y, s = t[ok], y[ok], s[ok]
        ref = period_of(t, edges, settle) == ref_period
        if ref.sum() < min_ref:
            continue
        w = 1 / s[ref] ** 2
        mu, s2 = np.sum(w * y[ref]) / w.sum(), 1 / w.sum()
        e = np.clip(1e6 * ((y - mu) ** 2 - s ** 2 + np.where(ref, s2, -s2)), *CLIP)
        k = np.digitize(t, time_edges) - 1
        inside = (k >= 0) & (k < nb)
        np.add.at(out["sum"], k[inside], e[inside])
        np.add.at(out["n"], k[inside], 1)
        out["stars"] += 1
    return out


def pair_classes(T, Y, S, M, lag_edges, edges=DECONTAMINATION_EDGES, settle: float = 3.0, good: float = 1.5,
                 min_epochs: int = 20) -> dict:
    """Σ w e_ij and Σ w by (period of the earlier epoch, period of the later, lag bin), over stars: ``sum``, ``n``
    (each (P, P, L) with P = len(edges) + 1), ``pairs``, ``stars``."""
    P, L = len(edges) + 1, len(lag_edges) - 1
    out = {k: np.zeros((P, P, L)) for k in ("sum", "n", "pairs")}
    out["stars"] = 0
    for t, y, s, m in zip(T, Y, S, M, strict=True):
        ok = usable(y, s, m, good)
        if ok.sum() < min_epochs:
            continue
        o = np.argsort(t[ok])
        t, y, s = t[ok][o], y[ok][o], s[ok][o]
        p = period_of(t, edges, settle)
        i, j = np.triu_indices(t.size, 1)
        keep = (p[i] >= 0) & (p[j] >= 0)
        i, j = i[keep], j[keep]
        lag = t[j] - t[i]
        lb = np.digitize(lag, lag_edges) - 1
        inside = (lb >= 0) & (lb < L)
        i, j, lb = i[inside], j[inside], lb[inside]
        e = np.clip(1e6 * ((y[i] - y[j]) ** 2 - s[i] ** 2 - s[j] ** 2), *CLIP)
        w = 1 / (1e6 * (s[i] ** 2 + s[j] ** 2 + FLOOR)) ** 2
        idx = (p[i], p[j], lb)
        np.add.at(out["sum"], idx, w * e)
        np.add.at(out["n"], idx, w)
        np.add.at(out["pairs"], idx, 1)
        out["stars"] += 1
    return out
