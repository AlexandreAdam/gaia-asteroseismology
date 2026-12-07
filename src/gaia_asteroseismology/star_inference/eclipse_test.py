"""Eclipses against the star's own model: the epochs its Gaussian process cannot predict, and whether they repeat as an
eclipse would (study 126; PLAN T1.26 (c); lab notebook A77).

**Leave-one-visit-out residuals.** Gaia sees a star in visits of a few transits within a couple of days, which the
signal's kernel correlates strongly: an eclipse covering a visit would be predicted from its own visit's dimmed epochs
and look normal. So each visit V (epochs within ``VISIT_GAP`` of each other) is predicted from the epochs outside it.
With the star's covariance C = K + N (the signal's kernel and the noise) and O the epochs used, outside V,

    μ_V = C_VO C_OO⁻¹ (y_O − m) + m,      Σ_V = C_VV − C_VO C_OO⁻¹ C_OV,      zᵢ = (yᵢ − μᵢ) / √Σᵢᵢ   (i ∈ V),

exact for a Gaussian process. An eclipse's epochs still pull the predictions of the visits beside them, so the
residuals are taken twice (``robust_residuals``): the epochs with |zᵢ| > ``K_DIMMING`` are left out of O, and every visit
predicted again. A dimming is an epoch with zᵢ < −``K_DIMMING``. (``loo``, the single-epoch version, αᵢ/√[C⁻¹]ᵢᵢ with
α = C⁻¹(y − m), is kept as its check.)

**A periodic box with a veto.** Eclipses repeat at one period P, phase φ₀ and duration q (a fraction of P), and an
eclipse cannot skip an orbit: every epoch whose phase falls in the box must be low. A visit's epochs are hours apart,
so a dimming seen in one visit is one event, however many epochs show it: the box counts **visits**. Each visit with dimmings
is one event at its dimmings' mean time; for each q in ``DURATIONS`` and each trial frequency f (from 1/``P_MAX`` to
1/``P_MIN``, step q/(2T), T the span), a box starts at each event's phase; it is **allowed** if no epoch in it has
zᵢ > ``VETO`` (clearly normal), and it scores the events it holds. The statistic is the best score S = max over
(f, q, φ₀) of the events in an allowed box (``box_search``). Its false-alarm probability comes from the same search with
the visits' residuals shuffled among the visits (each visit's block of z moved whole to another visit's times: the
dimmings, and their clumping within a visit, kept; their timing destroyed; ``false_alarm``):

    p = (1 + #{S_shuffled ≥ S}) / (1 + n_shuffles),

99 shuffles, stopped as soon as p can no longer reach ``P_ECLIPSE``. A star is an **eclipse candidate** if S ≥
``MIN_EVENTS`` = 3 visits and p ≤ ``P_ECLIPSE`` = 0.01. (2026-12-04: counting epochs and shuffling them one by one
passed two stars whose every dimming lay in a single visit.) Giants are large, so their eclipses last long: q ≈ R/(πa) is
0.05–0.25 for P of 30–1000 d, and ``P_MIN`` = 10 d.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``c``               C           the star's covariance, signal and noise, on its epochs
``y``, ``m``        y, m        the fluxes and their mean
``z``               zᵢ          the leave-one-visit-out residual in units of its predictive σ
``visit_gap``       —           epochs closer than this are one visit [d]
``period``          P           the box's period [d]
``phase``           φ₀          its start, a fraction of P
``duration``        q           its length, a fraction of P
``score``           S           the visits with dimmings in the best allowed box
``p``               p           the false-alarm probability from the shuffles
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A77, "Eclipses against the star's own model".
"""
from __future__ import annotations

import numpy as np

K_DIMMING = 3.0
VISIT_GAP = 2.0                      # d
VETO = -1.0
DURATIONS = tuple(0.05 * 1.25 ** np.arange(8))         # a giant's eclipse: q ≈ R/(πa) ≳ 0.05
P_MIN, P_MAX = 10.0, 1000.0
MIN_EVENTS = 3                       # visits with dimmings in the box
P_ECLIPSE = 0.01


def loo(c, y, m: float = 0.0) -> np.ndarray:
    """zᵢ for every epoch (module docstring)."""
    ci = np.linalg.inv(np.asarray(c, float))
    alpha = ci @ (np.asarray(y, float) - m)
    return alpha / np.sqrt(np.diag(ci))


def visits(t, gap: float = VISIT_GAP) -> np.ndarray:
    """Each epoch's visit number (epochs closer than ``gap`` in time join one visit)."""
    t = np.asarray(t, float)
    o = np.argsort(t)
    v = np.empty(t.size, int)
    v[o] = np.concatenate([[0], np.cumsum(np.diff(t[o]) > gap)])
    return v


def visit_residuals(c, y, t, m: float = 0.0, exclude=None, gap: float = VISIT_GAP) -> np.ndarray:
    """zᵢ, each visit predicted from the epochs outside it, ``exclude`` left out of every prediction (module
    docstring)."""
    c, y = np.asarray(c, float), np.asarray(y, float) - m
    v = visits(t, gap)
    use = np.ones(y.size, bool) if exclude is None else ~np.asarray(exclude, bool)
    z = np.full(y.size, np.nan)
    for k in np.unique(v):
        inside = v == k
        o = np.flatnonzero(use & ~inside)
        i = np.flatnonzero(inside)
        if o.size < 5:
            continue
        w = np.linalg.solve(c[np.ix_(o, o)], c[np.ix_(o, i)])           # C_OO⁻¹ C_OV
        mu = w.T @ y[o]
        var = np.diag(c[np.ix_(i, i)]) - np.einsum("oi,oi->i", c[np.ix_(o, i)], w)
        z[i] = (y[i] - mu) / np.sqrt(np.clip(var, 1e-30, None))
    return z


def robust_residuals(c, y, t, m: float = 0.0, k: float = K_DIMMING, gap: float = VISIT_GAP) -> np.ndarray:
    """zᵢ taken twice, the first pass's |z| > k left out of the second's predictions (module docstring)."""
    z = visit_residuals(c, y, t, m, gap=gap)
    flagged = np.abs(z) > k
    if not flagged.any() or (~flagged).sum() < 5:
        return z
    return visit_residuals(c, y, t, m, exclude=flagged, gap=gap)


def box_search(t, z, k: float = K_DIMMING, veto: float = VETO, durations=DURATIONS, p_min: float = P_MIN,
               p_max: float = P_MAX, chunk: int = 2048, gap: float = VISIT_GAP) -> dict:
    """The best allowed box (module docstring): its score (visits with dimmings), period, phase and duration."""
    t, z = np.asarray(t, float), np.asarray(z, float)
    v = visits(t, gap)
    dimming = z < -k
    events = np.array([t[dimming & (v == u)].mean() for u in np.unique(v[dimming])]) if dimming.any() else np.zeros(0)
    best = {"score": int(events.size), "period": np.nan, "phase": np.nan, "duration": np.nan,
            "dips": int(dimming.sum()), "events": int(events.size)}
    if events.size < 2:
        return best
    best["score"] = 0
    normal = z > veto
    span = float(t.max() - t.min())
    td, tn = events, t[normal]
    for q in durations:
        freqs = np.arange(1.0 / p_max, 1.0 / p_min, q / (2.0 * span))
        for f0 in range(0, freqs.size, chunk):
            f = freqs[f0:f0 + chunk][:, None]
            phd = (td[None, :] * f) % 1.0                     # (F, E)
            phn = (tn[None, :] * f) % 1.0                     # (F, N)
            n_in = np.sum((phd[:, None, :] - phd[:, :, None]) % 1.0 < q, axis=2)     # a box from each event's phase
            allowed = ~np.any((phn[:, None, :] - phd[:, :, None]) % 1.0 < q, axis=2)
            score = np.where(allowed, n_in, 0)
            i, j = np.unravel_index(int(np.argmax(score)), score.shape)
            if score[i, j] > best["score"]:
                best.update(score=int(score[i, j]), period=float(1.0 / f[i, 0]), phase=float(phd[i, j]),
                            duration=float(q))
    return best


def shuffle_visits(t, z, rng, gap: float = VISIT_GAP) -> np.ndarray:
    """z with each visit's block moved whole to another visit's times (a random permutation of the visits; a block
    longer than its new visit is cut, a shorter one padded with that visit's own residuals)."""
    t, z = np.asarray(t, float), np.asarray(z, float)
    v = visits(t, gap)
    ids = np.unique(v)
    target = rng.permutation(ids)
    out = z.copy()
    for a, b in zip(ids, target, strict=True):
        src, dst = np.flatnonzero(v == a), np.flatnonzero(v == b)
        n = min(src.size, dst.size)
        out[dst[:n]] = z[src[:n]]
    return out


def false_alarm(t, z, observed: int, n_shuffles: int = 99, rng=None, stop_at: float | None = P_ECLIPSE,
                **kw) -> float:
    """p from the shuffles (module docstring); with ``stop_at``, stopped once p must exceed it."""
    rng = rng or np.random.default_rng(0)
    z = np.asarray(z, float)
    hits = 0
    for n in range(1, n_shuffles + 1):
        hits += box_search(t, shuffle_visits(t, z, rng), **kw)["score"] >= observed
        if stop_at is not None and (1 + hits) / (1 + n_shuffles) > stop_at:
            return (1 + hits) / (1 + n)
    return (1 + hits) / (1 + n_shuffles)


def eclipse_test(t, z, n_shuffles: int = 99, rng=None) -> dict:
    """The box search, its false-alarm probability and the verdict (module docstring); the shuffles only when the
    observed box holds at least ``MIN_EVENTS`` visits with dimmings."""
    best = box_search(t, z)
    p = false_alarm(t, z, best["score"], n_shuffles, rng) if best["score"] >= MIN_EVENTS else 1.0
    return {**best, "p": p, "eclipse": bool(best["score"] >= MIN_EVENTS and p <= P_ECLIPSE)}
