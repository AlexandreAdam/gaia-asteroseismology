"""The excess beyond the reported errors by the time between two epochs: the slow term measured without a model.

For every pair i < j of a star's usable epochs, the excess of their difference over the reported errors and its lag,

    e_ij = (y_i − y_j)² − σ_i² − σ_j²,        τ_ij = |t_j − t_i|,

with y the flux relative to the star's median and σ its reported error. If the noise beyond σ were white, ⟨e⟩ would
not depend on τ; a slow term of variance κ² and memory ℓ raises it by 2κ²(1 − e^{−τ/ℓ}), so the rise

    Δ = ⟨e⟩(τ ≥ 300 d) − ⟨e⟩(τ < 0.3 d) = 2κ²

measures κ whatever its shape. Pairs are kept on the star's well-measured epochs only (σ at most ``good`` times the
star's median σ), a pair is an outlier when (y_i − y_j)² > c (σ_i² + σ_j² + v₀ + s²), and each pair is weighted by

    w_ij = (σ_i² + σ_j² + v₀ + s²)⁻²,

the inverse of e's variance for Gaussian noise up to a factor, so that the few noisy pairs do not dominate. s² is the
star's own signal variance where it has one (a giant's: from its median absolute deviation; 0 for a quiet star), so
that the clip and the weights do not cut a variable star's signal. The sums are kept by star subset (for jackknife
errors), by cell (any grouping of the stars: G, colour, luminosity), by scan-angle difference Δψ (pairs whose scan
angles match share a calibration tied to the star's path through the focal plane) and by lag. ``stars_excess`` runs
the whole estimator on a set of quiet stars at once.

**It reads low** (2026-12-09; DR4 book, "Which estimator of the slow term is right"): on stars drawn with Gaussian
noise under a known slow term it reads about 80 % of the rise, and on the real quiet stars 40–60 % of the pair
likelihood's, whose amplitude held-out stars support. Its short-lag baseline is mostly pairs in different fields of
view (2τ_o² against τ_o² at long lags), and its clip and weights treat a heavy-tailed spread unlike a Gaussian one.

Symbols
-------
==================  ==========  ==================================================================================
code                math        meaning
==================  ==========  ==================================================================================
``e``               e_ij        a pair's excess beyond the reported errors [ppt²]
``lag``             τ_ij        the time between the pair's epochs [d]
``LAG_EDGES``       —           the lag bins' edges [d]
``SHORT, LONG``     —           the lags of the white baseline and of the plateau [d]
``DPSI_EDGES``      —           the scan-angle differences' bins [deg]
``good``            —           an epoch is used when σ ≤ good × the star's median σ
``clip``            c           the outlier threshold, in units of the pair's expected spread
``floor``           v₀          a variance floor, 1 ppt²
``signal``          s²          the star's own signal variance [relative flux²]
``w``               w_ij        the pair's weight
``rise``            Δ           the rise of ⟨e⟩ from the baseline to the plateau, 2κ² [ppt²]
==================  ==========  ==================================================================================

Reference: the DR4 book (notes/dr4_book), "Where the slow term comes from"; PLAN T1.30 (i).
"""
from __future__ import annotations

import numpy as np

LAG_EDGES = np.array([0.02, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 2100])
SHORT, LONG = (0.02, 0.3), (300, 2100)
DPSI_EDGES = np.array([0, 20, 90, 180.001])
SUBSETS = 16
FLOOR = 1e-6                  # 1 ppt² in relative flux²
MAX_PAIR_CELLS = 1.5e7        # padded pair entries per chunk (memory)


def empty(n_cells: int, n_psi: int = 1) -> dict:
    """Zeroed sums, (subsets, cells, Δψ bins, lags): ``sum`` of w e [ppt²], ``n`` of w, ``pairs``."""
    shape = (SUBSETS, n_cells, n_psi, len(LAG_EDGES) - 1)
    return {k: np.zeros(shape) for k in ("sum", "n", "pairs")}


def pair_sums(acc: dict, t, y, s, mask, cell, subset, psi=None, signal=None, good: float = 1.5,
              clip: float = 16.0) -> None:
    """Add the pairs of a block of stars to ``acc`` (``empty``'s arrays). ``t``, ``y``, ``s``, ``mask`` (and ``psi``
    [rad]) are (stars, epochs) arrays padded with ``mask`` False; ``cell`` and ``subset`` one integer per star (cell −1
    leaves the star out); ``signal`` the stars' own variance s² (0 when None). Stars are taken in chunks small enough
    for ``MAX_PAIR_CELLS``."""
    cell, subset = np.asarray(cell), np.asarray(subset)
    n_cells, n_psi, n_lag = acc["sum"].shape[1:]
    if (psi is None) != (n_psi == 1):
        raise ValueError("psi given exactly when the sums have Δψ bins")
    signal = np.zeros(len(cell)) if signal is None else np.asarray(signal, float)
    width = t.shape[1]
    chunk = max(1, int(MAX_PAIR_CELLS // max(width * (width - 1) // 2, 1)))
    I, J = np.triu_indices(width, 1)
    size = int(np.prod(acc["sum"].shape))
    for a in range(0, len(cell), chunk):
        b = slice(a, a + chunk)
        keep = cell[b] >= 0
        if not keep.any():
            continue
        tt, yy, ss, mm = t[b][keep], y[b][keep], s[b][keep], mask[b][keep]
        med = np.nanmedian(np.where(mm, ss, np.nan), 1)
        mm = mm & (ss <= good * med[:, None])
        d2 = (yy[:, I] - yy[:, J]) ** 2
        v = ss[:, I] ** 2 + ss[:, J] ** 2
        spread = v + FLOOR + signal[b][keep][:, None]
        ok = mm[:, I] & mm[:, J] & (d2 < clip * spread)
        lb = np.searchsorted(LAG_EDGES, np.abs(tt[:, J] - tt[:, I])) - 1
        ok &= (lb >= 0) & (lb < n_lag)
        if psi is not None:
            pp = psi[b][keep]
            dpsi = np.rad2deg(np.abs(np.angle(np.exp(1j * (pp[:, J] - pp[:, I])))))
            ok &= np.isfinite(dpsi)
            pb = np.clip(np.searchsorted(DPSI_EDGES, np.nan_to_num(dpsi), side="right") - 1, 0, n_psi - 1)
        else:
            pb = np.zeros_like(lb)
        star = ((subset[b][keep] * n_cells + cell[b][keep]) * n_psi)[:, None]
        idx = ((star + pb) * n_lag + lb)[ok]
        e = 1e6 * (d2 - v)[ok]
        w = 1 / (1e6 * spread[ok]) ** 2
        acc["sum"] += np.bincount(idx, w * e, size).reshape(acc["sum"].shape)
        acc["n"] += np.bincount(idx, w, size).reshape(acc["sum"].shape)
        acc["pairs"] += np.bincount(idx, minlength=size).reshape(acc["sum"].shape)


def excess(acc: dict) -> dict:
    """⟨e⟩ by (cell, Δψ, lag) and the rise Δ by (cell, Δψ), with jackknife errors over the star subsets [ppt²]."""
    lag = LAG_EDGES[:-1]
    short = (lag >= SHORT[0]) & (lag < SHORT[1])
    long = (lag >= LONG[0]) & (lag < LONG[1])
    S, N = acc["sum"], acc["n"]
    k = S.shape[0]

    def measure(S, N):
        rise = (S[..., long].sum(-1) / np.maximum(N[..., long].sum(-1), 1e-300)
                - S[..., short].sum(-1) / np.maximum(N[..., short].sum(-1), 1e-300))
        return S / np.maximum(N, 1e-300), rise

    e, rise = measure(S.sum(0), N.sum(0))
    jk = [measure(S.sum(0) - S[i], N.sum(0) - N[i]) for i in range(k)]

    def err(xs):
        xs = np.array(xs)
        return np.sqrt((k - 1) / k * np.sum((xs - xs.mean(0)) ** 2, 0))

    return {"e": e, "e_err": err([j[0] for j in jk]), "rise": rise, "rise_err": err([j[1] for j in jk]),
            "pairs": acc["pairs"].sum(0), "lag_edges": LAG_EDGES}


def stars_excess(t, y, s, mask, subset, block: int = 2000) -> dict:
    """``excess`` over every pair of a set of quiet stars, all in one cell: ``t``, ``y``, ``s``, ``mask`` (stars,
    epochs), y each star's flux relative to its median after anything common has been removed; each star's own
    variance s² from the median absolute deviation, as the quiet excess task (``tasks.noise_v3``) takes it;
    ``subset`` the stars' jackknife subsets (``tasks.slow_excess.subsets``)."""
    t, y, s = (np.asarray(a, float) for a in (t, y, s))
    mask, subset = np.asarray(mask, bool), np.asarray(subset)
    acc = empty(1)
    yy = y - np.nanmedian(np.where(mask, y, np.nan), 1)[:, None]
    mad = 1.4826 * np.nanmedian(np.abs(np.where(mask, yy, np.nan)), 1)
    sig = np.maximum(0.0, mad ** 2 - np.nanmedian(np.where(mask, s, np.nan), 1) ** 2)
    order = np.argsort(mask.sum(1))
    for a in range(0, order.size, block):
        blk = order[a:a + block]
        width = max(int(mask[blk].sum(1).max()), 2)
        T, Y, S = (np.zeros((blk.size, width)) for _ in range(3))
        M = np.zeros((blk.size, width), bool)
        for r, k in enumerate(blk):
            n = int(mask[k].sum())
            T[r, :n], Y[r, :n], S[r, :n], M[r, :n] = t[k][mask[k]], yy[k][mask[k]], s[k][mask[k]], True
        pair_sums(acc, T, Y, S, M, np.zeros(blk.size, int), subset[blk], None, sig[blk])
    return excess(acc)


def half_lag(e) -> float:
    """The lag [d] at which ⟨e⟩ (by ``LAG_EDGES`` bin) has risen half way from its value at 0.1–1 d to its value beyond
    1000 d, interpolated in log lag: a memory that assumes no shape (one exponential does not fit the excess)."""
    lag = np.log10(np.sqrt(LAG_EDGES[1:] * LAG_EDGES[:-1]))[1:]
    base = np.mean(e[1:3])
    y = (np.asarray(e[1:]) - base) / (e[-1] - base)
    above = np.flatnonzero(y >= 0.5)
    if above.size == 0 or above[0] == 0:
        return float("nan")
    i = int(above[0])
    return float(10 ** np.interp(0.5, [y[i - 1], y[i]], [lag[i - 1], lag[i]]))
