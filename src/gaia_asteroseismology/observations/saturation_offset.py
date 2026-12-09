"""The saturation correction's offset, predicted from what the epoch table carries: a transit's error over its star's
median error.

A transit whose AF CCDs had saturation removed reads high (the per-CCD sample: a few ppt when every CCD was corrected),
and its error, the CCDs' scatter, grows with the share corrected. Only the per-CCD table says which transits were
corrected; the epoch table gives the error. The relation is the mean flux offset given the error ratio, by G,

    b(G, r) = ⟨δ⟩ over transits in the (G, r) cell,    δ = 1000 (F / median_star F − 1) [ppt],
    r = (σ_F/F) / median_star(σ_F/F),

fitted on stars whose CCDs are known and applied to any star's epochs as y − b(G, r). The oracle it is judged against
is the same mean given the saturated share s (``ccd_photometry.saturated``), b_s(G, s), which needs the CCDs.

**Judged on the day scale.** What matters for the noise model is the part shared by epochs days apart, measured by the
weighted covariance between a star's transits at lags in [τ₁, τ₂),

    c = Σ_stars Σ_pairs w_ij x_i x_j / Σ_stars Σ_pairs w_ij,    w_ij = (w_i w_j)^½,  w = σ⁻²,

x the flux about the star's weighted mean, before and after removing b or b_s; its error from resampling stars
(``lag_covariance`` keeps the sums per star for that).

**A two-parameter form.** The table follows, at every G, one curve: zero up to a threshold r₀, then the share of the
transit's variance its error leaves unexplained, scaled by A,

    b(r) = A · max(0, 1 − (r₀ / r)²),

fitted by weighted least squares with weights (σ_δ² + 1 ppt²)⁻¹ (the 1 ppt² keeps the brightest transits from
dominating): for each r₀ on a grid A is linear, A = Σ w δ f / Σ w f² with f = max(0, 1 − (r₀/r)²), and the r₀ with the
least χ² is kept (``fit_form``, ``apply_form``). One (A, r₀) serves every G in the per-CCD sample.

Symbols
-------
==================  ==========  ==================================================================================
code                math        meaning
==================  ==========  ==================================================================================
``rel``             δ           a transit's flux against its star's median [ppt]
``ratio``           r           its relative error over the star's median relative error
``share``           s           its share of AF2–AF9 CCDs with saturation removed
``relation``        b(G, r)     the mean offset by G and error ratio [ppt]
``amplitude``       A           the two-parameter form's limit at large r [ppt]
``threshold``       r₀          the error ratio below which it is zero
``g_edges``         —           the relation's G (or Sky Mapper magnitude) bins
``r_edges``         —           its error-ratio bins
``c``               c           the weighted covariance between a star's transits at a lag range [ppt²]
==================  ==========  ==================================================================================

Reference: the DR4 book (notes/dr4_book), "The gate and the saturation correction, read from the CCDs"; PLAN T1.30.
"""
from __future__ import annotations

import numpy as np

R_EDGES = (0.0, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)      # error ratio; above 6 left out (other failures)
S_EDGES = (0.0, 0.01, 0.2, 0.4, 0.6, 0.8, 0.99, 1.01)               # saturated share
G_EDGES = (10.5, 11.0, 11.5, 12.0)
MAX_REL = 30.0                                                      # ppt: transits further off are left out
MIN_CELL = 20
FORM_THRESHOLDS = np.arange(1.0, 3.0, 0.005)                        # the r₀ grid of ``fit_form``
FORM_FLOOR = 1.0                                                    # ppt²: added to σ_δ² in the form's weights


def star_relative(source_id, flux, error, ok=None, min_n: int = 10):
    """Each transit's δ [ppt], r and relative error [ppt] against its star's medians (NaN for stars with fewer than
    ``min_n`` usable transits)."""
    source_id, flux, error = np.asarray(source_id), np.asarray(flux, float), np.asarray(error, float)
    ok = np.isfinite(flux) & np.isfinite(error) & (flux > 0) if ok is None else np.asarray(ok, bool)
    rel, ratio, err = (np.full(flux.size, np.nan) for _ in range(3))
    for s in np.unique(source_id[ok]):
        m = (source_id == s) & ok
        if m.sum() < min_n:
            continue
        re = error[m] / flux[m]
        rel[m] = 1e3 * (flux[m] / np.median(flux[m]) - 1)
        ratio[m] = re / np.median(re)
        err[m] = 1e3 * re
    return rel, ratio, err


def usable(rel, ratio, g, g_edges=G_EDGES, r_edges=R_EDGES, max_rel: float = MAX_REL) -> np.ndarray:
    """Transits the relation is fitted and judged on: finite, within its G range, r below its top edge, |δ| ≤ max_rel."""
    rel, ratio, g = (np.asarray(a, float) for a in (rel, ratio, g))
    return (np.isfinite(rel) & np.isfinite(ratio) & (ratio < r_edges[-1]) & (np.abs(rel) <= max_rel)
            & (g >= g_edges[0]) & (g < g_edges[-1]))


def fit(g, x, rel, mask, g_edges=G_EDGES, x_edges=R_EDGES, min_cell: int = MIN_CELL) -> dict:
    """The mean of δ by (G, x) cell over ``mask``; cells with fewer than ``min_cell`` transits get 0. Plain types:
    ``g_edges``, ``x_edges``, ``offset`` (G bins × x bins) [ppt], ``n``."""
    g, x, rel, mask = np.asarray(g, float), np.asarray(x, float), np.asarray(rel, float), np.asarray(mask, bool)
    ng, nx = len(g_edges) - 1, len(x_edges) - 1
    off, n = np.zeros((ng, nx)), np.zeros((ng, nx), int)
    kg = np.digitize(g, g_edges) - 1
    kx = np.clip(np.digitize(x, x_edges) - 1, 0, nx - 1)
    for a in range(ng):
        for b in range(nx):
            k = mask & (kg == a) & (kx == b)
            n[a, b] = int(k.sum())
            if n[a, b] >= min_cell:
                off[a, b] = float(np.mean(rel[k]))
    return {"g_edges": list(map(float, g_edges)), "x_edges": list(map(float, x_edges)), "offset": off.tolist(),
            "n": n.tolist()}


def apply(relation: dict, g, x) -> np.ndarray:
    """b(G, x) [ppt] for each transit; 0 outside the relation's G range."""
    g, x = np.asarray(g, float), np.asarray(x, float)
    ge, xe, off = np.asarray(relation["g_edges"]), np.asarray(relation["x_edges"]), np.asarray(relation["offset"])
    kg = np.digitize(g, ge) - 1
    kx = np.clip(np.digitize(x, xe) - 1, 0, len(xe) - 2)
    inside = (kg >= 0) & (kg < len(ge) - 1) & np.isfinite(x)
    out = np.zeros(g.size)
    out[inside] = off[kg[inside], kx[inside]]
    return out


def form(x, amplitude: float, threshold: float) -> np.ndarray:
    """A · max(0, 1 − (r₀/r)²) [ppt]; 0 where r is not finite."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.maximum(1 - (threshold / x) ** 2, 0)
    return amplitude * np.where(np.isfinite(f), f, 0.0)


def fit_form(x, rel, err, mask, thresholds=FORM_THRESHOLDS, floor: float = FORM_FLOOR) -> dict:
    """The two-parameter form's A and r₀ over ``mask`` (weights (σ_δ² + floor)⁻¹), with the χ² it removes. Plain types:
    ``amplitude`` [ppt], ``threshold``, ``chi2_drop``, ``n``."""
    m = np.asarray(mask, bool) & np.isfinite(rel) & np.isfinite(x) & np.isfinite(err)
    x, y = np.asarray(x, float)[m], np.asarray(rel, float)[m]
    w = 1 / (np.asarray(err, float)[m] ** 2 + floor)
    best = (-np.inf, 0.0, float(thresholds[0]))
    for r0 in thresholds:
        f = np.maximum(1 - (r0 / x) ** 2, 0)
        sff = np.sum(w * f * f)
        if sff <= 0:
            continue
        a = np.sum(w * y * f) / sff
        drop = a * a * sff                        # χ²(0) − χ²(a f) at the best a
        if drop > best[0]:
            best = (float(drop), float(a), float(r0))
    return {"amplitude": best[1], "threshold": best[2], "chi2_drop": best[0], "n": int(m.sum())}


def apply_form(params: dict, x) -> np.ndarray:
    """b(r) [ppt] from ``fit_form``'s parameters."""
    return form(x, params["amplitude"], params["threshold"])


def lag_covariance(source_id, t, x, err, mask, lags, min_n: int = 30) -> dict:
    """Per star, for each series in ``x`` (a list of arrays, e.g. δ before and after a correction), the weighted sum
    Σ w_ij x_i x_j over pairs at lags in [lags[0], lags[1]) with x about the star's weighted mean, and Σ w_ij:
    ``sums`` (stars, series), ``weights`` (stars,). ``estimate`` and ``bootstrap`` turn them into c."""
    source_id, t, err, mask = np.asarray(source_id), np.asarray(t, float), np.asarray(err, float), np.asarray(mask, bool)
    sums, weights = [], []
    for s in np.unique(source_id[mask]):
        m = (source_id == s) & mask & np.isfinite(t)
        if m.sum() < min_n:
            continue
        w = 1 / err[m] ** 2
        i, j = np.triu_indices(int(m.sum()), 1)
        lag = np.abs(t[m][j] - t[m][i])
        k = (lag >= lags[0]) & (lag < lags[1])
        wij = np.sqrt(w[i[k]] * w[j[k]])
        row = []
        for xs in x:
            v = np.asarray(xs, float)[m]
            v = v - np.sum(w * v) / w.sum()
            row.append(float(np.sum(wij * v[i[k]] * v[j[k]])))
        sums.append(row)
        weights.append(float(wij.sum()))
    return {"sums": np.array(sums).reshape(-1, len(x)), "weights": np.array(weights)}


def estimate(cov: dict) -> np.ndarray:
    """c for each series."""
    return cov["sums"].sum(0) / cov["weights"].sum()


def bootstrap(cov: dict, draws: int = 500, seed: int = 0) -> np.ndarray:
    """c for each series on ``draws`` resamplings of the stars, (draws, series)."""
    rng = np.random.default_rng(seed)
    n = len(cov["weights"])
    out = np.empty((draws, cov["sums"].shape[1]))
    for d in range(draws):
        k = rng.integers(0, n, n)
        out[d] = cov["sums"][k].sum(0) / cov["weights"][k].sum()
    return out
