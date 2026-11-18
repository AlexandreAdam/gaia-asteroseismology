"""Does an amortized posterior match the posterior it estimates, as a distribution? PQMass and MIRA (study 39; lab
notebook A32).

**PQMass** (Lemos et al. 2025, ICLR; code Ciela-Institute/PQM, MIT): a two-sample test between draws x (the head's)
and y (the exact posterior's) of one star. Both are standardized by the pooled mean and spread; K reference points are
drawn from the pooled draws and removed from them, and each remaining draw falls in the Voronoi cell of its nearest
reference. With k_x,i and k_y,i the counts in cell i,

    χ²_PQM = Σ_i Σ_{s∈{x,y}} (k_s,i − N̂_s,i)² / N̂_s,i,      N̂_s,i = n_s (k_x,i + k_y,i) / (n_x + n_y),

over the cells holding any draw (Pearson's test of a 2 × K table). Under the null (same distribution) it follows χ²
with K' − 1 degrees of freedom, K' the cells used; as in PQM it is reported at K − 1 degrees of freedom, the p-value
kept (χ²_{K−1}'s inverse survival at p), so that a correct head gives χ² ≈ K − 1 and p uniform over stars. The
tessellation is redrawn ``n_tessellations`` times and the results averaged. The draws must be independent: an MCMC
chain is thinned to its autocorrelation time first.

**MIRA** (Sharief et al. 2026, ICML; code SammyS15/mira-score, MIT): a score for a conditional model from (truth,
draws) pairs alone, no exact posterior. For star l, its truth y* and N draws of the model normalized to [0, 1] by
the draws' range, each of ``n_balls`` balls takes a centre c ~ U[0, 1]^d and a reference draw y_r; the ball is
{y : |y − c| ≤ |y_r − c|}. With n of the other N' = N − 1 draws inside and k = 1 if the truth is,

    p(k | n) = (n + 1)/(N' + 2)  if k = 1,      (N' − n + 1)/(N' + 2)  if k = 0,

and the score is its mean over balls and stars. Exchangeable with the draws (a correct model), the truth gives

    E[score] = (2N' + 3) / (3 (N' + 2))  →  2/3,

lower for an overconfident or offset model, higher for one too broad, ½ at worst (disjoint). Its error is the
bootstrap over stars. A necessary condition, not a sufficient one.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``x``, ``y``        x, y        two sets of draws (n_x, d) and (n_y, d) (PQMass)
``n_refs``          K           PQMass's reference points (Voronoi cells)
``n_tessellations``  —           PQMass's redrawn tessellations, averaged
``truth``           y*          each star's true parameters (L, d) (MIRA)
``draws``           y_j         each star's model draws (L, N, d) (MIRA)
``n_balls``         —           MIRA's balls per star
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A32, "How the network trains"; Lemos et al. 2025
(arXiv:2402.04355); Sharief et al. 2026 (arXiv:2605.02014).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import chi2_contingency


def autocorrelation_time(chain, c: float = 5.0) -> float:
    """The integrated autocorrelation time of an ensemble's chain (steps, walkers, d), the largest over coordinates;
    Sokal's window (the smallest M ≥ c τ(M)), from the walkers' mean autocorrelation (Goodman & Weare's estimator)."""
    x = np.asarray(chain, float)
    n = x.shape[0]
    taus = []
    for j in range(x.shape[2]):
        f = x[:, :, j] - x[:, :, j].mean(0)
        size = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(f, size, axis=0)
        acf = np.fft.irfft(spec * np.conj(spec), size, axis=0)[:n].mean(1)
        if acf[0] <= 0:
            continue
        acf = acf / acf[0]
        tau = 2.0 * np.cumsum(acf) - 1.0
        window = np.flatnonzero(np.arange(n) >= c * tau)
        taus.append(float(tau[window[0]] if window.size else tau[-1]))
    return max(taus) if taus else 1.0


def pqmass(x, y, n_refs: int = 32, n_tessellations: int = 20, rng=None) -> tuple[float, float]:
    """PQMass's χ² (at K − 1 degrees of freedom) and p-value, each averaged over tessellations (module docstring)."""
    rng = np.random.default_rng() if rng is None else rng
    x, y = np.asarray(x, float), np.asarray(y, float)
    pooled = np.concatenate([x, y])
    if pooled.shape[0] <= n_refs + 2:
        raise ValueError("PQMass needs more draws than reference points")
    centre, scale = pooled.mean(0), pooled.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (pooled - centre) / scale
    label = np.r_[np.zeros(len(x), int), np.ones(len(y), int)]
    stats, pvals = [], []
    for _ in range(n_tessellations):
        pick = rng.choice(len(z), n_refs, replace=False)
        rest = np.setdiff1d(np.arange(len(z)), pick)
        d2 = ((z[rest, None, :] - z[None, pick, :]) ** 2).sum(-1)
        cell = d2.argmin(1)
        table = np.zeros((2, n_refs))
        np.add.at(table, (label[rest], cell), 1.0)
        table = table[:, table.sum(0) > 0]
        if table.shape[1] < 2 or (table.sum(1) == 0).any():
            continue
        _, p, _, _ = chi2_contingency(table, correction=False)
        pvals.append(float(p))
        stats.append(float(chi2_dist.isf(max(p, 1e-300), n_refs - 1)))
    return float(np.mean(stats)), float(np.mean(pvals))


def mira_expected(n_draws: int) -> float:
    """MIRA's expected score for a correct model with ``n_draws`` draws a star (module docstring)."""
    m = n_draws - 1
    return (2 * m + 3) / (3 * (m + 2))


def mira(truth, draws, n_balls: int = 100, n_bootstrap: int = 200, rng=None) -> tuple[float, float]:
    """MIRA's score over stars and its bootstrap error (module docstring). ``truth`` (L, d), ``draws`` (L, N, d)."""
    rng = np.random.default_rng() if rng is None else rng
    truth, draws = np.asarray(truth, float), np.asarray(draws, float)
    n_stars, n, d = draws.shape
    per_star = np.empty(n_stars)
    for star in range(n_stars):
        lo, hi = draws[star].min(0), draws[star].max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        y = (draws[star] - lo) / span
        t = (truth[star] - lo) / span
        c = rng.random((n_balls, d))
        r = rng.integers(n, size=n_balls)
        radius = np.linalg.norm(y[r] - c, axis=1)
        dist = np.linalg.norm(y[None, :, :] - c[:, None, :], axis=2)
        inside = dist <= radius[:, None]
        inside[np.arange(n_balls), r] = False
        k = np.linalg.norm(t[None] - c, axis=1) <= radius
        m = n - 1
        cnt = inside.sum(1)
        per_star[star] = np.mean(np.where(k, cnt + 1, m - cnt + 1) / (m + 2))
    boot = [per_star[rng.integers(n_stars, size=n_stars)].mean() for _ in range(n_bootstrap)]
    return float(per_star.mean()), float(np.std(boot))
