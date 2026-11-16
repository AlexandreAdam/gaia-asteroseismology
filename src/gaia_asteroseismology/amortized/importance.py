"""Importance weights: their efficiency, and Pareto smoothing with its tail diagnostic k̂ (M10.4; the model book B12).

For samples θ_j from a proposal q and log weights ℓ_j = log p(θ_j) − log q(θ_j) (p known up to a constant), the
normalized weights are w̃_j = e^{ℓ_j} / Σ_i e^{ℓ_i} and the efficiency, the effective sample size per sample, is

    ε = (Σ_j w_j)² / (n Σ_j w_j²).

When log p − log q is near Gaussian with scatter s over q, the weights are log-normal and ε ≈ e^{−s²}; larger, structural
errors (q too narrow, off-centre, missing a mode) give weights with a power-law tail, P(w > t) ∝ t^{−1/k}; for Gaussians,
q narrower than p gives k = 1 − σ_q²/σ_p² (lab notebook A22).

**Pareto-smoothed importance sampling** (Vehtari, Simpson, Gelman, Yao & Gabry 2024): the M = ⌈min(n/5, 3√n)⌉ largest
weights are fitted, above the next largest u, with a generalized Pareto distribution of shape k and scale σ_G (the
estimator of Zhang & Stephens 2009, with Vehtari et al.'s weak prior pulling k towards ½ with the weight of 10
observations), and replaced by its quantiles at (i − ½)/M, i = 1 … M, capped at the largest raw weight. The shape k̂ is
the diagnostic: below ½ the weights have a finite variance; from ½ to 0.7 the smoothed estimate is still usable; above
0.7 no practical number of samples will do (a threshold that tightens for small n, 1 − 1/log₁₀ n).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_weights``     ℓ_j         log p − log q at the samples (any constant)
``k_hat``           k̂           the fitted generalized Pareto shape: the tail diagnostic
``sigma``           σ_G         its scale
``tail``            M           the number of weights fitted
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "From the head to the catalogue and the population"; the
lab notebook (notes/lab_notebook), Chapter A22, "Importance sampling or the exact tier".
"""
from __future__ import annotations

import numpy as np

PRIOR_K, PRIOR_WEIGHT = 0.5, 10
PRIOR_B = 3


def efficiency(log_weights) -> float:
    """ε = (Σw)² / (n Σw²), the effective sample size per sample (module docstring)."""
    lw = np.asarray(log_weights, float)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    w = np.exp(lw - lw.max())
    return float(w.sum() ** 2 / (len(w) * (w**2).sum()))


def generalized_pareto_fit(x) -> tuple[float, float]:
    """Shape k and scale σ_G of a generalized Pareto distribution for positive exceedances x (sorted ascending),
    by Zhang & Stephens (2009), with the weak prior on k of Vehtari et al. (2024)."""
    x = np.asarray(x, float)
    n = len(x)
    m = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (PRIOR_B * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    profile = n * (np.log(-b / k) - k - 1)
    weights = 1 / np.exp(profile - profile[:, None]).sum(axis=1)
    keep = weights >= 10 * np.finfo(float).eps
    weights, b = weights[keep] / weights[keep].sum(), b[keep]
    b_post = np.sum(b * weights)
    k_post = np.log1p(-b_post * x).mean()
    sigma = -k_post / b_post
    return float((n * k_post + PRIOR_WEIGHT * PRIOR_K) / (n + PRIOR_WEIGHT)), float(sigma)


def _quantiles(p, k, sigma):
    return sigma * np.expm1(-k * np.log1p(-p)) / k if k != 0 else -sigma * np.log1p(-p)


def psis(log_weights) -> tuple[np.ndarray, float]:
    """Pareto-smoothed log weights, normalized (Σ e^ℓ = 1), and k̂ (module docstring). k̂ is inf when the tail has
    four weights or fewer."""
    lw = np.asarray(log_weights, float).copy()
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    n = len(lw)
    lw -= lw.max()
    tail = int(np.ceil(min(0.2 * n, 3 * np.sqrt(n))))
    order = np.argsort(lw)
    cutoff = max(lw[order[-tail - 1]], np.log(np.finfo(float).tiny))
    in_tail = np.flatnonzero(lw > cutoff)
    k_hat = np.inf
    if len(in_tail) > 4:
        tail_order = in_tail[np.argsort(lw[in_tail])]
        exceed = np.exp(lw[tail_order]) - np.exp(cutoff)
        k_hat, sigma = generalized_pareto_fit(exceed)
        if np.isfinite(k_hat):
            smoothed = _quantiles((np.arange(len(tail_order)) + 0.5) / len(tail_order), k_hat, sigma)
            lw[tail_order] = np.minimum(np.log(smoothed + np.exp(cutoff)), 0.0)
    finite = np.isfinite(lw)
    lw[finite] -= np.log(np.sum(np.exp(lw[finite])))
    return lw, float(k_hat)
