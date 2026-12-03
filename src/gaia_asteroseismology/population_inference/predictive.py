"""The held-out predictive check: how well the fitted law predicts νmax and Δν of stars it was not fitted on (the
rehearsal v1, study 66 v1; on DR4, the choice among population models; PLAN T1.21).

**The prediction.** A star's measurements o (its l̂, τ̂, [Fe/H]^ and, rarely, an anchor's mass) and the fitted
population θ give its latents x = (m, l, τ, φ) by Gaussian conditioning, for each outlier state z of its luminosity, and
through the law y = A x + c (``exponent_fit``'s module docstring) its seismic observables y = (log νmax, log Δν):

    p(y | o, θ) = Σ_z p(z | o, θ) N(y; A μ_x|o,z + c, A Σ_x|o,z Aᵀ + diag s²),
    p(z | o, θ) ∝ w_z N(o; H μ_x, H Σ_x Hᵀ + R_z),

and, under a population model with a contamination component (``law_models``), each term split again into the law
(share 1 − ε) and the law widened by W (share ε). Nothing of the star's light curve enters. θ's own uncertainty
is carried by averaging over draws θ_s ~ N(θ̂, Σ_θ), the fit's Laplace approximation: the posterior predictive.

**Against the truth (simulations).** The probability integral transform of each true coordinate,

    PIT_d = P(y_d' ≤ y_d^true | o) = Σ_z p(z | o) Φ((y_d^true − m_z,d) / √C_z,dd),

averaged over θ_s, is uniform on [0, 1] when the law and its scatter are right: a pile at 0 and 1 is a law too
confident (scatter too small), a pile in the middle one too timid, an excess on one side a bias. The central α interval
holds the truth in a share α of the stars (``coverage``).

**Against the star's own likelihood (real data).** The log predictive score

    S_n = log ∫ L_n(y) p(y | o_n, θ) dy = log Σ_z p(z | o_n) ∫ L_n(y) N(y; m_z, C_z) dy,

with the stage's stored L_n (cells, weighted draws or a Gaussian mixture: ``exponent_fit``'s three forms), is the
quantity the population fit sums, minus the measurements' own evidence (Σ_n S_n + log p(o_n | θ) is the fit's log
likelihood: tested). Higher is better; differences between population models on the same held-out stars rank them.
On a held-out sky (the network's test lune) neither the network nor the fit has seen the stars.

**Calibration on real data** (added 2026-12-02). The score ranks models but says nothing absolute. With no truth,
the star's own measurement stands in for it: its likelihood read as a density over y gives a mean ŷ_n and covariance
Σ̂_n (``likelihood_moments``), and if L_n(y) ≈ N(ŷ_n; y, Σ̂_n) then under the model ŷ_n ~ p(y | o_n, θ) ∗ N(0, Σ̂_n), so

    PIT^obs_d = Σ_z p(z | o) Φ((ŷ_d − m_z,d) / √(C_z,dd + Σ̂_n,dd))

is uniform when the law and its scatter are right (``calibration_pit``): the same reading as the PIT against the
truth, its coverage and Kolmogorov–Smirnov distance by group. It has power where the measurement is sharper than the
law's prediction, the informativeness r_d = √Σ̂_dd / sd_d below 1; where r ≫ 1 it tests nothing and, the grid's
cells being normalized inside its box, its PIT drifts to the box's middle. Multi-modal likelihoods (an alias of Δν)
are approximated by one Gaussian, which widens Σ̂ and makes the check lenient, never harsh. Groups are cut on G and
on ℓ̂ (not on S/N, which depends on νmax through the amplitude and would select on y), and on r (a diagnostic: r
depends on y too).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_w``           log p(z|o)  each star's component weights (outlier state × contamination)
``my``, ``cy``      m_z, C_z    each component's mean and covariance of y
``pit``             PIT_d       the truth's predictive CDF, per coordinate
``score``           S_n         the log predictive score of the star's likelihood
``y_hat``, ``sd_hat``  ŷ_n, √Σ̂   the likelihood's mean and sd over y (``likelihood_moments``)
``pit_obs``         PIT^obs_d   the measured ŷ's predictive CDF, the measurement's error added
``informativeness`` r_d         the likelihood's sd over the law's predictive sd
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A49, "The full rehearsal"; the model and the code
(notes/model), Chapter B5, "The population".
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtr

from .exponent_fit import (
    B0,
    KINDS,
    MISSING,
    NAMES,
    SIG_A,
    SIG_L,
    SIG_OUT,
    SIG_T,
    Survey,
    _mixture_log_term,
    cells_log_term,
    draws_log_term,
    exponent_matrix,
)


def conditionals(theta, data: Survey, model=None, normalized: bool = True):
    """Each star's components of p(y | o, θ) (module docstring): log weights (N, Z), means (N, Z, 2), covariances
    (N, Z, 2, 2); ``normalized`` False: the weights times the measurements' evidence, log w_z + log N(o; …) (+ log
    share), whose combination with the y terms is the fit's log likelihood."""
    th = np.asarray(theta, float)
    p = dict(zip(NAMES, th[:len(NAMES)].tolist(), strict=True))
    A = np.asarray(exponent_matrix(p["a_g"], p["b_nu"], p["a_rho"], p["b_dnu"], p["gamma_nu"], p["gamma_dnu"]))
    c = np.asarray(B0, float) + np.array([p["f_nu"], p["f_dnu"]])
    s2 = np.exp(2 * np.array([p["log_s_nu"], p["log_s_dnu"]]))
    eta = 1 / (1 + np.exp(-p["logit_eta"]))
    var_M, var_l, var_t, var_f = (np.exp(2 * p[k]) for k in ("log_sig_M", "log_sig_l", "log_sig_tau", "log_sig_feh"))
    beta, k, rho = p["beta"], p["k_feh"], p["rho_feh"]
    mu_x = np.array([p["mu_M"], p["mu_l"], p["tau0"] + beta * (p["mu_l"] - 3.0), p["mu_feh"] + rho * (p["mu_l"] - 3.0)])
    B = np.array([[1.0, k * rho, 0.0, k], [0.0, 1.0, 0.0, 0.0], [0.0, beta, 1.0, 0.0], [0.0, rho, 0.0, 1.0]])
    cov_x = B @ np.diag([var_M, var_l, var_t, var_f]) @ B.T
    M_obs, F_obs = np.asarray(data.M_obs, float), np.asarray(data.F_obs, float)
    anchored, measured = np.isfinite(M_obs), np.isfinite(F_obs)
    o = np.stack([np.where(anchored, M_obs, 0.0), np.asarray(data.L_obs, float), np.asarray(data.T_obs, float),
                  np.where(measured, F_obs, 0.0)], -1)
    n = o.shape[0]
    var_anchor = np.where(anchored, SIG_A ** 2, MISSING)
    var_feh = np.where(measured, np.asarray(data.F_err, float) ** 2, MISSING)
    absent = 0.5 * np.log(2 * np.pi * MISSING) * ((~anchored).astype(float) + (~measured).astype(float))
    if data.R_obs is None:
        R3 = np.zeros((n, 3, 3))
        R3[:, 0, 0], R3[:, 1, 1], R3[:, 2, 2] = SIG_L ** 2, SIG_T ** 2, var_feh
    else:
        keep = np.where(measured, 1.0, 0.0)
        mask = np.stack([np.ones(n), np.ones(n), keep], -1)
        R3 = np.asarray(data.R_obs, float) * mask[:, :, None] * mask[:, None, :]
        R3[:, 2, 2] = np.where(measured, np.asarray(data.R_obs, float)[:, 2, 2], MISSING)
    R_base = np.zeros((n, 4, 4))
    R_base[:, 0, 0] = var_anchor
    R_base[:, 1:, 1:] = R3
    e_l = np.zeros((4, 4))
    e_l[1, 1] = 1.0
    widen = None
    shares = (0.0,)
    if model is not None and model.log_shares(th) is not None:
        shares = tuple(float(x) for x in np.asarray(model.log_shares(th)))
        widen = np.eye(2) * model.contamination.width ** 2
    lw, my, cy = [], [], []
    for log_w, var_out in ((np.log1p(-eta), 0.0), (np.log(eta), SIG_OUT ** 2)):
        Sig_o = cov_x[None] + R_base + var_out * e_l[None]
        inv = np.linalg.inv(Sig_o)
        r = o - mu_x
        _, logdet = np.linalg.slogdet(Sig_o)
        log_po = -0.5 * (4 * np.log(2 * np.pi) + logdet + np.einsum("ni,nij,nj->n", r, inv, r)) + absent
        gain = np.einsum("ij,njk->nik", cov_x, inv)
        mean = mu_x + np.einsum("nij,nj->ni", gain, r)
        cov = cov_x[None] - np.einsum("nij,jk->nik", gain, cov_x)
        m = mean @ A.T + c
        C = np.einsum("ij,njk,lk->nil", A, cov, A) + np.diag(s2)
        for j, share in enumerate(shares):
            lw.append(log_w + log_po + share)
            my.append(m)
            cy.append(C + (widen if j == 1 else 0.0))
    lw, my, cy = np.stack(lw, 1), np.stack(my, 1), np.stack(cy, 1)
    if normalized:
        lw = lw - logsumexp(lw, axis=1, keepdims=True)
    return lw, my, cy


def y_terms(data: Survey, my, cy) -> np.ndarray:
    """log ∫ L_n(y) N(y; my_n, cy_n) dy for every star, in its own form (``exponent_fit``'s three)."""
    import jax.numpy as jnp
    my, cy = jnp.asarray(my), jnp.asarray(cy)
    if data.kind is None:
        if data.pieces is not None:
            return np.asarray(cells_log_term(jnp.asarray(data.pieces), my, cy))
        return np.asarray(_mixture_log_term(jnp.asarray(data.lw), jnp.asarray(data.mu), jnp.asarray(data.S), my, cy))
    out = np.zeros(my.shape[0])
    for k, form in enumerate(KINDS):
        idx = np.flatnonzero(np.asarray(data.kind) == k)
        if not idx.size:
            continue
        m, C = my[idx], cy[idx]
        if form == "mixture":
            t = _mixture_log_term(jnp.asarray(data.lw), jnp.asarray(data.mu), jnp.asarray(data.S), m, C)
        elif form == "cells":
            t = cells_log_term(jnp.asarray(data.pieces), m, C)
        else:
            t = draws_log_term(jnp.asarray(data.draws), m, C)
        out[idx] = np.asarray(t)
    return out


def scores(theta, data: Survey, model=None, normalized: bool = True) -> np.ndarray:
    """Each star's log predictive score S_n (module docstring); ``normalized`` False: plus the measurements' own
    evidence (their sum is then the fit's log likelihood without a selection)."""
    lw, my, cy = conditionals(theta, data, model, normalized)
    terms = np.stack([y_terms(data, my[:, z], cy[:, z]) for z in range(lw.shape[1])], 1)
    return logsumexp(lw + terms, axis=1)


def pit(theta, data: Survey, y_true, model=None) -> np.ndarray:
    """Each star's PIT of its true (log νmax, log Δν) under p(y | o, θ), (N, 2)."""
    lw, my, cy = conditionals(theta, data, model)
    sd = np.sqrt(np.stack([cy[..., 0, 0], cy[..., 1, 1]], -1))
    z = (np.asarray(y_true, float)[:, None, :] - my) / sd
    return np.sum(np.exp(lw)[..., None] * ndtr(z), axis=1)


def moments(theta, data: Survey, model=None) -> tuple[np.ndarray, np.ndarray]:
    """Each star's predictive mean and standard deviation of y, (N, 2) each."""
    lw, my, cy = conditionals(theta, data, model)
    w = np.exp(lw)[..., None]
    mean = np.sum(w * my, axis=1)
    var = np.sum(w * (np.stack([cy[..., 0, 0], cy[..., 1, 1]], -1) + (my - mean[:, None]) ** 2), axis=1)
    return mean, np.sqrt(var)


def theta_draws(theta, covariance, n: int, rng) -> np.ndarray:
    """n draws of θ from the fit's Laplace approximation N(θ̂, Σ_θ) (θ̂ alone if Σ_θ is not finite)."""
    theta = np.asarray(theta, float)
    cov = np.asarray(covariance, float)
    if n <= 0 or not np.all(np.isfinite(cov)):
        return theta[None]
    cov = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov)
    return theta + (rng.standard_normal((n, theta.size)) * np.sqrt(np.clip(w, 0, None))) @ V.T


def _weighted_moments(log_w, y, within=None):
    """Mean (N, 2) and covariance (N, 2, 2) of points y (N, K, 2) with log weights (N, K) (−inf: padding), plus each
    point's own covariance ``within`` (N, K, 2, 2) when given."""
    w = np.exp(log_w - np.max(log_w, axis=1, keepdims=True))
    w = np.where(np.isfinite(log_w), w, 0.0)
    w = w / np.sum(w, axis=1, keepdims=True)
    mean = np.einsum("nk,nkd->nd", w, y)
    d = y - mean[:, None]
    cov = np.einsum("nk,nkd,nke->nde", w, d, d)
    if within is not None:
        cov = cov + np.einsum("nk,nkde->nde", w, within)
    return mean, cov


def likelihood_moments(data: Survey) -> tuple[np.ndarray, np.ndarray]:
    """Each star's likelihood L_n(y) read as a density over y = (log νmax, log Δν), its mean ŷ_n (N, 2) and covariance
    Σ̂_n (N, 2, 2), in each star's own form: cells (each piece uniform over its (x, u) rectangle, y₂ = x − u), weighted
    draws, or a Gaussian mixture. The grid's cells are normalized inside the grid's box, so an uninformative star's
    moments are the box's: ``calibration`` reads them with the informativeness r beside them."""
    n = len(data.L_obs)
    kinds = np.asarray(data.kind) if data.kind is not None else np.full(n, 1 if data.pieces is not None else 0)
    mean, cov = np.zeros((n, 2)), np.zeros((n, 2, 2))
    for k, form in enumerate(KINDS):
        idx = np.flatnonzero(kinds == k)
        if not idx.size:
            continue
        if form == "cells":
            p = np.asarray(data.pieces, float)
            x_lo, x_hi, u_lo, u_hi, lm = (p[..., j] for j in range(5))
            xc, uc = (x_lo + x_hi) / 2, (u_lo + u_hi) / 2
            vx, vu = (x_hi - x_lo) ** 2 / 12, (u_hi - u_lo) ** 2 / 12
            within = np.stack([np.stack([vx, vx], -1), np.stack([vx, vx + vu], -1)], -2)
            m, c = _weighted_moments(lm, np.stack([xc, xc - uc], -1), within)
        elif form == "draws":
            d = np.asarray(data.draws, float)
            m, c = _weighted_moments(d[..., 2], d[..., :2])
        else:
            lw, mu, S = (np.asarray(a, float) for a in (data.lw, data.mu, data.S))
            m, c = _weighted_moments(lw, mu, S)
        mean[idx], cov[idx] = m, c
    return mean, cov


def calibration_pit(theta, data: Survey, y_hat, cov_hat, model=None) -> np.ndarray:
    """Each star's PIT of its measured ŷ (the likelihood's mean, ``likelihood_moments``) under the law's prediction
    widened by the measurement, Σ_z p(z | o) Φ((ŷ_d − m_z,d) / √(C_z,dd + Σ̂_dd)), (N, 2): uniform when the law and its
    scatter are right and L_n is close to Gaussian (module docstring, "Calibration on real data")."""
    lw, my, cy = conditionals(theta, data, model)
    var = np.stack([cy[..., 0, 0], cy[..., 1, 1]], -1) + np.stack([cov_hat[:, 0, 0], cov_hat[:, 1, 1]], -1)[:, None]
    z = (np.asarray(y_hat, float)[:, None, :] - my) / np.sqrt(var)
    return np.sum(np.exp(lw)[..., None] * ndtr(z), axis=1)


def posterior_predictive(theta, covariance, data: Survey, y_true=None, model=None, n_theta: int = 64,
                         seed: int = 0) -> dict:
    """The check of the module docstring, θ's uncertainty carried by ``n_theta`` draws: per star the score S_n (log of
    the mean over θ_s of e^{S_n}), the predictive mean and sd at θ̂; the calibration on the data (``calibration_pit``,
    the mean over θ_s), the likelihood's mean and sd and the informativeness r (the likelihood's sd over the law's
    predictive sd); and with ``y_true`` the PIT of the truth (the mean over θ_s). A draw θ_s that leaves the model's
    domain (a non-finite score for some star: the Laplace approximation's tails on a degenerate fit) is dropped and
    counted (``theta_draws_dropped``), not allowed to make every star's score NaN."""
    draws = theta_draws(theta, covariance, n_theta, np.random.default_rng(seed))
    with np.errstate(all="ignore"):
        s = np.stack([scores(t, data, model) for t in draws])
    good = np.all(np.isfinite(s), axis=1)              # a draw far in the Laplace tails can leave the model's domain
    if not good.any():
        good = np.array([np.all(np.isfinite(scores(theta, data, model)))])
        draws, s = theta[None], np.stack([scores(theta, data, model)])
    draws, s = draws[good], s[good]
    out = {"score": logsumexp(s, axis=0) - np.log(len(draws)), "theta_draws_used": int(len(draws)),
           "theta_draws_dropped": int(np.sum(~good))}
    out["mean"], out["sd"] = moments(theta, data, model)
    y_hat, cov_hat = likelihood_moments(data)
    out["y_hat"], out["sd_hat"] = y_hat, np.sqrt(np.stack([cov_hat[:, 0, 0], cov_hat[:, 1, 1]], -1))
    out["informativeness"] = out["sd_hat"] / out["sd"]
    out["pit_obs"] = np.mean([calibration_pit(t, data, y_hat, cov_hat, model) for t in draws], axis=0)
    if y_true is not None:
        out["pit"] = np.mean([pit(t, data, y_true, model) for t in draws], axis=0)
    return out


def coverage(pit_values, levels=(0.5, 0.9)) -> dict:
    """The share of stars whose truth lies in the central α interval, per coordinate, and the largest gap between the
    PIT's empirical CDF and the uniform's (the Kolmogorov–Smirnov distance)."""
    p = np.asarray(pit_values, float)
    out = {f"central{int(100 * a)}": np.mean(np.abs(p - 0.5) < a / 2, axis=0).tolist() for a in levels}
    ks = []
    for d in range(p.shape[1]):
        q = np.sort(p[:, d])
        i = np.arange(1, q.size + 1) / q.size
        ks.append(float(max(np.max(i - q), np.max(q - (i - 1 / q.size)))) if q.size else float("nan"))
    out["ks"] = ks
    out["n"] = int(p.shape[0])
    return out
