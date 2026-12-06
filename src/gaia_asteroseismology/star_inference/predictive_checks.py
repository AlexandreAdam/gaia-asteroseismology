"""Posterior predictive checks of one star's light curve against its stored posterior (PLAN T1.15 (f); lab notebook
A44, "Checking the model against the data"; built 2026-12-02 for DR4's first look).

**What is checked.** The per-star stage stores each star's posterior (the grid's cells, or NPE-IS's weighted draws);
this module asks whether the light curve looks like a draw from the model at that posterior. For ``n_draws`` draws θ_s
from the stored posterior, the model's full covariance of the rows at θ_s is built densely,

    S₀(θ) = R K_θ Rᵀ + diag(v),

the template's (and the LSP's) kernel K_θ at the amplitude's Laplace estimate Â(θ), the band ratios R and the
instrument's variance v = σ² + j² (``multiband``). The rows the outlier EM flags at θ (γ > ½) are set aside and the
others, in time order, whitened by the Cholesky factor L of their S₀, w = L⁻¹y, and the linear columns X (the offset,
the blend harmonics) **fitted**, not drawn from their prior: e = (I − H) w, H the projection onto L⁻¹X (generalized
least squares). Under the model e is white N(0, 1) in the n − p dimensions left, so the checks test the template, the
LSP and the noise once the columns have taken what they can; the columns' prior is not tested (its broad scale would
dominate a check that drew them: the data's projection on twenty-five columns far smaller than the prior predicts,
χ²/n near 0.7 on the rehearsal's stars). Four statistics:

* ``chi2``: Σ e_j² against χ² with n − p degrees of freedom (two-sided: too large is misfit, too small errors
  overstated);
* ``ls_low``: the largest Schuster power |Σ e_j e^{−2πift_j}|² / n at periods beyond ``LOW_PERIOD`` (50 d): a long
  secondary period, a drift or a trend the model does not carry;
* ``ls_high``: the same at higher frequencies up to ``F_MAX``: an unmodelled periodicity, the scanning law's harmonics,
  a mode the template misplaces;
* ``outliers``: the rows flagged, against a Poisson count of mean Σ ε_j (approximate: the EM neither finds every
  outlier nor flags none of the inliers).

**Twice, with and without DR4's common windows** (2026-12-03; ``observations.common_dimming``): windows of the mission in
which many stars dim (or scatter) at once, unflagged by DR4, which can read as coherent residuals or as outliers, an
instrument signature. ``check_star(exclude=…)`` repeats the four statistics at the same draws on the rows outside them
(``clean``); the difference between the two failure rates is the windows' share. The posterior itself was computed
with them where the stage kept them. The second reading guards the rate; it is no detector: on a simulated star a
45 ppt dimming over 16 of its 58 epochs within 6 days was absorbed by the model's slow terms (log Z 2.4 nat lower, ν_max
unchanged at the grid's resolution) and neither reading flagged it.

The periodogram's p-values come from ``n_rep`` replicates e = (I − H) z, z ~ N(0, I), at the star's own times (the
residuals' law under the model, so the replicates need no refit); χ²'s and the count's are analytic. Each p-value is averaged over the
draws θ_s: the posterior predictive p-value P(T(ỹ) ≥ T(y) | y) of a discrepancy evaluated at θ. ``ppc_p``, the
stage's reserved column, is the smallest of the four times four (Bonferroni, capped at 1); ``ppc_chi2`` is
Σ e² / (n − p).

**Approximations, stated.** The grid stores (x, u) with Q, s and the amplitude integrated: a draw takes its (x, u)
uniformly within a cell chosen by mass, its (Q, s) node by the likelihood at that point, and the amplitude at its
Laplace estimate; the LSP from the star's stored LSP points (the reference's posterior). NPE-IS's draws carry every
coordinate. p-values over a population are uniform only if these hold; their power and their calibration are to be
measured by injecting known misspecifications (A44), which this module does not do itself.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``e``               e_j         the inlier rows whitened in time order, the columns fitted out
``gamma``           γ_j         the EM's outlier probability of row j at θ
``rate``            ε_j         the instrument's prior outlier rate of row j
``n_draws``         S           posterior draws per star
``n_rep``           R           replicates of the innovations for the periodogram's p-values
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44; the model and the code (notes/model), Chapters B4 (the
outliers) and B11 (the grid).
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.linalg import solve_triangular

STATS = ("chi2", "ls_low", "ls_high", "outliers")
LOW_PERIOD = 50.0              # days: the long-period band's edge
F_MAX = 2.5                    # d⁻¹: beyond the grid's ν_c range (2 d⁻¹)
OVERSAMPLE = 2                 # frequency step 1/(OVERSAMPLE T)
OUTLIER_CUT = 0.5              # γ above it: a row set aside as an outlier


def schuster_max(e, t, freqs_low, freqs_high):
    """The largest Schuster power |Σ e_j e^{−2πift_j}|² / n in each band, for one series e (n,) or many (R, n)."""
    e = np.atleast_2d(np.asarray(e, float))
    n = e.shape[1]
    out = []
    for f in (freqs_low, freqs_high):
        if not f.size:
            out.append(np.zeros(e.shape[0]))
            continue
        ph = 2 * np.pi * np.outer(f, t)
        c, s = e @ np.cos(ph).T, e @ np.sin(ph).T
        out.append(np.max(c**2 + s**2, axis=1) / n)
    return out


def bands(t, low_period: float = LOW_PERIOD, f_max: float = F_MAX, oversample: int = OVERSAMPLE):
    """The two bands' frequencies for times t: from 1/T to 1/``low_period``, and on to ``f_max``."""
    span = float(np.ptp(t))
    df = 1.0 / (oversample * max(span, 1.0))
    f = np.arange(df, f_max + df / 2, df)
    return f[f <= 1.0 / low_period], f[f > 1.0 / low_period]


def dense_covariance(kernel, t, band, ratio, var, X=None, prior_var=None) -> np.ndarray:
    """S = R K Rᵀ + diag(var) + X Λ Xᵀ for the rows (t, band) (module docstring), numpy (n, n)."""
    import jax.numpy as jnp
    t = np.asarray(t, float)
    K = np.asarray(kernel(jnp.asarray(t), jnp.asarray(t)), float)
    r = np.asarray(ratio, float)[np.asarray(band, int)]
    S = r[:, None] * K * r[None, :] + np.diag(np.asarray(var, float))
    if X is not None and np.size(X):
        X = np.asarray(X, float).reshape(len(t), -1)
        S = S + (X * np.broadcast_to(np.asarray(prior_var, float), (X.shape[1],))) @ X.T
    return S


def whitened_residuals(S0, y, X=None):
    """e = (I − H) L⁻¹ y for S₀ = L Lᵀ, H the projection onto L⁻¹X (the columns fitted by generalized least squares),
    the rows already in time order; with the projector's basis Q (n, p) for the replicates, (I − Q Qᵀ) z."""
    L = np.linalg.cholesky(S0)
    w = solve_triangular(L, np.asarray(y, float), lower=True)
    if X is None or not np.size(X):
        return w, np.zeros((w.size, 0))
    W = solve_triangular(L, np.asarray(X, float).reshape(w.size, -1), lower=True)
    U, sv, _ = np.linalg.svd(W, full_matrices=False)
    Q = U[:, sv > sv.max() * 1e-10] if sv.size and sv.max() > 0 else np.zeros((w.size, 0))
    return w - Q @ (Q.T @ w), Q


def theta_of_z(z) -> np.ndarray:
    """(ν_c, Γ, s, c[, σ_L, ν_L, Q_L]) for ``CellEvaluator.likelihoods`` from z = (x, u, log₁₀ Q, s[, log₁₀ σ_L, log₁₀ ν_L,
    log₁₀ Q_L]) (the same map as ``amortized.importance_terms.theta_of_z``, a later layer)."""
    from ..stars.solar_like import large_separation
    z = np.atleast_2d(np.asarray(z, float))
    nu_c = 10 ** z[:, 0]
    c = nu_c / 10 ** z[:, 1] / large_separation(nu_c)
    theta = np.stack([nu_c, nu_c / 10 ** z[:, 2], z[:, 3], c], axis=-1)
    return np.concatenate([theta, 10 ** z[:, 4:7]], axis=-1) if z.shape[1] == 7 else theta


def posterior_z(stage: dict, i: int, n: int, rng, lsp: bool, pieces=None) -> tuple[np.ndarray, bool]:
    """n draws of star i's posterior from what the stage stored: NPE-IS's draws (z, all seven coordinates; True), or the
    grid's cells given as ``pieces`` (x_lo, x_hi, u_lo, u_hi, log mass; ``population_inference.exponent_fit.
    pieces_from_cells``, passed in by the task: a later layer), (x, u) uniform within a piece drawn by mass and, with
    ``lsp``, the LSP's three coordinates from the star's LSP points (z (n, 2 or 5); False: the (Q, s) node still to
    choose, ``draw_thetas``)."""
    from . import star_stage as ss
    d = ss.star_draws(stage, i)
    if d["log_l"].size:
        lw = ss.draw_log_weights(d)
        ok = np.isfinite(lw)
        w = np.exp(lw[ok] - np.max(lw[ok]))
        return np.asarray(d["z"], float)[ok][rng.choice(int(ok.sum()), n, p=w / w.sum())], True
    if pieces is None:
        raise ValueError("a grid star's draws need its cells as pieces")
    p = np.asarray(pieces, float)
    w = np.exp(p[:, 4] - np.max(p[:, 4]))
    k = rng.choice(len(p), n, p=w / w.sum())
    xu = np.stack([rng.uniform(p[k, 0], p[k, 1]), rng.uniform(p[k, 2], p[k, 3])], -1)
    if not lsp:
        return xu, False
    st = stage["stars"]
    s0, nl = int(st["lsp_start"][i]), int(st["lsp_count"][i])
    if not nl:
        raise ValueError("a grid star with the LSP but no LSP points stored")
    zl = np.asarray(stage["lsp"]["z"][s0:s0 + nl], float).reshape(-1, 3)
    wl = np.asarray(stage["lsp"]["log_weights"][s0:s0 + nl], float)
    wl = np.exp(wl - np.max(wl))
    return np.concatenate([xu, zl[rng.choice(nl, n, p=wl / wl.sum())]], -1), False


def draw_thetas(ev, z, complete: bool, rng) -> tuple[np.ndarray, np.ndarray]:
    """θ rows for ``ev.likelihoods`` and the amplitude Â at each: from complete z directly, else (x, u[, LSP]) with the
    (Q, s) node drawn in proportion to its prior weight times its likelihood at that point."""
    if complete:
        theta = theta_of_z(z)
        return theta, ev.likelihoods(theta)[1]
    q, s = np.log10(ev.q), ev.s
    nq, ns = q.size, s.size
    thetas, amps = [], []
    for zi in z:
        rows = np.array([np.concatenate([zi[:2], [qk, sj], zi[2:]]) for sj in s for qk in q])
        th = theta_of_z(rows)
        ll, a_hat = ev.likelihoods(th)[:2]
        lw = ll + (ev.log_ws[:, None] + ev.log_wq[None, :]).reshape(ns * nq)
        ok = np.isfinite(lw)
        if not ok.any():
            raise ValueError("no node of (Q, s) with a finite likelihood at a posterior draw")
        w = np.where(ok, np.exp(lw - np.max(lw[ok])), 0.0)
        k = rng.choice(len(w), p=w / w.sum())
        thetas.append(th[k])
        amps.append(a_hat[k])
    return np.array(thetas), np.array(amps)


def at_theta(ev, theta, amplitude) -> dict:
    """The noise model's fit at one θ and amplitude (``batched_evidence._loglike``) and what the check needs: the rows'
    outlier probabilities, the drift-corrected y, v, the prior outlier rates and the covariance's kernel."""
    import jax.numpy as jnp

    from .batched_evidence import _loglike
    a, star = ev.arrays, ev.star
    n = star.t.size
    th = tuple(jnp.asarray(v) for v in theta)
    fit = _loglike(a, ev.model, th, jnp.asarray(amplitude), None, star.noise, ev.outliers, blend=ev.blend)
    gamma = np.asarray(fit.gamma, float)
    if gamma.ndim == 2:                                      # a blend mixture: the γ of its node of highest posterior
        k = len(star.blend.log_weights)
        node = int(np.argmax(np.asarray(star.blend.log_weights) + np.asarray(fit.node_log_likelihood)[:k]))
        gamma = gamma[node]
    return {"gamma": gamma[:n], "y": np.asarray(a.y, float)[:n], "v": np.asarray(a.base, float)[:n],
            "rate": np.asarray(a.rate, float)[:n],
            "kernel": ev.model.kernel(th, jnp.asarray(amplitude)), "log_likelihood": float(fit.log_likelihood)}


def _statistics(a, rows, star, X, f_low, f_high, rng, n_rep: int) -> tuple[dict, dict, int]:
    """The four statistics and their p-values at one draw (``at_theta``'s ``a``) on ``rows`` (time-ordered, all of the
    star's rows the check may use): the inliers among them whitened and the columns fitted out; the outliers counted
    among them against their own prior rates. Returns (values, p-values, degrees of freedom)."""
    keep = rows[a["gamma"][rows] <= OUTLIER_CUT]
    S0 = dense_covariance(a["kernel"], star.t[keep], star.band[keep], star.ratio, a["v"][keep])
    e, Q = whitened_residuals(S0, a["y"][keep], None if X is None else X[keep])
    t = star.t[keep]
    n, dof = e.size, e.size - Q.shape[1]
    chi2 = float(np.sum(e**2))
    cdf = stats.chi2.cdf(chi2, dof)
    low, high = (v[0] for v in schuster_max(e, t, f_low, f_high))
    z = rng.standard_normal((n_rep, n))
    rep_low, rep_high = schuster_max(z - (z @ Q) @ Q.T, t, f_low, f_high)
    n_out = int(np.sum(a["gamma"][rows] > OUTLIER_CUT))
    mean_out = float(np.sum(a["rate"][rows]))
    values = {"chi2": chi2 / dof, "ls_low": low, "ls_high": high, "outliers": n_out}
    p = {"chi2": 2 * min(cdf, 1 - cdf),
         "ls_low": (1 + np.sum(rep_low >= low)) / (1 + n_rep) if f_low.size else 1.0,
         "ls_high": (1 + np.sum(rep_high >= high)) / (1 + n_rep),
         "outliers": float(stats.poisson.sf(n_out - 1, mean_out)) if n_out else 1.0}
    return values, p, dof


def _summary(vals: dict, pvals: dict, n_in: list) -> dict:
    p_mean = {k: float(np.mean(v)) for k, v in pvals.items()}
    return {"values": {k: np.array(v) for k, v in vals.items()}, "p": p_mean, "rows_in": np.array(n_in),
            "ppc_chi2": float(np.mean(vals["chi2"])), "ppc_p": float(min(1.0, len(STATS) * min(p_mean.values())))}


def check_star(ev, stage: dict, i: int, *, n_draws: int = 4, n_rep: int = 200, rng=None, lsp: bool = True,
               pieces=None, exclude=None) -> dict:
    """Star i's checks (module docstring) with ``ev`` its ``CellEvaluator`` (``lsp_model`` when ``lsp``): per statistic
    its value at each draw and its p-value averaged over the draws; ``ppc_chi2`` and ``ppc_p`` for the stage's columns.
    ``pieces``: a grid star's cells (``posterior_z``). ``exclude``: a mask of the star's rows to leave out of a second
    reading, ``clean``, the same checks at the same draws on the other rows (DR4's common dimming,
    ``observations.common_dimming``: an instrument signature the first reading counts against the model); ``excluded``,
    how many rows it left out."""
    rng = np.random.default_rng(0) if rng is None else rng
    star = ev.star
    order = np.argsort(star.t, kind="stable")
    z, complete = posterior_z(stage, i, n_draws, rng, lsp, pieces)
    thetas, amps = draw_thetas(ev, z, complete, rng)
    f_low, f_high = bands(star.t)
    X = None if star.X is None or not np.size(star.X) else np.asarray(star.X, float).reshape(star.t.size, -1)
    clean_rows = None if exclude is None else order[~np.asarray(exclude, bool)[order]]
    readings = {"all": ({k: [] for k in STATS}, {k: [] for k in STATS}, [])}
    if clean_rows is not None:
        readings["clean"] = ({k: [] for k in STATS}, {k: [] for k in STATS}, [])
    for theta, amp in zip(thetas, amps, strict=True):
        a = at_theta(ev, theta, amp)
        for name, rows in (("all", order), ("clean", clean_rows)):
            if name not in readings:
                continue
            values, p, dof = _statistics(a, rows, star, X, f_low, f_high, rng, n_rep)
            vals, pvals, n_in = readings[name]
            for k in STATS:
                vals[k].append(float(values[k]))
                pvals[k].append(float(p[k]))
            n_in.append(dof)
    out = {**_summary(*readings["all"]), "complete": complete}
    if clean_rows is not None:
        out["clean"] = _summary(*readings["clean"])
        out["excluded"] = int(star.t.size - clean_rows.size)
    return out
