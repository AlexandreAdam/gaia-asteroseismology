"""Expectation–maximisation for the hierarchical model, and its accelerated and online variants.

E-step (``e_step``): for each star, the latent variables are Gaussian given a light-curve
component p and the outlier flag z, so the responsibilities r_{pz} and the expected sufficient
statistics (E m, E m², E f-residuals and their squares, P(outlier)) are closed form. The same
pass returns the per-star log marginal likelihood log Z_n(ψ).

M-step (``m_step``): MAP update of ψ from the mean sufficient statistics, with the
N(0, F_PRIOR²) prior on f shrinking the offsets, s floored at S_FLOOR and η clipped to
[10⁻⁴, 0.5].

Variants, compared per pass over the data in study 06:
* ``run_em``          plain EM;
* ``run_squarem``     SQUAREM extrapolation (Varadhan & Roland 2008, scheme S3);
* ``run_px_em``       parameter expansion along the mass–offset degeneracy;
* ``run_online_em``   stochastic approximation of the statistics (Cappé & Moulines 2009).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``psi``             ψ           hyperparameters (``Hyperparameters``)
``lw, mu, S``       w, μ, Σ     padded mixture components, shapes (B, P), (B, P, 2), (B, P, 3)
``L_obs``           L_obs       Gaia log luminosity
``T_obs``           T_obs       Gaia log temperature
``M_obs``           M_obs       anchor log mass (NaN when absent)
``logZ``            log Z_n     per-star log marginal likelihood
``stats``           —           expected sufficient statistics (B, 7)
``kappa``, ``t0``   κ, t₀       online-EM step size ρ_t = (t + t₀)^−κ
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Population inference" (to be written in M6).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .hierarchical_model import (
    BROAD,
    DEGENERATE_DIRECTION,
    F_PRIOR,
    S_FLOOR,
    SIG_A,
    SIG_L,
    SIG_OUT,
    SIG_T,
    Hyperparameters,
    from_theta,
    log_posterior,
    shift_along_degeneracy,
    to_theta,
)
from .scaling_relations import B0, A


def e_step(psi, lw, mu, S, L_obs, T_obs, M_obs, want_post=False):
    """Responsibilities and expected sufficient statistics for a batch of stars.

    lw, mu, S: (B, P), (B, P, 2), (B, P, 3) padded components. Returns per-star log marginal
    likelihood, sufficient statistics (B, 7): E m, E m^2, E d1, E d2, E d1^2, E d2^2, P(outlier),
    and optionally the posterior weights over (P,) summed over the outlier flag.
    """
    B = lw.shape[0]
    anch = np.isfinite(M_obs)
    Mo = np.where(anch, M_obs, 0.0)
    Sdiag = psi.s**2
    logpis = [np.log1p(-psi.eta + 1e-300), np.log(psi.eta + 1e-300)]
    lr_all, stats_z = [], []
    for z, sL2 in enumerate([SIG_L**2, SIG_L**2 + SIG_OUT**2]):
        lam = np.stack([1 / psi.sig_M**2 + anch / SIG_A**2,
                        np.full(B, 1 / BROAD**2 + 1 / sL2), np.full(B, 1 / BROAD**2 + 1 / SIG_T**2)], 1)
        mux = np.stack([(psi.mu_M / psi.sig_M**2 + anch * Mo / SIG_A**2), L_obs / sL2, T_obs / SIG_T**2], 1) / lam
        Px = 1 / lam                                           # (B, 3) diagonal
        mz = mux @ A.T + B0 + psi.f                            # (B, 2)
        C = np.einsum("ij,bj,kj->bik", A, Px, A) + np.diag(Sdiag)  # (B, 2, 2)
        c11, c12, c22 = C[:, 0, 0, None], C[:, 0, 1, None], C[:, 1, 1, None]
        m11, m12, m22 = c11 + S[..., 0], c12 + S[..., 1], c22 + S[..., 2]
        det = m11 * m22 - m12**2
        d1, d2 = mu[..., 0] - mz[:, 0, None], mu[..., 1] - mz[:, 1, None]
        q = (m22 * d1**2 - 2 * m12 * d1 * d2 + m11 * d2**2) / det
        # evidence of the Gaia / anchor measurements themselves (they enter the marginal likelihood)
        ev = (-0.5 * L_obs**2 / (BROAD**2 + sL2) - 0.5 * np.log(2 * np.pi * (BROAD**2 + sL2))
              - 0.5 * T_obs**2 / (BROAD**2 + SIG_T**2) - 0.5 * np.log(2 * np.pi * (BROAD**2 + SIG_T**2)))
        vA = psi.sig_M**2 + SIG_A**2
        ev = ev + anch * (-0.5 * (Mo - psi.mu_M) ** 2 / vA - 0.5 * np.log(2 * np.pi * vA))
        lr = lw + logpis[z] + ev[:, None] - 0.5 * (q + np.log(det)) - np.log(2 * np.pi)
        lr_all.append(lr)
        # M^-1 delta, then g = C M^-1 delta
        a1, a2 = (m22 * d1 - m12 * d2) / det, (-m12 * d1 + m11 * d2) / det
        g1, g2 = c11 * a1 + c12 * a2, c12 * a1 + c22 * a2
        # V = C - C M^-1 C (per component)
        i11, i12, i22 = m22 / det, -m12 / det, m11 / det
        CM11 = c11 * i11 + c12 * i12
        CM12 = c11 * i12 + c12 * i22
        CM21 = c12 * i11 + c22 * i12
        CM22 = c12 * i12 + c22 * i22
        V11 = c11 - (CM11 * c11 + CM12 * c12)
        V12 = c12 - (CM11 * c12 + CM12 * c22)
        V22 = c22 - (CM21 * c12 + CM22 * c22)
        Ci = np.linalg.inv(C)
        K = np.einsum("bi,ji,bjk->bik", Px, A, Ci)             # (B, 3, 2)
        AK = np.einsum("ij,bjk->bik", A, K)                    # (B, 2, 2)
        IAK = np.eye(2) - AK
        # E m and Var m
        Em = mux[:, 0, None] + K[:, 0, 0, None] * g1 + K[:, 0, 1, None] * g2
        KA = np.einsum("bij,jk->bik", K, A)
        PKAP = Px * (1 - np.einsum("bii->bi", KA))                # diag of P - K A P
        Vm = PKAP[:, 0, None] + (K[:, 0, 0, None] ** 2 * V11 + 2 * K[:, 0, 0, None] * K[:, 0, 1, None] * V12
                                 + K[:, 0, 1, None] ** 2 * V22)
        # E d and Var d (diagonal)
        Ed1 = psi.f[0] + IAK[:, 0, 0, None] * g1 + IAK[:, 0, 1, None] * g2
        Ed2 = psi.f[1] + IAK[:, 1, 0, None] * g1 + IAK[:, 1, 1, None] * g2
        Pc = np.einsum("bij,jk,bk->bik", K, A, Px)
        Pfull = np.einsum("bi,ij->bij", Px, np.eye(3)) - Pc
        APA = np.einsum("ij,bjk,lk->bil", A, Pfull, A)
        Vd1 = (IAK[:, 0, 0, None] ** 2 * V11 + 2 * IAK[:, 0, 0, None] * IAK[:, 0, 1, None] * V12
               + IAK[:, 0, 1, None] ** 2 * V22) + APA[:, 0, 0, None]
        Vd2 = (IAK[:, 1, 0, None] ** 2 * V11 + 2 * IAK[:, 1, 0, None] * IAK[:, 1, 1, None] * V12
               + IAK[:, 1, 1, None] ** 2 * V22) + APA[:, 1, 1, None]
        stats_z.append(np.stack([Em, Vm + Em**2, Ed1, Ed2, Vd1 + Ed1**2, Vd2 + Ed2**2], -1))
    lr_all = np.stack(lr_all, 0)                               # (2, B, P)
    logZ = logsumexp(lr_all.reshape(2, B, -1).transpose(1, 0, 2).reshape(B, -1), axis=1)
    r = np.exp(lr_all - logZ[None, :, None])                   # (2, B, P)
    st = np.einsum("zbp,zbpk->bk", r, np.stack(stats_z, 0))
    st = np.concatenate([st, r[1].sum(1, keepdims=True)], 1)
    if want_post:
        return logZ, st, r.sum(0)
    return logZ, st


def m_step(stats_mean, n_stars):
    """MAP M-step from mean sufficient statistics (7,)."""
    Em, Em2, Ed1, Ed2, Ed12, Ed22, Eo = stats_mean
    mu_M = Em
    sig_M = np.sqrt(max(Em2 - Em**2, 1e-6))
    # f: Gaussian likelihood (variance s^2/N per star) times N(0, F_PRIOR^2) -- use the current s estimate
    s2_ml = np.array([Ed12 - Ed1**2, Ed22 - Ed2**2])
    f_ml = np.array([Ed1, Ed2])
    shrink = (n_stars / np.maximum(s2_ml, 1e-8)) / (n_stars / np.maximum(s2_ml, 1e-8) + 1 / F_PRIOR**2)
    f = f_ml * shrink
    s2 = np.array([Ed12, Ed22]) - 2 * f * f_ml + f**2
    return Hyperparameters(mu_M, sig_M, f, np.sqrt(np.maximum(s2, S_FLOOR**2)), float(np.clip(Eo, 1e-4, 0.5)))


def batch_slices(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def run_em(psi0, data, n_iter=40, chunk=200, tol=1e-4, verbose=False):
    """Full-batch EM. data: dict with padded lw, mu, S and Gaia arrays. Returns history."""
    psi = psi0
    N = data["lw"].shape[0]
    hist = [dict(psi=psi, logL=np.nan)]
    for it in range(n_iter):
        logZ, st = [], []
        for sl in batch_slices(N, chunk):
            lz, s_ = e_step(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                           data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
            logZ.append(lz)
            st.append(s_)
        logZ, st = np.concatenate(logZ), np.concatenate(st)
        hist[-1]["logL"] = log_posterior(psi, logZ.sum())
        hist[-1]["passes"] = it
        psi = m_step(st.mean(0), N)
        hist.append(dict(psi=psi, logL=np.nan, passes=it + 1))
        if verbose:
            print(it, np.round(psi.vec(), 4), hist[-2]["logL"])
        if it > 2 and abs(hist[-2]["logL"] - hist[-3]["logL"]) < tol * N:
            break
    return hist


def em_update(psi, data, chunk=200):
    """One EM update; returns (new psi, log marginal likelihood at the input psi)."""
    N = data["lw"].shape[0]
    logZ, st = [], []
    for sl in batch_slices(N, chunk):
        lz, s_ = e_step(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                       data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        logZ.append(lz)
        st.append(s_)
    st = np.concatenate(st)
    return m_step(st.mean(0), N), np.concatenate(logZ).sum()


def run_squarem(psi0, data, n_iter=60, tol=1e-6, chunk=200):
    """SQUAREM-accelerated EM (Varadhan & Roland 2008, scheme S3). Each iteration = 3 EM maps.

    Returns a history of dicts with psi, log posterior and the cumulative number of EM maps
    (E-step passes over the data), so it can be compared with plain EM per pass.
    """
    th = to_theta(psi0)
    hist = []
    passes = 0
    for _ in range(n_iter):
        p1, l0 = em_update(from_theta(th), data, chunk)
        th1 = to_theta(p1)
        p2, l1 = em_update(p1, data, chunk)
        th2 = to_theta(p2)
        passes += 2
        lp0 = log_posterior(from_theta(th), l0)
        hist.append(dict(psi=from_theta(th), logL=lp0, passes=passes - 2))
        r, v = th1 - th, th2 - 2 * th1 + th
        alpha = -np.linalg.norm(r) / max(np.linalg.norm(v), 1e-300)
        alpha = min(alpha, -1.0)
        th_new = th - 2 * alpha * r + alpha**2 * v
        p3, l3 = em_update(from_theta(th_new), data, chunk)       # stabilising EM step
        passes += 1
        cand = to_theta(p3)
        if not np.isfinite(l3) or log_posterior(from_theta(th_new), l3) < lp0:
            cand = th2                                         # fall back to two plain EM steps
        if np.max(np.abs(cand - th)) < tol:
            th = cand
            break
        th = cand
    p_final, lf = em_update(from_theta(th), data, chunk)
    hist.append(dict(psi=from_theta(th), logL=log_posterior(from_theta(th), lf), passes=passes))
    return hist


def px_step(psi, data, chunk=200):
    """Parameter-expanded update along the exact mass--offset degeneracy.

    Without anchors the likelihood is invariant under (mu_M + d, f_nu - d, f_dnu - d/2); only
    anchor stars and the prior on f depend on d, so the optimum along d is a cheap 1D problem.
    """
    from scipy.optimize import minimize_scalar
    idx = np.nonzero(np.isfinite(data["M_obs"]))[0]
    sub = {k: v[idx] for k, v in data.items()}

    def obj(d):
        q = shift_along_degeneracy(psi, d)
        lz, _ = e_step(q, sub["lw"], sub["mu"], sub["S"], sub["L_obs"], sub["T_obs"], sub["M_obs"])
        return -(lz.sum() - 0.5 * np.sum(q.f**2) / F_PRIOR**2)

    if idx.size == 0:       # no anchors: only the f prior sets d (minimise |f|^2 along the line)
        f, g = psi.f, DEGENERATE_DIRECTION[2:4]
        return shift_along_degeneracy(psi, -(f @ g) / (g @ g))
    res = minimize_scalar(obj, bounds=(-0.5, 0.5), method="bounded", options=dict(xatol=1e-7))
    return shift_along_degeneracy(psi, res.x)


def run_px_em(psi0, data, n_iter=200, tol=1e-6, chunk=200):
    """EM with a parameter-expansion step along the degeneracy after every M-step."""
    psi = psi0
    hist = []
    for it in range(n_iter):
        new, l0 = em_update(psi, data, chunk)
        hist.append(dict(psi=psi, logL=log_posterior(psi, l0), passes=it))
        new = px_step(new, data, chunk)
        if np.max(np.abs(to_theta(new) - to_theta(psi))) < tol:
            psi = new
            break
        psi = new
    _, lf = em_update(psi, data, chunk)
    hist.append(dict(psi=psi, logL=log_posterior(psi, lf), passes=len(hist)))
    return hist


def run_online_em(psi0, data, batch, n_visits, kappa=0.6, t0=2, rng=None):
    """Online EM (Cappe & Moulines 2009): stochastic approximation of the sufficient statistics."""
    rng = np.random.default_rng(rng)
    N = data["lw"].shape[0]
    psi, S_run = psi0, None
    out = []
    seen, t = 0, 0
    while seen < n_visits:
        idx = rng.choice(N, batch, replace=False)
        _, st = e_step(psi, data["lw"][idx], data["mu"][idx], data["S"][idx],
                      data["L_obs"][idx], data["T_obs"][idx], data["M_obs"][idx])
        rho = 1.0 if S_run is None else (t + t0) ** -kappa
        S_run = st.mean(0) if S_run is None else (1 - rho) * S_run + rho * st.mean(0)
        psi = m_step(S_run, N)
        seen += batch
        t += 1
        out.append((seen, psi))
    return out


def log_marginal_likelihood(psi, data, chunk=400):
    tot = 0.0
    N = data["lw"].shape[0]
    for sl in batch_slices(N, chunk):
        lz, _ = e_step(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                      data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        tot += lz.sum()
    return tot
