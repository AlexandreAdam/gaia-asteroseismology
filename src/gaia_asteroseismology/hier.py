"""
Hierarchical prior for single-star asteroseismology: model, EM, online EM, compression.

Per star n (log10 units throughout):
  latent physics     x_n = (m, l, tau) = (log M/Msun, log L/Lsun, log T/Tsun)
  population         m ~ N(mu_M, sigma_M^2);  l, tau broad (Gaia constrains them)
  scaling relations  y_n = (log nu_max, log Delta nu) = A x_n + b0 + f + e,  e ~ N(0, diag(s^2))
                     A = [[1, -1, 3.5], [0.5, -0.75, 3]]   (nu_max ~ M T^3.5 / L, Dnu ~ M^.5 T^3 / L^.75)
  Gaia               L_obs = l + N(0, sigma_L^2)  [outlier with prob eta: N(0, sigma_L^2 + sigma_out^2)]
                     T_obs = tau + N(0, sigma_T^2)
  anchors (few %)    M_obs = m + N(0, sigma_A^2)
  light curve        likelihood of y_n from the seismic-template GP, stored as a mixture of
                     components (weights w_p, means mu_p, covariances Sigma_p): either the full
                     (nu_max, Delta nu) grid or a compressed list of its K strongest modes.

Hyperparameters psi = (mu_M, sigma_M, f_nu, f_dnu, s_nu, s_dnu, eta).
Everything below the light-curve likelihood is linear-Gaussian, so the per-star marginal
likelihood and all EM expectations are closed form sums over components.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from .conventions import microhertz_to_per_day, per_day_to_microhertz
from .seismo import dnu_of_numax, freq_grid

LOG_NUMAX_SUN = np.log10(microhertz_to_per_day(3090.0))
LOG_DNU_SUN = np.log10(microhertz_to_per_day(135.1))
LOG_TSUN = np.log10(5777.0)
A = np.array([[1.0, -1.0, 3.5], [0.5, -0.75, 3.0]])
B0 = np.array([LOG_NUMAX_SUN, LOG_DNU_SUN])
SIG_L, SIG_OUT, SIG_T, SIG_A = 0.08, 0.5, 0.0085, 0.04
BROAD = 10.0
F_PRIOR = 0.1          # weak N(0, 0.1^2) prior on the scaling offsets (MAP-EM)
S_FLOOR = 0.003        # floor on the intrinsic scatters, which Gaia-quality L barely constrains


@dataclass
class Psi:
    mu_M: float
    sig_M: float
    f: np.ndarray      # (2,)
    s: np.ndarray      # (2,)
    eta: float

    def vec(self):
        return np.array([self.mu_M, self.sig_M, *self.f, *self.s, self.eta])

    @staticmethod
    def from_vec(v):
        return Psi(v[0], v[1], np.array(v[2:4]), np.array(v[4:6]), v[6])


NAMES = [r"$\mu_M$", r"$\sigma_M$", r"$f_\nu$", r"$f_{\Delta\nu}$", r"$s_\nu$", r"$s_{\Delta\nu}$", r"$\eta$"]


# ===================================================================== simulation of the physics layer
def simulate_physics(stars, rng, f_true=(0.05, -0.02), s_true=(0.015, 0.008), eta=0.05, anchor_frac=0.02):
    """Give each toy star physical parameters consistent with the hierarchical model.

    The light curves fix y = (log nu_max, log Dnu). Eliminating l from the two scaling relations
    leaves one constraint  w = y2 - 0.75 y1 - 0.375 tau - const = -0.25 m - 0.75 e1 + e2.
    We draw (m, e1, e2) from the model prior m ~ N(mu_M, sig_M^2), e ~ N(0, s^2) conditioned on
    that constraint (exact Gaussian conditioning), with mu_M and sig_M set so the model reproduces
    the observed distribution of w. Then l follows from the nu_max relation. The sample is
    therefore an exact draw of the generative model given the light curves.
    """
    nu = np.array([r["numax"] for r in stars])
    dnu = np.array([r["dnu"] for r in stars])
    N = nu.size
    y = np.stack([np.log10(nu), np.log10(dnu)], 1)
    logT = np.log10(4100.0) + 0.06 * np.log10(per_day_to_microhertz(nu)) + rng.normal(0, 0.006, N)
    tau = logT - LOG_TSUN
    f1, f2 = f_true
    s1, s2 = s_true
    w = (y[:, 1] - B0[1] - f2 - 3 * tau) - 0.75 * (y[:, 0] - B0[0] - f1 - 3.5 * tau)
    mu_M = -4 * w.mean()
    sig_M = np.sqrt(max((w.var() - 0.5625 * s1**2 - s2**2) / 0.0625, 1e-4))
    a = np.array([-0.25, -0.75, 1.0])
    Sig = np.diag([sig_M**2, s1**2, s2**2])
    v = np.stack([rng.normal(mu_M, sig_M, N), rng.normal(0, s1, N), rng.normal(0, s2, N)], 1)
    gain = Sig @ a / (a @ Sig @ a)
    v = v + np.outer(w - v @ a, gain)
    m, eps = v[:, 0], v[:, 1:]
    l = m + 3.5 * tau + B0[0] + f1 + eps[:, 0] - y[:, 0]
    out = rng.random(N) < eta
    L_obs = l + rng.normal(0, SIG_L, N) + out * rng.normal(0, SIG_OUT, N)
    T_obs = tau + rng.normal(0, SIG_T, N)
    anchor = rng.random(N) < anchor_frac
    M_obs = np.where(anchor, m + rng.normal(0, SIG_A, N), np.nan)
    truth = Psi(mu_M, sig_M, np.array(f_true, float), np.array(s_true, float), eta)
    phys = dict(m=m, l=l, tau=tau, eps=eps, out=out, L_obs=L_obs, T_obs=T_obs, anchor=anchor,
                M_obs=M_obs, logy=y)
    return phys, truth


# ===================================================================== light-curve likelihood components
def grid_components(r, factors):
    """Full (nu_max, Delta nu) grid as mixture components in (log nu, log Dnu) space."""
    fr = freq_grid(r["T"])
    L2 = r["L2"].astype(float)
    df = fr[1] - fr[0]
    dlc = np.log10(factors[1] / factors[0])
    dlnu = df / (fr * np.log(10))
    lw = L2 + np.log(dlnu)[:, None] + np.log(dlc)
    mu1 = np.broadcast_to(np.log10(fr)[:, None], L2.shape)
    mu2 = np.log10(dnu_of_numax(fr))[:, None] + np.log10(factors)[None, :]
    s11 = np.broadcast_to((dlnu**2 / 12)[:, None], L2.shape)
    s12 = 0.772 * s11
    s22 = dlc**2 / 12 + 0.772**2 * s11
    ok = np.isfinite(lw)
    return dict(lw=lw[ok], mu=np.stack([mu1[ok], mu2[ok]], 1),
                S=np.stack([s11[ok], s12[ok], s22[ok]], 1), inu=np.nonzero(ok)[0])


def compress(comp, K, core=None):
    """Keep the K strongest modes of the nu_max profile; each mode is moment-matched to a 2D Gaussian."""
    lw, mu, S, inu = comp["lw"], comp["mu"], comp["S"], comp["inu"]
    nf = inu.max() + 1
    prof = np.full(nf, -np.inf)
    np.logaddexp.at(prof, inu, lw)
    # basins between consecutive local minima of the profile
    pk = np.r_[False, (prof[1:-1] > prof[:-2]) & (prof[1:-1] >= prof[2:]), False]
    mins = np.r_[0, np.nonzero(np.r_[False, (prof[1:-1] <= prof[:-2]) & (prof[1:-1] < prof[2:]), False])[0], nf]
    basin = np.searchsorted(mins, inu, side="right") - 1
    nb = len(mins)
    Wl = np.full(nb, -np.inf)
    np.logaddexp.at(Wl, basin, lw)
    top = np.argsort(Wl)[::-1][:K]
    top = top[np.isfinite(Wl[top])]
    lws, mus, Ss = [], [], []
    for b in top:
        sel = basin == b
        if core is not None:              # moment-match only the peak of the basin (keep its total weight)
            sel = sel & (lw > lw[sel].max() - core)
        w = np.exp(lw[sel] - np.logaddexp.reduce(lw[sel]))
        mb = w @ mu[sel]
        d = mu[sel] - mb
        c11 = w @ (d[:, 0] ** 2) + w @ S[sel, 0]
        c12 = w @ (d[:, 0] * d[:, 1]) + w @ S[sel, 1]
        c22 = w @ (d[:, 1] ** 2) + w @ S[sel, 2]
        lws.append(Wl[b]); mus.append(mb); Ss.append([c11, c12, c22])
    return dict(lw=np.array(lws), mu=np.array(mus), S=np.array(Ss), inu=None)


def pad(comps):
    P = max(c["lw"].size for c in comps)
    B = len(comps)
    lw = np.full((B, P), -np.inf)
    mu = np.zeros((B, P, 2))
    S = np.tile(np.array([1e-6, 0.0, 1e-6]), (B, P, 1))
    for i, c in enumerate(comps):
        k = c["lw"].size
        lw[i, :k], mu[i, :k], S[i, :k] = c["lw"], c["mu"], c["S"]
    return lw, mu, S


# ===================================================================== E-step (batched)
def estep(psi, lw, mu, S, L_obs, T_obs, M_obs, want_post=False):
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
        CM11 = c11 * i11 + c12 * i12; CM12 = c11 * i12 + c12 * i22
        CM21 = c12 * i11 + c22 * i12; CM22 = c12 * i12 + c22 * i22
        V11 = c11 - (CM11 * c11 + CM12 * c12); V12 = c12 - (CM11 * c12 + CM12 * c22)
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


def mstep(stats_mean, n_stars):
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
    return Psi(mu_M, sig_M, f, np.sqrt(np.maximum(s2, S_FLOOR**2)), float(np.clip(Eo, 1e-4, 0.5)))


def batches(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def run_em(psi0, data, n_iter=40, chunk=200, tol=1e-4, verbose=False):
    """Full-batch EM. data: dict with padded lw, mu, S and Gaia arrays. Returns history."""
    psi = psi0
    N = data["lw"].shape[0]
    hist = [dict(psi=psi, logL=np.nan)]
    for it in range(n_iter):
        logZ, st = [], []
        for sl in batches(N, chunk):
            lz, s_ = estep(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                           data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
            logZ.append(lz); st.append(s_)
        logZ, st = np.concatenate(logZ), np.concatenate(st)
        hist[-1]["logL"] = log_posterior_psi(psi, logZ.sum())
        hist[-1]["passes"] = it
        psi = mstep(st.mean(0), N)
        hist.append(dict(psi=psi, logL=np.nan, passes=it + 1))
        if verbose:
            print(it, np.round(psi.vec(), 4), hist[-2]["logL"])
        if it > 2 and abs(hist[-2]["logL"] - hist[-3]["logL"]) < tol * N:
            break
    return hist


def to_theta(psi):
    """Unconstrained parametrisation used for acceleration and optimisation."""
    return np.array([psi.mu_M, np.log(psi.sig_M), *psi.f, *np.log(psi.s), np.log(psi.eta / (1 - psi.eta))])


def from_theta(th):
    return Psi(th[0], np.exp(th[1]), np.array(th[2:4]), np.exp(th[4:6]), 1 / (1 + np.exp(-th[6])))


def em_map(psi, data, chunk=200):
    """One EM update; returns (new psi, log marginal likelihood at the input psi)."""
    N = data["lw"].shape[0]
    logZ, st = [], []
    for sl in batches(N, chunk):
        lz, s_ = estep(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                       data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        logZ.append(lz); st.append(s_)
    st = np.concatenate(st)
    return mstep(st.mean(0), N), np.concatenate(logZ).sum()


def log_posterior_psi(psi, logL):
    """log L + log prior on psi (the weak N(0, F_PRIOR^2) on f used by the MAP M-step)."""
    return logL - 0.5 * np.sum(psi.f**2) / F_PRIOR**2


def run_squarem(psi0, data, n_iter=60, tol=1e-6, chunk=200):
    """SQUAREM-accelerated EM (Varadhan & Roland 2008, scheme S3). Each iteration = 3 EM maps.

    Returns a history of dicts with psi, log posterior and the cumulative number of EM maps
    (E-step passes over the data), so it can be compared with plain EM per pass.
    """
    th = to_theta(psi0)
    hist = []
    passes = 0
    for it in range(n_iter):
        p1, l0 = em_map(from_theta(th), data, chunk)
        th1 = to_theta(p1)
        p2, l1 = em_map(p1, data, chunk)
        th2 = to_theta(p2)
        passes += 2
        lp0 = log_posterior_psi(from_theta(th), l0)
        hist.append(dict(psi=from_theta(th), logL=lp0, passes=passes - 2))
        r, v = th1 - th, th2 - 2 * th1 + th
        alpha = -np.linalg.norm(r) / max(np.linalg.norm(v), 1e-300)
        alpha = min(alpha, -1.0)
        th_new = th - 2 * alpha * r + alpha**2 * v
        p3, l3 = em_map(from_theta(th_new), data, chunk)       # stabilising EM step
        passes += 1
        cand = to_theta(p3)
        if not np.isfinite(l3) or log_posterior_psi(from_theta(th_new), l3) < lp0:
            cand = th2                                         # fall back to two plain EM steps
        if np.max(np.abs(cand - th)) < tol:
            th = cand
            break
        th = cand
    p_final, lf = em_map(from_theta(th), data, chunk)
    hist.append(dict(psi=from_theta(th), logL=log_posterior_psi(from_theta(th), lf), passes=passes))
    return hist


DEGEN = np.array([1.0, 0.0, -1.0, -0.5, 0.0, 0.0, 0.0])   # (mu_M, sig_M, f_nu, f_dnu, ...) direction


def shift(psi, delta):
    return Psi.from_vec(psi.vec() + delta * DEGEN)


def px_step(psi, data, chunk=200):
    """Parameter-expanded update along the exact mass--offset degeneracy.

    Without anchors the likelihood is invariant under (mu_M + d, f_nu - d, f_dnu - d/2); only
    anchor stars and the prior on f depend on d, so the optimum along d is a cheap 1D problem.
    """
    from scipy.optimize import minimize_scalar
    idx = np.nonzero(np.isfinite(data["M_obs"]))[0]
    sub = {k: v[idx] for k, v in data.items()}

    def obj(d):
        q = shift(psi, d)
        lz, _ = estep(q, sub["lw"], sub["mu"], sub["S"], sub["L_obs"], sub["T_obs"], sub["M_obs"])
        return -(lz.sum() - 0.5 * np.sum(q.f**2) / F_PRIOR**2)

    if idx.size == 0:       # no anchors: only the f prior sets d (minimise |f|^2 along the line)
        f, g = psi.f, DEGEN[2:4]
        return shift(psi, -(f @ g) / (g @ g))
    res = minimize_scalar(obj, bounds=(-0.5, 0.5), method="bounded", options=dict(xatol=1e-7))
    return shift(psi, res.x)


def run_px_em(psi0, data, n_iter=200, tol=1e-6, chunk=200):
    """EM with a parameter-expansion step along the degeneracy after every M-step."""
    psi = psi0
    hist = []
    for it in range(n_iter):
        new, l0 = em_map(psi, data, chunk)
        hist.append(dict(psi=psi, logL=log_posterior_psi(psi, l0), passes=it))
        new = px_step(new, data, chunk)
        if np.max(np.abs(to_theta(new) - to_theta(psi))) < tol:
            psi = new
            break
        psi = new
    _, lf = em_map(psi, data, chunk)
    hist.append(dict(psi=psi, logL=log_posterior_psi(psi, lf), passes=len(hist)))
    return hist


def grad_theta(psi, stats_sum, n_stars):
    """Exact gradient of the log posterior w.r.t. the unconstrained theta (Fisher identity):
    the expected complete-data score under the E-step posterior."""
    Em, Em2, Ed1, Ed2, Ed12, Ed22, Eo = stats_sum
    N = n_stars
    mu, sg = psi.mu_M, psi.sig_M
    g = np.zeros(7)
    g[0] = (Em - N * mu) / sg**2
    g[1] = (Em2 - 2 * mu * Em + N * mu**2) / sg**2 - N
    for i, (Ed, Ed2_) in enumerate(((Ed1, Ed12), (Ed2, Ed22))):
        f, s2 = psi.f[i], psi.s[i] ** 2
        g[2 + i] = (Ed - N * f) / s2 - f / F_PRIOR**2
        g[4 + i] = (Ed2_ - 2 * f * Ed + N * f**2) / s2 - N
    g[6] = Eo - N * psi.eta
    return g


def value_and_grad(th, data, chunk=200):
    psi = from_theta(th)
    N = data["lw"].shape[0]
    tot, st = 0.0, np.zeros(7)
    for sl in batches(N, chunk):
        lz, s_ = estep(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                       data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        tot += lz.sum(); st += s_.sum(0)
    return log_posterior_psi(psi, tot), grad_theta(psi, st, N)


# same constraints as the EM M-step: scatters floored at S_FLOOR, sigma_M >= 0.005
BOUNDS_LO = np.array([-np.inf, np.log(0.005), -np.inf, -np.inf, np.log(S_FLOOR), np.log(S_FLOOR), -np.inf])
THETA_BOUNDS = [(None if np.isinf(lo) else lo, None) for lo in BOUNDS_LO]


def run_lbfgs(psi0, data, maxiter=200, chunk=200):
    """L-BFGS on the exact log posterior; each function call is one E-step pass."""
    from scipy.optimize import minimize
    hist = []

    def f(th):
        v, g = value_and_grad(th, data, chunk)
        hist.append(dict(psi=from_theta(th), logL=v, passes=len(hist)))
        return -v, -g

    res = minimize(f, np.maximum(to_theta(psi0), BOUNDS_LO), jac=True, method="L-BFGS-B", bounds=THETA_BOUNDS,
                   options=dict(maxiter=maxiter, gtol=1e-6, ftol=1e-12))
    return hist, from_theta(res.x), res


def run_online_em(psi0, data, batch, n_visits, kappa=0.6, t0=2, rng=None):
    """Online EM (Cappe & Moulines 2009): stochastic approximation of the sufficient statistics."""
    rng = np.random.default_rng(rng)
    N = data["lw"].shape[0]
    psi, S_run = psi0, None
    out = []
    seen, t = 0, 0
    while seen < n_visits:
        idx = rng.choice(N, batch, replace=False)
        _, st = estep(psi, data["lw"][idx], data["mu"][idx], data["S"][idx],
                      data["L_obs"][idx], data["T_obs"][idx], data["M_obs"][idx])
        rho = 1.0 if S_run is None else (t + t0) ** -kappa
        S_run = st.mean(0) if S_run is None else (1 - rho) * S_run + rho * st.mean(0)
        psi = mstep(S_run, N)
        seen += batch; t += 1
        out.append((seen, psi))
    return out


def log_marginal(psi, data, chunk=400):
    tot = 0.0
    N = data["lw"].shape[0]
    for sl in batches(N, chunk):
        lz, _ = estep(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                      data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        tot += lz.sum()
    return tot


def prior_psi(kind, truth=None):
    """Reference priors expressed in the same model."""
    if kind == "naive":     # M = 1.2 Msun, exact scaling relations, ~0.1 dex, no outliers
        return Psi(np.log10(1.2), 0.03, np.zeros(2), np.array([0.05, 0.05]), 1e-6)
    if kind == "flat":      # effectively no prior on (nu_max, Dnu)
        return Psi(0.0, 3.0, np.zeros(2), np.array([3.0, 3.0]), 1e-6)
    if kind == "oracle":
        return truth
    raise ValueError(kind)
