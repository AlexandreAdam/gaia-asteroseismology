"""The quiet stars' noise model v5 fitted by each star's own likelihood (2026-12-09; PLAN T1.31 (0) (iii), T1.34 (1);
DR4 book, "The refit v5"; design ``noise_pipeline.md``, "The per-star fit").

The pair fit (``noise_parts.fit_v5``) pools pairs of epochs in a Student-t; its calibration as each star's likelihood
(``instrument_kernel.star_calibration``, ``dr4-noise-v5-calibrate-v0``) found a typical star quieter than the pairs'
variance, a spread of noise levels between stars narrower than the pairs' ν implies, and ~1 % of the quiet stars not
quiet at all. Here the same terms are fitted to the stars themselves. Star k's epochs y_k (n_k of them) are, in a
G bin,

    y_k | λ_k, μ_k ~ N(μ_k 1, λ_k S_k(θ)),   S_k(θ) = C_noise(θ; t_k, σ_k) + 2τ_o² f_k f_kᵀ   (``instrument_kernel``),
    λ_k ~ (1 − w) · c Inv-Gamma(ν/2, ν/2) + w · c_o Inv-Gamma(ν_o/2, ν_o/2),      c = (ν − 2)/ν,

f_k the second field's column, and the star's mean μ_k given a flat prior. Integrated over μ_k (a restricted
likelihood: the mean must not scale with λ, or its direction, which no datum constrains, pulls every λ_k down) and
then over λ_k, each class is a multivariate Student-t in d_k = n_k − 1 dimensions, exactly:

    log p(y_k) = log[(1 − w) T(M_k, d_k; ν, c) + w T(M_k, d_k; ν_o, c_o)] − ½ (log|S_k| + log 1ᵀS_k⁻¹1),
    log T(M, d; ν, c) = log Γ((ν + d)/2) − log Γ(ν/2) − (d/2) log(ν π c) − ((ν + d)/2) log(1 + M/(ν c)),
    M_k = y_kᵀ Π_k y_k,     Π_k = S_k⁻¹ − S_k⁻¹ 1 1ᵀ S_k⁻¹ / (1ᵀ S_k⁻¹ 1)

(the t of the contrasts Kᵀy, Kᵀ1 = 0, KᵀK = I, times n^{−1/2}, which cancels). M_k and the determinant term are blind
to any constant added to S_k, so the drift's constant part drops out. The core class has E[λ] = 1, so θ keeps the
pair fit's meaning (the population's mean covariance); ν is the stars' spread of noise levels, w the share of stars
that are not quiet (variables, blends) and c_o their scale. One Cholesky per star gives the two; the gradient in θ is

    ∂ log p(y_k)/∂θ = Σ_ij A_k,ij ∂S_k,ij/∂θ,     A_k = ½ G_k β_k β_kᵀ − ½ Π_k,    β_k = Π_k y_k,
    G_k = (1 − r_k) (ν + d_k)/(ν c + M_k) + r_k (ν_o + d_k)/(ν_o c_o + M_k),

r_k the star's probability of the outlier class. The stars are independent given θ, so the fit is a likelihood and
its errors the sandwich H⁻¹ J H⁻¹ (H the Hessian of −Σ log p, J = Σ_k g_k g_kᵀ of the per-star gradients), which
stays right if the model is somewhat wrong; this replaces the pair fit's bootstrap.

**Held-out checks** (``evaluate``): each star's probability integral transform, exact under the model,

    u_k = (1 − w) F_{d_k, ν}(M_k/(d_k c)) + w F_{d_k, ν_o}(M_k/(d_k c_o)),     F the F distribution's CDF,

uniform if the model is right (its deciles and Kolmogorov–Smirnov distance); its log likelihood beside the pair
fit's θ in the same form; and its core stars' pairs' z = d/√(λ̄_k V) by lag, λ̄_k = c (ν + M_k/c)/(ν + d_k − 2) the
star's posterior mean scale, V ``noise_parts.pair_variance``'s.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           a v5 θ (``noise_parts.NAMES_V5``), relative flux and days
``nu``              ν           the core class's degrees of freedom (the stars' spread of noise levels)
``w``               w           the share of stars in the outlier class
``c_out``           c_o         the outlier class's scale
``NU_OUT``          ν_o         the outlier class's degrees of freedom
``logdet``          —           log|S_k| + log 1ᵀS_k⁻¹1, the restricted determinant
``d``               d_k         n_k − 1, the star's contrasts
``m``               M_k         yᵀΠy
``r_out``           r_k         the star's probability of the outlier class
``lam_post``        λ̄_k         the star's posterior mean scale (core class)
``pit``             u_k         the star's probability integral transform
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "The refit v5"; design noise_pipeline.md, "The per-star fit".
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from . import instrument_kernel as ik
from . import noise_parts as npt

NU_OUT = 3.0              # ν_o: the outlier class's tail
CHUNK = 128               # stars per batch at most (sorted by epochs, padded to the batch's longest)
CHUNK_CELLS = 128 * 120 ** 2   # B N² at most per batch: ~15 MB an array
FREE = ("s", "j", "kappa_w", "ell_w", "drift", "tau_o", "white_big", "kappa_e1", "kappa_e2", "ell_e")
FREE_R = ("kappa_r", "ell_r")
BOUNDS = {"s": (0.05, 50.0), "j": (1e-6, 0.05), "kappa_w": (1e-6, 0.05), "ell_w": npt.ELL_W_RANGE,
          "drift": (1e-15, 1e-6), "tau_o": (1e-6, 0.05), "white_big": (1e-6, 0.05), "kappa_e1": (1e-6, 0.05),
          "kappa_e2": (1e-6, 0.05), "ell_e": npt.ELL_E_RANGE, "kappa_r": (1e-6, 0.05), "ell_r": npt.ELL_R_RANGE}
EXTRA_BOUNDS = ((np.log(0.5), np.log(200.0)), (-12.0, 0.0), (np.log(1.5), np.log(1e7)))   # ln(ν − 2), logit w, ln c_o


class Chunk:
    """A batch of stars padded to its longest: times' distances, masks and per-epoch columns (B, N)."""

    def __init__(self, stars: list, index):
        self.index = np.asarray(index)
        n = np.array([len(stars[i]["t"]) for i in index])
        B, N = len(index), int(n.max())
        self.n = n.astype(float)
        self.v = np.zeros((B, N))
        self.y, self.sig2 = np.zeros((B, N)), np.ones((B, N))
        self.e1, self.e2, self.b1, self.b2, self.f2 = (np.zeros((B, N)) for _ in range(5))
        self.tau = np.zeros((B, N, N))
        for a, i in enumerate(index):
            s = stars[i]
            k = len(s["t"])
            X = ik.epoch_inputs(s["t"], s["sigma"], s["fov"])
            fov = np.asarray(s["fov"], int)
            self.v[a, :k] = 1.0
            self.y[a, :k] = s["y"]
            self.sig2[a, :k] = np.asarray(s["sigma"], float) ** 2
            self.e1[a, :k], self.e2[a, :k] = X.early_1, X.early_2
            self.b1[a, :k], self.b2[a, :k] = X.big_1, X.big_2
            if (fov == 1).any() and (fov == 2).any():
                self.f2[a, :k] = (fov == 2).astype(float)
            t = np.asarray(s["t"], float)
            self.tau[a, :k, :k] = np.abs(t[:, None] - t[None, :])
        self.vv = self.v[:, :, None] * self.v[:, None, :]
        self.ed = np.exp(-self.tau / ik.DRIFT_MEMORY)
        self.diag = np.arange(N)


def chunks(stars: list, size: int = CHUNK, budget: float = CHUNK_CELLS) -> list:
    """The stars in batches by number of epochs: at most ``size`` stars and B N² ≤ ``budget`` a batch (memory)."""
    n = np.array([len(s["t"]) for s in stars])
    order = np.argsort(n, kind="stable")
    out, cur = [], []
    for i in order:
        if cur and (len(cur) >= size or (len(cur) + 1) * n[i] ** 2 > budget):
            out.append(Chunk(stars, cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(Chunk(stars, cur))
    return out


def _outer(a, b=None):
    b = a if b is None else b
    return a[:, :, None] * b[:, None, :]


def _cov(th: dict, ch: Chunk, with_r: bool):
    """S for every star of the chunk (padding: identity), and the kernels reused by the gradient."""
    Kw = np.exp(-ch.tau / th["ell_w"])
    Ke = np.exp(-ch.tau / th["ell_e"])
    e = th["kappa_e1"] * ch.e1 + th["kappa_e2"] * ch.e2
    S = (th["kappa_w"] ** 2 * Kw + th["drift"] * ik.DRIFT_MEMORY * ch.ed + _outer(e) * Ke
         + 2 * th["tau_o"] ** 2 * _outer(ch.f2))
    Kr = None
    if with_r:
        Kr = np.exp(-ch.tau / th["ell_r"])
        S = S + th["kappa_r"] ** 2 * (_outer(ch.b1) + _outer(ch.b2)) * Kr
    S = S * ch.vv
    d = th["s"] * ch.sig2 + th["j"] ** 2 + th["white_big"] ** 2 * (ch.b1 + ch.b2)
    S[:, ch.diag, ch.diag] += d * ch.v + (1.0 - ch.v)
    return S, {"w": Kw, "e": Ke, "r": Kr, "e_amp": e}


def _dS_dot(name: str, A, th: dict, ch: Chunk, K: dict):
    """Σ_ij A_ij ∂S_ij/∂(ln θ_name), per star."""
    if name == "s":
        return th["s"] * np.einsum("bii,bi->b", A, ch.sig2 * ch.v)
    if name == "j":
        return 2 * th["j"] ** 2 * np.einsum("bii,bi->b", A, ch.v)
    if name == "white_big":
        return 2 * th["white_big"] ** 2 * np.einsum("bii,bi->b", A, (ch.b1 + ch.b2) * ch.v)
    if name == "kappa_w":
        return 2 * th["kappa_w"] ** 2 * np.sum(A * K["w"] * ch.vv, axis=(1, 2))
    if name == "ell_w":
        return th["kappa_w"] ** 2 * np.sum(A * K["w"] * ch.tau / th["ell_w"] * ch.vv, axis=(1, 2))
    if name == "drift":
        return th["drift"] * ik.DRIFT_MEMORY * np.sum(A * ch.ed * ch.vv, axis=(1, 2))
    if name == "tau_o":
        return 4 * th["tau_o"] ** 2 * np.einsum("bij,bi,bj->b", A, ch.f2, ch.f2)
    if name in ("kappa_e1", "kappa_e2"):
        m = ch.e1 if name == "kappa_e1" else ch.e2
        AK = A * K["e"]
        return 2 * th[name] * np.einsum("bij,bi,bj->b", AK, m, K["e_amp"])
    if name == "ell_e":
        return np.einsum("bij,bi,bj->b", A * K["e"] * ch.tau / th["ell_e"], K["e_amp"], K["e_amp"])
    if name in ("kappa_r", "ell_r"):
        f = 2 * th["kappa_r"] ** 2 if name == "kappa_r" else th["kappa_r"] ** 2
        AK = A * K["r"] * (1.0 if name == "kappa_r" else ch.tau / th["ell_r"])
        return f * (np.einsum("bij,bi,bj->b", AK, ch.b1, ch.b1) + np.einsum("bij,bi,bj->b", AK, ch.b2, ch.b2))
    raise KeyError(name)


def log_t(m, n, nu, c):
    """log T(M, n; ν, c) (module docstring), without −½ log|S|."""
    return (gammaln((nu + n) / 2) - gammaln(nu / 2) - n / 2 * np.log(nu * np.pi * c)
            - (nu + n) / 2 * np.log1p(m / (nu * c)))


def star_loglike(logdet, m, n, nu, w, c_out):
    """Each star's log p(y_k) and its outlier probability r_k (module docstring); ``n`` its contrasts d_k."""
    c = (nu - 2) / nu
    a = np.log1p(-w) + log_t(m, n, nu, c) if w < 1 else np.full(np.shape(m), -np.inf)
    b = np.log(w) + log_t(m, n, NU_OUT, c_out) if w > 0 else np.full(np.shape(m), -np.inf)
    lp = np.logaddexp(a, b)
    return lp - 0.5 * logdet, np.exp(b - lp)


def _unpack(x, names):
    th = {k: float(np.exp(v)) for k, v in zip(names, x[:len(names)], strict=True)}
    nu = 2.0 + float(np.exp(x[len(names)]))
    w = float(1 / (1 + np.exp(-x[len(names) + 1])))
    c_out = float(np.exp(x[len(names) + 2]))
    return th, nu, w, c_out


def _complete(th: dict, with_r: bool, nu: float) -> dict:
    out = {k: th.get(k, 0.0) for k in npt.NAMES_V5}
    out["nu"] = nu
    if not with_r:
        out["kappa_r"], out["ell_r"] = 0.0, 1.0
    out["model"] = "v5"
    return out


def _pass(x, names, chs, with_r, per_star=False):
    """−Σ log p and its gradient in x (θ's logs, then ln(ν − 2), logit w, ln c_o); with ``per_star``, each star's
    log p and gradient too (rows in the chunks' order) and the quantities ``evaluate`` reads."""
    th, nu, w, c_out = _unpack(x, names)
    c = (nu - 2) / nu
    f, g = 0.0, np.zeros(x.size)
    rows = []
    for ch in chs:
        S, K = _cov(th, ch, with_r)
        L = np.linalg.cholesky(S)
        logdet = 2 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
        Sinv = np.linalg.inv(S)
        u = np.einsum("bij,bj->bi", Sinv, ch.v)
        s1 = np.einsum("bi,bi->b", u, ch.v)
        Pi = Sinv - _outer(u) / s1[:, None, None]
        beta = np.einsum("bij,bj->bi", Pi, ch.y)
        m = np.einsum("bi,bi->b", beta, ch.y)
        logdet = logdet + np.log(s1)
        d = ch.n - 1
        lp, r = star_loglike(logdet, m, d, nu, w, c_out)
        G = (1 - r) * (nu + d) / (nu * c + m) + r * (NU_OUT + d) / (NU_OUT * c_out + m)
        A = 0.5 * G[:, None, None] * _outer(beta) - 0.5 * Pi
        gk = np.column_stack([_dS_dot(k, A, th, ch, K) for k in names])
        ge = np.zeros((ch.n.size, 3))
        for j in range(3):
            h = 1e-5
            xp, xm = x.copy(), x.copy()
            xp[len(names) + j] += h
            xm[len(names) + j] -= h
            _, nup, wp, cp = _unpack(xp, names)
            _, num, wm, cm = _unpack(xm, names)
            ge[:, j] = (star_loglike(logdet, m, d, nup, wp, cp)[0]
                        - star_loglike(logdet, m, d, num, wm, cm)[0]) / (2 * h)
        f -= float(lp.sum())
        g[:len(names)] -= gk.sum(axis=0)
        g[len(names):] -= ge.sum(axis=0)
        if per_star:
            rows.append({"index": ch.index, "lp": lp, "grad": np.column_stack([gk, ge]), "logdet": logdet, "m": m,
                         "n": ch.n, "r": r})
    return (f, g, rows) if per_star else (f, g)


def _start(theta0: dict, names, nu0: float, w0: float, c0: float):
    x, lo, hi = [], [], []
    for k in names:
        b = BOUNDS[k]
        v = float(np.clip(theta0.get(k, 0.0) or 0.0, b[0] * 10, b[1] / 2))
        x.append(np.log(v))
        lo.append(np.log(b[0]))
        hi.append(np.log(b[1]))
    x += [np.log(max(nu0 - 2, 0.6)), np.log(w0 / (1 - w0)), np.log(c0)]
    lo += [b[0] for b in EXTRA_BOUNDS]
    hi += [b[1] for b in EXTRA_BOUNDS]
    return np.array(x), list(zip(lo, hi, strict=True))


def fit(stars: list, theta0: dict, with_r: bool | None = None, nu0: float = 10.0, w0: float = 0.01,
        c0: float = 100.0, maxiter: int = 500, errors: bool = True) -> dict:
    """The per-star fit (module docstring) of ``stars`` (dicts of sorted ``t``, ``y``, ``sigma``, ``fov``), started at
    ``theta0`` (the pair fit's); κ_r, ℓ_r free if ``with_r`` (default: ``theta0`` has κ_r > 0). Returns θ, ν, w, c_o,
    their sandwich and Hessian errors (with ``errors``), the fit's state and each star's r_k."""
    from scipy.optimize import minimize
    if with_r is None:
        with_r = bool(theta0.get("kappa_r", 0.0))
    names = FREE + (FREE_R if with_r else ())
    chs = chunks(stars)
    x0, bounds = _start(theta0, names, nu0, w0, c0)
    res = minimize(lambda x: _pass(x, names, chs, with_r), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter})
    th, nu, w, c_out = _unpack(res.x, names)
    out = {"theta": _complete(th, with_r, nu), "nu": nu, "w": w, "c_out": c_out, "nll": float(res.fun),
           "converged": bool(res.success), "iterations": int(res.nit), "evaluations": int(res.nfev),
           "stars": len(stars), "with_r": with_r, "free": list(names) + ["nu", "w", "c_out"]}
    labels = list(names) + ["nu", "w", "c_out"]
    at_bound = [bool(min(abs(v - lo), abs(v - hi)) < 1e-3) for v, (lo, hi) in zip(res.x, bounds, strict=True)]
    out["at_bound"] = {k: a for k, a in zip(labels, at_bound, strict=True)}
    _, _, rows = _pass(res.x, names, chs, with_r, per_star=True)
    r = np.empty(len(stars))
    for row in rows:
        r[row["index"]] = row["r"]
    out["r_out"] = r.tolist()
    if errors:
        out.update(_errors(res.x, names, chs, with_r, rows, labels, at_bound))
    return out


def _errors(x, names, chs, with_r, rows, labels, at_bound, h: float = 1e-3) -> dict:
    """The sandwich and Hessian-only errors of each fitted quantity (module docstring), parameters at a bound held."""
    free = [i for i, a in enumerate(at_bound) if not a]
    H = np.zeros((len(free), len(free)))
    for a, i in enumerate(free):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        H[:, a] = (_pass(xp, names, chs, with_r)[1][free] - _pass(xm, names, chs, with_r)[1][free]) / (2 * h)
    H = 0.5 * (H + H.T)
    Gs = np.concatenate([row["grad"] for row in rows])[:, free]
    J = Gs.T @ Gs
    Hi = np.linalg.pinv(H)
    sand = Hi @ J @ Hi
    th, nu, w, c_out = _unpack(x, names)
    value = [th[k] for k in names] + [nu, w, c_out]
    # d value / d x: θ = e^x; ν = 2 + e^x; w = logistic(x); c_o = e^x
    jac = [th[k] for k in names] + [nu - 2, w * (1 - w), c_out]
    err, err_h = {}, {}
    for a, i in enumerate(free):
        err[labels[i]] = float(jac[i] * np.sqrt(max(sand[a, a], 0.0)))
        err_h[labels[i]] = float(jac[i] * np.sqrt(max(Hi[a, a], 0.0)))
    for i in range(len(labels)):
        if i not in free:
            err[labels[i]] = err_h[labels[i]] = None
    return {"errors": err, "errors_hessian": err_h, "values": dict(zip(labels, value, strict=True))}


def _x_of(theta: dict, names, nu: float, w: float, c_out: float):
    return np.array([np.log(max(theta[k], 1e-300)) for k in names]
                    + [np.log(nu - 2), np.log(w / (1 - w)), np.log(c_out)])


def evaluate(stars: list, theta: dict, nu: float, w: float, c_out: float, rng, per_bin: int = 40,
             with_r: bool | None = None) -> dict:
    """Held-out stars under a fit (module docstring): each star's log p, r_k, λ̄_k and u_k, and its pairs' z by lag
    (``noise_parts.LAG_EDGES``) at λ = 1 and at λ̄_k over the core stars (r_k < ½)."""
    from scipy.stats import f as fdist
    if with_r is None:
        with_r = bool(theta.get("kappa_r", 0.0))
    names = FREE + (FREE_R if with_r else ())
    chs = chunks(stars)
    _, _, rows = _pass(_x_of(theta, names, nu, w, c_out), names, chs, with_r, per_star=True)
    K = len(stars)
    lp, r, m, n, logdet = (np.empty(K) for _ in range(5))
    for row in rows:
        i = row["index"]
        lp[i], r[i], m[i], n[i], logdet[i] = row["lp"], row["r"], row["m"], row["n"], row["logdet"]
    c = (nu - 2) / nu
    d = n - 1
    pit = (1 - w) * fdist.cdf(m / (d * c), d, nu) + w * fdist.cdf(m / (d * c_out), d, NU_OUT)
    lam = c * (nu + m / c) / (nu + d - 2)
    full = _complete(theta, with_r, nu)
    edges = np.asarray(npt.LAG_EDGES)
    zs = {"one": [], "lam_post": []}
    lags = []
    for k, s in enumerate(stars):
        if r[k] >= 0.5:
            continue
        P = npt.star_pairs_v3(np.asarray(s["t"]), np.asarray(s["y"]), np.asarray(s["sigma"]), rng, per_bin=per_bin,
                              fov=np.asarray(s["fov"]))
        V = npt.pair_variance(full, P)
        zs["one"].append(P["d"] / np.sqrt(V))
        zs["lam_post"].append(P["d"] / np.sqrt(lam[k] * V))
        lags.append(P["lag"])
    lb = np.digitize(np.concatenate(lags), edges) - 1 if lags else np.array([], int)
    by_lag = {}
    for name, z in zs.items():
        z = np.concatenate(z) if z else np.array([])
        cells = [z[lb == j] for j in range(len(edges) - 1)]
        by_lag[name] = {"var_z": [float(np.var(cc)) if cc.size >= 50 else None for cc in cells],
                        "above3": [float(np.mean(np.abs(cc) > 3)) if cc.size >= 50 else None for cc in cells],
                        "pairs": [int(cc.size) for cc in cells]}
    hist = np.histogram(pit, bins=10, range=(0, 1))[0]
    u = np.sort(pit)
    ks = float(np.max(np.maximum(np.arange(1, K + 1) / K - u, u - np.arange(K) / K))) if K else None
    return {"stars": K, "loglike": float(lp.sum()), "loglike_per_star": float(lp.mean()) if K else None,
            "outliers": float(np.mean(r >= 0.5)) if K else None, "pit_deciles": hist.tolist(), "ks": ks,
            "ks_critical_5pc": float(1.36 / np.sqrt(K)) if K else None, "lag_edges": list(npt.LAG_EDGES),
            "by_lag": by_lag, "star_lp": lp.tolist(), "star_r": r.tolist(), "star_m": m.tolist(),
            "star_n": n.astype(int).tolist(), "star_lam_post": lam.tolist(), "star_pit": pit.tolist()}


def simulate(stars: list, theta: dict, nu: float, w: float, c_out: float, rng, with_r: bool | None = None) -> list:
    """The stars' epochs redrawn under the model (module docstring) at their own times, errors and fields; each
    record gains ``outlier`` (its class) and ``lam`` (its scale)."""
    from scipy.stats import invgamma
    if with_r is None:
        with_r = bool(theta.get("kappa_r", 0.0))
    out = [dict(s) for s in stars]
    c = (nu - 2) / nu
    for ch in chunks(stars):
        S, _ = _cov(theta, ch, with_r)
        L = np.linalg.cholesky(S)
        for a, i in enumerate(ch.index):
            k = int(ch.n[a])
            o = bool(rng.random() < w)
            lam = (c_out * invgamma.rvs(NU_OUT / 2, scale=NU_OUT / 2, random_state=rng) if o
                   else c * invgamma.rvs(nu / 2, scale=nu / 2, random_state=rng))
            y = np.sqrt(lam) * (L[a, :k, :k] @ rng.standard_normal(k))
            out[i] = {**stars[i], "y": y - y.mean(), "outlier": o, "lam": float(lam)}
    return out
