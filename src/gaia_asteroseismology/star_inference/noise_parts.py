"""The instrument's noise in three parts, from quiet stars' pairs of epochs at every lag (2026-12-07; DR4 book, "Noise
against the time between epochs").

An epoch i of a quiet star (no signal of its own) is

    y_i = μ + e_i + w_i + o_{F(i)} + c(t_i),

e_i the noise Gaia's σ_i describes, w_i a white excess of variance v_w(σ_i) = (s − 1) σ_i² + j², o_F an offset fixed
per field of view F (variance τ_o² each), c(t) a slow noise of variance κ² and correlation e^{−|τ|/ℓ}, or two such
terms (``n_slow`` = 2: at G ≈ 11 runs of large-error epochs add one over days beside the months-long one). A pair
i < j at lag τ = t_j − t_i then differs by

    Var(y_j − y_i) = s (σ_i² + σ_j²) + 2 j² + 2 Σ_m κ_m² (1 − e^{−τ/ℓ_m}) + 2 τ_o² p_×,

p_× the probability the two epochs are in different fields: 1 or 0 where both fields are known (``fields``: an epoch
with a partner 106.5 min later is field 1, one with a partner 106.5 min earlier field 2), ½ otherwise. The pairs are
fitted with a Student-t of ν degrees of freedom and that variance (``fit_parts``; a composite likelihood: pairs
sharing an epoch are not independent, so the errors come from a bootstrap over stars, ``bootstrap_parts``), the
drift removed first. ``z_by_lag`` judges a model on stars it did not see: z = (y_j − y_i)/√Var by lag bin (and by σ
quartile and colour at short and long lags), for the model with one and with two slow terms, for its white part
alone, and for the two error models the calibration is reported against (``error_models``): Gaia's published σ
alone, Var = σ_i² + σ_j², and the renormalised errors, Var = σ_i² + σ_j² + 2 a(G)². The Student-t's z is heavy-tailed,
so it is also judged as u = Φ⁻¹(F_ν(z)) (``gaussianised``), which is N(0, 1) under a calibrated model of either kind.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``s``               s           the reported errors' variance scale
``j``               j           the white excess's floor [relative flux]
``kappa``           κ           the slow noise's rms [relative flux]
``ell``             ℓ           its correlation time [d], within ``ELL_RANGE``
``kappa2``, ``ell2`` κ₂, ℓ₂      the second slow term (``n_slow`` = 2; κ₂ = 0 otherwise)
``tau_o``           τ_o         a field's offset rms [relative flux]
``nu``              ν           the pairs' Student-t degrees of freedom
``p_cross``         p_×         the probability a pair's epochs are in different fields
``lag``             τ           t_j − t_i [d]
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "Noise against the time between epochs" and "The calibration run".
"""
from __future__ import annotations

import numpy as np

FIELD_LAG = 106.5 / 1440.0         # Gaia's lag from the preceding to the following field of view [d]
FIELD_TOL = 0.01                   # [d]
LAG_EDGES = (0.06, 0.09, 0.15, 0.2, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 3000.0)   # the lag bins [d]
NAMES = ("s", "j", "kappa", "ell", "tau_o", "nu", "kappa2", "ell2")
ELL_RANGE = (0.01, 1.0e4)          # ℓ's bounds [d]: beyond them a slow term is a white or a linear one, and the fit
                                   # ran off to κ → ∞, ℓ → ∞ (2026-12-08, G 11.25–11.6)


def fields(t) -> np.ndarray:
    """Each epoch's field of view (1, 2) from its 106.5 min partner, 0 where it has none (``t`` sorted)."""
    t = np.asarray(t, float)
    dt = t[None, :] - t[:, None]
    near = np.abs(dt - FIELD_LAG) < FIELD_TOL            # [i, j]: j is 106.5 min after i
    f = np.zeros(t.size, np.int8)
    f[near.any(axis=1)] = 1
    f[near.any(axis=0)] = 2
    return f


def star_pairs(t, y, sigma, rng, per_bin: int = 40):
    """One star's pairs: at most ``per_bin`` in each lag bin (``LAG_EDGES``), drawn at random; returns the
    difference, σ_i² + σ_j², the lag and p_×."""
    t, y, sigma = (np.asarray(a, float) for a in (t, y, sigma))
    o = np.argsort(t)
    t, y, sigma = t[o], y[o], sigma[o]
    f = fields(t)
    a, b = np.triu_indices(t.size, 1)
    lag = t[b] - t[a]
    lb = np.digitize(lag, LAG_EDGES) - 1
    take = []
    for k in range(len(LAG_EDGES) - 1):
        w = np.flatnonzero(lb == k)
        take.append(rng.choice(w, per_bin, replace=False) if w.size > per_bin else w)
    w = np.concatenate(take)
    a, b = a[w], b[w]
    known = (f[a] > 0) & (f[b] > 0)
    p = np.where(known, (f[a] != f[b]).astype(float), 0.5)
    return y[b] - y[a], sigma[a] ** 2 + sigma[b] ** 2, lag[w], p


def variance(theta: dict, v0, lag, p_cross):
    """The pairs' variance under ``theta`` (``NAMES``)."""
    slow = theta["kappa"] ** 2 * (1 - np.exp(-lag / theta["ell"]))
    if theta.get("kappa2", 0.0):
        slow = slow + theta["kappa2"] ** 2 * (1 - np.exp(-lag / theta["ell2"]))
    return theta["s"] * v0 + 2 * theta["j"] ** 2 + 2 * slow + 2 * theta["tau_o"] ** 2 * p_cross


def _ell(x):
    return np.exp(np.clip(x, *np.log(ELL_RANGE)))


def _unpack(x, scale):
    th = {"s": np.exp(x[0]), "j": scale * np.exp(x[1]), "kappa": scale * np.exp(x[2]), "ell": _ell(x[3]),
          "tau_o": scale * np.exp(x[4]), "nu": 2.0 + np.exp(x[5]), "kappa2": 0.0, "ell2": 1.0}
    if len(x) > 6:
        th.update(kappa2=scale * np.exp(x[6]), ell2=_ell(x[7]))
    return th


def _student_nll(d, V, nu, weight):
    from scipy.special import gammaln
    sc2 = V * (nu - 2) / nu
    lp = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * sc2)
          - (nu + 1) / 2 * np.log1p(d * d / (nu * sc2)))
    return -np.sum(weight * lp)


def fit_parts(d, v0, lag, p_cross, weight=None, starts=(1.0, 30.0, 300.0), n_slow: int = 1) -> dict:
    """The parts' maximum composite likelihood (module docstring), from several starting ℓ [d] (with two slow terms
    the second starts at 1 d and the first at each of ``starts`` above it); ``weight`` per pair (a bootstrap's star
    counts)."""
    from scipy.optimize import minimize
    good = np.isfinite(d) & np.isfinite(v0) & (np.asarray(v0) > 0)
    d, v0, lag, p_cross = (np.asarray(x, float)[good] for x in (d, v0, lag, p_cross))
    scale = float(np.sqrt(np.median(v0) / 2))
    dn, v0n = d / scale, v0 / scale ** 2
    w = np.ones(dn.size) if weight is None else np.asarray(weight, float)[good]

    def nll(x):
        th = _unpack(x, 1.0)
        return _student_nll(dn, variance(th, v0n, lag, p_cross), th["nu"], w)

    best = None
    for l0 in starts:
        x0 = np.log([1.0, 1.0, 0.7, l0, 0.5, 4.0] + ([0.5, 1.0] if n_slow == 2 else []))
        if n_slow == 2 and l0 <= 1.0:
            continue
        r = minimize(nll, x0, method="Nelder-Mead",
                     options={"maxiter": 3000 * len(x0), "xatol": 1e-4, "fatol": 1e-3, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    th = _unpack(best.x, scale)
    th = {k: float(v) for k, v in th.items()}
    if th["kappa2"] and th["ell2"] > th["ell"]:          # the second term is the shorter one
        th.update(kappa=th["kappa2"], ell=th["ell2"], kappa2=th["kappa"], ell2=th["ell"])
    th.update(nll=float(best.fun), converged=bool(best.success), pairs=int(dn.size), n_slow=n_slow)
    return th


def bootstrap_draw(d, v0, lag, p_cross, star, theta, rng) -> dict:
    """One refit with the stars resampled (multinomial counts as pair weights), started at ``theta``'s ℓ."""
    n_star = int(star.max()) + 1
    counts = rng.multinomial(n_star, np.full(n_star, 1.0 / n_star))
    starts = (max(theta["ell"], theta["ell2"]) if theta.get("kappa2") else theta["ell"],)
    return fit_parts(d, v0, lag, p_cross, weight=counts[star], starts=starts, n_slow=int(theta.get("n_slow", 1)))


def spread(draws) -> dict:
    """Each part's standard deviation over bootstrap draws."""
    return {k: float(np.std([dr[k] for dr in draws])) for k in NAMES}


def bootstrap_parts(d, v0, lag, p_cross, star, theta, n: int, seed: int) -> dict:
    """Each part's spread over ``n`` refits with the stars resampled (``bootstrap_draw``)."""
    rng = np.random.default_rng(seed)
    return spread([bootstrap_draw(d, v0, lag, p_cross, star, theta, rng) for _ in range(n)])


def _var_stats(z) -> dict | None:
    """var z clipped at 5, (1.4826 median |z|)² and the share beyond 3, or None under 50 pairs."""
    if z.size < 50:
        return None
    return {"var_z": float(np.var(z[np.abs(z) < 5])), "var_z_core": float((1.4826 * np.median(np.abs(z))) ** 2),
            "above3": float(np.mean(np.abs(z) > 3)), "pairs": int(z.size)}


def gaussianised(z, nu=None):
    """z mapped through its model's own distribution to a standard normal, u = Φ⁻¹(F_ν(z)), F_ν the unit-variance
    Student-t of ν degrees of freedom (z itself for a Gaussian model, ``nu`` None): var u = 1 for every calibrated
    model, Gaussian or not; a heavy-tailed z clipped at 5 has a variance under 1 even when calibrated."""
    from scipy import stats
    z = np.asarray(z, float)
    if nu is None or not np.isfinite(nu):
        return z
    return stats.norm.ppf(np.clip(stats.t.cdf(z / np.sqrt((nu - 2) / nu), nu), 1e-15, 1 - 1e-15))


def error_models(G, band: str = "Gfov") -> dict:
    """The two error models the calibration is reported against, as ``variance``'s θ: Gaia's published σ alone
    (``reported``) and σ² + a(G)² (``renormalised``, ``observations.gaia_renormalisation``), ``G`` per pair."""
    from ..observations import gaia_renormalisation
    zero = {"s": 1.0, "j": 0.0, "kappa": 0.0, "ell": 1.0, "tau_o": 0.0, "kappa2": 0.0, "ell2": 1.0}
    return {"reported": zero, "renormalised": {**zero, "j": gaia_renormalisation.relative(G, band)}}


def z_by_lag(d, v0, lag, p_cross, models: dict, groups: dict | None = None) -> dict:
    """On held-out pairs, for each of ``models`` (name → θ; θ's j may be one per pair) and for the first one's white
    part alone (κ = κ₂ = τ_o = 0, as ``white``): per lag bin (``LAG_EDGES``) var z clipped at 5, (1.4826 median |z|)²
    and the share beyond 3 (``var_z``, ``var_z_core``, ``above3``: lists, None under 50 pairs), and the same of z
    ``gaussianised`` (each model's own distribution; 1, 1 and 0.0027 when calibrated); and per label of each
    of ``groups`` (name → an int label per pair, −1 for none: the σ quartile, the colour bin), the same at short lags
    (< 0.3 d) and at long ones (> 30 d)."""
    edges = np.asarray(LAG_EDGES)
    lb = np.digitize(lag, edges) - 1
    short, long_ = lag < 0.3, lag > 30.0
    out = {}
    first = next(iter(models.values()))
    white = {**first, "kappa": 0.0, "kappa2": 0.0, "tau_o": 0.0}
    for name, th in (*models.items(), ("white", white)):
        z = d / np.sqrt(variance(th, v0, lag, p_cross))
        cells = [_var_stats(z[lb == k]) for k in range(len(edges) - 1)]
        rec = {key: [None if c is None else c[key] for c in cells] for key in ("var_z", "var_z_core", "above3")}
        u = gaussianised(z, th.get("nu"))
        cells = [_var_stats(u[lb == k]) for k in range(len(edges) - 1)]
        rec["gaussianised"] = {key: [None if c is None else c[key] for c in cells]
                               for key in ("var_z", "var_z_core", "above3")}
        for g, label in (groups or {}).items():
            label = np.asarray(label)
            rec[g] = {span: [_var_stats(z[sel & (label == v)]) for v in range(int(label.max()) + 1)]
                      for span, sel in (("short", short), ("long", long_))}
        out[name] = rec
    return out
