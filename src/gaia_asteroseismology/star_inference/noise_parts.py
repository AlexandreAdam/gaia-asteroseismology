"""The instrument's noise in three parts, from quiet stars' pairs of epochs at every lag (2026-12-07; DR4 book, "Noise
against the time between epochs").

An epoch i of a quiet star (no signal of its own) is

    y_i = μ + e_i + w_i + o_{F(i)} + c(t_i),

e_i the noise Gaia's σ_i describes, w_i a white excess of variance v_w(σ_i) = (s − 1) σ_i² + j², o_F an offset fixed
per field of view F (variance τ_o² each), c(t) a slow noise of variance κ² and correlation e^{−|τ|/ℓ}, or two such
terms (``n_slow`` = 2: at G ≈ 11 runs of large-error epochs add one over days beside the months-long one). A pair
i < j at lag τ = t_j − t_i then differs by

    Var(y_j − y_i) = s (σ_i² + σ_j²) + 2 j² + 2 Σ_m κ_m² (1 − e^{−τ/ℓ_m}) + 2 τ_o² p_×,

p_× the probability the two epochs are in different fields: 1 or 0 where both fields are known, ½ otherwise. An
epoch's field is DR4's (decoded from its transit_id, ``observations.gaia_epochs.fov_of``) where the input carries it
(``epoch_fields``), else read from the timing (``fields``: an epoch with a partner 106.5 min later is field 1, one with
a partner 106.5 min earlier field 2; a third of DR4's epochs have neither, so half the pairs were at ½ before the
field was carried, 2026-12-09). The pairs are
fitted with a Student-t of ν degrees of freedom and that variance (``fit_parts``; a composite likelihood: pairs
sharing an epoch are not independent, so the errors come from a bootstrap over stars, ``bootstrap_parts``), the
drift removed first. ``z_by_lag`` judges a model on stars it did not see: z = (y_j − y_i)/√Var by lag bin (and by σ
quartile and colour at short and long lags), for the model with one and with two slow terms, for its white part
alone, and for the two error models the calibration is reported against (``error_models``): Gaia's published σ
alone, Var = σ_i² + σ_j², and the renormalised errors, Var = σ_i² + σ_j² + 2 a(G)². The Student-t's z is heavy-tailed,
so it is also judged as u = Φ⁻¹(F_ν(z)) (``gaussianised``), which is N(0, 1) under a calibrated model of either kind.

**The v3 model** (2026-12-09; design ``giants_noise_v2.md``, "The refit v3"; DR4 book, "The slow term in the giants"):
the slow part is a term of weeks and a drift that does not level off within the mission, and the G ≈ 11 transits whose
CCDs disagree carry a correlated part of their own,

    Var(y_j − y_i) = s (σ_i² + σ_j²) + 2 j² + 2 τ_o² p_× + 2 κ_W² (1 − e^{−τ/ℓ_W}) + 2 D τ
                     + (a² + κ_r²)(b_i + b_j) − 2 κ_r² b_i b_j e^{−τ/ℓ_r} (1 − p_×),

b_i = 1 for an epoch whose σ_i exceeds twice its star's median σ (``LARGE``), 0 otherwise: a large-error epoch has a
white excess a² of its own (beyond s σ², which the normal epochs fix), and g_i = κ_r b_i is shared, with memory ℓ_r,
by the large-error epochs of one field of view; without a, κ_r takes the white excess too (2026-12-09, G 13.25–13.5:
κ_r = 2.3 ppt where nothing is shared). ℓ_W within ``ELL_W_RANGE``, ℓ_r within
``ELL_R_RANGE``. Not for giants: their own variance past a few days (ppt², star by star) is far above these terms and one j per cell
cannot take it (``dr4-noise-refit-v2``'s giants: ν ≈ 2.5, s at its bound; a per-star correction from 40 pairs is too
noisy); their slow part comes from the excess estimator (``observations.slow_excess``), where it cancels.
``star_pairs_v3`` keeps b_i, b_j with each pair (``min_lag``: a giant's pairs from 3 d, where its own
signal has decorrelated and adds a constant that j takes); ``fit_v3`` (κ_r fitted or held at 0), ``bootstrap_v3``,
``z_by_lag_v3`` (v1 and v3 θ alike, by ``pair_variance``) and ``simulate_v3`` (a star's epochs drawn under a v3 θ,
for injections) as for v1.

**The v4 model** (2026-12-09; DR4 book, "The drift lives in the early epochs"): the drift was the early epochs and a
term with a long but finite memory. The drift 2Dτ is replaced by a third exponential, and each epoch before the second
decontamination carries a white excess of its period's own,

    Var(y_j − y_i) = s (σ_i² + σ_j²) + 2 j² + 2 τ_o² p_× + 2 κ_W² (1 − e^{−τ/ℓ_W}) + 2 κ_L² (1 − e^{−τ/ℓ_L})
                     + E²_{p(i)} + E²_{p(j)} + (the large-error terms, as v3),

p(i) the epoch's period (``period_of``: before ``EARLY_EDGES``[0], between the two, after; E = 0 after), ℓ_L within
``ELL_L_RANGE`` (at its top bound the term is a drift again). ``fit_v4`` (E fitted, or held at 0 with ``early`` off),
``pair_variance``, ``bootstrap_v3``, ``z_by_lag_v3``, ``z_by_period`` and ``simulate_v3`` take v4 θ too.

**The v5 model** (2026-12-09; DR4 book, "The refit v4"): v4 failed its checks. Its long-memory term ran to its
5000 d bound (after 2015-06 the slow term is the drift), and its white early levels gave held-out early pairs the
wrong shape (too much at hours, too little at 30–300 d). So v5 keeps v3's drift and gives the early epochs a
correlated term of their own, g(t) = a_{p(t)} x(t), x a process of unit variance and correlation e^{−|τ|/ℓ_E}:

    Var(y_j − y_i) = (v3's terms) + a²_{p(i)} + a²_{p(j)} − 2 a_{p(i)} a_{p(j)} e^{−τ/ℓ_E},

a_0 = κ_E1 before ``EARLY_EDGES``[0], a_1 = κ_E2 between, a_2 = 0 after; ℓ_E within ``ELL_E_RANGE``. Two early
epochs close in time share it; a pair with one early epoch carries a²_{p} at any lag. ``fit_v5``; ``pair_variance``,
``bootstrap_v3``, ``spread_v3``, ``z_by_lag_v3`` (its white part drops it), ``z_by_period`` and ``simulate_v3`` take v5 θ.

**Judging an amplitude on held-out stars** (2026-12-09; DR4 book, "Which estimator of the slow term is right"):
``heldout_score`` gives a θ's Student-t −ln L and var u by lag on pairs it was not fitted on; ``scaled_slow``
multiplies its slow part (``slow_part``, S(τ) = 2κ_W²(1 − e^{−τ/ℓ_W}) + 2Dτ + 2κ_L²(1 − e^{−τ/ℓ_L})) by a factor f,
the other terms unchanged, so that two amplitudes of the slow term can be compared on the same stars.

**Is a star's field offset fixed?** (2026-12-09, ``field_offset_years``.) The model takes o_F fixed over the mission,
which is what lets a star's model fit it out (``object_nuisance.fov_offsets``). Per star and mission year k,

    Δ_k = ȳ(field 2, year k) − ȳ(field 1, year k)        (1/σ²-weighted means),

the slow terms cancelling to first order since the two fields' epochs interleave within a year. Across stars, with the
year's mean over stars (the telescopes' common offset that year) taken out, the covariance of Δ_k and Δ_k' carries no
white noise for k ≠ k': a fixed offset gives C(|k − k'|) = 2τ_o² at every separation; one that wanders falls with it.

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
``kappa_w``         κ_W         the weeks term's rms [relative flux] (v3)
``ell_w``           ℓ_W         its correlation time [d], within ``ELL_W_RANGE`` (v3)
``drift``           D           the drift's rate [relative flux² d⁻¹] (v3)
``white_big``       a           a large-error epoch's own white excess [relative flux] (v3)
``kappa_r``         κ_r         the large-error epochs' shared part's rms [relative flux] (v3)
``ell_r``           ℓ_r         its correlation time [d], within ``ELL_R_RANGE`` (v3)
``big_i``           b_i         1 for an epoch whose σ exceeds ``LARGE`` × its star's median σ (v3)
``kappa_l``         κ_L         the long-memory term's rms [relative flux] (v4)
``ell_l``           ℓ_L         its correlation time [d], within ``ELL_L_RANGE`` (v4)
``early_1``         E₁          an epoch's extra white excess before 2014-09-23 [relative flux] (v4)
``early_2``         E₂          the same from 2014-09-23 to 2015-06-03 [relative flux] (v4)
``pi``, ``pj``      p(i), p(j)  the pair's epochs' periods: 0, 1 early, 2 after ``EARLY_EDGES``[1] (v4)
``kappa_e1``        κ_E1        the early term's rms before 2014-09-23 [relative flux] (v5)
``kappa_e2``        κ_E2        the same from 2014-09-23 to 2015-06-03 [relative flux] (v5)
``ell_e``           ℓ_E         its correlation time [d], within ``ELL_E_RANGE`` (v5)
``factor``          f           the scale applied to the slow part (``scaled_slow``)
``delta``           Δ_k         a star's field 2 − field 1 mean in mission year k [relative flux]
``cov_by_separation`` C(s)      the covariance of Δ_k, Δ_{k+s} over stars [relative flux²]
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


def epoch_fields(t, fov=None) -> np.ndarray:
    """Each epoch's field of view (1, 2, 0 unknown; ``t`` sorted): DR4's ``fov`` where it is 1 or 2, else ``fields``'
    guess from the 106.5 min partners."""
    guess = fields(t)
    if fov is None:
        return guess
    fov = np.asarray(fov, np.int64)
    return np.where(np.isin(fov, (1, 2)), fov, guess).astype(np.int8)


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


# ---------------------------------------------------------------------------------------------------------- v3
NAMES_V3 = ("s", "j", "kappa_w", "ell_w", "drift", "tau_o", "nu", "white_big", "kappa_r", "ell_r")
ELL_W_RANGE = (3.0, 100.0)         # ℓ_W [d]: the giants' weeks term, 13–63 d (sxg05)
ELL_R_RANGE = (0.3, 300.0)         # ℓ_r [d]: the G ≈ 11 bump; 30 d was a bound the quiet stars reached (2026-12-09)
LARGE = 2.0                        # an epoch is large-error above LARGE × its star's median σ
NAMES_V4 = ("s", "j", "kappa_w", "ell_w", "kappa_l", "ell_l", "tau_o", "nu", "white_big", "early_1", "early_2",
            "kappa_r", "ell_r")
ELL_L_RANGE = (100.0, 5000.0)      # ℓ_L [d]: the excess from 2015-06 levels off near 1000 d (eep03)
NAMES_V5 = ("s", "j", "kappa_w", "ell_w", "drift", "tau_o", "nu", "white_big", "kappa_e1", "kappa_e2", "ell_e",
            "kappa_r", "ell_r")
ELL_E_RANGE = (1.0, 1000.0)        # ℓ_E [d]: v4's early pairs were too wide at hours, too narrow at 30–300 d
EARLY_EDGES = (1726.0, 1979.0)     # the 1st and 2nd decontaminations, 2014-09-23 and 2015-06-03 [TCB d since 2010.0]


def period_of(t, edges=EARLY_EDGES) -> np.ndarray:
    """Each epoch's period: 0 before ``edges[0]``, 1 between, 2 after ``edges[1]``."""
    return np.digitize(np.asarray(t, float), edges).astype(np.int8)


def star_pairs_v3(t, y, sigma, rng, per_bin: int = 40, min_lag: float = 0.0, fov=None) -> dict:
    """One star's pairs for the v3 model: at most ``per_bin`` in each lag bin (``LAG_EDGES``) at lags ≥ ``min_lag``,
    drawn at random; returns the difference ``d``, ``v0`` = σ_i² + σ_j², ``lag``, ``p`` (p_×), ``bi``, ``bj``
    (b_i, b_j) and ``pi``, ``pj`` (the epochs' periods, ``period_of``). ``fov``: each epoch's field where known
    (``epoch_fields``)."""
    t, y, sigma = (np.asarray(a, float) for a in (t, y, sigma))
    o = np.argsort(t)
    t, y, sigma = t[o], y[o], sigma[o]
    f = epoch_fields(t, None if fov is None else np.asarray(fov)[o])
    big = (sigma > LARGE * np.median(sigma)).astype(float)
    a, b = np.triu_indices(t.size, 1)
    lag = t[b] - t[a]
    keep = lag >= min_lag
    a, b, lag = a[keep], b[keep], lag[keep]
    lb = np.digitize(lag, LAG_EDGES) - 1
    take = []
    for k in range(len(LAG_EDGES) - 1):
        w = np.flatnonzero(lb == k)
        take.append(rng.choice(w, per_bin, replace=False) if w.size > per_bin else w)
    w = np.concatenate(take)
    a, b = a[w], b[w]
    known = (f[a] > 0) & (f[b] > 0)
    p = np.where(known, (f[a] != f[b]).astype(float), 0.5)
    per = period_of(t)
    return {"d": y[b] - y[a], "v0": sigma[a] ** 2 + sigma[b] ** 2, "lag": lag[w], "p": p, "bi": big[a], "bj": big[b],
            "pi": per[a].astype(float), "pj": per[b].astype(float)}


def pair_variance(theta: dict, P: dict):
    """The pairs' variance under a v1 θ (``NAMES``: ``variance``), a v3, v4 or v5 θ (``NAMES_V3``, ``NAMES_V4``,
    ``NAMES_V5``: module docstring); ``P`` as ``star_pairs_v3``'s (``bi``, ``bj`` needed from v3 on, ``pi``, ``pj``
    for the early terms)."""
    if "kappa_w" not in theta:
        return variance(theta, P["v0"], P["lag"], P["p"])
    lag, p = P["lag"], P["p"]
    V = (theta["s"] * P["v0"] + 2 * theta["j"] ** 2 + 2 * theta["tau_o"] ** 2 * p
         + 2 * theta["kappa_w"] ** 2 * (1 - np.exp(-lag / theta["ell_w"])) + 2 * theta.get("drift", 0.0) * lag)
    if theta.get("kappa_l", 0.0):
        V = V + 2 * theta["kappa_l"] ** 2 * (1 - np.exp(-lag / theta["ell_l"]))
    e1, e2 = theta.get("early_1", 0.0) ** 2, theta.get("early_2", 0.0) ** 2
    if e1 or e2:
        level = np.array([e1, e2, 0.0])
        V = V + level[np.asarray(P["pi"], int)] + level[np.asarray(P["pj"], int)]
    ke1, ke2 = theta.get("kappa_e1", 0.0), theta.get("kappa_e2", 0.0)
    if ke1 or ke2:
        amp = np.array([ke1, ke2, 0.0])
        ai, aj = amp[np.asarray(P["pi"], int)], amp[np.asarray(P["pj"], int)]
        V = V + ai ** 2 + aj ** 2 - 2 * ai * aj * np.exp(-lag / theta["ell_e"])
    a2, k2 = theta.get("white_big", 0.0) ** 2, theta.get("kappa_r", 0.0) ** 2
    if a2 or k2:
        bi, bj = P["bi"], P["bj"]
        V = V + (a2 + k2) * (bi + bj) - 2 * k2 * bi * bj * np.exp(-lag / theta.get("ell_r", 1.0)) * (1 - p)
    return V


def _bounded(x, lo, hi):
    return lo + (hi - lo) / (1 + np.exp(-x))


def _unbounded(v, lo, hi):
    q = np.clip((v - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return float(np.log(q / (1 - q)))


def _unpack_v3(x, scale, with_r):
    th = {"s": np.exp(x[0]), "j": scale * np.exp(x[1]), "kappa_w": scale * np.exp(x[2]),
          "ell_w": _bounded(x[3], *ELL_W_RANGE), "drift": scale ** 2 * np.exp(x[4]), "tau_o": scale * np.exp(x[5]),
          "nu": 2.0 + np.exp(x[6]), "white_big": scale * np.exp(x[7]), "kappa_r": 0.0, "ell_r": 1.0}
    if with_r:
        th.update(kappa_r=scale * np.exp(x[8]), ell_r=_bounded(x[9], *ELL_R_RANGE))
    return th


def fit_v3(P: dict, weight=None, with_r: bool = False, starts=(10.0, 30.0)) -> dict:
    """The v3 parts' maximum composite likelihood (Student-t, as ``fit_parts``) from several starting ℓ_W [d];
    κ_r and ℓ_r fitted if ``with_r``, else κ_r = 0. ``weight`` per pair (a bootstrap's star counts). D is per day in
    the same units as the flux²."""
    from scipy.optimize import minimize
    good = np.isfinite(P["d"]) & np.isfinite(P["v0"]) & (np.asarray(P["v0"]) > 0)
    Q = {k: np.asarray(v, float)[good] for k, v in P.items() if k != "star" and np.size(v) == good.size}
    scale = float(np.sqrt(np.median(Q["v0"]) / 2))
    Qn = {**Q, "d": Q["d"] / scale, "v0": Q["v0"] / scale ** 2}
    w = np.ones(Qn["d"].size) if weight is None else np.asarray(weight, float)[good]

    def nll(x):
        th = _unpack_v3(x, 1.0, with_r)
        return _student_nll(Qn["d"], pair_variance(th, Qn), th["nu"], w)

    lo = [-2.0, -8.0, -8.0, -12.0, -16.0, -8.0, -3.0, -8.0] + ([-8.0, -12.0] if with_r else [])
    hi = [4.0, 2.0, 2.0, 12.0, 2.0, 2.0, 7.0, 3.0] + ([2.0, 12.0] if with_r else [])   # s ≤ e⁴: e² was reached
    best = None
    for l0 in starts:
        for d0 in (1e-4, 1e-2):                      # D in units of the median σ² per day
            x0 = [0.0, np.log(0.3), np.log(0.5), _unbounded(l0, *ELL_W_RANGE), np.log(d0), np.log(0.3), np.log(4.0),
                  np.log(0.3)]
            if with_r:
                x0 += [np.log(0.5), _unbounded(3.0, *ELL_R_RANGE)]
            r = minimize(nll, np.asarray(x0), method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                         options={"maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    th = {k: float(v) for k, v in _unpack_v3(best.x, scale, with_r).items()}
    th.update(nll=float(best.fun), converged=bool(best.success), pairs=int(Qn["d"].size), with_r=with_r)
    return th


def _unpack_v4(x, scale, with_r, early):
    th = {"s": np.exp(x[0]), "j": scale * np.exp(x[1]), "kappa_w": scale * np.exp(x[2]),
          "ell_w": _bounded(x[3], *ELL_W_RANGE), "kappa_l": scale * np.exp(x[4]), "ell_l": _bounded(x[5], *ELL_L_RANGE),
          "tau_o": scale * np.exp(x[6]), "nu": 2.0 + np.exp(x[7]), "white_big": scale * np.exp(x[8]),
          "early_1": 0.0, "early_2": 0.0, "kappa_r": 0.0, "ell_r": 1.0}
    k = 9
    if early:
        th.update(early_1=scale * np.exp(x[9]), early_2=scale * np.exp(x[10]))
        k = 11
    if with_r:
        th.update(kappa_r=scale * np.exp(x[k]), ell_r=_bounded(x[k + 1], *ELL_R_RANGE))
    return th


def fit_v4(P: dict, weight=None, with_r: bool = False, early: bool = True, starts=(10.0, 30.0),
           starts_l=(300.0, 1500.0)) -> dict:
    """The v4 parts' maximum composite likelihood (Student-t, as ``fit_v3``) from several starting ℓ_W and ℓ_L [d];
    E₁, E₂ fitted if ``early`` (else 0: for epochs after ``EARLY_EDGES``[1] only), κ_r and ℓ_r if ``with_r``."""
    from scipy.optimize import minimize
    good = np.isfinite(P["d"]) & np.isfinite(P["v0"]) & (np.asarray(P["v0"]) > 0)
    Q = {k: np.asarray(v, float)[good] for k, v in P.items() if k != "star" and np.size(v) == good.size}
    scale = float(np.sqrt(np.median(Q["v0"]) / 2))
    Qn = {**Q, "d": Q["d"] / scale, "v0": Q["v0"] / scale ** 2}
    w = np.ones(Qn["d"].size) if weight is None else np.asarray(weight, float)[good]

    def nll(x):
        th = _unpack_v4(x, 1.0, with_r, early)
        return _student_nll(Qn["d"], pair_variance(th, Qn), th["nu"], w)

    lo = [-2.0, -8.0, -8.0, -12.0, -8.0, -12.0, -8.0, -3.0, -8.0]
    hi = [4.0, 2.0, 2.0, 12.0, 2.0, 12.0, 2.0, 7.0, 3.0]
    if early:
        lo, hi = lo + [-8.0, -8.0], hi + [3.0, 3.0]
    if with_r:
        lo, hi = lo + [-8.0, -12.0], hi + [2.0, 12.0]
    best = None
    for l0 in starts:
        for ll in starts_l:
            x0 = [0.0, np.log(0.3), np.log(0.5), _unbounded(l0, *ELL_W_RANGE), np.log(0.5),
                  _unbounded(ll, *ELL_L_RANGE), np.log(0.3), np.log(4.0), np.log(0.3)]
            if early:
                x0 += [np.log(1.0), np.log(0.5)]
            if with_r:
                x0 += [np.log(0.5), _unbounded(3.0, *ELL_R_RANGE)]
            r = minimize(nll, np.asarray(x0), method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                         options={"maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    th = {k: float(v) for k, v in _unpack_v4(best.x, scale, with_r, early).items()}
    th.update(nll=float(best.fun), converged=bool(best.success), pairs=int(Qn["d"].size), with_r=with_r,
              early=early, model="v4")
    return th


def _unpack_v5(x, scale, with_r):
    th = {"s": np.exp(x[0]), "j": scale * np.exp(x[1]), "kappa_w": scale * np.exp(x[2]),
          "ell_w": _bounded(x[3], *ELL_W_RANGE), "drift": scale ** 2 * np.exp(x[4]), "tau_o": scale * np.exp(x[5]),
          "nu": 2.0 + np.exp(x[6]), "white_big": scale * np.exp(x[7]), "kappa_e1": scale * np.exp(x[8]),
          "kappa_e2": scale * np.exp(x[9]), "ell_e": _bounded(x[10], *ELL_E_RANGE), "kappa_r": 0.0, "ell_r": 1.0}
    if with_r:
        th.update(kappa_r=scale * np.exp(x[11]), ell_r=_bounded(x[12], *ELL_R_RANGE))
    return th


def fit_v5(P: dict, weight=None, with_r: bool = False, starts=(10.0, 30.0), starts_e=(10.0, 100.0)) -> dict:
    """The v5 parts' maximum composite likelihood (Student-t, as ``fit_v3``) from several starting ℓ_W and ℓ_E [d];
    κ_r and ℓ_r fitted if ``with_r``."""
    from scipy.optimize import minimize
    good = np.isfinite(P["d"]) & np.isfinite(P["v0"]) & (np.asarray(P["v0"]) > 0)
    Q = {k: np.asarray(v, float)[good] for k, v in P.items() if k != "star" and np.size(v) == good.size}
    scale = float(np.sqrt(np.median(Q["v0"]) / 2))
    Qn = {**Q, "d": Q["d"] / scale, "v0": Q["v0"] / scale ** 2}
    w = np.ones(Qn["d"].size) if weight is None else np.asarray(weight, float)[good]

    def nll(x):
        th = _unpack_v5(x, 1.0, with_r)
        return _student_nll(Qn["d"], pair_variance(th, Qn), th["nu"], w)

    lo = [-2.0, -8.0, -8.0, -12.0, -16.0, -8.0, -3.0, -8.0, -8.0, -8.0, -12.0] + ([-8.0, -12.0] if with_r else [])
    hi = [4.0, 2.0, 2.0, 12.0, 2.0, 2.0, 7.0, 3.0, 3.0, 3.0, 12.0] + ([2.0, 12.0] if with_r else [])
    best = None
    for l0 in starts:
        for le in starts_e:
            x0 = [0.0, np.log(0.3), np.log(0.5), _unbounded(l0, *ELL_W_RANGE), np.log(1e-3), np.log(0.3),
                  np.log(4.0), np.log(0.3), np.log(1.0), np.log(0.5), _unbounded(le, *ELL_E_RANGE)]
            if with_r:
                x0 += [np.log(0.5), _unbounded(3.0, *ELL_R_RANGE)]
            r = minimize(nll, np.asarray(x0), method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                         options={"maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    th = {k: float(v) for k, v in _unpack_v5(best.x, scale, with_r).items()}
    th.update(nll=float(best.fun), converged=bool(best.success), pairs=int(Qn["d"].size), with_r=with_r,
              model="v5")
    return th


def bootstrap_v3(P: dict, star, theta: dict, rng) -> dict:
    """One v3 (or v4 or v5, if ``theta`` is one) refit with the stars resampled (multinomial counts as pair weights),
    started at ``theta``'s ℓ_W (and ℓ_L)."""
    n_star = int(np.max(star)) + 1
    counts = rng.multinomial(n_star, np.full(n_star, 1.0 / n_star))
    if theta.get("model") == "v4":
        return fit_v4(P, weight=counts[np.asarray(star)], with_r=bool(theta.get("with_r")),
                      early=bool(theta.get("early")), starts=(theta["ell_w"],), starts_l=(theta["ell_l"],))
    if theta.get("model") == "v5":
        return fit_v5(P, weight=counts[np.asarray(star)], with_r=bool(theta.get("with_r")), starts=(theta["ell_w"],),
                      starts_e=(theta["ell_e"],))
    return fit_v3(P, weight=counts[np.asarray(star)], with_r=bool(theta.get("with_r")), starts=(theta["ell_w"],))


def spread_v3(draws) -> dict:
    """Each v3 (or v4 or v5) part's standard deviation over bootstrap draws."""
    model = draws[0].get("model") if draws else None
    names = NAMES_V4 if model == "v4" else NAMES_V5 if model == "v5" else NAMES_V3
    return {k: float(np.std([dr[k] for dr in draws])) for k in names}


def z_by_lag_v3(P: dict, models: dict, groups: dict | None = None) -> dict:
    """``z_by_lag`` for pairs ``P`` (``star_pairs_v3``'s) and models of either kind (``pair_variance``); the white
    part of the first model alone as ``white``."""
    lag = P["lag"]
    edges = np.asarray(LAG_EDGES)
    lb = np.digitize(lag, edges) - 1
    short, long_ = lag < 0.3, lag > 30.0
    first = next(iter(models.values()))
    white = {**first, "kappa": 0.0, "kappa2": 0.0, "tau_o": 0.0, "kappa_w": 0.0, "drift": 0.0, "kappa_r": 0.0,
             "kappa_l": 0.0, "kappa_e1": 0.0, "kappa_e2": 0.0}
    if "kappa_w" not in first:
        white = {k: v for k, v in white.items()
                 if k not in ("kappa_w", "drift", "kappa_r", "kappa_l", "kappa_e1", "kappa_e2")}
    # (white_big and v4's early levels stay: they are white)
    out = {}
    for name, th in (*models.items(), ("white", white)):
        z = P["d"] / np.sqrt(pair_variance(th, P))
        cells = [_var_stats(z[lb == k]) for k in range(len(edges) - 1)]
        rec = {key: [None if c is None else c[key] for c in cells] for key in ("var_z", "var_z_core", "above3")}
        u = gaussianised(z, th.get("nu"))
        cells = [_var_stats(u[lb == k]) for k in range(len(edges) - 1)]
        rec["gaussianised"] = {key: [None if c is None else c[key] for c in cells]
                               for key in ("var_z", "var_z_core", "above3")}
        for g, label in (groups or {}).items():
            label = np.asarray(label)
            rec[g] = {span: [_var_stats(u[sel & (label == v)]) for v in range(int(label.max()) + 1)]
                      for span, sel in (("short", short), ("long", long_))}
        out[name] = rec
    return out


def z_by_period(P: dict, models: dict) -> dict:
    """Held-out u by lag bin (``LAG_EDGES``) for pairs with an epoch before ``EARLY_EDGES``[1] (``early``) and pairs of
    later epochs only (``late``), per model: var u, its core and the share beyond 3 (``_var_stats``)."""
    lb = np.digitize(P["lag"], np.asarray(LAG_EDGES)) - 1
    early = (np.asarray(P["pi"]) < 2) | (np.asarray(P["pj"]) < 2)
    out = {}
    for name, th in models.items():
        u = gaussianised(P["d"] / np.sqrt(pair_variance(th, P)), th.get("nu"))
        out[name] = {span: [_var_stats(u[sel & (lb == k)]) for k in range(len(LAG_EDGES) - 1)]
                     for span, sel in (("early", early), ("late", ~early))}
    return out


def slow_part(theta: dict, lag):
    """The slow part of a v3 or v4 θ's pair variance at ``lag`` [d]: 2κ_W²(1 − e^{−τ/ℓ_W}) + 2Dτ + 2κ_L²(1 − e^{−τ/ℓ_L})
    [relative flux²]."""
    lag = np.asarray(lag, float)
    v = 2 * theta["kappa_w"] ** 2 * (1 - np.exp(-lag / theta["ell_w"])) + 2 * theta.get("drift", 0.0) * lag
    if theta.get("kappa_l", 0.0):
        v = v + 2 * theta["kappa_l"] ** 2 * (1 - np.exp(-lag / theta["ell_l"]))
    return v


def scaled_slow(theta: dict, factor: float) -> dict:
    """θ with its slow part (``slow_part``) multiplied by ``factor``, every other term unchanged."""
    r = float(np.sqrt(factor))
    return {**theta, "kappa_w": theta["kappa_w"] * r, "kappa_l": theta.get("kappa_l", 0.0) * r,
            "drift": theta.get("drift", 0.0) * factor}


def heldout_score(P: dict, theta: dict, min_pairs: int = 50) -> dict:
    """A θ judged on pairs it was not fitted on: the Student-t −ln L of all of them (``nll``) and var u by lag bin
    (``var_u``, ``LAG_EDGES``; None below ``min_pairs``)."""
    V = pair_variance(theta, P)
    lb = np.digitize(P["lag"], np.asarray(LAG_EDGES)) - 1
    u = gaussianised(P["d"] / np.sqrt(V), theta["nu"])
    return {"nll": float(_student_nll(P["d"], V, theta["nu"], np.ones(P["d"].size))),
            "var_u": [float(np.var(u[lb == k])) if (lb == k).sum() >= min_pairs else None
                      for k in range(len(LAG_EDGES) - 1)]}


def simulate_v3(t, sigma, theta: dict, rng, fov=None) -> np.ndarray:
    """One star's epochs drawn under a v3 θ (Gaussian; ``t`` sorted): the scaled reported noise and j, an offset per
    field of view (``epoch_fields``; an epoch without a known field in a field of its own drawn at random), the weeks term
    as a process of covariance κ_W² e^{−|τ|/ℓ_W}, the drift as a random walk of variance 2D τ, and the large-error
    epochs' own white excess a² b_i and shared part, κ_r² b_i b_j e^{−|τ|/ℓ_r} within a field; with a v4 θ the
    long-memory term as a process of covariance κ_L² e^{−|τ|/ℓ_L} and the early epochs' white excess E²_{p(i)}; with a
    v5 θ the early term, of covariance a_{p(i)} a_{p(j)} e^{−|τ|/ℓ_E}. Pairs
    of the result have ``pair_variance``'s variance."""
    t, sigma = np.asarray(t, float), np.asarray(sigma, float)
    n = t.size
    f = epoch_fields(t, fov).astype(int)
    f = np.where(f > 0, f, rng.integers(1, 3, n))
    big = (sigma > LARGE * np.median(sigma)).astype(float)
    tau = np.abs(t[:, None] - t[None, :])
    same = (f[:, None] == f[None, :]).astype(float)
    C = (theta["tau_o"] ** 2 * same + theta["kappa_w"] ** 2 * np.exp(-tau / theta["ell_w"])
         + 2 * theta.get("drift", 0.0) * (np.minimum(t[:, None], t[None, :]) - t.min()))
    if theta.get("kappa_l", 0.0):
        C = C + theta["kappa_l"] ** 2 * np.exp(-tau / theta["ell_l"])
    if theta.get("kappa_e1", 0.0) or theta.get("kappa_e2", 0.0):
        amp = np.array([theta.get("kappa_e1", 0.0), theta.get("kappa_e2", 0.0), 0.0])[period_of(t)]
        C = C + np.outer(amp, amp) * np.exp(-tau / theta["ell_e"])
    if theta.get("kappa_r", 0.0):
        C = C + theta["kappa_r"] ** 2 * np.outer(big, big) * np.exp(-tau / theta["ell_r"]) * same
    C[np.diag_indices(n)] += theta["s"] * sigma ** 2 + theta["j"] ** 2 + theta.get("white_big", 0.0) ** 2 * big
    level = np.array([theta.get("early_1", 0.0) ** 2, theta.get("early_2", 0.0) ** 2, 0.0])
    C[np.diag_indices(n)] += level[period_of(t)]
    L = np.linalg.cholesky(C + 1e-12 * np.eye(n))
    return L @ rng.standard_normal(n)


def field_offset_years(stars, year: float = 365.25, min_per_field: int = 3, t_start: float | None = None) -> dict:
    """The year-by-year field offsets (module docstring, "Is a star's field offset fixed?"). ``stars``: (t, y, σ, fov)
    per star, fov 1 or 2 (others ignored). Returns the mission years' start ``t_start`` and length, per year the mean Δ
    over stars, its error and the number of stars; per separation s = 0 … K − 1 the covariance C(s) pooled over year
    pairs, its error (the products' spread over √n) and n; at s = 0 also the mean reported noise of Δ (Gaia's σ only,
    so too small by s)."""
    stars = [tuple(np.asarray(a) for a in st) for st in stars]
    if not stars:
        return {"stars": 0}
    t0 = float(min(st[0].min() for st in stars if st[0].size)) if t_start is None else float(t_start)
    K = int(max(np.floor((st[0].max() - t0) / year) for st in stars if st[0].size)) + 1
    D = np.full((len(stars), K), np.nan)
    N = np.full((len(stars), K), np.nan)
    for i, (t, y, sigma, fov) in enumerate(stars):
        k = np.floor((np.asarray(t, float) - t0) / year).astype(int)
        w = 1.0 / np.asarray(sigma, float) ** 2
        for yr in np.unique(k[(k >= 0) & (k < K)]):
            m1, m2 = (k == yr) & (fov == 1), (k == yr) & (fov == 2)
            if m1.sum() < min_per_field or m2.sum() < min_per_field:
                continue
            D[i, yr] = np.sum(w[m2] * y[m2]) / w[m2].sum() - np.sum(w[m1] * y[m1]) / w[m1].sum()
            N[i, yr] = 1.0 / w[m2].sum() + 1.0 / w[m1].sum()
    n_year = np.isfinite(D).sum(0)
    mean = np.array([np.nanmean(D[:, k]) if n_year[k] else np.nan for k in range(K)])
    sd = np.array([np.nanstd(D[:, k]) if n_year[k] > 1 else np.nan for k in range(K)])
    R = D - mean
    cov = []
    for sep in range(K):
        prod = np.concatenate([R[:, k] * R[:, k + sep] for k in range(K - sep)]) if K - sep > 0 else np.array([])
        prod = prod[np.isfinite(prod)]
        n = int(prod.size)
        cov.append({"separation": sep, "cov": float(prod.mean()) if n else None,
                    "error": float(prod.std() / np.sqrt(n)) if n > 1 else None, "n": n})
    cov[0]["noise_reported"] = float(np.nanmean(N)) if np.isfinite(N).any() else None
    return {"stars": int(np.isfinite(D).any(1).sum()), "t_start": t0, "year": year,
            "mean_delta": [None if not np.isfinite(x) else float(x) for x in mean],
            "mean_delta_error": [None if n_year[k] < 2 else float(sd[k] / np.sqrt(n_year[k])) for k in range(K)],
            "n_stars": n_year.astype(int).tolist(), "cov_by_separation": cov}
