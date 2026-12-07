"""The giants' white noise with the reported errors' scale s fitted within stars, from their short- and next-lag pairs
(design ``giants_noise_v2.md``, "The fits and checks with the scale s"; PLAN T1.30 (a)–(c); study 124's noise-scale
run).

A giant's pair k, epochs 1 (field of view 1) and 2 (field of view 2) at lag λ_k (106.5 or 253.5 min), differs by

    d_k ~ (1 − ε) N(o_i, V_k) + ε t₁(o_i, V_k + w_k²),
    V_k = s(σ₁) σ₁² + s(σ₂) σ₂² + 2 j_i² + b_i λ_k,

o_i the star's fields' offset, j_i its white noise beyond s σ² (instrument and star together), b_i λ what its own signal
adds over the lag (a random walk's: zero at zero lag, the linear extrapolation of ``short_lag.zero_lag``), w_k =
max(k_o √(σ₁² + σ₂²), o_min) the outlier width and the outlier density the likelihood's (``instrument_model.log_outlier``,
ν = 1, ``OUTLIER_SCALE``, ``OUTLIER_FLOOR``), so ε keeps the meaning it has in the star fits. The epoch's variance
v(σ) = s(σ) σ² + j² is ``InstrumentModel.noise_variance``'s form (s the error scale), and the fitted form goes to the
instrument as a noise curve on ``short_lag.CURVE_LOG_SIGMA`` (``noise_curve``), the representation
``InstrumentFit.with_noise_curves`` already holds: no second noise model.

**Each star its own j_i and b_i, integrated over their population.** A fit with one j per bin drove j to zero once
converged (G 11.6–12.5, BP − RP 1.6–2.0, 2026-12-06): the stars' white noise differs. A fit with j_i per star as free
parameters is biased: on pure noise injected on the real pairs (s = 2, c = 0) it returned s ≈ 1.56, c ≈ 0.13, against
s = 1.93, c = 0.01 with the offsets alone; one variance parameter per star from ~45 pairs is the incidental-parameter
problem (within-star moment estimators, tried next, were unbiased without outliers but fragile with them). So j_i and
b_i are **integrated out**: ln j_i ~ N(μ_j + γ (ℓ_i − ℓ_ref), σ_j²), ln b_i ~ N(μ_b, σ_b²), each star's likelihood the
sum over a ``NODES`` × ``NODES`` Gauss–Hermite grid of the two (``_star_grid``, ``_star_loglik``), and the
hyperparameters fitted with s: the marginal likelihood, consistent with a fixed number of pairs a star. Only the
offsets o_i stay per star (a mean, not a variance: it costs s nothing, as the offsets-only fit showed). The bin's j is
the population's median e^{μ_j}, σ_j the stars' spread, γ (M4) its luminosity trend (F2).

Six nested forms, each fitted per (G, colour) bin (``FORMS``):

    M0   s = 1                                   today's form
    M1   s = e^a                                 the scale alone
    M2   s(σ) = e^{a + c ln(σ/σ_ref)}            the scale's dependence on σ within a bin
    M3   M2, j_i² (e^{h·f(ψ₁)} + e^{h·f(ψ₂)}), f = (cos ψ, sin ψ, cos 2ψ, sin 2ψ)      the scan angle
    M4   M2, the population's mean μ_j + γ (ℓ − ℓ_ref)      the stars' luminosity (F2)
    M5   M2, s₁ = s(σ₁) e^{−f/2}, s₂ = s(σ₂) e^{+f/2}       a scale per field of view (a check)
    MW   V = [W(σ₁) + W(σ₂)] e^{2ξ_i} + b_i λ            the free form (2026-12-07)

**MW, the free form.** The epoch's whole white variance is one curve W(σ), ln W piecewise linear in ln(σ/σ_ref) on
``W_KNOTS`` knots at the fitted pairs' σ quantiles (extended linearly beyond the end knots), with no j: a floor (W flat)
and a scale (W ∝ σ²) are both special cases, so the c–j ridge of M2 (j → 0 at G 10.8–11.6 in v1, where the noise is
∝ σ) has nowhere to sit. The stars' spread is a factor e^{2ξ_i} on the whole curve, ξ_i ~ N(0, σ_ξ²) integrated on the
nodes in place of ln j_i (``mj`` held at 0, ``lsj`` = ln σ_ξ); W is the median star's curve.

M5 is a check, not an instrument form: every pair holds one epoch of each field (epoch 1 is always FoV 1's, at either
lag), so the pairs see the fields' scales only through how σ₁² and σ₂² vary apart, and an instrument file's noise curve
has no field. The unpaired epochs lean to FoV 1 (61 % against the paired epochs' 50 %, 623 pilot stars, 2026-12-06),
so a scale that differs between the fields would make the pairs' v(σ) wrong for them; f ≈ 0 says it does not.

σ_ref is the bin's median epoch σ and every quantity is in its units.

Each star's pairs are split in two halves by **visit** (epochs more than ``VISIT_GAP`` apart start a new visit;
alternate visits from a random start per star), so an epoch shared by a short and a next pair never sits in both
halves; the forms are fitted on one half and judged on the other (``evaluate``: each star's joint predictive density
of its held-out pairs under its posterior from the fitted half, and z = (d − ô_i)/√(E[V_k] + var ô_i), E[V_k] the
pair's V averaged over the star's posterior: u + E[j_i²] (×2, or M3's scan-angle factors) + E[b_i] λ_k). Until
2026-12-07 V was taken at the posterior means of ln j_i and ln b_i, e^{⟨ln j⟩} below √E[j²] by Jensen, and without M3's
factor: var z came out 1.07–1.17 where E[V] gives 1.003 and 1.008 (bins 0 and 13, the noise-scale probes).

**The stopping rule** (``fit_form``): L-BFGS stops when the total negative log likelihood has fallen by less than
``tol`` (nats, the whole fit's) over the last ``WINDOW`` iterations. A gradient test (mean per pair < 1e-6, until
2026-12-07) stopped on the c–j ridges after 3–13 iterations, 30–150 nats short of the optimum.

The checks (design's C1–C5): ``cells`` (C1: var(z) by within-star σ quantile, scan angle, sky fold, ecliptic-latitude
band and lag; the bands because the pairs per star follow the scanning law, about 46 short pairs at |β| 40–50° against
21 on the ecliptic and 22 near the poles, so the fit leans on the 45° band),
``single_epoch_slope`` (C2: for an epoch in both a short pair and a next pair, E[(d_s − o)(d_n − o)] = v(σ_e) plus a
per-star constant, so the within-star slope of the product on σ_e² is s, independently of the pairs' regression),
``tails`` (C3), the per-star lag excess (C4, read against ℓ by the summary), ``simulate`` (C5: the same pairs with a
known truth and a granulating, oscillating star behind them).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``a``, ``c``        a, c        ln s at σ_ref and its slope in ln σ
``mj``, ``lsj``     μ_j, ln σ_j the population of ln j_i (j the white noise beyond s σ², per epoch, σ_ref units)
``mb``, ``lsb``     μ_b, ln σ_b the population of ln b_i (the signal's growth per day of lag, σ_ref² units)
``g``               γ           d μ_j / dℓ (M4)
``h``               h₁…h₄       the scan angle's harmonics in ln j² (M3)
``f``               f           ln(s of FoV 2 / s of FoV 1) (M5)
``w``, ``knots``    w_k, κ_k    MW: ln W at the knots κ_k = ln(σ/σ_ref) quantiles (σ_ref² units)
``field``           —           an epoch's field of view (1 or 2)
``le``              logit ε     the pairs' outlier rate
``o``               o_i         the star's offset
``lj``              ln j        the bin's white noise, = μ_j
``sigma_ref``       σ_ref       the bin's median epoch σ [relative flux]
``half``            —           the pair's half (0 or 1, by visit)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A75, "The giants' own white noise"; design
``giants_noise_v2.md``.
"""
from __future__ import annotations

import numpy as np

from .instrument_model import OUTLIER_DOF, OUTLIER_FLOOR, OUTLIER_SCALE

FORMS = ("M0", "M1", "M2", "M3", "M4", "M5", "MW")
LAGS = (106.5 / 1440.0, (360.0 - 106.5) / 1440.0, 0.25)  # short, next (``short_lag.LAGS``), one spin [d]
SPIN = 2                                              # the lag index of a 6 h pair (``six_hour_pairs``)
VISIT_GAP = 1.0                                       # [d] epochs further apart start a new visit
NODES = 8                                             # Gauss–Hermite nodes per star term
WINDOW = 20                                           # iterations the stopping rule looks back over
EPOCH = ("sigma", "t", "psi", "transit")
PARAMS = ("a", "c", "h", "f", "w", "knots", "le", "mj", "lsj", "mb", "lsb", "g", "o")
W_KNOTS = (0.05, 0.35, 0.65, 0.95)                    # MW: the knots' σ quantiles (5 overfit: a 0.14 dip at 300 stars)
FREE = {"M0": ("le", "mj", "lsj", "mb", "lsb"), "M1": ("a", "le", "mj", "lsj", "mb", "lsb"),
        "M2": ("a", "c", "le", "mj", "lsj", "mb", "lsb"), "M3": ("a", "c", "h", "le", "mj", "lsj", "mb", "lsb"),
        "M4": ("a", "c", "g", "le", "mj", "lsj", "mb", "lsb"), "M5": ("a", "c", "f", "le", "mj", "lsj", "mb", "lsb"),
        "MW": ("w", "le", "lsj", "mb", "lsb")}
SLOPE_FORMS = ("M2", "M3", "M4", "M5")                  # the forms with s's slope c in σ


# --- the data ------------------------------------------------------------------------------------------------------

def read_bin(paths, g_range, colour_range, keep=None, min_pairs: int = 12, max_stars: int = 3000, seed: int = 0):
    """One (G, colour) bin's stars from short-lag shards (``short_lag.short_lag``'s files with the per-epoch columns),
    both lags as one table: per pair the star's index, the lag (0 short, 1 next), d and each epoch's σ, t, ψ, transit;
    per star source_id, G, bp_rp. ``keep(source_id) -> bool array`` drops stars first (the held-out sky); stars with
    fewer than ``min_pairs`` short pairs are dropped; at most ``max_stars`` drawn at random (``seed``)."""
    cols = ["d"] + [f"{c}{e}" for c in EPOCH for e in "12"]
    stars = {k: [] for k in ("source_id", "G", "bp_rp")}
    rows = {k: [] for k in ["star", "lag"] + cols}
    n_star = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if "short_sigma1" not in z.files:
                raise ValueError(f"{p}: no per-epoch columns (a shard from before 2026-12-05)")
            G, c, sid = z["G"], z["bp_rp"], np.asarray(z["source_id"], np.int64)
            sel = (G >= g_range[0]) & (G < g_range[1]) & (c >= colour_range[0]) & (c < colour_range[1])
            sel &= z["short_count"] >= min_pairs
            if keep is not None:
                sel &= np.asarray(keep(sid), bool)
            idx = np.flatnonzero(sel)
            if not idx.size:
                continue
            for k, v in (("source_id", sid), ("G", G), ("bp_rp", c)):
                stars[k].append(v[idx])
            for lag_i, name in enumerate(("short", "next")):
                start, count = z[f"{name}_start"][idx], z[f"{name}_count"][idx]
                take = np.concatenate([np.arange(a, a + n) for a, n in zip(start, count, strict=True)]) \
                    if count.sum() else np.zeros(0, int)
                rows["star"].append(n_star + np.repeat(np.arange(idx.size), count))
                rows["lag"].append(np.full(take.size, lag_i, np.int8))
                for col in cols:
                    rows[col].append(np.asarray(z[f"{name}_{col}"])[take])
            n_star += idx.size
    if not n_star:
        return None
    out = {k: np.concatenate(v) for k, v in stars.items()}
    table = {k: np.concatenate(v) for k, v in rows.items()}
    if n_star > max_stars:
        chosen = np.sort(np.random.default_rng(seed).choice(n_star, max_stars, replace=False))
        new = np.full(n_star, -1)
        new[chosen] = np.arange(chosen.size)
        keep_rows = new[table["star"]] >= 0
        table = {k: v[keep_rows] for k, v in table.items()}
        table["star"] = new[table["star"]]
        out = {k: v[chosen] for k, v in out.items()}
    for k in ("sigma1", "sigma2", "psi1", "psi2"):
        table[k] = np.asarray(table[k], float)
    out.update(table)
    out["n_stars"] = int(out["G"].size)
    return out


def split_by_visit(table: dict, seed: int = 0) -> np.ndarray:
    """Each pair's half (0 or 1): the visit of its first epoch, visits alternating from a random start per star."""
    star, t = table["star"], np.asarray(table["t1"], float)
    o = np.lexsort((t, star))
    ts, ss = t[o], star[o]
    new_visit = np.ones(ts.size, bool)
    new_visit[1:] = (ss[1:] != ss[:-1]) | (np.diff(ts) > VISIT_GAP)
    visit_global = np.cumsum(new_visit) - 1
    first = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    visit_in_star = visit_global - visit_global[first][np.searchsorted(first, np.arange(ts.size), side="right") - 1]
    start = np.random.default_rng(seed).integers(0, 2, table["n_stars"])
    half = np.empty(ts.size, np.int8)
    half[o] = (visit_in_star + start[ss]) % 2
    return half


# --- the model -----------------------------------------------------------------------------------------------------

def _units(table, sigma_ref: float):
    """σ₁, σ₂ and d in σ_ref units, each pair's lag [d] and outlier width² w²."""
    s1, s2 = table["sigma1"] / sigma_ref, table["sigma2"] / sigma_ref
    w2 = np.maximum(OUTLIER_SCALE * np.sqrt(s1 ** 2 + s2 ** 2), OUTLIER_FLOOR / sigma_ref) ** 2
    return s1, s2, np.asarray(table["d"], float) / sigma_ref, np.asarray(LAGS)[table["lag"]], w2


def _ell(table, ell_ref: float) -> np.ndarray:
    """Each star's ℓ − ℓ_ref, 0 where unknown."""
    ell = np.asarray(table.get("ell", np.zeros(table["n_stars"])), float)
    return np.where(np.isfinite(ell), ell - ell_ref, 0.0)


def _nodes(k: int = NODES):
    """Gauss–Hermite nodes and log weights for a standard normal (probabilists')."""
    x, w = np.polynomial.hermite_e.hermegauss(k)
    return x, np.log(w / np.sqrt(2 * np.pi))


def _fields(table, idx):
    """Each epoch's field of view: (1, 2) for a pair, both the same for a 6 h pair (``field1``,
    ``field2``)."""
    if "field1" not in table:
        return np.ones(idx.size, np.int8), np.full(idx.size, 2, np.int8)
    return np.asarray(table["field1"])[idx], np.asarray(table["field2"])[idx]


def _arrays(table, idx, sigma_ref: float, var_o=None):
    import jax.numpy as jnp
    s1, s2, d, lam, w2 = (a[idx] for a in _units(table, sigma_ref))
    vo = np.zeros(idx.size) if var_o is None else np.asarray(var_o, float)[table["star"][idx]]
    f1, f2 = _fields(table, idx)
    return {"fs1": jnp.asarray(np.where(f1 == 1, -1.0, 1.0)), "fs2": jnp.asarray(np.where(f2 == 1, -1.0, 1.0)),
            "d": jnp.asarray(d), "s1": jnp.asarray(s1), "s2": jnp.asarray(s2), "lam": jnp.asarray(lam),
            "w2": jnp.asarray(w2), "p1": jnp.asarray(table["psi1"][idx]), "p2": jnp.asarray(table["psi2"][idx]),
            "star": jnp.asarray(table["star"][idx]), "vo": jnp.asarray(vo)}


def _psi_factor(h, psi):
    import jax.numpy as jnp
    return jnp.exp(h[0] * jnp.cos(psi) + h[1] * jnp.sin(psi) + h[2] * jnp.cos(2 * psi) + h[3] * jnp.sin(2 * psi))


def ln_w(w, knots, ln_s, xp=np):
    """MW's ln W at ln(σ/σ_ref) = ``ln_s``: piecewise linear through (κ_k, w_k), extended along the end segments."""
    inner = xp.interp(ln_s, knots, w)
    lo = w[0] + (w[1] - w[0]) / (knots[1] - knots[0]) * (ln_s - knots[0])
    hi = w[-1] + (w[-1] - w[-2]) / (knots[-1] - knots[-2]) * (ln_s - knots[-1])
    return xp.where(ln_s < knots[0], lo, xp.where(ln_s > knots[-1], hi, inner))


def _star_grid(p, x, form, n, ell):
    """Each pair's log density on the (ln j_i, ln b_i) nodes, summed per star: (n, K, K)."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln
    xn, _ = _nodes()
    a = p["a"] if form != "M0" else 0.0
    c = p["c"] if form in SLOPE_FORMS else 0.0
    half_f = 0.5 * p["f"] if form == "M5" else 0.0
    u = (jnp.exp(a + x["fs1"] * half_f + c * jnp.log(x["s1"])) * x["s1"] ** 2
         + jnp.exp(a + x["fs2"] * half_f + c * jnp.log(x["s2"])) * x["s2"] ** 2)
    jfac = (_psi_factor(p["h"], x["p1"]) + _psi_factor(p["h"], x["p2"])) if form == "M3" else 2.0
    if form == "MW":                       # the whole curve, times the star's factor e^{2ξ}
        jfac = (jnp.exp(ln_w(p["w"], p["knots"], jnp.log(x["s1"]), jnp))
                + jnp.exp(ln_w(p["w"], p["knots"], jnp.log(x["s2"]), jnp)))
        u = 0.0 * u
    mean_j = p["mj"] + (p["g"] * ell if form == "M4" else 0.0 * ell)                    # (n,)
    lnj = mean_j[:, None] + jnp.exp(p["lsj"]) * xn[None, :]                              # (n, K)
    lnb = p["mb"] + jnp.exp(p["lsb"]) * xn                                               # (K,)
    j2 = jnp.exp(2 * lnj)[x["star"]]                                                     # (P, K)
    jfac = jfac * jnp.ones_like(x["s1"])
    V = (u[:, None, None] + jfac[:, None, None] * j2[:, :, None]
         + jnp.exp(lnb)[None, None, :] * x["lam"][:, None, None]
         + x["vo"][:, None, None])                                                       # (P, K, K)
    r = (x["d"] - p["o"][x["star"]])[:, None, None]
    eps = 1.0 / (1.0 + jnp.exp(-p["le"]))
    good = -0.5 * (jnp.log(2 * jnp.pi) + jnp.log(V) + r * r / V)
    nu, var = OUTLIER_DOF, V + x["w2"][:, None, None]
    bad = (gammaln(0.5 * (nu + 1)) - gammaln(0.5 * nu) - 0.5 * jnp.log(nu * jnp.pi * var)
           - 0.5 * (nu + 1) * jnp.log1p(r * r / (nu * var)))
    lp = jnp.logaddexp(jnp.log1p(-eps) + good, jnp.log(eps) + bad)
    return jax.ops.segment_sum(lp, x["star"], num_segments=n)


def _star_loglik(S):
    """Each star's marginal log likelihood from its node grid."""
    from jax.scipy.special import logsumexp
    _, lw = _nodes()
    return logsumexp(S + lw[None, :, None] + lw[None, None, :], axis=(1, 2))


def _start(table, idx, sigma_ref):
    import jax.numpy as jnp
    n = table["n_stars"]
    d = np.asarray(table["d"], float)[idx] / sigma_ref
    star = table["star"][idx]
    o = np.zeros(n)
    order = np.argsort(star, kind="stable")
    bounds = np.searchsorted(star[order], np.arange(n + 1))
    for i in range(n):
        seg = d[order[bounds[i]:bounds[i + 1]]]
        o[i] = np.median(seg) if seg.size else 0.0
    return {"a": jnp.asarray(0.0), "c": jnp.asarray(0.0), "h": jnp.zeros(4), "f": jnp.asarray(0.0), "w": jnp.zeros(len(W_KNOTS)), "knots": jnp.asarray(np.linspace(-1.0, 1.0, len(W_KNOTS))), "le": jnp.asarray(np.log(0.005 / 0.995)),
            "mj": jnp.asarray(np.log(0.5)), "lsj": jnp.asarray(np.log(0.5)), "mb": jnp.asarray(np.log(0.5)),
            "lsb": jnp.asarray(np.log(1.5)), "g": jnp.asarray(0.0), "o": jnp.asarray(o)}


def fit_form(table: dict, form: str, mask=None, start: dict | None = None, star_weight=None, max_iter: int = 3000,
             sigma_ref: float | None = None, ell_ref: float = 0.0, tol: float = 0.01, offsets=None) -> dict:
    """The form's maximum marginal likelihood on the pairs ``mask`` selects (all by default): the globals (σ_ref
    units; the populations of ln j_i and ln b_i integrated on the nodes), every star's offset, the negative log
    likelihood and whether it converged: the total negative log likelihood fell by less than ``tol`` nats over the
    last ``WINDOW`` iterations, before ``max_iter``. ``star_weight``: a weight per star (the bootstrap's counts). ``offsets``:
    (o, var o) per star from pairs the fit does not see (``offsets``, cross-fitting): o is then fixed and its variance
    added to every V, which removes the bias a fitted offset puts on the variance (8 % on v with ~25 pairs a star,
    2026-12-06's injections). Parameters the form leaves fixed stay at their starting values."""
    import jax
    import jax.numpy as jnp
    import optax
    if form not in FORMS:
        raise ValueError(f"form {form!r}: one of {FORMS}")
    sigma_ref = float(sigma_ref or np.median(np.r_[table["sigma1"], table["sigma2"]]))
    mask = np.ones(table["d"].size, bool) if mask is None else np.asarray(mask, bool)
    idx = np.flatnonzero(mask)
    n = table["n_stars"]
    x = _arrays(table, idx, sigma_ref, None if offsets is None else offsets[1])
    ell = jnp.asarray(_ell(table, ell_ref))
    w_star = jnp.ones(n) if star_weight is None else jnp.asarray(star_weight, float)
    p0 = dict(start if start is not None else _start(table, idx, sigma_ref))
    if offsets is not None:
        p0["o"] = jnp.asarray(offsets[0], float)
    if form == "MW" and (start is None or not np.any(np.asarray(start.get("w", 0.0)))):
        ln_s = np.log(np.r_[table["sigma1"][idx], table["sigma2"][idx]] / sigma_ref)
        knots = np.quantile(ln_s, W_KNOTS)
        p0["knots"] = jnp.asarray(knots)
        p0["w"] = jnp.asarray(np.log(np.exp(2 * knots) + 1.0))     # a floor of σ_ref plus the reported σ²
        p0["mj"] = jnp.asarray(0.0)
    free = FREE[form] + (("o",) if offsets is None else ())
    fixed = {k: v for k, v in p0.items() if k not in free}
    n_pairs = float(idx.size)

    def nll(q):
        p = {**fixed, **q}
        return -jnp.sum(w_star * _star_loglik(_star_grid(p, x, form, n, ell))) / n_pairs

    q = {k: jnp.asarray(p0[k]) for k in free}
    opt = optax.lbfgs()
    state = opt.init(q)
    value_and_grad = optax.value_and_grad_from_state(nll)

    @jax.jit
    def step(q, state):
        value, grad = value_and_grad(q, state=state)
        updates, state = opt.update(grad, state, q, value=value, grad=grad, value_fn=nll)
        return optax.apply_updates(q, updates), state, value, optax.tree_utils.tree_l2_norm(grad)

    value, gnorm, it, converged = np.inf, np.inf, 0, False
    history = []                                                 # the total nll before each step
    for it in range(max_iter):  # noqa: B007  (the count is reported)
        q, state, value, gnorm = step(q, state)
        history.append(float(value) * n_pairs)
        if len(history) > WINDOW and history[-1 - WINDOW] - history[-1] < tol:
            converged = True
            break
    p = {**fixed, **q}
    out = {k: np.asarray(v) for k, v in p.items()}
    out.update(nll=float(nll(q)) * n_pairs, pairs=int(idx.size), iterations=it + 1, grad_norm=float(gnorm),
               converged=converged, sigma_ref=sigma_ref, ell_ref=float(ell_ref), form=form,
               lj=float(out["mj"]), var_o=None if offsets is None else np.asarray(offsets[1], float))
    return out


def _log_parts_np(r, V, w2):
    """Each pair's log density under the Gaussian and under the outlier component (numpy)."""
    from scipy.special import gammaln
    nu = OUTLIER_DOF
    good = -0.5 * (np.log(2 * np.pi) + np.log(V) + r * r / V)
    var = V + w2
    bad = (gammaln(0.5 * (nu + 1)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi * var)
           - 0.5 * (nu + 1) * np.log1p(r * r / (nu * var)))
    return good, bad


def _population_variance(table, fit, idx):
    """V of the pairs ``idx`` at the populations' medians (j = e^{μ_j}, b = e^{μ_b}; σ_ref units)."""
    s1, s2, _, lam, _ = (a[idx] for a in _units(table, fit["sigma_ref"]))
    sr = fit["sigma_ref"]
    f1, f2 = _fields(table, idx)
    if fit["form"] == "MW":
        return epoch_variance(fit, s1 * sr) / sr ** 2 + epoch_variance(fit, s2 * sr) / sr ** 2 + np.exp(float(fit["mb"])) * lam
    return (scale_at(fit, s1 * sr, f1) * s1 ** 2 + scale_at(fit, s2 * sr, f2) * s2 ** 2 + 2 * np.exp(2 * float(fit["mj"]))
            + np.exp(float(fit["mb"])) * lam)


def offsets(table: dict, fit: dict, mask) -> tuple[np.ndarray, np.ndarray]:
    """Each star's offset from the pairs ``mask`` selects, the mean weighted by each pair's inlier probability under
    the mixture over V (``fit``'s populations' medians and ε; from the star's median, iterated), and its variance Σ_kl w_k w_l Cov(d_k, d_l)/W², the covariance of two pairs sharing an epoch being ± that epoch's v
    (the sign from which field each pair has it in); stars without pairs there get o = 0 and an infinite variance."""
    idx = np.flatnonzero(np.asarray(mask, bool))
    n = table["n_stars"]
    star = table["star"][idx]
    V = _population_variance(table, fit, idx)
    _, _, d, _, w2 = (a[idx] for a in _units(table, fit["sigma_ref"]))
    eps = 1.0 / (1.0 + np.exp(-float(fit["le"])))
    o = np.zeros(n)                                             # from each star's median, then the inlier weights
    order = np.argsort(star, kind="stable")
    bounds = np.searchsorted(star[order], np.arange(n + 1))
    for i in range(n):
        seg = d[order[bounds[i]:bounds[i + 1]]]
        o[i] = np.median(seg) if seg.size else 0.0
    for _ in range(4):
        good, bad = _log_parts_np(d - o[star], V, w2)
        gamma = np.exp(np.log1p(-eps) + good - np.logaddexp(np.log1p(-eps) + good, np.log(eps) + bad))
        w = gamma / V
        W = np.bincount(star, w, n)
        o = np.where(W > 0, np.bincount(star, w * d, n) / np.maximum(W, 1e-300), 0.0)
    var = np.bincount(star, w * w * V, n)                       # the diagonal
    sr = fit["sigma_ref"]
    # pairs sharing an epoch (by transit id): every epoch once per pair it is in, + as epoch 1, − as epoch 2
    m = idx.size
    key = np.r_[star.astype(np.int64) << 40 | (table["transit1"][idx] & ((1 << 40) - 1)),
                star.astype(np.int64) << 40 | (table["transit2"][idx] & ((1 << 40) - 1))]
    row = np.r_[np.arange(m), np.arange(m)]
    sgn = np.r_[np.ones(m), -np.ones(m)]
    sig = np.r_[table["sigma1"][idx], table["sigma2"][idx]]
    o_k = np.argsort(key, kind="stable")
    key, row, sgn, sig = key[o_k], row[o_k], sgn[o_k], sig[o_k]
    sr = fit["sigma_ref"]
    v_e = (epoch_variance(fit, sig) / sr ** 2 if fit["form"] == "MW" else
           scale_at(fit, sig, np.where(sgn > 0, 1, 2)) * (sig / sr) ** 2 + np.exp(2 * float(fit["mj"])))
    for shift in range(1, 4):                                   # an epoch is in at most a few pairs
        same = key[shift:] == key[:-shift]
        if not same.any():
            break
        i, j = np.flatnonzero(same), np.flatnonzero(same) + shift
        ri, rj = row[i], row[j]
        contrib = 2.0 * sgn[i] * sgn[j] * w[ri] * w[rj] * v_e[i]          # both orders of the pair of pairs
        var += np.bincount(star[ri], contrib, n)
    var_o = np.where(W > 0, var / np.maximum(W, 1e-300) ** 2, np.inf)
    return o, np.maximum(var_o, 0.0)


def fit_crossed(table: dict, form: str, train, other, start: dict | None = None, rounds: int = 2, **kw) -> dict:
    """The form on the pairs ``train`` with each star's offset from the pairs ``other`` (``offsets``, cross-fitting):
    a first fit with the offsets free gives the variances the offsets' weights need; then ``rounds`` of offsets from
    ``other`` under the current fit and the fit with them fixed. Stars without pairs in ``other`` are left out
    (weight 0)."""
    first = fit_form(table, form, train, start=start, **kw) if start is None else {**start, "form": form,
                                                                                  "sigma_ref": kw.get("sigma_ref")}
    fit = first
    for _ in range(rounds):
        o, var_o = offsets(table, {**fit, "sigma_ref": first["sigma_ref"]}, other)
        keep = np.isfinite(var_o)
        sw = keep.astype(float) * (1.0 if kw.get("star_weight") is None else np.asarray(kw["star_weight"], float))
        kw2 = {k: v for k, v in kw.items() if k not in ("star_weight", "sigma_ref")}
        fit = fit_form(table, form, train, start=_params(fit), star_weight=sw, sigma_ref=first["sigma_ref"],
                       offsets=(o, np.where(keep, var_o, 0.0)), **kw2)
    return fit


def _params(fit: dict) -> dict:
    import jax.numpy as jnp
    return {k: jnp.asarray(fit[k]) for k in PARAMS}


def star_posterior(table: dict, fit: dict, mask) -> np.ndarray:
    """Each star's posterior over the (ln j_i, ln b_i) nodes from the pairs ``mask`` selects: log weights (n, K, K)."""
    import jax.numpy as jnp
    idx = np.flatnonzero(np.asarray(mask, bool))
    x = _arrays(table, idx, fit["sigma_ref"], fit.get("var_o"))
    S = np.asarray(_star_grid(_params(fit), x, fit["form"], table["n_stars"],
                              jnp.asarray(_ell(table, fit["ell_ref"]))))
    _, lw = _nodes()
    post = S + lw[None, :, None] + lw[None, None, :]
    return post - np.logaddexp.reduce(post.reshape(post.shape[0], -1), axis=1)[:, None, None]


def star_terms(table: dict, fit: dict, post) -> dict:
    """Each star's posterior means of ln j_i and ln b_i, and of j_i² and b_i, the terms V is linear in (σ_ref units),
    from ``star_posterior``'s weights."""
    xn, _ = _nodes()
    ell = _ell(table, fit["ell_ref"])
    mean_j = float(fit["mj"]) + (float(fit["g"]) * ell if fit["form"] == "M4" else 0.0 * ell)
    lnj = mean_j[:, None] + np.exp(float(fit["lsj"])) * xn[None, :]
    lnb = float(fit["mb"]) + np.exp(float(fit["lsb"])) * xn
    w = np.exp(post)
    wj, wb = w.sum(axis=2), w.sum(axis=1)
    return {"lnj_star": np.sum(wj * lnj, axis=1), "lnb_star": np.sum(wb * lnb[None, :], axis=1),
            "j2_star": np.sum(wj * np.exp(2 * lnj), axis=1), "b_star": np.sum(wb * np.exp(lnb)[None, :], axis=1)}


def _j_factor(fit: dict, psi1, psi2) -> np.ndarray:
    """What multiplies j_i² in a pair's V: 2, or under M3 the two epochs' scan-angle factors e^{h·f(ψ)}."""
    if fit["form"] != "M3":
        return 2.0 * np.ones(np.shape(psi1))
    h = np.asarray(fit["h"], float)

    def one(psi):
        return np.exp(h[0] * np.cos(psi) + h[1] * np.sin(psi) + h[2] * np.cos(2 * psi) + h[3] * np.sin(2 * psi))
    return one(np.asarray(psi1, float)) + one(np.asarray(psi2, float))


def _mean_variance(table: dict, fit: dict, idx, terms) -> np.ndarray:
    """Each pair's V averaged over its star's posterior: u + (j factor) E[j_i²] + E[b_i] λ_k, the variance of the
    predictive density of d (a scale mixture of normals has the mixture's mean variance)."""
    sr = fit["sigma_ref"]
    s1, s2, _, lam, _ = (a[idx] for a in _units(table, sr))
    star = table["star"][idx]
    f1, f2 = _fields(table, idx)
    if fit["form"] == "MW":
        u = np.zeros(idx.size)
        jf = (epoch_variance(fit, s1 * sr) + epoch_variance(fit, s2 * sr)) / sr ** 2
    else:
        u = scale_at(fit, s1 * sr, f1) * s1 ** 2 + scale_at(fit, s2 * sr, f2) * s2 ** 2
        jf = _j_factor(fit, table["psi1"][idx], table["psi2"][idx])
    return u + jf * terms["j2_star"][star] + terms["b_star"][star] * lam


def evaluate(table: dict, fit: dict, mask=None, train=None, offsets=None) -> dict:
    """The fit judged on the pairs ``mask`` selects (the held-out half). With ``train`` (the pairs the fit saw), each
    star's (ln j_i, ln b_i) posterior from them: the held-out pairs' joint predictive log density per star
    (``star_log_predictive``), and for each pair V averaged over the star's posterior (E[j_i²], E[b_i], and M3's
    scan-angle factor: ``_mean_variance``) and z = (d − ô_i)/√(V + var ô_i),
    var ô_i = 1/Σ_train 1/V_k the offset's own error. Without ``train``, the population's prior over the nodes.
    ``offsets``: (o, var o) per star from pairs other than ``mask``'s (cross-fitting), in place of the fit's own and of
    the var ô above."""
    import jax.numpy as jnp
    from scipy.special import logsumexp
    mask = np.ones(table["d"].size, bool) if mask is None else np.asarray(mask, bool)
    n = table["n_stars"]
    if train is not None:
        post = star_posterior(table, fit, train)
    else:
        _, lw = _nodes()
        post = np.broadcast_to(lw[None, :, None] + lw[None, None, :], (n, lw.size, lw.size))
    fo = fit if offsets is None else {**fit, "o": np.asarray(offsets[0], float)}
    idx = np.flatnonzero(mask)
    x = _arrays(table, idx, fit["sigma_ref"], None if offsets is None else offsets[1])
    S = np.asarray(_star_grid(_params(fo), x, fit["form"], n, jnp.asarray(_ell(table, fit["ell_ref"]))))
    seen = np.bincount(table["star"][idx], minlength=n) > 0
    star_lp = np.where(seen, logsumexp(post + S, axis=(1, 2)), 0.0)
    terms = star_terms(table, fit, post)
    _, _, d, _, w2 = (a[idx] for a in _units(table, fit["sigma_ref"]))
    star = table["star"][idx]
    V = _mean_variance(table, fit, idx, terms)
    var_o = np.zeros(n)
    if offsets is not None:
        var_o = np.asarray(offsets[1], float)
    elif train is not None:
        tr = np.flatnonzero(np.asarray(train, bool))
        st = table["star"][tr]
        prec = np.bincount(st, 1.0 / _mean_variance(table, fit, tr, terms), n)
        var_o = np.where(prec > 0, 1.0 / np.maximum(prec, 1e-300), 0.0)
    r = d - np.asarray(fo["o"])[star]
    return {"star_log_predictive": star_lp, "log_density": star_lp[seen], "V": V,
            "z": r / np.sqrt(V + var_o[star]), "r": r, "w2": w2, **terms}


def scale_at(fit: dict, sigma, field=None) -> np.ndarray:
    """s(σ) of the fit, σ in relative flux; under M5 the scale of the epoch's ``field`` (1 or 2, per epoch or one for
    all), or the two fields' mean e^a cosh(f/2) without one (an epoch of either field, equally likely)."""
    if fit["form"] == "MW":                    # W(σ)/σ²: the curve as a scale, no j beside it
        ln_s = np.log(np.asarray(sigma, float) / fit["sigma_ref"])
        return np.exp(ln_w(np.asarray(fit["w"], float), np.asarray(fit["knots"], float), ln_s) - 2 * ln_s)
    a = float(fit["a"]) if fit["form"] != "M0" else 0.0
    c = float(fit["c"]) if fit["form"] in SLOPE_FORMS else 0.0
    s = np.exp(a + c * np.log(np.asarray(sigma, float) / fit["sigma_ref"]))
    if fit["form"] != "M5":
        return s
    half_f = 0.5 * float(fit["f"])
    if field is None:
        return s * np.cosh(half_f)
    return s * np.exp(np.where(np.asarray(field) == 1, -half_f, half_f))


def epoch_variance(fit: dict, sigma) -> np.ndarray:
    """The epoch's white-noise variance v(σ) = s(σ) σ² + j² [relative flux²], j the bin's √median j_i² (the scan
    angle's harmonics averaged out)."""
    sigma = np.asarray(sigma, float)
    if fit["form"] == "MW":                    # MW: W(σ) of the median star (ξ = 0)
        return scale_at(fit, sigma) * sigma ** 2
    return scale_at(fit, sigma) * sigma ** 2 + (np.exp(float(fit["lj"])) * fit["sigma_ref"]) ** 2


def noise_curve(fit: dict, log_sigma) -> np.ndarray:
    """ln v on the grid ``log_sigma`` (ln σ): the form as the instrument's noise curve
    (``InstrumentFit.with_noise_curves``)."""
    return np.log(epoch_variance(fit, np.exp(np.asarray(log_sigma, float))))


def bootstrap(table: dict, fit: dict, mask, n: int = 8, seed: int = 1, max_iter: int = 800) -> list[dict]:
    """``n`` refits with the stars resampled (multinomial counts as weights; stars, not pairs, are the independent
    units), each started from ``fit``: each refit's globals (the input of ``spread`` and ``log_v_spread``)."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        wts = rng.multinomial(table["n_stars"], np.full(table["n_stars"], 1.0 / table["n_stars"]))
        f = fit_form(table, fit["form"], mask, start=_params(fit), star_weight=wts, max_iter=max_iter,
                     sigma_ref=fit["sigma_ref"], ell_ref=fit["ell_ref"],
                     offsets=None if fit.get("var_o") is None else (fit["o"], fit["var_o"]))
        draws.append({k: f[k] for k in ("a", "c", "f", "w", "knots", "mj", "lsj", "mb", "lsb", "g", "le", "form",
                                        "sigma_ref")})
    return draws


def spread(draws) -> dict:
    """The bootstrap's standard deviation of each scalar global."""
    names = ("a", "c", "f", "mj", "lsj", "g", "le")
    return {k: float(np.std([float(d[k]) for d in draws], ddof=1)) for k in names}


def log_v(fit: dict, sigma) -> np.ndarray:
    """ln v(σ) of a fit (or a bootstrap draw), σ in relative flux."""
    return np.log(epoch_variance({**fit, "lj": fit["mj"]}, sigma))


def log_v_spread(draws, sigma) -> np.ndarray:
    """The bootstrap's standard deviation of ln v at each σ: what the instrument uses, well measured even where s and j
    trade against each other (a bin's σ spans a factor ~2–4, so s σ² and j² are partly degenerate)."""
    return np.std([log_v(d, sigma) for d in draws], axis=0, ddof=1)


# --- the checks ----------------------------------------------------------------------------------------------------

def within_star_quantile(table: dict, n: int = 4) -> np.ndarray:
    """Each pair's quantile (0 … n − 1) of σ₁² + σ₂² among its own star's pairs at the same lag."""
    s2 = table["sigma1"] ** 2 + table["sigma2"] ** 2
    key = table["star"] * 2 + table["lag"]
    o = np.lexsort((s2, key))
    ks = key[o]
    first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    group = np.searchsorted(first, np.arange(ks.size), side="right") - 1
    size = np.diff(np.r_[first, ks.size])
    rank = np.arange(ks.size) - first[group]
    q = np.empty(ks.size, int)
    q[o] = np.minimum((rank * n) // np.maximum(size[group], 1), n - 1)
    return q


def _clipped_var(z, clip: float = 5.0):
    """var(z) over |z| < clip, its error √(2/n)·var, and the count (a 5σ clip removes 6 × 10⁻⁷ of a Gaussian)."""
    z = z[np.abs(z) < clip]
    if z.size < 30:
        return np.nan, np.nan, int(z.size)
    v = float(np.mean(z * z))
    return v, v * np.sqrt(2.0 / z.size), int(z.size)


def cells(table: dict, z, mask, fold, band=None) -> dict:
    """C1: var(z) (clipped at 5) over all, by lag, by within-star σ quartile and lag, by scan-angle sextant of the
    first epoch, by sky fold and by ecliptic-latitude ``band`` (per star, −1 unknown; the scanning law sets the pairs
    per star by it); each (var, its error, count). The test of s is the flatness across the within-star σ quartiles: a
    wrong s(σ) tilts them whatever the stars' own terms."""
    m = np.flatnonzero(mask)
    lag, q = table["lag"][m], within_star_quantile(table)[m]
    psi_bin = np.floor((np.mod(table["psi1"][m], np.pi)) / (np.pi / 6)).astype(int).clip(0, 5)
    f = np.asarray(fold)[table["star"][m]]
    out = {"all": _clipped_var(z), "lag": [_clipped_var(z[lag == k]) for k in (0, 1)],
           "sigma_quartile": [[_clipped_var(z[(lag == k) & (q == i)]) for i in range(4)] for k in (0, 1)],
           "psi_sextant": [_clipped_var(z[psi_bin == i]) for i in range(6)],
           "sky_fold": [_clipped_var(z[f == i]) for i in range(int(np.max(fold)) + 1)] if np.max(fold) >= 0 else []}
    if band is not None:
        bb = np.asarray(band)[table["star"][m]]
        out["ecliptic_band"] = [_clipped_var(z[bb == i]) for i in range(int(np.max(band)) + 1)]
    return out


def tails(fit: dict, ev: dict) -> dict:
    """C3: the observed shares of z > 3, z < −3 and |z| > 5 against the mixture's prediction."""
    from scipy.stats import norm, t
    eps = 1.0 / (1.0 + np.exp(-float(fit["le"])))
    z, V, w2 = ev["z"], ev["V"], ev["w2"]
    scale = np.sqrt((V + w2) / V)            # the outlier component's width in z units
    pred3 = (1 - eps) * norm.sf(3) + eps * t.sf(3 / scale, OUTLIER_DOF)
    pred5 = 2 * ((1 - eps) * norm.sf(5) + eps * t.sf(5 / scale, OUTLIER_DOF))
    n = z.size
    return {"n": int(n), "above_3": float(np.mean(z > 3)), "below_3": float(np.mean(z < -3)),
            "beyond_5": float(np.mean(np.abs(z) > 5)), "pred_3_each_side": float(np.mean(pred3)),
            "pred_beyond_5": float(np.mean(pred5))}


def single_epoch_slope(table: dict, fit: dict, z_clip: float = 5.0, n_boot: int = 200, seed: int = 2) -> dict:
    """C2: for each epoch in both a short and a next pair of one star (by transit id), the product of the two pairs'
    offsets-removed differences, oriented so that the shared epoch enters both with the same sign, regressed within
    stars on the shared epoch's σ² (σ_ref units): the slope, its bootstrap error over stars, and the same slope for the
    fit's own v(σ) at the same epochs (what the slope should be)."""
    ev = evaluate(table, fit)
    keep = np.abs(ev["z"]) < z_clip
    r = ev["r"]
    sr = fit["sigma_ref"]
    rows = []
    for e_s in (1, 2):
        for e_n in (1, 2):
            s_idx = np.flatnonzero((table["lag"] == 0) & keep)
            n_idx = np.flatnonzero((table["lag"] == 1) & keep)
            ks = table["star"][s_idx].astype(np.int64) << 40 | (table[f"transit{e_s}"][s_idx] & ((1 << 40) - 1))
            kn = table["star"][n_idx].astype(np.int64) << 40 | (table[f"transit{e_n}"][n_idx] & ((1 << 40) - 1))
            common, ia, ib = np.intersect1d(ks, kn, assume_unique=False, return_indices=True)
            if not common.size:
                continue
            a, b = s_idx[ia], n_idx[ib]
            sign = (1.0 if e_s == 1 else -1.0) * (1.0 if e_n == 1 else -1.0)
            sig = table[f"sigma{e_s}"][a] / sr
            rows.append((table["star"][a], sign * r[a] * r[b], sig ** 2, epoch_variance(fit, sig * sr) / sr ** 2))
    if not rows:
        return {"epochs": 0, "slope": np.nan, "slope_err": np.nan, "model_slope": np.nan}
    star = np.concatenate([x[0] for x in rows])
    y, x, m = (np.concatenate([row[k] for row in rows]) for k in (1, 2, 3))

    def within(star, x, y):
        n = np.bincount(star, minlength=table["n_stars"]).astype(float)
        ok = n[star] >= 2
        mx = np.bincount(star, x, table["n_stars"]) / np.maximum(n, 1)
        my = np.bincount(star, y, table["n_stars"]) / np.maximum(n, 1)
        dx, dy = (x - mx[star])[ok], (y - my[star])[ok]
        return float(np.sum(dx * dy) / np.sum(dx * dx)) if np.sum(dx * dx) > 0 else np.nan

    slope, model = within(star, x, y), within(star, x, m)
    rng = np.random.default_rng(seed)
    order = np.argsort(star, kind="stable")
    bounds = np.searchsorted(star[order], np.arange(table["n_stars"] + 1))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, table["n_stars"], table["n_stars"])
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in pick])
        new_star = np.repeat(np.arange(pick.size), np.diff(bounds)[pick])
        boots.append(within(new_star, x[idx], y[idx]))
    return {"epochs": int(y.size), "slope": slope, "slope_err": float(np.nanstd(boots, ddof=1)), "model_slope": model}


def star_lag_excess(table: dict, ev: dict, mask) -> dict:
    """C4's per-star numbers on the pairs ``mask`` selects: mean z² (clipped at 5) at each lag and the counts."""
    m = np.flatnonzero(mask)
    star, lag, z = table["star"][m], table["lag"][m], ev["z"]
    ok = np.abs(z) < 5
    out = {}
    for k, name in ((0, "short"), (1, "next")):
        sel = ok & (lag == k)
        n = np.bincount(star[sel], minlength=table["n_stars"])
        s = np.bincount(star[sel], z[sel] ** 2, table["n_stars"])
        out[f"z2_{name}"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        out[f"n_{name}"] = n
    return out


# --- the fields of view from the 6 h pairs ------------------------------------------------------------------------------------

def six_hour_pairs(table: dict, lag: float = LAGS[SPIN], lag_tol: float = 0.02) -> dict:
    """The 6 h pairs: two epochs of one field of view one spin apart, from two pairs that share an epoch. Every pair is
    FoV 1's epoch minus FoV 2's (d = y₁ − y₂ + o_i), so two pairs sharing their FoV 2 epoch differ by y₁ − y₁′, two FoV 1 epochs, and two
    sharing their FoV 1 epoch by y₂′ − y₂, two FoV 2 epochs; the offset o_i and the shared epoch cancel. In a visit
    (FoV 1 at t, FoV 2 at t + 106.5 min, FoV 1 at t + 6 h, FoV 2 at t + 6 h + 106.5 min) both kinds are one spin
    apart, so the star's signal adds the same to each. Kept: differences ``lag`` ± ``lag_tol`` days apart. Returns a
    table in ``read_bin``'s layout (lag index ``SPIN``, ``field1`` = ``field2`` the field, the stars as given), for
    ``fit_form`` with the offsets fixed at zero (``six_hour_fit``)."""
    cols = ("star", "d", "sigma1", "sigma2", "t1", "t2", "psi1", "psi2", "transit1", "transit2", "field1")
    out = {k: [] for k in cols}
    star = np.asarray(table["star"])
    d = np.asarray(table["d"], float)
    for field, shared, other in ((1, "2", "1"), (2, "1", "2")):
        key = star.astype(np.int64) << 40 | (np.asarray(table[f"transit{shared}"], np.int64) & ((1 << 40) - 1))
        o = np.argsort(key, kind="stable")
        same = np.flatnonzero(key[o][1:] == key[o][:-1])
        a, b = o[same], o[same + 1]
        t = np.asarray(table[f"t{other}"], float)
        ok = (np.abs(np.abs(t[a] - t[b]) - lag) < lag_tol) & (table[f"transit{other}"][a] != table[f"transit{other}"][b])
        a, b = a[ok], b[ok]
        out["star"].append(star[a])
        out["d"].append(d[a] - d[b])
        for k, src in (("sigma", "sigma"), ("t", "t"), ("psi", "psi"), ("transit", "transit")):
            out[f"{k}1"].append(np.asarray(table[f"{src}{other}"])[a])
            out[f"{k}2"].append(np.asarray(table[f"{src}{other}"])[b])
        out["field1"].append(np.full(a.size, field, np.int8))
    new = {k: np.concatenate(v) for k, v in out.items()}
    new["field2"] = new["field1"].copy()
    new["lag"] = np.full(new["d"].size, SPIN, np.int8)
    for k in ("source_id", "G", "bp_rp", "ell"):
        if k in table:
            new[k] = table[k]
    new["n_stars"] = table["n_stars"]
    return new


def six_hour_fit(table: dict, sigma_ref: float, start: dict | None = None, n_boot: int = 8, seed: int = 1,
              max_iter: int = 3000) -> dict:
    """M5 on the 6 h pairs (``six_hour_pairs``), the offsets fixed at zero (they cancel): f = ln(s₂/s₁) seen directly,
    each difference's two epochs in one field, with the stars' j_i and b_i integrated as for the pairs (b_i λ at one
    spin). The fit (``f``, ``a``, …) and f's error from ``n_boot`` resamples of the stars."""
    zeros = np.zeros(table["n_stars"])
    fit = fit_form(table, "M5", start=start, sigma_ref=sigma_ref, offsets=(zeros, zeros), max_iter=max_iter)
    draws = bootstrap(table, fit, np.ones(table["d"].size, bool), n=n_boot, seed=seed) if n_boot else []
    fit["f_err"] = float(np.std([float(d["f"]) for d in draws])) if draws else float("nan")
    return fit


# --- injection (C5) ------------------------------------------------------------------------------------------------

def simulate(table: dict, truth: dict, seed: int = 0) -> tuple[np.ndarray, dict]:
    """The pairs' differences d drawn again on the same epochs (σ, t, ψ, transit) from a known noise model and a star
    signal behind them: per epoch v = s(σ) σ² + j² (``truth``: s_ref, c, j as a share of σ_ref, eps per epoch; f, 0 by
default, M5's ln ratio of FoV 2's scale to FoV 1's; j_spread, 0 by default, the spread of ln j_i about ln j), an
    outlier epoch drawn with probability eps from the likelihood's outlier density; per star an offset, and a signal
    with granulation (exponential kernel, timescale 1/(2π · 0.3 ν_max), rms 3383 ppm ν_max^−0.609, Kallinger et al.
    2014's scaling, times ``truth["signal"]``, 1 by default) and oscillations (a damped cosine at ν_max, half the
    granulation's rms), ν_max log-uniform over 1–30 µHz. Returns the new d and the per-star truth."""
    rng = np.random.default_rng(seed)
    sr = float(np.median(np.r_[table["sigma1"], table["sigma2"]]))
    n = table["n_stars"]
    numax_uhz = np.exp(rng.uniform(np.log(1.0), np.log(30.0), n))
    nu = numax_uhz / 11.574074                                   # d⁻¹
    amp_gran = truth.get("signal", 1.0) * 3383e-6 * numax_uhz ** -0.609     # Kallinger et al. 2014's granulation
    amp_osc = 0.5 * amp_gran                                                # amplitude scaling (Kepler band)
    tau_g = 1.0 / (2 * np.pi * 0.3 * nu)
    tau_o = 5.0 / nu
    offset = rng.normal(0.0, 2 * sr, n)
    d = np.empty(table["d"].size)
    s_ref, c = truth["s_ref"], truth["c"]
    j_star = truth["j"] * sr * np.exp(truth.get("j_spread", 0.0) * rng.standard_normal(n))
    order = np.argsort(table["star"], kind="stable")
    bounds = np.searchsorted(table["star"][order], np.arange(n + 1))
    for i in range(n):
        rows = order[bounds[i]:bounds[i + 1]]
        if not rows.size:
            continue
        tr = np.r_[table["transit1"][rows], table["transit2"][rows]]
        tt = np.r_[table["t1"][rows], table["t2"][rows]]
        ss = np.r_[table["sigma1"][rows], table["sigma2"][rows]]
        uniq, first, inv = np.unique(tr, return_index=True, return_inverse=True)
        t_e, s_e = tt[first], ss[first]
        dt = np.abs(t_e[:, None] - t_e[None, :])
        K = (amp_gran[i] ** 2 * np.exp(-dt / tau_g[i])
             + amp_osc[i] ** 2 * np.exp(-dt / tau_o[i]) * np.cos(2 * np.pi * nu[i] * dt))
        K[np.diag_indices_from(K)] += 1e-12
        signal = np.linalg.cholesky(K) @ rng.standard_normal(uniq.size)
        field_f = np.where(first < rows.size, -0.5, 0.5) * truth.get("f", 0.0)     # epoch 1 is FoV 1's
        v = s_ref * np.exp(field_f) * (s_e / sr) ** c * s_e ** 2 + j_star[i] ** 2
        noise = rng.normal(0.0, np.sqrt(v))
        out = rng.random(uniq.size) < truth["eps"]
        w = np.maximum(OUTLIER_SCALE * s_e, OUTLIER_FLOOR)
        noise[out] = np.sqrt(v[out] + w[out] ** 2) * rng.standard_cauchy(out.sum())
        y = signal + noise
        e1, e2 = inv[:rows.size], inv[rows.size:]
        d[rows] = y[e1] - y[e2] + offset[i]
    return d, {"numax_uhz": numax_uhz, "amp_osc": amp_osc, "offset": offset, "sigma_ref": sr, "j": j_star}
