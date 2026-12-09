"""
Study 86: T1's selection in the population fit (audit B3; lab notebook A65).

T1 keeps a star on quantities measured from its data (``stars.selection.T1_BOX``): log L 2.5–3.7 and T_eff 3300–5200 K from
the thermometer, G 8–13, at least 30 G rows, and the robust G scale ŝ_G ≤ 0.1 (the signal's rms, in relative flux).
The population fit must know how its stars were chosen. Five parts:

  1. ``edge``: the cut on the *measured* luminosity. Errors carry stars in across the box's edges. A T1-like survey
     (the population model's stars, their luminosities thinned to fall 14× across 2.5–3.7 as the December list's do,
     study 71; σ_ℓ̂ 0.03 → 0.18 dex along the branch, correlated with τ̂'s, audit B2; 6000 stars) fitted three ways:
     cut on the true ℓ; cut on ℓ̂ without the selection term; cut on ℓ̂ with it (``exponent_fit.Survey.box``, audit B3a).
  2. ``share``: how many of T1's stars the cut on ŝ_G removes. Study 41's DR3 sample holds T1-like giants with epoch
     photometry, in DR3 the variable candidates only; the long-period variables' rms is 0.921 A/√2 from their
     catalogued G semi-amplitude (Lebzelter et al. 2023). Every star with an rms above 0.1 is a variable candidate,
     so in each 0.2 dex luminosity bin the share removed from T1 is the variables' share above 0.1 times the share of
     the December list's T1 stars that DR3 flags VARIABLE (study 71's subsample and
     luminosities).
  3. ``tail``: is the LPVs' log rms a normal near the cut? Its quantiles, each luminosity bin's median removed, against
     a normal of the core's width.
  4. ``ogle``: how the amplitude depends on ν_max at fixed luminosity, the number the cut's bias rests on. DR3's LPV
     frequencies are mostly long secondary periods, so OGLE-III's LMC catalogue (Soszyński et al. 2009; study 73's
     download): OSARGs and SRVs at I 13–16.5 (T1's luminosities at the LMC), their Wesenheit W = I − 1.55 (V − I).
     On one period–luminosity ridge (one radial order) a mode's period at fixed W and colour scales as Δν⁻¹ ∝ M^−½,
     and ν_max ∝ M, so d log ν_max = −2 d log P: the slope of log A against the period's offset from the ridge, at
     fixed W and V − I, gives d log A / d log ν_max. The ridges are found as peaks of log P + s (W − 13), s chosen to
     make the sharpest one sharpest; the band ±0.035 dex; A the primary period's I amplitude, or all three periods'
     in quadrature (what a cut on the total rms sees).
  5. ``bias``: what the cut does to the exponents, against that slope. The population model's stars (falling
     luminosities as in 1), their amplitudes from its amplitude relation with slope b; in each 0.2 dex bin the largest
     amplitudes removed in part 2's measured shares; the fit (Gaussian y, the stars' own covariances not needed: no
     cut on ℓ̂ here) on all stars and on the kept ones; the shift in a_g and a_ρ, for b = 0, −0.71 (the model's) and
     −1.3 (part 4's OSARGs), two seeds each.
  6. ``table``: T1's population as the rehearsal draws it (audit B3c), written as a module the package imports
     (``population_inference.t1_list_table``, so that a cluster job has it with the code): the December list's stars
     (study 71's subsample and luminosities, G 7.5–13.5, T_eff in T1's range) per 0.1 dex of log L over 2.2–4.0, each
     bin's share of the stars, its share DR3 flags VARIABLE, and 16 (G, ϖ/σ_ϖ) pairs drawn from its stars; the LPVs'
     share of the variables and their log rms (median, core width), from parts 2 and 3. The list's luminosities are
     measured (ϖ/σ_ϖ > 2): their spread is the true function's widened by their errors, accepted for a rehearsal.
  7. ``survey``: the rehearsal's survey drawn as T1's (``rehearsal-survey --t1``: part 6's table, each star's own
     errors, T1's S/N mix, light curves on DR4's sampling, T1's cut on the measured values, ŝ_G from the rows) and the
     population fit on it with each star's true (log νmax, log Δν) as its measurement (no per-star stage: the fit's
     side alone), with and without the selection term (``--domain t1``). The cut on ŝ_G is applied, not modelled.

Numbers ``sel…``, figure bh01, ``data/t1_selection/results.json``. On the laptop, about 15 minutes (the dust maps, the
DR3 sample and the December list in ``data/``, OGLE's tables in ``data/ogle_lmc_lpv``):

    python studies/86_t1_selection.py [--part edge|share|tail|ogle|bias|table|survey]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

OUT = support.DATA / "t1_selection"
L_BINS = np.arange(2.5, 3.71, 0.2)          # 0.2 dex bins over T1's luminosities
LUMINOSITY_RATIO = 14.0                     # the list's stars at log L 2.5 over 3.7 (study 71, snmListLumRatio)
CUT = 0.1                                   # T1's ŝ_G cut [relative flux]
SLOPES = (0.0, -0.71, -1.3)                 # amplitude exponents of ν_max tried in part 5
SEEDS = (3, 4)
OGLE_I = (13.0, 16.5)
OGLE_BAND = 0.035                           # dex about a ridge
WESENHEIT = 1.55


def study71():
    spec = importlib.util.spec_from_file_location("s71", Path(__file__).parent / "71_snr_mix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def thin_to_falling(s: dict, lo: float, rng) -> dict:
    """The population's stars (uniform in ℓ) thinned so that their number falls ``LUMINOSITY_RATIO``× over 1.2 dex."""
    keep = rng.random(len(s["l"])) < 10 ** (-np.log10(LUMINOSITY_RATIO) / 1.2 * (s["l"] - lo))
    return {k: np.asarray(v)[keep] for k, v in s.items()}


# ---------------------------------------------------------------- 1. the cut on measured luminosity
def edge(n: int = 6000, seed: int = 8) -> dict:
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.hierarchical_model import SIG_OUT
    from gaia_asteroseismology.population_inference.population_model import default_population
    pop = default_population(template=True, log_l_range=(1.9, 4.3), anchor_fraction=0.05)
    rng = np.random.default_rng(seed + 1)
    s = thin_to_falling(pop.sample(120000, np.random.default_rng(seed)), 1.9, rng)
    m = len(s["l"])
    sl, st, rho = np.clip(0.03 + 0.15 * (s["l"] - 2.5) / 1.2, 0.02, None), 0.006, 0.6
    R = np.zeros((m, 3, 3))
    R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = sl**2, st**2, 0.01
    R[:, 0, 1] = R[:, 1, 0] = rho * sl * st
    e = rng.standard_normal((m, 2)) @ np.array([[1, 0], [rho, np.sqrt(1 - rho**2)]]).T * np.stack([sl, np.full(m, st)], 1)
    L = s["l"] + e[:, 0] + s["outlier"] * rng.normal(0, SIG_OUT, m)
    T = s["tau"] + e[:, 1]
    comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in s["logy"]]
    truth = ef.truth_theta(pop.hyper, population=pop)
    out = {}
    for name, on, box in (("true", s["l"], None), ("measured", L, None), ("term", L, [2.5, 3.7, -np.inf, np.inf])):
        i = np.flatnonzero((on >= 2.5) & (on <= 3.7))[:n]
        r = ef.fit(ef.Survey.build([comps[j] for j in i], L[i], T[i], s["M_obs"][i], R_obs=R[i], box=box), maxiter=1500)
        out[name] = {k: [r["theta"][k], r["error"][k]] for k in ("a_g", "a_rho")}
        if name == "measured":
            out["scattered_in"] = float(np.mean((s["l"][i] < 2.5) | (s["l"][i] > 3.7)))
        print(f"edge {name}: a_g {r['theta']['a_g']:.3f} ± {r['error']['a_g']:.3f}, "
              f"a_rho {r['theta']['a_rho']:.3f} ± {r['error']['a_rho']:.3f}", flush=True)
    out["truth"] = {k: truth[k] for k in ("a_g", "a_rho")}
    return out


# ---------------------------------------------------------------- 2. the share the rms cut removes
def dr3_variables():
    """Study 41's T1-like giants (FLAME's L, GSP-Phot's T_eff, G 8–13): log L, T_eff, the LPV flag, the rms."""
    s71 = study71()
    z = np.load(support.DATA / "dr3_rehearsal" / "sample.npz", allow_pickle=True)
    L = np.log10(np.asarray(z["lum_flame"], float))
    T = np.asarray(z["teff_gspphot"], float)
    G = np.asarray(z["phot_g_mean_mag"], float)
    amp = np.asarray(z["lpv_amplitude"], float)
    flag = np.asarray(z["phot_variable_flag"]).astype(str)
    k = (L >= 2.5) & (L <= 3.7) & (T >= 3300) & (T <= 5200) & (G >= 8) & (G <= 13)
    lpv = np.isfinite(amp[k]) & (amp[k] > 0)
    rms = np.where(lpv, s71.LPV_RMS_PER_AMPLITUDE * np.nan_to_num(amp[k]), 0.0)
    return L[k], T[k], lpv, rms, float(np.mean(flag[k] == "VARIABLE"))


def share() -> dict:
    s71 = study71()
    from gaia_asteroseismology.stars.selection import T1_BOX
    L, _, lpv, rms, variable_flag = dr3_variables()

    ll, tt, gg, ep = s71.december_luminosities()          # ep: DR3 flags the star VARIABLE (study 71's own split)
    in_t1 = (ll >= 2.5) & (ll <= 3.7) & (tt >= T1_BOX.teff[0]) & (tt <= T1_BOX.teff[1]) & (gg >= 8) & (gg <= 13)
    bins = []
    for a, b in zip(L_BINS[:-1], L_BINS[1:], strict=True):
        m_list, m_var = in_t1 & (ll >= a) & (ll < b), (L >= a) & (L < b)
        bins.append({"lo": float(a), "list_stars": int(m_list.sum()), "variable": float(ep[m_list].mean()),
                     "variables_removed": float(np.mean(rms[m_var] > CUT)), "lpv_among_variables": float(lpv[m_var].mean())})
        bins[-1]["t1_removed"] = bins[-1]["variable"] * bins[-1]["variables_removed"]
    n = np.array([b["list_stars"] for b in bins], float)
    total = float(np.sum(n * [b["t1_removed"] for b in bins]) / n.sum())
    lpv_t1 = float(np.sum(n * [b["variable"] * b["lpv_among_variables"] for b in bins]) / n.sum())
    out = {"bins": bins, "t1_removed": total, "t1_lpv": lpv_t1, "variables_removed": float(np.mean(rms > CUT)),
           "variable_flag": variable_flag, "t1_variable": float(ep[in_t1].mean()), "dr3_stars": int(L.size),
           "list_t1_stars": int(in_t1.sum())}
    print(f"share: {100 * total:.2f} % of T1 removed; per bin {[round(100 * b['t1_removed'], 2) for b in bins]}", flush=True)
    return out


# ---------------------------------------------------------------- 3. the LPVs' amplitude tail
def tail() -> dict:
    from scipy import stats
    L, _, lpv, rms, _ = dr3_variables()
    L, r = L[lpv], np.log10(rms[lpv])
    med = np.array([np.median(r[(L >= a) & (L < b)]) for a, b in zip(L_BINS[:-1], L_BINS[1:], strict=True)])
    res = r - med[np.clip(np.searchsorted(L_BINS, L, side="right") - 1, 0, med.size - 1)]
    core = (np.percentile(res, 75) - np.percentile(res, 25)) / 1.349
    qs = (0.75, 0.9, 0.95, 0.99)
    above = [float(np.mean(r[(L >= a) & (L < b)] > np.log10(CUT))) for a, b in zip(L_BINS[:-1], L_BINS[1:], strict=True)]
    out = {"lpvs": int(r.size), "median_log_rms": float(np.median(r)), "core_sd": float(core),
           "cut_quantile": float(np.mean(r <= np.log10(CUT))), "skew": float(stats.skew(r)),
           "quantiles": {str(q): [float(np.quantile(res, q)), float(stats.norm.ppf(q) * core)] for q in qs},
           "above_cut_by_bin": above}
    print(f"tail: core sd {core:.3f}, cut at quantile {out['cut_quantile']:.2f}; {out['quantiles']}", flush=True)
    return out


# ---------------------------------------------------------------- 4. OGLE: amplitude against ν_max at fixed luminosity
def ogle_table() -> dict:
    rows = []
    for name, kind in (("OSARGs.dat", 0), ("SRVs.dat", 1)):
        for line in (support.DATA / "ogle_lmc_lpv" / name).read_text().splitlines():
            p = line.split()
            try:
                rows.append([float(x) for x in p[1:9]] + [kind])
            except (ValueError, IndexError):
                continue
    a = np.array(rows)
    ok = (a[:, 1] > 0) & (a[:, 1] < 30) & (a[:, 0] > 0) & (a[:, 2] > 0) & (a[:, 3] > 0)
    a = a[ok]
    I, V = a[:, 0], a[:, 1]
    amp = a[:, [3, 5, 7]]
    return {"I": I, "VI": V - I, "W": I - WESENHEIT * (V - I), "logP": np.log10(a[:, 2]), "A1": a[:, 3],
            "A_total": np.sqrt(np.sum(np.nan_to_num(amp) ** 2, axis=1)), "kind": a[:, 8]}


def ridges(x, keep, min_share: float):
    h, e = np.histogram(x[keep], bins=np.arange(0.4, 3.6, 0.01))
    hs = np.convolve(h, np.ones(3) / 3, "same")
    return [float(e[i] + 0.005) for i in range(2, len(hs) - 2)
            if hs[i] == hs[i - 2:i + 3].max() and hs[i] > min_share * hs.max()], hs.max()


def ridge_slope(t, x, x0, keep, half=OGLE_BAND, which="A_total"):
    """d log A / d log ν_max on the ridge at x0 (module docstring): (value, error, stars)."""
    band = keep & (np.abs(x - x0) < half)
    X = np.column_stack([np.ones(band.sum()), x[band] - x0, t["W"][band] - 15.0, t["VI"][band] - 1.5])
    y = np.log10(t[which][band])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    se = np.sqrt(np.linalg.inv(X.T @ X)[1, 1] * np.var(y - X @ b))
    return float(-b[1] / 2), float(se / 2), int(band.sum())


def ogle() -> dict:
    t = ogle_table()
    sel = (t["I"] >= OGLE_I[0]) & (t["I"] <= OGLE_I[1])
    best = None
    for s in np.arange(0.10, 0.40, 0.005):
        x = t["logP"] + s * (t["W"] - 13.0)
        _, peak = ridges(x, sel, 1.0)
        if best is None or peak > best[0]:
            best = (peak, s)
    s = best[1]
    x = t["logP"] + s * (t["W"] - 13.0)
    osarg_ridges, _ = ridges(x, sel, 0.15)
    hs_peak = {r: np.sum(sel & (np.abs(x - r) < 0.005)) for r in osarg_ridges}
    r0 = max(hs_peak, key=hs_peak.get)
    out = {"stars": int(sel.sum()), "osargs": int(np.sum(sel & (t["kind"] == 0))), "srvs": int(np.sum(sel & (t["kind"] == 1))),
           "ridge_slope_dlogP_dW": float(-s), "strongest_ridge": r0,
           "primary": ridge_slope(t, x, r0, sel, which="A1"), "total": ridge_slope(t, x, r0, sel)}
    checks = {"band ±0.02": ridge_slope(t, x, r0, sel, 0.02), "band ±0.05": ridge_slope(t, x, r0, sel, 0.05),
              "above the tip (I < 14.4)": ridge_slope(t, x, r0, sel & (t["I"] < 14.4)),
              "below the tip (I > 14.6)": ridge_slope(t, x, r0, sel & (t["I"] > 14.6))}
    out["checks"] = checks
    others = [r for r in osarg_ridges if abs(r - r0) > 0.02]
    out["other_ridges"] = {f"{r:.2f}": ridge_slope(t, x, r, sel) for r in others}
    srv = sel & (t["kind"] == 1)
    srv_ridges, _ = ridges(x, srv, 0.25)
    out["srv_ridges"] = {f"{r:.2f}": ridge_slope(t, x, r, srv) for r in srv_ridges}
    out["median_A1"] = {"osarg": float(np.median(t["A1"][sel & (t["kind"] == 0)])),
                        "srv": float(np.median(t["A1"][srv]))}
    print(f"ogle: OSARGs' strongest ridge {out['total']}, checks {checks}; SRVs {out['srv_ridges']}", flush=True)
    return out


# ---------------------------------------------------------------- 5. the rms cut's bias against the amplitude slope
def bias(shares, slopes=SLOPES, seeds=SEEDS, n: int = 15000) -> dict:
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.population_model import (
        AmplitudeRelation,
        default_population,
    )
    out = {}
    for b in slopes:
        pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05,
                                 amplitude=AmplitudeRelation(slope=b))
        truth = ef.truth_theta(pop.hyper, population=pop)
        for seed in seeds:
            rng = np.random.default_rng(seed + 1)
            s = thin_to_falling(pop.sample(50000, np.random.default_rng(seed)), 2.5, rng)
            removed = np.zeros(len(s["l"]), bool)
            for k, f in enumerate(shares):
                m = np.flatnonzero((s["l"] >= L_BINS[k]) & (s["l"] < L_BINS[k + 1]))
                k_rm = int(round(f * m.size))
                if k_rm:
                    removed[m[np.argsort(s["amplitude"][m])[-k_rm:]]] = True
            comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in s["logy"]]
            fits = {}
            for name, keep in (("all", np.ones_like(removed)), ("kept", ~removed)):
                i = np.flatnonzero(keep)[:n]
                r = ef.fit(ef.Survey.build([comps[j] for j in i], s["L_obs"][i], s["T_obs"][i], s["M_obs"][i]),
                           maxiter=1500)
                fits[name] = r
            resid = s["logy"][:, 0] - np.poly1d(np.polyfit(s["l"], s["logy"][:, 0], 1))(s["l"])
            out[f"{b}:{seed}"] = {"slope": b, "seed": seed, "removed": float(removed.mean()),
                                  "removed_numax_offset": float(resid[removed].mean()),
                                  "a_g_all": fits["all"]["theta"]["a_g"], "a_g_error": fits["all"]["error"]["a_g"],
                                  "shift_a_g": fits["kept"]["theta"]["a_g"] - fits["all"]["theta"]["a_g"],
                                  "shift_a_rho": fits["kept"]["theta"]["a_rho"] - fits["all"]["theta"]["a_rho"],
                                  "truth_a_g": truth["a_g"]}
            print(f"bias b={b} seed {seed}: removed {removed.mean():.3%}, shift a_g "
                  f"{out[f'{b}:{seed}']['shift_a_g']:+.4f}, a_rho {out[f'{b}:{seed}']['shift_a_rho']:+.4f}", flush=True)
    return out


# ---------------------------------------------------------------- 6. T1's population as the rehearsal draws it
TABLE_EDGES = np.round(np.arange(2.2, 4.01, 0.1), 2)
TABLE_PAIRS = 16
TABLE_MODULE = Path(__file__).resolve().parents[1] / "src" / "gaia_asteroseismology" / "population_inference" / \
    "t1_list_table.py"


def list_rows_with_parallax(s71):
    """Study 71's list subsample (log L, T_eff, G, VARIABLE) with each star's DR3 parallax S/N, matched in order."""
    q = np.load(support.DATA / "december_list" / "query.npz")
    idx = np.sort(np.random.default_rng(s71.SEED).choice(q["source_id"].size, s71.N_LIST, replace=False))
    g_sub = np.asarray(q["phot_g_mean_mag"][idx], float)
    snr_sub = np.asarray(q["parallax"][idx], float) / np.asarray(q["parallax_error"][idx], float)
    ll, tt, gg, var = s71.december_luminosities()
    rows, j = [], 0                                     # december_luminosities keeps its rows' order: match on G
    for i, g in enumerate(g_sub):
        if j < gg.size and g == gg[j]:
            rows.append(i)
            j += 1
    if j != gg.size:
        raise RuntimeError("could not match study 71's luminosities to the list's rows")
    return ll, tt, gg, var, snr_sub[np.array(rows)]


def table(res: dict, seed: int = 86) -> dict:
    s71 = study71()
    from gaia_asteroseismology.stars.selection import T1_BOX
    ll, tt, gg, var, snr = list_rows_with_parallax(s71)
    ok = (tt >= T1_BOX.teff[0]) & (tt <= T1_BOX.teff[1]) & np.isfinite(ll) & (snr > 0)
    rng = np.random.default_rng(seed)
    density, variable, pairs = [], [], []
    for a, b in zip(TABLE_EDGES[:-1], TABLE_EDGES[1:], strict=True):
        m = np.flatnonzero(ok & (ll >= a) & (ll < b))
        density.append(m.size)
        variable.append(float(var[m].mean()) if m.size else 0.0)
        pick = rng.choice(m, TABLE_PAIRS, replace=m.size < TABLE_PAIRS)
        pairs.append([[round(float(gg[k]), 3), round(float(snr[k]), 2)] for k in pick])
    density = (np.array(density) / np.sum(density)).round(5).tolist()
    _, _, lpv, rms, _ = dr3_variables()
    lpv_share = float(lpv.mean())
    t = res.get("tail") or tail()
    out = {"edges": TABLE_EDGES.tolist(), "density": density, "variable": [round(v, 4) for v in variable],
           "pairs": pairs, "lpv_share": round(lpv_share, 4), "lpv_log_rms": [round(t["median_log_rms"], 3),
                                                                             round(t["core_sd"], 3)],
           "stars": int(ok.sum())}
    from pprint import pformat
    TABLE_MODULE.write_text(TABLE_TEMPLATE.format(edges=out["edges"], density=pformat(out["density"], width=115,
                                                                                       compact=True),
                                                  variable=pformat(out["variable"], width=115, compact=True),
                                                  pairs=pformat(pairs, width=115, compact=True),
                                                  lpv_share=out["lpv_share"], median=out["lpv_log_rms"][0],
                                                  sd=out["lpv_log_rms"][1], stars=out["stars"]))
    print(f"table: {out['stars']} list stars, density {density}, variable {out['variable']}", flush=True)
    return {k: v for k, v in out.items() if k != "pairs"}


TABLE_TEMPLATE = '''"""T1's population as the rehearsal draws it: the December list's luminosity function, magnitudes and parallax
quality, and the share of large-amplitude stars (audit B3c). Generated by ``studies/86_t1_selection.py --part table``
from study 71's subsample of the list ({stars} stars with T_eff in T1's range): do not edit.

Per 0.1 dex bin k of log L over 2.2–4.0 (``LOG_L_EDGES``):

    p(ℓ ∈ bin k) = ``DENSITY[k]``,     ℓ uniform within the bin,
    (G, ϖ/σ_ϖ) drawn from the bin's ``PAIRS[k]`` (16 list stars; DR3's parallax S/N),
    P(large amplitude | bin k) = ``VARIABLE[k]`` × ``LPV_SHARE``   (DR3 flags VARIABLE × the LPVs' share of the variables),
    log rms of a large-amplitude star ~ N(``LPV_LOG_RMS_MEDIAN``, ``LPV_LOG_RMS_SD``²)   (DR3's T1-like LPVs).

The list's luminosities are measured, so ``DENSITY`` is the true function widened by their errors.

Symbols
-------
==========================  ==========  ===============================================================
code                        math        meaning
==========================  ==========  ===============================================================
``LOG_L_EDGES``             —           the bins' edges in log L/L☉
``DENSITY``                 p           each bin's share of the list's stars
``VARIABLE``                —           each bin's share that DR3 flags VARIABLE
``PAIRS``                   (G, ϖ/σ_ϖ)  16 list stars' G and DR3 parallax S/N per bin
``LPV_SHARE``               —           the LPVs' share of DR3's T1-like variables
``LPV_LOG_RMS_MEDIAN``      —           their median log₁₀ rms [relative flux]
``LPV_LOG_RMS_SD``          —           its spread (the core's) [dex]
==========================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A65, "T1's selection in the population fit"; the model and
the code (notes/model), Chapter B5, "The population as the simulator draws it".
"""
LOG_L_EDGES = {edges}
DENSITY = {density}
VARIABLE = {variable}
PAIRS = {pairs}
LPV_SHARE = {lpv_share}
LPV_LOG_RMS_MEDIAN = {median}
LPV_LOG_RMS_SD = {sd}
'''


# ---------------------------------------------------------------- 7. the rehearsal's survey as T1's
def survey(n_stars: int = 15000, seed: int = 86) -> dict:
    import tempfile

    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.tasks.runner import execute
    with tempfile.TemporaryDirectory() as tmp:
        execute("rehearsal-survey", run="t1", stage="survey", index=0, count=1, output_root=Path(tmp) / "run",
                options={"n_stars": n_stars, "seed": seed, "t1": True, "n_positions": 2000})
        info = json.loads((Path(tmp) / "run" / "survey" / "survey.json").read_text())
        with np.load(Path(tmp) / "run" / "survey" / "truth.npz") as f:
            t = {k: f[k] for k in f.files}
    rng = np.random.default_rng(seed)
    comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in t["logy"]]
    args = (comps, t["L_obs"], t["T_obs"], t["M_obs"], t["F_obs"], t["F_err"])
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    from gaia_asteroseismology.stars.selection import T1_BOX
    box = [*T1_BOX.log_l, *(np.log10(T1_BOX.teff) - LOG_TEFF_SUN)]
    out = {"drawn": n_stars, "kept": info["kept"], "cut": info["cut"], "truth": {k: info["truth"][k] for k in
                                                                              ("a_g", "a_rho")},
           "scattered_in": float(np.mean((t["l"] < 2.5) | (t["l"] > 3.7))),
           "sigma_l_median": float(np.median(np.sqrt(t["R_obs"][:, 0, 0]))),
           "large_amplitude": float(np.mean(t["large_amplitude"]))}
    for name, b in (("term", box), ("none", None)):
        r = ef.fit(ef.Survey.build(*args, R_obs=t["R_obs"], box=b), maxiter=1500)
        out[name] = {k: [r["theta"][k], r["error"][k]] for k in ("a_g", "a_rho")}
        print(f"survey {name}: a_g {r['theta']['a_g']:.3f} ± {r['error']['a_g']:.3f}, "
              f"a_rho {r['theta']['a_rho']:.3f} ± {r['error']['a_rho']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------- figure and numbers
def figure(res: dict) -> None:
    import matplotlib.pyplot as plt
    support.apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    bins = res["share"]["bins"]
    centres = [x["lo"] + 0.1 for x in bins]
    a.bar(centres, [100 * x["t1_removed"] for x in bins], width=0.17, color=support.COLORS[0])
    a.set_xlabel(r"$\log L/L_\odot$")
    a.set_ylabel(r"removed by $\hat s_G\leq0.1$ [\%]")
    a.set_title("the rms cut, by luminosity")
    rows = list(res["bias"].values())
    for k, slope in enumerate(SLOPES):
        y = [r["shift_a_g"] for r in rows if r["slope"] == slope]
        b.plot([-slope] * len(y), y, "o", color=support.COLORS[k + 1], ms=7)
    err = np.median([r["a_g_error"] for r in rows]) * np.sqrt(15000 / 1e5)
    b.axhspan(-err, err, color="0.85", zorder=0)
    lo, hi = res["ogle"]["total"][0], res["ogle"]["primary"][0]
    b.axvspan(-lo, -hi, color=support.COLORS[4], alpha=0.25, zorder=0)
    b.axhline(0, color="0.4", lw=0.8)
    b.set_xlabel(r"amplitude $\propto\nu_{\max}^{-b}$: $b$")
    b.set_ylabel(r"shift in $a_g$")
    b.set_title(r"the cut's bias (grey: T1's error)")
    b.text(-hi - 0.02, b.get_ylim()[1] * 0.85, "OGLE's\nOSARGs", fontsize=10, color=support.COLORS[4], ha="right")
    fig.tight_layout()
    fig.savefig(support.FIGURES / "bh01_t1_selection.pdf")
    plt.close(fig)


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def numbers(res: dict) -> dict:
    out = {}
    if "edge" in res:
        e = res["edge"]
        for k, name in (("true", "True"), ("measured", "Obs"), ("term", "Term")):
            out[f"selEdge{name}Ag"] = f"{e[k]['a_g'][0]:.3f}"
            out[f"selEdge{name}AgErr"] = f"{e[k]['a_g'][1]:.3f}"
            out[f"selEdge{name}Arho"] = f"{e[k]['a_rho'][0]:.3f}"
            out[f"selEdge{name}ArhoErr"] = f"{e[k]['a_rho'][1]:.3f}"
        out["selEdgeScattered"] = pct(e["scattered_in"])
    if "share" in res:
        s = res["share"]
        out.update(selShareTotal=pct(s["t1_removed"]), selShareLpv=f"{100 * s['t1_lpv']:.0f}",
                   selVarRemoved=pct(s["variables_removed"]), selVarFlag=pct(s["variable_flag"]),
                   selVarAll=f"{100 * s['t1_variable']:.0f}", selDrThreeStars=f"{s['dr3_stars']:,}".replace(",", "\\,"))
        for k, x in enumerate(s["bins"]):
            out[f"selShareBin{'ABCDEF'[k]}"] = pct(x["t1_removed"])
            out[f"selVarBin{'ABCDEF'[k]}"] = pct(x["variable"])
    if "tail" in res:
        t = res["tail"]
        out.update(selTailCore=f"{t['core_sd']:.2f}", selTailCutQ=f"{100 * t['cut_quantile']:.0f}",
                   selTailMedian=f"{t['median_log_rms']:.2f}", selTailLpvs=f"{t['lpvs']:,}".replace(",", "\\,"),
                   selTailAboveLo=f"{100 * t['above_cut_by_bin'][0]:.0f}",
                   selTailAboveHi=f"{100 * t['above_cut_by_bin'][-1]:.0f}")
        for q, name in (("0.9", "Ninety"), ("0.99", "NinetyNine")):
            out[f"selTail{name}Obs"], out[f"selTail{name}Norm"] = (f"{v:.2f}" for v in t["quantiles"][q])
    if "ogle" in res:
        o = res["ogle"]
        out.update(selOgleStars=f"{o['stars']:,}".replace(",", "\\,"), selOgleSrvs=f"{o['srvs']:,}".replace(",", "\\,"),
                   selOglePrimary=f"{o['primary'][0]:.2f}", selOglePrimaryErr=f"{o['primary'][1]:.2f}",
                   selOgleTotal=f"{o['total'][0]:.2f}", selOgleTotalErr=f"{o['total'][1]:.2f}",
                   selOgleRidgeStars=f"{o['total'][2]:,}".replace(",", "\\,"),
                   selOgleCheckMin=f"{min(v[0] for v in o['checks'].values()):.2f}",
                   selOgleCheckMax=f"{max(v[0] for v in o['checks'].values()):.2f}",
                   selOgleSrvAmp=f"{o['median_A1']['srv']:.2f}", selOgleOsargAmp=f"{o['median_A1']['osarg']:.3f}")
        if o["other_ridges"]:
            v = next(iter(o["other_ridges"].values()))
            out.update(selOgleSecond=f"{v[0]:.2f}", selOgleSecondErr=f"{v[1]:.2f}")
        srv = [v[0] for v in o["srv_ridges"].values()]
        out.update(selOgleSrvMin=f"{min(srv):.2f}", selOgleSrvMax=f"{max(srv):.2f}", selOgleSrvRidges=str(len(srv)))
    if "bias" in res:
        rows = list(res["bias"].values())
        for slope, name in zip(SLOPES, ("Zero", "Model", "Ogle"), strict=True):
            y = [r["shift_a_g"] for r in rows if r["slope"] == slope]
            z = [r["shift_a_rho"] for r in rows if r["slope"] == slope]
            out[f"selBias{name}Ag"] = f"{np.mean(y):+.4f}"
            out[f"selBias{name}AgSpread"] = f"{np.ptp(y) / 2:.4f}"
            out[f"selBias{name}Arho"] = f"{np.mean(z):+.4f}"
        out["selBiasRemoved"] = pct(np.mean([r["removed"] for r in rows]))
        out["selBiasFitErr"] = f"{np.median([r['a_g_error'] for r in rows]):.3f}"
        out["selBiasTOneErr"] = f"{np.median([r['a_g_error'] for r in rows]) * np.sqrt(15000 / 1e5):.3f}"
        out["selBiasOffset"] = f"{np.mean([r['removed_numax_offset'] for r in rows if r['slope'] != 0]):.2f}"
    if "survey" in res:
        v = res["survey"]
        out.update(selSurveyDrawn=f"{v['drawn']:,}".replace(",", "\\,"), selSurveyKept=f"{v['kept']:,}".replace(",", "\\,"),
                   selSurveyScattered=pct(v["scattered_in"]), selSurveySigmaL=f"{v['sigma_l_median']:.3f}",
                   selSurveyLarge=pct(v["large_amplitude"]), selSurveyCutScale=str(v["cut"]["scale"]),
                   selSurveyCutLum=f"{v['cut']['luminosity']:,}".replace(",", "\\,"),
                   selSurveyCutG=f"{v['cut']['g']:,}".replace(",", "\\,"))
        for name, key in (("Term", "term"), ("None", "none")):
            out[f"selSurvey{name}Ag"], out[f"selSurvey{name}AgErr"] = (f"{x:.3f}" for x in v[key]["a_g"])
            out[f"selSurvey{name}Arho"], out[f"selSurvey{name}ArhoErr"] = (f"{x:.3f}" for x in v[key]["a_rho"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("edge", "share", "tail", "ogle", "bias", "table", "survey"), default=None)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    parts = [a.part] if a.part else ["edge", "share", "tail", "ogle", "bias", "table", "survey"]
    for part in parts:
        if part == "bias":
            if "share" not in res:
                res["share"] = share()
            res["bias"] = bias([x["t1_removed"] for x in res["share"]["bins"]])
        elif part == "table":
            res["table"] = table(res)
        else:
            res[part] = globals()[part]()
        path.write_text(json.dumps(res, indent=1))
    if all(k in res for k in ("share", "ogle", "bias")):
        figure(res)
    support.replace_numbers("sel", numbers(res))


if __name__ == "__main__":
    main()
