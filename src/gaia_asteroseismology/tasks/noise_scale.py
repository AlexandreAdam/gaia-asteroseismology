"""The giants' noise with the error scale s fitted, and its checks, as one campaign (study 124's ``noise-scale`` run;
design ``giants_noise_v2.md``, "The fits and checks with the scale s"; PLAN T1.30 (a)–(c); the model and the checks
in ``star_inference.pair_noise``).

* ``noise-scale-fit --pairs P --from-count N --thermometer T``: index i of the stage takes (G, colour) bin i
  (``short_lag.G_EDGES`` × ``COLOUR_EDGES``, colour fastest; 25 bins) from the short-lag shards P (``dr4-short-lag-v2``'s,
  with the per-epoch columns), the held-out sky dropped (``--hold-out-sky``), at most ``max_stars`` stars with
  ``min_pairs`` short pairs, each star's ℓ from T. Each star's pairs split by visit (``pair_noise.split_by_visit``); the
  forms M0–M5 fitted on half 0 with each star's offsets from half 1 (``pair_noise.fit_crossed``) and judged on half 1
  with offsets from half 0 (each star's joint predictive density; C1's cells, with the stars' ecliptic-latitude bands
  ``ECLIPTIC_BANDS``; C3's tails); v(σ) at the bin's 10th, 50th and 90th σ percentiles; M2, M4 and M5 bootstrapped over
  stars (``n_boot``: the globals' and ln v's errors); **the 6 h pairs** (``six_hour_record``: M5 on the pairs of two
  epochs of one field one spin apart, from two pairs sharing an epoch, bootstrapped; its f, the fields' scale ratio, is the FoV check, the pairs'
  M5 reported beside it; on injections, f's truth is 0); **the sky
  term** (with ``--instrument``, the base instrument I): each star's quiet-star jitter j_q = j₀ e^{η_p} from I, the
  bin's pair-weighted ⟨j_q²⟩, and M0–M2 judged again on the held-out half with each pair's variance shifted by
  2 (j_q² − ⟨j_q²⟩) (both epochs the star's): the held-out gain of keeping the sky term, and C1 under it; C2's
  single-epoch slope under M2; C4's per-star lag excess; the error models the calibration is reported against
  (``error_model_checks``: Gaia's published σ alone, and σ² + a(G)², on the same held-out pairs). With ``--inject``, index i is bin i mod 25, replica i // 25:
  the same pairs' d drawn again under a known M2 truth with a granulating, oscillating star behind them
  (``pair_noise.simulate``; C5), M2 fitted and bootstrapped, C2 on the draws. Writes ``bin_<i>.json`` (every number)
  and ``bin_<i>.npz`` (per star: source_id, ℓ, M2's offset, posterior means of ln j_i and ln b_i, C4's z² at each
  lag).
* ``noise-scale-summary --from-stage F --from-count N --inject-stage I --inject-count M``: the bins into the table and
  the verdict of C1–C5 and the FoV check (pass criteria in ``CRITERIA``; C5 on ln v at the three σ percentiles and on c, the quantities
  the instrument uses: s and j alone trade against each other within a bin's σ range), F2 (M4's γ and the population
  width σ_j), F3 (a quadratic surface in (G, colour) through ln v at σ_ref, χ²/dof as a check of smoothness; the table
  keeps each bin's own fit), and the noise table in the error table's layout (``g_edges``, ``colour_edges``,
  ``curve_log_sigma``, ``curve_v0``, ``scale``, ``floor``) for ``instrument-errors``: each bin's v(σ) under the chosen form
  (the best held-out log likelihood among M0–M2, the forms an instrument file holds), with each bin's ⟨j_q²⟩
  (``sky_j2``) so that ``instrument-errors`` keeps the sky term on the curves. The sky term's held-out gain per bin is
  reported (``sky_term``), not a pass: it stays until ruled out, and a loss where the quiet stars' η is large says the
  giants do not share it (physics in the instrument, or the quiet stars' fit). Writes ``noise_table.npz``,
  ``summary.json``.
* ``noise-scale-verdict --summary S --checks-new A --checks-old B``: C6, the star fits' posterior predictive checks
  under the new noise (A, ``star-checks-merge``'s ``checks.npz``) against the old (B) on the stars in both: the share
  with ppc_p < 0.01 and the median ppc_chi2; with S's C1–C5 into ``verdict.json``.

Symbols: ``pair_noise``'s.

Reference: the lab notebook (notes/lab_notebook), Chapter A75; design ``giants_noise_v2.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..validation.held_out_sky import HELD_OUT
from .registry import task
from .short_lag import COLOUR_EDGES, CURVE_LOG_SIGMA, G_EDGES

N_BINS = (len(G_EDGES) - 1) * (len(COLOUR_EDGES) - 1)
FORMS_FITTED = ("M0", "M1", "M2", "M3", "M4", "M5")
BOOTSTRAPPED = ("M2", "M4", "M5", "MW")
INSTRUMENT_FORMS = ("M0", "M1", "M2")      # what an instrument file's noise curve can hold
CRITERIA = {"c1_flat": 0.03, "c1_sigma": 2.0, "c2_sigma": 2.0, "c3_ratio": 1.5, "c4_sigma": 3.0,
            "c5_mean": 0.2, "c5_width": (0.7, 1.3), "f3_chi2": 2.0, "c6_better": True,
            "fov_ln_ratio": 0.05, "fov_sigma": 2.0}
# C1's ecliptic-latitude bands (|β|, deg): the short pairs per star run from ~21 on the ecliptic to ~46 at 40–50° and
# back to ~22 near the poles (714k giants of dr4-short-lag-v2, 2026-12-06), so the pair-weighted fit leans on the 45°
# band; a v(σ) right there and wrong elsewhere tilts these cells.
ECLIPTIC_BANDS = (0.0, 15.0, 30.0, 40.0, 50.0, 60.0, 90.01)
TRUTH_S = (1.0, 3.0)        # C5: s_ref drawn uniformly per (bin, replica)
TRUTH_C = (-0.3, 0.6)       # C5: c drawn uniformly
TRUTH_J, TRUTH_EPS = 0.6, 0.003     # C5: j in σ_ref units (every star the same), the epochs' outlier rate


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def bin_edges(i: int):
    """Bin i's (G range, colour range), colour fastest."""
    nC = len(COLOUR_EDGES) - 1
    gi, ci = divmod(int(i), nC)
    return (G_EDGES[gi], G_EDGES[gi + 1]), (COLOUR_EDGES[ci], COLOUR_EDGES[ci + 1]), gi, ci


def _ell_of(ctx, thermometer: str, sid):
    with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
        th_sid, th_ell = np.asarray(f["source_id"], np.int64), np.asarray(f["ell"], float)
        th_ok = np.asarray(f["status"]) == 0
    o = np.argsort(th_sid)
    pos = np.clip(np.searchsorted(th_sid[o], sid), 0, th_sid.size - 1)
    hit = (th_sid[o][pos] == sid) & th_ok[o][pos]
    return np.where(hit, th_ell[o][pos], np.nan)


SIGMA_QUANTILES = (0.1, 0.5, 0.9)         # where v(σ) is reported: the bin's epoch σ quantiles


def _globals(fit: dict) -> dict:
    form = fit["form"]
    out = {"s_ref": float(np.exp(fit["a"])) if form != "M0" else 1.0,
           "ln_s_ref": float(fit["a"]) if form != "M0" else 0.0,
           "c": float(fit["c"]) if form in ("M2", "M3", "M4", "M5") else 0.0,
           "ln_j": float(fit["mj"]), "j_rel": float(np.exp(fit["mj"])), "sigma_j": float(np.exp(fit["lsj"])),
           "b_rel": float(np.exp(fit["mb"])), "sigma_b": float(np.exp(fit["lsb"])),
           "eps": float(1.0 / (1.0 + np.exp(-float(fit["le"])))), "nll": fit["nll"], "pairs": fit["pairs"],
           "converged": fit["converged"], "iterations": fit["iterations"]}
    if form == "M3":
        out["h"] = [float(v) for v in fit["h"]]
        grid = np.linspace(0, np.pi, 181)
        f = np.exp(sum(hv * fn for hv, fn in zip(fit["h"], (np.cos(grid), np.sin(grid), np.cos(2 * grid),
                                                               np.sin(2 * grid)), strict=True)))
        out["psi_range"] = float(f.max() / f.min())
    if form == "M4":
        out["gamma"] = float(fit["g"])
    if form == "M5":
        out["fov_ln_ratio"] = float(fit["f"])
    if form == "MW":                    # the curve, not s and j: those keys stay for the table's layout
        out.update(w=[float(v) for v in fit["w"]], knots=[float(v) for v in fit["knots"]],
                   sigma_xi=float(np.exp(fit["lsj"])), s_ref=float("nan"), ln_s_ref=float("nan"), ln_j=float("nan"),
                   j_rel=float("nan"), sigma_j=float("nan"))
    return out


_ERR_NAMES = {"a": "ln_s_ref", "c": "c", "f": "fov_ln_ratio", "mj": "ln_j", "lsj": "ln_sigma_j", "g": "gamma",
              "le": "logit_eps"}


def ecliptic_band(source_id) -> np.ndarray:
    """Each star's ``ECLIPTIC_BANDS`` index by |β|."""
    from ..validation.held_out_sky import ecliptic_latitude_of
    beta = np.abs(ecliptic_latitude_of(np.asarray(source_id, np.int64)))
    return np.clip(np.searchsorted(ECLIPTIC_BANDS, beta, side="right") - 1, 0, len(ECLIPTIC_BANDS) - 2)


@task("noise-scale-fit")
def noise_scale_fit(ctx, pairs: str = "", from_count: int = 0, thermometer: str = "", hold_out_sky: str = HELD_OUT,
                    max_stars: int = 6000, min_pairs: int = 12, seed: int = 0, n_boot: int = 8, inject: bool = False,
                    max_iter: int = 3000, instrument: str = "", forms: str = "", bins: str = ""):
    """One bin's fits and checks (module docstring). ``forms``: a comma list in place of ``FORMS_FITTED`` (M2 is
    always fitted first, the others' start; with ``--inject`` the forms beyond M2 are fitted on the draws too).
    ``bins``: a comma list of bins, index i taking bin ``bins[i mod n]`` (replica i // n with ``--inject``), in place
    of index i taking bin i (the noise-parts prototype, 2026-12-07)."""
    from ..star_inference import pair_noise as pn
    from ..validation.held_out_sky import fold_by_sky, leave_out
    from .runner import missing_indices
    if not pairs or from_count < 1 or not thermometer:
        raise ValueError("noise-scale-fit needs --pairs, --from-count and --thermometer")
    stage_dir = _path(ctx, pairs)
    missing = missing_indices(stage_dir.parent, stage_dir.name, from_count)
    if missing:
        raise RuntimeError(f"stage {stage_dir}: indices {missing} are not done")
    chosen = [int(x) for x in bins.split(",") if x.strip()] if bins else list(range(N_BINS))
    b = chosen[ctx.index % len(chosen)] if (inject or bins) else ctx.index
    if b >= N_BINS or (not inject and ctx.index >= len(chosen)):
        raise ValueError(f"index {ctx.index}: {len(chosen)} bins")
    replica = ctx.index // len(chosen)
    wanted = tuple(f.strip() for f in forms.split(",") if f.strip()) if forms else FORMS_FITTED
    unknown = set(wanted) - set(pn.FORMS)
    if unknown:
        raise ValueError(f"--forms {sorted(unknown)}: not in {pn.FORMS}")
    g_range, c_range, gi, ci = bin_edges(b)
    paths = [stage_dir / f"short_lag_{i:04d}.npz" for i in range(from_count)]
    table = pn.read_bin(paths, g_range, c_range, keep=lambda s: ~leave_out(s, hold_out_sky), min_pairs=min_pairs,
                        max_stars=max_stars, seed=seed + b)
    head = {"bin": b, "g_range": list(g_range), "colour_range": list(c_range), "gi": gi, "ci": ci,
            "inject": bool(inject), "replica": replica}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = ctx.output_dir / f"bin_{ctx.index:04d}.json"
    if table is None or table["n_stars"] < 50:
        head.update(stars=0 if table is None else table["n_stars"], skipped="too few stars")
        out_json.write_text(json.dumps(head, indent=1))
        return {"stars": head["stars"]}
    table["ell"] = _ell_of(ctx, thermometer, table["source_id"])
    ell_ref = float(np.nanmedian(table["ell"])) if np.isfinite(table["ell"]).any() else 0.0
    epoch_sigma = np.r_[table["sigma1"], table["sigma2"]]
    sigma_ref = float(np.median(epoch_sigma))
    sig_q = np.quantile(epoch_sigma, SIGMA_QUANTILES)
    head.update(stars=table["n_stars"], pairs=int(table["d"].size), sigma_ref=sigma_ref, ell_ref=ell_ref,
                sigma_quantiles=sig_q.tolist())
    if inject:
        rng = np.random.default_rng(1000 + ctx.index)
        truth = {"s_ref": float(rng.uniform(*TRUTH_S)), "c": float(rng.uniform(*TRUTH_C)), "j": TRUTH_J,
                 "eps": TRUTH_EPS}
        table["d"], sim = pn.simulate(table, truth, seed=2000 + ctx.index)
        sr = sim["sigma_ref"]
        truth.update(ln_s_ref=float(np.log(truth["s_ref"])), ln_j=float(np.log(TRUTH_J)),
                     ln_v=np.log(truth["s_ref"] * (sig_q / sr) ** truth["c"] * sig_q ** 2
                                 + (TRUTH_J * sr) ** 2).tolist())
        head["truth"] = truth
    half = pn.split_by_visit(table, seed=seed + b)
    train, test = half == 0, half == 1
    fold = fold_by_sky(np.asarray(table["source_id"], np.int64), 8)
    band = ecliptic_band(table["source_id"])
    shift = None
    if instrument and not inject:                  # the sky term: each star's j_q² − the bin's pair-weighted mean
        from ..star_inference.instrument_fit import InstrumentFit
        base = InstrumentFit.from_npz(_path(ctx, instrument))
        jq2 = np.array([float(base.jitter(s, g, c)[0]) ** 2 for s, g, c in
                        zip(table["source_id"], table["G"], table["bp_rp"], strict=True)])
        n_pairs = np.bincount(table["star"], minlength=table["n_stars"]).astype(float)
        head["sky_j2"] = float(np.sum(n_pairs * jq2) / np.sum(n_pairs))
        head["sky_j2_spread"] = float(np.sqrt(np.average((jq2 - head["sky_j2"]) ** 2, weights=n_pairs)))
        shift = 2.0 * (jq2 - head["sky_j2"]) / sigma_ref ** 2      # a pair's shift, σ_ref units
    kw = {"sigma_ref": sigma_ref, "ell_ref": ell_ref, "max_iter": max_iter}
    fits, res = {}, {}
    fits["M2"] = pn.fit_crossed(table, "M2", train, test, **kw)
    todo = ("M2",) + tuple(f for f in wanted if f != "M2" and (not inject or forms)) if inject else \
        ("M2",) + tuple(f for f in wanted if f != "M2")
    for form in todo:
        f = fits.get(form) or pn.fit_crossed(table, form, train, test, start=pn._params(fits["M2"]), **kw)
        fits[form] = f
        held = pn.offsets(table, f, train)                     # the held-out half's offsets, from the fitted half
        ev = pn.evaluate(table, f, test, train=train, offsets=held)
        r = {"fit": _globals(f), "heldout_ll": float(np.sum(ev["star_log_predictive"])),
             "heldout_pairs": int(test.sum()), "ln_v": pn.log_v(f, sig_q).tolist(),
             "c1": pn.cells(table, ev["z"], test, fold, band), "c3": pn.tails(f, ev)}
        if shift is not None and form in INSTRUMENT_FORMS:
            # V stays positive on every (j, b) node: the shift kept above −0.9 × the pairs' σ part, the smallest V
            s1, s2 = table["sigma1"][test] / sigma_ref, table["sigma2"][test] / sigma_ref
            u = pn.scale_at(f, s1 * sigma_ref, 1) * s1 ** 2 + pn.scale_at(f, s2 * sigma_ref, 2) * s2 ** 2
            u_min = np.full(table["n_stars"], np.inf)
            np.minimum.at(u_min, table["star"][test], u)
            add = np.maximum(shift, -0.9 * np.where(np.isfinite(u_min), u_min, 0.0))
            ev_sky = pn.evaluate(table, f, test, train=train, offsets=(held[0], held[1] + add))
            r["heldout_ll_sky"] = float(np.sum(ev_sky["star_log_predictive"]))
            r["c1_sky_term"] = pn.cells(table, ev_sky["z"], test, fold, band)
        if form in BOOTSTRAPPED and n_boot:
            draws = pn.bootstrap(table, f, train, n=n_boot, seed=seed + 7 + b)
            r["errors"] = {_ERR_NAMES[k]: v for k, v in pn.spread(draws).items() if k in _ERR_NAMES}
            r["ln_v_err"] = pn.log_v_spread(draws, sig_q).tolist()
        res[form] = r
        if form == "M2":
            ev2 = ev
    head["error_models"] = error_model_checks(table, fits["M2"], train, test, fold, band)
    head["c2"] = pn.single_epoch_slope(table, fits["M2"])
    head["six_hour"] = six_hour_record(table, sigma_ref, n_boot, seed + 11 + b)
    head["forms"] = res
    out_json.write_text(json.dumps(head, indent=1))
    lag_excess = pn.star_lag_excess(table, ev2, test)
    np.savez(ctx.output_dir / f"bin_{ctx.index:04d}.npz", source_id=table["source_id"], ell=table["ell"],
             o=fits["M2"]["o"], lnj_star=ev2["lnj_star"], lnb_star=ev2["lnb_star"], **lag_excess)
    return {"bin": b, "stars": table["n_stars"], "s_ref": res["M2"]["fit"]["s_ref"], "c": res["M2"]["fit"]["c"]}


def error_model_checks(table: dict, fit: dict, train, test, fold, band) -> dict:
    """The two error models the noise model's calibration is reported against, judged on the held-out pairs as the
    forms are (each star's offset from the fitted half under ``fit``, its variance added): Gaia's published σ alone,
    V = σ₁² + σ₂² (``reported``), and the renormalised errors, V = σ₁² + σ₂² + 2 a(G)² (``renormalised``,
    ``observations.gaia_renormalisation``, a at the star's G). Neither has the star's own signal over the lag, which
    the forms' b_i λ holds: the comparison is of the error models, as a star fit would use them. C1's cells and the
    share beyond 3 for each."""
    from ..observations import gaia_renormalisation
    from ..star_inference import pair_noise as pn
    sr = fit["sigma_ref"]
    o, var_o = pn.offsets(table, fit, train)
    idx = np.flatnonzero(test)
    star = table["star"][idx]
    d = np.asarray(table["d"], float)[idx] / sr
    v = (table["sigma1"][idx] ** 2 + table["sigma2"][idx] ** 2) / sr ** 2
    a2 = (gaia_renormalisation.relative(table["G"]) / sr) ** 2
    out = {}
    for name, V in (("reported", v), ("renormalised", v + 2 * a2[star])):
        z = (d - o[star]) / np.sqrt(V + var_o[star])
        zc = z[np.abs(z) < 5]
        out[name] = {"var_z": float(np.var(zc)), "above3": float(np.mean(np.abs(z) > 3)),
                     "c1": pn.cells(table, z, test, fold, band)}
    return out


# --- the summary ---------------------------------------------------------------------------------------------------

def _quadratic(G, C):
    return np.stack([np.ones_like(G), G, C, G * G, G * C, C * C], axis=-1)


def surface(G, C, y, err):
    """F3: the weighted least-squares quadratic in (G, colour) through y (bins with finite y and err), its values at
    every bin and χ²/dof."""
    ok = np.isfinite(y) & np.isfinite(err) & (err > 0)
    if ok.sum() < 8:
        return np.full_like(y, np.nan), np.nan
    A = _quadratic(G, C)
    w = 1.0 / err[ok]
    coef, *_ = np.linalg.lstsq(A[ok] * w[:, None], y[ok] * w, rcond=None)
    model = A @ coef
    chi2 = float(np.sum(((y[ok] - model[ok]) / err[ok]) ** 2) / max(ok.sum() - A.shape[1], 1))
    return model, chi2


def _flat(c1_rows, overall):
    """C1's flatness: every cell's var(z) within ``c1_flat`` of the overall, or within ``c1_sigma`` of its error."""
    worst, ok = 0.0, True
    for v, e, _n in c1_rows:
        if not np.isfinite(v):
            continue
        dev = abs(v / overall - 1.0)
        worst = max(worst, dev)
        if dev > CRITERIA["c1_flat"] and abs(v - overall) > CRITERIA["c1_sigma"] * e:
            ok = False
    return ok, worst


def judge_bin(r: dict) -> dict:
    """C1–C4 for one real bin (``noise-scale-fit``'s record) under the chosen form."""
    form = r["chosen"]
    f = r["forms"][form]
    c1 = f["c1"]
    overall = c1["all"][0]
    quart = [x for lag in c1["sigma_quartile"] for x in lag]
    flat_q, worst_q = _flat(quart, overall)
    flat_psi, worst_psi = _flat(c1["psi_sextant"], overall)
    flat_fold, worst_fold = _flat(c1["sky_fold"], overall)
    flat_lag, worst_lag = _flat(c1["lag"], overall)
    flat_ecl, worst_ecl = _flat(c1.get("ecliptic_band", []), overall)
    m5 = r["forms"].get("M5")
    pairs_fov = fov_check(m5) if m5 else {"ok": True, "f": None, "f_err": None}
    fov = fov_check(r["six_hour"]) if "six_hour" in r else pairs_fov      # the 6 h pairs see f directly
    c2 = r["c2"]
    c2_ok = bool(np.isfinite(c2["slope"]) and abs(c2["slope"] - c2["model_slope"]) <= CRITERIA["c2_sigma"] *
                 c2["slope_err"])
    t = f["c3"]
    ratios = [t["above_3"] / t["pred_3_each_side"], t["below_3"] / t["pred_3_each_side"],
              t["beyond_5"] / max(t["pred_beyond_5"], 1e-12)]
    c3_ok = all(1 / CRITERIA["c3_ratio"] <= x <= CRITERIA["c3_ratio"] for x in ratios)
    return {"form": form, "var_z": overall, "c1_sigma_quartiles": bool(flat_q), "c1_worst_quartile": worst_q,
            "c1_psi": bool(flat_psi), "c1_worst_psi": worst_psi, "c1_sky": bool(flat_fold), "c1_worst_sky": worst_fold,
            "c1_lag": bool(flat_lag), "c1_worst_lag": worst_lag, "c1_ecliptic": bool(flat_ecl),
            "c1_worst_ecliptic": worst_ecl, "fov": bool(fov["ok"]), "fov_ln_ratio": fov["f"], "fov_err": fov["f_err"],
            "fov_source": "six_hour" if "six_hour" in r else "pairs", "fov_pairs_ln_ratio": pairs_fov["f"],
            "fov_pairs_err": pairs_fov["f_err"],
            "c2": c2_ok,
            "c2_slope": c2["slope"], "c2_model": c2["model_slope"], "c2_err": c2["slope_err"],
            "c3": bool(c3_ok), "c3_ratios": ratios}


def six_hour_record(table: dict, sigma_ref: float, n_boot: int, seed: int) -> dict:
    """M5 on the bin's 6 h pairs (``pair_noise.six_hour_pairs``, ``six_hour_fit``; Alexandre 2026-12-07:
    "include it in the campaign"): every pair holds one epoch of each field, so the pairs' M5 sees f only through σ₁
    and σ₂ varying apart; two pairs sharing an epoch differ by two epochs of one field one spin apart (a 6 h pair),
    the offset cancelled. The record in M5's layout (``fit``, ``errors``), so ``fov_check`` reads either."""
    from ..star_inference import pair_noise as pn
    same = pn.six_hour_pairs(table)
    fit = pn.six_hour_fit(same, sigma_ref, n_boot=n_boot, seed=seed)
    return {"fit": _globals(fit), "errors": {"fov_ln_ratio": fit["f_err"]}, "differences": int(same["d"].size),
            "field_1": int(np.sum(same["field1"] == 1)), "converged": bool(fit["converged"]),
            "iterations": int(fit["iterations"])}


def fov_check(m5: dict) -> dict:
    """The FoV check on M5's record (the pairs' or the 6 h pairs', ``six_hour_record``): the fields' scales agree if |f| ≤ ``fov_ln_ratio`` or within ``fov_sigma`` of
    its bootstrap error (as C1's cells: a difference fails only if both large and significant)."""
    f = m5["fit"]["fov_ln_ratio"]
    e = m5.get("errors", {}).get("fov_ln_ratio", np.nan)
    ok = abs(f) <= CRITERIA["fov_ln_ratio"] or (np.isfinite(e) and abs(f) <= CRITERIA["fov_sigma"] * e)
    return {"ok": bool(ok), "f": float(f), "f_err": float(e)}


def lag_trend(npz) -> dict:
    """C4 for one bin: the per-star next-minus-short mean z² regressed on ℓ (weights by the pairs), its slope and
    error, and the mean excess."""
    with np.load(npz, allow_pickle=False) as z:
        ell, zs, zn, ns, nn = (np.asarray(z[k], float) for k in ("ell", "z2_short", "z2_next", "n_short", "n_next"))
    ok = np.isfinite(ell) & np.isfinite(zs) & np.isfinite(zn) & (ns >= 3) & (nn >= 3)
    if ok.sum() < 30:
        return {"stars": int(ok.sum()), "slope": np.nan, "slope_err": np.nan, "excess": np.nan}
    y, x = (zn - zs)[ok], ell[ok]
    w = 1.0 / (2.0 / ns[ok] + 2.0 / nn[ok])
    X = np.stack([np.ones_like(x), x - np.average(x, weights=w)], 1)
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ (X.T @ (w * y))
    resid = y - X @ beta
    scale = np.sum(w * resid ** 2) / max(ok.sum() - 2, 1)
    return {"stars": int(ok.sum()), "slope": float(beta[1]), "slope_err": float(np.sqrt(cov[1, 1] * scale)),
            "excess": float(beta[0])}


@task("noise-scale-summary")
def noise_scale_summary(ctx, from_stage: str = "fit", from_count: int = 0, inject_stage: str = "inject",
                        inject_count: int = 0):
    """The table, F2, F3, the checks' verdict and the noise table (module docstring)."""
    from .runner import missing_indices
    for stage, n in ((from_stage, from_count), (inject_stage, inject_count)):
        if n < 1:
            raise ValueError("noise-scale-summary needs --from-count and --inject-count")
        missing = missing_indices(ctx.output_root, stage, n)
        if missing:
            raise RuntimeError(f"stage {stage}: indices {missing} are not done")
    nG, nC = len(G_EDGES) - 1, len(COLOUR_EDGES) - 1
    G_c = 0.5 * (np.asarray(G_EDGES[1:]) + np.asarray(G_EDGES[:-1]))
    C_c = 0.5 * (np.asarray(COLOUR_EDGES[1:]) + np.asarray(COLOUR_EDGES[:-1]))
    Gg, Cg = np.meshgrid(G_c, C_c, indexing="ij")
    keys = ("ln_s_ref", "c", "ln_j")
    val = {k: np.full((nG, nC), np.nan) for k in keys}
    lnv_mid, lnv_mid_err = np.full((nG, nC), np.nan), np.full((nG, nC), np.nan)
    sigma_ref = np.full((nG, nC), np.nan)
    bins, judged, forms_ll, sky_rows = [], [], {}, []
    sky_j2 = np.full((nG, nC), np.nan)
    for i in range(from_count):
        r = json.loads((ctx.stage_dir(from_stage) / f"bin_{i:04d}.json").read_text())
        if r.get("skipped"):
            bins.append({"bin": r["bin"], "skipped": r["skipped"], "stars": r["stars"]})
            continue
        ll = {f: r["forms"][f]["heldout_ll"] for f in r["forms"]}
        r["chosen"] = max(INSTRUMENT_FORMS, key=lambda f: ll[f])
        gain = r["forms"][r["chosen"]].get("heldout_ll_sky")
        sky_rows.append({"bin": r["bin"], "sky_j2": r.get("sky_j2"), "sky_j2_spread": r.get("sky_j2_spread"),
                         "gain": None if gain is None else gain - ll[r["chosen"]]})
        gi, ci = r["gi"], r["ci"]
        fit = r["forms"][r["chosen"]]["fit"]
        for k in keys:
            val[k][gi, ci] = fit[k]
        m2 = r["forms"]["M2"]
        lnv_mid[gi, ci] = r["forms"][r["chosen"]]["ln_v"][1]
        lnv_mid_err[gi, ci] = m2.get("ln_v_err", [np.nan] * 3)[1]
        sigma_ref[gi, ci] = r["sigma_ref"]
        sky_j2[gi, ci] = r.get("sky_j2", np.nan)
        j = judge_bin(r)
        j["c4"] = lag_trend(ctx.stage_dir(from_stage) / f"bin_{i:04d}.npz")
        c4 = j["c4"]
        j["c4_ok"] = bool(not np.isfinite(c4["slope"]) or abs(c4["slope"]) <= CRITERIA["c4_sigma"] * c4["slope_err"])
        m4 = r["forms"].get("M4", {})
        m3 = r["forms"].get("M3", {})
        j.update(bin=r["bin"], stars=r["stars"], g_range=r["g_range"], colour_range=r["colour_range"],
                 heldout_gain_vs_m0={f: ll[f] - ll["M0"] for f in ll},
                 gamma=m4.get("fit", {}).get("gamma"), gamma_err=m4.get("errors", {}).get("gamma"),
                 psi_range=m3.get("fit", {}).get("psi_range"), sigma_j=fit["sigma_j"],
                 s_ref=fit["s_ref"], c=fit["c"], j_rel=fit["j_rel"], eps=fit["eps"], sigma_ref=r["sigma_ref"],
                 ln_v=r["forms"][r["chosen"]]["ln_v"], ln_v_err=m2.get("ln_v_err"),
                 sigma_quantiles=r["sigma_quantiles"])
        judged.append(j)
        forms_ll[r["bin"]] = ll
    # F3: is v(σ_ref) smooth in (G, colour)? (a check; the table keeps each bin's own fit)
    _, f3_chi2 = surface(Gg.ravel(), Cg.ravel(), lnv_mid.ravel(), lnv_mid_err.ravel())
    curve = np.full((nG, nC, CURVE_LOG_SIGMA.size), np.nan)
    sig = np.exp(CURVE_LOG_SIGMA)
    for gi in range(nG):
        for ci in range(nC):
            if np.isfinite(val["ln_s_ref"][gi, ci]) and np.isfinite(val["ln_j"][gi, ci]):
                sr = sigma_ref[gi, ci]
                v = (np.exp(val["ln_s_ref"][gi, ci]) * (sig / sr) ** val["c"][gi, ci] * sig ** 2
                     + (np.exp(val["ln_j"][gi, ci]) * sr) ** 2)
                curve[gi, ci] = np.log(v)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "noise_table.npz", g_edges=np.asarray(G_EDGES, float),
             colour_edges=np.asarray(COLOUR_EDGES, float), curve_log_sigma=CURVE_LOG_SIGMA, curve_v0=curve,
             scale=np.exp(val["ln_s_ref"]), floor=np.exp(val["ln_j"]) * sigma_ref, sigma_ref=sigma_ref,
             c=val["c"], ln_v_mid=lnv_mid, ln_v_mid_err=lnv_mid_err, sky_j2=sky_j2)
    # C5: the injections' pulls on ln v at the bin's σ quantiles and on c
    pulls = {f"ln_v_q{int(100 * q)}": [] for q in SIGMA_QUANTILES}
    pulls["c"] = []
    c2_inj, six_hour_inj = [], []
    for i in range(inject_count):
        r = json.loads((ctx.stage_dir(inject_stage) / f"bin_{i:04d}.json").read_text())
        if r.get("skipped"):
            continue
        m2, t = r["forms"]["M2"], r["truth"]
        for q, fv, e, tv in zip(SIGMA_QUANTILES, m2["ln_v"], m2.get("ln_v_err", [np.nan] * 3), t["ln_v"],
                                strict=True):
            if np.isfinite(e) and e > 0:
                pulls[f"ln_v_q{int(100 * q)}"].append((fv - tv) / e)
        e_c = m2.get("errors", {}).get("c")
        if e_c:
            pulls["c"].append((m2["fit"]["c"] - t["c"]) / e_c)
        c2 = r["c2"]
        if np.isfinite(c2["slope"]) and c2["slope_err"] > 0:
            c2_inj.append((c2["slope"] - c2["model_slope"]) / c2["slope_err"])
        cl = r.get("six_hour")                                # the 6 h pairs' f, truth 0: reported, not a pass
        if cl and np.isfinite(cl["errors"]["fov_ln_ratio"]) and cl["errors"]["fov_ln_ratio"] > 0:
            six_hour_inj.append(cl["fit"]["fov_ln_ratio"] / cl["errors"]["fov_ln_ratio"])
    c5 = {k: {"n": len(v), "mean": float(np.mean(v)) if v else None,
              "width": float(np.std(v, ddof=1)) if len(v) > 1 else None} for k, v in pulls.items()}
    c5["c2_pulls"] = {"n": len(c2_inj), "mean": float(np.mean(c2_inj)) if c2_inj else None,
                      "width": float(np.std(c2_inj, ddof=1)) if len(c2_inj) > 1 else None}
    c5["six_hour_f_pulls"] = {"n": len(six_hour_inj), "mean": float(np.mean(six_hour_inj)) if six_hour_inj else None,
                             "width": float(np.std(six_hour_inj, ddof=1)) if len(six_hour_inj) > 1 else None}
    c5_ok = all(v["n"] > 1 and abs(v["mean"]) <= CRITERIA["c5_mean"] + 2 * v["width"] / np.sqrt(v["n"]) and
                CRITERIA["c5_width"][0] <= v["width"] <= CRITERIA["c5_width"][1] for k, v in c5.items()
                if k in pulls)
    passes = {"c1_sigma_quartiles": all(j["c1_sigma_quartiles"] for j in judged),
              "c1_psi": all(j["c1_psi"] for j in judged), "c1_sky": all(j["c1_sky"] for j in judged),
              "c1_lag": all(j["c1_lag"] for j in judged), "c1_ecliptic": all(j["c1_ecliptic"] for j in judged),
              "fov": all(j["fov"] for j in judged),
              "c1_beats_m0": all(j["heldout_gain_vs_m0"][j["form"]] >= 0 for j in judged),
              "c2": all(j["c2"] for j in judged), "c3": all(j["c3"] for j in judged),
              "c4": all(j["c4_ok"] for j in judged), "c5": bool(c5_ok),
              "f3_smooth": bool(np.isfinite(f3_chi2) and f3_chi2 <= CRITERIA["f3_chi2"])}
    gains = [s["gain"] for s in sky_rows if s["gain"] is not None]
    sky_term = {"bins": sky_rows, "total_gain": float(np.sum(gains)) if gains else None,
                "bins_improved": int(np.sum(np.asarray(gains) > 0)), "bins_judged": len(gains)}
    summary = {"criteria": CRITERIA, "passes": passes, "bins": judged, "skipped": bins, "c5": c5, "sky_term": sky_term,
               "f3_chi2": f3_chi2, "heldout_ll": forms_ll,
               "forms_chosen": {f: sum(j["form"] == f for j in judged) for f in INSTRUMENT_FORMS}}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({"passes": passes, "forms_chosen": summary["forms_chosen"],
                      "sky_term": {k: v for k, v in sky_term.items() if k != "bins"}}), flush=True)
    return {"bins": len(judged), **{k: bool(v) for k, v in passes.items()}}


# --- the verdict (C6) ----------------------------------------------------------------------------------------------

def _checks(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("source_id", "ppc_chi2", "ppc_p", "held_out") if k in z.files}


def compare_checks(new: dict, old: dict) -> dict:
    """C6: on the stars checked under both noises (not held out, finite), the share with ppc_p < 0.01 and the
    median ppc_chi2 under each."""
    common, ia, ib = np.intersect1d(new["source_id"], old["source_id"], return_indices=True)
    ok = (np.isfinite(new["ppc_p"][ia]) & np.isfinite(old["ppc_p"][ib]) & np.isfinite(new["ppc_chi2"][ia])
          & np.isfinite(old["ppc_chi2"][ib]))
    if "held_out" in new:
        ok &= ~np.asarray(new["held_out"][ia], bool)
    a, b = ia[ok], ib[ok]
    out = {"stars": int(ok.sum())}
    for name, d, idx in (("new", new, a), ("old", old, b)):
        out[f"{name}_fail_01"] = float(np.mean(d["ppc_p"][idx] < 0.01)) if idx.size else None
        out[f"{name}_chi2_median"] = float(np.median(d["ppc_chi2"][idx])) if idx.size else None
    if a.size:
        out["better"] = bool(out["new_fail_01"] <= out["old_fail_01"] and
                             abs(out["new_chi2_median"] - 1) <= abs(out["old_chi2_median"] - 1))
    return out


@task("noise-scale-verdict")
def noise_scale_verdict(ctx, summary: str = "", checks_new: str = "", checks_old: str = ""):
    """C6 and the verdict (module docstring)."""
    if not (summary and checks_new and checks_old):
        raise ValueError("noise-scale-verdict needs --summary, --checks-new and --checks-old")
    s = json.loads(_path(ctx, summary).read_text())
    c6 = compare_checks(_checks(_path(ctx, checks_new)), _checks(_path(ctx, checks_old)))
    passes = {**s["passes"], "c6": bool(c6.get("better", False))}
    verdict = {"passes": passes, "accept": all(passes.values()), "c6": c6, "forms_chosen": s["forms_chosen"],
               "sky_term": {k: v for k, v in s.get("sky_term", {}).items() if k != "bins"}}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict), flush=True)
    return {"accept": verdict["accept"], **passes}
