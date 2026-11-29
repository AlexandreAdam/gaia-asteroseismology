"""
Study 76: the anatomy of the first full rehearsal (study 66's ``full-rehearsal-v0``, run on rusty 2026-11-26/27; lab
notebook A59).

The rehearsal ran end to end (400 simulated giants: light curves on DR4's sampling, the grid's per-star stage with the
LSP in, the merge, the population fit) and its population fit on the stored likelihoods missed the law by 4–10σ while
the same fit on the true (log νmax, log Δν) recovered it. This study opens the chain star by star, from the files the
run wrote (fetched by hand into ``data/runs/full-rehearsal-v0/{survey,merge,summary}``):

* **the observations**: the light curves of a few stars, with and without an LSP;
* **the template's fit**: each star's periodogram against the template's spectrum at the truth and at the stored
  likelihood's peak (the survey regenerated from its seed: the light curves are checked to be the run's);
* **the likelihood**: each star's stored cells in (log ν_c, log n), the truth marked, and over all stars the probability
  integral transform of the truth's ν_max and Δν under the stored likelihood (flat prior in (x, u));
* **Δν**: how much each stored likelihood narrows u = log₁₀(ν_c/Δν) against the grid's flat range (the information in
  nats, and the spread of u), and, on the sharp stars, ν_c's likelihood marginalised over u against conditional on u at
  the scaling relation (c = 1) and at the truth's own u: does fixing the template's spacing change ν_c?
* **the population law**: the population fit again on the laptop, with the exact cells' term (``pieces_from_cells``,
  audit B1; the run used the earlier mixture approximation), on all stars and on subsets (the stars that finished, the
  stars without an LSP), and run to convergence; each parameter's pull, and the law against the stars; and the box
  test (``flat_u``): the same fit with every star's likelihood made flat in Δν inside the grid's u range (each cell's
  mass spread over it, its ν_c marginal unchanged), to tell genuine Δν information from the box's edges; and test (a)
  (``mass_prior``): all stars, the captured ones included, with a physical prior on the mass spread (``MASS_SPREAD``),
  so that the fit cannot inflate it to make room for stars far off the law; and test (c) (``contaminated``): the same
  with each star's term a mixture of the law and a broad component (``CONTAMINATION``); then (2026-11-28, the population
  models of ``law_models``) the component alone without the mass prior, its share fitted with and without it, and on
  the uncaptured stars.

Usage:

    python studies/76_rehearsal_anatomy.py --refit       # the population fits -> data/rehearsal_anatomy_fits.json
    python studies/76_rehearsal_anatomy.py --refit --only=contamination_alone     # one kind (processes in parallel)
    python studies/76_rehearsal_anatomy.py --stars       # per-star PIT and peaks -> data/rehearsal_anatomy_stars.json
    python studies/76_rehearsal_anatomy.py --dnu         # Δν's information, and ν_c with c fixed -> data/rehearsal_anatomy_dnu.json
    python studies/76_rehearsal_anatomy.py --figures     # bk01–bk06, numbers ``rha…``
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import study_support as support

RUN = support.DATA / "runs" / "full-rehearsal-v0"
FITS = support.DATA / "rehearsal_anatomy_fits.json"
STARS = support.DATA / "rehearsal_anatomy_stars.json"
MAXITER = 30000                 # L-BFGS stops on its tolerance well before (the truth fit: ~7000)
EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu")
CONTAMINATION = (0.05, 1.0)                      # test (c): the broad component's share, and its widening [dex]
MASS_SPREAD = (float(np.log(0.1)), 0.5)          # ln σ_M [dex]: the prior of test (a), centred on 0.1 dex, a factor 1.65


def _law_models():
    """The population models of tests (a), (c) and their follow-ups (``law_models``): (c) as run, the component alone
    (no mass prior), its share fitted with and without the prior, and on the uncaptured stars (does it cost anything on
    a clean sample?)."""
    from gaia_asteroseismology.population_inference import law_models as lm
    eps, wide = CONTAMINATION
    s0, w = float(np.exp(MASS_SPREAD[0])), MASS_SPREAD[1]
    return {"mass_prior": lm.with_mass_prior(lm.BASELINE, s0, w),
            "contaminated": lm.with_mass_prior(lm.contaminated(lm.BASELINE, eps, wide), s0, w),
            "contamination_alone": lm.contaminated(lm.BASELINE, eps, wide),
            "contamination_fitted": lm.contaminated(lm.BASELINE, None, wide),
            "contamination_fitted_mass": lm.with_mass_prior(lm.contaminated(lm.BASELINE, None, wide), s0, w)}


LAW_MODELS = _law_models()
# the population models' follow-ups start at the finished fit they change least (its θ; a fitted share at the prior's
# centre, 5 %): a few hundred iterations instead of thousands from the truth's y (test (c): 3272 at 8.6 s)
WARM_STARTS = {("contamination_alone", "all"): "contaminated/all", ("contamination_fitted", "all"): "contaminated/all",
               ("contamination_fitted_mass", "all"): "contaminated/all",
               ("contamination_fitted", "uncaptured"): "cells/uncaptured"}
MICROHERTZ_PER_DAY = 1e6 / 86400.0


def load():
    """(stage, truth, θ_true) from the run's files."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage = ss.read(RUN / "merge" / "stars.h5")
    with np.load(RUN / "survey" / "truth.npz") as f:
        tr = {k: f[k] for k in f.files}
    theta = json.loads((RUN / "survey" / "survey.json").read_text())["truth"]
    return stage, tr, theta


def _rows(stage, tr):
    """The stars the run's fit used (status ok or time, in the truth), their truth rows, status and LSP flag."""
    index = {int(s): i for i, s in enumerate(tr["source_id"])}
    status = np.char.decode(np.asarray(stage["stars"]["status"]).astype("S8"))
    use = np.array([i for i, s in enumerate(stage["stars"]["source_id"]) if status[i] in ("ok", "time")
                    and int(s) in index])
    rows = np.array([index[int(stage["stars"]["source_id"][i])] for i in use], int)
    return use, rows, status[use], tr["lsp_sigma"][rows] > 0


def refit(only=None):
    """The population fit on the cells with the exact term, on all stars and on subsets, and on the truth's y; the
    population models' tests (``LAW_MODELS``). ``only``: the job kinds to run (several processes at once: each adds its
    own key to FITS)."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage, tr, theta = load()
    use, rows, status, lsp = _rows(stage, tr)
    pieces = [ef.pieces_from_cells(ss.star_cells(stage, i), stage["attrs"]["u_edges"]) for i in use]
    meas = {k: tr[k][rows] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")}
    subsets = {"all": np.ones(len(use), bool), "finished": status == "ok", "no_lsp": ~lsp,
               "lsp": lsp}
    if STARS.exists():          # the stars the LSP did not capture (star_summary; CAPTURE)
        by = {s["source_id"]: s for s in json.loads(STARS.read_text())}
        sids = [int(tr["source_id"][r]) for r in rows]
        subsets["uncaptured"] = np.array([not (by[s]["numax_50"] - by[s]["x_true"] < CAPTURE[0]
                                               and by[s]["pit_x"] > CAPTURE[1]) for s in sids])
    out = json.loads(FITS.read_text()) if FITS.exists() else {}
    run_fit = json.loads((RUN / "summary" / "fit.json").read_text())
    import jax.numpy as jnp
    if "compare" not in out:    # the exact log posterior at three θ, relative to the truth's
        out["compare"] = {}
        thetas = {"run": run_fit["fit_cells"]["theta"], "truth_y": run_fit["fit_truth"]["theta"]}
        for sub in ("all", "uncaptured", "no_lsp"):
            m = subsets[sub]
            data = ef.Survey.from_cells([p for p, k in zip(pieces, m, strict=True) if k],
                                        *[meas[k][m] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")])
            arr = ef.Survey(*(jnp.asarray(v) for v in (data.lw, data.mu, data.S, data.L_obs, data.T_obs, data.M_obs,
                                                         data.F_obs, data.F_err)), pieces=jnp.asarray(data.pieces))

            def lp(t, arr=arr):
                v = jnp.asarray([t[n] for n in ef.NAMES])
                return float(ef.log_likelihood(v, arr) + ef.log_prior(v))
            base = lp(theta)
            out["compare"][sub] = {k: lp(t) - base for k, t in thetas.items()} | {"stars": int(m.sum())}
            print("compare", sub, out["compare"][sub], flush=True)
        FITS.write_text(json.dumps(out, indent=1))
    jobs = [("truth", "all"), ("cells", "all"), ("cells", "uncaptured"), ("cells", "no_lsp"),
            ("flat_u", "uncaptured"), ("mass_prior", "all"), ("contaminated", "all"),
            ("contamination_alone", "all"), ("contamination_fitted", "all"), ("contamination_fitted_mass", "all"),
            ("contamination_fitted", "uncaptured")]
    for kind, sub in jobs:
        key = f"{kind}/{sub}/{MAXITER}"
        if key in out or sub not in subsets or (only and kind not in only):
            continue
        m = subsets[sub]
        args = [meas[k][m] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")]
        t0 = time.time()
        if kind == "truth":
            data = ef.Survey.build([ef.components_from_truth(y, 1e-3) for y in tr["logy"][rows][m]], *args)
            start = None
        else:                   # started at the fit on the truth's y (the run's own control: data, not θ_true)
            chosen = [p for p, k in zip(pieces, m, strict=True) if k]
            if kind == "flat_u":    # the box test: each cell's mass spread over the whole u range, so that every
                edges = np.asarray(stage["attrs"]["u_edges"])        # star's likelihood is flat in Δν inside the
                chosen = [np.column_stack([p[:, :2], np.full(len(p), edges[0]), np.full(len(p), edges[-1]), p[:, 4]])
                          for p in chosen]                         # grid's box, its ν_c marginal unchanged
            data = ef.Survey.from_cells(chosen, *args)
            start = np.array([run_fit["fit_truth"]["theta"][n] for n in ef.NAMES])
            donor = WARM_STARTS.get((kind, sub))
            if donor and f"{donor}/{MAXITER}" in out:      # a small change from a finished fit: start at its optimum
                start = np.array([out[f"{donor}/{MAXITER}"]["theta"][n] for n in ef.NAMES])
        fit = ef.fit(data, theta0=start, maxiter=MAXITER, model=LAW_MODELS.get(kind), progress=100)
        fit["start"] = WARM_STARTS.get((kind, sub), "fit_truth")
        fit.pop("covariance")
        fit["pulls"] = {k: (fit["theta"][k] - theta[k]) / fit["error"][k] if fit["error"][k] > 0 else None
                        for k in ef.NAMES}
        fit["stars"], fit["seconds"] = int(m.sum()), time.time() - t0
        out = {**(json.loads(FITS.read_text()) if FITS.exists() else {}), key: fit}    # other processes' keys kept
        FITS.write_text(json.dumps(out, indent=1))
        print(key, f"{fit['stars']} stars, {fit['iterations']} it, converged {fit['converged']}, "
              f"{fit['seconds']:.0f} s:", {k: None if fit["pulls"][k] is None else round(fit["pulls"][k], 2)
                                           for k in EXPONENTS}, flush=True)
    return out


def star_summary():
    """Per star: the stored likelihood's peak and the PIT of the truth's x = log ν_max and log Δν (flat prior in
    (x, u); the pieces' mass spread uniformly over each), and the HPD level of the truth's piece."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage, tr, _ = load()
    use, rows, status, lsp = _rows(stage, tr)
    out = []
    for i, r, st, ls in zip(use, rows, status, lsp, strict=True):
        p = ef.pieces_from_cells(ss.star_cells(stage, i), stage["attrs"]["u_edges"])
        w = np.exp(p[:, 4] - p[:, 4].max())
        w /= w.sum()
        x_t, d_t = tr["logy"][r]
        u_t = x_t - d_t
        # PIT in x: the share of mass below x_t, each piece's mass uniform over its x-range
        fx = np.clip((x_t - p[:, 0]) / (p[:, 1] - p[:, 0]), 0, 1)
        pit_x = float(np.sum(w * fx))
        # PIT in log Δν = x − u: Monte Carlo over the pieces (uniform inside each)
        rng = np.random.default_rng(int(tr["source_id"][r]) % 2**32)
        k = rng.choice(len(p), 4000, p=w)
        xs = rng.uniform(p[k, 0], p[k, 1])
        us = rng.uniform(p[k, 2], p[k, 3])
        pit_d = float(np.mean(xs - us < d_t))
        dens = p[:, 4] - np.log((p[:, 1] - p[:, 0]) * (p[:, 3] - p[:, 2]))
        inside = (p[:, 0] <= x_t) & (x_t < p[:, 1]) & (p[:, 2] <= u_t) & (u_t < p[:, 3])
        hpd = float(np.sum(w[dens > dens[inside].max()])) if inside.any() else 1.0
        top = int(np.argmax(dens))
        out.append({"source_id": int(tr["source_id"][r]), "status": str(st), "lsp": bool(ls),
                    "lsp_sigma": float(tr["lsp_sigma"][r]), "x_true": float(x_t), "dnu_true": float(d_t),
                    "x_peak": float(p[top, :2].mean()), "u_peak": float(p[top, 2:4].mean()),
                    "x_mean": float(np.sum(w * p[:, :2].mean(1))), "pit_x": pit_x, "pit_dnu": pit_d, "hpd": hpd,
                    "truth_in_grid": bool(inside.any()), "pieces": int(len(p)),
                    "numax_16": float(stage["stars"]["numax_16"][i]), "numax_50": float(stage["stars"]["numax_50"][i]),
                    "numax_84": float(stage["stars"]["numax_84"][i]), "seconds": float(stage["stars"]["seconds"][i]),
                    "L_obs": float(tr["L_obs"][r]), "T_obs": float(tr["T_obs"][r]), "m": float(tr["m"][r]),
                    "l": float(tr["l"][r]), "tau": float(tr["tau"][r]), "feh": float(tr["feh"][r])})
    STARS.write_text(json.dumps(out))
    return out


DNU = support.DATA / "rehearsal_anatomy_dnu.json"


def dnu_test():
    """Δν in the stored likelihoods (module docstring): per star, the information on u over the grid's flat range
    (the KL of u's marginal from uniform over the u bins) and u's spread against the flat one; on the sharp stars, ν_c's
    likelihood quantiles marginalised over u (flat in u), along u = u_SR(ν_c) (c = 1) and along the truth's u. The
    stored likelihood is constant over each cell, so the comparison resolves u only to the cells' width (column cells:
    the 10 bins of u)."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.stars.solar_like import large_separation
    stage, tr, _ = load()
    use, rows, _, _ = _rows(stage, tr)
    stars = json.loads(STARS.read_text())
    edges = np.asarray(stage["attrs"]["u_edges"])
    n_u = len(edges) - 1
    uc = (edges[:-1] + edges[1:]) / 2

    def u_sr(x):
        return x - np.log10(large_separation(10**x))

    def quantiles(xg, logd):
        w = np.nan_to_num(np.exp(logd - np.max(logd)))
        c = np.cumsum(w)
        return np.interp([0.16, 0.5, 0.84], c / c[-1], xg).tolist(), w / w.sum()
    info, sharp = [], []
    for i, r, st in zip(use, rows, stars, strict=True):
        p = ef.pieces_from_cells(ss.star_cells(stage, i), edges)
        lm = p[:, 4] - p[:, 4].max()
        w = np.exp(lm) / np.exp(lm).sum()
        h = np.array([np.sum(w * np.clip(np.minimum(p[:, 3], edges[j + 1]) - np.maximum(p[:, 2], edges[j]), 0, None)
                             / (p[:, 3] - p[:, 2])) for j in range(n_u)])
        h /= h.sum()
        kl = float(np.sum(np.where(h > 0, h * np.log(np.where(h > 0, h * n_u, 1.0)), 0.0)))
        sd = float(np.sqrt(np.sum(h * (uc - np.sum(h * uc)) ** 2)) / ((edges[-1] - edges[0]) / np.sqrt(12)))
        hw = (st["numax_84"] - st["numax_16"]) / 2
        info.append({"source_id": st["source_id"], "sharp": bool(hw < SHARP), "kl": kl, "sd_ratio": sd})
        if hw >= SHARP:
            continue
        x_t, d_t = tr["logy"][r]
        xg = np.linspace(st["numax_50"] - 1.0, st["numax_50"] + 1.0, 4001)
        cover = (p[None, :, 0] <= xg[:, None]) & (xg[:, None] < p[None, :, 1])
        wx, wu = p[:, 1] - p[:, 0], p[:, 3] - p[:, 2]
        marg = np.log(np.sum(np.where(cover, np.exp(lm) / wx, 0.0), 1) + 1e-300)

        def along(ug, cover=cover, p=p, lm=lm, wx=wx, wu=wu):
            inside = cover & (p[None, :, 2] <= ug[:, None]) & (ug[:, None] < p[None, :, 3])
            return np.where(inside, lm - np.log(wx * wu), -np.inf).max(1)
        qm, wm = quantiles(xg, marg)
        q1, w1 = quantiles(xg, along(u_sr(xg)))
        qo, _ = quantiles(xg, along(np.full_like(xg, x_t - d_t)))
        sharp.append({"source_id": st["source_id"], "lsp": st["lsp"], "x_true": float(x_t),
                      "log_c_true": float(u_sr(x_t) - (x_t - d_t)), "marginal": qm, "c1": q1, "oracle": qo,
                      "tv": float(0.5 * np.abs(wm - w1).sum())})
    out = {"info": info, "sharp": sharp, "u_range": float(edges[-1] - edges[0]), "n_u": n_u}
    DNU.write_text(json.dumps(out))
    return out


def dnu_numbers(d: dict) -> dict:
    info, sh = d["info"], d["sharp"]
    kl = np.array([o["kl"] for o in info])
    sd = np.array([o["sd_ratio"] for o in info])
    sharp = np.array([o["sharp"] for o in info])
    hwm = np.array([(o["marginal"][2] - o["marginal"][0]) / 2 for o in sh])
    hw1 = np.array([(o["c1"][2] - o["c1"][0]) / 2 for o in sh])
    shift = np.array([o["c1"][1] - o["marginal"][1] for o in sh])
    rel = np.abs(shift) / hwm
    err = {k: np.array([o[k][1] - o["x_true"] for o in sh]) for k in ("marginal", "c1", "oracle")}
    good = np.abs(err["marginal"]) < 0.3
    lc = np.array([o["log_c_true"] for o in sh])
    return {"rhaUInfoSharp": f"{np.median(kl[sharp]):.2f}", "rhaUInfoSharpMax": f"{kl[sharp].max():.1f}",
            "rhaUInfoBroad": f"{np.median(kl[~sharp]):.3f}", "rhaUSdSharp": f"{np.median(sd[sharp]):.2f}",
            "rhaUSdBroad": f"{np.median(sd[~sharp]):.2f}",
            # a likelihood pinning u to 0.1 dex (a Gaussian) over the grid's flat range: ln(U/0.1) − ½ ln(2πe)
            "rhaUPin": f"{np.log(d['u_range'] / 0.1) - 0.5 * np.log(2 * np.pi * np.e):.1f}",
            "rhaCShift": f"{np.median(shift):.4f}", "rhaCShiftRel": f"{np.median(rel):.2f}",
            "rhaCShiftRelNinety": f"{np.percentile(rel, 90):.2f}", "rhaCShiftRelMax": f"{rel.max():.1f}",
            "rhaCHalfMarg": f"{np.median(hwm):.3f}", "rhaCHalfFixed": f"{np.median(hw1):.3f}",
            "rhaCGood": str(int(good.sum())), "rhaCErrMarg": f"{np.median(np.abs(err['marginal'][good])):.4f}",
            "rhaCErrFixed": f"{np.median(np.abs(err['c1'][good])):.4f}",
            "rhaCErrOracle": f"{np.median(np.abs(err['oracle'][good])):.4f}",
            "rhaCTrueLow": f"{lc.min():+.2f}", "rhaCTrueHigh": f"{lc.max():+.2f}",
            "rhaUBin": f"{d['u_range'] / d['n_u']:.2f}", "rhaURange": f"{d['u_range']:.1f}"}


EXAMPLES = {3000047: "no LSP, sharp", 3000001: "no LSP, broad", 3000080: "LSP, recovered", 3000034: "LSP, captured"}
CAPTURE = (-0.5, 0.99)          # captured: the stored median > 0.5 dex below the truth, the truth above 99 % of the mass
SHARP = 0.1                     # dex: a star whose ν_max 16–84 % half-width is below this informs the law


def regenerate():
    """The survey's challenge again from its seed (rehearsal-survey's own calls), checked against the run's truth."""
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.tasks.rehearsal import survey_population
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge
    cfg = json.loads((RUN / "survey" / "survey.json").read_text())
    pop = survey_population(cfg["lsp_fraction"])
    library = build_epoch_library(2000, np.random.default_rng(cfg["seed"]), split_seed=2026)
    config = ChallengeConfig.calibrated(n_stars=cfg["n_stars"], population=pop, epoch_library=library, bands=(0,),
                                        error_jitter=cfg["jitter"])
    ch = draw_challenge(config, np.random.default_rng(cfg["seed"] + 1))
    with np.load(RUN / "survey" / "truth.npz") as f:
        if not np.allclose(np.log10(np.asarray(ch.truth["numax"], float)), f["logy"][:, 0]):
            raise RuntimeError("the regenerated survey is not the run's")
    return ch.truth


def true_kernel(truth: dict, j: int, lsp: bool = True):
    """Star j's true kernel (the simulator's ``NestedTemplateSignal``); the truth table holds frequency and linewidth
    in µHz."""
    from gaia_asteroseismology.conventions import microhertz_to_per_day
    from gaia_asteroseismology.simulation.waveforms import NestedTemplateSignal
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    g = {k: float(np.asarray(truth[k])[j]) for k in ("amplitude", "linewidth", "nested_template_shape",
                                                       "nested_template_dnu_factor", "lsp_sigma", "lsp_period",
                                                       "lsp_quality", "numax")}
    has = lsp and np.isfinite(g["lsp_sigma"]) and g["lsp_sigma"] > 0
    sig = NestedTemplateSignal(amplitude=g["amplitude"], frequency=g["numax"],
                               linewidth=microhertz_to_per_day(g["linewidth"]), shape=g["nested_template_shape"],
                               dnu_factor=g["nested_template_dnu_factor"],
                               **({"lsp_sigma": g["lsp_sigma"], "lsp_period": g["lsp_period"],
                                   "lsp_quality": g["lsp_quality"]} if has else {}))
    return kernel_from_modes(sig.kernel_terms())


def light_curve(source_id: int):
    """(t, y, σ) of one star's G rows in the run's light-curve file."""
    import h5py
    with h5py.File(RUN / "survey" / "lightcurves.h5", "r") as h:
        src = h["sources/source_id"][()]
        k = int(np.flatnonzero(src == source_id)[0])
        s, n = int(h["sources/start"][k]), int(h["sources/count"][k])
        lc = {c: h[f"lightcurves/{c}"][s:s + n] for c in ("time", "value", "error", "band")}
    g = lc["band"] == 0
    y = lc["value"][g] / np.median(lc["value"][g]) - 1.0
    return lc["time"][g], y, lc["error"][g] / np.median(lc["value"][g])


def periodogram(t, y, f):
    """The classical periodogram |Σ (y − ȳ) e^{−2πi f t}|² / N."""
    yc = y - y.mean()
    ph = 2 * np.pi * f[:, None] * t[None, :]
    return (np.sum(yc * np.cos(ph), 1) ** 2 + np.sum(yc * np.sin(ph), 1) ** 2) / t.size


def expected_periodogram(t, K, f):
    """E|Σ (y − ȳ) e^{−2πi f t}|² / N for y ~ N(0, K) on these epochs (the mean removed, as in the data's)."""
    n = t.size
    c = np.eye(n) - 1.0 / n
    Kc = c @ K @ c
    ph = 2 * np.pi * f[:, None] * t[None, :]
    cs, sn = np.cos(ph), np.sin(ph)
    return (np.einsum("fi,ij,fj->f", cs, Kc, cs) + np.einsum("fi,ij,fj->f", sn, Kc, sn)) / n


def figures():
    """bk01–bk06 (module docstring) and the numbers ``rha…``."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style

    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.star_inference import star_stage as ss
    stage, tr, theta = load()
    stars = json.loads(STARS.read_text())
    fits = json.loads(FITS.read_text())
    run_fit = json.loads((RUN / "summary" / "fit.json").read_text())
    truth = regenerate()
    j_of = {int(s): j for j, s in enumerate(np.asarray(truth["source_id"]))}
    i_of = {int(s): i for i, s in enumerate(stage["stars"]["source_id"])}
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    uhz = MICROHERTZ_PER_DAY
    big = {"axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
           "axes.titlesize": 15}
    with style(), plt.rc_context(big):
        # bk01: the observations
        fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
        for a, (sid, lab) in zip(ax.flat, EXAMPLES.items(), strict=True):
            t, y, e = light_curve(sid)
            a.errorbar(t, 1e3 * y, yerr=1e3 * e, fmt="o", ms=4, color="k", elinewidth=1)
            nu = 10 ** tr["logy"][list(tr["source_id"]).index(sid), 0] * uhz
            a.set_title(f"{lab}: " + rf"$\nu_{{\max}}$ = {nu:.2f} µHz, {t.size} epochs")
            a.set_ylabel(r"flux $-$ 1 [$10^{-3}$]")
        for a in ax[1]:
            a.set_xlabel("time [d since 2010.0]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bk01_rehearsal_light_curves.pdf", bbox_inches="tight")
        plt.close(fig)
        # bk02: the data's periodogram against the template's expected one on the same epochs; below, the stored
        # likelihood's marginal in ν_c
        f = np.geomspace(0.02, 20.0, 400) / uhz
        fig, ax = plt.subplots(2, 4, figsize=(18, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        for k, (sid, lab) in enumerate(EXAMPLES.items()):
            t, y, e = light_curve(sid)
            j = j_of[sid]
            tau = np.abs(t[:, None] - t[None, :])
            noise = np.diag(e**2 + json.loads((RUN / "survey" / "survey.json").read_text())["jitter"] ** 2)
            a = ax[0, k]
            a.plot(f * uhz, 1e6 * periodogram(t, y, f), color="0.6", lw=1, label="data")
            a.plot(f * uhz, 1e6 * expected_periodogram(t, true_kernel(truth, j).get_value(tau) + noise, f),
                   color="tab:red", lw=2, label="truth, expected")
            if np.nan_to_num(float(np.asarray(truth["lsp_sigma"])[j])) > 0:
                a.plot(f * uhz, 1e6 * expected_periodogram(t, true_kernel(truth, j, lsp=False).get_value(tau) + noise,
                                                           f), color="tab:blue", lw=1.5, ls="--",
                       label="truth without LSP")
            nu = 10 ** tr["logy"][list(tr["source_id"]).index(sid), 0] * uhz
            a.axvline(nu, color="k", ls=":")
            a.set(xscale="log", yscale="log", title=lab)
            if k == 0:
                a.set_ylabel(r"periodogram [$10^{-6}$]")
                a.legend(frameon=False, loc="lower left")
            p = ef.pieces_from_cells(ss.star_cells(stage, i_of[sid]), stage["attrs"]["u_edges"])
            w = np.exp(p[:, 4] - p[:, 4].max())
            edges = np.linspace(np.log10(f[0]), np.log10(f[-1]), 120)
            xc = p[:, :2].mean(1)
            h, _ = np.histogram(xc, edges, weights=w)
            h = h / (h.sum() * np.diff(edges))
            b = ax[1, k]
            b.step(10 ** edges[:-1] * uhz, h, where="post", color="k", lw=1.5)
            b.axvline(nu, color="k", ls=":")
            b.set(xscale="log", xlabel=r"frequency [µHz]")
            if k == 0:
                b.set_ylabel(r"likelihood in $\nu_c$")
            for axis in (a.xaxis, b.xaxis):
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(NullFormatter())
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bk02_rehearsal_template_fits.pdf", bbox_inches="tight")
        plt.close(fig)
        # bk03: the stored likelihood in (ν_c, n), the truth marked
        fig, ax = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
        for a, (sid, lab) in zip(ax, EXAMPLES.items(), strict=True):
            p = ef.pieces_from_cells(ss.star_cells(stage, i_of[sid]), stage["attrs"]["u_edges"])
            dens = p[:, 4] - np.log((p[:, 1] - p[:, 0]) * (p[:, 3] - p[:, 2]))
            dens = np.clip(dens - dens.max(), -15, 0)
            x0, x1 = p[:, 0] + np.log10(uhz), p[:, 1] + np.log10(uhz)
            polys = np.stack([np.stack([x0, p[:, 2]], -1), np.stack([x1, p[:, 2]], -1),
                              np.stack([x1, p[:, 3]], -1), np.stack([x0, p[:, 3]], -1)], 1)
            pc = PolyCollection(polys, array=dens, cmap="viridis", edgecolors="none", clim=(-15, 0))
            a.add_collection(pc)
            r = list(tr["source_id"]).index(sid)
            xt, dt = tr["logy"][r]
            a.plot(xt + np.log10(uhz), xt - dt, "*", ms=22, color="tab:red", mec="w", mew=1.5)
            a.set(xlim=(-3.6 + np.log10(uhz), 0.3 + np.log10(uhz)), ylim=(np.log10(1.2), np.log10(15.0)),
                  xlabel=r"$\log_{10}\nu_c$ [µHz]", title=lab)
            if a is ax[0]:
                a.set_ylabel(r"$\log_{10} n$, $n=\nu_c/\Delta\nu$")
        cb = fig.colorbar(pc, ax=ax, fraction=0.02, pad=0.01)
        cb.set_label("log likelihood density (peak 0)")
        fig.savefig(support.FIGURES / "bk03_rehearsal_likelihoods.pdf", bbox_inches="tight")
        plt.close(fig)
        # bk04: the stored likelihoods' calibration over all stars
        lsp = np.array([s["lsp"] for s in stars])
        hpd = np.array([s["hpd"] for s in stars])
        pit = np.array([s["pit_x"] for s in stars])
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        bins = np.linspace(0, 1, 11)
        ax[0].hist([pit[~lsp], pit[lsp]], bins, label=[f"no LSP ({(~lsp).sum()})", f"LSP ({lsp.sum()})"],
                   color=["k", "tab:orange"], density=True)
        ax[0].axhline(1, color="0.5", ls=":")
        ax[0].set(xlabel=r"PIT of the true $\nu_{\max}$", ylabel="density", title=r"(a) where the truth falls in $\nu_c$")
        ax[0].legend(frameon=False)
        for m_, c, lab in ((~lsp, "k", "no LSP"), (lsp, "tab:orange", "LSP")):
            q = np.sort(hpd[m_])
            ax[1].plot(q, np.arange(1, q.size + 1) / q.size, color=c, lw=2, label=lab)
        ax[1].plot([0, 1], [0, 1], color="0.5", ls=":")
        ax[1].set(xlabel="credible level of the truth", ylabel="share of stars", xlim=(0, 1), ylim=(0, 1),
                  title="(b) coverage of the truth")
        ax[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bk04_rehearsal_calibration.pdf", bbox_inches="tight")
        plt.close(fig)
        # bk05: the population fits' pulls
        shown = ("a_g", "b_nu", "a_rho", "b_dnu", "f_nu", "f_dnu", "mu_M", "log_sig_M", "gamma_nu", "gamma_dnu",
                 "k_feh")
        labels = {"a_g": r"$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$", "b_dnu": r"$b_{\Delta\nu}$",
                  "f_nu": r"$f_\nu$", "f_dnu": r"$f_{\Delta\nu}$", "mu_M": r"$\mu_M$", "log_sig_M": r"$\log\sigma_M$",
                  "gamma_nu": r"$\gamma_\nu$", "gamma_dnu": r"$\gamma_{\Delta\nu}$", "k_feh": r"$k_{\rm Fe}$"}
        series = [("truth's y", fits[f"truth/all/{MAXITER}"]["pulls"], "tab:green", "s"),
                  ("cells, run (mixture)", run_fit["pulls_cells"], "0.6", "x"),
                  ("cells, exact", fits.get(f"cells/all/{MAXITER}", {}).get("pulls"), "k", "o"),
                  ("cells, exact, no LSP", fits.get(f"cells/no_lsp/{MAXITER}", {}).get("pulls"), "tab:blue", "D"),
                  ("cells, exact, no capture", fits.get(f"cells/uncaptured/{MAXITER}", {}).get("pulls"),
                   "tab:red", "^")]
        fig, ax = plt.subplots(figsize=(10, 7.5))
        yy = np.arange(len(shown))[::-1]
        for k, (lab, pl, c, mk) in enumerate(series):
            if not pl:
                continue
            v = np.array([np.nan if pl.get(n) is None else pl[n] for n in shown])
            ax.plot(np.clip(v, -12, 12), yy + 0.14 * (k - 2), mk, color=c, ms=9, label=lab, ls="none")
        ax.axvspan(-2, 2, color="0.9", zorder=0)
        ax.axvline(0, color="0.5", ls=":")
        ax.set(yticks=yy, yticklabels=[labels[n] for n in shown], xlabel=r"pull (fit $-$ truth)/error, clipped at 12",
               xlim=(-12.5, 12.5))
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bk05_rehearsal_pulls.pdf", bbox_inches="tight")
        plt.close(fig)
        # bk06: the law against the stars, ν_max against the true log g
        sharp = np.array([(s["numax_84"] - s["numax_16"]) / 2 < SHARP for s in stars])
        cap = np.array([s["numax_50"] - s["x_true"] < CAPTURE[0] and s["pit_x"] > CAPTURE[1] for s in stars])
        x = np.stack([[s["m"], s["l"], s["tau"], s["feh"]] for s in stars])
        logg = x[:, 0] - x[:, 1] + 4 * x[:, 2]

        def law(th):
            _, A, c, _, _ = ef._unpack(np.array([th[n] for n in ef.NAMES]))
            return np.asarray(x @ np.asarray(A).T + np.asarray(c))[:, 0]
        fig, ax = plt.subplots(figsize=(9, 7))
        lu = np.log10(uhz)
        med = np.array([s["numax_50"] for s in stars])
        lo, hi = np.array([s["numax_16"] for s in stars]), np.array([s["numax_84"] for s in stars])
        ax.errorbar(logg[~sharp], med[~sharp] + lu, yerr=[med[~sharp] - lo[~sharp], hi[~sharp] - med[~sharp]], fmt="o",
                    ms=3, color="0.75", elinewidth=0.8, label="broad stars", zorder=1)
        ok_ = sharp & ~cap
        ax.plot(logg[ok_], med[ok_] + lu, "o", ms=6, color="k", label=f"sharp stars ({ok_.sum()})", zorder=3)
        ax.plot(logg[sharp & cap], med[sharp & cap] + lu, "o", ms=8, color="tab:orange", mec="k",
                label=f"sharp, captured by the LSP ({(sharp & cap).sum()})", zorder=4)
        for th_, c, lab in ((theta, "tab:green", "true law"), (run_fit["fit_cells"]["theta"], "0.5", "fit, run"),
                            (fits.get(f"cells/all/{MAXITER}", {}).get("theta"), "k", "fit, exact")):
            if th_ is None:
                continue
            cf = np.polyfit(logg, law(th_), 1)
            g_ = np.linspace(logg.min(), logg.max(), 10)
            ax.plot(g_, np.polyval(cf, g_) + lu, color=c, lw=2.5, label=lab, ls="-" if c != "0.5" else "--")
        ax.set(xlabel=r"true $\log g$ (relative to the Sun) [dex]", ylabel=r"$\log_{10}\nu_{\max}$ [µHz]")
        ax.legend(frameon=False, loc="upper left", fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bk06_rehearsal_law.pdf", bbox_inches="tight")
        plt.close(fig)
    support.replace_numbers("rha", numbers(stars, fits, run_fit, stage)
                            | (dnu_numbers(json.loads(DNU.read_text())) if DNU.exists() else {}))


def numbers(stars, fits, run_fit, stage) -> dict:
    lsp = np.array([s["lsp"] for s in stars])
    hw = np.array([(s["numax_84"] - s["numax_16"]) / 2 for s in stars])
    hpd = np.array([s["hpd"] for s in stars])
    cap = np.array([s["numax_50"] - s["x_true"] < CAPTURE[0] and s["pit_x"] > CAPTURE[1] for s in stars])
    status = np.char.decode(np.asarray(stage["stars"]["status"]).astype("S8"))
    out = {"rhaStars": str(len(status)), "rhaUsed": str(len(stars)), "rhaOk": str(int(np.sum(status == "ok"))),
           "rhaTime": str(int(np.sum(status == "time"))), "rhaFailed": str(int(np.sum(status == "failed"))),
           "rhaLsp": str(int(lsp.sum())), "rhaNoLsp": str(int((~lsp).sum())),
           "rhaHalfWidth": f"{np.median(hw):.2f}", "rhaSharp": str(int((hw < SHARP).sum())),
           "rhaSharpShare": f"{100 * np.mean(hw < SHARP):.0f}",
           "rhaOutsideNoLsp": f"{100 * np.mean(hpd[~lsp] > 0.68):.0f}",
           "rhaOutsideLsp": f"{100 * np.mean(hpd[lsp] > 0.68):.0f}",
           "rhaCaptured": str(int(cap.sum())), "rhaCapturedSharp": str(int((cap & (hw < SHARP)).sum())),
           "rhaCapturedNoLsp": str(int((cap & ~lsp).sum())),
           "rhaCapturedSigma": f"{np.median([s['lsp_sigma'] for s, c in zip(stars, cap, strict=True) if c]) * 1e3:.1f}",
           "rhaOtherSigma": f"{np.median([s['lsp_sigma'] for s, c in zip(stars, cap, strict=True) if s['lsp'] and not c]) * 1e3:.1f}",
           "rhaRunIter": str(run_fit["fit_cells"]["iterations"])}
    names = {"truth": f"truth/all/{MAXITER}", "Exact": f"cells/all/{MAXITER}",
             "NoLsp": f"cells/no_lsp/{MAXITER}", "Uncaptured": f"cells/uncaptured/{MAXITER}",
             "FlatU": f"flat_u/uncaptured/{MAXITER}", "MassPrior": f"mass_prior/all/{MAXITER}",
             "Contaminated": f"contaminated/all/{MAXITER}", "ContAlone": f"contamination_alone/all/{MAXITER}",
             "ContFit": f"contamination_fitted/all/{MAXITER}", "ContFitUnc": f"contamination_fitted/uncaptured/{MAXITER}",
             "ContFitMass": f"contamination_fitted_mass/all/{MAXITER}"}
    pulls = {"Run": run_fit["pulls_cells"], **{k: fits[v]["pulls"] for k, v in names.items() if v in fits}}
    thetas = {"Run": run_fit["fit_cells"]["theta"], **{k: fits[v]["theta"] for k, v in names.items() if v in fits}}
    errs = {"Run": run_fit["fit_cells"]["error"], **{k: fits[v]["error"] for k, v in names.items() if v in fits}}
    pn = {"a_g": "Ag", "b_nu": "Bnu", "a_rho": "Arho", "b_dnu": "Bdnu", "f_nu": "Fnu", "log_sig_M": "SigM",
          "gamma_nu": "Gnu", "gamma_dnu": "Gdnu", "mu_M": "MuM", "k_feh": "Kfeh"}
    for tag, pl in pulls.items():
        t = tag[0].upper() + tag[1:]
        for n, short in pn.items():
            if pl.get(n) is not None:
                out[f"rha{t}Pull{short}"] = f"{pl[n]:+.1f}"
            out[f"rha{t}{short}"] = f"{thetas[tag][n]:.2f}"
            out[f"rha{t}Err{short}"] = f"{errs[tag][n]:.2f}"
        big = [abs(v) for n, v in pl.items() if v is not None and n in pn]
        out[f"rha{t}MaxPull"] = f"{max(big):.1f}"
    for sub, tag in (("all", "All"), ("uncaptured", "Uncaptured"), ("no_lsp", "NoLsp")):
        c = fits.get("compare", {}).get(sub)
        if c:
            out[f"rhaCompareRun{tag}"] = f"{c['run']:.0f}"
            out[f"rhaCompareTruthY{tag}"] = f"{c['truth_y']:+.1f}"
    for k in ("ContFit", "ContFitUnc", "ContFitMass"):           # the fitted share ε, in % (logit ε ± its error)
        if names[k] in fits:
            le, se = fits[names[k]]["theta"]["logit_eps"], fits[names[k]]["error"]["logit_eps"]
            out[f"rha{k}Eps"], out[f"rha{k}EpsLo"], out[f"rha{k}EpsHi"] = (
                f"{100 / (1 + np.exp(-x)):.1f}" for x in (le, le - se, le + se))
    for k, v in names.items():
        if v in fits:
            out[f"rha{k[0].upper() + k[1:]}Stars"] = str(fits[v]["stars"])
            out[f"rha{k[0].upper() + k[1:]}Conv"] = "converged" if fits[v]["converged"] else "not converged"
    return out


if __name__ == "__main__":
    if "--refit" in sys.argv[1:]:
        refit([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")] or None)
    if "--stars" in sys.argv[1:]:
        star_summary()
    if "--dnu" in sys.argv[1:]:
        dnu_test()
    if "--figures" in sys.argv[1:]:
        figures()
