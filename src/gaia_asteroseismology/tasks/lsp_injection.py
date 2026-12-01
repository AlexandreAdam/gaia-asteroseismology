"""The LSP and ν_max, tested by injection: when does the template take a long secondary period for the star's
oscillation, and what flags it (study 78; lab notebook A61; PLAN T1.13, T1.6L (f)).

* ``lsp-injection --mocks-file F``: index i of N takes every N-th mock of the list below and fits each by maximum likelihood (``validation.misspecification.LightCurveFit``:
  numpy, nothing compiled; every start's optimum kept) with two models: ``template``, the adopted template (c = 1, s = 1; ν_c, Γ, A and a jitter free),
  and ``lsp``, the same plus T1.13's LSP term (an SHO of rms σ_L, natural frequency f_L and quality Q_L over the
  model's prior: 300–2000 d, Q 1–30). The starts: the same grid of ν_c for every star (0.05–5 µHz), times three LSP
  periods for ``lsp``. Every start's optimum is stored, so that flags can be built and calibrated after the run.
  Writes ``rows_<i>.npz``; after every mock ``rows_<i>.partial.npz``, from which a rerun of the task resumes (a time
  limit loses at most one mock).

  The mocks (``F``, built on the laptop by study 78), for each star, sky position, epoch error σ and realization r:

  - ``kepler``: study 77's real Kepler light curve at DR4's epochs, plus an LSP drawn as an SHO from the star's r-th
    OGLE donor (``F``'s ``lsp_*``: the period and the rms scaled from an OGLE star of similar ν_c, by the period's
    ratio to the oscillation's and the rms's ratio to it, sequence D's scaling), plus N(0, σ²);
  - ``N``: a draw of the richer model N fitted to the star's Kepler spectrum plus the same LSP, plus N(0, σ²): the
    controlled version, every part of the truth known;
  - ``ogle``: a real OGLE-III LMC light curve (I band, eight years, a cadence of days), its segment r at DR4's LMC
    epochs (the epochs shifted by r × ``F``'s ``ogle_shift``; the nearest OGLE point within two days, else no
    information), its amplitude scaled from I to G (``F``'s ``ogle_to_g``), plus N(0, σ²); the truth the fit of the full
    dense light curve (study 73's N+L: ν_c and the LSP).
* ``--models lsp,lsp_bg`` (study 98; lab notebook A66): beside the LSP model, ``lsp_bg``, the same with the template's
  tied granulation term replaced by free granulation and envelope terms (``LightCurveFit(background=True)``, at model
  N's median frequencies, their amplitudes fitted, starting from model N's medians and from the LSP model's optimum),
  every start's optimum and the background's amplitudes stored, so that the two can be compared mock by mock; and
  ``lsp_bgk``, the same background with Karoff's profile 1/(1 + x² + x⁴) (an SHO of quality 1/√3, as in Huber et al.
  2009) instead of Harvey's 1/(1 + x⁴) (quality 1/√2).
* ``lsp-injection-summary --from-stage S --from-count N``: the shards into one ``results.npz``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``kind``            —           0 kepler, 1 N, 2 ogle (``KINDS``)
``truth_nu``        ν_c^true    the truth's ν_c [d⁻¹] (kepler: Yu et al.'s ν_max)
``truth_fl``        f_L^true    the injected LSP's natural frequency [d⁻¹]
``truth_ratio``     σ_L/σ_osc   the LSP's rms over the oscillation's
``{m}_all_*``       —           every start's optimum: log₁₀ ν_c, log₁₀ f_L, log₁₀ σ_L, −log L
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A61, "The LSP and ν_max"; PLAN T1.13, T1.6L (f).
"""
from __future__ import annotations

import json
import time

import numpy as np

from .registry import task
from .template_injection import MASKED, MICROHERTZ_PER_DAY, _path, floats, load_input

KINDS = ("kepler", "N", "ogle")
MODELS = ("template", "lsp")                     # the default run's models (study 78)
ALL_MODELS = ("template", "lsp", "lsp_bg", "lsp_bgk")   # lsp_bg: the template, its LSP and a free Harvey background;
BACKGROUND_MODELS = ("lsp_bg", "lsp_bgk")                 # lsp_bgk: the same with Karoff's profile (study 98)
BG_STARTS = (np.log10(0.73), np.log10(0.60))     # β_gran, β_env: model N's medians on the Kepler giants (study 97)
BG_BOUNDS = (-3.0, np.log10(3.0))
TEMPLATE_FREE = ("log_nu_c", "log_linewidth", "log_amplitude", "jitter")
LSP_FREE = TEMPLATE_FREE + ("log_lsp_amplitude", "log_lsp_frequency", "log_lsp_quality")
LSP_PERIODS = (300.0, 2000.0)                    # d: the model's prior (simulation.template_prior)
LSP_Q = (1.0, 30.0)
LSP_STARTS = (400.0, 900.0, 1800.0)              # d


def mocks(inp: dict, sets, sigmas, realizations: int) -> list[tuple]:
    """Every mock as (kind, star, set name, σ index, realization), in a fixed order."""
    out = []
    for name in sets:
        for k in (0, 1):
            has = np.ones(inp["kic"].size, bool) if k == 0 else inp["has_N"].astype(bool)
            for s in np.flatnonzero(has):
                for q in range(len(sigmas)):
                    for r in range(realizations):
                        out.append((k, int(s), name, q, r))
    for o in range(inp["ogle_nu"].size):
        for q in range(len(sigmas)):
            for r in range(realizations):
                out.append((2, o, "lmc", q, r))
    return out


def make_mock(inp: dict, kind: int, star: int, set_name: str, sigma: float, r: int, seed: int):
    """(t, y, per-epoch errors, truth) of one mock (module docstring); truth: ν_c, f_L, σ_L, Q_L, σ_L/σ_osc."""
    from ..validation import misspecification as ms
    rng = np.random.default_rng(seed)
    if kind == 2:
        t = np.asarray(inp["ogle_t"], float)
        flux = np.asarray(inp["ogle_flux"][star, r], float)
        ok = np.isfinite(flux)
        y = np.where(ok, flux + sigma * rng.standard_normal(t.size), 0.0)
        truth = (inp["ogle_nu"][star], 1 / inp["ogle_lsp_period"][star], inp["ogle_lsp_sigma"][star],
                 inp["ogle_lsp_q"][star], inp["ogle_lsp_sigma"][star] / inp["ogle_osc_rms"][star])
        return t, y, np.where(ok, sigma, MASKED), np.array(truth, float)
    period, sl, ql = (float(inp[f"lsp_{k}"][star, r]) for k in ("period", "sigma", "q"))
    lsp = [(sl, 1.0 / period, ql)]
    if kind == 0:
        t = np.asarray(inp[f"tk_{set_name}"], float)
        flux = np.asarray(inp[f"k_{set_name}"][star], float)
        ok = np.isfinite(flux)
        K = ms.sho_covariance_numpy(t, lsp)
        draw = np.linalg.cholesky(K + 1e-14 * np.eye(t.size)) @ rng.standard_normal(t.size)
        y = np.where(ok, flux + draw + sigma * rng.standard_normal(t.size), 0.0)
        sig = np.where(ok, sigma, MASKED)
        nu = float(inp["numax_yu"][star]) / MICROHERTZ_PER_DAY
    else:
        t = np.asarray(inp[f"t_{set_name}"], float)
        a, n = int(inp["start_N"][star]), int(inp["count_N"][star])
        terms = [tuple(x) for x in inp["terms_N"][a:a + n]] + lsp
        K = ms.sho_covariance_numpy(t, terms)
        y = np.linalg.cholesky(K + 1e-14 * np.eye(t.size)) @ rng.standard_normal(t.size)
        y = y + sigma * rng.standard_normal(t.size)
        sig = np.full(t.size, sigma)
        nu = float(inp["nu_N"][star])
    return t, y, sig, np.array([nu, 1.0 / period, sl, ql, sl / float(inp["osc_rms"][star])], float)


def model_fit(t, model: str):
    """The fit of ``model`` on epochs t (``LightCurveFit``: numpy, nothing compiled; the errors given per call)."""
    from ..validation import misspecification as ms
    if model in BACKGROUND_MODELS:
        return ms.LightCurveFit(t, free=LSP_FREE + ms.BACKGROUND, lsp=True, background=True,
                                background_q=ms.KAROFF_Q if model == "lsp_bgk" else ms.HARVEY_Q)
    return ms.LightCurveFit(t, free=LSP_FREE if model == "lsp" else TEMPLATE_FREE, lsp=model == "lsp")


def model_hold(model: str) -> dict:
    h = {"log_nu_c": -1.0, "log_linewidth": -2.0, "shape": 1.0, "log_dnu_factor": 0.0, "log_amplitude": -2.0,
         "error_scale": 1.0, "jitter": 0.0}
    if model in ("lsp",) + BACKGROUND_MODELS:
        h.update({"log_lsp_amplitude": -2.0, "log_lsp_frequency": -3.0, "log_lsp_quality": 0.7})
    if model in BACKGROUND_MODELS:
        h.update({"log_bg_gran": BG_STARTS[0], "log_bg_env": BG_STARTS[1]})
    return h


def starts_and_bounds(model: str, y, sig, n_starts: int):
    """The ν_c grid (Q = 10, the excess rms), times the LSP's starting periods for ``lsp``; the bounds (the LSP's
    the model's prior)."""
    from .template_injection import starts_and_bounds as base
    starts, bounds = base("template", y, sig, n_starts)
    if model == "template":
        return starts, bounds
    if model in BACKGROUND_MODELS:                    # the LSP's starts, the background at model N's medians
        lsp_starts, lsp_bounds = starts_and_bounds("lsp", y, sig, n_starts)
        return [list(p) + list(BG_STARTS) for p in lsp_starts], lsp_bounds + [BG_BOUNDS, BG_BOUNDS]
    lo_a = -4.0
    out = []
    for p in starts:
        for period in LSP_STARTS:
            out.append(list(p) + [max(p[2] - 0.3, lo_a + 0.1), np.log10(1 / period), np.log10(5.0)])
    bounds = bounds + [(lo_a, np.log10(0.5)), (np.log10(1 / LSP_PERIODS[1]), np.log10(1 / LSP_PERIODS[0])),
                       tuple(np.log10(LSP_Q))]
    return out, bounds


@task("lsp-injection")
def lsp_injection(ctx, mocks_file: str = "", sets: str = "b70,ecl0,b45,b20,bulge,lmc",
                  sigmas: str = "0.001,0.004,0.016", realizations: int = 5, n_starts: int = 12, seed: int = 78,
                  limit: int = 0, models: str = "template,lsp"):
    """This index's share of the mocks (module docstring); ``limit`` > 0 fits only the first ``limit`` (tests);
    ``models`` the fitted models, in order (``ALL_MODELS``; lsp_bg also starts from lsp's optimum when lsp precedes
    it)."""
    run_models = tuple(m for m in models.split(",") if m)
    if not run_models or any(m not in ALL_MODELS for m in run_models):
        raise ValueError(f"models {models!r}: from {ALL_MODELS}")
    if not mocks_file:
        raise ValueError("lsp-injection needs --mocks-file")
    inp = load_input(_path(ctx, mocks_file))
    sig_list = floats(sigmas)
    names = [s for s in sets.split(",") if s]
    todo = mocks(inp, names, sig_list, realizations)[ctx.index::ctx.count]
    if limit > 0:
        todo = todo[:limit]
    width = {m: n_starts * (len(LSP_STARTS) if m in ("lsp",) + BACKGROUND_MODELS else 1) for m in run_models}
    fits, rows = {}, []
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    partial = ctx.output_dir / f"rows_{ctx.index:03d}.partial.npz"
    stamp = json.dumps({"mocks_file": mocks_file, "sets": sets, "sigmas": sigmas, "realizations": realizations,
                        "n_starts": n_starts, "seed": seed, "limit": limit, "models": models, "count": ctx.count},
                       sort_keys=True)
    if partial.exists():                          # resume: the mocks an earlier attempt finished, in the same order
        with np.load(partial) as z:
            if "stamp" in z.files and str(z["stamp"]) == stamp:
                keys = [key for key in z.files if key != "stamp"]
                rows = [{key: z[key][j] for key in keys} for j in range(len(z["kind"]))]
        print(f"resuming after {len(rows)} of {len(todo)} mocks", flush=True)

    def save(path):
        table = {key: np.array([r_[key] for r_ in rows]) for key in rows[0]} if rows else {"kind": np.zeros(0, int)}
        tmp = path.with_name(path.name.replace(".npz", ".tmp.npz"))
        np.savez(tmp, **table, **({"stamp": np.array(stamp)} if path == partial else {}))
        tmp.replace(path)
    for k, star, set_name, q, r in todo[len(rows):]:
        t_mock = time.time()
        sigma = sig_list[q]
        si = names.index(set_name) if set_name in names else 99
        mock_seed = seed * 1_000_003 + ((((k * 1000 + star) * 100 + si) * 10 + q) * 100 + r)
        t, y, sig, truth = make_mock(inp, k, star, set_name, sigma, r, mock_seed)
        row = {"kind": k, "star": star, "set": set_name, "sigma": sigma, "realization": r,
               "epochs": int(np.sum(sig < MASKED / 10)), "truth_nu": truth[0], "truth_fl": truth[1],
               "truth_sl": truth[2], "truth_ql": truth[3], "truth_ratio": truth[4]}
        found = {}
        for m in run_models:
            key = (set_name, k == 0, k == 2, m)
            if key not in fits:
                fits[key] = model_fit(t, m)
            starts, bounds = starts_and_bounds(m, y, sig, n_starts)
            q = found.get("template")
            if m == "lsp" and q is not None and np.all(np.isfinite(q)):     # also from the template's optimum with a
                starts = starts + [list(q) + [-3.9, np.log10(1 / period), np.log10(5.0)]   # faint LSP: never worse
                                   for period in LSP_STARTS]
            q = found.get("lsp")
            if m in BACKGROUND_MODELS and q is not None and np.all(np.isfinite(q)):  # also from the LSP's optimum
                starts = starts + [list(q) + list(BG_STARTS), list(q) + [BG_STARTS[0] - 0.5, BG_STARTS[1] - 0.5]]
            res = fits[key].fit_light_curve(y, model_hold(m), starts, bounds, sigma=sig, keep_all=True)
            p = res["p"]
            found[m] = p
            row.update({f"{m}_lognu": float(p[0]), f"{m}_nll": res["nll"], f"{m}_err": float(np.sqrt(res["cov"][0, 0]))
                        if np.isfinite(res["cov"][0, 0]) and res["cov"][0, 0] > 0 else np.nan,
                        f"{m}_starts_ok": res["starts_ok"]})
            allp = np.full((width[m], 4), np.nan)
            for i, (pp, nll) in enumerate(res["all"][: width[m]]):
                with_lsp = m in ("lsp",) + BACKGROUND_MODELS
                allp[i] = (pp[0], pp[5] if with_lsp else np.nan, pp[4] if with_lsp else np.nan, nll)
            row.update({f"{m}_all_nu": allp[:, 0], f"{m}_all_fl": allp[:, 1], f"{m}_all_sl": allp[:, 2],
                        f"{m}_all_nll": allp[:, 3]})
            if m == "lsp":
                row.update({"lsp_fl": float(p[5]), "lsp_sl": float(p[4]), "lsp_ql": float(p[6])})
            if m in BACKGROUND_MODELS:
                row.update({f"{m}_fl": float(p[5]), f"{m}_sl": float(p[4]), f"{m}_ql": float(p[6]),
                            f"{m}_bg_gran": float(p[7]), f"{m}_bg_env": float(p[8])})
        rows.append(row)
        save(partial)                             # after every mock: a time limit loses at most one
        print(f"mock {len(rows)}/{len(todo)} (kind {k}, {set_name}): {time.time() - t_mock:.0f} s", flush=True)
    save(ctx.output_dir / f"rows_{ctx.index:03d}.npz")
    partial.unlink(missing_ok=True)
    return {"mocks": len(rows)}


@task("lsp-injection-summary")
def lsp_injection_summary(ctx, from_stage: str = "fits", from_count: int = 0, partial: bool = False):
    """The shards into ``results.npz`` (module docstring). ``partial``: a task that did not finish contributes the
    mocks its partial file holds (``rows_<i>.partial.npz``), and the summary records which shards were partial."""
    if from_count < 1:
        raise ValueError("lsp-injection-summary needs --from-count")
    files = []
    for i in range(from_count):
        f = ctx.stage_dir(from_stage) / f"rows_{i:03d}.npz"
        if not f.exists() and partial:
            f = ctx.stage_dir(from_stage) / f"rows_{i:03d}.partial.npz"
        files.append(f)
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are missing")
    parts = [{k: v for k, v in p.items() if k != "stamp"} for p in (dict(np.load(f)) for f in files)]
    parts = [p for p in parts if p.get("kind", np.zeros(0)).size]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "results.npz", **out)
    return {"rows": int(out["kind"].size), "partial_shards": [i for i, f in enumerate(files) if "partial" in f.name]}
