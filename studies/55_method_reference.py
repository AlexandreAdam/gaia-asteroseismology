"""
Study 55: T1.15 (b) and the grid's arms of (c): an S/N-stratified population of simulated T1 stars, each refined to a
converged reference and by three of the grid's stopping rules, its term in the population fit on 27 population
densities for each (lab notebook A44; PLAN T1.15).

The population: simulated T1 stars (the amortized stream's validation draws of seed 55 on DR4-like sampling, kept in
T1's domain) in the five S/N strata of study 54 (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3), 12 a stratum, each stratum's stars
in draw order so that it carries T1's own mix of ν_max, Q and sampling (``grid_refinement.select_stratified``). The
strata's shares of T1 (in the 6000 draws: 37, 12, 14, 14, 23 %) weight them when the errors are propagated. G band, the
outlier mixture of the reference likelihood; no LSP branch yet (the evaluator has no LSP term: T1.13).

Per star (``grid-refine``, the evaluator at a 16 384-row batch, study 47):
  arms       the grid's defaults (≤ 2 × 10⁴ cells), a 5000-cell cap, the settled rule (stop once log Z moved by
             < 0.01 nat over two rounds); each ≤ 10 minutes;
  reference  every column refined in u, reach 25 nats, tol 0.25, mass_tol 10⁻⁴, no stop at the resolution, ≤ 2 × 10⁵
             cells or 60 minutes;
  terms      log I(Λ) on the 27 densities around the truth (centres shifted −0.3 … 0.3 dex in log ν_c, −0.04, 0, 0.04 in
             log Δν, widths 0.05 and 0.02 dex), for each run: δ = arm − reference, and its change across the centres,
             the gradient the budget needs (a shift of the centre by Δb (ℓ − ℓ₀) is a change of an exponent b).

  grid     60 tasks (``grid-refine``), one A100 80 GB, 1 CPU, 32 GB, 2 h; star_<i>.npz (a few MB each).
  summary  one task (``grid-summary --terms-only``): each run's terms and coarse map, and summary.json (fetched).

What it decides, with study 54's budget: whether the grid's arms meet the per-star tolerance stratum by stratum
(worst case within each stratum), at what cost (seconds and cells per star), and how well the Fisher approximation of
study 54 holds against the exact terms. Figures and numbers when fetched.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/55_method_reference.py --machine <profile>
    gaia-seismo-jobs submit method-reference-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "method-reference-v0"
STRATA = "0,0.1,0.3,1,3,1e9"
PER_STRATUM = 12
N_STARS = 5 * PER_STRATUM
OPTIONS = {"strata": STRATA, "per_stratum": PER_STRATUM, "n_draw": 6000, "seed": 55, "arms": "grid,cap5k,settled",
           "max_cells": 20_000, "grid_minutes": 10.0, "reference_cells": 200_000, "reference_minutes": 60.0,
           "chunk": 16384}
LOCAL = {"strata": STRATA, "per_stratum": 1, "n_draw": 600, "seed": 55, "arms": "grid,settled", "n_q": 1, "n_s": 2,
         "refits": 0, "max_cells": 600, "reference_cells": 1200, "reference_minutes": 2.0, "offsets_x": "0",
         "offsets_d": "0", "chunk": 1024}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False) -> Run:
    n = 1 if local else N_STARS
    stages = (Stage("grid", "grid-refine", LOCAL if local else OPTIONS, count=n, resources={} if local else GPU),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n, "terms_only": True},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 55: T1.15 (b), an S/N-stratified reference and the grid's stopping rules")


def star_properties(rows, n_draw: int = 6000, seed: int = 55, strata: str = STRATA, per_stratum: int = PER_STRATUM):
    """Each star's (ℓ, τ, G epochs, G errors, θ) and the strata's shares of T1, by redoing the task's draws (the summary
    keeps the selection's index, not the star's L and T_eff)."""
    import numpy as np

    from gaia_asteroseismology.amortized.domain import T1, in_domain, observables
    from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.tasks.grid_refinement import _library
    edges = [float(v) for v in strata.split(",")]
    toks, _, _ = draw_stars(n_draw, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                            prior=TemplatePrior())
    obs = observables(toks)
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in toks])
    ok = in_domain(obs, T1)
    counts = [int(np.sum(ok & (snr >= a) & (snr < b))) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    shares = np.array(counts) / sum(counts)
    props = []
    for r in rows:
        k, j = divmod(int(r["star"]), per_stratum)
        q = np.flatnonzero(ok & (snr >= edges[k]) & (snr < edges[k + 1]))[j]
        g = toks[q].values[:, 2] > 0.5
        a, nu, gamma, sh, c = toks[q].theta[:5]
        props.append({"ell": float(np.log10(obs["L"][q])), "tau": float(np.log10(obs["Teff"][q])),
                      "t": np.asarray(toks[q].dt)[g], "sigma": np.asarray(toks[q].values[:, 1])[g],
                      "theta": (nu, gamma, sh, c, a)})
    return props, shares


def analyse(z, rows, props, shares, f_bar, n_stars: float = 1e6, epsilon: float = 0.1):
    """Per arm: the shared gradients and their ratio to the budget's tolerance, the worst star per stratum, the cost."""
    import numpy as np

    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import EXPONENTS, budget
    tol = budget(f_bar, n_stars, epsilon)
    offsets = np.asarray(rows[0]["offsets"], float)
    strata = np.array([r["stratum"] for r in rows])
    ell = np.array([p["ell"] for p in props])
    tau = np.array([p["tau"] for p in props])
    arms = [a for a in ("grid", "cap5k", "settled") if f"0/{a}/terms" in z]
    out = {}
    for arm in arms:
        gx, gd = np.zeros(len(rows)), np.zeros(len(rows))
        for i in range(len(rows)):
            d = np.asarray(z[f"{i}/{arm}/terms"], float) - np.asarray(z[f"{i}/reference/terms"], float)
            gx[i], gd[i] = me.centre_gradient(offsets, d - d.mean())
        grads = me.exponent_gradients(gx, gd, ell, tau)
        res = {"seconds": me.stratum_mean([r[arm]["seconds"] for r in rows], strata, shares)[0],
               "cells": me.stratum_mean([r[arm]["cells"] for r in rows], strata, shares)[0]}
        for k in EXPONENTS:
            m, se = me.stratum_mean(grads[k], strata, shares)
            worst = [float(np.max(np.abs(grads[k][strata == s]))) if np.any(strata == s) else np.nan
                     for s in range(len(shares))]
            res[k] = {"shared": m, "se": se, "bias_over_sigma": epsilon * abs(m) / tol[k]["tolerance"],
                      "se_over_sigma": epsilon * se / tol[k]["tolerance"], "worst": worst,
                      "tolerance": tol[k]["tolerance"]}
        res["gpu_hours"] = res["seconds"] * n_stars / 3600.0
        res["worst_bias_over_sigma"] = max(res[k]["bias_over_sigma"] for k in EXPONENTS)
        out[arm] = res
    ref_seconds = me.stratum_mean([r["reference"]["seconds"] for r in rows], strata, shares)[0]
    out["reference"] = {"seconds": ref_seconds, "gpu_hours": ref_seconds * n_stars / 3600.0}
    return out


def fisher_check(z, rows, props):
    """Each star's exact information about its centre in log ν_max (the reference's curvature) and the Fisher
    approximation of study 54, 1/(C_y,xx + w_x²)."""
    import numpy as np

    from gaia_asteroseismology.tasks.grid_refinement import WIDTH_X
    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import star_c_y
    offsets = np.asarray(rows[0]["offsets"], float)
    exact = np.array([me.centre_curvature(offsets, z[f"{i}/reference/terms"]) for i in range(len(rows))])
    fisher = np.array([1.0 / (star_c_y(p["t"], p["sigma"], p["theta"])[0, 0] + WIDTH_X**2) for p in props])
    return exact, fisher


def figures(summary_dir, write_numbers: bool = False, props=None, shares=None, f_bar=None):
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style

    from gaia_asteroseismology.validation.population_budget import EXPONENTS
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "grids.npz"))
    if props is None:
        props, shares = star_properties(rows)
    if f_bar is None:
        f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    res = analyse(z, rows, props, shares, f_bar)
    exact, fisher = fisher_check(z, rows, props)
    snr = np.array([r["snr"] for r in rows])
    labels = {"grid": "defaults (≤ 2×10⁴ cells)", "cap5k": "5000-cell cap", "settled": "settled rule"}
    labels = {k: v.replace("≤", r"$\le$").replace("×10⁴", r"$\times10^4$") for k, v in labels.items()}
    with style():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        for arm, colour in zip(("grid", "cap5k", "settled"), ("tab:blue", "tab:orange", "tab:green"), strict=True):
            if arm not in res:
                continue
            r = res[arm]
            if not np.isfinite(r["worst_bias_over_sigma"]):
                continue
            k = max(EXPONENTS, key=lambda e: r[e]["bias_over_sigma"])
            a1.errorbar(r["gpu_hours"], max(r["worst_bias_over_sigma"], 1e-4), yerr=r[k]["se_over_sigma"], fmt="o",
                        color=colour, label=labels[arm])
        a1.axhline(0.1, color="k", lw=0.8)
        a1.set(xscale="log", yscale="log", xlabel=r"A100-hours for $10^6$ stars", ylabel=r"$|\Delta\Lambda|/\sigma$ (worst exponent)")
        a1.legend(fontsize=7, frameon=False)
        a2.scatter(fisher, exact, c=np.log10(np.maximum(snr, 1e-3)), s=10, cmap="viridis")
        lim = [min(fisher.min(), exact.min()) * 0.8, max(fisher.max(), exact.max()) * 1.2]
        a2.plot(lim, lim, color="k", lw=0.8)
        a2.set(xscale="log", yscale="log", xlabel=r"Fisher: $1/(C_{y,xx}+w_x^2)$", ylabel="exact curvature",
               title=r"information on the centre [dex$^{-2}$]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ba01_method_pareto.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"mreStars": str(len(rows)), "mreFisherRatio": f"{np.median(exact / fisher):.2f}",
               "mreRefHours": support.sci(res["reference"]["gpu_hours"], 1)}
    for arm, word in (("grid", "Grid"), ("cap5k", "Cap"), ("settled", "Settled")):
        if arm in res:
            numbers[f"mre{word}Hours"] = support.sci(res[arm]["gpu_hours"], 1)
            numbers[f"mre{word}Bias"] = f"{res[arm]['worst_bias_over_sigma']:.2g}"
    if write_numbers:
        support.replace_numbers("mre", numbers)
    print(json.dumps({a: {k: v for k, v in r.items() if k in ("gpu_hours", "worst_bias_over_sigma")} for a, r in res.items()},
                     indent=1))
    print(numbers)
    return res
