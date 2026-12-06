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
OPTIONS = {"prior": "t1-v1", "strata": STRATA, "per_stratum": PER_STRATUM, "n_draw": 6000, "seed": 55, "arms": "grid,cap5k,settled",
           "max_cells": 20_000, "grid_minutes": 10.0, "reference_cells": 200_000, "reference_minutes": 60.0,
           "chunk": 16384}
LOCAL = {"prior": "t1-v1", "strata": STRATA, "per_stratum": 1, "n_draw": 600, "seed": 55, "arms": "grid,settled", "n_q": 1, "n_s": 2,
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

    from gaia_asteroseismology.amortized.domain import T1_BOX as T1
    from gaia_asteroseismology.amortized.domain import in_domain, observables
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
        w = np.asarray(shares, float) / np.sum(shares)
        for k in EXPONENTS:
            m, se = me.stratum_mean(grads[k], strata, shares)
            worst = [float(np.max(np.abs(grads[k][strata == s]))) if np.any(strata == s) else np.nan
                     for s in range(len(shares))]
            sd = float(np.sqrt(sum(w[s] * np.var(grads[k][strata == s], ddof=1) for s in range(len(shares))
                                   if np.sum(strata == s) > 1)))
            t = tol[k]["tolerance"]
            res[k] = {"shared": m, "se": se, "bias_over_sigma": epsilon * abs(m) / t,
                      "se_over_sigma": epsilon * se / t, "worst": worst, "tolerance": t,
                      # A44: the 2σ upper bound on the systematic bias from these stars, the random part at n_stars, the
                      # per-star spread against the tolerance, and the stars a 2σ bound at the tolerance would take
                      "shared_bound_over_sigma": epsilon * (abs(m) + 2 * se) / t,
                      "random_over_sigma": epsilon * sd / (t * np.sqrt(n_stars)), "spread_over_tol": sd / t,
                      "stars_needed": (2 * sd / t) ** 2}
        res["gpu_hours"] = res["seconds"] * n_stars / 3600.0
        res["worst_bias_over_sigma"] = max(res[k]["bias_over_sigma"] for k in EXPONENTS)
        res["worst_bound_over_sigma"] = max(res[k]["shared_bound_over_sigma"] for k in EXPONENTS)
        res["worst_random_over_sigma"] = max(res[k]["random_over_sigma"] for k in EXPONENTS)
        res["per_star_b1"] = np.abs(grads["b1"])
        res["time_capped"] = int(sum(bool(r[arm]["time"]) for r in rows))
        out[arm] = res
    ref_seconds = me.stratum_mean([r["reference"]["seconds"] for r in rows], strata, shares)[0]
    out["reference"] = {"seconds": ref_seconds, "gpu_hours": ref_seconds * n_stars / 3600.0,
                        "time_capped": int(sum(bool(r["reference"]["time"]) for r in rows))}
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
    """ba01: per arm, the random part at N = 10⁶ and the 2σ bound on the systematic bias from the 60 stars, against the cost; and
    each star's |∂δ/∂b₁| against S/N with the tolerance. ba02: the exact information on the centre against Fisher's.
    Numbers ``mre…``."""
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "grids.npz"))
    if props is None:
        props, shares = star_properties(rows)
    if f_bar is None:
        f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    res = analyse(z, rows, props, shares, f_bar)
    exact, fisher = fisher_check(z, rows, props)
    snr = np.array([r["snr"] for r in rows])
    arms = [a for a in ("grid", "cap5k", "settled") if a in res]
    labels = {"grid": "defaults", "cap5k": "5000-cell cap", "settled": "settled rule"}
    colours = {"grid": "tab:blue", "cap5k": "tab:orange", "settled": "tab:green"}
    from matplotlib.ticker import FuncFormatter, NullFormatter
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
           "axes.titlesize": 14}

    def plain_log(ax, axis="both"):
        for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [getattr(ax, f"{axis}axis")]):
            a.set_major_formatter(plain)
            a.set_minor_formatter(NullFormatter())

    with style(), plt.rc_context(big):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
        for arm in arms:
            r = res[arm]
            x = r["gpu_hours"] / 1e5
            a1.plot([x, x], [r["worst_random_over_sigma"], r["worst_bound_over_sigma"]], color=colours[arm], lw=1.2,
                    ls=":")
            a1.scatter(x, r["worst_random_over_sigma"], s=90, color=colours[arm], label=labels[arm], zorder=3)
            a1.scatter(x, r["worst_bound_over_sigma"], s=90, facecolors="white", edgecolors=colours[arm], lw=2,
                       zorder=3)
        a1.axhline(0.1, color="k", lw=1.2)
        a1.text(0.05, 0.1, "budget", va="bottom", fontsize=13)
        a1.text(0.05, 300, r"open: systematic bias ($2\sigma$ bound)", fontsize=12)
        a1.text(0.05, 0.5, "filled: random part", fontsize=12)
        a1.set_xticks([0, 0.5, 1, 1.5, 2])
        a1.set(yscale="log", xlim=(0, 2), ylim=(0.05, 5000), xlabel=r"A100-hours for $10^6$ stars [$10^5$]",
               ylabel=r"Bias in an exponent, $|\Delta b|/\sigma_b$")
        plain_log(a1, "y")
        a1.legend(frameon=False, loc="center right")
        arm = "settled" if "settled" in res else arms[0]
        a2.scatter(snr, np.maximum(res[arm]["per_star_b1"], 1e-7), s=28, color=colours[arm])
        a2.axhline(res[arm]["b1"]["tolerance"], color="k", lw=1.2)
        a2.text(0.0012, res[arm]["b1"]["tolerance"] * 1.4, "tolerance on the systematic bias", fontsize=12)
        a2.set(xscale="log", yscale="log", ylim=(5e-5, 5), xlabel="S/N",
               ylabel=r"Error gradient $|\partial\delta/\partial b_1|$ [nat]", title=f"Each star, {labels[arm]}")
        plain_log(a2)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ba01_method_pareto.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, a = plt.subplots(figsize=(6.0, 4.4))
        rr = exact / fisher
        top = rr > 100
        a.scatter(snr[~top], rr[~top], s=32, color="tab:purple")
        a.scatter(snr[top], np.full(top.sum(), 80.0), s=60, marker="^", color="tab:purple")
        if top.any():
            a.text(snr[top].min() * 1.4, 80, "above 100", va="center", fontsize=12)
        a.axhline(1.0, color="k", lw=1.2)
        for v in (0.5, 2.0):
            a.axhline(v, color="k", lw=0.8, ls="--")
        a.set(xscale="log", yscale="log", ylim=(0.03, 120), xlabel="S/N", ylabel="Exact / Fisher information",
              title=r"Information on the centre of $\log\nu_{\max}$")
        plain_log(a)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ba02_fisher_check.pdf", bbox_inches="tight")
        plt.close(fig)
    ratio = exact / fisher
    numbers = {"mreStars": str(len(rows)), "mreFisherRatio": f"{np.median(ratio):.2f}",
               "mreFisherOver": str(int(np.sum(ratio < 0.5))), "mreFisherUnder": str(int(np.sum(ratio > 2))),
               "mreFisherOverBright": str(int(np.sum((ratio < 0.5) & (snr >= 1)))),
               "mreFisherBrightCount": str(int(np.sum(snr >= 1))),
               "mreRefHours": support.sci(res["reference"]["gpu_hours"], 1),
               "mreRefMinutes": f"{res['reference']['seconds'] / 60:.0f}",
               "mreRefCapped": str(res["reference"]["time_capped"])}
    for arm, word in (("grid", "Grid"), ("cap5k", "Cap"), ("settled", "Settled")):
        if arm not in res:
            continue
        r = res[arm]
        numbers[f"mre{word}Hours"] = support.sci(r["gpu_hours"], 1)
        numbers[f"mre{word}Minutes"] = f"{r['seconds'] / 60:.0f}"
        numbers[f"mre{word}Capped"] = str(r["time_capped"])
        numbers[f"mre{word}Bound"] = f"{r['worst_bound_over_sigma']:.0f}"
        numbers[f"mre{word}RandomBOne"] = f"{r['b1']['random_over_sigma']:.2f}"
        numbers[f"mre{word}RandomBTwo"] = f"{max(r['b2']['random_over_sigma'], r['c2']['random_over_sigma']):.2f}"
        spread = [r[k]["spread_over_tol"] for k in ("b1", "c1", "b2", "c2")]
        numbers[f"mre{word}SpreadLo"] = support.sci(min(spread), 0)
        numbers[f"mre{word}SpreadHi"] = support.sci(max(spread), 0)
        numbers[f"mre{word}StarsNeeded"] = support.sci(min(r[k]["stars_needed"] for k in ("b1", "c1", "b2", "c2")), 0)
    lost = [r["reference"]["log_z"] - r["grid"]["log_z"] for r in rows]
    numbers["mreWorstLoss"] = f"{max(lost):.0f}"
    numbers["mreWorstLossCells"] = str(rows[int(np.argmax(lost))]["grid"]["cells"])
    # the first round does the same work in every arm; the defaults' arm runs first and pays the compilation (A44)
    if all("history" in r.get(arm, {}) for r in rows for arm in ("grid", "cap5k", "settled")):
        first = {arm: np.median([r[arm]["history"][0]["seconds"] for r in rows]) for arm in ("grid", "cap5k", "settled")}
        numbers["mreFirstRoundFirst"] = f"{first['grid']:.0f}"
        numbers["mreFirstRoundOther"] = f"{np.median([first['cap5k'], first['settled']]):.0f}"
        numbers["mreCompileSeconds"] = f"{first['grid'] - np.median([first['cap5k'], first['settled']]):.0f}"
    if write_numbers:
        support.replace_numbers("mre", numbers)
    print(json.dumps(numbers, indent=1))
    return res
