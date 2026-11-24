"""
Study 59: T1.15 (c)'s random arms on study 55's stars, against study 55's references, each traced along its own knob
(lab notebook A44; PLAN T1.15).

Study 55 found the grid's error deterministic and unboundable by averaging (A44, "The grid's arms against the budget").
The arms here are random by construction: each star's term is an importance-sampling estimate of the same integral the
reference computes (``amortized.importance_terms``: the grid's own pointwise likelihood, the amplitude by Laplace), so
its error has no shared part beyond the log's −½ se² bias, which each star's draws measure and the analysis removes.
The proposal comes from study 58's template head (``template-head-v0``) at ``HEAD_STEP`` = 10⁶ steps, exported while
its training goes on to 4 × 10⁶ (the checkpoint must exist: about 18 h into the training).

The stars: study 55's 60 (12 in each S/N stratum, the same light curves and seeds), no reference rerun (study 55's
``method-reference-v0`` summary is read for it). Per star (``grid-refine``, no grid arm, no reference):

  head       512 draws from the template head (Heun, 32 steps), shared by every arm of the star;
  is<K>      the head's kernels in (ν_c, Δν, Q, s) as proposal, K = 256, 1024, 4096, 16 384 draws;
  pop<K>     the same kernels tilted by a pilot population density (your request, 2026-11-24, after Essick & Farr 2022,
             arXiv:2204.00461: the precision these sums need grows with how far the population is from the interim
             prior): each Gaussian kernel times the population's Gaussian in (log ν_c, log Δν), with the untilted
             kernels (30 %) and the box (10 %) as defence, the same K; the pilot is the simulated population's centre
             (o_x = o_d = 0: a pilot fit's best case; the other densities, up to 0.3 dex off, show what a wrong pilot
             costs, from the same draws);
  hybrid<C>  a grid of at most C = 300, 1000, 3000 cells seeded by the head, its cells the proposal in (ν_c, Δν),
             4096 draws;
  w<σ>       the averaging width swept (your request, 2026-11-24; study 39 swept it for the one-mode head, A32: 0.02–0.07
             equivalent there): the head's post-hoc average of relative width σ = 0.02, 0.03, 0.05, 0.07, 0.10, 0.15 at
             10⁶ steps, its own 512 draws, importance sampling with 4096: the efficiency and the random part against σ.

  head     one task (``export-head``): template-head-v0's checkpoint at 10⁶ steps as head/model.eqx, and its post-hoc
           averages of the six widths as head/model_<σ>.eqx (~23 MB each; each width's profile error recorded).
           1 CPU, 8 GB, 15 min.
  grid     60 tasks, after head, one A100 80 GB, 1 CPU, 32 GB, 1 h (≈ 10 minutes expected: the 16 384-draw arm a few seconds, the
           3000-cell hybrid a few minutes); star_<i>.npz (≲ 1 MB each).
  summary  one task (``grid-summary --terms-only``): terms, standard errors, ESS, k̂ per arm: fetched.

What it decides, with study 54's budget (ε = 0.1, N = 10⁶): for each arm and knob, (1) whether its stated errors are
honest (δ/se against N(0, 1) over the stars and densities, δ the arm's term less the reference's); (2) its random part
at 10⁶ stars, which 60 stars measure; (3) the shared part's bound, from the −½ se² bias left after correction; (4) its
cost. Each method becomes a curve on the Pareto plot (bias against A100-hours for 10⁶ stars), with study 55's grid
arms beside them; and the averaging width that makes the head the best proposal. Figures bb01 (the Pareto plot), bb02
(calibration), bb03 (efficiency against the averaging width); numbers ``mar…``.

Usage (Alexandre submits once template-head-v0 has passed 10⁶ steps; plan on the machine that submits):

    gaia-seismo-jobs plan studies/59_method_arms.py --machine rusty
    gaia-seismo-jobs submit method-arms-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "method-arms-v0"
REFERENCE_RUN = "method-reference-v0"
HEAD_RUN, HEAD_STEP = "template-head-v0/train/model_00", 1_000_000
HEAD = f"{NAME}/head/model.eqx"
WIDTHS = "0.02,0.03,0.05,0.07,0.1,0.15"
IS_DRAWS, HYBRID_CELLS, HYBRID_DRAWS = "256,1024,4096,16384", "300,1000,3000", 4096
POP_DRAWS = IS_DRAWS
N_STARS = 60
OPTIONS = {"strata": "0,0.1,0.3,1,3,1e9", "per_stratum": 12, "n_draw": 6000, "seed": 55, "arms": "",
           "no_reference": True, "max_cells": 20_000, "grid_minutes": 10.0, "chunk": 16384, "head": HEAD,
           "head_draws": 512, "head_steps": 32, "is_draws": IS_DRAWS, "pop_draws": POP_DRAWS, "pop_pilot": "0,0",
           "hybrid_cells": HYBRID_CELLS, "hybrid_draws": HYBRID_DRAWS, "head_widths": WIDTHS, "width_draws": 4096}
LOCAL = {"strata": "0,0.1,0.3,1,3,1e9", "per_stratum": 1, "stars": "4", "n_draw": 600, "seed": 55, "arms": "",
         "no_reference": True, "n_q": 3, "n_s": 3, "refits": 0, "max_cells": 600, "offsets_x": "0", "offsets_d": "0",
         "chunk": 1024, "head": "", "head_draws": 64, "head_steps": 8, "is_draws": "256", "pop_draws": "256",
         "hybrid_cells": "100", "hybrid_draws": 256}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}
EXPORT = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
ARM_GROUPS = (("is", "importance sampling", "tab:purple"), ("pop", "population-informed", "tab:green"),
              ("hybrid", "hybrid", "tab:brown"))


def run(local: bool = False, head: str = "") -> Run:
    """``head``: a local template head for ``local`` (the tests train a tiny one)."""
    n = 1 if local else N_STARS
    opts = {**LOCAL, "head": head} if local else OPTIONS
    stages = () if local else (Stage("head", "export-head", {"model_dir": HEAD_RUN, "step": HEAD_STEP,
                                                                  "sigma_rels": WIDTHS},
                                     resources=EXPORT),)
    stages += (Stage("grid", "grid-refine", opts, count=n, resources={} if local else GPU,
                     depends_on=() if local else ("head",)),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n, "terms_only": True},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 59: T1.15 (c)'s random arms (importance sampling, hybrid) on study 55's "
               "stars")


def arm_names(row) -> list[str]:
    """The random arms a summary row holds, in knob order within each group."""
    import re
    names = [k for k in row if re.fullmatch(r"(is|pop|hybrid)\d+|w[\d.]+", k)]
    return sorted(names, key=lambda k: (re.match(r"[a-z]+", k).group(), float(re.search(r"[\d.]+", k).group())))


def analyse(z, rows, z_ref, rows_ref, props, shares, f_bar, n_stars: float = 1e6, epsilon: float = 0.1):
    """Per arm (module docstring): calibration of δ/se, the random part at ``n_stars``, the shared part's bound from the
    −½ se² bias, the cost. δ uses the bias-corrected term log Î + ½ se²."""
    import numpy as np

    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import EXPONENTS, budget
    tol = budget(f_bar, n_stars, epsilon)
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    ref_index = [by_star[int(r["star"])] for r in rows]
    offsets = np.asarray(rows[0]["offsets"], float)
    strata = np.array([r["stratum"] for r in rows])
    ell = np.array([p["ell"] for p in props])
    tau = np.array([p["tau"] for p in props])
    w = np.asarray(shares, float) / np.sum(shares)
    out = {}
    for arm in arm_names(rows[0]):
        gx, gd, bx, bd, zs = (np.zeros(len(rows)) for _ in range(5))
        pulls = []
        for i, j in enumerate(ref_index):
            se = np.asarray(z[f"{i}/{arm}/se"], float)
            d = np.asarray(z[f"{i}/{arm}/terms"], float) + 0.5 * se**2 - np.asarray(z[f"{j}/reference/terms"], float)
            gx[i], gd[i] = me.centre_gradient(offsets, d - d.mean())
            bx[i], bd[i] = me.centre_gradient(offsets, 0.5 * se**2)           # the uncorrected bias's gradient
            pulls.append((d - d.mean()) / np.sqrt(se**2 + np.mean(se**2) / len(se)))
            zs[i] = np.max(se)
        grads, bias = me.exponent_gradients(gx, gd, ell, tau), me.exponent_gradients(bx, bd, ell, tau)
        res = {"seconds": me.stratum_mean([r[arm]["seconds"] for r in rows], strata, shares)[0],
               "ess": float(np.median([r[arm]["ess"] for r in rows])),
               "k_hat": float(np.median([r[arm]["k_hat"] for r in rows])),
               "k_hat_bad": int(sum(r[arm]["k_hat"] > 0.7 for r in rows)), "se_max": float(np.median(zs))}
        pull = np.concatenate(pulls)
        res["pull_sd"] = float(np.std(pull))
        res["pull_within_3"] = float(np.mean(np.abs(pull) < 3))
        for k in EXPONENTS:
            sd = float(np.sqrt(sum(w[s] * np.var(grads[k][strata == s], ddof=1) for s in range(len(shares))
                                   if np.sum(strata == s) > 1)))
            t = tol[k]["tolerance"]
            m_bias = abs(me.stratum_mean(bias[k], strata, shares)[0])
            res[k] = {"random_over_sigma": epsilon * sd / (t * np.sqrt(n_stars)),
                      "bias_bound_over_sigma": epsilon * m_bias / t, "tolerance": t}
        res["gpu_hours"] = res["seconds"] * n_stars / 3600.0
        res["worst_random_over_sigma"] = max(res[k]["random_over_sigma"] for k in EXPONENTS)
        res["worst_bias_bound_over_sigma"] = max(res[k]["bias_bound_over_sigma"] for k in EXPONENTS)
        out[arm] = res
    return out


def figures(summary_dir, write_numbers: bool = False, reference_dir=None, props=None, shares=None, f_bar=None):
    """bb01: every method's curve along its knob, the random part at 10⁶ stars against A100-hours for 10⁶ stars, study
    55's grid arms beside them (their shared part's bound); bb02: δ/se over the stars and densities, per arm."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    spec = importlib.util.spec_from_file_location("s55", Path(__file__).with_name("55_method_reference.py"))
    s55 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s55)
    reference_dir = Path(reference_dir or support.DATA / "runs" / REFERENCE_RUN / "summary")
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "grids.npz"))
    rows_ref = json.loads((reference_dir / "summary.json").read_text())
    z_ref = dict(np.load(reference_dir / "grids.npz"))
    if props is None:
        props, shares = s55.star_properties(rows)
    if f_bar is None:
        f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    res = analyse(z, rows, z_ref, rows_ref, props, shares, f_bar)
    grid = s55.analyse(z_ref, rows_ref, *s55.star_properties(rows_ref), f_bar)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 11}
    with style(), plt.rc_context(big):
        fig, a = plt.subplots(figsize=(7.5, 5.0))
        for prefix, label, colour in ARM_GROUPS:
            arms = [k for k in res if k.rstrip("0123456789") == prefix]
            if arms:
                a.plot([res[k]["gpu_hours"] for k in arms], [res[k]["worst_random_over_sigma"] for k in arms], "o-",
                       color=colour, ms=8, label=label)
        for arm, name in (("grid", "grid, defaults"), ("cap5k", "grid, 5000 cells"), ("settled", "grid, settled")):
            if arm in grid:
                a.scatter(grid[arm]["gpu_hours"], grid[arm]["worst_bound_over_sigma"], s=70, facecolors="white",
                          edgecolors="0.4", lw=1.5)
        a.scatter([], [], s=70, facecolors="white", edgecolors="0.4", lw=1.5, label="grid (shared part, bound)")
        a.axhline(0.1, color="k", lw=1.2)
        a.text(0.02, 0.1, "budget", transform=a.get_yaxis_transform(), va="bottom", fontsize=13)
        a.set(xscale="log", yscale="log", xlabel=r"A100-hours for $10^6$ stars",
              ylabel=r"Bias in an exponent, $|\\Delta b|/\\sigma_b$")
        for ax in (a.xaxis, a.yaxis):
            ax.set_major_formatter(plain)
            ax.set_minor_formatter(NullFormatter())
        a.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb01_method_pareto.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, a = plt.subplots(figsize=(7.5, 4.0))
        names = list(res)
        a.bar(range(len(names)), [res[k]["pull_sd"] for k in names], color="tab:purple")
        a.axhline(1.0, color="k", lw=1.2)
        a.set_xticks(range(len(names)), names, rotation=45, ha="right")
        a.set(ylabel=r"spread of $\\delta/\\mathrm{se}$", title="Are the stated errors honest? (1 = yes)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb02_method_calibration.pdf", bbox_inches="tight")
        plt.close(fig)
        widths = [k for k in res if k.startswith("w")]
        if widths:
            sig = [float(k[1:]) for k in widths]
            eff = [np.median([r[k]["ess"] for r in rows]) / OPTIONS["width_draws"] for k in widths]
            fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
            b1.plot(sig, eff, "o-", color="tab:purple", ms=8)
            b1.set(xlabel=r"Averaging width $\sigma_{\rm rel}$", ylabel="Median importance efficiency")
            b2.plot(sig, [res[k]["worst_random_over_sigma"] for k in widths], "o-", color="tab:purple", ms=8)
            b2.axhline(0.1, color="k", lw=1.2)
            b2.set(xlabel=r"Averaging width $\sigma_{\rm rel}$", ylabel=r"Random part, $|\Delta b|/\sigma_b$")
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bb03_head_width.pdf", bbox_inches="tight")
            plt.close(fig)
    numbers = {"marStars": str(len(rows))}
    for arm, r in res.items():
        word = (arm.replace("is", "Is").replace("pop", "Pop").replace("hybrid", "Hybrid").replace("w", "Width")
                .replace(".", ""))
        word = "".join(ch if not ch.isdigit() else "ABCDEFGHIJ"[int(ch)] for ch in word)
        numbers[f"mar{word}Hours"] = support.sci(r["gpu_hours"], 1)
        numbers[f"mar{word}Random"] = f"{r['worst_random_over_sigma']:.2g}"
        numbers[f"mar{word}Pull"] = f"{r['pull_sd']:.2f}"
        numbers[f"mar{word}Ess"] = f"{r['ess']:.0f}"
    if write_numbers:
        support.replace_numbers("mar", numbers)
    print(json.dumps({a: {k: v for k, v in r.items() if not isinstance(v, dict)} for a, r in res.items()}, indent=1))
    return res
