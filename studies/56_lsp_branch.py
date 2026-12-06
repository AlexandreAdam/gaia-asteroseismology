"""
Study 56: T1.13's model with its LSP on simulated stars: does it recover ν_max and Δν when an LSP is there, cost little
when there is none, and does its once-per-star shortcut hold (lab notebook A45; PLAN T1.13, T1.15 (b)). Built for a
two-branch mixture; since 2026-11-24 the model is one, the template plus an LSP, and the template-only fit is kept here
as the comparison.

The stars: study 55's population (the amortized stream's validation draws of seed 55 on DR4-like sampling, kept in T1's
domain), the first 3 of each of its five S/N strata (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3): 15 stars, the same light
curves as study 55's first stars, so that the no-LSP condition can be set against study 55's references. Each star
under four conditions, an LSP injected into its light curve (an SHO draw, quality 5, rms a multiple of the star's
oscillation rms; the same draw's shape for a star across conditions):

  none       no LSP: the model with its LSP must leave ν_max where the template alone has it, at little cost in
             precision (the price of the one-model design);
  weak       0.5 ×, 800 d: study 52's case where ignoring it costs 0.1 σ; the two amplitudes trade off;
  medium     2 ×, 400 d: the shortest period, nearest the oscillation's band;
  strong     8 ×, 1500 d: about one cycle in DR4's baseline, ignoring it biases ν_max by tens of σ (study 52).

Per star and condition (``grid-refine``, the evaluator at a 16 384-row batch, no reference run):
  template   the template alone (the comparison), the grid's defaults (≤ 2 × 10⁴ cells, ≤ 10 minutes);
  with LSP   the model: the LSP's parameters integrated at the template's best cell (``lsp_marginal``, 256 points: 128 from the prior, 128
             from a Gaussian at the mode), the separability checked at A's next five cells, then B's grid with the LSP
             at its posterior mean (same budget), its terms carrying log K.

  grid     60 tasks (15 stars × 4 conditions, index = condition × 15 + star), one A100 80 GB, 1 CPU, 32 GB, 1 h
           (≈ 25 minutes expected); star_<i>.npz (a few MB each).
  summary  one task (``grid-summary``, cells kept): grids.npz (tens of MB) and summary.json (fetched).

What it decides: whether the model's ν_max and Δν are unbiased (posterior mean against the truth, in posterior σ) where
the template alone's are not; what the model costs in precision against the template alone without an LSP (study 52
predicted 1.08–1.47 × with one); the LSP's evidence over none, a diagnostic only (the fraction is fitted in the
population); whether the shortcut holds (separability error ≪ 1
nat, the quadrature's effective sample size); and the recovered LSP amplitude and period against the injected. Figures
av03 (how far each star's ν_max lands from the truth with the LSP ignored and modelled, by injected LSP), av04 (the
error bar's change for stars without an LSP; the recovered LSP amplitude against the injected); numbers
``lsb…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/56_lsp_branch.py --machine <profile>
    gaia-seismo-jobs submit lsp-branch-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

NAME = "lsp-branch-v0"
STRATA = "0,0.1,0.3,1,3,1e9"
PER_STRATUM = 3
N_STARS = 5 * PER_STRATUM
CONDITIONS = {"none": "none", "weak": "0.5,800,5", "medium": "2,400,5", "strong": "8,1500,5"}
STARS = ",".join(str(k * 12 + j) for k in range(5) for j in range(PER_STRATUM))   # study 55's numbering (12 a stratum)
OPTIONS = {"prior": "t1-v1", "strata": STRATA, "per_stratum": 12, "stars": STARS, "n_draw": 6000, "seed": 55, "arms": "grid",
           "max_cells": 20_000, "grid_minutes": 10.0, "no_reference": True, "chunk": 16384, "lsp_branch": True,
           "inject_lsp": "/".join(CONDITIONS.values()), "lsp_points": 256}
LOCAL = {"prior": "t1-v1", "strata": STRATA, "per_stratum": 1, "stars": "4", "n_draw": 600, "seed": 55, "arms": "grid", "n_q": 1,
         "n_s": 2, "refits": 0, "max_cells": 600, "no_reference": True, "offsets_x": "0", "offsets_d": "0",
         "chunk": 1024, "lsp_branch": True, "inject_lsp": "none/8,1500,5", "lsp_points": 32}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False) -> Run:
    n = 2 if local else N_STARS * len(CONDITIONS)
    stages = (Stage("grid", "grid-refine", LOCAL if local else OPTIONS, count=n, resources={} if local else GPU),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 56: T1.13's LSP branch on simulated stars, with and without an LSP")


def moments(z, i, branch):
    """The posterior mean and standard deviation of log₁₀ ν_c and log₁₀ Δν over a grid's cells (each cell's mass at
    its centre, plus its own width's variance)."""
    import numpy as np
    g = {k: np.asarray(z[f"{i}/{branch}/{k}"], float) for k in ("x_lo", "x_hi", "u_lo", "u_hi", "log_mass")}
    w = np.exp(g["log_mass"] - np.logaddexp.reduce(g["log_mass"]))
    x, u = (g["x_lo"] + g["x_hi"]) / 2, (g["u_lo"] + g["u_hi"]) / 2
    wx, wu = g["x_hi"] - g["x_lo"], g["u_hi"] - g["u_lo"]
    out = {}
    for name, v, var in (("x", x, wx**2 / 12), ("d", x - u, (wx**2 + wu**2) / 12)):
        m = float(np.sum(w * v))
        out[name] = (m, float(np.sqrt(np.sum(w * ((v - m) ** 2 + var)))))
    return out


def table(z, rows):
    """One record per star and condition: both branches' biases in posterior σ, B's σ against A's, the evidence ratio,
    the shortcut's checks, the recovered LSP."""
    import numpy as np

    from gaia_asteroseismology.stars.solar_like import large_separation
    names = list(CONDITIONS)
    out = []
    for i, r in enumerate(rows):
        th = r["theta"]
        truth = {"x": float(np.log10(th[1])), "d": float(np.log10(th[4] * large_separation(th[1])))}
        rec = {"condition": names[r.get("condition", 0)], "stratum": r["stratum"], "snr": r["snr"],
               "star": r["star"]}
        for b, key in (("A", "grid"), ("B", "lsp")):
            mo = moments(z, i, key)
            for q in ("x", "d"):
                rec[f"bias_{q}_{b}"] = (mo[q][0] - truth[q]) / mo[q][1]
                rec[f"sd_{q}_{b}"] = mo[q][1]
        lsp = r["lsp"]
        rec.update({"log_ratio": lsp["log_evidence_ratio"], "separability": lsp["separability_error"],
                    "ess": lsp["ess"], "sigma_l": lsp["phi_bar"][0], "period_l": 1 / lsp["phi_bar"][1],
                    "seconds": r["grid"]["seconds"] + r["lsp"]["seconds"] + lsp["marginal_seconds"]})
        inj = r.get("injected_lsp")
        rec["sigma_inj"] = inj["sigma"] if inj else 0.0
        rec["period_inj"] = inj["period"] if inj else np.nan
        out.append(rec)
    return out


def figures(summary_dir, write_numbers: bool = False):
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
    t = table(z, rows)
    col = lambda k, c=None: np.array([r[k] for r in t if c is None or r["condition"] == c], float)  # noqa: E731
    names = list(CONDITIONS)
    colours = dict(zip(names, ("0.4", "tab:blue", "tab:orange", "tab:red"), strict=True))
    titles = {"none": "no LSP", "weak": "small LSP", "medium": "medium LSP", "strong": "large LSP"}
    with style():
        # the injection test: each star fitted with the LSP ignored and modelled; how far ν_max lands from the truth
        fig, axes = plt.subplots(1, 4, figsize=(9.0, 3.6), sharey=True)
        for ax, c in zip(axes, names, strict=True):
            a, b = np.abs(col("bias_x_A", c)), np.abs(col("bias_x_B", c))
            for ya, yb in zip(a, b, strict=True):
                fixed = ya > 3 and yb < 2
                ax.plot([0, 1], [ya, yb], color="tab:blue" if fixed else "0.6", lw=1.2, marker="o", ms=5,
                        zorder=3 if fixed else 2)
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
            ax.set(xlim=(-0.4, 1.4), xticks=[0, 1], xticklabels=["ignored", "modelled"], title=titles[c],
                   yscale="log", ylim=(0.05, 200))
        axes[0].set_ylabel(r"$\nu_{\max}$ off by (error bars)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "av03_lsp_branch_bias.pdf", bbox_inches="tight")
        plt.close(fig)

        # left: what modelling the LSP costs a star without one; right: is the LSP found
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
        axes[0].scatter(col("snr", "none"), col("sd_x_B", "none") / col("sd_x_A", "none"), s=40, color="0.3")
        axes[0].axhline(1.0, color="k", lw=0.8)
        axes[0].set(xscale="log", ylim=(0.5, 1.5), xlabel="S/N", ylabel="error bar: modelled / ignored",
                    title="stars without an LSP")
        for c in names[1:]:
            axes[1].scatter(col("sigma_inj", c), col("sigma_l", c), s=40, color=colours[c], label=titles[c])
        lim = [1e-4, 2]
        axes[1].plot(lim, lim, color="k", lw=0.8)
        axes[1].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="injected LSP amplitude",
                    ylabel="recovered LSP amplitude", title="stars with an LSP")
        axes[1].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "av04_lsp_branch_checks.pdf", bbox_inches="tight")
        plt.close(fig)

    med = lambda v: float(np.median(np.abs(v))) if v.size else float("nan")  # noqa: E731
    none = col("log_ratio", "none")
    numbers = {"lsbStars": str(len({r["star"] for r in t})),
               "lsbNoneWrong": str(int(np.sum(none > 0))), "lsbNoneMedianRatio": f"{np.median(none):.1f}",
               "lsbStrongBiasA": f"{med(col('bias_x_A', 'strong')):.1f}",
               "lsbStrongBiasB": f"{med(col('bias_x_B', 'strong')):.2f}",
               "lsbNoneBiasB": f"{med(col('bias_x_B', 'none')):.2f}",
               "lsbSdRatioNone": f"{np.median(col('sd_x_B', 'none') / col('sd_x_A', 'none')):.2f}",
               "lsbSepMax": f"{np.nanmax(col('separability')):.1f}", "lsbEssMin": f"{np.min(col('ess')):.0f}",
               "lsbSepOver": str(int(np.sum(col("separability") > 0.1))),
               "lsbSepNan": str(int(np.sum(~np.isfinite(col("separability"))))), "lsbRuns": str(len(t)),
               "lsbStrongFixed": str(int(np.sum((np.abs(col("bias_x_A", "strong")) > 3)
                                                & (np.abs(col("bias_x_B", "strong")) < 2)))),
               "lsbStrongBiased": str(int(np.sum(np.abs(col("bias_x_A", "strong")) > 3))),
               "lsbStrongMissed": str(int(np.sum((col("sigma_l", "strong") < 0.2 * col("sigma_inj", "strong"))
                                                 & (np.abs(col("bias_x_A", "strong")) > 3)))),
               "lsbMinutes": f"{np.median(col('seconds')) / 60:.0f}",
               "lsbMarginalSeconds": f"{np.median([r['lsp']['marginal_seconds'] for r in rows]):.0f}",
               "lsbTimeCapped": str(sum(bool(r["grid"]["time"]) for r in rows))}
    for c in ("weak", "medium", "strong"):
        numbers[f"lsb{c.capitalize()}Right"] = str(int(np.sum(col("log_ratio", c) > 0)))
    if write_numbers:
        support.replace_numbers("lsb", numbers)
    print(json.dumps(numbers, indent=1))
    return t
