"""
Study 28: how well do the stars calibrate the instrument's drift, and what does our signal model add? (M10; lab notebook
A27, "Study 28".)

Gaia calibrates its photometry on quiet stars. Our stars vary; read through their signal model, they still carry
information on a drift shared by all stars. Each star's Fisher information on the amplitude of a G-band drift of period
P, F(P) = bᵀ (C + XΛXᵀ)⁻¹ b with b a cosine or sine at its rows (``star_inference.drift_information``), is compared
with that of a quiet twin (the same rows, errors and nuisance columns, no signal): the ratio R(P) is how many quiet stars
the star is worth for the drift. Each star's band ratios are drawn about a black-body law in T_eff with a 15 %
log-normal scatter (``stars.band_ratios``). Four readings of each star (``validation.drift_calibration``): ``model``
(its true covariance, its own ratios known or fitted), ``law`` (the estimator built on the law's ratios while the star
has its own: the misspecified model's information), ``white`` (its signal as white noise of the same variance: a
calibration that ignores variability), ``g_only`` (the model on its G rows alone: what BP and RP add).

On the cluster's CPU nodes, one CPU a task (the solvers run eagerly, about 2 s a star on the laptop):

  template     10 tasks × 200 stars over the nested template's training prior (``drift-information --kind
               template``): R by drift period and by the signal's frequency ν_c and amplitude
  population   20 tasks × 200 stars of the self-challenge's population (classes, νmax and amplitudes from the scaling
               relations), the realistic case
  summary      the 30 files concatenated into ``drift_information.npz`` (``drift-information-summary``): what is
               fetched (a few MB)

Each task builds the same epoch library (2000 positions, seed 28) in memory and draws its stars from its own stream; it
writes one ``drift_<i>.npz`` (about 100 kB). On ceph: 30 small files and the summary.

Figures i01 (R against the drift's period, by ν_c, modelled against as noise) and i02 (the population: R by νmax at two
drift periods, with the law's ratios too), and the numbers ``dcal…``.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/28_drift_information.py --machine <profile>
    gaia-seismo-jobs submit drift-information-v0 --context --resources
    gaia-seismo-jobs fetch drift-information-v0
    gaia-seismo-jobs figures studies/28_drift_information.py

``run(local=True)``: 2 + 2 tasks of 3 stars from a 200-position library, for tests on the laptop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "drift-information-v0"
COUNTS = {"template": 10, "population": 20}
N_STARS, N_POSITIONS, SEED, RATIO_SCATTER = 200, 2000, 28, 0.15
# About 2 s a star on the laptop, up to twice that on a cluster core: 200 stars in ~15 min, JAX's import included.
CPU = {"cpus_per_task": 1, "mem": "4G", "time": "01:00:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "2G", "time": "00:10:00"}
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 15}


def run(local: bool = False) -> Run:
    counts = {k: 2 for k in COUNTS} if local else COUNTS
    size = {"n_stars": 3, "n_positions": 200} if local else {"n_stars": N_STARS, "n_positions": N_POSITIONS}
    stages = [Stage(kind, "drift-information", {"kind": kind, "seed": SEED, "ratio_scatter": RATIO_SCATTER, "prior": "t1-v1", **size},
                    count=n, resources={} if local else CPU) for kind, n in counts.items()]
    stages.append(Stage("summary", "drift-information-summary",
                        {"stages": ",".join(counts), "counts": ",".join(str(n) for n in counts.values())},
                        resources={} if local else SUMMARY, depends_on=tuple(counts)))
    return Run(NAME, tuple(stages), description="Study 28: each star's information on the drift against a quiet twin")


def load(summary_dir) -> tuple[dict, dict, np.ndarray]:
    with np.load(Path(summary_dir) / "drift_information.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    sets = [{k.split("/", 1)[1]: v for k, v in data.items() if k.startswith(f"{name}/")} for name in COUNTS]
    return sets[0], sets[1], data["periods"]


def study_support():
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    except ImportError as err:
        print(f"(no figures or numbers: {err}; install the studies extra)")
        return None
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


NU_BINS = (("$\\nu_c < 0.01$ d$^{-1}$ ($P > 100$ d)", 0.0, 0.01), ("0.01–0.1", 0.01, 0.1), ("0.1–0.5", 0.1, 0.5))


def figure_periods(template, periods, support):
    import matplotlib.pyplot as plt
    colors = (support.COLORS[3], support.COLORS[2], support.COLORS[0])
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(10, 7))
        for (label, lo, hi), color in zip(NU_BINS, colors, strict=True):
            sel = (template["nu"] >= lo) & (template["nu"] < hi)
            ax.plot(periods, np.median(template["R_model"][sel], 0), color=color, lw=3, marker="o", label=label)
            ax.plot(periods, np.median(template["R_white"][sel], 0), color=color, lw=2, ls="--")
        ax.set(xscale="log", yscale="log", ylim=(1e-3, 1.5), xlabel="drift period [d]",
               ylabel="worth in quiet stars")
        ax.legend(frameon=False, title="signal (solid: modelled; dashed: as noise)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "i01_drift_information_periods.pdf")
        plt.close(fig)


def figure_population(population, periods, support):
    import matplotlib.pyplot as plt
    giants = np.isfinite(population["nu"]) & (population["nu"] > 0)
    nu = population["nu"][giants]
    edges = np.logspace(np.log10(nu.min()), np.log10(nu.max()), 9)
    mid = np.sqrt(edges[1:] * edges[:-1])
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
        for ax, period in zip(axes, (20.0, 200.0), strict=True):
            j = int(np.argmin(np.abs(periods - period)))
            for key, label, color, ls in (("R_model", "modelled", support.COLORS[0], "-"),
                                          ("R_law", "modelled, ratios from the law", support.COLORS[1], ":"),
                                          ("R_white", "as noise", support.COLORS[3], "--")):
                r = population[key][giants, j]
                med = [np.median(r[(nu >= a) & (nu < b)]) if np.any((nu >= a) & (nu < b)) else np.nan
                       for a, b in zip(edges[:-1], edges[1:], strict=True)]
                ax.plot(mid, med, color=color, lw=3, ls=ls, marker="o", label=label)
            ax.set(xscale="log", yscale="log", ylim=(1e-3, 1.5), title=f"drift period {period:g} d",
                   xlabel=r"$\nu_{\max}$ [d$^{-1}$]")
        axes[0].set_ylabel("worth in quiet stars")
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "i02_drift_information_population.pdf")
        plt.close(fig)


def numbers(template, population, periods) -> dict:
    j100 = int(np.argmin(np.abs(periods - 100.0)))
    giants = np.isfinite(population["nu"]) & (population["nu"] > 0)
    model, white = population["R_model"][giants, j100], population["R_white"][giants, j100]
    law = population["R_law"][giants, j100]
    multi, single = template["R_model"][:, j100], template["R_g_only"][:, j100]
    num = {"dcalStars": str(len(template["nu"]) + len(population["nu"])),
           "dcalGiants": str(int(giants.sum())),
           "dcalModelMedian": f"{np.median(model):.2f}", "dcalWhiteMedian": f"{np.median(white):.2f}",
           "dcalModelHalf": f"{100 * np.mean(model > 0.5):.0f}", "dcalWhiteHalf": f"{100 * np.mean(white > 0.5):.0f}",
           "dcalModelSum": f"{np.sum(model) / giants.sum():.2f}", "dcalWhiteSum": f"{np.sum(white) / giants.sum():.2f}",
           "dcalLawMedian": f"{np.median(law):.2f}", "dcalLawSum": f"{np.sum(law) / giants.sum():.2f}",
           "dcalLawHalf": f"{100 * np.mean(law > 0.5):.0f}",
           "dcalTemplateLawMedian": f"{np.median(template['R_law'][:, j100]):.2f}",
           "dcalRatioScatter": f"{100 * RATIO_SCATTER:.0f}",
           "dcalMultiMedian": f"{np.median(multi):.2f}", "dcalSingleMedian": f"{np.median(single):.2f}"}
    return num


def figures(summary_dir, write_numbers: bool = True):
    template, population, periods = load(summary_dir)
    j = [int(np.argmin(np.abs(periods - p))) for p in (20.0, 100.0, 500.0)]
    for c in sorted(set(population["variability_class"])):
        sel = population["variability_class"] == c
        print(f"{c:12s} {sel.sum():5d}  median R at 20/100/500 d: modelled",
              np.round(np.median(population["R_model"][sel][:, j], 0), 3), " law",
              np.round(np.median(population["R_law"][sel][:, j], 0), 3), " as noise",
              np.round(np.median(population["R_white"][sel][:, j], 0), 3))
    support = study_support()
    num = numbers(template, population, periods)
    if support is not None:
        support.apply_style()
        figure_periods(template, periods, support)
        figure_population(population, periods, support)
    for k, v in num.items():
        print(f"{k:22s} {v}")
    if write_numbers and support is not None:
        support.replace_numbers("dcal", num)
    return template, population
