"""
Study 26: the model or the prior? E3's hierarchical model beat the periodogram on the same 10⁴ stars (A20); it had both
a correct model and the true population prior. Here the prior is swapped, the model kept (M10.2; lab notebook A20).

On the cluster, reading E3's run (``e3-mixture-10k``, still on ceph): no likelihood is recomputed. Each star's
solar-like likelihood grid holds the likelihood and the prior mass of every cell, and a posterior under another νmax
prior is the same likelihood with other masses (``validation.prior_ablation``):

  reweight  one array of 100 tasks (``prior-ablation``), one per E3 shard: for each true solar-like star, the
            posterior median and 16–84 % interval of νmax and Δν, and the PIT of νmax, under three νmax priors: the
            population prior E3 used (given the star's L and T_eff), flat in log νmax over the grid (about ±1.6 dex
            around the predicted νmax: the model alone), and a log-normal of 0.3 dex centred where the population
            prior is. Reads one shard's likelihood file (~110 MB) and E3's truth; writes one small JSON.
  summary   gathers them into ablation.npz (``prior-ablation-summary``): what is fetched.

Figures z01 (at a glance: estimated against true νmax for the periodogram, GP + broad prior and GP + the
correct prior, and their PP plots) and z02 (νmax right, and the median
log error, against signal-to-noise; PP plots of νmax), the table ``notes/tables/prior_ablation.tex`` and the numbers
``pab…``. The periodogram's column comes from study 21's cache (``data/naive_comparison.pkl``), if present.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/26_prior_ablation.py --machine <profile>
    gaia-seismo-jobs submit e3-prior-ablation --context --resources
    gaia-seismo-jobs fetch e3-prior-ablation
    gaia-seismo-jobs figures studies/26_prior_ablation.py

``run(local=True)`` reads a local E3 run (``studies/e3_mixture_10k.py``'s local graph, two shards) beside it, for tests.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e3-prior-ablation"
SOURCE_RUN, N_SHARDS, WIDTH = "e3-mixture-10k", 100, 0.3
# One shard's likelihood file is ~110 MB, read once; the reweighting is a few array operations a star (seconds).
REWEIGHT = {"cpus_per_task": 1, "mem": "4G", "time": "00:20:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
RECOVERED_DEX = 0.05                                   # as study 21
SNR_EDGES = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, np.inf])
GROUPS = (("all", 0.0, np.inf), ("below 0.5", 0.0, 0.5), ("0.5 to 2", 0.5, 2.0), ("above 2", 2.0, np.inf))
COLUMNS = (("population", "GP + correct prior"), ("lognormal", "GP + 0.3 dex prior"), ("broad", "GP + broad prior"),
           ("naive", "periodogram"))


def run(local: bool = False) -> Run:
    n = 2 if local else N_SHARDS
    rw, summ = ({}, {}) if local else (REWEIGHT, SUMMARY)
    return Run(NAME, (
        Stage("reweight", "prior-ablation", {"source_run": SOURCE_RUN, "shards_stage": "shards", "set_stage": "set",
                                             "width": WIDTH}, count=n, resources=rw),
        Stage("summary", "prior-ablation-summary", {"ablation_stage": "reweight", "n_shards": n}, resources=summ,
              depends_on=("reweight",)),
    ), description="Study 26: E3's per-star posteriors under three νmax priors, from its stored likelihoods")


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


def load(summary_dir, support=None) -> dict:
    """The ablation arrays, the signal-to-noise per transit, and the periodogram's νmax where study 21's cache has it."""
    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    from gaia_asteroseismology.simulation.star_data import relative_error
    with np.load(Path(summary_dir) / "ablation.npz") as f:
        d = {k: f[k] for k in f.files}
    d["snr"] = d["amplitude"] / np.array([float(relative_error(per_transit_error(g))) for g in d["G"]])
    d["naive_numax"] = np.full(d["source_id"].size, np.nan)
    d["naive_u_numax"] = np.full(d["source_id"].size, np.nan)
    cache = None if support is None else support.DATA / "naive_comparison.pkl"
    if cache is not None and cache.exists():
        naive = pickle.loads(cache.read_bytes())
        pos = {int(s): i for i, s in enumerate(naive["source_id"])}
        d["naive_numax"] = np.array([naive["frequency"][pos[int(s)]] if int(s) in pos else np.nan
                                     for s in d["source_id"]])
        idx = [pos.get(int(s)) for s in d["source_id"]]
        dchi2 = np.array([naive["dchi2"][i] if i is not None else np.nan for i in idx])
        T = np.array([naive["T"][i] if i is not None else np.nan for i in idx])
        sigma = np.sqrt(6) / (np.pi * T * np.sqrt(2 * np.maximum(dchi2, 1e-12)))     # study 21's formal error
        d["naive_u_numax"] = norm.cdf((d["true_numax"] - d["naive_numax"]) / sigma)
    for prior, _ in COLUMNS[:3]:
        d[f"{prior}_numax_median"] = d[f"{prior}_numax"][:, 0]
    d["naive_numax_median"] = d["naive_numax"]
    return d


def log_error(d, column):
    return np.log10(d[f"{column}_numax_median"] / d["true_numax"])


def summarize(d) -> dict:
    """Per column and S/N group: νmax right, the median log error and its 16–84 % range, misses at ±Δν."""
    out = {}
    for column, _ in COLUMNS:
        e = log_error(d, column)
        if not np.isfinite(e).any():
            continue
        side = np.abs(np.abs((d[f"{column}_numax_median"] - d["true_numax"]) / d["true_dnu"]) - 1) < 0.15
        for name, lo, hi in GROUPS:
            sel = (d["snr"] >= lo) & (d["snr"] < hi) & np.isfinite(e)
            if not sel.any():
                continue
            q = np.percentile(e[sel], [16, 50, 84])
            out[column, name] = {"n": int(sel.sum()), "right": float(np.mean(np.abs(e[sel]) < RECOVERED_DEX)),
                                 "bias": q[1], "lo": q[0], "hi": q[2], "side": float(np.mean(side[sel]))}
    return out


BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 21, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 16}
COMPARE = (("naive", "Periodogram"), ("broad", "GP + broad prior"), ("population", "GP + correct prior"))


def figure_truth(d, s, support):
    """At a glance: estimated against true νmax for the periodogram, the GP with a broad prior and the GP with the
    correct (population) prior, side by side, and their PP plots."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    to_uhz = per_day_to_microhertz(1.0)
    cols = [c for c in COMPARE if (c[0], "all") in s]
    colors = {"naive": support.COLORS[3], "broad": support.COLORS[2], "population": support.COLORS[0]}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(cols) + 1, figsize=(6.2 * (len(cols) + 1), 6.4))
        t = d["true_numax"] * to_uhz
        lim = np.array([t.min() / 2, t.max() * 2])
        for k, (ax, (column, label)) in enumerate(zip(axes, cols, strict=False)):
            e = d[f"{column}_numax_median"] * to_uhz
            ax.scatter(t, np.clip(e, *lim), s=3, alpha=0.35, color=colors[column], rasterized=True)
            ax.plot(lim, lim, color="k", lw=1.2)
            for f in (10**RECOVERED_DEX, 10**-RECOVERED_DEX):
                ax.plot(lim, lim * f, color="k", lw=0.8, ls="--")
            ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=label)
            ax.text(0.04, 0.95, rf"{100 * s[column, 'all']['right']:.0f}\% within {RECOVERED_DEX} dex",
                    transform=ax.transAxes, va="top")
            ax.set_xlabel(r"true $\nu_{\max}$ [$\mu$Hz]")
            if k == 0:
                ax.set_ylabel(r"estimated $\nu_{\max}$ [$\mu$Hz]")
        ax = axes[-1]
        grid = np.linspace(0, 1, 201)
        for column, label in cols:
            u = d[f"{column}_u_numax"]
            u = np.sort(u[np.isfinite(u)])
            ax.plot(grid, np.searchsorted(u, grid, side="right") / max(u.size, 1), color=colors[column], lw=3,
                    label=label)
        ax.plot([0, 1], [0, 1], color="k", lw=1.2, ls="--", label="calibrated")
        ax.set(xlim=(0, 1), ylim=(0, 1), title=r"PP plot of $\nu_{\max}$", xlabel="posterior quantile level",
               ylabel="fraction of stars with the truth below it")
        ax.set_aspect("equal")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "z01_prior_ablation_truth.pdf")
        plt.close(fig)


def figure_snr(d, s, support):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    mid = np.sqrt(SNR_EDGES[1:-1] * SNR_EDGES[2:])
    mid = np.concatenate([[SNR_EDGES[1] / 2], mid])[: len(SNR_EDGES) - 1]
    styles = {"population": (support.COLORS[0], "-"), "lognormal": (support.COLORS[4], "-"),
              "broad": (support.COLORS[2], "-"), "naive": (support.COLORS[3], "--")}
    k = np.digitize(d["snr"], SNR_EDGES) - 1
    least = min(20, max(1, d["snr"].size // 50))          # stars a bin needs (20 on E3's set; 1 on a toy one)
    for column, label in COLUMNS:
        if (column, "all") not in s:
            continue
        e = log_error(d, column)
        right = [np.mean(np.abs(e[k == i]) < RECOVERED_DEX) if np.sum(k == i) >= least else np.nan
                 for i in range(len(SNR_EDGES) - 1)]
        bias = [np.median(e[k == i]) if np.sum(k == i) >= least else np.nan for i in range(len(SNR_EDGES) - 1)]
        color, ls = styles[column]
        axes[0].plot(mid, right, color=color, ls=ls, lw=2.5, marker="o", label=label)
        axes[1].plot(mid, bias, color=color, ls=ls, lw=2.5, marker="o", label=label)
    for prior, _ in COLUMNS[:3]:
        u = np.sort(d[f"{prior}_u_numax"])
        axes[2].plot(u, np.linspace(0, 1, u.size), color=styles[prior][0], lw=2.5)
    axes[2].plot([0, 1], [0, 1], color="k", lw=1)
    axes[0].set(xscale="log", ylim=(0, 1.02), xlabel="signal-to-noise per transit",
                ylabel=rf"$\nu_{{\max}}$ within {RECOVERED_DEX} dex", title="(a) right")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set(xscale="log", xlabel="signal-to-noise per transit", ylabel="median log error [dex]",
                title="(b) bias")
    axes[2].set(xlabel=r"PIT of $\nu_{\max}$", ylabel="cumulative fraction", title="(c) calibration")
    fig.tight_layout()
    fig.savefig(support.FIGURES / "z02_prior_ablation_snr.pdf")
    plt.close(fig)


def table(s, support):
    lines = [r"\begin{tabular}{l l r r r r}", r"\toprule",
             r"S/N per transit & method & stars & right & median error [dex] & at $\pm\Delta\nu$ \\", r"\midrule"]
    for name, _, _ in GROUPS:
        for column, label in COLUMNS:
            r = s.get((column, name))
            if r is None:
                continue
            lines.append(rf"{name} & {label} & {r['n']} & {100 * r['right']:.0f}\% & "
                         rf"${r['bias']:+.2f}$ [${r['lo']:+.2f}$, ${r['hi']:+.2f}$] & {100 * r['side']:.0f}\% \\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (support.TABLES / "prior_ablation.tex").write_text("\n".join(lines) + "\n")


def numbers(d, s, support) -> dict:
    tag = {"population": "Population", "lognormal": "Lognormal", "broad": "Broad", "naive": "Naive"}
    grp = {"all": "", "below 0.5": "Low", "0.5 to 2": "Mid", "above 2": "High"}
    num = {"pabStars": str(d["source_id"].size),
           "pabGridDex": f"{np.median(np.diff(d['log10_numax_range'], axis=1)) / 2:.1f}"}
    if ("naive", "all") in s:
        num["pabGainModel"] = f"{100 * (s['broad', 'all']['right'] - s['naive', 'all']['right']):.0f}"
        num["pabGainPrior"] = f"{100 * (s['population', 'all']['right'] - s['broad', 'all']['right']):.0f}"
    for (column, name), r in s.items():
        num[f"pabRight{tag[column]}{grp[name]}"] = f"{100 * r['right']:.0f}"
        num[f"pabBias{tag[column]}{grp[name]}"] = f"{r['bias']:+.2f}"
        num[f"pabSide{tag[column]}{grp[name]}"] = f"{100 * r['side']:.0f}"
    return num


def figures(summary_dir, write_numbers: bool = True):
    support = study_support()
    d = load(summary_dir, support)
    s = summarize(d)
    for (column, name), r in s.items():
        print(f"{column:11s} {name:10s} n={r['n']:5d} right {100 * r['right']:3.0f}%  median {r['bias']:+.3f} dex "
              f"[{r['lo']:+.2f}, {r['hi']:+.2f}]  at ±Δν {100 * r['side']:.0f}%")
    if support is None:
        return d
    support.apply_style()
    figure_truth(d, s, support)
    figure_snr(d, s, support)
    table(s, support)
    if write_numbers:
        support.replace_numbers("pab", numbers(d, s, support))
    return d
