"""
Study 29: does a smooth training prior serve the score head better than a box at the edges? (M10.4; lab notebook A28,
"Study 29".)

The amplitude, frequency and coherence have box priors in the head's coordinates (log-uniform θ, φ ∈ [−1, 1]); faint
stars' posteriors are that box, and a diffusion on ℝᵈ can only approximate its walls. A change of variables that pushes
the walls to infinity (probit, a mirror map) would bend log-Gaussian populations and make the guidance term harder; the
alternative keeps the coordinates and smooths the prior: a super-Gaussian exp(−|φ|^p), flat core, smooth shoulders. On
the cluster's GPUs, the chosen head (score network, cosine SDE, σ(ε) = 10⁻⁵, width 512, first order, the default training
configuration) on the family of ``amortized.prior_shapes`` (a Gaussian likelihood times the prior in one coordinate,
from narrow to the prior itself, centres up to 3 widths past the wall):

  runs      one array of 6 tasks (``prior-shape-run``): the prior "box", "soft8" (p = 8), "soft4" (p = 4) × seeds 0, 1;
            2 × 10⁵ steps, evaluated at 3 × 10⁴, 10⁵ and 2 × 10⁵ steps at 30 conditions (6 likelihood widths s₀ from
            10⁻² to 3 × 5 centres: at the wall, inside, 2 s₀ past it): the density error, the importance efficiency and
            k̂, and for the box the share of samples past its walls, by Heun at 32 steps and RK4 at 128. No weights
            kept: run_<i>.npz only (a few MB in all on ceph).
  summary   gathers the 6 run files into scaling.npz and grid.json (``scaling-summary``): what is fetched.

Figures a01 (efficiency and density error against s₀, at the wall, one line per prior) and a02 (the box's mass past its
walls, and k̂, against s₀), and the numbers ``psh…``.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/29_prior_shape.py --machine <profile>
    gaia-seismo-jobs submit prior-shape-v0 --context --resources
    gaia-seismo-jobs fetch prior-shape-v0
    gaia-seismo-jobs figures studies/29_prior_shape.py

``run(local=True)``: the six toy runs (``--quick``) and the summary, for tests on the laptop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "prior-shape-v0"
N_RUNS = 6
STEPS, CHECKPOINTS = 200_000, "30000,100000,200000"
# Training ~2.7 ms a step (study 27): ~9 min; three evaluations with RK4 at 128 steps. 1 h is the cap. One CPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
LABELS = {"box": "box", "soft8": r"$e^{-|\phi|^8}$", "soft4": r"$e^{-|\phi|^4}$"}
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 15}


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    options = {"quick": True} if local else {"steps": STEPS, "checkpoints": CHECKPOINTS}
    return Run(NAME, (
        Stage("runs", "prior-shape-run", options, count=N_RUNS, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": N_RUNS}, resources=summ,
              depends_on=("runs",)),
    ), description="Study 29: the training prior's shape at its edges, box against super-Gaussian shoulders")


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


def load(summary_dir) -> list[dict]:
    """One row per run: its shape, seed and last checkpoint's metrics over the conditions."""
    grid = json.loads((Path(summary_dir) / "grid.json").read_text())["runs"]
    with np.load(Path(summary_dir) / "scaling.npz") as f:
        data = {k: f[k] for k in f.files}
    rows = []
    for g in grid:
        i = g["index"]
        last = int(data[f"{i}/checkpoints"][-1])
        prefix = f"{i}/{last}/"
        rows.append({**g, **{k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}})
    return rows


def solver_tag(row, method):
    return next(k.split("_")[-1] for k in row if k.startswith("efficiency_") and method in k)


def at(row, metric, centre):
    """The metric at one centre (``prior_shapes.TEST_M0`` index), over s₀."""
    m0 = row["m0"]
    s0 = row["s0"]
    n_m = len(m0) // len(np.unique(s0))
    return row[metric].reshape(-1, n_m)[:, centre], np.unique(s0)


def summarize(rows) -> dict:
    """Per shape: the median over seeds and conditions of each measure, RK4 at 128, at the wall and overall."""
    out = {}
    for shape in LABELS:
        group = [r for r in rows if r["shape"] == shape]
        if not group:
            continue
        tag = solver_tag(group[0], "rk4")
        out[shape] = {name: float(np.median([np.median(r[f"{name}_{tag}"]) for r in group]))
                      for name in ("efficiency", "density_error", "k_hat", "outside")}
        out[shape]["efficiency_wall"] = float(np.median([np.median(at(r, f"efficiency_{tag}", 0)[0]) for r in group]))
        out[shape]["efficiency_faint"] = float(np.median([at(r, f"efficiency_{tag}", 3)[0][-1] for r in group]))
        # the worst condition over seeds: the medians hide a failure confined to narrow posteriors at the wall
        out[shape]["efficiency_min"] = float(min(np.min(r[f"efficiency_{tag}"]) for r in group))
        out[shape]["k_hat_max"] = float(max(np.max(r[f"k_hat_{tag}"]) for r in group))
        out[shape]["density_error_max"] = float(max(np.max(r[f"density_error_{tag}"]) for r in group))
        out[shape]["outside_max"] = float(max(np.max(r[f"outside_{tag}"]) for r in group))
    return out


def figure_efficiency(rows, support):
    import matplotlib.pyplot as plt
    colors = {"box": support.COLORS[3], "soft8": support.COLORS[0], "soft4": support.COLORS[1]}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for r in rows:
            tag = solver_tag(r, "rk4")
            ls = "-" if r["seed"] == 0 else "--"
            label = LABELS[r["shape"]] if r["seed"] == 0 else None
            eff, s0 = at(r, f"efficiency_{tag}", 0)
            axes[0].plot(s0, eff, color=colors[r["shape"]], lw=3, ls=ls, marker="o", label=label)
            err, _ = at(r, f"density_error_{tag}", 0)
            axes[1].plot(s0, err, color=colors[r["shape"]], lw=3, ls=ls, marker="o", label=label)
        axes[0].set(xscale="log", ylim=(0, 1.02), xlabel=r"likelihood width $s_0$", ylabel="efficiency at the wall")
        axes[1].set(xscale="log", yscale="log", xlabel=r"likelihood width $s_0$", ylabel="density error [nat]")
        axes[0].legend(frameon=False, title="prior (dashed: seed 1)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "a01_prior_shape_efficiency.pdf")
        plt.close(fig)


def figure_box(rows, support):
    import matplotlib.pyplot as plt
    colors = {"box": support.COLORS[3], "soft8": support.COLORS[0], "soft4": support.COLORS[1]}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for r in rows:
            tag = solver_tag(r, "rk4")
            ls = "-" if r["seed"] == 0 else "--"
            label = LABELS[r["shape"]] if r["seed"] == 0 else None
            k, s0 = at(r, f"k_hat_{tag}", 0)
            axes[1].plot(s0, k, color=colors[r["shape"]], lw=3, ls=ls, marker="o", label=label)
            if r["shape"] == "box":
                out, _ = at(r, f"outside_{tag}", 0)
                axes[0].plot(s0, out, color=colors["box"], lw=3, ls=ls, marker="o", label=label)
        axes[0].set(xscale="log", xlabel=r"likelihood width $s_0$", ylabel="box: samples past the wall")
        axes[1].set(xscale="log", xlabel=r"likelihood width $s_0$", ylabel=r"Pareto $\hat k$ at the wall")
        axes[1].axhline(0.7, color="0.5", lw=1.5, ls=":")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "a02_prior_shape_box.pdf")
        plt.close(fig)


def numbers(summary) -> dict:
    tag = {"box": "Box", "soft8": "SoftEight", "soft4": "SoftFour"}
    num = {}
    for shape, e in summary.items():
        t = tag[shape]
        num.update({f"psh{t}Eff": f"{e['efficiency']:.2f}", f"psh{t}EffWall": f"{e['efficiency_wall']:.2f}",
                    f"psh{t}EffFaint": f"{e['efficiency_faint']:.2f}", f"psh{t}Density": f"{e['density_error']:.2f}",
                    f"psh{t}KHat": f"{e['k_hat']:.2f}", f"psh{t}EffMin": f"{e['efficiency_min']:.2f}",
                    f"psh{t}KHatMax": f"{e['k_hat_max']:.2f}", f"psh{t}DensityMax": f"{e['density_error_max']:.2f}"})
    if "box" in summary:
        num["pshBoxOutside"] = f"{100 * summary['box']['outside']:.1f}"
        num["pshBoxOutsideMax"] = f"{100 * summary['box']['outside_max']:.0f}"
    return num


def figures(summary_dir, write_numbers: bool = True):
    rows = load(summary_dir)
    summary = summarize(rows)
    for shape, e in summary.items():
        print(f"{shape:6s} efficiency {e['efficiency']:.2f} (at the wall {e['efficiency_wall']:.2f}, faint "
              f"{e['efficiency_faint']:.2f})  density error {e['density_error']:.2f}  k̂ {e['k_hat']:.2f}  past the "
              f"wall {100 * e['outside']:.1f} %;  worst: efficiency {e['efficiency_min']:.2f}, k̂ {e['k_hat_max']:.2f}, density "
              f"error {e['density_error_max']:.2f}, past the wall {100 * e['outside_max']:.0f} %")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure_efficiency(rows, support)
        figure_box(rows, support)
        figure_prior_ranges(support)
        if write_numbers:
            support.replace_numbers("psh", numbers(summary))
    return rows


# --- The prior's regions in physical units (A28, "The reparametrization"): analytic, no run needed --------------------
P_SOFT = 4.0                 # the chosen exponent
A_MAX = 1.0                  # the amplitude's candidate physical cap (rms of the relative flux = the mean flux)
BASELINE_DAYS = 2000.0       # DR4's baseline, about 5.5 years: longer periods are unidentifiable, not unphysical


def _soft(phi):
    """e^{−|φ|⁴}, normalized over φ."""
    from math import gamma
    return np.exp(-np.abs(phi) ** P_SOFT) / (2 * gamma(1 + 1 / P_SOFT))


def _range(lo, hi):
    return (lo + hi) / 2, (hi - lo) / 2


def prior_maps():
    """For A, P and Q: per dex of the physical parameter (on a grid of log₁₀ x), the box's density and the
    super-Gaussian's under each coordinate; the physical limits; and the 2-D log densities. Returns a dict."""
    from gaia_asteroseismology.amortized.parameters import Q_CORE_OFFSET, Q_LIMIT
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    prior = TemplatePrior()
    a_lo, a_hi = np.log10(prior.amplitude_range)
    p_lo, p_hi = np.log10(prior.period_range)
    q_lo, q_hi = np.log10(prior.q_range)
    out = {}
    # amplitude: log₁₀ A (the plain shoulder) and log₁₀(A / (1 − A/A_max)) (the cap at +∞)
    la = np.linspace(-7.0, 0.0 - 1e-6, 4000)
    a = 10 ** la
    m, h = _range(a_lo, a_hi)
    plain = _soft((la - m) / h) / h
    ua = np.log10(a / (1 - a / A_MAX))
    m2, h2 = _range(np.log10(10 ** a_lo / (1 - 10 ** a_lo / A_MAX)), np.log10(10 ** a_hi / (1 - 10 ** a_hi / A_MAX)))
    capped = _soft((ua - m2) / h2) / h2 / (1 - a / A_MAX)
    box = np.where((la >= a_lo) & (la <= a_hi), 1 / (a_hi - a_lo), 0.0)
    out["amplitude"] = {"x": la, "box": box, "plain": plain, "mapped": capped, "range": (a_lo, a_hi)}
    # period: log₁₀ P (the frequency's coordinate, mirrored)
    lp = np.linspace(-1.5, 4.5, 4000)
    m, h = _range(p_lo, p_hi)
    out["period"] = {"x": lp, "box": np.where((lp >= p_lo) & (lp <= p_hi), 1 / (p_hi - p_lo), 0.0),
                     "plain": _soft((lp - m) / h) / h, "mapped": None, "range": (p_lo, p_hi)}
    # Q: log₁₀ Q (the plain shoulder, which crosses ½) and log₁₀(Q − ½) (½ at −∞)
    lq = np.linspace(np.log10(Q_LIMIT) + 1e-9, 6.5, 6000)
    qv = 10 ** lq
    plain_full = np.linspace(-2.5, 6.5, 6000)
    m, h = _range(q_lo, q_hi)
    m2, h2 = _range(np.log10(max(10 ** q_lo - Q_LIMIT, Q_CORE_OFFSET)), np.log10(10 ** q_hi - Q_LIMIT))
    mapped = _soft((np.log10(qv - Q_LIMIT) - m2) / h2) / h2 * qv / (qv - Q_LIMIT)
    out["quality"] = {"x": lq, "box": np.where(lq <= q_hi, 1 / (q_hi - q_lo), 0.0), "mapped": mapped,
                      "plain_x": plain_full, "plain": _soft((plain_full - m) / h) / h, "range": (q_lo, q_hi)}
    out["limits"] = {"q": np.log10(Q_LIMIT), "a": np.log10(A_MAX), "p": np.log10(BASELINE_DAYS)}
    return out


def figure_prior_ranges(support):
    """a03: the three 1-D priors per dex, box against e^{−|φ|⁴}, with the physical limits; a04: the 2-D (P, Q) and
    (P, A) planes, the box's rectangle and the new prior's contours."""
    import matplotlib.pyplot as plt
    maps = prior_maps()
    lim = maps["limits"]
    box_c, new_c, plain_c = support.COLORS[5], support.COLORS[1], support.COLORS[3]
    bad = dict(color="0.6", alpha=0.35, lw=0)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        panels = (("amplitude", r"$\log_{10}A$ (relative flux rms)"), ("period", r"$\log_{10}P$ [d]"),
                  ("quality", r"$\log_{10}Q$"))
        for ax, (key, label) in zip(axes, panels, strict=True):
            d = maps[key]
            ax.plot(d["x"], d["box"], color=box_c, lw=3, label="box (today)")
            if key == "quality":
                ax.plot(d["plain_x"], d["plain"], color=plain_c, lw=2.5, ls=":", label=r"shoulder in $\log Q$")
                ax.plot(d["x"], d["mapped"], color=new_c, lw=3, label=r"shoulder in $\log(Q-\frac12)$")
                ax.axvspan(-2.5, lim["q"], **bad)
                ax.text(lim["q"] - 0.1, 0.02, r"$Q<\frac12$", ha="right", fontsize=16)
                ax.set_xlim(-2.5, 6.5)
            elif key == "amplitude":
                ax.plot(d["x"], d["plain"], color=plain_c, lw=2.5, ls=":", label=r"shoulder in $\log A$")
                ax.plot(d["x"], d["mapped"], color=new_c, lw=3, label=r"cap at $A=1$")
                ax.axvspan(lim["a"], 1.5, **bad)
                plain_x = np.linspace(0.0, 1.5, 200)
                m, h = _range(*d["range"])
                ax.plot(plain_x, _soft((plain_x - m) / h) / h, color=plain_c, lw=2.5, ls=":")
                ax.text(lim["a"] + 0.1, 0.02, r"$A>1$", fontsize=16)
                ax.set_xlim(-7.0, 1.5)
            else:
                ax.plot(d["x"], d["plain"], color=new_c, lw=3, label=r"$e^{-|\phi|^4}$")
                ax.axvspan(lim["p"], 4.5, color="0.85", alpha=0.5, lw=0)
                ax.text(lim["p"] + 0.05, 0.02, "past the\nbaseline", fontsize=14)
                ax.set_xlim(-1.5, 4.5)
            ax.set(xlabel=label, ylim=(0, None))
            ax.legend(frameon=False, loc="upper left", fontsize=13)
        axes[0].set_ylabel("prior density per dex")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "a03_prior_ranges.pdf")
        plt.close(fig)

        # 2-D: the new prior's log density relative to its core, in (P, Q) and (P, A)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
        mp, mq, ma = maps["period"], maps["quality"], maps["amplitude"]
        levels = [-10, -3, -1]
        for ax, (y, dens, rng, ylabel) in zip(axes, (
                (mq["x"], mq["mapped"], mq["range"], r"$\log_{10}Q$"),
                (ma["x"], ma["mapped"], ma["range"], r"$\log_{10}A$")), strict=True):
            sub = slice(None, None, 10)
            ly = np.log(np.maximum(dens[sub], 1e-300)) - np.log(dens.max())
            lx = np.log(np.maximum(mp["plain"][::10], 1e-300)) - np.log(mp["plain"].max())
            z = lx[None, :] + ly[:, None]
            cs = ax.contourf(mp["x"][::10], y[sub], z, levels=[-10, -3, -1, 0.01],
                             colors=[new_c], alpha=None)
            for coll, alpha in zip(cs.collections if hasattr(cs, "collections") else [cs], [0.15], strict=False):
                coll.set_alpha(alpha)
            ax.contour(mp["x"][::10], y[sub], z, levels=levels, colors=[new_c], linewidths=2, linestyles="solid")
            p_lo, p_hi = mp["range"]
            ax.add_patch(plt.Rectangle((p_lo, rng[0]), p_hi - p_lo, rng[1] - rng[0], fill=False, ec=box_c, lw=3,
                                       ls="--"))
            ax.axvspan(lim["p"], 4.5, color="0.85", alpha=0.5, lw=0)
            ax.set(xlabel=r"$\log_{10}P$ [d]", ylabel=ylabel, xlim=(-1.5, 4.5))
        axes[0].axhspan(-2.5, lim["q"], **bad)
        axes[0].set_ylim(-1.0, 6.5)
        axes[0].text(-1.3, lim["q"] - 0.35, r"$Q<\frac12$", fontsize=16)
        axes[1].axhspan(lim["a"], 1.5, **bad)
        axes[1].set_ylim(-7.5, 0.6)
        axes[1].text(-1.3, lim["a"] + 0.15, r"$A>1$", fontsize=16)
        axes[0].plot([], [], color=box_c, lw=3, ls="--", label="box (today)")
        axes[0].plot([], [], color=new_c, lw=2, label=r"$e^{-|\phi|^4}$: $\Delta\log\pi=-1,-3,-10$")
        axes[0].legend(frameon=False, loc="upper right", fontsize=13)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "a04_prior_ranges_2d.pdf")
        plt.close(fig)
