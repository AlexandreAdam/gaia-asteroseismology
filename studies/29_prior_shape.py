"""
Study 29: does a smooth training prior serve the score head better than a box at the edges? (M10.4; lab notebook A27,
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
                    f"psh{t}KHat": f"{e['k_hat']:.2f}"})
    if "box" in summary:
        num["pshBoxOutside"] = f"{100 * summary['box']['outside']:.1f}"
    return num


def figures(summary_dir, write_numbers: bool = True):
    rows = load(summary_dir)
    summary = summarize(rows)
    for shape, e in summary.items():
        print(f"{shape:6s} efficiency {e['efficiency']:.2f} (at the wall {e['efficiency_wall']:.2f}, faint "
              f"{e['efficiency_faint']:.2f})  density error {e['density_error']:.2f}  k̂ {e['k_hat']:.2f}  past the "
              f"wall {100 * e['outside']:.1f} %")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure_efficiency(rows, support)
        figure_box(rows, support)
        if write_numbers:
            support.replace_numbers("psh", numbers(summary))
    return rows
