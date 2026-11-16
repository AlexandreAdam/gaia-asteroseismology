"""
Study 24: the scaling run. How narrow a posterior can the score head serve, with which size, training and loss?
(M10.4; lab notebook A24.)

On the cluster's GPUs, 24 trainings of the score head on the synthetic posteriors of studies 20 and 23
(``amortized.benchmarks``), extended to widths 10⁻⁴·⁵ (every SDE's smallest noise at 10⁻⁵·⁵), λ drawn uniformly in
training, the head told λ:

  runs      one array of 24 tasks (``scaling-run``), configuration i of ``tasks.scaling.scaling_grid()``: SDE ∈ {cosine,
            VE} × width ∈ {128, 256, 512} × loss ∈ {first order, + second-order Tweedie term and hinge at α = 0.3, at
            α = 1}, seed 0; seeds 1, 2 for cosine at width 512. Each trains to 4 × 10⁵ steps (batches of 256 conditions,
            four noise draws each, Adam, cosine learning rate, moving average 0.9999) and evaluates the averaged head
            at 10⁴, 3 × 10⁴, 10⁵ and 4 × 10⁵ steps on 36 fixed conditions (four kinds × nine widths, 10⁻⁴·⁵ … 10⁻⁰·⁵):
            total and integration errors (fixed grid at 32 steps, stiffness grid, 256-step reference), density error,
            efficiency and Pareto k̂ of the importance weights (1000 samples), interval coverage, Tweedie's bound.
            Writes run_<i>.npz and the head's weights run_<i>.eqx.
  summary   gathers the 24 run files into scaling.npz and grid.json (``scaling-summary``): what is fetched.

The answer per configuration is w_reach, the narrowest width from which, and above, the median efficiency is at least
ε* (the crossover of the per-star rule, A22) and k̂ < 0.7 in at least 90 % of the conditions. Figures x01 (efficiency
against width at the last checkpoint) and x02 (w_reach against training steps), the table
``notes/tables/scaling_run.tex``, the numbers ``sc…``.

Usage (Alexandre submits; after the smoke run, studies/24_scaling_smoke.py, has measured the seconds per step):

    gaia-seismo-jobs plan studies/24_scaling_run.py --machine <profile>
    gaia-seismo-jobs submit scaling-v0 --context --resources
    gaia-seismo-jobs status scaling-v0
    gaia-seismo-jobs fetch scaling-v0
    gaia-seismo-jobs figures studies/24_scaling_run.py

``run(local=True)``: two toy configurations (``--quick``) and the summary, for tests on the laptop.
``python studies/24_scaling_run.py --time``: seconds per training step on the laptop's CPU for three configurations
(numbers ``scTime…``), the base of the GPU estimate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "scaling-v0"
N_RUNS = 24
EPSILON_STAR = 0.33                 # the per-star rule's crossover (A22: nwCrossoverEss)
K_HAT_MAX, K_HAT_SHARE = 0.7, 0.9
N_KINDS = 4

# Worst case per run (width 512, α = 1): ~2 h of training at a guessed 1–3 ms a step, ×5 for the Hessian in the loss,
# plus ~40 min of evaluation; 4 h is the cap. The smoke run measures it first. One CPU: the targets are drawn and the
# step computed on the GPU inside one compiled call, so the host only launches it (Slurm charges allocated cores × time).
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "04:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    n = 2 if local else N_RUNS
    options = {"quick": True} if local else {}
    return Run(NAME, (
        Stage("runs", "scaling-run", options, count=n, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": n}, resources=summ, depends_on=("runs",)),
    ), description="Study 24: the score head's scaling run on synthetic posteriors down to widths of 10⁻⁴·⁵")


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


def load(summary_dir) -> tuple[list[dict], dict]:
    grid = json.loads((Path(summary_dir) / "grid.json").read_text())["runs"]
    with np.load(Path(summary_dir) / "scaling.npz") as f:
        data = {k: f[k] for k in f.files}
    return grid, data


def by_width(values, n_widths):
    """(kinds × widths) → per width: the array reshaped (N_KINDS, n_widths)."""
    return np.asarray(values).reshape(N_KINDS, n_widths)


def reach(data, i, step, widths):
    """w_reach of run i at a checkpoint: the narrowest width from which, and above, the criterion holds (NaN if none)."""
    n = len(widths)
    eff = np.median(by_width(data[f"{i}/{step}/efficiency"], n), 0)
    good_k = (by_width(data[f"{i}/{step}/k_hat"], n) < K_HAT_MAX).mean(0) >= K_HAT_SHARE
    ok = (eff >= EPSILON_STAR) & good_k
    order = np.argsort(widths)[::-1]                    # widest first
    reached = np.nan
    for j in order:
        if not ok[j]:
            break
        reached = widths[j]
    return reached


def figures(summary_dir, write_numbers: bool = True):
    grid, data = load(summary_dir)
    if not grid:
        print("no runs in the summary")
        return
    support = study_support()
    rows = []
    for g in grid:
        i = g["index"]
        widths = data[f"{i}/eval_widths"]
        stops = data[f"{i}/checkpoints"]
        last = int(stops[-1])
        n = len(widths)
        narrow = int(np.argmin(widths))
        rows.append({**g, "widths": widths, "stops": stops,
                     "reach": [reach(data, i, int(s), widths) for s in stops],
                     "efficiency": np.median(by_width(data[f"{i}/{last}/efficiency"], n), 0),
                     "density_error": np.median(by_width(data[f"{i}/{last}/density_error"], n), 0),
                     "k_hat_narrow": float(np.median(by_width(data[f"{i}/{last}/k_hat"], n)[:, narrow])),
                     "tweedie": float(np.mean(data[f"{i}/{last}/tweedie_violations"])),
                     "coverage_narrow": float(np.mean(by_width(data[f"{i}/{last}/coverage_68"], n)[:, narrow])),
                     "seconds_per_step": float(data[f"{i}/{last}/seconds"]) / last})
    for r in rows:
        print(f"{r['index']:2d} {r['sde']:6s} W={r['width']:3d} α={r['alpha']:.1f} seed={r['seed']}: "
              f"w_reach {r['reach'][-1]:g}, ε(narrowest) {r['efficiency'][np.argmin(r['widths'])]:.2f}, "
              f"{1e3 * r['seconds_per_step']:.1f} ms/step")
    if support is None:
        return
    support.apply_style()
    _figure_efficiency(rows, support)
    _figure_reach(rows, support)
    _table(rows, support)
    if write_numbers:
        _numbers(rows, support)


BIG = {"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14,
       "legend.fontsize": 13}
STYLES = {0.0: "-", 0.3: "--", 1.0: ":"}


def _figure_efficiency(rows, support):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        sdes = sorted({r["sde"] for r in rows})
        fig, axes = plt.subplots(1, len(sdes), figsize=(7 * len(sdes), 5.5), squeeze=False, sharey=True)
        colors = dict(zip(sorted({r["width"] for r in rows}), support.COLORS))
        for ax, sde in zip(axes[0], sdes):
            for r in rows:
                if r["sde"] != sde or r["seed"] != 0:
                    continue
                order = np.argsort(r["widths"])
                ax.plot(10.0 ** r["widths"][order], r["efficiency"][order], STYLES.get(r["alpha"], "-"), marker="o",
                        color=colors[r["width"]], lw=2,
                        label=f"W={r['width']}" if r["alpha"] == 0.0 else None)
            ax.axhline(EPSILON_STAR, color="0.4", lw=1, ls="--")
            ax.set(xscale="log", xlabel="posterior width", title=sde, ylim=(0, 1))
        axes[0, 0].set_ylabel("efficiency")
        axes[0, 0].legend(frameon=False, title="solid: first order")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "x01_scaling_efficiency.pdf")
        plt.close(fig)


def _figure_reach(rows, support):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        colors = dict(zip(sorted({r["width"] for r in rows}), support.COLORS))
        for r in rows:
            if r["seed"] != 0:
                continue
            marker = "o" if r["sde"] == "cosine" else "s"
            ax.plot(r["stops"], 10.0 ** np.asarray(r["reach"], float), STYLES.get(r["alpha"], "-"), marker=marker,
                    color=colors[r["width"]], lw=2)
        ax.set(xscale="log", xlabel="training steps", ylabel="narrowest width served")
        if any(np.isfinite(np.asarray(r["reach"], float)).any() for r in rows):
            ax.set_yscale("log")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "x02_scaling_reach.pdf")
        plt.close(fig)


def _table(rows, support):
    lines = [r"\begin{tabular}{l r r r r r r r r}", r"\toprule",
             r"SDE & $W$ & $\alpha$ & seed & ms/step & $w_{\rm reach}$ & $\varepsilon$, narrowest & $\hat k$, narrowest & "
             r"Tweedie \\", r"\midrule"]
    for r in rows:
        w = r["reach"][-1]
        reach_text = "---" if not np.isfinite(w) else f"$10^{{{w:g}}}$"
        lines.append(f"{r['sde']} & {r['width']} & {r['alpha']:g} & {r['seed']} & {1e3 * r['seconds_per_step']:.1f} & "
                     f"{reach_text} & {r['efficiency'][np.argmin(r['widths'])]:.2f} & {r['k_hat_narrow']:.2f} & "
                     f"{100 * r['tweedie']:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "scaling_run.tex").write_text("\n".join(lines) + "\n")


def _numbers(rows, support):
    finite = [r for r in rows if np.isfinite(r["reach"][-1])]
    best = min(finite, key=lambda r: r["reach"][-1]) if finite else None
    num = {"scResultRuns": str(len(rows)),
           "scResultBestReach": "---" if best is None else support.sci(10.0 ** best["reach"][-1], 0),
           "scResultBestConfig": "---" if best is None else
           f"{best['sde']}, $W={best['width']}$, $\\alpha={best['alpha']:g}$",
           "scResultMsPerStepMax": f"{1e3 * max(r['seconds_per_step'] for r in rows):.1f}"}
    support.replace_numbers("scResult", num)


TIMED = (("Small", 128, 0.0, 0.0), ("Large", 512, 0.0, 0.0), ("LargeSecond", 512, 1.0, 1.0))


def cpu_timing(steps: int = 200):
    """Seconds per training step on this machine's CPU for three configurations (compilation excluded): the base of
    the GPU estimate. Numbers ``scTime…``."""
    import jax

    from gaia_asteroseismology.amortized.benchmarks import Training, matched, train_head
    from gaia_asteroseismology.amortized.score import HeadConfig
    from gaia_asteroseismology.tasks.scaling import PARAMETERS
    support = study_support()
    num = {}
    for key, width, alpha, eta in TIMED:
        config = HeadConfig(parameters=PARAMETERS, sde=matched("cosine", 10**-5.5), width=width, blocks=4,
                            time_sampling="log_snr", second_order_weight=alpha, tweedie_weight=eta)
        def seconds(n, config=config):
            return train_head(config, jax.random.PRNGKey(0), Training(steps=n, warmup=5), (-4.5, -0.5))[1]
        per_step = (seconds(20 + steps) - seconds(20)) / steps
        num[f"scTime{key}"] = f"{1e3 * per_step:.0f}"
        print(f"width {width}, α = {alpha:g}: {1e3 * per_step:.1f} ms a step on this CPU")
    num["scTimeSteps"] = str(steps)
    if support is not None:
        support.replace_numbers("scTime", num)


if __name__ == "__main__":
    if "--time" in sys.argv:
        cpu_timing()
    else:
        print(__doc__)
