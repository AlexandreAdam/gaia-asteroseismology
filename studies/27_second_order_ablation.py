"""
Study 27: does the second-order Tweedie term help the chosen head, once it is separated from the hinge, its weight is
varied, the seeds are repeated, and the density is computed accurately? (M10.4; lab notebook A24, "The second-order
term, ablated".)

Study 24 switched the second-order term and the hinge on together (α = η = 1), with one seed, and computed the density
with Heun at 32 steps, whose own error on a known Gaussian is tenths of a nat at that step count (solvers' tests): the
term's effect could be hidden by the hinge, by the seed, or by the solver. On the cluster's GPUs, the chosen head (score
network, cosine SDE, σ(ε) = 10⁻⁵, width 512) on study 24's targets and default training configuration:

  runs      one array of 10 tasks (``scaling-run --grid second_order --accurate-steps 128``): (α, η) ∈ {(0, 0), (0, 1),
            (0.1, 0), (1, 0), (1, 1)} × seeds {0, 1}; 2 × 10⁵ steps, evaluated at 10⁴, 3 × 10⁴, 10⁵ and 2 × 10⁵ steps
            with every metric of study 24 (Heun at 32 steps), plus the density error, the importance efficiency and k̂
            with RK4 at 128 steps (samples and density from the same, nearly converged flow). Writes run_<i>.npz and
            run_<i>/ (the averaged head at each checkpoint).
  summary   gathers the 10 run files into scaling.npz and grid.json (``scaling-summary``): what is fetched.

Figures u01 (density error and efficiency at width 10⁻³ for every (α, η) and seed, Heun 32 against RK4 128) and u02
(the RK4 density error against width, and the divergence error against noise level), the table
``notes/tables/second_order_ablation.tex`` and the numbers ``sord…``.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/27_second_order_ablation.py --machine <profile>
    gaia-seismo-jobs submit second-order-v0 --context --resources
    gaia-seismo-jobs fetch second-order-v0
    gaia-seismo-jobs figures studies/27_second_order_ablation.py

``run(local=True)``: two toy configurations (``--quick``) and the summary, for tests on the laptop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "second-order-v0"
N_RUNS, ACCURATE_STEPS = 10, 128
N_KINDS = 4
STEPS, CHECKPOINTS = 200_000, "10000,30000,100000,200000"
# Training 2.7–5 ms a step (study 24): 9–17 min; the evaluation adds RK4 at 128 steps (8× Heun's work) at four
# checkpoints. 2 h is the cap. One CPU: the step runs on the GPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    n = 2 if local else N_RUNS
    options = {"grid": "second_order", "accurate_steps": ACCURATE_STEPS,
               **({"quick": True} if local else {"steps": STEPS, "checkpoints": CHECKPOINTS})}
    return Run(NAME, (
        Stage("runs", "scaling-run", options, count=n, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": n}, resources=summ, depends_on=("runs",)),
    ), description="Study 27: the second-order term and the hinge, separated, two seeds, the density by RK4 and Heun")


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


def per_width(values, n_widths):
    return np.nanmedian(np.asarray(values, float).reshape(N_KINDS, n_widths), 0)


def load(summary_dir) -> list[dict]:
    """One row per run, its last checkpoint's metrics by width (median over the four kinds)."""
    grid = json.loads((Path(summary_dir) / "grid.json").read_text())["runs"]
    with np.load(Path(summary_dir) / "scaling.npz") as f:
        data = {k: f[k] for k in f.files}
    rows = []
    for g in grid:
        i = g["index"]
        widths = data[f"{i}/eval_widths"]
        last = int(data[f"{i}/checkpoints"][-1])
        n = len(widths)

        def get(name, i=i, last=last):
            return data[f"{i}/{last}/{name}"]

        losses = data[f"{i}/losses"]
        bad = np.flatnonzero(~np.isfinite(losses))
        row = {**g, "widths": widths, "diverged": bool(len(bad) or np.isnan(get("density_error")).all()),
               "diverged_at": int(bad[0] * last / len(losses)) if len(bad) else None,
               "ms": 1e3 * float(get("seconds")) / last,
               "milli": int(np.argmin(np.abs(widths + 3.0))),
               "lambda_levels": get("lambda_levels"),
               "divergence_by_level": np.nanmedian(get("divergence_error_by_level"), 0),
               "tweedie": float(np.mean(get("tweedie_violations")))}
        for name in ("efficiency", "density_error", "k_hat", "efficiency_accurate", "density_error_accurate",
                     "k_hat_accurate", "population_importance_0.01"):
            row[name] = per_width(get(name), n)
        rows.append(row)
    return rows


def setting(r) -> str:
    return rf"$\alpha = {r['alpha']:g}$, $\eta = {r['eta']:g}$"


SETTINGS = ((0.0, 0.0), (0.0, 1.0), (0.1, 0.0), (1.0, 0.0), (1.0, 1.0))


def summarize(rows) -> list[dict]:
    """Per (α, η): the mean and half-range over the seeds that did not diverge, of each measure at width 10⁻³."""
    out = []
    for a, e in SETTINGS:
        group = [r for r in rows if r["alpha"] == a and r["eta"] == e and not r["diverged"]]
        if not group:
            continue
        entry = {"alpha": a, "eta": e, "n": len(group), "ms": float(np.mean([r["ms"] for r in group])),
                 "tweedie": float(np.mean([r["tweedie"] for r in group]))}
        for name in ("efficiency", "density_error", "k_hat", "efficiency_accurate", "density_error_accurate",
                     "k_hat_accurate", "population_importance_0.01"):
            v = np.array([r[name][r["milli"]] for r in group])
            entry[name], entry[name + "_spread"] = float(v.mean()), float((v.max() - v.min()) / 2)
        entry["density_error_accurate_all"] = float(np.mean([np.mean(r["density_error_accurate"]) for r in group]))
        out.append(entry)
    return out


BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 21, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 15}


def figure_settings(rows, support):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        x = {s: k for k, s in enumerate(SETTINGS)}
        for ax, (key, title, log) in zip(axes, (("density_error", "density error at $10^{-3}$ [nat]", True),
                                                ("efficiency", r"efficiency $\varepsilon$ at $10^{-3}$", False)),
                                         strict=True):
            for solver, suffix, color, dx in (("Heun, 32 steps", "", support.COLORS[3], -0.1),
                                              ("RK4, 128 steps", "_accurate", support.COLORS[0], 0.1)):
                xs = [x[(r["alpha"], r["eta"])] + dx for r in rows]
                ys = [r[key + suffix][r["milli"]] for r in rows]
                ax.scatter(xs, ys, s=90, color=color, label=solver)
            ax.set_xticks(range(len(SETTINGS)), [rf"$\alpha={a:g}$" "\n" rf"$\eta={e:g}$" for a, e in SETTINGS])
            ax.set(title=title, yscale="log" if log else "linear")
        axes[1].set_ylim(0, 1.02)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "u01_second_order_settings.pdf")
        plt.close(fig)


def figure_widths(rows, support):
    import matplotlib.pyplot as plt
    colors = {s: support.COLORS[k] for k, s in enumerate(SETTINGS)}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for r in rows:
            s = (r["alpha"], r["eta"])
            label = setting(r) if r["seed"] == 0 else None
            order = np.argsort(r["widths"])
            axes[0].plot(10.0 ** r["widths"][order], r["density_error_accurate"][order], color=colors[s], lw=2,
                         marker="o", ls="-" if r["seed"] == 0 else "--", label=label)
            axes[1].plot(r["lambda_levels"], r["divergence_by_level"], color=colors[s], lw=2, marker="o",
                         ls="-" if r["seed"] == 0 else "--", label=label)
        axes[0].set(xscale="log", yscale="log", xlabel="posterior width", ylabel="density error, RK4 128 [nat]")
        axes[1].set(yscale="log", xlabel=r"noise level $\lambda$ (data to the right)", ylabel="divergence error")
        axes[0].legend(frameon=False, title="dashed: seed 1")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "u02_second_order_widths.pdf")
        plt.close(fig)


def table(summary, support):
    def pm(e, name, fmt):
        return f"{e[name]:{fmt}} $\\pm$ {e[name + '_spread']:{fmt}}"
    lines = [r"\begin{tabular}{l r r r r r r}", r"\toprule",
             r"$(\alpha,\eta)$ & ms/step & $\varepsilon$ Heun & $\varepsilon$ RK4 & density Heun & density RK4 & population \\",
             r"\midrule"]
    for e in summary:
        lines.append(f"({e['alpha']:g}, {e['eta']:g}) & {e['ms']:.1f} & {pm(e, 'efficiency', '.2f')} & "
                     f"{pm(e, 'efficiency_accurate', '.2f')} & {pm(e, 'density_error', '.2f')} & "
                     f"{pm(e, 'density_error_accurate', '.2f')} & {pm(e, 'population_importance_0.01', '.2g')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "second_order_ablation.tex").write_text("\n".join(lines) + "\n")


def numbers(summary, rows) -> dict:
    tag = {(0.0, 0.0): "None", (0.0, 1.0): "Hinge", (0.1, 0.0): "SmallTerm", (1.0, 0.0): "Term", (1.0, 1.0): "Both"}
    num = {"sordRuns": str(sum(e["n"] for e in summary))}
    diverged = [r["diverged_at"] for r in rows if r["diverged"] and r["diverged_at"] is not None]
    if diverged:
        num["sordDivergedStep"] = f"{min(diverged) / 1e5:.2f}"
    for e in summary:
        t = tag[(e["alpha"], e["eta"])]
        num.update({f"sord{t}Ms": f"{e['ms']:.1f}", f"sord{t}Eff": f"{e['efficiency']:.2f}",
                    f"sord{t}EffRk": f"{e['efficiency_accurate']:.2f}", f"sord{t}Density": f"{e['density_error']:.2f}",
                    f"sord{t}DensityRk": f"{e['density_error_accurate']:.2f}",
                    f"sord{t}DensitySpread": f"{e['density_error_spread']:.2f}",
                    f"sord{t}DensityRkSpread": f"{e['density_error_accurate_spread']:.2f}",
                    f"sord{t}DensityRkAll": f"{e['density_error_accurate_all']:.2f}",
                    f"sord{t}Population": f"{e['population_importance_0.01']:.2g}"})
    return num


def figures(summary_dir, write_numbers: bool = True):
    rows = load(summary_dir)
    summary = summarize(rows)
    for r in rows:
        if r["diverged"]:
            print(f"run {r['index']} (α={r['alpha']:g}, η={r['eta']:g}, seed {r['seed']}) diverged near step "
                  f"{r['diverged_at']}: left out of the means")
    for e in summary:
        print(f"α={e['alpha']:<4g} η={e['eta']:<2g} {e['ms']:5.1f} ms  ε Heun {e['efficiency']:.2f}±"
              f"{e['efficiency_spread']:.2f}  RK4 {e['efficiency_accurate']:.2f}±{e['efficiency_accurate_spread']:.2f}"
              f"  density Heun {e['density_error']:.2f}±{e['density_error_spread']:.2f}  RK4 "
              f"{e['density_error_accurate']:.2f}±{e['density_error_accurate_spread']:.2f}  population "
              f"{e['population_importance_0.01']:.2g}  RK4 density over all widths {e['density_error_accurate_all']:.2f}")
    support = study_support()
    if support is None:
        return rows
    support.apply_style()
    figure_settings(rows, support)
    figure_widths(rows, support)
    table(summary, support)
    if write_numbers:
        support.replace_numbers("sord", numbers(summary, rows))
    return rows
