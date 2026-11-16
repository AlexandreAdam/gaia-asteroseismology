"""
Study 24: the benchmark of the posterior head. Score network or energy, with or without the second-order Tweedie loss:
which gives the most accurate density, and the smallest error on the population term, after the same training, and at
what cost per step?
(M10.4; lab notebook A24, reasoned in A25.)

What the population fit needs from the head (A25) is a sampler and an accurate normalized density under the training
prior, at a resolution of about 10⁻³; the debiasing subsample removes any bias, and the head's quality sets how many
exact stars that takes. On the cluster's GPUs, 8 trainings on the synthetic posteriors of studies 20 and 23
(``amortized.benchmarks``), with widths down to 10⁻⁴ (every SDE's smallest noise at 10⁻⁵), λ drawn uniformly, the head
told λ, width 512:

  runs      one array of 8 tasks (``scaling-run``), configuration i of ``tasks.scaling.scaling_grid()``: SDE ∈ {cosine,
            VE} × head ∈ {score network, energy} × loss ∈ {first order, + second-order Tweedie term and hinge}. Each
            trains to the same 2 × 10⁵ steps (batches of 256 conditions, four noise draws each) in the default
            training configuration (model book B11: EDM's preconditioning and weighting, Adam at 10⁻³ constant after
            10⁴ warm-up steps, the power-law average σ_rel = 0.05; scaling-v0 ran the ε weighting, a cosine rate and a
            0.9999 average without warm-up) and evaluates the averaged head at 10⁴, 3 × 10⁴, 10⁵ and 2 × 10⁵ steps on 32 fixed
            conditions (four kinds × eight widths, 10⁻⁴ … 10⁻⁰·⁵):
              the density: its error at exact points and in the tails, the efficiency and Pareto k̂ of the importance
              weights (1000 samples), Tweedie's bound;
              the population: against a Gaussian population at τ = 0.01 and 0.1, with ∂Λ log I exact, the error of
              three estimators (reweighting the head's samples, the reverse estimator on its density, importance
              sampling with the exact target) and the last one's bias;
              by noise level: score and divergence errors against λ, the head's paths against the true ones, and for
              aliases when the paths commit to a mode;
              samples and solvers: total and integration errors, coverage; training seconds per step.
            Writes run_<i>.npz and run_<i>/, the averaged head at each checkpoint (amortized.checkpoints' layout: four
            weight files of ~17 MB, the last training state, ~52 MB, and the JSON and loss files); no post-hoc
            snapshots (they would be ~11 GB for the eight runs).
  summary   gathers the 8 run files into scaling.npz and grid.json (``scaling-summary``): what is fetched.

Figures x01 (efficiency, density error and population error against width), x02 (score and divergence errors against
noise level), x03 (accuracy against cost); the table ``notes/tables/scaling_run.tex``; the numbers ``scResult…``.

Usage (Alexandre submits; after the smoke run, studies/24_scaling_smoke.py, has measured the seconds per step):

    gaia-seismo-jobs plan studies/24_scaling_run.py --machine <profile>
    gaia-seismo-jobs submit scaling-v1 --context --resources
    gaia-seismo-jobs status scaling-v1
    gaia-seismo-jobs fetch scaling-v1
    gaia-seismo-jobs figures studies/24_scaling_run.py

``run(local=True)``: two toy configurations (``--quick``) and the summary, for tests on the laptop.
``python studies/24_scaling_run.py --time``: seconds per training step on the laptop's CPU (numbers ``scTime…``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "scaling-v1"   # v0 (2026-11-16): the same grid before the default training configuration
N_RUNS = 8
N_KINDS = 4
POPULATION_TAU = 0.01

# Every configuration trains the same number of steps: the comparison is at equal training, and the cost is
# reported beside it (seconds per step), not traded for extra steps. The smoke run measured the slowest configuration
# (energy, second order) at 66 ms a step on an A100: 2 × 10⁵ steps are 3.7 h of training, plus evaluation at four
# checkpoints; 5 h is the cap. One CPU: the targets are drawn and the step computed on the GPU inside one compiled call
# (Slurm charges allocated cores × time).
STEPS = 200_000
CHECKPOINTS = "10000,30000,100000,200000"
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "05:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    n = 2 if local else N_RUNS
    options = {"quick": True} if local else {"steps": STEPS, "checkpoints": CHECKPOINTS}
    return Run(NAME, (
        Stage("runs", "scaling-run", options, count=n, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": n}, resources=summ, depends_on=("runs",)),
    ), description="Study 24 (v1, the default training configuration): score network against energy on synthetic posteriors")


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


def per_width(values, n_widths):
    """Median over the four kinds at each width (NaN-aware): (n_widths,)."""
    return np.nanmedian(np.asarray(values, float).reshape(N_KINDS, n_widths), 0)


def label(r):
    return f"{r['parameterization']}{', 2nd order' if r['alpha'] else ''}"


def milli(r):
    """Index of width 10⁻³ (or the narrowest evaluated)."""
    return r["at"].get(-3.0, int(np.argmin(r["widths"])))


def summarize(grid, data):
    rows = []
    for g in grid:
        i = g["index"]
        widths = data[f"{i}/eval_widths"]
        last = int(data[f"{i}/checkpoints"][-1])
        n = len(widths)

        def get(name, last=last, i=i):
            return data[f"{i}/{last}/{name}"]

        row = {**g, "widths": widths, "seconds_per_step": float(get("seconds")) / last,
               "efficiency": per_width(get("efficiency"), n), "density_error": per_width(get("density_error"), n),
               "tail_error": per_width(get("tail_density_error"), n), "k_hat": per_width(get("k_hat"), n),
               "tweedie": float(np.mean(get("tweedie_violations"))), "lambda_levels": get("lambda_levels"),
               "score_error_by_level": np.nanmedian(get("score_error_by_level"), 0),
               "divergence_error_by_level": np.nanmedian(get("divergence_error_by_level"), 0),
               "at": {round(float(w), 1): j for j, w in enumerate(widths)}}
        for est in ("forward", "reverse", "importance"):
            row[f"population_{est}"] = per_width(get(f"population_{est}_{POPULATION_TAU:g}"), n)
        rows.append(row)
    return rows


def figures(summary_dir, write_numbers: bool = True):
    grid, data = load(summary_dir)
    if not grid:
        print("no runs in the summary")
        return
    rows = summarize(grid, data)
    for r in rows:
        j = milli(r)
        print(f"{r['index']:2d} {r['sde']:6s} {label(r):20s}: {1e3 * r['seconds_per_step']:.1f} ms/step; at width "
              f"{10.0 ** r['widths'][j]:g}: efficiency {r['efficiency'][j]:.2f}, density error "
              f"{r['density_error'][j]:.2f} nat, population error (importance) {r['population_importance'][j]:.2g}")
    support = study_support()
    if support is None:
        return
    support.apply_style()
    _figure_widths(rows, support)
    _figure_levels(rows, support)
    _figure_cost(rows, support)
    _table(rows, support)
    if write_numbers:
        _numbers(rows, support)


BIG = {"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14,
       "legend.fontsize": 13}
STYLES = {"cosine": "-", "ve": "--"}


def _colors(rows, support):
    return dict(zip(sorted({label(r) for r in rows}), support.COLORS))


def _figure_widths(rows, support):
    import matplotlib.pyplot as plt
    panels = (("efficiency", "efficiency", "linear"), ("density_error", "density error [nat]", "log"),
              ("population_importance", "population error", "log"))
    colors = _colors(rows, support)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        for ax, (key, title, scale) in zip(axes, panels):
            for r in rows:
                order = np.argsort(r["widths"])
                ax.plot(10.0 ** r["widths"][order], r[key][order], STYLES.get(r["sde"], "-"), marker="o", lw=2,
                        color=colors[label(r)], label=label(r) if r["sde"] == "cosine" else None)
            ax.set(xscale="log", yscale=scale, xlabel="posterior width", title=title)
        axes[0].set_ylim(0, 1)
        axes[0].legend(frameon=False, title="solid: cosine")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "x01_benchmark_widths.pdf")
        plt.close(fig)


def _figure_levels(rows, support):
    import matplotlib.pyplot as plt
    colors = _colors(rows, support)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, (key, title) in zip(axes, (("score_error_by_level", "score error"),
                                          ("divergence_error_by_level", "divergence error"))):
            for r in rows:
                ax.plot(r["lambda_levels"], r[key], STYLES.get(r["sde"], "-"), marker="o", lw=2, color=colors[label(r)],
                        label=label(r) if r["sde"] == "cosine" else None)
            ax.set(yscale="log", xlabel=r"noise level $\lambda$ (data to the right)", title=title)
        axes[0].legend(frameon=False, title="solid: cosine")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "x02_benchmark_levels.pdf")
        plt.close(fig)


def _figure_cost(rows, support):
    import matplotlib.pyplot as plt
    colors = _colors(rows, support)
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for r in rows:
            ax.scatter(1e3 * r["seconds_per_step"], r["density_error"][milli(r)], s=120, color=colors[label(r)],
                       marker="o" if r["sde"] == "cosine" else "s", label=label(r) if r["sde"] == "cosine" else None)
        ax.set(xlabel="training ms per step", ylabel=r"density error at $10^{-3}$ [nat]", xscale="log")
        ax.legend(frameon=False, title="circles: cosine")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "x03_benchmark_cost.pdf")
        plt.close(fig)


def _table(rows, support):
    lines = [r"\begin{tabular}{l l r r r r r r r}", r"\toprule",
             r"& & & \multicolumn{5}{c}{width $10^{-3}$} & \\", r"\cmidrule(lr){4-8}",
             r"SDE & head & ms/step & $\varepsilon$ & density & tails & $\hat k$ & population & Tweedie \\", r"\midrule"]
    for r in rows:
        j = milli(r)
        lines.append(f"{r['sde']} & {label(r)} & {1e3 * r['seconds_per_step']:.1f} & {r['efficiency'][j]:.2f} & "
                     f"{r['density_error'][j]:.2f} & {r['tail_error'][j]:.2f} & {r['k_hat'][j]:.2f} & "
                     f"{r['population_importance'][j]:.2g} & {100 * r['tweedie']:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "scaling_run.tex").write_text("\n".join(lines) + "\n")


def _numbers(rows, support):
    best = min(rows, key=lambda r: r["density_error"][milli(r)])
    num = {"scResultRuns": str(len(rows)),
           "scResultBest": f"{best['sde']}, {label(best)}",
           "scResultBestDensityError": f"{best['density_error'][milli(best)]:.2f}",
           "scResultMsPerStepMax": f"{1e3 * max(r['seconds_per_step'] for r in rows):.1f}"}
    for r in rows:                     # per configuration, at width 10⁻³ (and the efficiency at 10^-3.5)
        tag = ("Cosine" if r["sde"] == "cosine" else "Ve") + r["parameterization"].capitalize() + \
            ("Second" if r["alpha"] else "")
        j, k = milli(r), int(np.argmin(np.abs(r["widths"] + 3.5)))
        num.update({f"scResult{tag}Ms": f"{1e3 * r['seconds_per_step']:.1f}",
                    f"scResult{tag}Eff": f"{r['efficiency'][j]:.2f}",
                    f"scResult{tag}EffNarrow": f"{r['efficiency'][k]:.2f}",
                    f"scResult{tag}Density": f"{r['density_error'][j]:.2f}",
                    f"scResult{tag}Tail": f"{r['tail_error'][j]:.0f}",
                    f"scResult{tag}KHat": f"{r['k_hat'][j]:.2f}",
                    f"scResult{tag}Population": f"{r['population_importance'][j]:.2g}",
                    f"scResult{tag}Tweedie": f"{100 * r['tweedie']:.0f}"})
    support.replace_numbers("scResult", num)


TIMED = (("Small", 128, 0.0, 0.0, "energy"), ("Large", 512, 0.0, 0.0, "energy"),
         ("LargeSecond", 512, 1.0, 1.0, "energy"), ("ScoreLarge", 512, 0.0, 0.0, "score"),
         ("ScoreLargeSecond", 512, 1.0, 1.0, "score"))


def cpu_timing(steps: int = 200):
    """Seconds per training step on this machine's CPU (compilation excluded): the base of the GPU estimate. Numbers
    ``scTime…``."""
    import jax

    from gaia_asteroseismology.amortized.benchmarks import matched, train_head
    from gaia_asteroseismology.amortized.score import HeadConfig
    from gaia_asteroseismology.amortized.trainer import Training
    from gaia_asteroseismology.tasks.scaling import PARAMETERS
    support = study_support()
    num = {}
    for key, width, alpha, eta, head in TIMED:
        config = HeadConfig(parameters=PARAMETERS, sde=matched("cosine", 1e-5), width=width, blocks=4,
                            time_sampling="log_snr", second_order_weight=alpha, tweedie_weight=eta,
                            parameterization=head)

        def seconds(n, config=config):
            return train_head(config, jax.random.PRNGKey(0), Training(steps=n, warmup=5), (-4.0, -0.5))[1]

        per_step = (seconds(20 + steps) - seconds(20)) / steps
        num[f"scTime{key}"] = f"{1e3 * per_step:.0f}"
        print(f"{head}, width {width}, α = {alpha:g}: {1e3 * per_step:.1f} ms a step on this CPU")
    num["scTimeSteps"] = str(steps)
    if support is not None:
        support.replace_numbers("scTime", num)


if __name__ == "__main__":
    if "--time" in sys.argv:
        cpu_timing()
    else:
        print(__doc__)
