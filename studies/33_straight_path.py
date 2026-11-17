"""
Study 33: does the straight path serve the score head as well as cosine and VE, once training is drawn in λ? (M10.4; lab
notebook A24, "Study 33".)

A21 first chose the straight path, from heads trained with t drawn uniformly; drawn uniformly in λ, as every head since,
VP and cosine came out ahead at the narrow end with one seed each, and study 24 then ran only cosine and VE at scale.
With λ drawn uniformly the SDEs are the same transport in different bookkeeping (A21: every guided ODE is VE in
x̃ = x/μ_t), but they differ in two things the benchmark can see: the range of λ training covers (the straight path's
end, T = 0.999, is at λ = −6.9, cosine's at −4.9, so a fifth more of its training is spent at noise where there is
nothing to learn) and the network's output at each noise level. On the cluster's GPUs, study 24's harness and default
training configuration, the score network, first order, width 512, σ(ε) = 10⁻⁵:

  runs      one array of 4 tasks (``scaling-run --grid straight --accurate-steps 128``): the straight path at its own
            range and with its end matched to cosine's λ(T) (T = 0.9923; then only the path differs) × seeds {0, 1};
            2 × 10⁵ steps, evaluated at 10⁴, 3 × 10⁴, 10⁵ and 2 × 10⁵ steps with every metric of study 24 (Heun at 32
            steps) and the density, efficiency and k̂ by RK4 at 128 steps, as study 27 did. Writes run_<i>.npz and
            run_<i>/ (the averaged head at each checkpoint, ~120 MB a run).
  summary   gathers the 4 run files into scaling.npz and grid.json (``scaling-summary``): what is fetched.

Compared with the runs already made at that scale: cosine (study 27, second-order-v0, α = η = 0, seeds 0 and 1, with
RK4) and VE (study 24, scaling-v1, seed 0, Heun only). Figure ab01 (efficiency and density error by RK4, and the
population error, against width; one line per head and seed), the numbers ``sp…``.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/33_straight_path.py --machine <profile>
    gaia-seismo-jobs submit straight-path-v0 --context --resources
    gaia-seismo-jobs fetch straight-path-v0
    gaia-seismo-jobs figures studies/33_straight_path.py

``run(local=True)``: two toy configurations (``--quick``) and the summary, for tests on the laptop.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "straight-path-v0"
N_RUNS, ACCURATE_STEPS, N_KINDS = 4, 128, 4
STEPS, CHECKPOINTS = 200_000, "10000,30000,100000,200000"
COSINE_RUN, VE_RUN = "second-order-v0", "scaling-v1"
# Training 2.7 ms a step for the score network (study 24): ~9 min; the evaluation with RK4 at 128 steps at four
# checkpoints dominates (study 27: under 2 h). 2 h is the cap. One CPU: the step runs on the GPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "8G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 14}
METRICS = ("efficiency", "density_error", "efficiency_accurate", "density_error_accurate", "k_hat_accurate",
           "population_importance_0.01")


def run(local: bool = False) -> Run:
    gpu, summ = ({}, {}) if local else (GPU, SUMMARY)
    n = 2 if local else N_RUNS
    options = {"grid": "straight", "accurate_steps": ACCURATE_STEPS,
               **({"quick": True} if local else {"steps": STEPS, "checkpoints": CHECKPOINTS})}
    return Run(NAME, (
        Stage("runs", "scaling-run", options, count=n, resources=gpu),
        Stage("summary", "scaling-summary", {"runs_stage": "runs", "n_runs": n}, resources=summ, depends_on=("runs",)),
    ), description="Study 33: the straight path against cosine and VE, its own range and cosine's, two seeds, RK4")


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


def load(summary_dir, keep=lambda g: True, label=None) -> list[dict]:
    """One row per run of a scaling summary (``keep`` selects them): its last checkpoint's metrics by width, median
    over the four kinds."""
    summary_dir = Path(summary_dir)
    if not (summary_dir / "grid.json").exists():
        return []
    grid = json.loads((summary_dir / "grid.json").read_text())["runs"]
    with np.load(summary_dir / "scaling.npz") as f:
        data = {k: f[k] for k in f.files}
    rows = []
    for g in grid:
        if not keep(g):
            continue
        i = g["index"]
        if not np.all(np.isfinite(data[f"{i}/losses"])):       # a diverged run (second-order-v0's cosine seed 1)
            print(f"  ({summary_dir.parent.name} run {i}, seed {g.get('seed')}: diverged, left out)")
            continue
        widths = data[f"{i}/eval_widths"]
        last = int(data[f"{i}/checkpoints"][-1])
        row = {**g, "label": label(g) if label else g["sde"], "widths": widths,
               "ms": 1e3 * float(data[f"{i}/{last}/seconds"]) / last}
        for name in METRICS:
            key = f"{i}/{last}/{name}"
            row[name] = (np.nanmedian(np.asarray(data[key], float).reshape(N_KINDS, len(widths)), 0)
                         if key in data else None)
        rows.append(row)
    return rows


def all_rows(summary_dir) -> list[dict]:
    runs = Path(summary_dir).parents[1]
    straight = load(summary_dir, label=lambda g: "straight" if g.get("range") == "own" else "straight, cosine's range")
    cosine = load(runs / COSINE_RUN / "summary", keep=lambda g: g["alpha"] == 0 and g["eta"] == 0)
    ve = load(runs / VE_RUN / "summary",
              keep=lambda g: g["sde"] == "ve" and g["parameterization"] == "score" and g["alpha"] == 0)
    return straight + cosine + ve


def summarize(rows) -> list[dict]:
    """Per head: the mean over seeds at width 10⁻³ of each measure, and the seeds' count."""
    out = []
    for label in dict.fromkeys(r["label"] for r in rows):
        group = [r for r in rows if r["label"] == label]
        milli = int(np.argmin(np.abs(group[0]["widths"] + 3.0)))
        entry = {"label": label, "n": len(group), "ms": float(np.mean([r["ms"] for r in group]))}
        for name in METRICS:
            v = [r[name][milli] for r in group if r[name] is not None]
            entry[name] = float(np.mean(v)) if v else float("nan")
        out.append(entry)
    return out


def figure(rows, support):
    import matplotlib.pyplot as plt
    colors = {"straight": support.COLORS[1], "straight, cosine's range": support.COLORS[2], "cosine": support.COLORS[0],
              "ve": support.COLORS[3]}
    panels = (("efficiency_accurate", "efficiency (RK4 128)", "linear"),
              ("density_error_accurate", "density error (RK4) [nat]", "log"),
              ("population_importance_0.01", "population error", "log"))
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        seen = set()
        for r in rows:
            for ax, (name, ylabel, scale) in zip(axes, panels, strict=True):
                if r[name] is None:
                    continue
                ax.plot(10.0 ** r["widths"], r[name], color=colors.get(r["label"], "0.5"), lw=3, marker="o",
                        ls="-" if r.get("seed", 0) == 0 else "--",
                        label=r["label"] if (r["label"] not in seen and name == "population_importance_0.01") else None)
                ax.set(xscale="log", yscale=scale, xlabel="posterior width", ylabel=ylabel)
            seen.add(r["label"])
        axes[0].set_ylim(0, 1.02)
        axes[2].legend(frameon=False, title="dashed: seed 1")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ab01_straight_path.pdf")
        plt.close(fig)


def numbers(summary) -> dict:
    words = {"straight": "Straight", "straight, cosine's range": "StraightMatched", "cosine": "Cosine", "ve": "Ve"}
    num = {}
    for e in summary:
        w = words[e["label"]]
        num.update({f"sp{w}EffMilli": f"{e['efficiency']:.2f}", f"sp{w}PopMilli": f"{e['population_importance_0.01']:.3f}",
                    f"sp{w}Ms": f"{e['ms']:.1f}"})
        if np.isfinite(e["efficiency_accurate"]):
            num.update({f"sp{w}EffAccurateMilli": f"{e['efficiency_accurate']:.2f}",
                        f"sp{w}DensityAccurateMilli": f"{e['density_error_accurate']:.2f}"})
    return num


def figures(summary_dir, write_numbers: bool = True):
    rows = all_rows(summary_dir)
    summary = summarize(rows)
    print(f"{'head':26s} {'seeds':>5s} {'eff H32':>8s} {'eff RK4':>8s} {'dens RK4':>9s} {'pop err':>8s} {'ms/step':>8s}"
          "   (width 10⁻³)")
    for e in summary:
        print(f"{e['label']:26s} {e['n']:5d} {e['efficiency']:8.2f} {e['efficiency_accurate']:8.2f} "
              f"{e['density_error_accurate']:9.3f} {e['population_importance_0.01']:8.3f} {e['ms']:8.1f}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure(rows, support)
        if write_numbers:
            support.replace_numbers("sp", numbers(summary))
    return summary
