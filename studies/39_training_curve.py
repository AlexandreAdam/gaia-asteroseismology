"""
Study 39: is the head undertrained or too small? Study 35's diagnostic along a training run (T1.3; lab notebook A32).

Study 35 found study 32's head (5 × 10⁴ steps) centred on the exact posterior but too broad by about 1.6 and with a
density off by tens of nats on the detected stars whose line it can resolve, and could not tell short training from
too little capacity. The same 24 detected stars (study 35's seeds), against each of the run's five checkpoints
(1, 2, 3, 4 and 5 × 10⁴ steps; constant learning rate, the weights' power-law average saved, so every checkpoint is a
model in its own right):

* **the exact posterior**, once per star, by the ensemble on the exact likelihood with the heavy-tailed (Cauchy)
  outlier component (``amortized.exact.OUTLIER_DOF``), 32 walkers × 1000 steps (200 discarded), thinned to its
  autocorrelation time for the distribution tests;
* **the head at each checkpoint**, 256 draws and their density under three solvers of the probability-flow ODE: RK4 at
  512 steps (the reference), RK4 at 128 (study 35's) and Heun at 32; the draws of every solver from the same noise, so
  that their difference is the integration's error alone. A model is judged at the reference, so that none is ruled
  out by too coarse an integration;
* **measured**: the width ratio, the offset, the density error and the importance efficiency (study 35); PQMass's χ²
  between the head's draws and the thinned exact chain (32 cells; χ² ≈ 31 for a head that matches); MIRA's score over
  stars from the truths alone (2/3 for a calibrated head; ``validation.distribution_tests``); and each solver's error
  against the reference.

**The reading.** Over the resolvable stars (exact ν_c width ≥ 2 × 10⁻³ in φ, the likelihood's test passed): if the width
ratio, the density error and PQMass's χ² still fall steeply between 3 and 5 × 10⁴ steps, the head is undertrained and E4's
2 × 10⁵ steps are the fix; if they have flattened, the limit is the head's capacity, to change before E4 (a wider head,
or a finer coordinate for ν_c); study 40 then sweeps the capacity.

On the cluster's GPUs, reading study 32's raw model (seed 0) training directory from its run folder:

  stars     one array of 24 tasks (``checkpoint-weights``): index k takes study 35's detected star k, its exact chain
            and the five checkpoints under the three solvers. Writes star_<k>.npz (~0.4 MB: the measures, the heads'
            draws for MIRA, the thinned chain).
  summary   the 24 files into stars.npz (``detected-weights-summary``): what is fetched.

Figure ah01 and the numbers ``tc…``.

Usage (Alexandre submits; needs input-ablation-v0's raw/model_00/ checkpoints on ceph):

    gaia-seismo-jobs plan studies/39_training_curve.py --machine <profile>
    gaia-seismo-jobs submit training-curve-v0 --context --resources
    gaia-seismo-jobs fetch training-curve-v0
    gaia-seismo-jobs figures studies/39_training_curve.py

``run(local=True)``: two stars, tiny sizes, a local model with two checkpoints (tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "training-curve-v0"
N_STARS = 24
SOLVERS = "rk4:512,rk4:128,heun:32"         # the first is the reference
OPTIONS = {"source_run": "input-ablation-v0", "model_stage": "raw", "model_index": 0, "checkpoints": "1,2,3,4,5",
           "solvers": SOLVERS, "n_stars": N_STARS, "n_candidates": 1500, "n_head": 256, "n_walkers": 32,
           "n_steps": 1000, "n_burn": 200, "n_refs": 32}
TINY = {**OPTIONS, "checkpoints": "1,2", "solvers": "rk4:8,heun:4", "n_stars": 2, "n_candidates": 120,
        "n_positions": 200, "n_head": 64, "n_walkers": 8, "n_steps": 40, "n_burn": 10, "n_refs": 8}
# A star: the exact chain (32 walkers × 1000 steps, about 25 min at study 35's 10 min for 400) and five checkpoints ×
# three solvers of 256 draws and densities (RK4 at 512 steps, the costliest, ~1 min a checkpoint): ~35 min; 2 h is
# the cap. One CPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
HEAD_LIMIT = 2e-3          # in φ: twice the head's known limit of resolution (study 35's split)
DELTA_PASS = 7.5           # the likelihood's own test: χ²₅'s 99th percentile, halved


def run(local: bool = False) -> Run:
    opts = TINY if local else OPTIONS
    return Run(NAME, (
        Stage("stars", "checkpoint-weights", opts, count=opts["n_stars"], resources={} if local else GPU),
        Stage("summary", "detected-weights-summary", {"stars_stage": "stars", "n_stars": opts["n_stars"]},
              resources={} if local else SUMMARY, depends_on=("stars",)),
    ), description="Study 39: study 35's detected stars against every checkpoint of study 32's head, three solvers")


def load(summary_dir) -> list[dict]:
    with np.load(Path(summary_dir) / "stars.npz") as f:
        data = {k: f[k] for k in f.files}
    stars = sorted({int(k.split("/")[0]) for k in data})
    rows = []
    for k in stars:
        r = {name.split("/", 1)[1]: v for name, v in data.items() if name.startswith(f"{k}/")}
        rows.append({n: (v.item() if np.ndim(v) == 0 else np.asarray(v)) for n, v in r.items()})
    return rows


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


def resolvable(rows) -> np.ndarray:
    """The stars whose ν_c the head can resolve and whose likelihood passes its own test (study 35's split)."""
    return np.array([r["width"][1] >= HEAD_LIMIT and r["delta"] < DELTA_PASS for r in rows])


def curves(rows) -> dict:
    """Per checkpoint and solver (C, S): medians over the resolvable stars, MIRA over them, and its control."""
    from gaia_asteroseismology.validation.distribution_tests import mira
    keep = resolvable(rows)
    sel = [r for r, k in zip(rows, keep) if k] or rows
    stack = {name: np.array([r[name] for r in sel]) for name in
             ("width_ratio", "density_error", "efficiency", "pqm_chi2", "pqm_p", "path_error", "logq_error")}
    out = {"steps": np.asarray(rows[0]["steps"]), "solvers": [str(s) for s in rows[0]["solvers"]],
           "stars": len(sel), "width_ratio": np.median(np.median(stack["width_ratio"], axis=-1), axis=0)}
    for name in ("density_error", "efficiency", "pqm_chi2", "pqm_p", "path_error", "logq_error"):
        out[name] = np.median(stack[name], axis=0)
    truth = np.array([r["true_phi"] for r in sel])
    heads = np.array([r["head_phi"] for r in sel])                         # (L, C, S, N, d)
    rng = np.random.default_rng(39)
    n_c, n_s = heads.shape[1:3]
    out["mira"], out["mira_err"] = np.empty((n_c, n_s)), np.empty((n_c, n_s))
    for c in range(n_c):
        for s in range(n_s):
            draws = heads[:, c, s]
            ok = np.all(np.isfinite(draws), axis=(1, 2))
            out["mira"][c, s], out["mira_err"][c, s] = mira(truth[ok], draws[ok], rng=rng)
    n = min(len(r["chain_phi"]) for r in sel)
    out["mira_exact"] = mira(truth, np.array([r["chain_phi"][:n] for r in sel]), rng=rng)
    return out


def numbers(rows, cur) -> dict:
    ref = 0                                                                  # the reference solver
    last, mid = -1, len(cur["steps"]) // 2
    tau = np.array([r["tau"] for r in rows])
    return {"tcStars": str(len(rows)), "tcResolvable": str(cur["stars"]),
            "tcTauMedian": f"{np.median(tau):.0f}",
            "tcRatioFirst": f"{cur['width_ratio'][0, ref]:.2f}", "tcRatioMid": f"{cur['width_ratio'][mid, ref]:.2f}",
            "tcRatioLast": f"{cur['width_ratio'][last, ref]:.2f}",
            "tcDensityFirst": f"{cur['density_error'][0, ref]:.0f}",
            "tcDensityMid": f"{cur['density_error'][mid, ref]:.0f}",
            "tcDensityLast": f"{cur['density_error'][last, ref]:.0f}",
            "tcEffFirst": f"{cur['efficiency'][0, ref]:.3f}", "tcEffLast": f"{cur['efficiency'][last, ref]:.3f}",
            "tcChiFirst": f"{cur['pqm_chi2'][0, ref]:.0f}", "tcChiLast": f"{cur['pqm_chi2'][last, ref]:.0f}",
            "tcMiraFirst": f"{cur['mira'][0, ref]:.3f}", "tcMiraLast": f"{cur['mira'][last, ref]:.3f}",
            "tcMiraErr": f"{cur['mira_err'][last, ref]:.3f}", "tcMiraExact": f"{cur['mira_exact'][0]:.3f}",
            "tcPathErrorCheap": f"{cur['path_error'][last, -1]:.2f}",
            "tcLogqErrorCheap": f"{cur['logq_error'][last, -1]:.1f}"}


def figure(cur, support):
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.validation.distribution_tests import mira_expected
    steps = cur["steps"] / 1e4
    panels = (("width_ratio", "head width / exact", 1.0), ("density_error", "density error [nats]", 0.0),
              ("efficiency", "importance efficiency", 1.0), ("pqm_chi2", r"PQMass $\chi^2$", 31.0),
              ("mira", "MIRA score", mira_expected(256)))
    styles = ("-", "--", ":")
    with plt.rc_context({"font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "legend.fontsize": 15}):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5))
        for ax, (key, label, target) in zip(axes, panels):
            for s, name in enumerate(cur["solvers"]):
                method, n = name.split(":")
                ax.plot(steps, cur[key][:, s], styles[s % 3], marker="o", lw=3, color=support.COLORS[s],
                        label=f"{method.upper() if method == 'rk4' else method.capitalize()} {n}")
            ax.axhline(target, color="k", lw=1.5, ls=":")
            ax.set(xlabel=r"training steps [$10^4$]", ylabel=label)
        axes[2].set_yscale("log")
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ah01_training_curve.pdf")
        plt.close(fig)


def figures(summary_dir, write_numbers: bool = True):
    rows = load(summary_dir)
    cur = curves(rows)
    for c, step in enumerate(cur["steps"]):
        print(f"step {step:7d}  " + "  ".join(
            f"{name}: ratio {cur['width_ratio'][c, s]:.2f} dens {cur['density_error'][c, s]:.1f} "
            f"eff {cur['efficiency'][c, s]:.3f} χ² {cur['pqm_chi2'][c, s]:.0f} mira {cur['mira'][c, s]:.3f}"
            for s, name in enumerate(cur["solvers"])))
    num = numbers(rows, cur)
    for k, v in num.items():
        print(f"{k:20s} {v}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure(cur, support)
        if write_numbers:
            support.replace_numbers("tc", num)
    return rows, cur


if __name__ == "__main__":
    figures(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "runs" / NAME
            / "summary")
