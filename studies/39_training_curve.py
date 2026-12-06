"""
Study 39: how the head improves along a long training (T1.3f; lab notebook A32).

Study 35 found study 32's head (5 × 10⁴ steps) centred on the exact posterior but too broad by about 1.6 and with a
density off by tens of nats on the detected stars whose line it can resolve. A diffusion head must be trained long, to
about 5 × 10⁵ steps, even when its loss is flat: the low noise levels, which the detected stars' narrow posteriors
need, are learned last and barely move the averaged loss (study 32's validation loss was flat from 3 × 10⁴ steps while
a star's density error kept falling, A32). So the question is not "undertrained or too small" from a short run, but how
the head's measures fall over a long one, and where they end.

v0 (run on the laptop, A32) took study 32's five checkpoints (1–5 × 10⁴ steps). v1 trains E4's configuration (the
default training configuration, the soft prior and the colour from T_eff, the straight path, T1's domain, the
one-mode slice) to 5 × 10⁵ steps, and diagnoses it at six checkpoints, 0.25, 0.5, 1, 2, 3.5 and 5 × 10⁵ steps (the
weights' power-law average: each checkpoint a model in its own right). It doubles as E4's first training. Beside it,
one arm ablates the **encoder's capacity**: the same model and training with the encoder twice as wide (256 against
128, 3.3 M parameters against 0.84 M; the head, 4.9 M, unchanged). A summary that loses information makes the head too
broad but centred and calibrated, as study 35 saw, and longer training cannot tell that from a head still learning;
only a larger encoder under the same training can. For 24 detected stars of the validation split, drawn as the head
is trained (the same stars for both arms):

* **the exact posterior**, once per star, by the ensemble on the exact likelihood with the heavy-tailed (Cauchy)
  outlier component (``instrument_model.OUTLIER_DOF``), 32 walkers × 1000 steps (200 discarded), thinned to its
  autocorrelation time for the distribution tests;
* **the head at each checkpoint**, 256 draws and their density under three solvers of the probability-flow ODE: RK4 at
  512 steps (the reference), RK4 at 128 and Heun at 32; the draws of every solver from the same noise, so that their
  difference is the integration's error alone. A model is judged at the reference, so that none is ruled out by too
  coarse an integration;
* **measured**: the width ratio, the offset, the density error and the importance efficiency (study 35); PQMass's χ²
  between the head's draws and the thinned exact chain (32 cells; χ² ≈ 31 for a head that matches); MIRA's score over
  stars from the truths alone (2/3 for a calibrated head; ``validation.distribution_tests``); each solver's error
  against the reference; and, from the training, the validation loss at six fixed noise levels.

On the cluster, for each arm (the wide encoder's stages suffixed "-wide"):

  train     one task (``train-posterior``): E4's configuration, 5 × 10⁵ steps (about 0.055 s a step with the
            loader keeping up: ~8 h), checkpoints every 2.5 × 10⁴ steps with the validation loss overall and at six
            noise levels, the post-hoc snapshots; library and validation set from m10-heldout-v2. 1 A100, 12 loader
            workers on 13 CPUs, 24 GB, 12 h (the training stops at 11 h 20 min and is resumed by ``resubmit`` if it
            must). Writes model_00/ (~20 checkpoints and ~80 snapshots of ~23 MB: ~2.5 GB) and model_00.eqx.
            The wide encoder's step is about three times longer (the encoder dominates a step's FLOPs: ~0.15 s,
            ~21 h): 24 h asked, stopping itself at 23 h 20 min.
  stars     one array of 24 tasks (``checkpoint-weights``), after train: index k takes detected star k, its exact
            chain and the six checkpoints under the three solvers. 1 A100, 1 CPU, 16 GB, 2 h (~40 min). Writes
            star_<k>.npz (~0.5 MB).
  summary   the 24 files into stars.npz (``detected-weights-summary``): what is fetched, with model_00/validation.json.

Figures ah01 (the default arm under the three solvers), ah02 (its loss per noise level), ah03 (the two
encoders at the reference solver) and the numbers ``tc…`` (``tcWide…`` for the wide encoder).

Usage (Alexandre submits; needs m10-heldout-v2 on ceph, drawn from the soft prior):

    gaia-seismo-jobs plan studies/39_training_curve.py --machine <profile>
    gaia-seismo-jobs submit training-curve-v1 --context --resources
    gaia-seismo-jobs fetch training-curve-v1
    gaia-seismo-jobs figures studies/39_training_curve.py

``run(local=True)``: a tiny model trained for a few steps on the laptop, two stars (tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "training-curve-v1"
N_STARS = 24
STEPS, CHECKPOINT_EVERY = 500_000, 25_000
AT_STEPS = "25000,50000,100000,200000,350000,500000"
SOLVERS = "rk4:512,rk4:128,heun:32"         # the first is the reference
TRAIN = {"prior": "t1-v1", "source_run": "m10-heldout-v2", "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "domain": "t1-box",
         "max_minutes": 680.0}
TINY_TRAIN = {"prior": "t1-v1", "source_run": "", "library_stage": "", "validation_stage": "", "steps": 8, "checkpoint_every": 4,
              "batch": 4, "n_workers": 0, "head_width": 16, "head_blocks": 1, "encoder_width": 16, "encoder_depth": 1,
              "encoder_heads": 2, "summary": 8, "warmup": 2, "no_posthoc": True, "domain": "t1-box"}
STARS = {"prior": "t1-v1", "source_run": NAME, "model_stage": "train", "model_index": 0, "at_steps": AT_STEPS, "solvers": SOLVERS,
         "n_stars": N_STARS, "n_candidates": 1500, "n_head": 256, "n_walkers": 32, "n_steps": 1000, "n_burn": 200,
         "n_refs": 32, "edges": "soft", "colour_from_teff": True}
WIDE = {"encoder_width": 256}                # the encoder's capacity arm (heads 4: 64 per head)
TINY_WIDE = {"encoder_width": 32}
ARMS = ("", "-wide")
TINY_STARS = {**STARS, "at_steps": "4,8", "solvers": "rk4:8,heun:4", "n_stars": 2, "n_candidates": 120,
              "n_positions": 200, "n_head": 64, "n_walkers": 8, "n_steps": 40, "n_burn": 10, "n_refs": 8}
# Training: 0.054–0.061 s a step in study 32 (the loader keeping up with 12 workers): 5 × 10⁵ steps in ~8 h, the
# checkpoints' validation passes a few minutes more; 12 h asked, the training stopping itself at 680 min.
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "12:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
TRAIN_WIDE_GPU = {**TRAIN_GPU, "time": "24:00:00"}
# A star: the exact chain (32 walkers × 1000 steps, ~25 min) and six checkpoints × three solvers of 256 draws and
# densities (RK4 at 512 steps the costliest, ~1 min a checkpoint): ~40 min; 2 h is the cap. One CPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
HEAD_LIMIT = 2e-3          # in φ: twice the head's known limit of resolution (study 35's split)
DELTA_PASS = 7.5           # the likelihood's own test: χ²₅'s 99th percentile, halved


def run(local: bool = False) -> Run:
    train, stars = (TINY_TRAIN, TINY_STARS) if local else (TRAIN, STARS)
    stages = []
    for arm in ARMS:
        opts = {**train, **(TINY_WIDE if local else WIDE)} if arm else train
        if arm and not local:
            opts["max_minutes"] = 1400.0
        res = {} if local else (TRAIN_WIDE_GPU if arm else TRAIN_GPU)
        stages += [
            Stage(f"train{arm}", "train-posterior", opts, resources=res),
            Stage(f"stars{arm}", "checkpoint-weights", {**stars, "model_stage": f"train{arm}"}, count=stars["n_stars"],
                  resources={} if local else GPU, depends_on=(f"train{arm}",)),
            Stage(f"summary{arm}", "detected-weights-summary",
                  {"stars_stage": f"stars{arm}", "n_stars": stars["n_stars"],
                   "copy": f"train{arm}/model_00/validation.json"},
                  resources={} if local else SUMMARY, depends_on=(f"stars{arm}",))]
    return Run(NAME, tuple(stages), description="Study 39: E4's head trained to 5e5 steps, and with an encoder twice "
               "as wide; detected stars against six checkpoints, three solvers")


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


def numbers_wide(rows, cur, rows_w, cur_w) -> dict:
    """The wide encoder at the reference solver, and paired with the default arm star by star at the last checkpoint."""
    keep = resolvable(rows) & resolvable(rows_w)
    dens = np.array([r["density_error"][-1, 0] for r in rows])[keep]
    dens_w = np.array([r["density_error"][-1, 0] for r in rows_w])[keep]
    return {"tcWideRatioLast": f"{cur_w['width_ratio'][-1, 0]:.2f}",
            "tcWideDensityLast": f"{cur_w['density_error'][-1, 0]:.0f}",
            "tcWideEffLast": f"{cur_w['efficiency'][-1, 0]:.3f}", "tcWideChiLast": f"{cur_w['pqm_chi2'][-1, 0]:.0f}",
            "tcWideMiraLast": f"{cur_w['mira'][-1, 0]:.3f}",
            "tcWideDensityPaired": f"{np.median(dens_w / dens):.2f}" if keep.any() else "nan",
            "tcWideBetter": f"{100 * np.mean(dens_w < dens):.0f}" if keep.any() else "nan"}


PANELS = (("width_ratio", "head width / exact", 1.0), ("density_error", "density error [nats]", 0.0),
          ("efficiency", "importance efficiency", 1.0), ("pqm_chi2", r"PQMass $\chi^2$", 31.0), ("mira", "MIRA score", None))
BIG_STYLE = {"font.size": 19, "axes.labelsize": 22, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18}


def step_axis(ax, steps):
    """A log axis of training steps (``steps`` in 10⁴): a tick per checkpoint, labelled "25k", "500k", …, a label
    left out where it would crowd the previous one (closer than 0.25 dex), no minor ticks."""
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_xticks(steps)
    labels, last = [], None
    for s in steps:
        show = last is None or np.log10(s / last) >= 0.25
        labels.append(f"{s * 10:g}k" if show else "")
        last = s if show else last
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("training steps")


def finish_panel(ax, key, steps):
    step_axis(ax, steps)
    if key == "mira":                                  # 2/3 if calibrated, ½ at worst: wide enough to show it flat
        ax.set_ylim(0.55, 0.75)
    if key == "efficiency":
        ax.set_yscale("log")


def figure_arms(cur, cur_w, support):
    """The two encoders at the reference solver, the measures against the training step."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.validation.distribution_tests import mira_expected
    with plt.rc_context(BIG_STYLE):
        fig, grid = plt.subplots(2, 3, figsize=(17, 10.5))
        axes = grid.ravel()
        for ax, (key, label, target) in zip(axes, PANELS):
            for c, (k, name) in enumerate(((cur, "encoder 128"), (cur_w, "encoder 256"))):
                ax.plot(k["steps"] / 1e4, k[key][:, 0], marker="o", lw=3, color=support.COLORS[c], label=name)
            ax.axhline(mira_expected(256) if target is None else target, color="k", lw=1.5, ls=":")
            ax.set_ylabel(label)
            finish_panel(ax, key, cur["steps"] / 1e4)
        handles, names = axes[0].get_legend_handles_labels()
        axes[5].axis("off")
        axes[5].legend(handles, names, frameon=False, loc="center", fontsize=22)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ah03_encoder_width.pdf")
        plt.close(fig)


def figure(cur, support):
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.validation.distribution_tests import mira_expected
    steps = cur["steps"] / 1e4                                          # log-spaced: a log axis
    panels = (("width_ratio", "head width / exact", 1.0), ("density_error", "density error [nats]", 0.0),
              ("efficiency", "importance efficiency", 1.0), ("pqm_chi2", r"PQMass $\chi^2$", 31.0),
              ("mira", "MIRA score", mira_expected(256)))
    styles = ("-", "--", ":")
    with plt.rc_context(BIG_STYLE):
        fig, grid = plt.subplots(2, 3, figsize=(17, 10.5))
        axes = grid.ravel()
        for ax, (key, label, target) in zip(axes, panels):
            for s, name in enumerate(cur["solvers"]):
                method, n = name.split(":")
                ax.plot(steps, cur[key][:, s], styles[s % 3], marker="o", lw=3, color=support.COLORS[s],
                        label=f"{method.upper() if method == 'rk4' else method.capitalize()} {n}")
            ax.axhline(target, color="k", lw=1.5, ls=":")
            ax.set_ylabel(label)
            finish_panel(ax, key, steps)
        handles, names = axes[0].get_legend_handles_labels()
        axes[5].axis("off")
        axes[5].legend(handles, names, frameon=False, loc="center", fontsize=22)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ah01_training_curve.pdf")
        plt.close(fig)


def figure_noise(history, support):
    """The validation loss at each fixed noise level against the training step, relative to its first checkpoint."""
    import matplotlib.pyplot as plt
    rec = [h for h in history if h.get("validation_by_noise")]
    if not rec:
        return
    steps = np.array([h["step"] for h in rec]) / 1e4
    lam = rec[0]["validation_by_noise"]["log_snr"]
    loss = np.array([h["validation_by_noise"]["loss"] for h in rec])
    with plt.rc_context({"font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "legend.fontsize": 14}):
        fig, ax = plt.subplots(figsize=(8, 5.5))
        colors = plt.get_cmap("magma")(np.linspace(0.1, 0.85, len(lam)))
        for j, (l, c) in enumerate(zip(lam, colors)):
            ax.plot(steps, loss[:, j] / loss[0, j], lw=3, color=c, label=rf"$\lambda={l:.1f}$")
        ax.set_ylabel("validation loss / first")
        step_axis(ax, steps[np.isin(steps, [2.5, 5, 10, 20, 35, 50])] if len(steps) > 6 else steps)
        ax.legend(frameon=False, ncol=2, title=r"noise level (high $\lambda$: low noise)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ah02_noise_levels.pdf")
        plt.close(fig)


def figure_stars(rows, support, k: int = 4):
    """Figure ah04: k resolvable stars at the last checkpoint (the reference solver), the head's draws against the
    exact posterior (drawn by the v2 study's ``draw_stars``)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tc2", Path(__file__).parent / "39_training_curve_v2.py")
    tc2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc2)
    keep = np.flatnonzero(resolvable(rows))
    snr = np.array([rows[i]["snr"] for i in keep])
    cases = []
    for j in tc2.pick_by_snr(snr, k):
        r = rows[keep[j]]
        cases.append({"head": r["head_phi"][-1, 0], "chain": r["chain_phi"], "truth": r["true_phi"],
                      "title": rf"$A/\tilde\sigma={r['snr']:.0f}$, efficiency {r['efficiency'][-1, 0]:.2f}, "
                               rf"{int(r['steps'][-1]) / 1e3:g}k steps"})
    tc2.draw_stars(cases, support.FIGURES / "ah04_posterior_stars.pdf", support.COLORS)


def figures(summary_dir, write_numbers: bool = True):
    import json
    rows = load(summary_dir)
    wide_dir = Path(summary_dir).parent / "summary-wide"
    rows_w = load(wide_dir) if (wide_dir / "stars.npz").exists() else None
    cur_w = curves(rows_w) if rows_w else None
    record = Path(summary_dir) / "validation.json"
    history = json.loads(record.read_text()) if record.exists() else []
    cur = curves(rows)
    for c, step in enumerate(cur["steps"]):
        print(f"step {step:7d}  " + "  ".join(
            f"{name}: ratio {cur['width_ratio'][c, s]:.2f} dens {cur['density_error'][c, s]:.1f} "
            f"eff {cur['efficiency'][c, s]:.3f} χ² {cur['pqm_chi2'][c, s]:.0f} mira {cur['mira'][c, s]:.3f}"
            for s, name in enumerate(cur["solvers"])))
    num = numbers(rows, cur)
    if cur_w is not None:
        num.update(numbers_wide(rows, cur, rows_w, cur_w))
    for k, v in num.items():
        print(f"{k:20s} {v}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure(cur, support)
        figure_noise(history, support)
        figure_stars(rows, support)
        if cur_w is not None:
            figure_arms(cur, cur_w, support)
        if write_numbers:
            support.replace_numbers("tc", num)
    return rows, cur, cur_w


if __name__ == "__main__":
    figures(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "runs" / NAME
            / "summary")
