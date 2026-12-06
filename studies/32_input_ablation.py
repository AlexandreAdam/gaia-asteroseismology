"""
Study 32: should the encoder read its rows as a Z score through the outlier mixture, and should the head see the star's
context directly? (M10, T1.3b; lab notebook A29, "Study 32".)

The head has to learn what an outlier is from raw relative fluxes, and it reads the star's measured properties (G,
colour, L, T_eff, the amplitude scale) only through the encoder's summary. The design of A29 gives the encoder each row
as its Z score through a per-star, per-band marginal outlier mixture with its outlier responsibility (the mixture's
centre and scale moving to the star's context), and the head a skip of the context. This ablation trains the posterior
on the one-mode slice in four arms, on the cluster's A100s:

  raw, raw-skip, mix, mix-skip   one array of 2 tasks each (``train-posterior``; seeds by index): the encoder's inputs
            "raw" (today's) or "mixture", without or with a skip of 32 numbers; the default configuration otherwise
            (encoder width 128, depth 4; score head width 512, cosine SDE, first order; batches of 256), 5 × 10⁴ steps
            on the stream of the calibrated preset (the simulator's outliers at its rate), from the epoch library of
            m10-heldout-v0, 12 loader workers on 13 CPUs; the validation loss on 8 batches of m10-heldout-v0's
            one-mode validation set at each of 5 checkpoints; no post-hoc snapshots (an ablation needs none).
            Checkpoints in model_<i>/ (5 × ~15 MB and the optimizer), the exported model_<i>.eqx.
  check-raw, …, check-mix-skip   one array of 2 tasks each (``posterior-check``): each trained model on the same 256
            fresh validation stars (validation split of the library, fixed seed): 128 draws and their density by RK4
            at 128 steps, the exact likelihood at each draw (the outlier mixture by EM, width max(10 σ, 0.1)), the
            efficiency ε and k̂ per star, and the truth's rank among the draws for A, ν_c and Γ. check_<i>.npz (~20 kB).
  summary   the 8 checks into checks.npz and the 8 training histories into summary.json (``check-summary``): what is
            fetched (< 1 MB).

Figures aa01 (efficiency against signal-to-noise, stars with and without outliers, one panel per arm) and aa02 (the
validation loss over training, and the calibration: the share of truths in the central 68 % of the draws), and the
numbers ``iab…``. The Z score is kept if it helps the stars with outliers without hurting the others; the skip if it
helps at equal cost.

Usage (Alexandre submits; needs m10-heldout-v0's library and validation set on ceph):

    gaia-seismo-jobs plan studies/32_input_ablation.py --machine <profile>
    gaia-seismo-jobs submit input-ablation-v0 --context --resources
    gaia-seismo-jobs fetch input-ablation-v0
    gaia-seismo-jobs figures studies/32_input_ablation.py

``run(local=True)``: tiny models, 12 steps, no workers, four stars checked, reading a local held-out run (tests).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "input-ablation-v0"
ARMS = {"raw": ("raw", 0), "raw-skip": ("raw", 32), "mix": ("mixture", 0), "mix-skip": ("mixture", 32)}
SEEDS = 2
STEPS = 50_000
MODEL = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "steps": STEPS, "batch": 256, "n_workers": 12, "sde": "cosine",
         "parameterization": "score", "checkpoint_every": 10_000, "max_minutes": 170.0, "validation_batches": 8,
         "no_posthoc": True}
TINY = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "steps": 12, "batch": 4, "n_workers": 0, "head_width": 16, "head_blocks": 1,
        "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "checkpoint_every": 6,
        "validation_batches": 1, "warmup": 2, "no_posthoc": True}
CHECK = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "n_stars": 256, "n_draws": 128, "chunk": 32, "steps": 128}
TINY_CHECK = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "n_stars": 4, "n_draws": 8, "chunk": 4, "steps": 4}
# Training: ~0.074 s a step with the loader keeping up (the smoke run), ~1 h for 5 × 10⁴ steps; 3 h is the cap.
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "03:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
# The check: 256 stars × 128 draws of the exact likelihood with its EM, in chunks; one CPU.
CHECK_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
             "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
LABELS = {"raw": "raw", "raw-skip": "raw + skip", "mix": "Z score", "mix-skip": "Z score + skip"}
WORDS = {"raw": "Raw", "raw-skip": "RawSkip", "mix": "Mix", "mix-skip": "MixSkip"}      # macro names: no digits
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 15}


def run(local: bool = False) -> Run:
    count = 1 if local else SEEDS
    stages = []
    for arm, (inputs, skip) in ARMS.items():
        options = {**(TINY if local else MODEL), "encoder_inputs": inputs, "skip": skip}
        if local:
            options["validation_stage"] = "validation-one-mode"
        stages.append(Stage(arm, "train-posterior", options, count=count, resources={} if local else TRAIN_GPU))
    for arm in ARMS:
        stages.append(Stage(f"check-{arm}", "posterior-check", {**(TINY_CHECK if local else CHECK), "model_stage": arm},
                            count=count, resources={} if local else CHECK_GPU, depends_on=(arm,)))
    checks = [f"check-{a}" for a in ARMS]
    stages.append(Stage("summary", "check-summary", {"stages": ",".join(checks), "counts": ",".join([str(count)] * 4),
                                                     "train_stages": ",".join(ARMS)},
                        resources={} if local else SUMMARY, depends_on=tuple(checks)))
    return Run(NAME, tuple(stages), description="Study 32: the encoder's inputs (raw or a Z score through the outlier "
                                                "mixture) and a skip of the context into the head, an ablation")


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


def load(summary_dir) -> dict:
    """Per arm, the checks of its seeds concatenated (efficiency, k̂, ranks, outliers, rows, snr) and the training
    histories."""
    summary_dir = Path(summary_dir)
    with np.load(summary_dir / "checks.npz") as f:
        data = {k: f[k] for k in f.files}
    histories = json.loads((summary_dir / "summary.json").read_text()) if (summary_dir / "summary.json").exists() else []
    out = {}
    for arm in ARMS:
        keys = sorted({k.rsplit("/", 1)[0] for k in data if k.startswith(f"check-{arm}/")})
        if not keys:
            continue
        out[arm] = {name: np.concatenate([data[f"{k}/{name}"] for k in keys])
                    for name in ("efficiency", "k_hat", "ranks", "outliers", "rows", "snr")}
        out[arm]["histories"] = [h["validation"] for h in histories if h["stage"] == arm]
    return out


def summarize(arms) -> dict:
    """Per arm: the median efficiency and the share with k̂ > 0.7 for stars with and without outliers; the share of
    truths in the central 68 % of the draws (A, ν_c, Γ pooled); the last validation loss (mean over seeds)."""
    out = {}
    for arm, a in arms.items():
        has = a["outliers"] > 0
        row = {}
        for tag, sel in (("clean", ~has), ("outliers", has)):
            row[f"eff_{tag}"] = float(np.median(a["efficiency"][sel])) if sel.any() else float("nan")
            row[f"bad_{tag}"] = float(np.mean(a["k_hat"][sel] > 0.7)) if sel.any() else float("nan")
        row["coverage"] = float(np.mean(np.abs(a["ranks"] - 0.5) < 0.34))
        last = [h[-1]["validation_loss"] for h in a["histories"] if h and h[-1]["validation_loss"] is not None]
        row["val_loss"] = float(np.mean(last)) if last else float("nan")
        row["n_outliers"] = int(has.size and has.sum())
        row["n"] = int(has.size)
        det, faint = a["snr"] > 1, a["snr"] < 0.3              # detected stars, and those whose posterior is the prior
        row["eff_detected"] = float(np.median(a["efficiency"][det])) if det.any() else float("nan")
        row["eff_faint"] = float(np.median(a["efficiency"][faint])) if faint.any() else float("nan")
        row["bad_detected"] = float(np.mean(a["k_hat"][det] > 0.7)) if det.any() else float("nan")
        row["cover_detected"] = (np.mean(np.abs(a["ranks"][det] - 0.5) < 0.34, 0) if det.any()
                                 else np.full(3, np.nan))
        row["out95_detected"] = float(np.mean((a["ranks"][det] < 0.025) | (a["ranks"][det] > 0.975))) \
            if det.any() else float("nan")
        row["n_detected"], row["n_faint"] = int(det.sum()), int(faint.sum())
        finals = [h[-1]["validation_loss"] for h in a["histories"] if h and h[-1]["validation_loss"] is not None]
        row["val_spread"] = float((max(finals) - min(finals)) / 2) if len(finals) > 1 else float("nan")
        out[arm] = row
    return out


def numbers(summary) -> dict:
    num = {}
    for arm, r in summary.items():
        w = WORDS[arm]
        num.update({f"iab{w}EffClean": f"{r['eff_clean']:.2f}", f"iab{w}EffOutliers": f"{r['eff_outliers']:.2f}",
                    f"iab{w}BadClean": f"{100 * r['bad_clean']:.0f}", f"iab{w}BadOutliers": f"{100 * r['bad_outliers']:.0f}",
                    f"iab{w}Coverage": f"{100 * r['coverage']:.0f}", f"iab{w}ValLoss": f"{r['val_loss']:.3f}",
                    f"iab{w}EffDetected": f"{r['eff_detected']:.3f}", f"iab{w}EffFaint": f"{r['eff_faint']:.2f}",
                    f"iab{w}BadDetected": f"{100 * r['bad_detected']:.0f}",
                    f"iab{w}CoverDetectedA": f"{100 * r['cover_detected'][0]:.0f}",
                    f"iab{w}CoverDetectedNu": f"{100 * r['cover_detected'][1]:.0f}",
                    f"iab{w}CoverDetectedGamma": f"{100 * r['cover_detected'][2]:.0f}",
                    f"iab{w}OutDetected": f"{100 * r['out95_detected']:.0f}",
                    f"iab{w}ValSpread": f"{r['val_spread']:.3f}"})
    if summary:
        r = next(iter(summary.values()))
        num.update({"iabStars": str(r["n"]), "iabWithOutliers": str(r["n_outliers"]),
                    "iabDetected": str(r["n_detected"]), "iabFaint": str(r["n_faint"])})
    return num


def figure_efficiency(arms, support):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(arms), figsize=(5 * len(arms), 5), sharey=True, squeeze=False)
        for ax, (arm, a) in zip(axes[0], arms.items(), strict=True):
            has = a["outliers"] > 0
            ax.scatter(a["snr"][~has], a["efficiency"][~has], s=14, color=support.COLORS[0], alpha=0.6, label="clean")
            ax.scatter(a["snr"][has], a["efficiency"][has], s=30, color=support.COLORS[3], alpha=0.9,
                       label="with outliers")
            ax.set(xscale="log", ylim=(0, 1.02), title=LABELS[arm], xlabel=r"$A/\tilde\sigma$")
        axes[0][0].set_ylabel("efficiency")
        axes[0][0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "aa01_input_ablation_efficiency.pdf")
        plt.close(fig)


def figure_training(arms, summary, support):
    import matplotlib.pyplot as plt
    colors = dict(zip(ARMS, support.COLORS, strict=False))
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for arm, a in arms.items():
            for k, h in enumerate(a["histories"]):
                steps = [e["step"] for e in h if e["validation_loss"] is not None]
                loss = [e["validation_loss"] for e in h if e["validation_loss"] is not None]
                axes[0].plot(steps, loss, color=colors[arm], lw=3, ls="-" if k == 0 else "--",
                             label=LABELS[arm] if k == 0 else None)
        axes[0].set(xlabel="step", ylabel="validation loss")
        axes[0].legend(frameon=False)
        names = list(summary)
        x = np.arange(len(names))
        axes[1].bar(x - 0.2, [summary[n]["eff_clean"] for n in names], 0.4, color=support.COLORS[0], label="clean")
        axes[1].bar(x + 0.2, [summary[n]["eff_outliers"] for n in names], 0.4, color=support.COLORS[3],
                    label="with outliers")
        axes[1].set(xticks=x, xticklabels=[LABELS[n] for n in names], ylabel="median efficiency", ylim=(0, 1.05))
        axes[1].tick_params(axis="x", labelrotation=20)
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "aa02_input_ablation_summary.pdf")
        plt.close(fig)


def figures(summary_dir, write_numbers: bool = True):
    arms = load(summary_dir)
    summary = summarize(arms)
    print(f"{'arm':10s} {'eff clean':>9s} {'eff outl.':>9s} {'k̂>0.7 cl.':>10s} {'k̂>0.7 out.':>11s} {'cover68':>8s} "
          f"{'val loss':>9s}")
    for arm, r in summary.items():
        print(f"{arm:10s} {r['eff_clean']:9.2f} {r['eff_outliers']:9.2f} {100 * r['bad_clean']:9.0f}% "
              f"{100 * r['bad_outliers']:10.0f}% {100 * r['coverage']:7.0f}% {r['val_loss']:9.3f}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure_efficiency(arms, support)
        figure_training(arms, summary, support)
        if write_numbers:
            support.replace_numbers("iab", numbers(summary))
    return summary
