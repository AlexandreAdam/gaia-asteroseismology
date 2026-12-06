"""
Study 95: four variants of production's network (lab notebook A54, "Does the network need a different architecture?",
"What study 95 trains").

Study 89 and A54's draws figure showed production's network (study 62: the posterior under the training prior)
failing in two ways: on faint stars its draws spread over the whole prior while the population looks at a narrow
window, and on bright stars its draws are wider than the likelihood's peak. Study 90 (A54, Figure bp06) then showed that
neither longer training nor a finer integration helps: the methods' bias and effective sample are flat from 5 × 10⁵
to 4 × 10⁶ steps; the validation loss per noise level is at the ε loss's floor at low noise from the start (no
structure there to learn) and still learning, slowly, at the alias comb's scale.

Every variant here therefore carries two changes from study 62 (2026-11-30):
  * **the periodogram's peaks** (``--periodogram 8``): the 8 highest peaks of each star's Lomb–Scargle periodogram,
    computed in the network from the rows the likelihood sees, in the encoder's context and straight to the head as
    Fourier features of log ν at scales from 10⁻³ to 1 dex (a student's suggestion: conditioning the head on the
    periodogram improved results dramatically; the comb handed to the network instead of inferred);
  * **less training below the likelihood's structure**, in two versions:
      v1 (``network-variants-v1``, training since 2026-11-30): the "focused" noise sampling (``--time-sampling
      focused``), λ ~ N(1.5, 3²) truncated to the range, a fifth still uniform: 8 % of draws above λ = 7 instead of
      28 %. Kept running (your call) and judged on its results, though a non-uniform draw risks under-training its
      tails (the high-noise start of every trajectory, the low-noise end).
      v2 (``network-variants-v2``, planned, the fallback if v1's networks are poor): study 62's uniform sampling in λ,
      the diffusion's smallest noise raised from 10⁻⁵ to 1.2 × 10⁻⁴ of the prior's width (``--sigma-zero``), so λ runs
      from −4.9 to 9.0 instead of 11.5: 15 % of the draws above λ = 7. The path is the same straight one, only its end
      moved, and the sampler stops at the same end; a bright star's narrowest peak is about ten times wider than the
      residual noise. It reads v1's library and validation set.
Each with study 62's architecture otherwise, its optimizer and checkpointing (so any can be trained on: ``train-more``
stages, ``--init-from``):

  seven-d       production's parameters with only the two changes: the direct comparison with study 62.
  two-d         the head infers only (x, log Δν) = (log ν_c, log c Δν_SR): ``--parameters xd``. The population needs
                nothing else; a smaller target, to be sharper, the rest left to the likelihood (the grid's
                integration, or kernels in the other coordinates).
  pop-two-d     the same, conditioned on a population density in (x, log Δν) (``--population``): its centre and widths
                enter the encoder's context, and training draws them around each star's truth (widths log-uniform,
                0.02–0.2 dex in x and 0.01–0.1 dex in log Δν; ``posterior.draw_population``), so the network learns the
                star's posterior under that population: the guidance learnt, not applied.
  pop-seven-d   production's parameters, conditioned on the population as pop-two-d.

**The v2 stream** (since v1 of this study, 2026-11-30; v0, on study 62's stream, cancelled before it trained): every variant
trains on ``calibrated_v2`` (PLAN T1.19 (b)), the inputs DR4 will give and the rehearsal v1 already gives: each star's
own jitter (10⁻⁴–3 × 10⁻³), its fitted value (to 20 %) folded into the errors as the per-star stage does; each row's
error scattered by 25 % and each star's error curve scaled by 0.5–2; each star's own outlier rate (10⁻³–3 × 10⁻²:
heavy-tailed spikes, mis-calibrated transits, another source's flux); the bad epochs' rows kept; each star's blend from
the physical prior. Not yet in it: the LSP prior's lower edge scaling with ν_max (A61's decision, after December 2:
the 300-day edge stays, the capture flag lists the stars at it), and the blend prior's star counts are provisional
(register row F5). So v1 drew its own validation set on the same stream, and v2 reads it (``SOURCE``):

  library      ``epoch-library``, study 62's (10⁵ positions, the same seed: the same sky and the same lunes). genx,
               1 CPU, 8 GB, 30 min.
  validation   10 tasks (``training-set --preset calibrated_v2 --lsp --g-only``): 10⁴ validation-lune stars each.
               genx, 1 CPU, 8 GB, 30 min.

  <variant>  4 stages, one task each (``train-posterior --template --lsp --g-only``, 5 × 10⁵ steps, checkpoints every 5 × 10⁴,
             post-hoc snapshots every 1.25 × 10⁴, study 62's sizes): 1 A100 80 GB, 25 CPUs (24 loader workers), 48 GB, 24 h,
             stopping itself at 23 h with a checkpoint (``--partial-ok``); a ``resubmit`` continues one that did not end.

Expected about 6 hours each with 24 workers (v1 took 10.7 with 12, waiting 45 % of it), four at once: about 25
A100-hours and 600 CPU-hours (the loaders); worst case 96 A100-hours and 2 400 CPU-hours (the 24-hour limit). 5 × 10⁵ steps (your call, 2026-11-30):
study 90 found production's network as good at 5 × 10⁵ as at 4 × 10⁶ for the law; the checkpoints let any variant be
trained further. On ceph: per variant 10 checkpoints and 40 snapshots of ~25 MB (~1.3 GB) and its exported
``model_00.eqx``; the library (~100 MB) and the validation set (10 shards, ~400 MB).

**The loaders** (v1's measurement, 2026-12-01). v1 ran 12 loader workers on 13 CPUs (A26's sizing for study 62's
stream) and its GPUs waited for batches 45 % of the time: the 7-D variant consumed 3 346 stars a second, so its step asks
for about 6 100 (3 346 / 0.55), while each worker built about 280 (3 346 / 12; the v2 stream's stars, with each star's
jitter, outliers and blend, cost more than the 446 A26 measured on study 62's). The periodogram is not the cause: it runs
in the network on the GPU (the NUFFT, compiled once), and the step took about 0.04 s for 256 stars. About 22 workers keep
up; v2 runs 24 on 25 CPUs (a quarter's margin, A26's rule) with 48 GB (2 GB a worker, as v1), so a training of
5 × 10⁵ steps should take about 6 hours instead of 10.7. Four at once hold 100 cores (the gpu partition's per-user limit is
288); more than the 16 cores an A100 has on its node, so they spread over nodes. Its wait share, in each checkpoint's
record, says whether 24 is enough.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/95_network_variants.py --machine rusty
    gaia-seismo-jobs submit network-variants-v2 --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "network-variants-v2"            # the fallback (module docstring): v1, the "focused" noise sampling, is training
                                        # (submitted from this file at 4125195); v0 (study 62's stream) was cancelled
SOURCE = "network-variants-v1"                          # v1's library and v2 validation set, already on ceph
N_POSITIONS, N_SHARDS, N_PER_SHARD, SEED = 100_000, 10, 10_000, 2026        # study 62's
PRESET = "calibrated_v2"
SIGMA_ZERO = 1.2e-4             # the diffusion's smallest noise: λ up to 9.0 (study 62: 10⁻⁵, λ up to 11.5)
STEPS, CHECKPOINT_EVERY, SNAPSHOT_EVERY = 500_000, 50_000, 12_500
N_WORKERS = 24     # v1's 12 kept the GPU waiting 45 % of the time (module docstring, "The loaders")
MODEL = {"prior": "t1-v1", "template": True, "lsp": True, "g_only": True}
MODEL_SET = {"lsp": True, "g_only": True, "prior": "t1-v1"}               # training-set's options (the template is its default)
TRAIN = {**MODEL, "source_run": SOURCE, "library_stage": "library", "validation_stage": "validation", "preset": PRESET,
         "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "snapshot_every": SNAPSHOT_EVERY, "domain": "t1-box",
         "max_minutes": 1380.0, "partial_ok": True, "periodogram": 8, "sigma_zero": SIGMA_ZERO,
         "n_workers": N_WORKERS}
VARIANTS = {"seven-d": {}, "two-d": {"parameters": "xd"}, "pop-two-d": {"parameters": "xd", "population": True},
            "pop-seven-d": {"population": True}}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": N_WORKERS + 1, "mem": "48G",
             "time": "24:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    own = SOURCE == NAME                       # the data drawn in this run, or read from the run that drew them
    data = (Stage("library", "epoch-library", {"n_positions": N_POSITIONS, "seed": SEED}, resources=GENX),
            Stage("validation", "training-set", {"n_stars": N_PER_SHARD, "seed": SEED + 101, "split": "validation",
                                                 "library_stage": "library", "preset": PRESET, **MODEL_SET},
                  count=N_SHARDS, resources=GENX, depends_on=("library",))) if own else ()
    return Run(NAME, data + tuple(Stage(name, "train-posterior", {**TRAIN, **opts}, resources=TRAIN_GPU,
                                        depends_on=("library", "validation") if own else ())
                                  for name, opts in VARIANTS.items()),
               description="Study 95: production's network with the periodogram's peaks and the noise range ending "
                                       "where the likelihood's structure does; as a 2-D head; conditioned on the "
                                       "population (2-D, 7-D)")


VARIANT_LABELS = {"seven-d": "7-D", "two-d": "2-D", "pop-two-d": "2-D, population", "pop-seven-d": "7-D, population"}
PRODUCTION_HEAD = "template-head-lsp-gband-v0/train"                 # study 62's, for the 7-D comparison


def read_training(run: str = SOURCE, write: bool = True) -> dict:
    """bp11 and numbers ``nvt``: v1's training, from each variant's validation record (every 5 × 10⁴ steps). Left:
    each variant's validation loss less its value at the first checkpoint (the losses of different parameter sets
    and conditionings are not comparable, their progress is); right: the 7-D variant's loss by noise level at 5 × 10⁵
    steps against study 62's at the same step (different validation streams, v2's and v1's, and noise samplings: a
    rough comparison; the gold stars are the test, study 99)."""
    import json

    import matplotlib.pyplot as plt
    import study_support as support
    base = support.DATA / "runs" / run
    curves, nums = {}, {}
    for v, label in VARIANT_LABELS.items():
        f = base / v / "model_00" / "validation.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text())
        done = json.loads((base / v / "done" / "0.json").read_text())["result"]
        curves[v] = h
        w = "".join(p.capitalize() for p in v.split("-"))
        nums.update({f"nvt{w}Loss": f"{h[-1]['validation_loss']:.3f}",
                     f"nvt{w}Gain": f"{h[0]['validation_loss'] - h[-1]['validation_loss']:.3f}",
                     f"nvt{w}Hours": f"{done['seconds'] / 3600:.1f}", f"nvt{w}Wait": f"{100 * done['wait_share']:.0f}",
                     f"nvt{w}Steps": f"{done['step']:,}".replace(",", r"\,")})
    prod = json.loads((support.DATA / "runs" / PRODUCTION_HEAD / "model_00" / "validation.json").read_text())
    at = next(r for r in prod if r["step"] == curves["seven-d"][-1]["step"])
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
        for v, h in curves.items():
            steps = np.array([r["step"] for r in h]) / 1e3
            loss = np.array([r["validation_loss"] for r in h])
            axes[0].plot(steps, loss - loss[0], "o-", lw=2, ms=6, label=VARIANT_LABELS[v])
        axes[0].set(xlabel="training step (thousands)", ylabel="validation loss − first checkpoint's",
                    title="progress of each variant")
        axes[0].legend(frameon=False)
        seven = curves["seven-d"][-1]["validation_by_noise"]
        axes[1].plot(at["validation_by_noise"]["log_snr"], at["validation_by_noise"]["loss"], "s-", lw=2, ms=8,
                     color="0.4", label="study 62 (production)")
        axes[1].plot(seven["log_snr"], seven["loss"], "o-", lw=2, ms=8, color="tab:blue", label="7-D variant")
        axes[1].set(xlabel="log signal-to-noise λ (high: low noise)", ylabel="validation loss",
                    title="7-D at 500k steps, by noise level")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bp11_variants_training.pdf", bbox_inches="tight")
        plt.close(fig)
    words = ("One", "Two", "Three", "Four", "Five", "Six")
    for j, (a, b) in enumerate(zip(at["validation_by_noise"]["loss"], seven["loss"], strict=True)):
        nums[f"nvtNoise{words[j]}Diff"] = f"{b - a:+.2f}"
    nums["nvtProductionLoss"] = f"{at['validation_loss']:.3f}"
    if write:
        support.replace_numbers("nvt", nums)
    return {"numbers": nums}


if __name__ == "__main__" and "--read-training" in sys.argv[1:]:
    print(read_training()["numbers"])


CORE_WORDS = {"amplitude": "Amp", "frequency": "Freq", "linewidth": "Width", "shape": "Shape", "dnu_factor": "Dnu",
              "lsp_sigma": "LspSigma", "lsp_frequency": "LspFreq", "lsp_quality": "LspQ"}


def design_numbers(run: str = SOURCE, write: bool = True) -> dict:
    """Numbers ``nvh`` (the variants' training hyperparameters, from each network's own records) and ``nvp`` (the
    training prior's core in physical units: each coordinate's centre ± half-width, mapped back), for the notebook's
    chapter on study 99 (A67)."""
    import json

    import study_support as support

    from gaia_asteroseismology.amortized.parameters import LOGIT_SCALE, Q_LIMIT
    from gaia_asteroseismology.amortized.posterior import POPULATION_WIDTHS
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    base = support.DATA / "runs" / run
    hyper = json.loads((base / "seven-d" / "model_00" / "hyperparameters.json").read_text())
    script = json.loads((base / "seven-d" / "model_00" / "script_params.json").read_text())
    enc, head, space = hyper["encoder"], hyper["head"], hyper["space"]
    nums = {"nvhBatch": str(script["batch"]), "nvhLearningRate": f"{script['lr']:g}", "nvhWarmup": f"{script['warmup']:,}",
            "nvhClip": f"{script['clip']:g}", "nvhSteps": f"{script['steps']:,}", "nvhEmaSigma": f"{script['sigma_rel']:g}",
            "nvhPosthoc": ", ".join(f"{v:g}" for v in script["posthoc"]), "nvhWorkers": str(script["n_workers"]),
            "nvhEncWidth": str(enc["width"]), "nvhEncDepth": str(enc["depth"]), "nvhEncHeads": str(enc["heads"]),
            "nvhEncFrequencies": str(enc["n_frequencies"]), "nvhEncSummary": str(enc["summary"]),
            "nvhMaxRows": str(enc["max_rows"]), "nvhPeaks": str(enc["periodogram"]),
            "nvhHeadWidth": str(head["width"]), "nvhHeadBlocks": str(head["blocks"]),
            "nvhHeadSummary": str(head["summary"]), "nvhTimeFrequencies": str(head["time_frequencies"]),
            "nvhSamplesPerStar": str(head["samples_per_star"]), "nvhLoss": head["loss_weighting"],
            "nvhSde": head["sde"], "nvhEpsilon": f"{head['epsilon']:g}",
            "nvhFocusCentre": f"{head['focus_centre']:g}", "nvhFocusWidth": f"{head['focus_width']:g}",
            "nvhFocusFloor": f"{100 * head['focus_floor']:g}", "nvhSigmaZeroTwo": f"{SIGMA_ZERO:g}",
            "nvhPopWidthXLow": f"{POPULATION_WIDTHS[0][0]:g}", "nvhPopWidthXHigh": f"{POPULATION_WIDTHS[0][1]:g}",
            "nvhPopWidthDLow": f"{POPULATION_WIDTHS[1][0]:g}", "nvhPopWidthDHigh": f"{POPULATION_WIDTHS[1][1]:g}",
            "nvhPreset": script["preset"].replace("_", r"\_")}
    for k in ("nvhWarmup", "nvhSteps"):
        nums[k] = nums[k].replace(",", r"\,")
    for name, m, h in zip(space["names"], space["centres"], space["scales"], strict=True):
        lo, hi = m - h, m + h
        w = CORE_WORDS[name]
        if name == "shape":                              # φ = logit(s)/κ: the core |φ| ≤ 1
            lo, hi = (1 / (1 + np.exp(-LOGIT_SCALE * v)) for v in (-1.0, 1.0))
            nums.update({f"nvp{w}Low": f"{lo:.2f}", f"nvp{w}High": f"{hi:.2f}"})
            continue
        lo, hi = 10.0 ** lo, 10.0 ** hi
        if name in ("linewidth", "dnu_factor", "lsp_quality"):    # log₁₀(Q − ½), log₁₀(n − 1), log₁₀(Q_L − ½)
            off = 1.0 if name == "dnu_factor" else Q_LIMIT
            lo, hi = lo + off, hi + off
        if name == "frequency":
            lo, hi = per_day_to_microhertz(lo), per_day_to_microhertz(hi)
        if name == "lsp_frequency":                       # as periods [d]
            lo, hi = 1 / hi, 1 / lo
        fmt = (lambda v: support.sci(v, 0) if v >= 1e3 or v < 1e-2 else f"{v:.3g}")    # noqa: E731
        nums.update({f"nvp{w}Low": fmt(lo), f"nvp{w}High": fmt(hi)})
    nums["nvhEpsilon"] = support.sci(head["epsilon"], 0)
    nums["nvhSigmaZeroTwo"] = support.sci(SIGMA_ZERO, 1)
    if write:
        support.replace_numbers("nvh", {k: v for k, v in nums.items() if k.startswith("nvh")})
        support.replace_numbers("nvp", {k: v for k, v in nums.items() if k.startswith("nvp")})
    return nums


if __name__ == "__main__" and "--design" in sys.argv[1:]:
    print(design_numbers())
