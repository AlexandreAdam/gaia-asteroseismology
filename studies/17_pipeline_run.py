"""
Step 17: the pipeline end to end on a self-challenge set (M5.5c).

A self-challenge set drawn from the inference's own model (``ChallengeConfig.matching_inference``:
Gaussian noise, FoV offsets; classes constant, one mode and solar-like from the population model) goes
through the whole per-star pipeline, file to files (``star_inference.pipeline_files.run_pipeline``): read
the light curves, build each star's likelihood constants and priors (``PopulationPriors``), compute the
three class grids with the default cells, write the estimates and likelihood files. Against the truth:

  classes      the class with the largest probability p_k (equal class weights) against the true class
  νmax         the estimate (posterior median) against the truth, for true solar-like stars detected as
               such; the fraction whose 16–84 % interval holds the truth
  cost         seconds per star in one worker process (about 1.7 cores each: JAX threads); reading and
               writing are negligible

Outputs: data/pipeline_run/ (the set, the estimates and likelihood files; --rerun to redo), figure p01,
numbers \\pr... in notes/numbers.tex; write-up in notes/archive/likelihood.tex, section "The pipeline".
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from study_support import DATA, FIGURES, apply_style, replace_numbers

N_STARS, SEED, WORKERS = 40, 1700, 8
ROOT = DATA / "pipeline_run"
CLASSES = ("constant", "mode", "solar_like")
INK, MUTED = "#0b0b0b", "#52514e"


def git_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def run():
    from gaia_asteroseismology.population_inference.evidence_priors import PopulationPriors
    from gaia_asteroseismology.star_inference.pipeline_files import run_pipeline
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, make_self_challenge
    lc_path, truth_path = make_self_challenge(ROOT / "set", ChallengeConfig.matching_inference(n_stars=N_STARS),
                                              seed=SEED)
    out = run_pipeline(lc_path, ROOT / "out", PopulationPriors(), pipeline_version=git_version(),
                       workers=WORKERS)
    print(f"{N_STARS} stars in {out['wall_seconds']:.0f} s wall, {WORKERS} workers")
    return lc_path, truth_path


def load():
    from gaia_asteroseismology.observations.hdf5_files import read_estimates, read_truth
    est = read_estimates(ROOT / "out" / "estimates.h5")["estimates"]
    truth = read_truth(ROOT / "set" / "truth.h5")["truth"]
    order = {int(s): i for i, s in enumerate(truth["source_id"])}
    idx = np.array([order[int(s)] for s in est["source_id"]])
    tr = {k: np.asarray(v)[idx] for k, v in truth.items()}
    tr["variability_class"] = np.array([v.decode() if isinstance(v, bytes) else str(v)
                                        for v in tr["variability_class"]])
    return est, tr


def secondsof():
    from gaia_asteroseismology.star_inference.pipeline_files import read_likelihoods
    f = read_likelihoods(ROOT / "out" / "likelihoods.h5")
    return f.stars["seconds"], {k: int(np.median(c["count"][c["count"] > 0])) for k, c in f.classes.items()}


def summarise(est, tr):
    p = np.column_stack([est[f"p_{k}"] for k in CLASSES])
    ok = np.all(np.isfinite(p), axis=1)
    assigned = np.array([CLASSES[i] for i in np.argmax(np.where(np.isfinite(p), p, -1), axis=1)])
    true = tr["variability_class"]
    conf = np.array([[np.sum(ok & (true == a) & (assigned == b)) for b in CLASSES] for a in CLASSES])
    sl = ok & (true == "solar_like") & (assigned == "solar_like")
    ratio = np.log10(est["numax"][sl] / tr["numax"][sl])
    covered = (est["numax_lo"][sl] <= tr["numax"][sl]) & (tr["numax"][sl] <= est["numax_hi"][sl])
    secs, cells = secondsof()
    print("confusion (rows true, columns assigned):", CLASSES)
    print(conf)
    print(f"solar-like detected as such: {sl.sum()}; median |log νmax ratio| {np.median(np.abs(ratio)):.3f} dex; "
          f"16–84% coverage {covered.mean():.2f}")
    print(f"seconds per star: median {np.median(secs):.0f}, max {secs.max():.0f}; cells {cells}")
    num = dict(prNStars=str(len(true)), prCorrect=str(int(np.trace(conf))),
               prSecondsMedian=f"{np.median(secs):.0f}", prSecondsMax=f"{secs.max():.0f}",
               prCellsSolar=f"{cells.get('solar_like', 0):,}".replace(",", r"\,"),
               prCellsMode=f"{cells.get('mode', 0):,}".replace(",", r"\,"),
               prSolarDetected=str(int(sl.sum())), prSolarTrue=str(int(np.sum(true == "solar_like"))),
               prNumaxDex=f"{np.median(np.abs(ratio)):.3f}" if sl.any() else "--",
               prCoverage=f"{covered.mean():.2f}" if sl.any() else "--",
               prWorkers=str(WORKERS))
    for a, row in zip(CLASSES, conf):
        for b, n in zip(CLASSES, row):
            key = "".join(w.capitalize() for w in (a + "_" + b).replace("solar_like", "solar").split("_"))
            num[f"prConf{key}"] = str(int(n))
    replace_numbers("pr", num)
    return conf, sl, ratio, covered, secs


def figure(est, tr, conf, sl, secs):
    apply_style()
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 13})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    ax = axes[0]
    ax.imshow(conf, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(conf[i, j]), ha="center", va="center", fontsize=18,
                    color="white" if conf[i, j] > conf.max() / 2 else INK)
    labels = ["constant", "one mode", "solar-like"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("assigned class")
    ax.set_ylabel("true class")
    ax.set_title("(a) classes")
    ax = axes[1]
    nu_t, nu_e = tr["numax"][sl] * 11.574, est["numax"][sl] * 11.574           # d⁻¹ → µHz
    lo, hi = est["numax_lo"][sl] * 11.574, est["numax_hi"][sl] * 11.574
    ax.errorbar(nu_t, nu_e, yerr=[nu_e - lo, hi - nu_e], fmt="o", ms=7, color="#2a78d6", ecolor="#86b6ef",
                capsize=2)
    lim = [min(nu_t.min(), lo.min()) / 1.5, max(nu_t.max(), hi.max()) * 1.5] if sl.any() else [0.01, 10]
    ax.plot(lim, lim, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"true $\nu_{\max}$ [$\mu$Hz]")
    ax.set_ylabel(r"estimated $\nu_{\max}$ [$\mu$Hz]")
    ax.set_title(r"(b) $\nu_{\max}$, solar-like stars")
    ax = axes[2]
    ax.hist(secs, bins=15, color="#2a78d6", edgecolor="white")
    ax.axvline(np.median(secs), color=INK, lw=1.5, ls="--")
    ax.text(np.median(secs), ax.get_ylim()[1] * 0.92, f"  median {np.median(secs):.0f} s", fontsize=13)
    ax.set_xlabel("seconds per star (one worker, ~1.7 cores)")
    ax.set_ylabel("stars")
    ax.set_title("(c) cost")
    fig.tight_layout()
    fig.savefig(FIGURES / "p01_pipeline_run.pdf")
    plt.close(fig)


def main():
    if "--rerun" in sys.argv or not (ROOT / "out" / "estimates.h5").exists():
        run()
    est, tr = load()
    conf, sl, ratio, covered, secs = summarise(est, tr)
    figure(est, tr, conf, sl, secs)


if __name__ == "__main__":
    main()
