"""
E3: the classical pipeline on 10⁴ simulated DR4 stars: how well do we classify, measure νmax and Δν, and state our
uncertainties, and how does that vary over the sky?

The per-star pipeline of the model book (Appendix BC) on a self-challenge set of 10⁴ stars with Gaia DR4's sampling
(the scanning law at each star's position), drawn from the inference's own model: the class mixture (constant, one
mode, solar-like) of the population model, Gaussian noise and FoV offsets (``matching_inference``). Not the full model
(no blends, drift or outliers here, no nested template, no population fit yet), but the first test of the whole
classical chain at scale, and the reference set the amortized pipeline is later checked against on the template's
slices (PLAN M10.2). The run:

  set           10⁴ stars (``matching_inference``, seed 2026), on a CPU
  shards        the pipeline in 100 array tasks of 100 stars, 20 stars per compiled call, on A100 80 GB GPUs
  calibration   per shard, for each true solar-like star, where its true νmax and Δν fall in its posterior (the PIT
                value u), so the 11 GB of likelihood grids stay on the cluster; 100 small CPU tasks
  merge         the shards into one estimates file and one likelihood file (~11 GB on ceph), on a CPU
  summary       what comes back: estimates, truth, calibration.json, sources.json (positions, G, epochs),
                summary.json

The report (``figures``): a confusion matrix (true class against the class of largest probability), estimated against
true νmax and Δν, PP plots of u for νmax and Δν (calibrated intervals give a straight line), and maps on the sky
(ecliptic coordinates, where Gaia's scanning law is symmetric) of the νmax and Δν errors and of the number of epochs.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/e3_mixture_10k.py --machine <profile>
    gaia-seismo-jobs submit e3-mixture-10k --context --resources
    gaia-seismo-jobs status e3-mixture-10k [--logs]
    gaia-seismo-jobs fetch e3-mixture-10k
    gaia-seismo-jobs figures studies/e3_mixture_10k.py

``run(local=True)`` is the same graph on CPUs with 6 stars and a tiny grid, for tests on the laptop.
"""
import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e3-mixture-10k"
N_STARS, N_SHARDS, BATCH, SEED = 10_000, 100, 20, 2026
CLASSES = ("constant", "mode", "solar_like")

# 100 stars per shard at study 18's ~10 s per star on an A100 80 GB (20 per call, five calls of ~30 s compiling):
# about 20 minutes; 1 h is the cap.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SET = {"cpus_per_task": 4, "mem": "32G", "time": "02:00:00"}           # ~0.1 s per star: ~20 min
CALIBRATION = {"cpus_per_task": 2, "mem": "8G", "time": "00:20:00"}
MERGE = {"cpus_per_task": 4, "mem": "128G", "time": "02:00:00"}         # holds the ~11 GB of grids in memory
SUMMARY = {"cpus_per_task": 4, "mem": "16G", "time": "00:30:00"}
TINY_GRID = {"solar_width": 2.0, "solar_ln_step": 0.08, "solar_n_linewidth": 2, "solar_n_dnu_factor": 3,
             "solar_tail_step": 0.3, "mode_ln_step": 1.2, "mode_oversample": 0.25}


def run(local: bool = False) -> Run:
    gpu, set_, cal, merge, summ = ({},) * 5 if local else (GPU, SET, CALIBRATION, MERGE, SUMMARY)
    n_stars, n_shards, batch = (6, 2, 3) if local else (N_STARS, N_SHARDS, BATCH)
    return Run(NAME, (
        Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": SEED},
              resources=set_),
        Stage("shards", "pipeline-shard", {"lightcurves_stage": "set", "batch": batch, **(TINY_GRID if local else {})},
              count=n_shards, resources=gpu, depends_on=("set",)),
        Stage("calibration", "pipeline-calibration", {"shards_stage": "shards", "set_stage": "set"},
              count=n_shards, resources=cal, depends_on=("shards", "set")),
        Stage("merge", "pipeline-merge", {"shards_stage": "shards", "n_shards": n_shards}, resources=merge,
              depends_on=("shards",)),
        Stage("summary", "pipeline-summary",
              {"merge_stage": "merge", "set_stage": "set", "shards_stage": "shards",
               "calibration_stage": "calibration", "sources_stage": "set"},
              resources=summ, depends_on=("merge", "set", "calibration")),
    ), description="E3: the classical pipeline on 10⁴ simulated DR4 stars: classes, νmax, Δν, calibration, sky")


def study_support():
    """studies/study_support.py (figures and the notes' numbers; needs the ``studies`` extra), or None."""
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
    """Estimates, truth, calibration and sources of the run, matched by source_id (arrays over stars)."""
    from gaia_asteroseismology.observations.hdf5_files import read_estimates, read_truth
    est = read_estimates(summary_dir / "estimates.h5")["estimates"]
    tru = read_truth(summary_dir / "truth.h5")["truth"]
    order = {int(s): i for i, s in enumerate(tru["source_id"])}
    idx = np.array([order[int(s)] for s in est["source_id"]])
    text = lambda a: np.array([v.decode() if isinstance(v, bytes) else str(v) for v in a])
    out = {"source_id": np.asarray(est["source_id"], np.int64), "true_class": text(tru["variability_class"])[idx],
           "p": np.stack([np.asarray(est[f"p_{k}"], float) for k in CLASSES], axis=1)}
    for k in ("numax", "dnu"):
        out[f"true_{k}"] = np.asarray(tru[k], float)[idx]
        for s in ("", "_lo", "_hi"):
            out[f"{k}{s}"] = np.asarray(est[f"{k}{s}"], float)
    cal = {r["source_id"]: r for r in json.loads((summary_dir / "calibration.json").read_text())}
    out["u_numax"] = np.array([np.nan if (r := cal.get(int(s))) is None or r["u_numax"] is None else r["u_numax"]
                               for s in out["source_id"]])
    out["u_dnu"] = np.array([np.nan if (r := cal.get(int(s))) is None or r["u_dnu"] is None else r["u_dnu"]
                             for s in out["source_id"]])
    src = json.loads((summary_dir / "sources.json").read_text())
    pos = {int(s): j for j, s in enumerate(src["source_id"])}
    j = np.array([pos[int(s)] for s in out["source_id"]])
    for k in ("ra", "dec", "G", "count"):
        out[k] = np.asarray(src[k], float)[j]
    out["assigned"] = np.array(CLASSES)[np.argmax(out["p"], axis=1)]
    return out


def report_numbers(d) -> dict:
    """The run's numbers (\\eThree…), from ``load``."""
    conf = np.array([[np.sum((d["true_class"] == t) & (d["assigned"] == a)) for a in CLASSES] for t in CLASSES])
    solar = (d["true_class"] == "solar_like") & np.isfinite(d["numax"])
    err_nu = np.log10(d["numax"][solar] / d["true_numax"][solar])
    err_dnu = np.log10(d["dnu"][solar] / d["true_dnu"][solar])
    u_nu, u_dnu = d["u_numax"][np.isfinite(d["u_numax"])], d["u_dnu"][np.isfinite(d["u_dnu"])]
    inside = lambda u: float(np.mean((u > 0.16) & (u < 0.84))) if u.size else float("nan")
    ks = lambda u: float(np.max(np.abs(np.sort(u) - (np.arange(1, u.size + 1) - 0.5) / u.size))) if u.size else float("nan")
    num = {"eThreeStars": int(d["source_id"].size), "eThreeCorrect": int(np.trace(conf)),
           "eThreeSolar": int(solar.sum()), "eThreeNumaxDex": f"{np.median(np.abs(err_nu)):.3f}",
           "eThreeDnuDex": f"{np.median(np.abs(err_dnu)):.3f}", "eThreeNumaxBias": f"{np.median(err_nu):+.3f}",
           "eThreeDnuBias": f"{np.median(err_dnu):+.3f}", "eThreeCoverNumax": f"{inside(u_nu):.2f}",
           "eThreeCoverDnu": f"{inside(u_dnu):.2f}", "eThreeKsNumax": f"{ks(u_nu):.3f}", "eThreeKsDnu": f"{ks(u_dnu):.3f}"}
    for t, row in zip(CLASSES, conf, strict=True):
        key = {"constant": "Constant", "mode": "Mode", "solar_like": "Solar"}[t]
        num[f"eThreeRecall{key}"] = f"{row[CLASSES.index(t)] / max(row.sum(), 1):.2f}"
        num[f"eThreeN{key}"] = int(row.sum())
    return num, conf


def figures(summary_dir, write_numbers: bool = True):
    """The report: confusion matrix, νmax and Δν against the truth, PP plots, sky maps (module docstring)."""
    d = load(summary_dir)
    num, conf = report_numbers(d)
    seconds = json.loads((summary_dir / "summary.json").read_text())["seconds_per_star"]
    num["eThreeSecondsStar"] = f"{seconds['median']:.1f}"
    num["eThreeGpuHours"] = f"{seconds['total'] / 3600:.0f}"
    print(f"{num['eThreeStars']} stars, {num['eThreeCorrect']} in their true class")
    print("confusion (rows true, columns assigned):", dict(zip(CLASSES, conf.tolist(), strict=True)))
    print(f"solar-like: {num['eThreeSolar']}; median |Δlog10 νmax| {num['eThreeNumaxDex']} dex (bias "
          f"{num['eThreeNumaxBias']}), |Δlog10 Δν| {num['eThreeDnuDex']} (bias {num['eThreeDnuBias']}); "
          f"68% coverage νmax {num['eThreeCoverNumax']}, Δν {num['eThreeCoverDnu']}")
    support = study_support()
    if support is None:
        return d
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    support.apply_style()
    pct = r"\%" if plt.rcParams.get("text.usetex") else "%"     # LaTeX reads % as a comment
    solar = (d["true_class"] == "solar_like") & np.isfinite(d["numax"])
    right = solar & (d["assigned"] == "solar_like")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    ax = axes[0, 0]
    frac = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{conf[i, j]}\n{100 * frac[i, j]:.0f}{pct}", ha="center", va="center", fontsize=11,
                    color="white" if frac[i, j] > 0.5 else "black")
    labels = ["constant", "one mode", "solar-like"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("assigned class (largest probability)")
    ax.set_ylabel("true class")
    ax.set_title("(a) classes")
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    to_uhz = per_day_to_microhertz(1.0)
    for ax, k, title in ((axes[0, 1], "numax", r"(b) $\nu_{\max}$"), (axes[1, 0], "dnu", r"(c) $\Delta\nu$")):
        t, e = d[f"true_{k}"] * to_uhz, d[k] * to_uhz
        lo, hi = d[f"{k}_lo"] * to_uhz, d[f"{k}_hi"] * to_uhz
        for sel, col, lab in ((right, support.COLORS[0], "assigned solar-like"),
                              (solar & ~right, support.COLORS[3], "assigned another class")):
            ax.errorbar(t[sel], e[sel], yerr=[e[sel] - lo[sel], hi[sel] - e[sel]], fmt="o", ms=2, lw=0.5,
                        color=col, alpha=0.5, label=lab)
        lim = [np.nanmin(t[solar]) / 1.5, np.nanmax(t[solar]) * 1.5]
        ax.plot(lim, lim, color="k", lw=0.8)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title,
               xlabel=r"true [$\mu$Hz]", ylabel=r"estimated [$\mu$Hz] (median, 16--84" + pct + ")")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.legend(frameon=False, fontsize=9)
    ax = axes[1, 1]
    for k, col, lab in (("u_numax", support.COLORS[0], r"$\nu_{\max}$"), ("u_dnu", support.COLORS[2], r"$\Delta\nu$")):
        u = np.sort(d[k][np.isfinite(d[k])])
        if u.size:
            ax.plot(u, (np.arange(1, u.size + 1) - 0.5) / u.size, color=col, label=f"{lab} ({u.size} stars)")
    n = max(int(np.isfinite(d["u_numax"]).sum()), 1)
    band = 1.36 / np.sqrt(n)                                    # 95 % Kolmogorov–Smirnov band
    x = np.linspace(0, 1, 101)
    ax.fill_between(x, np.clip(x - band, 0, 1), np.clip(x + band, 0, 1), color="0.85", label=f"95{pct} band")
    ax.plot([0, 1], [0, 1], color="k", lw=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="posterior mass below the truth, u",
           ylabel="fraction of stars", title="(d) calibration (PP plot)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    if write_numbers:
        fig.savefig(support.FIGURES / "v01_mixture_10k_report.pdf")
    plt.close(fig)

    from astropy import units as u_
    from astropy.coordinates import SkyCoord
    ecl = SkyCoord(ra=d["ra"] * u_.deg, dec=d["dec"] * u_.deg).barycentrictrueecliptic
    lon = -np.deg2rad(((ecl.lon.deg + 180) % 360) - 180)        # east to the left, as on the sky
    lat = np.deg2rad(ecl.lat.deg)
    fig = plt.figure(figsize=(16, 4.6))
    maps = ((np.abs(np.log10(d["numax"] / d["true_numax"])), solar, r"median $|\Delta\log_{10}\nu_{\max}|$ [dex]"),
            (np.abs(np.log10(d["dnu"] / d["true_dnu"])), solar, r"median $|\Delta\log_{10}\Delta\nu|$ [dex]"),
            (d["count"] / 3, np.ones(d["count"].size, bool), "median number of transits"))
    for k, (value, sel, label) in enumerate(maps):
        ax = fig.add_subplot(1, 3, k + 1, projection="mollweide")
        mincnt = 3 if sel.sum() > 2000 else 1                   # at least 3 stars a bin, once there are enough
        hb = ax.hexbin(lon[sel], lat[sel], C=value[sel], reduce_C_function=np.median, gridsize=18, mincnt=mincnt,
                       cmap="viridis")
        ax.grid(True, lw=0.3)
        ax.set_xticklabels([])
        fig.colorbar(hb, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8, label=label)
        ax.set_title(f"({'abc'[k]}) ecliptic coordinates", fontsize=11)
    fig.tight_layout()
    if write_numbers:
        fig.savefig(support.FIGURES / "v02_mixture_10k_sky.pdf")
        support.save_run_numbers("eThree", num)
    plt.close(fig)
    return d
