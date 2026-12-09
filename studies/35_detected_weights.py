"""
Study 35: why do the detected stars' importance weights collapse? (T1.3d; lab notebook A29, "Study 35".)

Study 32 found, in every arm, the head calibrated against the truth on detected stars (A/σ̃ > 1) while its importance
weights against the exact likelihood keep almost none of its samples. Three causes could do it: posteriors narrower than
the head resolves, short training, or an exact likelihood that is not the simulator's model (the residual drift, the
outliers' form). This study separates them on the laptop, for ``N_STARS`` detected stars of the validation split, inside T1's
domain (``stars.selection.T1_BOX``), drawn as study 32 drew them (the calibrated preset, the one-mode slice, the box prior study 32's heads were trained under):

* **the exact posterior**, by MCMC on the exact likelihood (``amortized.exact``; an affine-invariant ensemble, 32
  walkers in the head's coordinates φ, ``tasks.detected_weights.ensemble``), its target log p(φ | x) = log p(x | θ) + log π(θ) − log |∂φ/∂θ|; the walkers start in a small ball
  around its mode, found by Nelder-Mead from the head's best draw (started from the head's draws, a chain never shrinks
  to a posterior far narrower than they are);
* **the likelihood's own test**: Δ = max log p(x | θ) − log p(x | θ_true) over the chain. With the right model and five
  parameters, 2Δ is about χ²₅ (median 4.4, 99th percentile 15); a Δ of tens says the likelihood is not the simulator's;
* **the truth's rank** in the exact posterior, for A, ν_c and Γ: uniform if the likelihood is right;
* **the head against the exact posterior**: in each coordinate the offset of the head's mean in units of the exact
  posterior's width, and the ratio of the widths; along the head's own draws, the density error (the spread of
  log q − log p̃, p̃ the unnormalized exact posterior) and the importance efficiency;
* **the widths** of the exact posterior in the head's coordinates, against the head's known limit near 10⁻³.

If the exact posterior covers the truth and the head's draws do not match it, the head is at fault (narrow posteriors,
or short training); if the exact posterior itself misses the truth, the likelihood is. On the cluster's GPUs, reading
study 32's raw model (seed 0) from its run folder:

  stars     one array of 24 tasks (``detected-weights``): index k diagnoses detected star k of 1500 validation
            candidates (T1's domain, A/σ̃ > 1, spread over signal-to-noise; the fixed colour study 32's models were
            trained with), 256 head draws, 32 walkers × 400 steps (150 discarded). Writes star_<k>.npz: the
            diagnosis, and (v1) the head's 256 draws, 2000 of the exact chain's and the truth, in φ and θ (~150 kB).
  summary   the 24 files into stars.npz (``detected-weights-summary``): what is fetched.

Figure ad01 and the numbers ``dw…``; figure ad02 (v1), per star the head's draws against the exact posterior: ν_c
against Γ, and the five marginals. v0 kept only the summaries; v1 is the same stars (same seeds) with the samples.

Usage (Alexandre submits; needs input-ablation-v0's raw/model_00.eqx on ceph):

    gaia-seismo-jobs plan studies/35_detected_weights.py --machine <profile>
    gaia-seismo-jobs submit detected-weights-v1 --context --resources
    gaia-seismo-jobs fetch detected-weights-v1
    gaia-seismo-jobs figures studies/35_detected_weights.py

``run(local=True)``: two stars, tiny sizes, a local model (tests).

``python studies/35_detected_weights.py --outlier-star [stars.npz]``: the failing star redrawn on the laptop, its
foreign transit, its likelihood with a Gaussian and a Cauchy outlier component, and how often the simulator's outliers
are extreme (``outlier_star``; numbers ``heavy…``, A29).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "detected-weights-v1"             # v0: the summaries only; v1: the same stars, keeping the samples
N_STARS = 24
OPTIONS = {"prior": "t1-v1", "source_run": "input-ablation-v0", "model_stage": "raw", "model_index": 0, "n_stars": N_STARS,
           "n_candidates": 1500, "n_head": 256, "n_walkers": 32, "n_steps": 400, "n_burn": 150, "steps": 128,
           "keep_samples": 2000}
TINY = {**OPTIONS, "n_stars": 2, "n_candidates": 120, "n_positions": 200, "n_head": 64, "n_walkers": 8, "n_steps": 6,
        "n_burn": 2, "steps": 4, "keep_samples": 20}
# A star: the head's draws and density by RK4, Nelder-Mead and 400 ensemble steps of 32 exact likelihoods (EM, Woodbury)
# on the GPU, about 10 min; 1 h is the cap. One CPU.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 14}


def run(local: bool = False) -> Run:
    opts = TINY if local else OPTIONS
    return Run(NAME, (
        Stage("stars", "detected-weights", opts, count=opts["n_stars"], resources={} if local else GPU),
        Stage("summary", "detected-weights-summary", {"stars_stage": "stars", "n_stars": opts["n_stars"]},
              resources={} if local else SUMMARY, depends_on=("stars",)),
    ), description="Study 35: detected stars' exact posteriors by MCMC against study 32's head and the truth")


def load(summary_dir) -> list[dict]:
    with np.load(Path(summary_dir) / "stars.npz") as f:
        data = {k: f[k] for k in f.files}
    stars = sorted({int(k.split("/")[0]) for k in data})
    rows = []
    for k in stars:
        r = {name.split("/", 1)[1]: v for name, v in data.items() if name.startswith(f"{k}/")}
        rows.append({n: (float(v) if np.ndim(v) == 0 else np.asarray(v)) for n, v in r.items()})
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


def numbers(rows) -> dict:
    delta = np.array([r["delta"] for r in rows])
    ranks = np.array([r["rank"] for r in rows])
    off = np.abs(np.array([r["offset"] for r in rows]))
    ratio = np.array([r["width_ratio"] for r in rows])
    width = np.array([r["width"] for r in rows])
    return {"dwStars": str(len(rows)), "dwDeltaMedian": f"{np.median(delta):.1f}",
            "dwDeltaLarge": str(int(np.sum(delta > 7.5))),                      # 2Δ > 15: χ²₅'s 99th percentile
            "dwRanksOutside": f"{100 * np.mean((ranks < 0.025) | (ranks > 0.975)):.0f}",
            "dwOffsetMedian": f"{np.median(off):.1f}", "dwOffsetLarge": f"{100 * np.mean(off > 2):.0f}",
            "dwRatioMedian": f"{np.median(ratio):.2f}",
            "dwWidthNuMedian": f"{np.median(width[:, 1]):.1e}", "dwWidthAMedian": f"{np.median(width[:, 0]):.1e}",
            "dwDensityMedian": f"{np.median([r['density_error'] for r in rows]):.1f}",
            "dwEffMedian": f"{np.median([r['efficiency'] for r in rows]):.3f}",
            **resolved_split(rows)}


HEAD_LIMIT = 2e-3          # in φ: twice the head's known limit of resolution, 10⁻³ (A22)


def resolved_split(rows) -> dict:
    """The stars whose exact ν_c posterior is narrower than the head resolves, and the head on the rest."""
    narrow = np.array([r["width"][1] < HEAD_LIMIT for r in rows])
    good = np.array([r["delta"] < 7.5 for r in rows])                     # the likelihood's own test passed
    rest = ~narrow & good
    ratio = np.array([r["width_ratio"] for r in rows])
    off = np.abs(np.array([r["offset"] for r in rows]))
    eff = np.array([r["efficiency"] for r in rows])
    dens = np.array([r["density_error"] for r in rows])
    return {"dwNarrow": str(int(narrow.sum())), "dwNarrowShare": f"{100 * narrow.mean():.0f}",
            "dwNarrowOffsetMedian": f"{np.median(off[narrow, 1]):.0f}",
            "dwRestRatioMedian": f"{np.median(ratio[rest]):.2f}", "dwRestRatioNuMedian": f"{np.median(ratio[rest, 1]):.1f}",
            "dwRestOffsetMedian": f"{np.median(off[rest]):.1f}", "dwRestEffMedian": f"{np.median(eff[rest]):.3f}",
            "dwRestDensityMedian": f"{np.median(dens[rest]):.0f}", "dwRest": str(int(rest.sum()))}


def figure(rows, support):
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    snr = np.array([r["snr"] for r in rows])
    names = (r"$A$", r"$\nu_c$", r"$\Gamma$")
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
        ax = axes[0]
        ax.scatter(snr, [max(r["delta"], 1e-2) for r in rows], s=60, color=support.COLORS[0])
        for q, ls in ((0.5, ":"), (0.99, "--")):
            ax.axhline(chi2.ppf(q, 5) / 2, color="0.5", lw=1.5, ls=ls)
        ax.set(xscale="log", yscale="log", xlabel=r"$A/\tilde\sigma$",
               ylabel=r"$\Delta=\max\log p - \log p(\theta_{\rm true})$")
        for k, (name, color) in enumerate(zip(names, support.COLORS, strict=False)):
            axes[1].scatter(snr, [r["offset"][k] for r in rows], s=50, color=color, label=name)
            axes[2].scatter(snr, [r["width_ratio"][k] for r in rows], s=50, color=color, label=name)
            axes[3].scatter(snr, [r["width"][k] for r in rows], s=50, color=color, label=name)
        axes[1].axhline(0, color="0.5", lw=1)
        axes[1].set(xscale="log", yscale="symlog", xlabel=r"$A/\tilde\sigma$", ylabel="head's offset [exact widths]")
        axes[2].axhline(1, color="0.5", lw=1)
        axes[2].set(xscale="log", yscale="log", xlabel=r"$A/\tilde\sigma$", ylabel="head's width / exact width")
        axes[3].axhline(1e-3, color="0.5", lw=1.5, ls="--")
        axes[3].set(xscale="log", yscale="log", xlabel=r"$A/\tilde\sigma$", ylabel=r"exact width in $\phi$")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ad01_detected_weights.pdf")
        plt.close(fig)

NAMES = ("amplitude", "frequency", "linewidth", "ratio_bp", "ratio_rp")       # the head's coordinates, in order
LABELS = {"amplitude": r"$A$", "frequency": r"$\nu_c$ [$\mu$Hz]", "linewidth": r"$\Gamma$ [$\mu$Hz]",
          "ratio_bp": r"$r_{BP}$", "ratio_rp": r"$r_{RP}$"}


def figure_samples(rows, support):
    """Per star (one page each, by signal-to-noise): the head's draws against the exact posterior's, ν_c against Γ in
    µHz, and the five marginals; the truth marked."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    rows = [r for r in rows if "head_theta" in r]
    if not rows:
        return
    head_c, exact_c = support.COLORS[0], support.COLORS[3]

    def physical(theta, k):
        return per_day_to_microhertz(theta[..., k]) if NAMES[k] in ("frequency", "linewidth") else theta[..., k]

    with plt.rc_context(BIG), PdfPages(support.FIGURES / "ad02_detected_samples.pdf") as pdf:
        for r in sorted(rows, key=lambda r: r["snr"]):
            fig = plt.figure(figsize=(24, 9))
            grid = fig.add_gridspec(2, 5, width_ratios=(1.6, 1, 1, 1, 0.01), hspace=0.45, wspace=0.35)
            ax = fig.add_subplot(grid[:, 0])
            h, c, t = r["head_theta"], r["chain_theta"], r["true_theta"]
            ax.scatter(physical(c, 1), physical(c, 2), s=4, color=exact_c, alpha=0.3, label="exact posterior",
                       rasterized=True)
            ax.scatter(physical(h, 1), physical(h, 2), s=12, color=head_c, alpha=0.6, label="the head's draws",
                       rasterized=True)
            ax.scatter(physical(t, 1), physical(t, 2), s=400, marker="*", color="k", label="truth", zorder=5)
            ax.set(xlabel=LABELS["frequency"], ylabel=LABELS["linewidth"], yscale="log",
                   title=rf"$A/\tilde\sigma={r['snr']:.1f}$, $\Delta={r['delta']:.1f}$, efficiency {r['efficiency']:.3f}")
            ax.legend(frameon=False, loc="best", markerscale=2)
            for k, name in enumerate(NAMES):
                ax = fig.add_subplot(grid[k // 3, 1 + k % 3])
                hv, cv, tv = physical(h, k), physical(c, k), physical(t, k)
                lo, hi = np.percentile(np.concatenate([hv, cv]), [0.5, 99.5])
                lo, hi = min(lo, tv), max(hi, tv)
                bins = np.linspace(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo), 40)
                ax.hist(cv, bins, density=True, histtype="stepfilled", color=exact_c, alpha=0.4, label="exact")
                ax.hist(hv, bins, density=True, histtype="step", lw=2.5, color=head_c, label="head")
                ax.axvline(tv, color="k", lw=2)
                ax.set(xlabel=LABELS[name], yticks=[])
            pdf.savefig(fig)
            plt.close(fig)


OUTLIER_STAR = 23          # the star whose exact likelihood failed (A29): its slot among the detected stars


def outlier_star(chain_file=None) -> dict:
    """Study 35's failing star, redrawn on the laptop (its candidates are deterministic from the seeds): the foreign
    transit in its light curve; its exact likelihood at the truth and at the fit's false solution, with the Gaussian
    outlier component it was diagnosed with and with the Cauchy one (``instrument_model.OUTLIER_DOF``); the best of
    the Cauchy likelihood near the truth (Nelder-Mead from it), Δ; and how often the simulator's outliers are extreme,
    over the same candidates. Numbers ``heavy…`` (A29)."""
    import dataclasses

    from scipy.optimize import minimize

    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.stream import PARAMS, draw_stars, stream_rng
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.tasks.detected_weights import detected_stars
    o = OPTIONS
    tokens, data, _, _ = detected_stars(o["n_stars"], o["n_candidates"], 35, 2000, prior="t1-v1")
    tok, sd = tokens[OUTLIER_STAR], data[OUTLIER_STAR]
    gauss = dataclasses.replace(sd, instrument=dataclasses.replace(sd.instrument, outlier_dof=float("inf")))
    truth = np.asarray(tok.theta, float)[None]
    idx = [PARAMS.index(n) for n in NAMES]

    def ll(star, theta):
        return float(np.asarray(exact.log_likelihood([star], theta[None]))[0, 0])

    out = {}
    if chain_file is not None:                                          # the false solution the Gaussian fit found
        with np.load(chain_file) as z:
            chain = z[f"{OUTLIER_STAR}/chain_theta"]
        cand = np.repeat(truth, len(chain), 0)
        cand[:, idx] = chain
        false = cand[np.argmax(np.asarray(exact.log_likelihood([gauss], cand[None]))[0])][None]
        out.update({"heavyGaussFalse": f"{ll(gauss, false):.0f}", "heavyCauchyFalse": f"{ll(sd, false):.0f}",
                    "heavyFalseRatioBp": f"{false[0, PARAMS.index('ratio_bp')]:.1f}"})

    def nll(x):
        th = truth.copy()
        th[0, idx] = np.exp(x)
        return -ll(sd, th)

    x0 = np.log(truth[0, idx])
    best = min((minimize(nll, x0 + d, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-6, "fatol": 1e-3})
                for d in (0.0, 0.05, -0.05)), key=lambda r: r.fun)
    # the simulator's outliers over the same candidates
    library = build_epoch_library(2000, np.random.default_rng(35), split_seed=2026)
    toks, _, ch = draw_stars(o["n_candidates"], stream_rng(35, "validation", 0), library=library, split="validation",
                             prior=TemplatePrior(shape_range=(0.0, 0.0), edges="box"), overrides={"colour": "fixed"})
    rows, orow, otype = ch.rows, ch.outlier_rows["row"], ch.outlier_rows["outlier_type"]
    med = {}
    for key in set(zip(rows["source_id"][orow], rows["band"][orow])):
        med[key] = np.median(rows["value"][(rows["source_id"] == key[0]) & (rows["band"] == key[1])])
    dev = np.array([rows["value"][r] / med[(rows["source_id"][r], rows["band"][r])] - 1 for r in orow])
    foreign = np.abs(dev[otype == "foreign"])
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in toks])
    det = np.flatnonzero((snr > 1) & in_domain(observables(toks), T1))
    pick = det[np.argsort(snr[det])][np.linspace(0, det.size - 1, min(o["n_stars"], det.size)).astype(int)]
    me = rows["source_id"] == ch.truth["source_id"][pick[OUTLIER_STAR]]
    mine = np.isin(orow, np.flatnonzero(me))
    out.update({
        "heavyForeign": f"{np.max(np.abs(dev[mine])):.0f}",
        "heavyGaussTruth": f"{ll(gauss, truth):.0f}", "heavyCauchyTruth": f"{ll(sd, truth):.0f}",
        "heavyCauchyDelta": f"{-best.fun - ll(sd, truth):.1f}",
        "heavyForeignOverOne": f"{100 * np.mean(foreign > 1):.0f}", "heavyForeignOverTen": f"{100 * np.mean(foreign > 10):.0f}",
        "heavyStarsOverOne": str(len({rows["source_id"][r] for r, d in zip(orow, dev) if abs(d) > 1})),
        "heavyCandidates": str(o["n_candidates"])})
    return out


def figures(summary_dir, write_numbers: bool = True):
    rows = load(summary_dir)
    for r in rows:
        print(f"A/σ̃ {r['snr']:7.1f}  Δ {r['delta']:8.1f}  ranks {np.round(r['rank'], 2)}  offset "
              f"{np.round(r['offset'], 1)}  widths × {np.round(r['width_ratio'], 2)}  σ_φ {np.round(r['width'], 4)}  "
              f"dens {r['density_error']:.2f}  eff {r['efficiency']:.3f}  acc {r['acceptance']:.2f}")
    num = numbers(rows)
    for k, v in num.items():
        print(f"{k:20s} {v}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure(rows, support)
        figure_samples(rows, support)
        if write_numbers:
            support.replace_numbers("dw", num)
    return rows


if __name__ == "__main__":
    # python studies/35_detected_weights.py --outlier-star [stars.npz of detected-weights-v1, for the false solution]
    if "--outlier-star" in sys.argv:
        rest = [a for a in sys.argv[1:] if a != "--outlier-star"]
        nums = outlier_star(rest[0] if rest else None)
        for key, value in nums.items():
            print(f"{key:22s} {value}")
        support = study_support()
        if support is not None:
            support.replace_numbers("heavy", nums)
