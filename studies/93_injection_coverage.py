"""
Study 93: can we trust the likelihood? Its posterior's coverage on injected light curves (lab notebook A54, "Can we
trust the likelihood?"; the open questions).

The per-star likelihood ends in one number per star and population density, and the law is only as right as those
numbers. The injections (study 77, A60) showed that at T1's noise the best fit lands on the true alias only about one
time in ten, yet the population is not biased: single faint stars barely constrain it. The danger is where the
likelihood is sharp, the bright and rich-epoch stars that carry much of the law's information: if the template, the
noise model or the outliers are wrong there, the posterior is narrow and wrong. This study asks whether the exact
posterior covers the truth, star by star, on light curves the template does not describe.

v0's run (``injection-coverage-v0``, read; v1 below is the one this file plans):

  coverage  50 tasks (``injection-coverage``): 300 of study 77's mocks at T1's noise (σ = 4 × 10⁻³, realization 0), 150
            real Kepler light curves at DR4's epochs (truth: Yu et al.'s ν_max) and 150 draws of the richer model N (truth:
            its ν_c), a seeded sample over the 199 stars and six sky positions; each with the pipeline's likelihood on
            an adaptive grid of 5 000 cells, the posterior in x = log ν_c under the interim prior, and the truth's
            highest-density rank, raw and smoothed over the alias spacing (0.02 dex). One A100 80 GB, 1 CPU, 16 GB,
            3 hours (six mocks a task; study 91's 5 000-cell grids took 6–20 A100-minutes a star).
  summary   1 task (``template-injection-summary``): the shards into ``results.npz``. genx, 1 CPU, 4 GB, 10 min.

Worst case 150 A100-hours (50 × 3 h), expected about 50. On ceph: 50 shards and one summary, under 1 MB. Reads study 77's
input, ``template-injection-v0/input/mocks.npz``, already on ceph.

**The reading, fixed before the data** (``--read``; figure bq01, numbers cvg): the coverage curve, the share of mocks
whose truth lies inside the α region of highest density against α, for the raw and the smoothed posterior, by kind
and by S/N tercile. On the diagonal: calibrated. Below it (the truth outside more often than α says): the posterior is
too narrow, confidently wrong. Above it: too wide. What it decides: if the bright tercile's raw curve is well below the
diagonal and the smoothed one is on it, the population fit takes the smoothed terms (the comb's envelope, not its
teeth); if both are below, the likelihood's model is wrong where it is sharp, and its errors must be inflated (and the
template revisited) before DR4's bright stars are used; if both are on it, the likelihood is trusted as it is.

**v0 read 2026-11-30 (A54, "Can we trust the likelihood? The first coverage test"):** every curve under the diagonal,
but the posterior used the interim prior, uniform over the grid's range in x, while the truths come from a narrow band
of it (the faint stars' posteriors centred 0.67 dex off the truth): a coverage test is calibrated only under the
prior the truths are drawn from, so v0 is not a verdict on the likelihood.

**v1** (``injection-coverage-v1``): the same 300 mocks and grids, each mock's binned likelihood in x stored
(``--likelihood``), and the reading (``--read-v1``; figure bq02, numbers ``cvo``) scores each under the prior its truth
came from: a Gaussian kernel density of the truths of its kind (Yu et al.'s ν_max of the 199 Kepler giants; model N's
ν_c), its own star left out, the kernel's width by Scott's rule, its centres shrunk so that it keeps the truths'
variance. Mocks whose truth lies beyond the grid's range in x (ν above 5.8 µHz: 4 of v0's 300) cannot be scored
and are left out, counted. The posterior is then the likelihood times that prior;
the raw and smoothed variants (the likelihood smoothed over 0.02 dex before the prior) and the rule fixed before v0's
data are unchanged.

  coverage  10 tasks (``injection-coverage --likelihood``), 30 mocks each (about 27 A100-seconds a mock in v0): one
            A100 80 GB, 1 CPU, 16 GB, 1 hour.
  summary   as v0.

Worst case 10 A100-hours, expected about 2.5. On ceph: 10 shards and one summary, about 2 MB (300 × 1 350 bins).

**The wash-out sweep** (``--sweep``; figure bq03, numbers ``cvs``; A66's decisions): how much information the likelihood
must lose to be calibrated, measured on v1's stored likelihoods at no new cost. For each smoothing width w (0, 0.005,
0.01, 0.02, 0.05 dex: trust the comb's envelope, not its teeth) and each tempering β (1, 0.7, 0.5, 0.35, 0.25, 0.15: the
likelihood raised to β, every error inflated by 1/√β), the coverage at 50 % and 90 % by S/N third and kind, under the
truths' own prior. The answer is the smallest wash-out that calibrates the bright third (its 50 % and 90 % coverages
within two binomial standard errors), and the same for all mocks: more than that throws away information. Tested on
synthetic mocks: calibrated likelihoods need none (β = 1, w = 0), likelihoods twice too narrow fail as they are and are
calibrated at β ≈ 0.25.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/93_injection_coverage.py --machine rusty
    gaia-seismo-jobs submit injection-coverage-v1 --context --resources
    python studies/93_injection_coverage.py --read-v1        # after the fetch
    python studies/93_injection_coverage.py --sweep          # the wash-out it needs
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "injection-coverage-v1"
V0 = "injection-coverage-v0"
MOCKS = "template-injection-v0/input/mocks.npz"            # study 77's input on ceph
TASKS = 10
COVERAGE = {"mocks_file": MOCKS, "kinds": "kepler,N", "sigma": 0.004, "realization": 0, "n_mocks": 300,
            "sample_seed": 93, "max_cells": 5000, "smooth_dex": 0.02, "likelihood": True}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}


def run(local: bool = False):
    """The coverage run (module docstring); ``local``: two tasks, a mock each, small grids."""
    import study_support as support

    from gaia_asteroseismology.tasks import Run, Stage
    local_mocks = str(support.DATA / "template_injection" / "mocks.npz")
    cov = {**COVERAGE, "mocks_file": local_mocks, "n_mocks": 2, "max_cells": 200} if local else COVERAGE
    n = 2 if local else TASKS
    return Run(NAME, (Stage("coverage", "injection-coverage", cov, count=n, resources={} if local else GPU),
                      Stage("summary", "template-injection-summary", {"from_stage": "coverage", "from_count": n},
                            resources={} if local else GENX, depends_on=("coverage",))),
               description="Study 93 v1: the likelihood's coverage on study 77's injections under the truths' prior")


def coverage_curve(rank: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """The share of mocks whose truth is inside the α region of highest density, for each α: P(r < α)."""
    return np.array([np.mean(rank < a) for a in alphas])


def read(path: Path | None = None) -> dict:
    """bq01 and numbers cvg (module docstring)."""
    import matplotlib.pyplot as plt
    import study_support as support
    path = path or support.DATA / "runs" / V0 / "summary" / "results.npz"
    z = dict(np.load(path))
    alphas = np.linspace(0, 1, 41)
    terciles = np.quantile(z["snr"], [1 / 3, 2 / 3])
    groups = {"faint": z["snr"] < terciles[0], "middle": (z["snr"] >= terciles[0]) & (z["snr"] < terciles[1]),
              "bright": z["snr"] >= terciles[1]}
    out, nums = {}, {"cvgMocks": str(z["rank"].size)}
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
        for a, (gname, sel) in zip(axes, groups.items(), strict=True):
            a.plot([0, 1], [0, 1], color="0.6", ls=":")
            for kind, colour in ((0, "tab:blue"), (1, "tab:orange")):
                s = sel & (z["kind"] == kind)
                if s.sum() < 5:
                    continue
                for key, ls in (("rank", "-"), ("rank_smooth", "--")):
                    c = coverage_curve(z[key][s], alphas)
                    a.plot(alphas, c, color=colour, ls=ls, lw=2.2,
                           label=f"{'Kepler' if kind == 0 else 'model N'}, {'raw' if key == 'rank' else 'smoothed'}")
                    w = {0: "Kepler", 1: "N"}[kind] + {"rank": "Raw", "rank_smooth": "Smooth"}[key]
                    nums[f"cvg{gname.capitalize()}{w}Fifty"] = f"{100 * np.mean(z[key][s] < 0.5):.0f}"
                    nums[f"cvg{gname.capitalize()}{w}Ninety"] = f"{100 * np.mean(z[key][s] < 0.9):.0f}"
            a.set(title=f"{gname} third (S/N)", xlabel="credible level α", xlim=(0, 1), ylim=(0, 1))
        axes[0].set_ylabel("truths inside the α region")
        axes[0].legend(loc="upper left", frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bq01_coverage.pdf", bbox_inches="tight")
        plt.close(fig)
    for gname, sel in groups.items():          # the interim prior's mark: the posterior's width and its median's offset
        g = gname.capitalize()
        nums[f"cvg{g}Snr"] = f"{np.median(z['snr'][sel]):.1f}"
        nums[f"cvg{g}Sd"] = f"{np.median(z['post_sd'][sel]):.2f}"
        nums[f"cvg{g}Offset"] = f"{np.median(z['post_median'][sel] - z['x_true'][sel]):+.2f}"
        nums[f"cvg{g}AbsOffset"] = f"{np.median(np.abs(z['post_median'][sel] - z['x_true'][sel])):.2f}"
    nums["cvgSeconds"] = f"{np.median(z['seconds']):.0f}"
    nums["cvgKepler"], nums["cvgModelN"] = str(int(np.sum(z["kind"] == 0))), str(int(np.sum(z["kind"] == 1)))
    support.replace_numbers("cvg", nums)
    out["numbers"] = nums
    return out


def truth_x(inp: dict, kind: int, star) -> np.ndarray:
    """The truths' x = log₁₀ ν [d⁻¹] of a kind's stars: Yu et al.'s ν_max (Kepler, 0) or model N's ν_c (1)."""
    from gaia_asteroseismology.tasks.template_injection import MICROHERTZ_PER_DAY
    star = np.asarray(star, int)
    if kind == 0:
        return np.log10(np.asarray(inp["numax_yu"], float)[star] / MICROHERTZ_PER_DAY)
    return np.log10(np.asarray(inp["nu_N"], float)[star])


def loo_prior(inp: dict, kind: int, star: int, centres: np.ndarray) -> np.ndarray:
    """The prior the truth came from, on the bins: a Gaussian kernel density of the kind's truths, its own star left out
    (Scott's width), the kernels' centres shrunk toward their mean so that the density's variance is the truths' (a
    plain kernel density is wider by the kernel, which makes prior-dominated posteriors too wide: over-coverage, tested),
    normalized over the bins."""
    stars = np.flatnonzero(np.asarray(inp["has_N"], bool)) if kind == 1 else np.arange(len(inp["numax_yu"]))
    others = stars[stars != star]
    x = truth_x(inp, kind, others)
    x = x[np.isfinite(x)]
    sd = np.std(x)
    h = 1.06 * sd * x.size ** -0.2
    x = x.mean() + (x - x.mean()) / np.sqrt(1 + (h / sd) ** 2)   # centres shrunk: the density keeps the truths' variance
    dens = np.exp(-0.5 * ((centres[:, None] - x[None, :]) / h) ** 2).sum(axis=1)
    return dens / dens.sum()


def read_v1(path: Path | None = None, mocks: Path | None = None) -> dict:
    """bq02 and numbers ``cvo`` (module docstring): v1's coverage under the truths' own prior, by kind and S/N third,
    raw and smoothed, the same layout as v0's bq01."""
    import matplotlib.pyplot as plt
    import study_support as support

    from gaia_asteroseismology.tasks.injection_coverage import hpd_rank, smooth_bins
    path = path or support.DATA / "runs" / NAME / "summary" / "results.npz"
    z = dict(np.load(path))
    inp = dict(np.load(mocks or support.DATA / "template_injection" / "mocks.npz"))
    edges = z["edges"]
    centres = 0.5 * (edges[1:] + edges[:-1])
    width = COVERAGE["smooth_dex"] / float(edges[1] - edges[0])
    inside = (z["x_true"] >= edges[0]) & (z["x_true"] < edges[-1])   # a truth beyond the grid's x range is not scored
    z = {k: (v[inside] if k != "edges" and np.ndim(v) and len(v) == len(inside) else v) for k, v in z.items()}
    n = z["rank"].size
    rank, rank_s, sd, off = (np.zeros(n) for _ in range(4))
    rng = np.random.default_rng(93)
    for i in range(n):
        kind, star = int(z["kind"][i]), int(z["star"][i])
        prior = loo_prior(inp, kind, star, centres)
        b = int(np.clip(np.searchsorted(edges, z["x_true"][i]) - 1, 0, centres.size - 1))
        u = float(rng.random())
        like = np.asarray(z["p"][i], float)
        for out, lk in ((rank, like), (rank_s, smooth_bins(like, width))):
            post = lk * prior
            post = post / max(post.sum(), 1e-300)
            out[i] = hpd_rank(post, b, u)
        post = like * prior
        post /= max(post.sum(), 1e-300)
        mean = float(post @ centres)
        sd[i] = np.sqrt(post @ (centres - mean) ** 2)
        off[i] = centres[np.searchsorted(np.cumsum(post), 0.5)] - z["x_true"][i]
    terciles = np.quantile(z["snr"], [1 / 3, 2 / 3])
    groups = {"faint": z["snr"] < terciles[0], "middle": (z["snr"] >= terciles[0]) & (z["snr"] < terciles[1]),
              "bright": z["snr"] >= terciles[1]}
    alphas = np.linspace(0, 1, 41)
    nums = {"cvoMocks": str(n), "cvoOutside": str(int((~inside).sum()))}
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
        for a, (gname, sel) in zip(axes, groups.items(), strict=True):
            a.plot([0, 1], [0, 1], color="0.6", ls=":")
            g = gname.capitalize()
            nums[f"cvo{g}Sd"] = f"{np.median(sd[sel]):.2f}"
            nums[f"cvo{g}AbsOffset"] = f"{np.median(np.abs(off[sel])):.2f}"
            peak = centres[np.argmax(z["p"][sel], axis=1)] - z["x_true"][sel]    # the likelihood's own peak
            nums[f"cvo{g}PeakOffset"] = f"{np.median(peak):+.2f}"
            nums[f"cvo{g}PeakLow"] = f"{100 * np.mean(peak < -0.1):.0f}"
            nums[f"cvo{g}PeakHigh"] = f"{100 * np.mean(peak > 0.1):.0f}"
            for kind, kw in ((0, "Kepler"), (1, "N")):
                s_k = sel & (z["kind"] == kind)
                if s_k.any():
                    nums[f"cvo{g}{kw}Offset"] = f"{np.median(off[s_k]):+.2f}"
                    nums[f"cvo{g}{kw}Low"] = f"{100 * np.mean(off[s_k] < -0.05):.0f}"
                    nums[f"cvo{g}{kw}High"] = f"{100 * np.mean(off[s_k] > 0.05):.0f}"
            for kind, colour, kw in ((0, "tab:blue", "Kepler"), (1, "tab:orange", "N")):
                s = sel & (z["kind"] == kind)
                if s.sum() < 5:
                    continue
                for r, ls, rw in ((rank, "-", "Raw"), (rank_s, "--", "Smooth")):
                    a.plot(alphas, coverage_curve(r[s], alphas), color=colour, ls=ls, lw=2.2,
                           label=f"{'Kepler' if kind == 0 else 'model N'}, {'raw' if rw == 'Raw' else 'smoothed'}")
                    nums[f"cvo{g}{kw}{rw}Fifty"] = f"{100 * np.mean(r[s] < 0.5):.0f}"
                    nums[f"cvo{g}{kw}{rw}Ninety"] = f"{100 * np.mean(r[s] < 0.9):.0f}"
            a.set(title=f"{gname} third (S/N)", xlabel="credible level α", xlim=(0, 1), ylim=(0, 1))
        axes[0].set_ylabel("truths inside the α region")
        axes[0].legend(loc="upper left", frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bq02_coverage_truth_prior.pdf", bbox_inches="tight")
        plt.close(fig)
    support.replace_numbers("cvo", nums)
    return {"rank": rank, "rank_smooth": rank_s, "numbers": nums}


SMOOTH_SWEEP = (0.0, 0.005, 0.01, 0.02, 0.05)          # dex: the likelihood smoothed over w before the prior
TEMPER_SWEEP = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15)        # the likelihood raised to β (errors inflated by 1/√β)
CALIBRATED_SIGMA = 2.0                                  # a group is calibrated if its 50 % and 90 % coverages are
                                                        # within this many binomial standard errors of 50 and 90 %


def load_v1(path: Path | None = None) -> tuple[dict, np.ndarray]:
    """v1's summary, the mocks whose truth lies inside the grid's range in x only (and the mask of those kept)."""
    import study_support as support
    path = path or support.DATA / "runs" / NAME / "summary" / "results.npz"
    z = dict(np.load(path))
    edges = z["edges"]
    inside = (z["x_true"] >= edges[0]) & (z["x_true"] < edges[-1])
    return {k: (v[inside] if k != "edges" and np.ndim(v) and len(v) == len(inside) else v) for k, v in z.items()}, inside


def ranks_v1(z: dict, inp: dict, smooth_dex: float = 0.0, beta: float = 1.0, seed: int = 93) -> np.ndarray:
    """Each mock's randomized highest-density rank of its truth under the posterior ∝ (L smoothed over ``smooth_dex``
    dex)^β × the truths' leave-one-out prior (``loo_prior``): the washed-out likelihood's coverage."""
    from gaia_asteroseismology.tasks.injection_coverage import hpd_rank, smooth_bins
    edges = z["edges"]
    centres = 0.5 * (edges[1:] + edges[:-1])
    width = smooth_dex / float(edges[1] - edges[0])
    rng = np.random.default_rng(seed)                    # the same tie-breaking draws for every setting
    out = np.zeros(z["rank"].size)
    for i in range(out.size):
        like = np.asarray(z["p"][i], float)
        if width > 0:
            like = smooth_bins(like, width)
        like = np.where(like > 0, like / max(like.max(), 1e-300), 0.0) ** beta
        post = like * loo_prior(inp, int(z["kind"][i]), int(z["star"][i]), centres)
        post /= max(post.sum(), 1e-300)
        b = int(np.clip(np.searchsorted(edges, z["x_true"][i]) - 1, 0, centres.size - 1))
        out[i] = hpd_rank(post, b, float(rng.random()))
    return out


def calibrated(rank: np.ndarray, sigma: float = CALIBRATED_SIGMA) -> bool:
    """50 % and 90 % coverages within ``sigma`` binomial standard errors of 50 and 90 %."""
    n = rank.size
    return all(abs(np.mean(rank < a) - a) <= sigma * np.sqrt(a * (1 - a) / n) for a in (0.5, 0.9))


def sweep_v1(path: Path | None = None, mocks: Path | None = None, write: bool = True) -> dict:
    """The wash-out the likelihood needs (A66, decisions): coverage at 50 % and 90 % by S/N third and kind for every
    smoothing width (``SMOOTH_SWEEP``, β = 1) and every tempering (``TEMPER_SWEEP``, no smoothing); the smallest of
    each that calibrates the bright third (``calibrated``), and the same for all mocks. Figure bq03, numbers ``cvs``."""
    import matplotlib.pyplot as plt
    import study_support as support
    z, _ = load_v1(path)
    inp = dict(np.load(mocks or support.DATA / "template_injection" / "mocks.npz"))
    terciles = np.quantile(z["snr"], [1 / 3, 2 / 3])
    groups = {"faint": z["snr"] < terciles[0], "middle": (z["snr"] >= terciles[0]) & (z["snr"] < terciles[1]),
              "bright": z["snr"] >= terciles[1], "all": np.ones(z["snr"].size, bool)}
    kinds = {"kepler": z["kind"] == 0, "N": z["kind"] == 1}
    settings = [("smooth", w, 1.0) for w in SMOOTH_SWEEP] + [("temper", 0.0, b) for b in TEMPER_SWEEP]
    table = []
    for axis, w, b in settings:
        r = ranks_v1(z, inp, w, b)
        row = {"axis": axis, "smooth": w, "beta": b}
        for g, sel in groups.items():
            row[g] = {"fifty": float(np.mean(r[sel] < 0.5)), "ninety": float(np.mean(r[sel] < 0.9)),
                      "ok": calibrated(r[sel]), "n": int(sel.sum())}
            for kname, ksel in kinds.items():
                m = sel & ksel
                row[f"{g}_{kname}"] = {"fifty": float(np.mean(r[m] < 0.5)), "ninety": float(np.mean(r[m] < 0.9)),
                                       "n": int(m.sum())}
        table.append(row)
        print(f"{axis} w={w} β={b}: bright {row['bright']['fifty']:.2f}/{row['bright']['ninety']:.2f} "
              f"all {row['all']['fifty']:.2f}/{row['all']['ninety']:.2f}", flush=True)

    def smallest(axis, group):
        rows = [t for t in table if t["axis"] == axis and t[group]["ok"]]
        if not rows:
            return None
        return min(rows, key=lambda t: t["smooth"]) if axis == "smooth" else max(rows, key=lambda t: t["beta"])
    nums = {"cvsMocks": str(z["rank"].size)}
    for axis, key, word in (("smooth", "smooth", "Smooth"), ("temper", "beta", "Beta")):
        for group in ("bright", "all"):
            pick = smallest(axis, group)
            nums[f"cvs{word}{group.capitalize()}"] = "none" if pick is None else f"{pick[key]:g}"
    smooth_words = {0.0: "Zero", 0.005: "Half", 0.01: "One", 0.02: "Two", 0.05: "Five"}     # in 0.01 dex
    beta_words = {1.0: "One", 0.7: "PointSeven", 0.5: "Half", 0.35: "PointThreeFive", 0.25: "Quarter",
                  0.15: "PointOneFive"}                                                    # LaTeX names take no digits
    for t in table:
        tag = (f"Smooth{smooth_words[t['smooth']]}" if t["axis"] == "smooth" else f"Beta{beta_words[t['beta']]}")
        for g in ("faint", "middle", "bright", "all"):
            nums[f"cvs{tag}{g.capitalize()}Fifty"] = f"{100 * t[g]['fifty']:.0f}"
            nums[f"cvs{tag}{g.capitalize()}Ninety"] = f"{100 * t[g]['ninety']:.0f}"
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    colours = {"faint": "tab:blue", "middle": "tab:orange", "bright": "tab:red", "all": "k"}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for a, axis, key, label in ((axes[0], "smooth", "smooth", "smoothing width w [dex]"),
                                    (axes[1], "temper", "beta", r"tempering $\beta$ (errors $\times1/\sqrt{\beta}$)")):
            rows = [t for t in table if t["axis"] == axis]
            x = [t[key] for t in rows]
            for g, colour in colours.items():
                a.plot(x, [t[g]["ninety"] for t in rows], "o-", color=colour, lw=2.2, label=f"{g}, 90 %")
                a.plot(x, [t[g]["fifty"] for t in rows], "o--", color=colour, lw=1.6, mfc="none")
            a.axhline(0.9, color="0.6", ls=":")
            a.axhline(0.5, color="0.6", ls=":")
            a.set(xlabel=label, ylim=(0, 1))
            if axis == "temper":
                a.invert_xaxis()
        axes[0].set_ylabel("truths inside (solid 90 %, dashed 50 %)")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
        axes[0].set_title("trust the envelope, not the teeth")
        axes[1].set_title("widen every star")
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bq03_coverage_sweep.pdf", bbox_inches="tight")
        plt.close(fig)
    if write:
        support.replace_numbers("cvs", nums)
    return {"table": table, "numbers": nums}


if __name__ == "__main__" and "--sweep" in sys.argv[1:]:
    print(sweep_v1()["numbers"])
if __name__ == "__main__" and "--read-v1" in sys.argv[1:]:
    print(read_v1()["numbers"])
if __name__ == "__main__" and "--read" in sys.argv[1:]:
    print(read()["numbers"])
