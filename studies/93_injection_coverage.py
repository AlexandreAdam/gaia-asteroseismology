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


**The control** (``injection-coverage-control-v0``, 2026-12-01). v1 found the faint third's likelihoods off the star:
their peaks 0.4--0.5 dex below the truth, the peak's slope on the truth near zero or negative (the middle's and the
bright's follow it), the coverage short under the truths' own prior. Both v1's kinds are richer than the template (real
Kepler light curves, model N), so v1 cannot tell a model error from an error of the inference itself (the amplitude's
Laplace step at low S/N, the grid, the noise model). Study 98 then found the extended background leaves the faint
stars' fits where they were. The control draws its light curves from the template itself (study 77's T: each Kepler
giant's template fit, drawn as a Gaussian process at DR4's epochs), the same noise, grids and reading:

  coverage  10 tasks (``injection-coverage --kinds T``, 150 mocks), as v1. One A100 80 GB, 1 CPU, 16 GB, 1 hour.
  summary   1 task, as v1.

About 1.5 A100-hours. **The reading, fixed before the data** (``--read-control``; numbers ``cvc``, the S/N thirds v1's):
per third, the coverage at 50 % and 90 %, the likelihood's peak against the truth and its slope on the truth, beside
v1's. If the faint control is calibrated and its peaks follow the truth, v1's faint failure is the model's (the real
spectra are not the template); if the faint control fails as v1 does, it is the inference's, and the fix is there.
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

NAME = "injection-coverage-control-v0"     # the control (module docstring, "The control"); v1 below, read
V1 = "injection-coverage-v1"
V0 = "injection-coverage-v0"
MOCKS = "template-injection-v0/input/mocks.npz"            # study 77's input on ceph
TASKS = 10
COVERAGE_V1 = {"prior": "t1-v1", "mocks_file": MOCKS, "kinds": "kepler,N", "sigma": 0.004, "realization": 0, "n_mocks": 300,
               "sample_seed": 93, "max_cells": 5000, "smooth_dex": 0.02, "likelihood": True}
COVERAGE = {**COVERAGE_V1, "kinds": "T", "n_mocks": 150}      # the control: the template's own draws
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
               description="Study 93's control: the likelihood's coverage on mocks drawn from the template itself (study "
                           "77's T), the same stars, noise and grids as v1")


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
    """The truths' x = log₁₀ ν [d⁻¹] of a kind's stars: Yu et al.'s ν_max (Kepler, 0), or the drawn model's ν_c (model
    N, 1; model P, 2; the template itself, 3: the control)."""
    from gaia_asteroseismology.tasks.template_injection import KINDS, MICROHERTZ_PER_DAY
    star = np.asarray(star, int)
    if kind == 0:
        return np.log10(np.asarray(inp["numax_yu"], float)[star] / MICROHERTZ_PER_DAY)
    return np.log10(np.asarray(inp[f"nu_{KINDS[kind]}"], float)[star])


def loo_prior(inp: dict, kind: int, star: int, centres: np.ndarray) -> np.ndarray:
    """The prior the truth came from, on the bins: a Gaussian kernel density of the kind's truths, its own star left out
    (Scott's width), the kernels' centres shrunk toward their mean so that the density's variance is the truths' (a
    plain kernel density is wider by the kernel, which makes prior-dominated posteriors too wide: over-coverage, tested),
    normalized over the bins."""
    from gaia_asteroseismology.tasks.template_injection import KINDS
    stars = (np.flatnonzero(np.asarray(inp[f"has_{KINDS[kind]}"], bool)) if kind > 0
             else np.arange(len(inp["numax_yu"])))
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
    path = path or support.DATA / "runs" / V1 / "summary" / "results.npz"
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
    path = path or support.DATA / "runs" / V1 / "summary" / "results.npz"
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

def diagnose(path: Path, mocks: Path | None = None, terciles=None) -> dict:
    """Per kind and S/N third, of one coverage run's stored likelihoods: the coverage of the 50 % and 90 % regions under
    the truths' own prior, the likelihood's peak against the truth (median offset, share within 0.1 dex) and the slope
    of the peak on the truth (about 1 when the likelihood locks onto the star, near 0 or below when its peak is noise)."""
    import study_support as support

    from gaia_asteroseismology.tasks.injection_coverage import hpd_rank
    z = dict(np.load(path))
    inp = dict(np.load(mocks or support.DATA / "template_injection" / "mocks.npz"))
    edges = z["edges"]
    centres = 0.5 * (edges[1:] + edges[:-1])
    inside = (z["x_true"] >= edges[0]) & (z["x_true"] < edges[-1])
    rng = np.random.default_rng(93)
    rank = np.full(inside.size, np.nan)
    for i in np.flatnonzero(inside):
        prior = loo_prior(inp, int(z["kind"][i]), int(z["star"][i]), centres)
        post = np.asarray(z["p"][i], float) * prior
        post /= max(post.sum(), 1e-300)
        b = int(np.clip(np.searchsorted(edges, z["x_true"][i]) - 1, 0, centres.size - 1))
        rank[i] = hpd_rank(post, b, float(rng.random()))
    peak = centres[np.argmax(z["p"], axis=1)]
    terciles = np.quantile(z["snr"], [1 / 3, 2 / 3]) if terciles is None else terciles
    out = {}
    for k in np.unique(z["kind"]):
        for lab, sel in (("faint", z["snr"] < terciles[0]), ("middle", (z["snr"] >= terciles[0]) & (z["snr"] < terciles[1])),
                         ("bright", z["snr"] >= terciles[1])):
            s = sel & inside & (z["kind"] == k)
            if s.sum() < 5:
                continue
            off = peak[s] - z["x_true"][s]
            out[(int(k), lab)] = {"n": int(s.sum()), "snr": float(np.median(z["snr"][s])),
                                  "cover50": float(np.mean(rank[s] < 0.5)), "cover90": float(np.mean(rank[s] < 0.9)),
                                  "peak_offset": float(np.median(off)), "peak_right": float(np.mean(np.abs(off) < 0.1)),
                                  "slope": float(np.polyfit(z["x_true"][s], peak[s], 1)[0])}
    return {"groups": out, "terciles": terciles}


def read_control(write: bool = True) -> dict:
    """Numbers ``cvc`` (module docstring, "The control"): the control's diagnosis beside v1's, the S/N thirds v1's (v1's
    alone while the control is not fetched)."""
    import study_support as support
    v1 = diagnose(support.DATA / "runs" / V1 / "summary" / "results.npz")
    path = support.DATA / "runs" / NAME / "summary" / "results.npz"
    ctl = diagnose(path, terciles=v1["terciles"]) if path.exists() else {"groups": {}}   # v1's half until it is fetched
    nums = {}
    words = {0: "Kepler", 1: "N", 3: "Template"}
    for res in (ctl, v1):
        for (k, lab), g in res["groups"].items():
            w = f"cvc{words.get(k, str(k))}{lab.capitalize()}"
            nums.update({f"{w}N": str(g["n"]), f"{w}Fifty": f"{100 * g['cover50']:.0f}",
                         f"{w}Ninety": f"{100 * g['cover90']:.0f}", f"{w}PeakOffset": f"{g['peak_offset']:+.2f}",
                         f"{w}Slope": f"{g['slope']:+.2f}"})
    if write:
        support.replace_numbers("cvc", nums)
    return {"control": ctl, "v1": v1, "numbers": nums}


if __name__ == "__main__" and "--read-control" in sys.argv[1:]:
    r = read_control()
    for name in ("v1", "control"):
        for key, g in r[name]["groups"].items():
            print(name, key, {k: round(v, 2) for k, v in g.items()})


def laplace_check(n_faint: int = 4, n_bright: int = 2, write: bool = True) -> dict:
    """Numbers ``cvl``: the amplitude's Laplace step (``class_evidence.laplace_in_box``; ``laplace_in_u`` under the
    log-normal prior before 2026-12-05) against a 2001-node quadrature in ln A under the same prior, along x = log₁₀ ν_c (120 points over the grid's range, the likelihood summed over Q of 10
    and 100 and s of 0.25 and 0.75, c = 1), on Kepler mocks at T1's noise (study 98's input, faint and bright by S/N):
    whether Laplace's error varies with ν_c, which would tilt the faint likelihoods."""
    import jax
    import jax.numpy as jnp
    import study_support as support

    from gaia_asteroseismology.star_inference.batched_evidence import _loglike
    from gaia_asteroseismology.star_inference.grid_evaluator import (
        MODEL,
        CellEvaluator,
        GridPriors,
        _cell,
    )
    from gaia_asteroseismology.star_inference.star_likelihood import StarData
    from gaia_asteroseismology.tasks import lsp_injection as li
    from gaia_asteroseismology.tasks.template_injection import MASKED
    jax.config.update("jax_enable_x64", True)
    inp = li.load_input(support.DATA / "lsp_injection" / "mocks.npz")
    names = "b70,ecl0,b45,b20,bulge,lmc".split(",")
    rng = np.random.default_rng(0)
    snrs, picks = [], []
    for s_ in range(len(inp["numax_yu"])):                 # one mock a Kepler star (set b70), its S/N
        seed = 98 * 1_000_003 + ((((0 * 1000 + s_) * 100 + 0) * 10 + 0) * 100 + 0)
        t, y, sig, truth = li.make_mock(inp, 0, s_, names[0], 0.004, 0, seed)
        ok = sig < MASKED / 10
        snrs.append(np.std(y[ok]) / np.median(sig[ok]))
        picks.append((t[ok], y[ok], sig[ok], float(np.log10(truth[0]))))
    snrs = np.array(snrs)
    q1, q2 = np.quantile(snrs, [1 / 3, 2 / 3])
    chosen = [("faint", i) for i in rng.choice(np.flatnonzero(snrs < q1), n_faint, replace=False)] + \
             [("bright", i) for i in rng.choice(np.flatnonzero(snrs >= q2), n_bright, replace=False)]
    xs = np.linspace(-3.0, -0.3, 120)
    pri = GridPriors()
    rows = []
    def profiles(star):
        a, (u_lo, u_hi), noise = CellEvaluator(star, pri).arrays, pri.u_range, star.noise
        nu = 10 ** xs
        theta = jnp.asarray(np.concatenate([np.column_stack([nu, nu / q, np.full_like(nu, sh), np.ones_like(nu)])
                                            for q in (10.0, 100.0) for sh in (0.25, 0.75)]))
        lap = jax.jit(jax.vmap(lambda th: _cell(a, th, u_lo, u_hi, noise, False, pri.newton_steps, pri.refits,
                                                MODEL)[0]))(theta)
        u = jnp.linspace(u_lo, u_hi, 2001)                   # flat in ln A over the prior's core
        w = jnp.log(jnp.gradient(u)) - jnp.log(u_hi - u_lo)

        def quad(th):
            ll = jax.vmap(lambda uu: _loglike(a, MODEL, tuple(th[k] for k in range(4)), jnp.exp(uu), None, noise,
                                              False).log_likelihood)(u)
            return jax.scipy.special.logsumexp(ll + w)
        qd = jax.jit(jax.vmap(quad))(theta)
        return (np.logaddexp.reduce(np.asarray(lap).reshape(4, -1), 0),
                np.logaddexp.reduce(np.asarray(qd).reshape(4, -1), 0))
    for lab, i in chosen:
        t, y, sig, xt = picks[i]
        pl, pq = profiles(StarData(t, np.zeros(t.size, int), y, sig))
        d = pl - pq
        rows.append({"kind": lab, "snr": float(snrs[i]), "spread": float(d.max() - d.min()),
                     "slope": float(np.polyfit(xs, d, 1)[0]), "same_peak": bool(np.argmax(pl) == np.argmax(pq)),
                     "peak_offset": float(xs[np.argmax(pq)] - xt)})
    faint = [r for r in rows if r["kind"] == "faint"]
    nums = {"cvlFaintStars": str(len(faint)), "cvlFaintSpread": f"{max(r['spread'] for r in faint):.2f}",
            "cvlFaintSlope": f"{max(abs(r['slope']) for r in faint):.2f}",
            "cvlSamePeak": str(sum(r["same_peak"] for r in rows)), "cvlStars": str(len(rows))}
    if write:
        support.replace_numbers("cvl", nums)
    return {"rows": rows, "numbers": nums}


if __name__ == "__main__" and "--laplace" in sys.argv[1:]:
    r = laplace_check()
    for row in r["rows"]:
        print(row)
    print(r["numbers"])

