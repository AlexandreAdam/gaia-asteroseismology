"""
Study 93: can we trust the likelihood? Its posterior's coverage on injected light curves (lab notebook A54, "Can we
trust the likelihood?"; the open questions).

The per-star likelihood ends in one number per star and population density, and the law is only as right as those
numbers. The injections (study 77, A60) showed that at T1's noise the best fit lands on the true alias only about one
time in ten, yet the population is not biased: single faint stars barely constrain it. The danger is where the
likelihood is sharp, the bright and rich-epoch stars that carry much of the law's information: if the template, the
noise model or the outliers are wrong there, the posterior is narrow and wrong. This study asks whether the exact
posterior covers the truth, star by star, on light curves the template does not describe.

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

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/93_injection_coverage.py --machine rusty
    gaia-seismo-jobs submit injection-coverage-v0 --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "injection-coverage-v0"
MOCKS = "template-injection-v0/input/mocks.npz"            # study 77's input on ceph
TASKS = 50
COVERAGE = {"mocks_file": MOCKS, "kinds": "kepler,N", "sigma": 0.004, "realization": 0, "n_mocks": 300,
            "sample_seed": 93, "max_cells": 5000, "smooth_dex": 0.02}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "03:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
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
               description="Study 93: the likelihood's posterior coverage on study 77's injections (grid, 300 mocks)")


def coverage_curve(rank: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """The share of mocks whose truth is inside the α region of highest density, for each α: P(r < α)."""
    return np.array([np.mean(rank < a) for a in alphas])


def read(path: Path | None = None) -> dict:
    """bq01 and numbers cvg (module docstring)."""
    import matplotlib.pyplot as plt
    import study_support as support
    path = path or support.DATA / "runs" / NAME / "summary" / "results.npz"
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
    support.replace_numbers("cvg", nums)
    out["numbers"] = nums
    return out


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    print(read()["numbers"])
