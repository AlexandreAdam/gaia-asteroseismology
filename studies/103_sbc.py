"""
Study 103: simulation-based calibration of the per-star posterior (lab notebook A66, "Check 3's result: the control fails
too", its proposal; the open questions).

Study 93's coverage tests failed on the faint stars even for light curves drawn from the template itself (the control),
so the fault is in the inference or in the test, not in the template. Coverage is guaranteed only when the truths come
from the posterior's whole prior, and study 93 matched the prior in x = log ν_c alone: the spacing, the amplitude, Q and s
kept the grid's broad interim priors while the truths came from particular values. This study removes that doubt: every
parameter is drawn from the inference's own prior, and the truth's rank in the posterior must then be uniform, whatever
the noise, the sampling or the aliases, if the inference (the likelihood's evaluation, the amplitude's Laplace, the
quadratures in Q and s, the adaptive grid) is right.

  sbc       ``sbc-coverage``: 300 mocks, every parameter from ``GridPriors`` (x, u uniform over study 93's box; log Q
            uniform on [log 0.5, 4]; s uniform on [0, 1]; ln A normal about ln 0.01, a decade wide); the nested template's
            light curve on one of study 77's six DR4 epoch sets, white noise 4 × 10⁻³ (T1's, as study 93); the same grid
            (5 000 cells) and the truth's rank in the posterior's marginals of x and u, and its highest-density rank in x.
            10 tasks of 30 mocks; one A100 80 GB, 1 CPU, 16 GB, 2 hours (study 93: about 27 A100-seconds a mock; the
            prior's bright and rich mocks cost more).
  summary   ``template-injection-summary``: the shards into ``results.npz``. genx, 1 CPU, 4 GB, 10 minutes.

Worst case 20 A100-hours (10 × 2 h), expected about 2.5. On ceph: 10 shards and one summary, about 3 MB. Reads study 77's
input ``template-injection-v0/input/mocks.npz`` (its epoch sets), already on ceph.

**The reading, fixed before the data** (``--read``; figure bw01, numbers ``sbc``): the histograms of the ranks of x and u
(20 bins, the band where 99 % of a uniform's histograms fall), by S/N third (A/σ), and the empirical CDF of each rank less
the uniform's, with its 95 % band. What it decides:

* all flat: the inference is calibrated; study 93's faint failure was the test's priors, and the per-star likelihood is
  used as it is (A66's withdrawal of model error stands, the rehearsal's G bins remain the check for the law);
* a ∪ shape (ranks piled at 0 and 1) in a third: the posterior too narrow there, overconfident: the grid's resolution or
  the Laplace in A, to be found before DR4's faint stars are trusted per star;
* a ∩ shape: too wide, conservative (information left on the table, not a bias);
* a slope (ranks piled to one side): a bias, in x or u, in that third, the most serious finding.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/103_sbc.py --machine rusty
    gaia-seismo-jobs submit sbc-v0 --context --resources

then, after ``fetch``: ``python studies/103_sbc.py --read``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "sbc-v0"
MOCKS = "template-injection-v0/input/mocks.npz"            # study 77's input on ceph (its epoch sets)
TASKS = 10
SBC = {"mocks_file": MOCKS, "n_mocks": 300, "sigma": 0.004, "seed": 103, "max_cells": 5000}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}


def run(local: bool = False):
    """The run (module docstring); ``local``: two tasks, one mock each, small grids."""
    import study_support as support

    from gaia_asteroseismology.tasks import Run, Stage
    opts = {**SBC, "mocks_file": str(support.DATA / "template_injection" / "mocks.npz"), "n_mocks": 2,
            "max_cells": 200} if local else SBC
    n = 2 if local else TASKS
    return Run(NAME + ("-local" if local else ""),
               (Stage("sbc", "sbc-coverage", opts, count=n, resources={} if local else GPU),
                Stage("summary", "template-injection-summary", {"from_stage": "sbc", "from_count": n},
                      resources={} if local else GENX, depends_on=("sbc",))),
               description="Study 103: simulation-based calibration of the grid's per-star posterior (every parameter "
                           "from the inference's prior, the truth's rank)")


def read(results=None, write: bool = True) -> dict:
    """bw01 and the numbers ``sbc`` (module docstring)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    from scipy import stats
    path = Path(results) if results else support.DATA / "runs" / NAME / "summary" / "results.npz"
    r = dict(np.load(path))
    snr = r["snr"]
    thirds = np.quantile(snr, [0, 1 / 3, 2 / 3, 1])
    k = np.clip(np.digitize(snr, thirds[1:-1]), 0, 2)
    names = ("Faint third", "Middle third", "Bright third")
    nums = {"sbcMocks": str(snr.size)}
    with ps.style():
        fig, ax = plt.subplots(2, 3, figsize=(ps.WIDTH, 4.8), sharex=True)
        bins = np.linspace(0, 1, 21)
        for j in range(3):
            m = k == j
            n = int(m.sum())
            lo, hi = stats.binom.ppf([0.005, 0.995], n, 1 / 20)
            for row, (key, label) in enumerate((("rank_x", r"Rank of $\nu_{\max}$"), ("rank_u", r"Rank of $\Delta\nu$"))):
                a = ax[row, j]
                a.axhspan(lo, hi, color="0.88", lw=0)
                a.axhline(n / 20, color="0.5", lw=1)
                a.hist(r[key][m], bins, histtype="step", lw=2, color=ps.COLOURS[row])
                if row == 0:
                    a.set_title(f"{names[j]} ({n})")
                if j == 0:
                    a.set_ylabel(f"{label}\nNumber of mocks")
                if row == 1:
                    a.set_xlabel("Rank (posterior mass below the truth)")
                ks = stats.kstest(r[key][m], "uniform").pvalue
                word = ("X" if key == "rank_x" else "U") + ("Faint", "Middle", "Bright")[j]
                nums[f"sbc{word}KsP"] = f"{ks:.2f}"
                nums[f"sbc{word}Fifty"] = f"{100 * np.mean(np.abs(r[key][m] - 0.5) < 0.25):.0f}"
                nums[f"sbc{word}Ninety"] = f"{100 * np.mean(np.abs(r[key][m] - 0.5) < 0.45):.0f}"
        ps.save(fig, "bw01_sbc_ranks.pdf", write)
    if write:
        support.replace_numbers("sbc", nums)
    return nums


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        print(read())
