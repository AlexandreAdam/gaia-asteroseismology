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

**Added 2026-12-02** (bw02, numbers ``sbcFaint…``, ``sbc…Width``): the likelihood at the faint end and at low
frequency. Each mock's posterior median of x less its truth against the true ν_c (µHz), by S/N third, beside what a
posterior equal to the prior gives; the posterior's width of x by third against the prior's; and the faint third's ranks
split at the median of its posterior medians. Planned first with the split on the true ν_c, corrected after the first
reading: conditioned on the truth, an uninformative posterior's ranks pile at 0 or 1 by construction (calibration
holds marginally, or conditioned on what is observed), so that split showed the prior's pull, not a bias.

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
SBC = {"prior": "t1-v1", "mocks_file": MOCKS, "n_mocks": 300, "sigma": 0.004, "seed": 103, "max_cells": 5000}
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
                    a.set_xlabel("Rank")
                ks = stats.kstest(r[key][m], "uniform").pvalue
                word = ("X" if key == "rank_x" else "U") + ("Faint", "Middle", "Bright")[j]
                nums[f"sbc{word}KsP"] = f"{ks:.2f}"
                nums[f"sbc{word}Fifty"] = f"{100 * np.mean(np.abs(r[key][m] - 0.5) < 0.25):.0f}"
                nums[f"sbc{word}Ninety"] = f"{100 * np.mean(np.abs(r[key][m] - 0.5) < 0.45):.0f}"
        fig.supxlabel("Rank: the posterior's mass below the truth", fontsize=11, y=0.0)
        ps.save(fig, "bw01_sbc_ranks.pdf", write)
        nums.update(frequency_split(r, k, write))
        nums.update(information_by_snr(r, write))
    if write:
        support.replace_numbers("sbc", nums)
    return nums


def frequency_split(r: dict, third: np.ndarray, write: bool = True) -> dict:
    """bw02, the faint stars at low frequency (added 2026-12-02, corrected the same day after the first reading): left,
    each mock's posterior median of x = log₁₀ ν_c less its truth against the true ν_c [µHz], by S/N third, with each
    third's running median and, dashed, what a posterior equal to the prior gives (the prior's median less the truth);
    right, the faint third's ranks of x split at the median of its posterior medians (an observable: a split on the
    truth is no calibration test, since an uninformative posterior's ranks then pile at 0 below the prior's centre and
    at 1 above it). Numbers: each half's rank test, the posterior's width of x by S/N third against the prior's."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    from scipy import stats

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    x, med = r["true_x"], r["post_median_x"]
    off = med - x
    nu = per_day_to_microhertz(10.0 ** x)
    px = r["p_x"].astype(float)
    from gaia_asteroseismology.stars.seismic_prior import T1_V1
    lo_x, hi_x = T1_V1.core_x                               # study 93's box: t1-v1's core of ν_c
    centres = np.linspace(lo_x, hi_x, px.shape[1] + 1)
    centres = 0.5 * (centres[1:] + centres[:-1])
    mean = (px * centres).sum(1) / px.sum(1)
    width = np.sqrt((px * (centres - mean[:, None]) ** 2).sum(1) / px.sum(1))
    faint = third == 0
    split = float(np.median(med[faint])) if faint.any() else 0.0
    names, words = ("Faint third", "Middle third", "Bright third"), ("Faint", "Middle", "Bright")
    nums = {"sbcPriorWidth": f"{(hi_x - lo_x) / np.sqrt(12):.2f}",
            **{f"sbc{words[j]}Width": f"{np.median(width[third == j]):.2f}" for j in range(3)}}
    with ps.style():
        fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
        edges = np.geomspace(max(nu.min(), 1e-3), nu.max(), 8)
        grid = np.geomspace(nu.min(), nu.max(), 50)
        ax[0].plot(grid, 0.5 * (lo_x + hi_x) - np.log10(grid / per_day_to_microhertz(1.0)), color="0.4", ls="--", lw=1.2,
                   label="Prior only")
        for j in range(3):
            m = third == j
            ax[0].scatter(nu[m], off[m], s=10, color=ps.COLOURS[j], alpha=0.6, label=names[j])
            idx = np.digitize(nu[m], edges)
            keep = [i for i in range(1, edges.size) if np.sum(idx == i) >= 5]
            ax[0].plot([np.sqrt(edges[i - 1] * edges[i]) for i in keep], [np.median(off[m][idx == i]) for i in keep],
                       color=ps.COLOURS[j], lw=2)
        ax[0].axhline(0, color="0.4", lw=1)
        ax[0].set(xscale="log", xlabel=r"True $\nu_{\max}$ [µHz]", ylabel=r"Posterior median $-$ truth [dex]")
        ax[0].legend(loc="best", fontsize=8)
        bins = np.linspace(0, 1, 11)
        for sel, word, ls in ((faint & (med < split), "Low", "-"), (faint & (med >= split), "High", "--")):
            n = int(sel.sum())
            ax[1].hist(r["rank_x"][sel], bins, histtype="step", lw=2, ls=ls, color=ps.COLOURS[0],
                       label=f"{word} posterior median ({n})")
            nums[f"sbcFaint{word}N"] = str(n)
            nums[f"sbcFaint{word}KsP"] = f"{stats.kstest(r['rank_x'][sel], 'uniform').pvalue:.2f}" if n else "--"
        ax[1].axhline(max(int(np.sum(faint & (med < split))), 1) / 10, color="0.5", lw=1)
        ax[1].set_ylim(0, 1.45 * ax[1].get_ylim()[1])                   # room for the legend above the bars
        ax[1].set(xlabel=r"Rank of $\nu_{\max}$ (faint third)", ylabel="Number of mocks")
        ax[1].legend(loc="upper center", fontsize=8)
        ps.save(fig, "bw02_sbc_faint_frequency.pdf", write)
    return nums


SNR_BINS = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 6.0, np.inf)   # bw03's bins, finer than the thirds near S/N 1


def information_by_snr(r: dict, write: bool = True) -> dict:
    """bw03, where a star starts to tell its ν_c (added 2026-12-02, after the reading, for the faint stars' cut): each
    mock's posterior width of x = log₁₀ ν_c and the information it gains over the prior (the posterior's Kullback–Leibler
    divergence from the uniform prior, in bits; at most log₂ of the bins, a posterior inside one), against its S/N, with
    the medians in ``SNR_BINS``; the width floored at the binning's own resolution. Numbers: the median
    width and information per bin (``sbcWidthBin…``, ``sbcInfoBin…``, bins A–H)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    px = r["p_x"].astype(float)
    p = px / px.sum(1, keepdims=True)
    from gaia_asteroseismology.stars.seismic_prior import T1_V1
    lo_x, hi_x = T1_V1.core_x
    c = np.linspace(lo_x, hi_x, p.shape[1] + 1)
    c = 0.5 * (c[1:] + c[:-1])
    mean = (p * c).sum(1)
    floor = (hi_x - lo_x) / p.shape[1] / np.sqrt(12)                # a posterior inside one bin: the binning's limit
    width = np.maximum(np.sqrt((p * (c - mean[:, None]) ** 2).sum(1)), floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        info = np.nansum(np.where(p > 0, p * np.log2(p * p.shape[1]), 0.0), 1)
    snr = r["snr"]
    nums, centres, w_med, i_med = {}, [], [], []
    for b, (lo, hi) in enumerate(zip(SNR_BINS[:-1], SNR_BINS[1:], strict=True)):
        m = (snr >= lo) & (snr < hi)
        letter = "ABCDEFGH"[b]
        nums[f"sbcWidthBin{letter}"] = f"{np.median(width[m]):.2f}" if m.any() else "--"
        nums[f"sbcInfoBin{letter}"] = f"{np.median(info[m]):.1f}" if m.any() else "--"
        nums[f"sbcCountBin{letter}"] = str(int(m.sum()))
        if m.sum() >= 5:
            centres.append(np.median(snr[m]))
            w_med.append(np.median(width[m]))
            i_med.append(np.median(info[m]))
    with ps.style():
        fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2), sharex=True)
        for a, v, med, label in ((ax[0], width, w_med, r"Posterior width of $\log_{10}\nu_{\max}$ [dex]"),
                                 (ax[1], info, i_med, "Information over the prior [bits]")):
            a.scatter(np.maximum(snr, 0.03), v, s=8, color=ps.COLOURS[0], alpha=0.5)
            a.plot(centres, med, color="k", lw=2)
            a.axvline(1.0, color="0.5", ls="--", lw=1)
            a.set(xscale="log", xlabel="Signal-to-noise ratio", ylabel=label)
        ax[0].axhline((hi_x - lo_x) / np.sqrt(12), color="0.4", ls=":", lw=1.2)
        ax[0].text(100, (hi_x - lo_x) / np.sqrt(12) * 1.25, "The prior", fontsize=9, color="0.3", ha="center")
        ax[0].set_yscale("log")
        ax[0].set_ylim(floor * 0.7, 2.0)
        ps.save(fig, "bw03_sbc_information.pdf", write)
    return nums


BAND_L = (2.0, 2.25, 2.5, 2.75, 3.0, 3.2, 3.4)     # log L along T1's band (the runbook's table, 2026-12-02)
BAND_WORDS = {2.0: "TwoZero", 2.25: "TwoQuarter", 2.5: "TwoHalf", 2.75: "TwoThreeQuarters", 3.0: "ThreeZero",
              3.2: "ThreeTwo", 3.4: "ThreeFour"}
BAND_G = 11.0                                  # a mid-range magnitude: the per-epoch noise is ~2 ppt from G 9 to 13
JITTER = 1.2e-3                                # the instrument's excess noise (study 63), until DR4's fit is read


def band_snr(write: bool = True) -> dict:
    """Where the per-star cut (S/N 1, bw03) falls along T1's band: at each log L, ν_max from the population model's
    relations, T_eff 300 K below the band's hot edge (the branch's ridge), the amplitude from the population model's
    amplitude relation (A ∝ ν_max^−0.71, Kepler-calibrated), the per-epoch noise the simulator's per-transit error at
    ``BAND_G`` with ``JITTER`` added, and S/N = A / σ (the mocks' definition). Numbers ``sbn…`` (not ``sbc``: the
    reading replaces its own prefix)."""
    import study_support as support

    from gaia_asteroseismology.amortized.domain import T1
    from gaia_asteroseismology.conventions import microhertz_to_per_day
    from gaia_asteroseismology.population_inference import population_model as pm
    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    from gaia_asteroseismology.simulation.star_data import relative_error
    rel = pm.AmplitudeRelation()
    sigma = float(np.hypot(relative_error(per_transit_error(BAND_G)), JITTER))
    nums = {"sbnSigma": f"{1e3 * sigma:.1f}"}
    rows = []
    for ell in BAND_L:
        nu = pm.numax_range_microhertz(pm.default_population(log_l_range=(ell, ell + 1e-6)))[0]
        teff = float(T1.hot_edge(ell)) - 300.0
        amp = float(10 ** rel.mean_log(microhertz_to_per_day(nu), teff))
        key = BAND_WORDS[ell]
        nums.update({f"sbn{key}Numax": f"{nu:.2g}", f"sbn{key}Amp": f"{1e3 * amp:.2f}",
                     f"sbn{key}Snr": f"{amp / sigma:.2f}", f"sbn{key}SnrTwice": f"{2 * amp / sigma:.2f}"})
        rows.append((ell, nu, teff, 1e3 * amp, amp / sigma, 2 * amp / sigma))
    print(f"per-epoch noise at G {BAND_G:g}: {1e3 * sigma:.2f} ppt")
    print(" log L  numax [µHz]  Teff [K]  A [ppt]   S/N   S/N at 2x")
    for r in rows:
        print(f" {r[0]:5.2f}  {r[1]:10.2f}  {r[2]:8.0f}  {r[3]:7.2f}  {r[4]:5.2f}  {r[5]:6.2f}")
    if write:
        support.replace_numbers("sbn", nums)
    return nums


if __name__ == "__main__":
    if "--band-snr" in sys.argv[1:]:
        band_snr()
    if "--read" in sys.argv[1:]:
        print(read())
