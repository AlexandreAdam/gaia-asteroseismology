"""
Study 63: the instrument's fit rehearsed on simulated quiet stars, before DR4 (T1.16; lab notebook A46).

The instrument fit (``star_inference.instrument_fit``, task ``instrument-fit``) is tested on stars drawn by its own
model; here it meets DR4's sampling and a planted instrument it was not written against, through the same file and task
the DR4 campaign will use (``instrument-rehearsal``; ``simulation.quiet_stars``). Each scenario draws quiet stars at the
positions and transits of an epoch library (G 7.5–13.5, BP − RP 0.5–1.6), reported errors from the simulator's error
model, a jitter j(û, G, colour) = level × slope in G × slope in colour × a smooth sky pattern, a drift with calibration
steps, and 1 % outliers from a Student-t (heavier than the fit's Gaussian outlier component). Three scenarios:

  nominal     the fit's own model: one sky factor per pixel shared across G;
  sky_by_g    the sky pattern changes from bright to faint stars: does the sky-halves check see it?
  red_excess  the jitter grows past BP − RP 1.6, where the quiet stars stop: what the giants' colours cost;
  contaminated  a tenth of the quiet stars carry a variability of their own, white, log-uniform 2 × 10⁻⁴–3 × 10⁻³, more
              often among red stars and in the plane (your question, 2026-11-24: the selection does not see everything).

A second stage fits ``nominal`` and ``contaminated`` again with the star-level mixture (``--star-excess``: each quiet
star quiet or carrying an excess of its own, integrated out; ``fit_instrument``'s docstring): does it remove the
contamination, and does it cost nothing on clean stars?

Each scenario's fitted instrument is scored against the truth: the jitter at 5000 simulated giants (positions over the
whole library, as the quiet stars', G 8–13, BP − RP 1.3–3.0) and at the quiet stars' colours, as log(fitted/true); the drift per
30-day bin (error and pull); ε; and the sky-halves χ² per pixel (``sky_halves``: about 1 if the factor is shared).

  rehearsal  4 tasks (one per scenario), 1 CPU, 32 GB, 6 h: 10⁵ stars each (the laptop runs 4 × 3 × 10⁴ in
             ``--local``);
  excess     2 tasks (nominal, contaminated) with the star-level mixture, the same resources; writes per scenario its fit (instrument.npz, summary.json), score_<i>.json and
             arrays_<i>.npz (a few MB each). The fit's time is measured: it sizes the DR4 job (10⁵–10⁶ stars).

Figures bc01 (the jitter at the giants: fitted over true against colour, by scenario), bc02 (the drift: fitted and
true), bc03 (the sky halves: bright η against faint, nominal and sky_by_g), bc04 (the jitter's error at the giants'
positions with contaminated quiet stars, without and with the mixture); numbers ``irh…``.

Usage (the laptop runs the local version; Alexandre submits the full one, planned on the machine that submits):

    python studies/63_instrument_rehearsal.py --local        # 3 × 3 × 10⁴ stars on the laptop, then the figures
    gaia-seismo-jobs plan studies/63_instrument_rehearsal.py --machine rusty-local
    gaia-seismo-jobs submit instrument-rehearsal-v0 --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

from gaia_asteroseismology.tasks import Run, Stage

NAME = "instrument-rehearsal-v0"
SCENARIOS = ("nominal", "sky_by_g", "red_excess", "contaminated")
EXCESS = ("nominal", "contaminated")
FULL = {"scenarios": ",".join(SCENARIOS), "n_stars": 100_000, "n_positions": 20_000, "iterations": 4}
LOCAL = {"scenarios": ",".join(SCENARIOS), "n_stars": 30_000, "n_positions": 10_000, "iterations": 3}
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "06:00:00"}


def run(local: bool = False) -> Run:
    base = LOCAL if local else FULL
    res = {} if local else CPU
    return Run(NAME, (Stage("rehearsal", "instrument-rehearsal", base, count=len(SCENARIOS), resources=res),
                      Stage("excess", "instrument-rehearsal", {**base, "scenarios": ",".join(EXCESS), "star_excess": True},
                            count=len(EXCESS), resources=res)),
               description="Study 63: the instrument's fit rehearsed on simulated quiet stars")


def figures(summary_dir, write_numbers: bool = False, excess_dir=None):
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style
    d = Path(summary_dir)
    e = Path(excess_dir) if excess_dir else d.parent / "excess"
    scores = [json.loads((d / f"score_{i}.json").read_text()) for i in range(len(SCENARIOS))]
    arrays = [dict(np.load(d / f"arrays_{i}.npz")) for i in range(len(SCENARIOS))]
    ex_scores = [json.loads((e / f"score_{i}.json").read_text()) for i in range(len(EXCESS))]
    ex_arrays = [dict(np.load(e / f"arrays_{i}.npz")) for i in range(len(EXCESS))]
    titles = {"nominal": "the fit's model", "sky_by_g": "sky changes with G", "red_excess": "redder stars noisier"}
    with style():
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
        for ax, s, a in zip(axes, scores[:3], arrays[:3], strict=True):
            ax.axvspan(0.5, 1.6, color="0.9", zorder=0)
            ax.scatter(a["giants_arrays/colour"], 100 * np.expm1(a["giants_arrays/log_ratio"]), s=2, color="0.3",
                       rasterized=True)
            ax.axhline(0, color="k", lw=0.8)
            ax.set(xlabel=r"$G_{\rm BP}-G_{\rm RP}$", title=titles[s["scenario"]], ylim=(-60, 60))
        axes[0].set_ylabel("jitter error at the giants [\\%]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bc01_jitter_at_giants.pdf", bbox_inches="tight", dpi=200)
        plt.close(fig)

        a = arrays[0]
        e = a["drift_arrays/edges"]
        mid = 0.5 * (e[1:] + e[:-1])
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        ax.plot(mid, 1e6 * a["drift_arrays/truth"], color="0.5", lw=2, label="planted")
        ax.errorbar(mid, 1e6 * a["drift_arrays/fitted"], 1e6 * a["drift_arrays/error"], fmt="o", ms=3, color="tab:blue",
                    label="fitted")
        ax.set(xlabel="time [d since 2010.0]", ylabel="drift [ppm]")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bc02_drift.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharex=True, sharey=True)
        for ax, i in zip(axes, (0, 1), strict=True):
            a, s = arrays[i], scores[i]
            ok = np.isfinite(a["halves/error_bright"]) & np.isfinite(a["halves/error_faint"])
            ax.scatter(a["halves/eta_bright"][ok], a["halves/eta_faint"][ok], s=4, color="0.3")
            ax.plot([-1, 1], [-1, 1], color="k", lw=0.8)
            ax.set(xlabel=r"sky factor, $G<10.5$ [log]", title=f"{titles[s['scenario']]}: "
                   f"$\\chi^2$/dof = {s['sky_halves']['chi2_per_dof']:.1f}", xlim=(-0.8, 0.8), ylim=(-0.8, 0.8))
        axes[0].set_ylabel(r"sky factor, $G\geq10.5$ [log]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bc03_sky_halves.pdf", bbox_inches="tight")
        plt.close(fig)

        # contaminated quiet stars: the jitter at the giants' positions and magnitudes, at a quiet star's colour
        c = SCENARIOS.index("contaminated")
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        bins = np.linspace(-100, 100, 41)
        for a, label, colour in ((arrays[c], "contaminated, no mixture", "tab:red"),
                                 (ex_arrays[1], "contaminated, mixture", "tab:blue"),
                                 (ex_arrays[0], "clean, mixture", "0.4")):
            err = np.clip(100 * np.expm1(a["quiet_colours_arrays/log_ratio"]), -99, 99)
            ax.hist(err, bins=bins, histtype="step", lw=2, color=colour, label=label, density=True)
        ax.axvline(0, color="k", lw=0.8)
        ax.set(xlabel="jitter error at the giants [\\%]", ylabel="density")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bc04_contamination.pdf", bbox_inches="tight")
        plt.close(fig)

    by = {s["scenario"]: s for s in scores}
    ex = {s["scenario"]: s for s in ex_scores}
    pct = lambda x: f"{100 * np.expm1(x):.0f}"  # noqa: E731
    numbers = {"irhStars": f"{by['nominal']['stars']:,}".replace(",", "\\,"),
               "irhEpochs": f"{by['nominal']['epochs_median']:.0f}",
               "irhJitterTrue": f"{1e3 * by['nominal']['jitter_true_median']:.1f}",
               "irhSigma": f"{1e3 * by['nominal']['sigma_median']:.1f}",
               "irhQuietBias": pct(by["nominal"]["quiet_colours"]["median_log_ratio"]),
               "irhQuietRms": f"{100 * by['nominal']['quiet_colours']['rms_log_ratio']:.0f}",
               "irhGiantBias": pct(by["nominal"]["giants"]["median_log_ratio"]),
               "irhGiantRms": f"{100 * by['nominal']['giants']['rms_log_ratio']:.0f}",
               "irhRedBias": pct(by["red_excess"]["giants"]["median_log_ratio"]),
               "irhRedLow": pct(by["red_excess"]["giants"]["p05"]),
               "irhDriftRms": f"{1e6 * by['nominal']['drift']['rms_truth']:.0f}",
               "irhDriftError": f"{1e6 * by['nominal']['drift']['rms_error']:.0f}",
               "irhDriftPull": f"{by['nominal']['drift']['pull_rms']:.1f}",
               "irhEps": f"{100 * by['nominal']['eps']['fitted_median']:.1f}",
               "irhSkyChiNominal": f"{by['nominal']['sky_halves']['chi2_per_dof']:.1f}",
               "irhSkyChiChange": f"{by['sky_by_g']['sky_halves']['chi2_per_dof']:.1f}",
               "irhSkyCorrNominal": f"{by['nominal']['sky_halves']['correlation']:.2f}",
               "irhSkyCorrChange": f"{by['sky_by_g']['sky_halves']['correlation']:.2f}",
               "irhSkyPixels": str(by["nominal"]["sky_halves"]["pixels"]),
               "irhFitMinutes": f"{by['nominal']['seconds']['fit_with_scale_check'] / 60:.0f}",
               "irhContRms": f"{100 * by['contaminated']['quiet_colours']['rms_log_ratio']:.0f}",
               "irhContBias": pct(by["contaminated"]["quiet_colours"]["median_log_ratio"]),
               "irhContMixRms": f"{100 * ex['contaminated']['quiet_colours']['rms_log_ratio']:.0f}",
               "irhContMixBias": pct(ex["contaminated"]["quiet_colours"]["median_log_ratio"]),
               "irhCleanMixRms": f"{100 * ex['nominal']['quiet_colours']['rms_log_ratio']:.0f}",
               "irhCleanMixBias": pct(ex["nominal"]["quiet_colours"]["median_log_ratio"]),
               "irhVariableTrue": f"{100 * by['contaminated']['variable_true']:.0f}",
               "irhVariableFitted": f"{100 * ex['contaminated']['variable_fitted_median']:.0f}",
               "irhMixMinutes": f"{ex['contaminated']['seconds']['fit_with_scale_check'] / 60:.0f}"}
    if write_numbers:
        support.replace_numbers("irh", numbers)
    print(json.dumps(numbers, indent=1))
    return scores


def local():
    """The local version on the laptop, then the figures and numbers."""
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support

    from gaia_asteroseismology.tasks import run_index
    r = run(local=True)
    out = support.ROOT / "data" / "instrument_rehearsal"
    for stage in r.stages:
        for i in range(stage.count):
            run_index(r, stage.name, i, out, force=True)
    figures(out / "rehearsal", write_numbers=True)


if __name__ == "__main__":
    if "--local" in sys.argv:
        local()
    elif "--figures" in sys.argv:
        figures(Path(sys.argv[sys.argv.index("--figures") + 1]), write_numbers=True)
    else:
        print(__doc__)
