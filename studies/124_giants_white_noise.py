"""
Study 124: T1's giants' own white noise, from their short-lag pairs (PLAN T1.25; ``tasks.short_lag``; lab notebook
A75).

**The question** (Alexandre, 2026-12-04): the jitter the stage adds to Gaia's reported errors (j ≈ 0.6–0.8 ppt, fitted on
quiet dwarfs and subgiants) may be the stars' own variability read as instrument noise. If so it washes out signal the
template's Harvey part should take, and Gaia's reported errors should stand alone. The giants answer it themselves:
Gaia sees each one in its two fields of view 106.5 minutes apart and again 253.5 minutes later, and a T1 giant's signal
(days) barely changes over either. The white noise beyond the reported σ is j(λ) at each lag λ
(``instrument_fit.short_lag_jitter``, with the fields' offset and the outlier mixture), and its value at zero lag,
extrapolated with the signal's variance linear in λ (exact for a random walk) or quadratic (for a signal smooth over
hours), is what the instrument adds, signal-free (the two bracket it where the signal's correlation time is long
against the lags; a granulation decorrelating within a few hours makes both read it high):

    j(0)² = j₁² − (j₂² − j₁²) λ₁/(λ₂ − λ₁)         or         j₁² − (j₂² − j₁²) λ₁²/(λ₂² − λ₁²).

**Local** (``python studies/124_giants_white_noise.py``): the 1 200 DR4 giants of the two pilots' light-curve files
(``dr4-grid-pilot-v0``, ``dr4-npe-pilot-v0``), by G, beside the jitter the bright run's instrument applies and the
median reported σ. **On rusty** (``run()``, ``dr4-short-lag-v0``): every T1 candidate in the network pilot's clean files
(the widened common windows), in T1's band by thermometer v4 (``short-lag``: 32 genx tasks of 8 files), the table by
G × colour (``short-lag-summary``); ``figures(summary_dir)`` reads its ``short_lag.npz``.

Found (2026-12-04, the 1 200 pilot giants): j at 106.5 min 0.8–1.4 ppt and at 253.5 min 1.05–1.7 (the giants' own
signal adds with lag), j(0) 0.6–1.2 ppt (linear) against an applied 0.63–0.74 and a reported σ of 0.46–0.67: the
jitter is the instrument's, white at zero lag, and if anything low for G < 11. Gaia's reported errors alone would be
about half the white noise. Figure ``gwn01``, numbers ``gwn``.

Usage:

    python studies/124_giants_white_noise.py                                   # the pilots' giants (local)
    gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty   # every T1 candidate (Alexandre)
    gaia-seismo-jobs submit dr4-short-lag-v0 --context --resources
    STUDY124_RUN=instrument gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty   # the floor
    gaia-seismo-jobs submit dr4-instrument-giants-v1 --context --resources     # v1: no held-out sky, 8 sky folds
    STUDY124_RUN=errors gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty   # the error table
    gaia-seismo-jobs submit dr4-instrument-errors-v0 --context --resources

**The cluster's table** (2026-12-04, ``dr4-short-lag-v0``, 903 546 giants in 25 G × colour bins): the white noise at
zero lag rises with colour far past the jitter applied (~0.7 ppt): 0.3–0.8 ppt at BP − RP 1–1.6, 1–3 ppt at 2.5–3.2,
1.7–6.3 ppt beyond 3.2, the bins' j at the two lags nearly equal (white, not the signal). The grid pilot's ν_max excess
follows it (study 112's ``gpf`` by colour). **The floor** (``instrument_run``, ``dr4-instrument-giants-v1``): every
star's jitter max(j₀ e^η, the giants' j(0)) (``InstrumentFit.with_giants``); figure ``gwn02``, numbers ``gwc``. v0's
table (and its floor, ``dr4-instrument-giants-v0``, retired) included DR4's held-out sky; v1 refits it from the same
shards without it, and by sky fold (Alexandre, 2026-12-04: the held-out sky is kept even from the noise model).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

NAME = "dr4-short-lag-v0"
CLEAN = "dr4-npe-pilot-v0/clean-list"            # the widened common windows (register C7)
BATCHES, TASKS = 256, 32
THERMOMETER = "dr4-thermometer-v4/thermo-summary/thermometer.npz"
INSTRUMENT = "dr4-bright-grid-v0/instrument/instrument.npz"
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
RES = {"short-lag": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00", "environment": CPU_ENV},
       "summary": {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "02:00:00", "environment": CPU_ENV}}
PILOTS = (support.DATA / "runs" / "dr4-grid-pilot-v0" / "pilot" / "pilot.h5",
          support.DATA / "runs" / "dr4-npe-pilot-v0" / "pilot" / "pilot.h5")
LOCAL_INSTRUMENT = support.DATA / "runs" / INSTRUMENT
WORDS = ("One", "Two", "Three", "Four", "Five")


GIANT_INSTRUMENT = "dr4-instrument-giants-v1"   # the giants' floor without the held-out sky (2026-12-04; v0 retired:
                                                # its table included the held-out lune and bulge wedge)
FOLDS = 8                                       # the table refitted with each sky sector left out (``fold_by_sky``)


def run(local: bool = False):
    """Every T1 candidate's pairs, then the table (module docstring); with ``STUDY124_RUN=instrument``, the instrument
    file with the giants' floor from that table (``GIANT_INSTRUMENT``)."""
    import os
    if os.environ.get("STUDY124_RUN") == "instrument":
        return instrument_run(local)
    if os.environ.get("STUDY124_RUN") == "errors":
        return errors_run(local)
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else TASKS
    return Run(NAME, (
        Stage("short-lag", "short-lag", {"clean": CLEAN, "batches": BATCHES, "thermometer": THERMOMETER,
                                         "instrument": INSTRUMENT}, count=n, resources=res("short-lag")),
        Stage("summary", "short-lag-summary", {"from_stage": "short-lag", "from_count": n},
              resources=res("summary"), depends_on=("short-lag",)),
    ), description="Study 124: T1's giants' own white noise from their short-lag pairs, by G and colour, beside the "
                   "applied jitter and the reported errors")


def instrument_run(local: bool = False):
    """The giants' floor without DR4's held-out sky (``GIANT_INSTRUMENT``, v1; 2026-12-04, Alexandre: the held-out sky is
    kept even from the noise model): ``summary`` refits the table from ``dr4-short-lag-v0``'s shards with the held-out
    stars dropped, and again with each of the ``FOLDS`` sky sectors left out (cross-validation, not a held-out set);
    ``instrument`` writes the bright run's instrument with that table's floor, the file every later star stage reads."""
    from gaia_asteroseismology.tasks import Run, Stage
    summary_res = {} if local else {**RES["summary"], "time": "06:00:00"}    # v0's table took 26 min; 1 + 8 fits
    return Run(GIANT_INSTRUMENT, (
        Stage("summary", "short-lag-summary", {"from_dir": f"{NAME}/short-lag", "from_count": 1 if local else TASKS,
                                               "hold_out_sky": "test", "folds": FOLDS}, resources=summary_res),
        Stage("instrument", "instrument-giants", {"instrument": INSTRUMENT,
                                                  "table": f"{GIANT_INSTRUMENT}/summary/short_lag.npz"},
              resources={} if local else {**RES["summary"], "mem": "4G", "time": "00:15:00"},
              depends_on=("summary",)),
    ), description="Study 124: the giants' floor v1, the table refitted without DR4's held-out sky and by sky fold, "
                   "j = max(j0 e^eta, the giants' zero-lag white noise by G and colour)")


ERROR_INSTRUMENT = "dr4-instrument-errors-v0"   # the calibrated error model (T1.25 (e); 2026-12-04)


def errors_run(local: bool = False):
    """The calibrated error table and its instrument (``ERROR_INSTRUMENT``; ``STUDY124_RUN=errors``): ``errors`` measures,
    from ``dr4-short-lag-v0``'s shards without DR4's held-out sky, each (G, colour) bin's per-epoch variance in cells of
    reported σ at zero lag and the line s σ² + j² through them, and refits it with each sky sector left out, the left-out
    sector's pulls the test (``tasks.short_lag.error_table``); ``instrument`` writes the bright run's instrument with
    that model (every star's noise s σ² + (j e^η)²)."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(ERROR_INSTRUMENT, (
        Stage("errors", "short-lag-errors", {"from_dir": f"{NAME}/short-lag", "from_count": 1 if local else TASKS,
                                             "hold_out_sky": "test", "folds": FOLDS},
              resources={} if local else {**RES["summary"], "time": "03:00:00"}),
        Stage("instrument", "instrument-errors", {"instrument": INSTRUMENT,
                                                  "errors": f"{ERROR_INSTRUMENT}/errors/error_table.npz"},
              resources={} if local else {**RES["summary"], "mem": "4G", "time": "00:15:00"},
              depends_on=("errors",)),
    ), description="Study 124: the calibrated error table (scale and floor by G and colour, cells of reported sigma, "
                   "no held-out sky, 8 sky folds) and its instrument")


def pilot_stars() -> dict:
    """The two pilots' giants (G rows, relative flux about 0) as ``short_lag.fit_bins`` takes them."""
    import h5py

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks.short_lag import star_pairs
    fitted = InstrumentFit.from_npz(LOCAL_INSTRUMENT)
    out = {k: [] for k in ("source_id", "G", "bp_rp", "sigma", "j_applied", "short", "next")}
    seen = set()
    for path in PILOTS:
        with h5py.File(path) as h:
            src = {k: h[f"sources/{k}"][()] for k in ("source_id", "start", "count", "G", "bp_rp")}
            lc = {k: h[f"lightcurves/{k}"][()] for k in ("time", "value", "error", "band", "fov")}
        for k, sid in enumerate(src["source_id"]):
            if int(sid) in seen:
                continue
            seen.add(int(sid))
            s = slice(src["start"][k], src["start"][k] + src["count"][k])
            g = lc["band"][s] == 0
            v = lc["value"][s][g]
            med = np.median(v)
            p = star_pairs(lc["time"][s][g], v / med - 1.0, lc["error"][s][g] / med, lc["fov"][s][g])
            G, c = float(src["G"][k]), float(src["bp_rp"][k])
            for name, val in (("source_id", int(sid)), ("G", G), ("bp_rp", c),
                              ("sigma", float(np.median(lc["error"][s][g] / med))),
                              ("j_applied", float(fitted.jitter(int(sid), G, c)[0])), ("short", p["short"]),
                              ("next", p["next"])):
                out[name].append(val)
    for k in ("source_id", "G", "bp_rp", "sigma", "j_applied"):
        out[k] = np.asarray(out[k])
    return out


def table_figure(table: dict, name: str, write: bool = True):
    """j at both lags, j(0) between its two extrapolations, the applied jitter and the reported σ, against G (one
    line per colour bin where the table has several)."""
    import matplotlib.pyplot as plt
    colours = sorted({(a, b) for a, b in zip(table["c_lo"], table["c_hi"], strict=True)})
    with ps.style():
        fig, axs = plt.subplots(1, len(colours), figsize=(ps.WIDTH if len(colours) == 1 else 1.6 * ps.WIDTH,
                                                          0.62 * ps.WIDTH), sharey=True, squeeze=False)
        for ax, (a, b) in zip(axs[0], colours, strict=True):
            m = (table["c_lo"] == a) & np.isfinite(table["j_short"])
            g = 0.5 * (table["G_lo"][m] + table["G_hi"][m])
            k = 1e3
            ax.fill_between(g, k * table["j0_linear"][m], k * table["j0_quadratic"][m], color=ps.COLOURS[0], alpha=0.25,
                            label="extra white noise at zero lag")
            ax.plot(g, k * table["j_short"][m], "o-", color=ps.COLOURS[2], lw=2, label="extra white noise, 1.8 h apart")
            ax.plot(g, k * table["j_next"][m], "s-", color=ps.COLOURS[3], lw=2, label="extra white noise, 4.2 h apart")
            ax.plot(g, k * table["j_applied"][m], "k--", lw=2, label="jitter the stage applies")
            ax.plot(g, k * table["sigma"][m], ":", color=ps.COLOURS[5], lw=2, label="Gaia's reported error")
            ax.set_xlabel("$G$ [mag]")
            if len(colours) > 1:
                ax.set_title(f"$BP-RP$ {a:.1f}--{b:.1f}")
        axs[0][0].set_ylabel("Per-epoch noise [ppt]")
        axs[0][min(1, len(colours) - 1)].legend(frameon=False, fontsize="small", loc="upper center")
        ps.save(fig, name, write)


def sky_figure(write: bool = True) -> dict:
    """gwn03: where the noise model is fitted. T1's candidates in its band (thermometer v5) and G range, per HEALPix
    pixel: left, how many stars the table's fit uses (DR4's held-out sky left white: never fitted); right, each pixel's
    sky sector (``fold_by_sky``, the table refitted with each left out). Returns the counts (numbers ``gws``)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.tasks.rehearsal import fold_by_sky, held_out_by_sky
    with np.load(support.DATA / "runs" / "dr4-thermometer-v5" / "slim" / "thermometer.npz") as z:
        th = {k: z[k] for k in ("source_id", "ell", "teff", "status")}
    with np.load(support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz") as z:
        G = z["phot_g_mean_mag"]
    band = (th["status"] == 0) & ps.t1_inside(th["teff"], th["ell"]) & (G >= 8.0) & (G <= 13.0)
    sid = th["source_id"][band].astype(np.int64)
    held = held_out_by_sky(sid, "test")
    fold = fold_by_sky(sid, FOLDS)
    level = 5
    n = np.bincount((sid[~held] // ps.GAIA_ID_SHIFT) >> (2 * (12 - level)), minlength=12 * 4**level).astype(float)
    n[n == 0] = np.nan
    folds_map = ps.pixel_means(sid[~held], fold[~held].astype(float), level)
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        ps.sky_map(fig, 121, n, "Stars in the noise fit per pixel", log=True,
                   title="The fit's stars (held-out sky white)")
        ps.sky_map(fig, 122, folds_map, "Sky sector left out in turn", cmap="tab10", vmin=-0.5, vmax=7.5,
                   title="The cross-validation's sectors", latitude_label=False)
        ps.save(fig, "gwn03_noise_fit_sky.pdf", write)
    return {"gwsStars": f"{int((~held).sum()):,}".replace(",", r"\,"),
            "gwsHeld": f"{int(held.sum()):,}".replace(",", r"\,"),
            "gwsHeldShare": f"{100 * held.mean():.1f}"}


def numbers(table: dict, prefix: str = "gwn") -> dict:
    nums = {}
    for i, w in enumerate(WORDS[:table["stars"].size]):
        nums.update({f"{prefix}{w}Stars": f"{int(table['stars'][i]):,}".replace(",", r"\,"),
                     f"{prefix}{w}Sigma": f"{1e3 * table['sigma'][i]:.2f}",
                     f"{prefix}{w}Short": f"{1e3 * table['j_short'][i]:.2f}",
                     f"{prefix}{w}Next": f"{1e3 * table['j_next'][i]:.2f}",
                     f"{prefix}{w}ZeroLin": f"{1e3 * table['j0_linear'][i]:.2f}",
                     f"{prefix}{w}ZeroQuad": f"{1e3 * table['j0_quadratic'][i]:.2f}",
                     f"{prefix}{w}Applied": f"{1e3 * table['j_applied'][i]:.2f}",
                     f"{prefix}{w}Eps": f"{100 * table['eps_short'][i]:.1f}"})
    nums[f"{prefix}Stars"] = f"{int(np.nansum(table['stars'])):,}".replace(",", r"\,")
    return nums


def main(write: bool = True) -> dict:
    from gaia_asteroseismology.tasks.short_lag import G_EDGES, fit_bins
    stars = pilot_stars()
    table = fit_bins(stars, g_edges=G_EDGES, colour_edges=(0.0, 9.0))
    for i in range(table["stars"].size):
        print(f"G {table['G_lo'][i]:.1f}–{table['G_hi'][i]:.1f}: {int(table['stars'][i])} stars, σ "
              f"{1e3 * table['sigma'][i]:.2f} | j(1.8 h) {1e3 * table['j_short'][i]:.2f} (ε {table['eps_short'][i]:.3f}) | "
              f"j(4.2 h) {1e3 * table['j_next'][i]:.2f} | j(0) {1e3 * table['j0_linear'][i]:.2f}–"
              f"{1e3 * table['j0_quadratic'][i]:.2f} | applied {1e3 * table['j_applied'][i]:.2f} ppt")
    table_figure(table, "gwn01_giants_white_noise.pdf", write)
    nums = numbers(table)
    if write:
        support.replace_numbers("gwn", nums)
    return table


COLOUR_WORDS = ("One", "Two", "Three", "Four", "Five")
G_ROWS = (("Bright", 9.5), ("Faint", 12.5))      # the table's rows quoted: G 9.5–10.8 and 12.5–13


def figures(summary_dir, write_numbers: bool = True):
    """The cluster run's table (``short_lag.npz``): figure gwn02 by G and colour, and numbers ``gwc`` (j(0) and the
    applied jitter per colour bin at G 9.5–10.8 and 12.5–13; the stars)."""
    with np.load(Path(summary_dir) / "short_lag.npz") as z:
        table = {k: z[k] for k in z.files}
    table_figure(table, "gwn02_giants_white_noise_colour.pdf")
    if write_numbers:
        support.replace_numbers("gws", sky_figure())
    colours = sorted(set(table["c_lo"].tolist()))
    nums = {"gwcStars": f"{int(np.nansum(table['stars'])):,}".replace(",", r"\,")}
    for w, c in zip(COLOUR_WORDS, colours, strict=False):
        for g_word, g in G_ROWS:
            i = int(np.flatnonzero((table["c_lo"] == c) & (table["G_lo"] == g))[0])
            nums.update({f"gwc{g_word}{w}Lin": f"{1e3 * table['j0_linear'][i]:.2f}",
                         f"gwc{g_word}{w}Quad": f"{1e3 * table['j0_quadratic'][i]:.2f}",
                         f"gwc{g_word}{w}Applied": f"{1e3 * table['j_applied'][i]:.2f}",
                         f"gwc{g_word}{w}Sigma": f"{1e3 * table['sigma'][i]:.2f}"})
    if write_numbers:
        support.replace_numbers("gwc", nums)
    return nums


if __name__ == "__main__":
    main()
