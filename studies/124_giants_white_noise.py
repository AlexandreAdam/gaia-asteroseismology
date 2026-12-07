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
    STUDY124_RUN=luminosity gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty   # experiment 1
    gaia-seismo-jobs submit dr4-short-lag-luminosity-v0 --context --resources
    STUDY124_RUN=noise-scale gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # s fitted, C1-C6
    gaia-seismo-jobs submit dr4-noise-scale-v0 --context --resources
    STUDY124_RUN=quiet-flags-check gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # cost check
    gaia-seismo-jobs submit dr4-quiet-flags-check --context --resources
    STUDY124_RUN=quiet-flags gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # after the check
    gaia-seismo-jobs submit dr4-quiet-flags-v0 --context --resources

**The cluster's table** (2026-12-04, ``dr4-short-lag-v0``, 903 546 giants in 25 G × colour bins): the white noise at
zero lag rises with colour far past the jitter applied (~0.7 ppt): 0.3–0.8 ppt at BP − RP 1–1.6, 1–3 ppt at 2.5–3.2,
1.7–6.3 ppt beyond 3.2, the bins' j at the two lags nearly equal (white, not the signal). The grid pilot's ν_max excess
follows it (study 112's ``gpf`` by colour). **The floor** (``instrument_run``, ``dr4-instrument-giants-v1``): every
star's jitter max(j₀ e^η, the giants' j(0)) (``InstrumentFit.with_giants``); figure ``gwn02``, numbers ``gwc``. v0's
table (and its floor, ``dr4-instrument-giants-v0``, retired) included DR4's held-out sky; v1 refits it from the same
shards without it, and by sky fold (Alexandre, 2026-12-04: the held-out sky is kept even from the noise model).

**The pairs v1** (``pairs_v1_run``, ``STUDY124_RUN=pairs-v1``, ``dr4-short-lag-v2``; design ``giants_noise_v2.md``,
2026-12-05): v0's pairs kept only σ₁² + σ₂²; v1 keeps each pair's two epochs' own reported error, time, scan angle,
flag and transit id, so that the noise can be fitted within each star (is σ informative epoch by epoch? does the white
noise follow the scan angle, the field, the CCD row or the flags?), the star's own signal set apart by the lag. Two
genx jobs: ``short-lag`` (32 tasks, 1 CPU, 8 GB, 1.5 h) and ``summary`` (1 task, 16 GB, 2 h; the table without the
held-out sky, a check against giants-v1's); worst 50 CPU-hours. On ceph ~2.6 GB in 32 shards plus two small files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dr4_inputs  # noqa: E402
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

NAME = "dr4-short-lag-v0"
CLEAN = dr4_inputs.inputs_of(NAME)["clean"]
BATCHES, TASKS = 256, 32
THERMOMETER = dr4_inputs.inputs_of(NAME)["thermometer"]
INSTRUMENT = dr4_inputs.inputs_of(NAME)["base_instrument"]
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
RES = {"short-lag": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00", "environment": CPU_ENV},
       "summary": {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "02:00:00", "environment": CPU_ENV}}
PILOTS = (support.DATA / "runs" / "dr4-grid-pilot-v0" / "pilot" / "pilot.h5",
          support.DATA / "runs" / "dr4-npe-pilot-v0" / "pilot" / "pilot.h5")
LOCAL_INSTRUMENT = support.DATA / "runs" / INSTRUMENT
WORDS = ("One", "Two", "Three", "Four", "Five")


GIANT_INSTRUMENT = "dr4-instrument-giants-v1"   # the giants' floor without the held-out sky (2026-12-04; v0 retired:
                                                # its table included the held-out lune and bulge wedge)
FOLDS = 8                                       # the table refitted with each fold left out (``fold_by_sky``)


def run(local: bool = False):
    """Every T1 candidate's pairs, then the table (module docstring); with ``STUDY124_RUN=instrument``, the instrument
    file with the giants' floor from that table (``GIANT_INSTRUMENT``)."""
    import os
    if os.environ.get("STUDY124_RUN") == "instrument":
        return instrument_run(local)
    if os.environ.get("STUDY124_RUN") == "errors":
        return errors_run(local)
    if os.environ.get("STUDY124_RUN") == "luminosity":
        return luminosity_run(local)
    if os.environ.get("STUDY124_RUN") == "latitude":
        return latitude_run(local)
    if os.environ.get("STUDY124_RUN") == "pairs-v1":
        return pairs_v1_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-scale":
        return noise_scale_run(local)
    if os.environ.get("STUDY124_RUN") in ("quiet-flags", "quiet-flags-check"):
        return quiet_flags_run(local, check=os.environ["STUDY124_RUN"] == "quiet-flags-check")
    from gaia_asteroseismology.tasks import Run, Stage
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else TASKS
    return Run(NAME, (
        Stage("short-lag", "short-lag", {"clean": CLEAN, "batches": BATCHES, "thermometer": THERMOMETER,
                                         "instrument": INSTRUMENT}, count=n, resources=res("short-lag")),
        Stage("summary", "short-lag-summary", {"from_stage": "short-lag", "from_count": n, "hold_out_sky": "none"},
              resources=res("summary"), depends_on=("short-lag",)),
    ), description="Study 124: T1's giants' own white noise from their short-lag pairs, by G and colour, beside the "
                   "applied jitter and the reported errors")


def instrument_run(local: bool = False):
    """The giants' floor without DR4's held-out sky (``GIANT_INSTRUMENT``, v1; 2026-12-04, Alexandre: the held-out sky is
    kept even from the noise model): ``summary`` refits the table from ``dr4-short-lag-v0``'s shards with the held-out
    stars dropped, and again with each of the ``FOLDS`` folds left out (cross-validation, not a held-out set);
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
    reported σ at zero lag and the line s σ² + j² through them, and refits it with each fold left out, the left-out
    fold's pulls the test (``tasks.short_lag.error_table``); ``instrument`` writes the bright run's instrument with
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


LUMINOSITY_RUN = "dr4-short-lag-luminosity-v0"   # experiment 1 (2026-12-04)


def luminosity_run(local: bool = False):
    """Experiment 1 (``LUMINOSITY_RUN``; ``STUDY124_RUN=luminosity``; Alexandre, 2026-12-04: "how do we know this
    model separates the physics from the instrument?"): at fixed G and colour the instrument sees the same thing, and
    stars of different luminosity differ only in their physics. From ``dr4-short-lag-v0``'s shards without DR4's
    held-out sky, each (G, colour) bin's stars in three quantiles of ℓ (thermometer v5), j at both lags and at zero
    lag in each, with its interval (``tasks.short_lag.fit_by_luminosity``): no trend with ℓ, the instrument's; a trend,
    the stars' share."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(LUMINOSITY_RUN, (
        Stage("luminosity", "short-lag-luminosity", {"from_dir": f"{NAME}/short-lag", "from_count": 1 if local else TASKS,
                                                     "thermometer": dr4_inputs.inputs_of(LUMINOSITY_RUN)["thermometer"], "hold_out_sky": "test"},
              resources={} if local else {**RES["summary"], "time": "04:00:00"}),
    ), description="Study 124, experiment 1: the giants' white noise by luminosity at fixed G and colour (the "
                   "instrument the same, the physics not)")


LATITUDE_RUN = "dr4-short-lag-latitude-v0"      # experiment 1b (2026-12-05)
B_EDGES = "0,10,20,90"


def latitude_run(local: bool = False):
    """Experiment 1b (``LATITUDE_RUN``; ``STUDY124_RUN=latitude``; Alexandre, 2026-12-05): experiment 1 within three
    bins of Galactic latitude |b| (0–10°, 10–20°, above 20°; each star's b from its source_id's HEALPix pixel). At
    fixed G and colour a more luminous star is farther, so lower in latitude, more crowded and reddened: experiment 1's
    trend d ln j(0)/dℓ (median 0.39) could be the sky's. Within a latitude bin, a trend that survives is the stars';
    one that vanishes was the instrument's. One genx task (experiment 1 took 35 min and 1.6 GB)."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(LATITUDE_RUN, (
        Stage("latitude", "short-lag-luminosity", {"from_dir": f"{NAME}/short-lag", "from_count": 1 if local else TASKS,
                                                   "thermometer": dr4_inputs.inputs_of(LATITUDE_RUN)["thermometer"], "hold_out_sky": "test",
                                                   "b_edges": B_EDGES},
              resources={} if local else {**RES["summary"], "mem": "8G", "time": "04:00:00"}),
    ), description="Study 124, experiment 1b: the giants' white noise by luminosity at fixed G, colour and Galactic "
                   "latitude (the sky's crowding and reddening held fixed too)")


PAIRS_V1 = "dr4-short-lag-v2"                  # the pairs with each epoch's own columns (design giants_noise_v2.md)


def pairs_v1_run(local: bool = False):
    """The pairs again, each with its two epochs' own reported error, time, scan angle, flag and transit id
    (``PAIRS_V1``; ``STUDY124_RUN=pairs-v1``; design ``giants_noise_v2.md`` step 2, Alexandre 2026-12-05: "start with
    step 1"; is σ informative epoch by epoch within a star, and does the white noise follow the scan angle, the field,
    the CCD row or the flags?). ``short-lag`` as v0's (the same clean files, batches and tasks) on the current
    inputs (``dr4_inputs``: thermometer v5, so T1's band is v5's, not v0's v4; the base instrument for ``j_applied``);
    ``summary`` the table without DR4's held-out sky, a check against giants-v1's table from v0's shards (same pairs
    where the band agrees). The per-epoch fit itself (step 3) runs locally on the fetched shards."""
    from gaia_asteroseismology.tasks import Run, Stage
    i = dr4_inputs.inputs_of(PAIRS_V1)
    n = 1 if local else TASKS
    pairs_res = {} if local else {**RES["short-lag"], "time": "01:30:00"}     # v0's fitted in 1 h; a few more columns
    return Run(PAIRS_V1, (
        Stage("short-lag", "short-lag", {"clean": i["clean"], "batches": BATCHES, "thermometer": i["thermometer"],
                                         "instrument": i["base_instrument"]}, count=n, resources=pairs_res),
        Stage("summary", "short-lag-summary", {"from_stage": "short-lag", "from_count": n, "hold_out_sky": "test"},
              resources={} if local else RES["summary"], depends_on=("short-lag",)),
    ), description="Study 124: the giants' short-lag pairs v1, each pair with its two epochs' own reported error, time, "
                   "scan angle, flag and transit id (the per-epoch noise fit), and the table without the held-out sky")


NOISE_SCALE = "dr4-noise-scale-v0"     # the fits and checks with the error scale s (2026-12-06)
QUIET_FLAGS = "dr4-quiet-flags-v0"     # the quiet stars' binary and blend flags (2026-12-06)
QUIET_FLAGS_CHECK = "dr4-quiet-flags-check"
QUIET_IDS = "dr4-campaign-v0/quiet/epochs.npz"          # the 309 638 quiet stars bright-v0's instrument fit read
MIRROR = "/mnt/home/gaia/ceph/dr4"
QUIET_FLAG_TABLES = ("All-source/AllSourceAstrometry", "All-source/AllSourceFlags", "Non-single_stars/NssMultiplicity")
QUIET_FLAG_COLUMNS = ("ruwe", "astrometric_excess_noise", "ipd_frac_multi_peak", "ipd_frac_odd_win",
                      "ipd_gof_harmonic_amplitude", "ipd_gof_harmonic_phase", "non_single_star", "phot_variable_flag",
                      "number_of_pairs", "solution_id")      # a column a table lacks is skipped (mirror-match)
QUIET_FLAG_TASKS = 32      # placeholder until the check's done markers give a cell's seconds (study 129's tables: 11 s
#                            for 2 cells of three, 0.3-0.5 GB; AllSourceAstrometry holds every source, so measure first)


def quiet_flags_run(local: bool = False, check: bool = False):
    """The quiet stars' binary and blend flags (``QUIET_FLAGS``; ``STUDY124_RUN=quiet-flags``; Alexandre, 2026-12-06:
    "plan it", after the giants' sky structure turned out unrelated to the quiet stars' η). The same signs study 129
    reads for T1 (RUWE, the image fit's multi-peak and harmonic diagnostics, ``non_single_star``, DR4's resolved pairs),
    for every quiet star of the instrument fit (``QUIET_IDS``; the whole sky: the quiet stars are not the science
    sample). ``match`` (``mirror-match``) reads ``QUIET_FLAG_COLUMNS`` of ``QUIET_FLAG_TABLES``, its share of DR4's
    cells; ``merge`` writes one file per table. Then, on the laptop: the quiet stars' jitter and η without the flagged
    stars, beside the giants' own sky map. ``check=True`` (``STUDY124_RUN=quiet-flags-check``,
    ``QUIET_FLAGS_CHECK``): one task reading two cells, to size the full run (``QUIET_FLAG_TASKS``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    name = QUIET_FLAGS_CHECK if check else QUIET_FLAGS
    n = 1 if (local or check) else QUIET_FLAG_TASKS
    res = (lambda r: {}) if local else (lambda r: {"partition": "genx", "cpus_per_task": 1, **r})
    opts = {"ids": QUIET_IDS, "tables": ",".join(f"{MIRROR}/{t}" for t in QUIET_FLAG_TABLES),
            "columns": ",".join(QUIET_FLAG_COLUMNS), **({"max_cells": 2} if check else {})}
    return Run(name, (
        Stage("match", "mirror-match", opts, count=n,
              resources=res({"mem": "8G", "time": "00:30:00" if check else "02:00:00"})),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": n},
              resources=res({"mem": "8G", "time": "00:30:00"}), depends_on=("match",)),
    ), description="Study 124: the quiet stars' binary and blend flags (RUWE, image multi-peak and harmonics, "
                   "non_single_star, resolved pairs) for the instrument fit's 309 638 stars"
                   + (" (cost check, two cells)" if check else ""))
NOISE_BINS = 25                        # short_lag.G_EDGES × COLOUR_EDGES
NOISE_REPLICAS = 2                     # C5: injections per bin
NOISE_STAR_TASKS = 20                  # C6: the grid pilot's 300 stars, 15 a task (as dr4-npe-pilot-v1)
NOISE_CHECK_TASKS = 10                 # C6: 30 stars a task, 20–60 s a star


def noise_scale_run(local: bool = False):
    """The giants' noise with the error scale s fitted, and every check of it, in one campaign (``NOISE_SCALE``;
    ``STUDY124_RUN=noise-scale``; 2026-12-06, Alexandre: "plan the jobs for the noise fits, all to be done on the
    cluster in a single campaign"; design ``giants_noise_v2.md``, "The fits and checks with the scale s"):

    ==============  =====================  =================================================================
    stage           task                   what it does
    ==============  =====================  =================================================================
    fit             noise-scale-fit        per (G, colour) bin (25): forms M0–M5 on half of each star's pairs
                                           (split by visit), judged on the other half (C1 with ecliptic bands,
                                           C3), M2, M4 and M5 bootstrapped (M5's f: the FoV check), C2's
                                           single-epoch slope, C4's per-star lag excess; the sky term (the
                                           base instrument's j₀ e^η, mean zero over the bin's pairs) judged on
                                           the held-out half, its ⟨j_q²⟩ kept for the instrument
    inject          noise-scale-fit        C5: the same pairs drawn again under a known truth, 2 per bin
    summary         noise-scale-summary    the table, F2, F3, C1–C5's verdict, the noise table
    instrument      instrument-errors      the candidate giants-v2: the quiet stars' instrument (drift, ε) with
                                           each bin's v(σ) as its noise curve
    stars, merge    star-stage, star-merge C6: dr4-npe-pilot-v1's stage again (study 119's v0 head, t1-dr4,
                                           thermometer v5, the grid pilot's 300 stars), only the instrument new
    checks-new/old  star-checks (+ merge)  C6: the posterior predictive checks on both
    verdict         noise-scale-verdict    C6 against the old noise; C1–C6 into verdict.json
    ==============  =====================  =================================================================

    Reads ``dr4-short-lag-v2``'s 32 shards (the held-out sky dropped in every fit), thermometer v5 for ℓ, the bright
    run's instrument as the base (as giants-v1 and errors-v0), ``dr4-npe-pilot-v1``'s merged stars for the old noise's
    checks. The instrument written here is a candidate: ``dr4_inputs`` gains giants-v2 only if the verdict accepts."""
    import importlib.util

    from gaia_asteroseismology.tasks import Run, Stage
    i = dr4_inputs.inputs_of(PAIRS_V1)
    spec = importlib.util.spec_from_file_location("s83", Path(__file__).parent / "83_dr4_campaign.py")
    s83 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s83)
    pilot = s83.npe_pilot_v1(local)
    stage0 = pilot.stages[0]
    n_bins = 2 if local else NOISE_BINS
    fit_opts = {"pairs": f"{PAIRS_V1}/short-lag", "from_count": 1 if local else TASKS, "thermometer": i["thermometer"],
                "hold_out_sky": "test", "instrument": i["base_instrument"],
                **({"max_stars": 300, "n_boot": 2} if local else {})}
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    n_inject = n_bins * NOISE_REPLICAS
    n_stars = 1 if local else NOISE_STAR_TASKS
    n_checks = 1 if local else NOISE_CHECK_TASKS
    instrument = f"{NOISE_SCALE}/instrument/instrument.npz"
    old_stars = f"{s83.NPE_PILOT_V1}/merge1/stars.h5"
    return Run(NOISE_SCALE, (
        # a 3 000-star bin's crossed fit took 45–110 s a form on the laptop; 6 000 stars, 5 forms and 16 bootstrap
        # refits: about an hour at worst
        Stage("fit", "noise-scale-fit", fit_opts, count=n_bins, resources=genx("8G", "03:00:00")),
        Stage("inject", "noise-scale-fit", {**fit_opts, "inject": True}, count=n_inject,
              resources=genx("8G", "02:00:00")),
        Stage("summary", "noise-scale-summary", {"from_stage": "fit", "from_count": n_bins, "inject_stage": "inject",
                                                 "inject_count": n_inject},
              resources=genx("4G", "00:30:00"), depends_on=("fit", "inject")),
        Stage("instrument", "instrument-errors", {"instrument": i["base_instrument"],
                                                  "errors": f"{NOISE_SCALE}/summary/noise_table.npz"},
              resources=genx("4G", "00:15:00"), depends_on=("summary",)),
        Stage("stars", "star-stage", {**stage0.config, "instrument": instrument}, count=n_stars,
              resources=stage0.resources, depends_on=("instrument",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n_stars},
              resources=genx("16G", "00:30:00"), depends_on=("stars",)),
        Stage("checks-new", "star-checks", {"stars": f"{NOISE_SCALE}/merge/stars.h5"}, count=n_checks,
              resources=genx("8G", "02:00:00"), depends_on=("merge",)),
        Stage("checks-new-merge", "star-checks-merge", {"from_stage": "checks-new", "from_count": n_checks},
              resources=genx("4G", "00:15:00"), depends_on=("checks-new",)),
        Stage("checks-old", "star-checks", {"stars": old_stars}, count=n_checks, resources=genx("8G", "02:00:00")),
        Stage("checks-old-merge", "star-checks-merge", {"from_stage": "checks-old", "from_count": n_checks},
              resources=genx("4G", "00:15:00"), depends_on=("checks-old",)),
        Stage("verdict", "noise-scale-verdict", {"summary": f"{NOISE_SCALE}/summary/summary.json",
                                                 "checks_new": f"{NOISE_SCALE}/checks-new-merge/checks.npz",
                                                 "checks_old": f"{NOISE_SCALE}/checks-old-merge/checks.npz"},
              resources=genx("4G", "00:15:00"), depends_on=("checks-new-merge", "checks-old-merge")),
    ), description="Study 124: the giants' noise with the error scale s fitted within stars (forms M0-M5 by bin), "
                   "checks C1-C5 on held-out pairs and injections, the candidate giants-v2 instrument, and C6 "
                   "(dr4-npe-pilot-v1's stage under it, predictive checks against the old noise)")


def latitude_figure(summary_dir, luminosity_dir=None, write: bool = True) -> dict:
    """gwn06: experiment 1b, the trend d ln j(0)/dℓ against colour, one panel per latitude bin, one line per G bin;
    grey, experiment 1's (the whole sky). Numbers ``gwb``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.tasks.short_lag import luminosity_trends
    with np.load(Path(summary_dir) / "short_lag_luminosity_b.npz") as z:
        t = {k: z[k] for k in z.files}
    whole = None
    if luminosity_dir is not None:
        with np.load(Path(luminosity_dir) / "short_lag_luminosity.npz") as z:
            whole = luminosity_trends({k: z[k] for k in z.files})["trend"]
    ge, ce, be = t["g_edges"], t["colour_edges"], t["b_edges"]
    trends = np.stack([luminosity_trends({k: t[k][bi] for k in ("ell", "j0", "j0_err")})["trend"]
                       for bi in range(len(be) - 1)])
    xc = 0.5 * (ce[:-1] + ce[1:])
    with ps.style():
        fig, axs = plt.subplots(1, len(be) - 1, figsize=(1.6 * ps.WIDTH, 0.5 * ps.WIDTH), sharey=True)
        for bi, ax in enumerate(axs):
            for gi in range(len(ge) - 1):
                if whole is not None:
                    ax.plot(xc, whole[gi], "-", color="0.8", lw=1.5, zorder=0)
                ax.plot(xc, trends[bi, gi], "o-", ms=4, lw=1.5, color=ps.COLOURS[gi % len(ps.COLOURS)],
                        label=f"$G$ {ge[gi]:.1f}--{ge[gi + 1]:.1f}")
            ax.axhline(0, color="k", lw=1)
            ax.axhline(0.5 * np.log(10), color="k", ls=":", lw=1)
            ax.set_title(f"$|b|$ {be[bi]:.0f}--{be[bi + 1]:.0f}$^\\circ$")
            ax.set_xlabel(r"Colour $BP-RP$")
        axs[0].set_ylabel(r"Trend $d\ln j(0)/d\log_{10}L$")
        axs[0].set_ylim(-1, 2)          # the 10.8–11.6 bin's blue cells: j(0) near zero, its log unstable
        axs[0].legend(frameon=False, fontsize="x-small")
        ps.save(fig, "gwn06_white_noise_trend_by_latitude.pdf", write)
    nums = {}
    for bi, name in enumerate(("Plane", "Edge", "High")[:len(be) - 1]):
        ok = np.isfinite(trends[bi])
        nums.update({f"gwb{name}Median": f"{np.median(trends[bi][ok]):.2f}" if ok.any() else "--",
                     f"gwb{name}Bins": str(int(ok.sum())),
                     f"gwb{name}Stars": f"{int(np.nansum(t['stars'][bi])):,}".replace(",", r"\,")})
    if whole is not None:
        ok = np.isfinite(whole)
        nums["gwbWholeMedian"] = f"{np.median(whole[ok]):.2f}"
    j0 = t["j0"][..., 1]                                    # each cell's middle third, by latitude bin
    ratio = j0[-1] / j0[0]
    ok = np.isfinite(ratio) & (j0[0] > 0) & (j0[-1] > 0)
    nums["gwbLevelRatio"] = f"{np.median(ratio[ok]):.2f}"                 # high latitude over the plane, same cell
    nums["gwbLevelCells"] = str(int(ok.sum()))
    print(nums)
    if write:
        support.replace_numbers("gwb", nums)
    return nums


def luminosity_figure(summary_dir, write: bool = True) -> dict:
    """gwn05: experiment 1, j(0) against ℓ within each (G, colour) bin (one panel per colour, one line per G bin, the
    error bars the quantiles' intervals). Flat lines: the instrument's. Returns the trends (numbers ``gwl``)."""
    import matplotlib.pyplot as plt
    with np.load(Path(summary_dir) / "short_lag_luminosity.npz") as z:
        t = {k: z[k] for k in z.files}
    ge, ce = t["g_edges"], t["colour_edges"]
    with ps.style():
        fig, axs = plt.subplots(1, len(ce) - 1, figsize=(1.6 * ps.WIDTH, 0.42 * ps.WIDTH), sharey=True)
        for ci, ax in enumerate(axs):
            for gi in range(len(ge) - 1):
                x, y = t["ell"][gi, ci], 1e3 * t["j0"][gi, ci]
                err = y * t["j0_err"][gi, ci]
                ax.errorbar(x, y, yerr=err, fmt="o-", ms=4, lw=1.5, capsize=2,
                            color=ps.COLOURS[gi % len(ps.COLOURS)], label=f"$G$ {ge[gi]:.1f}--{ge[gi + 1]:.1f}")
            ax.set_yscale("log")
            ax.set_title(f"$BP-RP$ {ce[ci]:.1f}--{ce[ci + 1]:.1f}")
            ax.set_xlabel(r"Luminosity $\log_{10}(L/L_\odot)$")
        axs[0].set_ylabel("White noise at zero lag [ppt]")
        axs[0].legend(frameon=False, fontsize="x-small")
        ps.save(fig, "gwn05_white_noise_by_luminosity.pdf", write)
    from gaia_asteroseismology.tasks.short_lag import luminosity_trends
    tr = luminosity_trends(t)            # recomputed: v0's file has the weighted trends of zero-width intervals
    ok = np.isfinite(tr["trend"])
    ratio = t["j_next"] / t["j_short"]
    lo_l, hi_l = ratio[..., 0][np.isfinite(ratio[..., 0])], ratio[..., -1][np.isfinite(ratio[..., -1])]
    nums = {"gwlBins": str(int(ok.sum())), "gwlPositive": str(int(np.sum(tr["trend"][ok] > 0))),
            "gwlTrendMedian": f"{np.median(tr['trend'][ok]):.2f}",
            "gwlTrendLo": f"{np.min(tr['trend'][ok]):.2f}", "gwlTrendHi": f"{np.max(tr['trend'][ok]):.2f}",
            "gwlTrendFaint": f"{np.nanmedian(tr['trend'][-1]):.2f}",
            "gwlSpanMedian": f"{np.nanmedian(tr['ell_span']):.2f}",
            "gwlRatioLow": f"{np.median(lo_l):.2f}", "gwlRatioHigh": f"{np.median(hi_l):.2f}",
            "gwlStars": f"{int(np.nansum(t['stars'])):,}".replace(",", r"\,")}
    print(nums)
    if write:
        support.replace_numbers("gwl", nums)
    return nums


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
    cross-validation fold (``fold_by_sky``: balanced patches, study 130; the table refitted with each left out; the
    pixel's most common fold, one colour and one colorbar block per fold). Returns the counts (numbers ``gws``)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.validation.held_out_sky import fold_by_sky, held_out_by_sky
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
    folds_map = ps.pixel_modes(sid[~held], fold[~held], level, FOLDS)
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        ps.sky_map(fig, 121, n, "Stars in the noise fit per pixel", log=True,
                   title="The fit's stars (held-out sky white)")
        ps.sky_map(fig, 122, folds_map, "Fold left out in turn", title="The cross-validation's folds",
                   latitude_label=False, categories=[str(k + 1) for k in range(FOLDS)])
        ps.save(fig, "gwn03_noise_fit_sky.pdf", write)
    return {"gwsStars": f"{int((~held).sum()):,}".replace(",", r"\,"),
            "gwsHeld": f"{int(held.sum()):,}".replace(",", r"\,"),
            "gwsHeldShare": f"{100 * held.mean():.1f}"}


GRID_G = (8.0, 9.5, 10.8, 11.6, 12.5, 13.01)      # the sky maps' cells: G and colour, as the noise-scale bins
GRID_COLOUR = (1.0, 1.6, 2.0, 2.5, 3.2, 6.0)
SKY_LEVEL, SKY_MIN_STARS = 4, 30                  # level-4 pixels (13.4 deg²) with at least 30 giants


def giants_sky_noise(pairs: str = "dr4-short-lag-v2/short-lag") -> dict:
    """Each giant's white-noise variance relative to its (G, colour) cell, outside DR4's held-out sky: from the
    differences of its consecutive short pairs (time order), q = (d_{i+1} − d_i)² / (s²_i + s²_{i+1}), each clipped at
    25, averaged per star (no offset to remove, so unbiased whatever the star's number of pairs), then divided by the
    cell's pair-weighted mean; stars with fewer than 12 short pairs left out. Weights: the star's number of differences."""
    import glob

    from gaia_asteroseismology.validation.held_out_sky import leave_out
    cols = {k: [] for k in ("source_id", "G", "bp_rp", "R", "n")}
    for path in sorted(glob.glob(str(support.DATA / "runs" / pairs / "short_lag_*.npz"))):
        with np.load(path) as z:
            n = z["short_count"]
            star = np.repeat(np.arange(n.size), n)
            d, s2, t = z["short_d"], z["short_sigma1"] ** 2 + z["short_sigma2"] ** 2, z["short_t1"]
            o = np.lexsort((t, star))
            star, d, s2 = star[o], d[o], s2[o]
            same = star[1:] == star[:-1]
            q = np.minimum((d[1:] - d[:-1]) ** 2 / (s2[1:] + s2[:-1]), 25.0)[same]
            k = star[1:][same]
            nd = np.bincount(k, minlength=n.size)
            R = np.bincount(k, q, minlength=n.size) / np.maximum(nd, 1)
            ok = n >= 12
            for key, v in (("source_id", z["source_id"]), ("G", z["G"]), ("bp_rp", z["bp_rp"]), ("R", R), ("n", nd)):
                cols[key].append(v[ok])
    o = {k: np.concatenate(v) for k, v in cols.items()}
    keep = ~leave_out(o["source_id"], "test")
    o = {k: v[keep] for k, v in o.items()}
    cell = (np.clip(np.searchsorted(GRID_G, o["G"], side="right") - 1, 0, 4) * 5
            + np.clip(np.searchsorted(GRID_COLOUR, o["bp_rp"], side="right") - 1, 0, 4))
    o["cell_mean"] = np.array([np.average(o["R"][cell == c], weights=o["n"][cell == c]) if np.sum(cell == c) > 50
                               else np.nan for c in range(25)])
    o["x"], o["cell"] = o["R"] / o["cell_mean"][cell], cell
    return o


def giants_vs_quiet_figure(write: bool = True) -> dict:
    """gwn07: the giants' own white noise on the sky beside what the quiet stars' sky term would impose on them (the
    design note's "The giants' own sky map"; Alexandre, 2026-12-06: "put the sky maps ... in the book"). Left, per
    level-4 pixel, the pair-weighted mean of the giants' variance relative to their (G, colour) cell
    (``giants_sky_noise``); right, for the same giants, 1 + (j_q² − ⟨j_q²⟩_cell) / (m_cell σ²), the quiet stars' term
    (``INSTRUMENT``'s jitter j_q = j₀ e^η, its cell mean removed) over each giant's measured variance, m_cell the cell's
    pair-weighted mean and σ the giant's reported error. Numbers ``gwq``: the two maps' rank correlation over pixels, and the inner
    plane (|b| < 10°, |ℓ| < 30°) against |b| > 20° in each."""
    import glob

    import astropy.units as u
    import matplotlib.pyplot as plt
    from astropy.coordinates import SkyCoord
    from scipy.stats import spearmanr

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.validation.held_out_sky import healpix_nested_radec
    o = giants_sky_noise()
    sid, x, w = o["source_id"].astype(np.int64), o["x"], o["n"].astype(float)
    sig_id, sig = [], []
    for path in sorted(glob.glob(str(support.DATA / "runs" / "dr4-short-lag-v2" / "short-lag" / "short_lag_*.npz"))):
        with np.load(path) as z:
            sig_id.append(z["source_id"])
            sig.append(z["sigma"])
    sig_id, sig = np.concatenate(sig_id), np.concatenate(sig)
    order = np.argsort(sig_id)
    sigma = sig[order][np.searchsorted(sig_id[order], sid)]
    fit = InstrumentFit.from_npz(support.DATA / "runs" / INSTRUMENT)
    jq2 = fit.jitter(sid, o["G"], o["bp_rp"]) ** 2
    cell = o["cell"]
    mean_j = np.array([np.mean(jq2[cell == c]) if np.any(cell == c) else np.nan for c in range(25)])
    quiet = 1.0 + (jq2 - mean_j[cell]) / (o["cell_mean"][cell] * sigma**2)
    n_pix = 12 * 4**SKY_LEVEL
    pix = (sid // ps.GAIA_ID_SHIFT) >> (2 * (12 - SKY_LEVEL))
    W = np.bincount(pix, w, n_pix)
    good = np.bincount(pix, minlength=n_pix) >= SKY_MIN_STARS

    def pixel_mean(v):
        return np.where(good, np.bincount(pix, w * v, n_pix) / np.maximum(W, 1e-12), np.nan)
    giants_map, quiet_map = pixel_mean(x), pixel_mean(quiet)
    ra, dec = healpix_nested_radec(sid // ps.GAIA_ID_SHIFT, 12)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = (g.l.deg + 180) % 360 - 180, g.b.deg
    inner, high = (np.abs(b) < 10) & (np.abs(l) < 30), np.abs(b) > 20

    def excess(v):
        return 100 * (np.average(v[inner], weights=w[inner]) / np.average(v[high], weights=w[high]) - 1)
    rho = spearmanr(giants_map[good], quiet_map[good])[0]
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        kw = dict(cmap="RdBu_r", centre=1.0, vmin=0.7, vmax=1.3)
        ps.sky_map(fig, 121, giants_map, "Relative white-noise variance", title="Giants, measured", **kw)
        ps.sky_map(fig, 122, quiet_map, "Relative white-noise variance", title="Quiet stars' sky term",
                   latitude_label=False, **kw)
        ps.save(fig, "gwn07_giants_vs_quiet_sky.pdf", write)
    return {"gwqGiants": f"{int(sid.size):,}".replace(",", r"\,"), "gwqRho": f"{rho:.2f}",
            "gwqInnerGiants": f"{excess(x):+.1f}", "gwqInnerQuiet": f"{excess(quiet):+.1f}",
            "gwqPixels": str(int(good.sum()))}


ERROR_TABLE = support.DATA / "runs" / ERROR_INSTRUMENT / "errors"


def error_figure(write: bool = True) -> dict:
    """gwn04: the giants' real per-epoch noise against Gaia's reported error, from the calibrated error table (each
    bin's five cells of reported σ, at zero lag): one panel per colour, one line per G bin, the 1:1 line dotted.
    Returns the numbers ``gwe``: per colour the real/reported ratio (the lower four cells' median and the top cell's,
    at G 9.5–10.8) and the line model's cross-validated pull widths."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    with np.load(ERROR_TABLE / "error_table.npz") as z:
        t = {k: z[k] for k in z.files}
    with np.load(ERROR_TABLE / "error_folds.npz") as z:
        width = z["width"]
    ge, ce = t["g_edges"], t["colour_edges"]
    with ps.style():
        fig, axs = plt.subplots(1, len(ce) - 1, figsize=(1.6 * ps.WIDTH, 0.42 * ps.WIDTH), sharey=True)
        for ci, ax in enumerate(axs):
            for gi in range(len(ge) - 1):
                x = 1e3 * np.sqrt(t["sig2"][gi, ci])
                y = 1e3 * np.sqrt(t["v0"][gi, ci])
                ax.plot(x, y, "o-", ms=4, lw=1.5, color=ps.COLOURS[gi % len(ps.COLOURS)],
                        label=f"$G$ {ge[gi]:.1f}--{ge[gi + 1]:.1f}")
            g = np.array([0.2, 12.0])
            ax.plot(g, g, "k:", lw=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.25, 7)
            ax.set_ylim(0.3, 15)
            ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.set_title(f"$BP-RP$ {ce[ci]:.1f}--{ce[ci + 1]:.1f}")
            ax.set_xlabel("Reported error [ppt]")
        axs[0].set_ylabel("Real noise at zero lag [ppt]")
        axs[0].legend(frameon=False, fontsize="x-small")
        ps.save(fig, "gwn04_real_vs_reported.pdf", write)
    nums = {}
    words = ("One", "Two", "Three", "Four", "Five")
    gi = 1                                                       # G 9.5–10.8
    for ci, w in enumerate(words[:len(ce) - 1]):
        r = np.sqrt(t["v0"][gi, ci] / t["sig2"][gi, ci])
        nums.update({f"gweLow{w}": f"{np.nanmedian(r[:-1]):.1f}", f"gweTop{w}": f"{r[-1]:.1f}"})
    ok = np.isfinite(width)
    nums.update({"gwePullMedian": f"{np.median(width[ok]):.2f}",
                 "gwePullLow": f"{np.percentile(width[ok], 5):.2f}", "gwePullHigh": f"{np.percentile(width[ok], 95):.2f}",
                 "gwePullOff": f"{100 * np.mean(np.abs(width[ok] - 1) > 0.1):.0f}"})
    if write:
        support.replace_numbers("gwe", nums)
    return nums


def floor_check(write: bool = True) -> dict:
    """The floor model's own pulls, cell by cell (numbers ``gwf``): in each cell of the calibrated error table
    (``ERROR_TABLE``), the measured zero-lag noise over the floor's prediction, √(V₀ / (σ̄² + j²)), j the larger of the
    giants' floor and the applied jitter (``dr4-short-lag-v0``'s table: v1's differs by 0.4 % at the median) — the pull
    width the floor model gives. Per colour, its median in the lowest, middle and top cells of reported σ."""
    with np.load(ERROR_TABLE / "error_table.npz") as z:
        t = {k: z[k] for k in z.files}
    with np.load(support.DATA / "runs" / NAME / "summary" / "short_lag.npz") as z:
        fl = {k: z[k] for k in z.files}
    ge, ce = t["g_edges"], t["colour_edges"]
    w = np.full(t["v0"].shape, np.nan)
    for gi in range(len(ge) - 1):
        for ci in range(len(ce) - 1):
            k = np.flatnonzero((fl["G_lo"] == ge[gi]) & (fl["c_lo"] == ce[ci]))[0]
            j = max(fl["j0_linear"][k], fl["j_applied"][k])
            w[gi, ci] = np.sqrt(t["v0"][gi, ci] / (t["sig2"][gi, ci] + j**2))
    words = ("One", "Two", "Three", "Four", "Five")
    nums = {}
    mid = w.shape[2] // 2
    for ci, wd in enumerate(words[:len(ce) - 1]):
        nums.update({f"gwfLow{wd}": f"{np.nanmedian(w[:, ci, 0]):.2f}", f"gwfMid{wd}": f"{np.nanmedian(w[:, ci, mid]):.2f}",
                     f"gwfTop{wd}": f"{np.nanmedian(w[:, ci, -1]):.2f}"})
    ok = np.isfinite(w)
    nums.update({"gwfMedian": f"{np.median(w[ok]):.2f}", "gwfFive": f"{np.percentile(w[ok], 5):.2f}",
                 "gwfNinetyFive": f"{np.percentile(w[ok], 95):.2f}", "gwfOff": f"{100 * np.mean(np.abs(w[ok] - 1) > 0.1):.0f}"})
    if write:
        support.replace_numbers("gwf", nums)
    return nums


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
        support.replace_numbers("gwq", giants_vs_quiet_figure())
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
