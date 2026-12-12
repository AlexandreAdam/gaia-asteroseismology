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
    STUDY124_RUN=instrument-v2 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # one drift, one white
    gaia-seismo-jobs submit dr4-instrument-giants-v2 --context --resources
    gaia-seismo-jobs submit dr4-instrument-errors-v0 --context --resources
    STUDY124_RUN=luminosity gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty   # experiment 1
    gaia-seismo-jobs submit dr4-short-lag-luminosity-v0 --context --resources
    STUDY124_RUN=noise-scale gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # s fitted, C1-C6
    gaia-seismo-jobs submit dr4-noise-scale-v0 --context --resources
    STUDY124_RUN=quiet-flags-check gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # cost check
    gaia-seismo-jobs submit dr4-quiet-flags-check --context --resources
    STUDY124_RUN=quiet-flags gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # after the check
    gaia-seismo-jobs submit dr4-quiet-flags-v0 --context --resources
    STUDY124_RUN=quiet-refit gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # the refit
    gaia-seismo-jobs submit dr4-quiet-refit-v0 --context --resources
    STUDY124_RUN=quiet-refit-v1 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # windows out
    gaia-seismo-jobs submit dr4-quiet-refit-v1 --context --resources
    STUDY124_RUN=quiet-refit-v2 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # 1-day drift
    gaia-seismo-jobs submit dr4-quiet-refit-v2 --context --resources
    STUDY124_RUN=noise-refit gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # after refit-v2
    gaia-seismo-jobs submit dr4-noise-refit-v1 --context --resources
    STUDY124_RUN=transit-flags gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # flags
    gaia-seismo-jobs submit dr4-transit-flags-v0 --context --resources
    STUDY124_RUN=slow-excess gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # giants' slow term
    gaia-seismo-jobs submit dr4-slow-excess-v0 --context --resources
    STUDY124_RUN=slow-excess-v1 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # its errors
    gaia-seismo-jobs submit dr4-slow-excess-v1 --context --resources
    STUDY124_RUN=noise-refit-v3 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # refit v3
    gaia-seismo-jobs submit dr4-noise-refit-v2 --context --resources
    STUDY124_RUN=noise-refit-fov gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # fields
    gaia-seismo-jobs submit dr4-noise-refit-fov-v0 --context --resources
    STUDY124_RUN=noise-refit-periods gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # periods
    gaia-seismo-jobs submit dr4-noise-refit-periods-v0 --context --resources   # after the fov run's quiet-epochs
    STUDY124_RUN=noise-refit-v4 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v4
    gaia-seismo-jobs submit dr4-noise-refit-v4-v0 --context --resources
    STUDY124_RUN=noise-refit-v5 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v5
    gaia-seismo-jobs submit dr4-noise-refit-v5-v0 --context --resources
    STUDY124_RUN=noise-v5-calibrate gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v5 per star
    gaia-seismo-jobs submit dr4-noise-v5-calibrate-v0 --context --resources
    STUDY124_RUN=noise-v5-star gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # per-star fit
    STUDY124_RUN=noise-v5-star-v1 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v1: white level
    STUDY124_RUN=noise-v5-star-v2 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v2: cool, window
    STUDY124_RUN=noise-v5-star-v3 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v3: periods, saturation
    STUDY124_RUN=noise-v5-star-v3-r1 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v3, bins 6 and 9
    STUDY124_RUN=noise-v5-star-v4 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # v4: K_sat, r0, colour
    STUDY124_RUN=quiet-labels gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # spectra's log g, E(B-V)
    STUDY124_RUN=quiet-window gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty  # AF window class
    gaia-seismo-jobs submit dr4-quiet-window-v1 --context --resources
    gaia-seismo-jobs submit dr4-noise-v5-star-v0 --context --resources
    GAIA_SEISMO_ROOT=~/ceph/gaia-seismo python studies/124_giants_white_noise.py ccd-sample-fetch --part 0 --parts 2
                                                       # login node, tmux; and part 1 (inputs: the runs on ceph)
    python studies/124_giants_white_noise.py transit-flags-figures    # tfl01-tfl03 from dr4-transit-flags-v0
    python studies/124_giants_white_noise.py slow-term-tests          # stt01-stt04: the slow term's origin
    python studies/124_giants_white_noise.py slow-excess-figures      # sxg01-sxg05 from dr4-slow-excess-v1 (else v0)
    python studies/124_giants_white_noise.py noise-model-concept      # nmt01-nmt02: the model's terms, what a giant adds
    python studies/124_giants_white_noise.py noise-refit-v3-figures   # nrv01-nrv02: the refit v3 read in full
    python studies/124_giants_white_noise.py instrument-events        # evt01: the common drift and Gaia's events
    python studies/124_giants_white_noise.py noise-refit-fov-figures  # nfv01-nfv02: the refit on known fields read
    python studies/124_giants_white_noise.py noise-refit-periods-figures  # npd01-npd02: the refit by mission period
    python studies/124_giants_white_noise.py ccd-sample-figures   # ccs01-ccs04: the gate and saturation from the CCDs
    python studies/124_giants_white_noise.py saturation-relation-figures  # csr01: the error ratio for the CCDs
    python studies/124_giants_white_noise.py rotation-figures  # rot01-05: rotating stars against the instrument
    python studies/124_giants_white_noise.py saturation-share-figure  # csr03: what saturation explains, by batch
    python studies/124_giants_white_noise.py early-epochs-figures # eep01-eep03: does the drift live in the early epochs
    python studies/124_giants_white_noise.py estimator-referee-figures  # erf01-erf02: which slow-term estimator is right
    python studies/124_giants_white_noise.py noise-refit-v5-figures   # rvf01-rvf04: the refit v5, held out, every bin
    python studies/124_giants_white_noise.py noise-v5-star-figures    # vsf01-vsf04: v5 as each star's likelihood
    python studies/124_giants_white_noise.py noise-v5-star-v3-figures # vtr01-vtr02: v3 beside v2, what did it
    python studies/124_giants_white_noise.py noise-v5-star-v4-figures # wkt01-02, vfo01: v4 read, the weeks term
    python studies/124_giants_white_noise.py noise-v5-star-v1-figures # vso01-vso04: v1, the read and ω̄ (after fetch)
    python studies/124_giants_white_noise.py noise-v1-scan-figures    # vsp01-vsp03: v1's noisier group against ψ
    python studies/124_giants_white_noise.py noise-v1-group-identity  # vsg01: the noisier group by the spectra's labels
    python studies/124_giants_white_noise.py noise-scale-figures      # nsc01, nsc02 from dr4-noise-scale-v0
    python studies/124_giants_white_noise.py noise-model-figures      # nsc04, nsc05: the forms compared
    python studies/124_giants_white_noise.py six-hour                 # nsc06: each field's scale from the 6 h pairs
    python studies/124_giants_white_noise.py noise-scale-v1-figures   # nsv01-nsv04: dr4-noise-scale-v1 beside v0
    python studies/124_giants_white_noise.py quiet-refit-jitter       # gwn09: the cluster's quiet refits
    python studies/124_giants_white_noise.py extinction               # gwn10: experiment 2, after its fetch
    python studies/124_giants_white_noise.py renormalisation          # ren01: Gaia's error renormalisation vs ours
    python studies/124_giants_white_noise.py noise-probe 0 profile -0.511 -1.204   # the campaign's injections again
    python studies/124_giants_white_noise.py real-probe 13            # a real bin's z two ways

**The cluster's table** (2026-12-04, ``dr4-short-lag-v0``, 903 546 giants in 25 G × colour bins): the white noise at
zero lag rises with colour far past the jitter applied (~0.7 ppt): 0.3–0.8 ppt at BP − RP 1–1.6, 1–3 ppt at 2.5–3.2,
1.7–6.3 ppt beyond 3.2, the bins' j at the two lags nearly equal (white, not the signal). The grid pilot's ν_max excess
follows it (study 112's ``gpf`` by colour). **The floor** (``instrument_run``, ``dr4-instrument-giants-v1``): every
star's jitter max(j₀ e^η, the giants' j(0)) (``InstrumentFit.with_giants``); figure ``gwn02``, numbers ``gwc``. v0's
table (and its floor, ``dr4-instrument-giants-v0``, retired) included DR4's held-out sky; v1 refits it from the same
shards without it, and by sky fold (Alexandre, 2026-12-04: the held-out sky is kept even from the noise model).

**One drift and one white form** (``instrument_v2_run``, ``STUDY124_RUN=instrument-v2``, ``dr4-instrument-giants-v2``;
PLAN T1.35 (2) (a), (b)): the giants' noise curves at zero lag by G and colour with the sky term, and the 1-day drift
the quiet stars' noise model v5 was fitted around, in place of giants-v1's floor and bright-v0's 30-day drift.
2 genx jobs, 2 tasks.

**The noise with the error scale s fitted** (``noise_scale_run``, ``STUDY124_RUN=noise-scale``, ``dr4-noise-scale-v0``;
design ``giants_noise_v2.md``): per (G, colour) bin the forms M0–M5 of v(σ) = s(σ) σ² + j² fitted on the short- and
next-lag pairs (``star_inference.pair_noise``), checks C1–C6 and injections (C5). Rejected 2026-12-07 (2 of 13 checks
pass); read in the DR4 book, "The giants' noise with the error scale fitted" (``noise_scale_figures``, the probes
``noise_probe`` and ``real_probe``). **The quiet stars' flags and refit** (``quiet_flags_run``, ``dr4-quiet-flags-v0``;
``quiet_refit_run``, ``STUDY124_RUN=quiet-refit``, ``dr4-quiet-refit-v0``): DR4's binary and blend signs for the
309 638 quiet stars of bright-v0's instrument fit (``mirror-match``, then a merge), then that fit again on the cluster
without the flagged stars (``unflagged``, ``instrument-fit --leave-out-flagged``) and with them (``all``, the control):
1 genx task each, 32 GB, 4 h. Figure gwn08 compares the quiet stars' sky term from each with the giants' own sky.

**The pairs v1** (``pairs_v1_run``, ``STUDY124_RUN=pairs-v1``, ``dr4-short-lag-v2``; design ``giants_noise_v2.md``,
2026-12-05): v0's pairs kept only σ₁² + σ₂²; v1 keeps each pair's two epochs' own reported error, time, scan angle,
flag and transit id, so that the noise can be fitted within each star (is σ informative epoch by epoch? does the white
noise follow the scan angle, the field, the CCD row or the flags?), the star's own signal set apart by the lag. Two
genx jobs: ``short-lag`` (32 tasks, 1 CPU, 8 GB, 1.5 h) and ``summary`` (1 task, 16 GB, 2 h; the table without the
held-out sky, a check against giants-v1's); worst 50 CPU-hours. On ceph ~2.6 GB in 32 shards plus two small files.

**The transit flags** (``transit_flags_run``, ``STUDY124_RUN=transit-flags``, ``dr4-transit-flags-v0``; DR4 book, "The
transit flags over every star"): does any DR4 per-transit flag mark the large-error epochs of the G ≈ 11 feature? Over
every quiet star's and every pre-cut giant's raw batches, by G in 0.1 mag, each flag bit's share in large-error and
normal transits, their mean flux deviation, and their runs. 4 genx jobs: 2 × 16 tasks of 16 batches, 2 merges.

**The slow term in the giants** (``slow_excess_run``, ``STUDY124_RUN=slow-excess``, ``dr4-slow-excess-v0``; v1,
``STUDY124_RUN=slow-excess-v1``, ``dr4-slow-excess-v1``, the same with the jackknife subsets fixed, for its errors; DR4
book, "The slow term in the giants"): the excess beyond the reported errors by lag over every pre-cut giant, by G,
colour and FLAME luminosity, with the scan-angle difference: where the stars' own signal takes over and where the slow
term is the instrument's. 2 genx jobs: ``giants`` (32 tasks of 8 batches) and ``giants-merge``.

**The noise refit v3** (``noise_refit_v3_run``, ``STUDY124_RUN=noise-refit-v3``, ``dr4-noise-refit-v2``; design
``giants_noise_v2.md``, "The refit v3"): the slow part as a term of weeks and a drift, the G ≈ 11 epochs' own white
excess and shared part, fitted on evolved quiet stars (10 G bins, a colour check, injections) and on giants below
120 L☉ (pairs ≥ 3 d, 16 cells by G, colour and latitude). 7 genx jobs, 84 tasks (stages in the function's docstring).

**The quiet refit on known fields** (``noise_refit_fov_run``, ``STUDY124_RUN=noise-refit-fov``,
``dr4-noise-refit-fov-v0``): the quiet stages again, on a quiet epochs file that keeps each transit's field of view
(half the pairs had guessed it as p_× = ½), with the year-by-year field offsets, the large-error cut at G 10.8–12.5 and
the drift's test (the giants' excess estimator on the same quiet stars). 8 genx jobs, 52 tasks.

**The quiet stars re-cleaned with the AF window class** (``quiet_window_run``, ``STUDY124_RUN=quiet-window``,
``dr4-quiet-window-v1``; DR4 book, "The group left: the G ≈ 13 step"): the 256 quiet raw batches cleaned again, now
keeping each transit's AF window class (``af_window``, ``transit_acq_flags`` bits 4–6), then the quiet epochs file with
it as ``window``. 2 genx jobs, 44 tasks.

**The quiet refit per period** (``noise_refit_periods_run``, ``STUDY124_RUN=noise-refit-periods``,
``dr4-noise-refit-periods-v0``; note ``notes/dr4_book/instrument_events``): the quiet stages again on each period of
the mission between the decontaminations, since the noise is several times larger before 2016-08-22; with the excess
estimator per period and injections in the first. 7 genx jobs, 70 tasks.

**The quiet refit v4** (``noise_refit_v4_run``, ``STUDY124_RUN=noise-refit-v4``, ``dr4-noise-refit-v4-v0``; DR4 book,
"The drift lives in the early epochs"): the drift replaced by a long-memory term and white levels for the epochs before
2015-06, beside v3 on the same pairs; a cut at 2015-06, injections, and the excess estimator on the cut epochs. 4 genx
jobs, 40 tasks. Read 2026-12-09: it fails its checks (the long-memory term is the drift; the early excess is not white).

**The quiet refit v5** (``noise_refit_v5_run``, ``STUDY124_RUN=noise-refit-v5``, ``dr4-noise-refit-v5-v0``; DR4 book,
"The refit v5"): v3's drift kept and a correlated term for the epochs before 2015-06, beside v3 on the same pairs, and
injections. 2 genx jobs, 20 tasks. Read 2026-12-09: passes in substance.

**v5 as each star's likelihood** (``noise_v5_calibrate_run``, ``STUDY124_RUN=noise-v5-calibrate``,
``dr4-noise-v5-calibrate-v0``; PLAN T1.31 (0)): each held-out quiet star judged by its own Gaussian likelihood under
v5, with and without a per-star noise scale. 1 genx job, 10 tasks. Read 2026-12-09: a no-go as built (the scale's prior was
too wide by ν/(ν − 2); the typical star is quieter than the pairs' variance; ~1 % of the quiet stars are not quiet).

**v5 fitted by each star's likelihood** (``noise_v5_star_run``, ``STUDY124_RUN=noise-v5-star``, ``dr4-noise-v5-star-v0``;
PLAN T1.34 (1)): the same terms fitted to each quiet star's own multivariate Student-t (its spread of noise levels ν and
an outlier class fitted too), judged held out, with injections. 2 genx jobs, 20 tasks.

**v1: each star its own white level** (``noise_v5_star_v1_run``, ``STUDY124_RUN=noise-v5-star-v1``,
``dr4-noise-v5-star-v1``; PLAN T1.34 (1)): the per-star fit with ln ω_k normal across stars, started at v0's fit.
2 genx jobs, 20 tasks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.observations import gaia_renormalisation as renorm
from gaia_asteroseismology.observations import slow_excess as slow
from gaia_asteroseismology.tasks import noise_v3 as nv3_cut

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
    if os.environ.get("STUDY124_RUN") == "instrument-v2":
        return instrument_v2_run(local)
    if os.environ.get("STUDY124_RUN") == "errors":
        return errors_run(local)
    if os.environ.get("STUDY124_RUN") == "luminosity":
        return luminosity_run(local)
    if os.environ.get("STUDY124_RUN") == "extinction":
        return extinction_run(local)
    if os.environ.get("STUDY124_RUN") == "latitude":
        return latitude_run(local)
    if os.environ.get("STUDY124_RUN") == "pairs-v1":
        return pairs_v1_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-scale":
        return noise_scale_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-scale-v1":
        return noise_scale_run(local, NOISE_SCALE_V1)
    if os.environ.get("STUDY124_RUN") == "quiet-refit-v1":
        return quiet_refit_v1_run(local)
    if os.environ.get("STUDY124_RUN") == "quiet-refit-v2":
        return quiet_refit_v1_run(local, QUIET_REFIT_V2, drift_bin=1.0)
    if os.environ.get("STUDY124_RUN") == "quiet-refit":
        return quiet_refit_run(local)
    if os.environ.get("STUDY124_RUN") == "transit-flags":
        return transit_flags_run(local)
    if os.environ.get("STUDY124_RUN") == "slow-excess":
        return slow_excess_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-refit":
        return noise_refit_run(local)
    if os.environ.get("STUDY124_RUN") == "slow-excess-v1":
        return slow_excess_run(local, SLOW_EXCESS_V1)
    if os.environ.get("STUDY124_RUN") == "noise-refit-v3":
        return noise_refit_v3_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-refit-fov":
        return noise_refit_fov_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-refit-periods":
        return noise_refit_periods_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-refit-v4":
        return noise_refit_v4_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-refit-v5":
        return noise_refit_v5_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-calibrate":
        return noise_v5_calibrate_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star":
        return noise_v5_star_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v1":
        return noise_v5_star_v1_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v2":
        return noise_v5_star_v2_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v3":
        return noise_v5_star_v3_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v3-r1":
        return noise_v5_star_v3_r1_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v4":
        return noise_v5_star_v4_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-v5-star-v5":
        return noise_v5_star_v5_run(local)
    if os.environ.get("STUDY124_RUN") == "quiet-window":
        return quiet_window_run(local)
    if os.environ.get("STUDY124_RUN") == "quiet-labels":
        return quiet_labels_run(local)
    if os.environ.get("STUDY124_RUN") == "noise-parts-quiet":
        return noise_parts_quiet_run()
    if os.environ.get("STUDY124_RUN") == "noise-parts-rerun":
        return noise_parts_rerun()
    if os.environ.get("STUDY124_RUN") == "noise-parts":
        return noise_parts_run(local)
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


GIANT_INSTRUMENT_V2 = "dr4-instrument-giants-v2"   # one drift and one white form (T1.35 (2) (a), (b); 2026-12-10)
V2_ERRORS_MEM, V2_ERRORS_TIME = "4G", "01:00:00"   # errors-v0's stage: 530 s, 1.65 GB peak on rusty (8 folds)


def instrument_v2_run(local: bool = False):
    """The giants' instrument with one drift and one white form (``GIANT_INSTRUMENT_V2``; ``STUDY124_RUN=instrument-v2``;
    Alexandre, 2026-12-10: "Start (a) and (b)", the pipeline audit's first two fixes; PLAN T1.35 (2) (a), (b);
    ``instrument_fit``'s "One drift and one white form"). The stage's file today (``giants-v1``) removes bright-v0's
    30-day drift, fitted with the common windows kept, while the quiet stars' noise model v5 was fitted around
    ``dr4-quiet-refit-v2``'s 1-day drift without them: 0.17 ppt rms apart (0.09 ppt in their 30-day means). And it adds
    the giants' white noise j_g at scale 1 beside nothing, where v5 has its own s σ² + j²: two white forms. This file
    carries the 1-day drift and one white form, the giants' own noise curve v(σ) at zero lag by G and colour, with the
    sky term:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    errors          short-lag-errors        ``dr4-short-lag-v0``'s 32 shards without DR4's held-out sky: each
                                            (G, colour) bin's variance in 8 cells of reported σ at zero lag, its
                                            curve, the 8 sky folds' cross-validation of the curves, and now each
                                            bin's ⟨j_q²⟩ from bright-v0's j₀ e^η (the sky term)
    instrument      instrument-errors       ``giants-v1`` with those curves (every star's white variance its
                                            bin's v(σ) + j_q² − ⟨j_q²⟩; the floor's rule only where a colour bin
                                            has no curve) and ``dr4-quiet-refit-v2/unflagged``'s 1-day drift
    ==============  ======================  =================================================================

    2 genx jobs, 2 tasks of 1 core: errors 4 GB, 1 h (errors-v0's same stage: 530 s, 1.65 GB on rusty; its shards are on
    ceph only); instrument 4 GB, 15 min. Worst 1.25 core-hours. On ceph 3 small files and one instrument file (< 1 MB).
    **Read** (fixed before the data): the folds' pull widths of the curves (median ~1, 5–95 % within ~0.9–1.1; errors-v0's
    were 0.84, 0.68–1.00); ``instrument/done``'s ``curves`` = 25 and ``sky_term`` true; ``drift_source`` the refit's file.
    Then, before it becomes ``dr4_inputs.CURRENT``: the Kepler/TESS calibration (study 127) once with giants-v1 and once
    with this file, and the ladder's floor check on it."""
    from gaia_asteroseismology.tasks import Run, Stage
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    return Run(GIANT_INSTRUMENT_V2, (
        Stage("errors", "short-lag-errors", {"from_dir": f"{NAME}/short-lag", "from_count": 1 if local else TASKS,
                                             "hold_out_sky": "test", "folds": FOLDS, "instrument": INSTRUMENT},
              resources=genx(V2_ERRORS_MEM, V2_ERRORS_TIME)),
        Stage("instrument", "instrument-errors", {"instrument": dr4_inputs.INSTRUMENTS["giants-v1"],
                                                  "errors": f"{GIANT_INSTRUMENT_V2}/errors/error_table.npz",
                                                  "drift": REFIT_INSTRUMENT},
              resources=genx("4G", "00:15:00"), depends_on=("errors",)),
    ), description="Study 124: the giants' instrument v2, the drift v5 was fitted around and the giants' own noise "
                   "curves with the sky term (one drift, one white form)")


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
NOISE_SCALE_V1 = "dr4-noise-scale-v1"  # the same with z from E[V] and the likelihood-change stopping rule (2026-12-07)
QUIET_FLAGS = "dr4-quiet-flags-v0"     # the quiet stars' binary and blend flags (2026-12-06)
QUIET_FLAGS_CHECK = "dr4-quiet-flags-check"
QUIET_IDS = "dr4-campaign-v0/quiet/epochs.npz"          # the 309 638 quiet stars bright-v0's instrument fit read


class QuietEpochs:
    """The quiet epochs file (``QUIET_IDS``) with the epochs in the current common windows taken out of ``mask``: the
    file keeps them (1.4 % of its epochs, cleaned before the windows were widened; found 2026-12-08), and every quiet-star
    reading here drops them, as the giants' files do. Other keys read through."""

    def __init__(self, path=None):
        from gaia_asteroseismology.observations.common_dimming import in_common_windows
        self._f = np.load(path or support.DATA / "runs" / QUIET_IDS)
        self._mask = self._f["mask"] & ~in_common_windows(self._f["t"])
        self.files = self._f.files

    def __getitem__(self, key):
        return self._mask if key == "mask" else self._f[key]


MIRROR = "/mnt/home/gaia/ceph/dr4"
QUIET_FLAG_TABLES = ("All-source/AllSourceAstrometry", "All-source/AllSourceFlags", "Non-single_stars/NssMultiplicity")
QUIET_FLAG_COLUMNS = ("ruwe", "astrometric_excess_noise", "ipd_frac_multi_peak", "ipd_frac_odd_win",
                      "ipd_gof_harmonic_amplitude", "ipd_gof_harmonic_phase", "non_single_star", "phot_variable_flag",
                      "number_of_pairs", "solution_id")      # a column a table lacks is skipped (mirror-match)
QUIET_FLAG_TASKS = 32      # sized by the check (dr4-quiet-flags-check, 2026-12-06): 2 cells (1 002 stars) in 17 s; the
#                            quiet stars sit in 1 788 cells, so ~56 cells (~8 min) a task; 45 min allows dense cells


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
              resources=res({"mem": "8G", "time": "00:30:00" if check else "00:45:00"})),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": n},
              resources=res({"mem": "8G", "time": "00:30:00"}), depends_on=("match",)),
    ), description="Study 124: the quiet stars' binary and blend flags (RUWE, image multi-peak and harmonics, "
                   "non_single_star, resolved pairs) for the instrument fit's 309 638 stars"
                   + (" (cost check, two cells)" if check else ""))
QUIET_REFIT_RUN = "dr4-quiet-refit-v0"     # the quiet stars' instrument refitted on the cluster (2026-12-07)


def quiet_refit_run(local: bool = False):
    """The quiet stars' instrument refitted without their binaries and blends, on the cluster (``QUIET_REFIT_RUN``;
    ``STUDY124_RUN=quiet-refit``; Alexandre, 2026-12-07: "let's plan the quiet star fit on the cluster"). Both stages
    are ``instrument-fit`` with bright-v0's refit settings (``--star-excess``, ``QUIET_G_EDGES``, 30-day drift bins,
    the whole sky, no scale check) on the 309 638 quiet stars of ``QUIET_IDS``. ``unflagged`` leaves out the stars
    ``quality_flags.binary_or_blend`` flags in ``dr4-quiet-flags-v0``'s merge (72 291, 23 %); ``all``, the control,
    keeps them, so the two differ only by the flags and run the same code on the same machine. Sized as bright-v0's
    instrument stage (the same stars, 2.5 h on genx with its scale check, which these skip; 67 min and about 14 GB on
    the laptop): 1 CPU, 32 GB, 4 h each."""
    from gaia_asteroseismology.tasks import Run, Stage
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": "32G", "time": "04:00:00",
                            "environment": CPU_ENV}
    opts = {"epochs": QUIET_IDS, "star_excess": True, "g_edges": ",".join(str(g) for g in QUIET_G_EDGES),
            "drift_bin": 30.0, "iterations": 4, "no_scale_check": True}
    return Run(QUIET_REFIT_RUN, (
        Stage("unflagged", "instrument-fit", {**opts, "leave_out_flagged": f"{QUIET_FLAGS}/merge"}, resources=res),
        Stage("all", "instrument-fit", opts, resources=res),
    ), description="Study 124: the quiet stars' instrument (jitter, sky factor, outliers, drift) refitted without their "
                   "binaries and blends (RUWE, image multi-peak, non_single_star, resolved pairs), beside the same fit "
                   "on every quiet star")


QUIET_REFIT_V1 = "dr4-quiet-refit-v1"     # the quiet stars' instrument without the common windows, + the floor
QUIET_REFIT_V2 = "dr4-quiet-refit-v2"     # the same with the drift in 1-day bins (2026-12-08, after v1's read)


def quiet_refit_v1_run(local: bool = False, name: str = QUIET_REFIT_V1, drift_bin: float = 30.0):
    """The instrument every star stage reads, refitted without the common windows (``QUIET_REFIT_V1``;
    ``STUDY124_RUN=quiet-refit-v1``; Alexandre, 2026-12-07: "Yes, plan it", the refit of the instruments fitted with
    the windows in). ``QUIET_IDS`` kept the windows (1.4 % of its epochs), and every instrument fitted on it had them:
    bright-v0 (the base of giants-v1, the instrument in use) and ``dr4-quiet-refit-v0``. ``instrument-fit`` now drops
    them (2026-12-07). Two stages:

    * ``unflagged``: ``instrument-fit`` as ``dr4-quiet-refit-v0``'s ``unflagged`` (bright-v0's settings, the flagged
      binaries and blends left out, the decision of 2026-12-07), the windows dropped; v0's ``unflagged`` is the
      control (the same stars and settings, the windows in). 1 genx task, 1 CPU, 32 GB, 4 h (v0's took ~1.5–2 h).
    * ``instrument``: the giants' floor (``instrument-giants``) on it, from giants-v1's table (the giants' pairs are
      clean: 0 of 2.6 M epochs in the windows), the candidate successor of giants-v1. 1 genx task, 4 GB, 15 min.

    ``QUIET_REFIT_V2`` (``STUDY124_RUN=quiet-refit-v2``, ``drift_bin`` 1 d; Alexandre, 2026-12-08: "run this drift
    bin"): v1 read (``quiet_refit_v1_figures``, qrv01) showed the stars' common mode in the mission's first year
    (2014-07 to 2015-06) moving 0.3–2 ppt from day to day, a 12-day sawtooth after a +2 ppt transient, which 30-day bins
    average away and leave in every star's residuals at 1–30 d lags (the size of the quiet stars' slow term). In 1-day
    bins (~11 000 epochs a day, error ~0.01 ppt) the drift follows it. Same stars, settings and resources as v1 (v1's
    fit: 2.1 h, 18.3 GB peak).
    """
    from gaia_asteroseismology.tasks import Run, Stage
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": "32G", "time": "04:00:00",
                            "environment": CPU_ENV}
    opts = {"epochs": QUIET_IDS, "star_excess": True, "g_edges": ",".join(str(g) for g in QUIET_G_EDGES),
            "drift_bin": 30.0, "iterations": 4, "no_scale_check": True, "leave_out_flagged": f"{QUIET_FLAGS}/merge"}
    opts["drift_bin"] = drift_bin
    return Run(name, (
        Stage("unflagged", "instrument-fit", opts, resources=res),
        Stage("instrument", "instrument-giants", {"instrument": f"{name}/unflagged/instrument.npz",
                                                  "table": f"{GIANT_INSTRUMENT}/summary/short_lag.npz"},
              resources={} if local else {**res, "mem": "4G", "time": "00:15:00"}, depends_on=("unflagged",)),
    ), description="Study 124: the quiet stars' instrument (jitter, sky factor, outliers, drift) refitted without "
                   "DR4's common dimming windows and without the flagged binaries and blends, then the giants' floor "
                   "on it: the candidate successor of the instrument the star stages read")


QRV_PERIODS = ((1660.0, 1730.0), (1730.0, 1990.0), (1990.0, 2800.0), (2800.0, 3700.0))   # TCB d: the first year, split


def _daily_medians(refresh: bool = False) -> dict:
    """The unflagged quiet stars' common mode, day by day, outside the windows: per star y − its median (windows out),
    then the median over every epoch of each TCB day (days with > 200 epochs). Cached in
    ``data/runs/QUIET_REFIT_V1/local/daily.npz`` (the 2.8 GB epochs file takes a minute or two to read)."""
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    cache = support.DATA / "runs" / QUIET_REFIT_V1 / "local" / "daily.npz"
    if cache.exists() and not refresh:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    with np.load(support.DATA / "runs" / QUIET_IDS, allow_pickle=False) as f:
        keep = ~quiet_flags()["flagged"]
        t, m, y = f["t"][keep], f["mask"][keep].astype(bool), f["y"][keep]
    m &= ~in_common_windows(np.where(m, t, 0.0))
    r = y - np.nanmedian(np.where(m, y, np.nan), axis=1)[:, None]
    tt, rr = t[m], r[m]
    day = np.floor(tt).astype(np.int64)
    d0 = int(day.min())
    i = day - d0
    order = np.lexsort((rr, i))
    i, v = i[order], rr[order]
    days = np.arange(d0, d0 + int(i.max()) + 1)
    lo, hi = np.searchsorted(i, days - d0), np.searchsorted(i, days - d0, side="right")
    n = hi - lo
    med = np.where(n > 200, v[np.minimum((lo + hi) // 2, v.size - 1)], np.nan)
    out = {"day": days.astype(float), "median": med, "n": n}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def quiet_refit_v1_figures(write: bool = True) -> dict:
    """The instrument without the common windows (``QUIET_REFIT_V1``) against the same fit with them in (v0's
    ``unflagged``: the same 237 347 stars and settings). qrv01: the drift, both, over the mission, with the stars' daily
    common mode outside the windows (``_daily_medians``) and the windows shaded; below, the first year. qrv02: the sky
    term η, both, and its change. qrv03: j₀ and ε by G and colour, both. qrv04: the jitter a star is given, the giants'
    floor j_g (giants-v1's table, unchanged) by G in its five colour bins beside the quiet stars' j₀. Numbers ``qrv``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations.common_dimming import (
        DR4_COMMON_BRIGHT_WINDOWS,
        DR4_COMMON_DIMMING_WINDOWS,
    )
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    v0 = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT / "unflagged" / "instrument.npz")
    v1 = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT_V1 / "unflagged" / "instrument.npz")
    fl = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT_V1 / "instrument" / "instrument.npz")
    s1 = json.loads((support.DATA / "runs" / QUIET_REFIT_V1 / "unflagged" / "summary.json").read_text())
    daily = _daily_medians()
    if not np.array_equal(v0.n_bin, v1.n_bin) or not np.allclose(v0.drift_edges, v1.drift_edges):
        raise ValueError("v0's unflagged and v1 are not on the same stars and bins")
    windows = [*DR4_COMMON_DIMMING_WINDOWS, *DR4_COMMON_BRIGHT_WINDOWS]            # BJD − 2 450 000
    de = ps.bjd(v1.drift_edges)
    in_win = np.array([any(lo < de[k + 1] and hi > de[k] for lo, hi in windows) for k in range(de.size - 1)])
    dd = 1e3 * (v1.drift - v0.drift)
    big = int(np.argmax(np.abs(dd)))
    ok = v1.n_bin >= 20
    ratio_j, ratio_e = (v1.j0 / v0.j0)[ok], (v1.eps / v0.eps)[ok]
    used = (v0.n_pixel > 0) & (v1.n_pixel > 0)
    day, med = daily["day"], 1e3 * daily["median"]
    good = np.isfinite(med)
    rms = [float(np.sqrt(np.mean(med[good & (day >= a) & (day < b)] ** 2))) for a, b in QRV_PERIODS]
    share = [float(daily["n"][(day >= a) & (day < b)].sum() / daily["n"].sum()) for a, b in QRV_PERIODS]
    beyond = good & (np.abs(med) > 0.5)
    after = good & (day >= QRV_PERIODS[2][0])
    t_peak = int(np.nanargmax(np.where(good & (day < 1730), med, -np.inf)))
    year = lambda t: 2010.0 + t / 365.25                                       # noqa: E731
    dg, mg = day[good], med[good]                    # the sawtooth: day-to-day rises > 0.2 ppt, two within 2 d as one
    rise = np.flatnonzero((np.diff(mg) > 0.2) & (np.diff(dg) <= 2) & (dg[1:] >= QRV_PERIODS[1][0]))
    rise = rise[np.r_[True, np.diff(dg[rise + 1]) > 2]]
    jumps, t_jump = np.diff(mg)[rise], dg[rise + 1]
    thin = lambda x: f"{x:,}".replace(",", r"\,")                              # noqa: E731
    nums = {"qrvStars": thin(int(v1.n_bin.sum())), "qrvDropped": thin(int(s1["windows_dropped"])),
            "qrvJRatioLo": f"{100 * (ratio_j.min() - 1):+.1f}", "qrvJRatioHi": f"{100 * (ratio_j.max() - 1):+.1f}",
            "qrvEpsRatioLo": f"{ratio_e.min():.2f}", "qrvEpsRatioHi": f"{ratio_e.max():.2f}",
            "qrvEpsRatioMedian": f"{np.median(ratio_e):.2f}",
            "qrvEtaRmsOld": f"{np.sqrt(np.mean(v0.eta[used] ** 2)):.3f}",
            "qrvEtaRmsNew": f"{np.sqrt(np.mean(v1.eta[used] ** 2)):.3f}",
            "qrvEtaCorr": f"{np.corrcoef(v0.eta[used], v1.eta[used])[0, 1]:.3f}",
            "qrvEtaDiff": f"{np.sqrt(np.mean((v1.eta - v0.eta)[used] ** 2)):.3f}",
            "qrvEtaError": f"{np.median(v1.eta_error[used]):.3f}",
            "qrvVariableMax": f"{np.max(np.abs(v1.variable - v0.variable)[ok]):.2f}",
            "qrvDriftOutside": f"{np.sqrt(np.mean(dd[~in_win] ** 2)):.3f}",
            "qrvDriftError": f"{1e3 * np.median(v1.drift_error):.4f}",
            "qrvDriftBinLo": f"{de[big]:.0f}", "qrvDriftBinHi": f"{de[big + 1]:.0f}",
            "qrvDriftOld": f"{1e3 * v0.drift[big]:+.2f}", "qrvDriftNew": f"{1e3 * v1.drift[big]:+.2f}",
            "qrvDriftMove": f"{dd[big]:+.2f}",
            "qrvDriftRmsOld": f"{1e3 * np.std(v0.drift[~in_win]):.3f}",
            "qrvPeak": f"{med[t_peak]:+.1f}", "qrvPeakDay": f"{ps.bjd(day[t_peak]):.0f}",
            "qrvDaysBeyond": str(int(beyond.sum())),
            "qrvLastBeyond": f"{ps.bjd(day[beyond].max()):.0f}", "qrvLastBeyondYear": f"{year(day[beyond].max()):.1f}",
            "qrvAfterMax": f"{np.abs(med[after]).max():.2f}",
            "qrvSawCount": str(t_jump.size), "qrvSawPeriod": f"{np.median(np.diff(t_jump)):.0f}",
            "qrvSawFirst": f"{ps.bjd(t_jump.min()):.0f}", "qrvSawLast": f"{ps.bjd(t_jump.max()):.0f}",
            "qrvSawLastYear": f"{year(t_jump.max()):.1f}",
            "qrvSawJumpLo": f"{jumps.min():.1f}", "qrvSawJumpHi": f"{jumps.max():.1f}",
            **{f"qrvRms{w}": f"{r:.2f}" if r > 0.1 else f"{r:.3f}" for w, r in zip(("A", "B", "C", "D"), rms)},
            **{f"qrvShare{w}": f"{100 * s:.1f}" for w, s in zip(("A", "B", "C", "D"), share)}}
    nums = _signed(nums)

    def shade(ax):
        for lo, hi in windows:
            ax.axvspan(lo, hi, color="0.85", lw=0, zorder=0)

    def steps(ax, fit, **kw):
        ax.stairs(1e3 * fit.drift, ps.bjd(fit.drift_edges), baseline=None, **kw)

    with ps.style():
        fig, axs = plt.subplots(2, 1, figsize=(ps.WIDTH, 0.85 * ps.WIDTH))
        for ax, (lo, hi) in zip(axs, ((day[good].min() - 20, day[good].max() + 20), (1660.0, 1990.0))):
            shade(ax)
            ax.plot(ps.bjd(day[good]), med[good], ".", ms=2.5, color="0.45", label="Daily median, windows out")
            steps(ax, v0, color=ps.COLOURS[0], lw=1.5, ls="--", label="Drift, windows in (v0)")
            steps(ax, v1, color=ps.COLOURS[1], lw=1.8, label="Drift, windows out (v1)")
            ax.set_xlim(*ps.bjd(np.array([lo, hi])))
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylabel("Common mode [ppt]")
            ps.time_axis(ax, years=ax is axs[0])
        axs[0].set_ylim(-1.2, 2.3)
        axs[1].set_ylim(-1.2, 2.3)
        axs[0].legend(frameon=False, loc="upper right", fontsize="small")
        axs[1].set_title("The first year, 2014--2015 (grey: the windows)", fontsize="medium")
        ps.save(fig, "qrv01_drift.pdf", write)

        fig = plt.figure(figsize=(1.5 * ps.WIDTH, 0.42 * ps.WIDTH))
        e0, e1 = (np.where(f.n_pixel > 0, f.eta, np.nan) for f in (v0, v1))
        ps.sky_map(fig, 131, e0, r"Sky term $\eta$", cmap="RdBu_r", centre=0.0, vmin=-0.3, vmax=0.3,
                   title="Windows in (v0)")
        ps.sky_map(fig, 132, e1, r"Sky term $\eta$", cmap="RdBu_r", centre=0.0, vmin=-0.3, vmax=0.3,
                   title="Windows out (v1)", latitude_label=False)
        ps.sky_map(fig, 133, e1 - e0, r"Change in $\eta$", cmap="RdBu_r", centre=0.0, vmin=-0.1, vmax=0.1,
                   title="v1 $-$ v0", latitude_label=False)
        ps.save(fig, "qrv02_sky_term.pdf", write)

        ge = v1.g_edges
        mid = 0.5 * (ge[1:] + ge[:-1])
        words = ("$BP-RP<0.85$", "0.85--1.3", "$>1.3$")
        fig, axs = plt.subplots(1, 2, figsize=(1.2 * ps.WIDTH, 0.5 * ps.WIDTH))
        for k in range(3):
            m = ok[:, k]
            for f, style, lab in ((v0, "o--", None), (v1, "o-", words[k])):
                kw = dict(ms=6, lw=1.5 if f is v1 else 1, color=ps.COLOURS[k], mfc=None if f is v1 else "white")
                axs[0].plot(mid[m], 1e3 * f.j0[m, k], style, label=lab, **kw)
                axs[1].plot(mid[m], 100 * f.eps[m, k], style, **kw)
        axs[0].set_ylabel("Jitter $j_0$ [ppt]")
        axs[1].set_ylabel(r"Outlier rate $\varepsilon$ [\%]")
        axs[0].set_ylim(0, None)
        axs[1].set_ylim(0, None)
        for ax in axs:
            ax.set_xlabel("$G$ [mag]")
        axs[0].set_title("windows in open, out filled", fontsize="medium")
        axs[0].legend(frameon=False)
        ps.save(fig, "qrv03_jitter_outliers.pdf", write)

        gge, gce, gj = fl.giant_g_edges, fl.giant_colour_edges, 1e3 * fl.giant_j0
        gmid = 0.5 * (gge[1:] + gge[:-1])
        fig, ax = plt.subplots(figsize=(1.1 * ps.WIDTH, 0.6 * ps.WIDTH))
        cols = plt.get_cmap("plasma")(np.linspace(0.05, 0.85, gj.shape[1]))
        for c in range(gj.shape[1]):
            m = np.isfinite(gj[:, c]) & (gj[:, c] > 0)
            ax.plot(gmid[m], gj[m, c], "s-", color=cols[c], ms=6, lw=1.5,
                    label=f"giants, {gce[c]:g}--{gce[c + 1]:g}")
        m = ok[:, 2]
        ax.plot(mid[m], 1e3 * v1.j0[m, 2], "o:", color="0.3", ms=5, lw=1.2, label=r"quiet stars, $>1.3$ (v1)")
        ax.set_yscale("log")
        ax.set_yticks([0.3, 0.5, 1, 2, 3, 5])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_minor_formatter(lambda v, _: "")
        ax.set_xlabel("$G$ [mag]")
        ax.set_ylabel("White noise [ppt]")
        ax.legend(frameon=False, fontsize="small", title="$BP-RP$", title_fontsize="small", loc="center left",
                  bbox_to_anchor=(1.0, 0.5))
        ps.save(fig, "qrv04_floor.pdf", write)
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("qrv", nums)
    return nums


def quiet_refit_v2_figures(write: bool = True) -> dict:
    """The instrument with a daily drift (``QUIET_REFIT_V2``) against v1's 30-day one (the same stars and settings).
    qrw01: the first year's daily common mode (``_daily_medians``) with each drift (above) and what each leaves (below).
    Numbers ``qrw``: the rms left by period (``QRV_PERIODS``) with no drift, v1's and v2's, the days beyond ±0.5 ppt,
    v2's drift against the daily medians, and j₀, ε, η against v1."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations.common_dimming import (
        DR4_COMMON_BRIGHT_WINDOWS,
        DR4_COMMON_DIMMING_WINDOWS,
    )
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    v1 = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT_V1 / "unflagged" / "instrument.npz")
    v2 = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT_V2 / "unflagged" / "instrument.npz")
    if not np.array_equal(v1.n_bin, v2.n_bin):
        raise ValueError("v1 and v2 are not on the same stars")
    daily = _daily_medians()
    day, med = daily["day"], daily["median"]
    good = np.isfinite(med)

    def at(fit, t):
        i = np.clip(np.searchsorted(fit.drift_edges, t, side="right") - 1, 0, fit.drift.size - 1)
        return fit.drift[i]
    left = {}
    for key, fit in (("none", None), ("v1", v1), ("v2", v2)):
        r = med - (at(fit, day + 0.5) if fit is not None else 0.0)
        left[key] = 1e3 * (r - np.nanmedian(r[good]))
    nums = {}
    for key, word in (("none", "None"), ("v1", "One"), ("v2", "Two")):
        for w, (a, b) in zip("ABCD", QRV_PERIODS):
            sel = good & (day >= a) & (day < b)
            r = float(np.sqrt(np.mean(left[key][sel] ** 2)))
            nums[f"qrw{word}{w}"] = f"{r:.2f}" if r > 0.1 else f"{r:.3f}"
        nums[f"qrw{word}Beyond"] = str(int(np.sum(good & (np.abs(left[key]) > 0.5))))
    d2 = at(v2, day[good] + 0.5)
    fin = np.isfinite(v2.drift_error)
    ok = v1.n_bin >= 20
    used = (v1.n_pixel > 0) & (v2.n_pixel > 0)
    rj, re = (v2.j0 / v1.j0)[ok], (v2.eps / v1.eps)[ok & (v1.n_bin >= 100)]
    nums.update({"qrwBins": str(v2.drift.size), "qrwBinsFilled": str(int(fin.sum())),
                 "qrwDriftError": f"{1e3 * np.median(v2.drift_error[fin]):.3f}",
                 "qrwCorr": f"{np.corrcoef(d2, med[good])[0, 1]:.2f}",
                 "qrwSlope": f"{np.polyfit(med[good], d2, 1)[0]:.2f}",
                 "qrwJLo": f"{100 * (rj.min() - 1):+.1f}", "qrwJHi": f"{100 * (rj.max() - 1):+.1f}",
                 "qrwJMedian": f"{100 * (np.median(rj) - 1):+.1f}",
                 "qrwEpsLo": f"{re.min():.2f}", "qrwEpsHi": f"{re.max():.2f}",
                 "qrwEtaCorr": f"{np.corrcoef(v1.eta[used], v2.eta[used])[0, 1]:.3f}",
                 "qrwEtaDiff": f"{np.sqrt(np.mean((v2.eta - v1.eta)[used] ** 2)):.3f}",
                 "qrwEtaError": f"{np.median(v2.eta_error[used]):.3f}",
                 "qrwVariableMax": f"{np.max(np.abs(v2.variable - v1.variable)[ok]):.2f}"})
    nums = _signed(nums)
    windows = [*DR4_COMMON_DIMMING_WINDOWS, *DR4_COMMON_BRIGHT_WINDOWS]
    first = good & (day < QRV_PERIODS[1][1])
    with ps.style():
        fig, axs = plt.subplots(2, 1, figsize=(ps.WIDTH, 0.8 * ps.WIDTH), sharex=True)
        for ax in axs:
            for lo, hi in windows:
                ax.axvspan(lo, hi, color="0.85", lw=0, zorder=0)
            ax.axhline(0, color="k", lw=0.5)
        axs[0].plot(ps.bjd(day[first]), 1e3 * med[first], ".", ms=3, color="0.45", label="Daily median, windows out")
        axs[0].stairs(1e3 * v1.drift, ps.bjd(v1.drift_edges), baseline=None, color=ps.COLOURS[1], lw=1.8,
                      label="Drift, 30-day bins (v1)")
        axs[0].stairs(1e3 * v2.drift, ps.bjd(v2.drift_edges), baseline=None, color=ps.COLOURS[3], lw=1.0,
                      label="Drift, 1-day bins (v2)")
        axs[0].set_ylabel("Common mode [ppt]")
        axs[0].legend(frameon=False, loc="upper right", fontsize="small")
        axs[1].plot(ps.bjd(day[first]), left["v1"][first], ".", ms=3, color=ps.COLOURS[1], label="Left by v1")
        axs[1].plot(ps.bjd(day[first]), left["v2"][first], ".", ms=3, color=ps.COLOURS[3], label="Left by v2")
        axs[1].set_ylabel("Left after the drift [ppt]")
        axs[1].legend(frameon=False, loc="upper right", fontsize="small")
        for ax in axs:
            ax.set_ylim(-1.2, 2.3)
        axs[1].set_xlim(*ps.bjd(np.array([QRV_PERIODS[0][0], QRV_PERIODS[1][1]])))
        ps.time_axis(axs[1], years=False)
        axs[0].set_title("The first year, 2014--2015 (grey: the windows)", fontsize="medium")
        ps.save(fig, "qrw01_daily_drift.pdf", write)
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("qrw", nums)
    return nums


NOISE_BINS = 25                        # short_lag.G_EDGES × COLOUR_EDGES
NOISE_REPLICAS = 2                     # C5: injections per bin
NOISE_STAR_TASKS = 20                  # C6: the grid pilot's 300 stars, 15 a task (as dr4-npe-pilot-v1)
NOISE_CHECK_TASKS = 10                 # C6: 30 stars a task, 20–60 s a star
FIT_TIME_V1 = "06:00:00"               # v1's fits: to be sized from the local refits of bins 7 and 22
INJECT_TIME_V1 = "04:00:00"


def noise_scale_run(local: bool = False, name: str = NOISE_SCALE):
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
    checks. The instrument written here is a candidate: ``dr4_inputs`` gains giants-v2 only if the verdict accepts.

    ``name`` ``NOISE_SCALE_V1`` (``STUDY124_RUN=noise-scale-v1``; 2026-12-07, Alexandre: "let's run this on the
    cluster", after the v0 read found C1's z at exp⟨ln j⟩ and fits stopped on ridges): the same campaign on the fixed
    ``pair_noise`` (z from each star's posterior mean of V, M3's scan-angle factor in it, L-BFGS stopped on the
    likelihood's change over ``pair_noise.WINDOW`` iterations); the old noise's checks are v0's (unchanged inputs), so
    checks-old is not run again."""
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
    instrument = f"{name}/instrument/instrument.npz"
    old_stars = f"{s83.NPE_PILOT_V1}/merge1/stars.h5"
    rerun_old = name == NOISE_SCALE
    old_checks = f"{name if rerun_old else NOISE_SCALE}/checks-old-merge/checks.npz"
    fit_time, inject_time = ("03:00:00", "02:00:00") if name == NOISE_SCALE else (FIT_TIME_V1, INJECT_TIME_V1)
    return Run(name, (
        # a 3 000-star bin's crossed fit took 45–110 s a form on the laptop; 6 000 stars, 5 forms and 16 bootstrap
        # refits: about an hour at worst
        Stage("fit", "noise-scale-fit", fit_opts, count=n_bins, resources=genx("8G", fit_time)),
        Stage("inject", "noise-scale-fit", {**fit_opts, "inject": True}, count=n_inject,
              resources=genx("8G", inject_time)),
        Stage("summary", "noise-scale-summary", {"from_stage": "fit", "from_count": n_bins, "inject_stage": "inject",
                                                 "inject_count": n_inject},
              resources=genx("4G", "00:30:00"), depends_on=("fit", "inject")),
        Stage("instrument", "instrument-errors", {"instrument": i["base_instrument"],
                                                  "errors": f"{name}/summary/noise_table.npz"},
              resources=genx("4G", "00:15:00"), depends_on=("summary",)),
        Stage("stars", "star-stage", {**stage0.config, "instrument": instrument}, count=n_stars,
              resources=stage0.resources, depends_on=("instrument",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n_stars},
              resources=genx("16G", "00:30:00"), depends_on=("stars",)),
        Stage("checks-new", "star-checks", {"stars": f"{name}/merge/stars.h5"}, count=n_checks,
              resources=genx("8G", "02:00:00"), depends_on=("merge",)),
        Stage("checks-new-merge", "star-checks-merge", {"from_stage": "checks-new", "from_count": n_checks},
              resources=genx("4G", "00:15:00"), depends_on=("checks-new",)),
        *((Stage("checks-old", "star-checks", {"stars": old_stars}, count=n_checks, resources=genx("8G", "02:00:00")),
           Stage("checks-old-merge", "star-checks-merge", {"from_stage": "checks-old", "from_count": n_checks},
                 resources=genx("4G", "00:15:00"), depends_on=("checks-old",))) if rerun_old else ()),
        Stage("verdict", "noise-scale-verdict", {"summary": f"{name}/summary/summary.json",
                                                 "checks_new": f"{name}/checks-new-merge/checks.npz",
                                                 "checks_old": old_checks},
              resources=genx("4G", "00:15:00"),
              depends_on=("checks-new-merge", "checks-old-merge") if rerun_old else ("checks-new-merge",)),
    ), description="Study 124: the giants' noise with the error scale s fitted within stars (forms M0-M5 by bin), "
                   "checks C1-C5 on held-out pairs and injections, the candidate giants-v2 instrument, and C6 "
                   "(dr4-npe-pilot-v1's stage under it, predictive checks against the old noise)")


NOISE_PARTS = "dr4-noise-parts-proto-v0"      # the three-part noise model's prototype (2026-12-07)
NOISE_PARTS_BINS = "6,11"                      # the giants' bins: G 9.5–10.8 and 10.8–11.6, BP − RP 1.6–2.0
NOISE_PARTS_G = "9.5,10.8,11.0,11.25,11.6,12.0,12.5,13.0,13.5"   # the quiet stars' G bins


def noise_parts_run(local: bool = False):
    """The three-part noise model's prototype (``NOISE_PARTS``; ``STUDY124_RUN=noise-parts``; Alexandre, 2026-12-07: "go
    ahead with the two-bin prototype", then "this should run on the cluster"; DR4 book, "The calibration run"):

    ==============  =====================  =================================================================
    stage           task                   what it does
    ==============  =====================  =================================================================
    giants          noise-scale-fit        two of v1's bins (``NOISE_PARTS_BINS``), M2 beside MW (the free
                                           form W(σ), no j), crossed fit and held-out judgement as v1, both
                                           bootstrapped
    giants-inject   noise-scale-fit        the same bins' pairs drawn again under a known M2 truth, 2
                                           replicas: does MW recover ln v(σ)
    quiet           quiet-noise-parts      per G bin of ``NOISE_PARTS_G``: the quiet stars' white part, fields'
                                           offset and slow part(s) from pairs at every lag (unflagged, BP − RP
                                           < 1.8, held-out sky out, the drift removed), one and two slow
                                           terms, bootstrapped; held-out var z by lag on the other stars
    ==============  =====================  =================================================================

    Sized from v1 (whose fit tasks, 6 forms and 24 bootstrap refits, finished within 6 h; here 2 forms and 16) and from
    the laptop (a quiet bin: 263 s with one bootstrap refit each, 1.4 GB; eight each about 25 min)."""
    from gaia_asteroseismology.tasks import Run, Stage
    i = dr4_inputs.inputs_of(PAIRS_V1)
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    fit_opts = {"pairs": f"{PAIRS_V1}/short-lag", "from_count": 1 if local else TASKS, "thermometer": i["thermometer"],
                "hold_out_sky": "test", "forms": "M2,MW", "bins": NOISE_PARTS_BINS,
                **({"max_stars": 300, "n_boot": 2} if local else {})}
    n_g = len(NOISE_PARTS_G.split(",")) - 1
    return Run(NOISE_PARTS, (
        Stage("giants", "noise-scale-fit", fit_opts, count=2, resources=genx("8G", FIT_TIME_V1)),
        Stage("giants-inject", "noise-scale-fit", {**fit_opts, "inject": True}, count=4,
              resources=genx("8G", INJECT_TIME_V1)),
        Stage("quiet", "quiet-noise-parts", {"epochs": QUIET_IDS, "flags": f"{QUIET_FLAGS}/merge",
                                             "instrument": f"{QUIET_REFIT}/unflagged/instrument.npz",
                                             "g_edges": NOISE_PARTS_G, **({"max_stars": 300, "n_boot": 1} if local else {})},
              count=1 if local else n_g, resources=genx("4G", "01:00:00")),
    ), description="Study 124: the three-part noise model's prototype: the giants' free-form white noise (MW) beside "
                   "M2 in two bins, with injections, and the quiet stars' white, fields' offset and slow parts by G")


NOISE_PARTS_RERUN = "dr4-noise-parts-proto-v0-rerun"
NOISE_PARTS_RERUN_BINS = "0,2,3,4"     # the quiet bins that ran out of their hour (G 9.5–10.8, 11–12)
NOISE_PARTS_RERUN_TIME = "02:00:00"


NOISE_PARTS_QUIET = "dr4-noise-parts-quiet-v1"   # the quiet stage again, the common windows' epochs dropped (2026-12-08)


def noise_parts_quiet_run():
    """The prototype's quiet stage again on all eight G bins of NOISE_PARTS_G, the epochs in the common windows dropped
    (``quiet-noise-parts --windows``, default the current version; v0 and its rerun kept them, 1.4 % of the quiet epochs:
    the quiet epochs file was cleaned before the windows were widened; found 2026-12-08). Same seeds and options
    otherwise, with the fixes of the rerun (ℓ bounded, the one-term fit bootstrapped, the file written as it goes).
    8 genx tasks of 2 h (v0's tasks took 34–51 min with both fits bootstrapped; the rerun's 9–36 min)."""
    from gaia_asteroseismology.tasks import Run, Stage
    n_g = len(NOISE_PARTS_G.split(",")) - 1
    return Run(NOISE_PARTS_QUIET, (
        Stage("quiet", "quiet-noise-parts", {"epochs": QUIET_IDS, "flags": f"{QUIET_FLAGS}/merge",
                                             "instrument": f"{QUIET_REFIT}/unflagged/instrument.npz",
                                             "g_edges": NOISE_PARTS_G, "windows": "dr4-w1"},
              count=n_g, resources={**RES["summary"], "mem": "4G", "time": NOISE_PARTS_RERUN_TIME}),
    ), description="Study 124: the quiet stars' noise in three parts, eight G bins, the common windows' epochs dropped")


NOISE_REFIT = "dr4-noise-refit-v1"        # the noise model refitted in full: quiet stars and giants (2026-12-08)
REFIT_INSTRUMENT = f"{QUIET_REFIT_V2}/unflagged/instrument.npz"   # the drift without the windows and the flagged
COLOUR_SPLIT_G = "9.5,11.6,12.5,13.5"      # the colour split's G bins: coarse, the red quiet stars are few
COLOUR_SPLIT = (("blue", -10.0, 1.0), ("mid", 1.0, 1.3), ("red", 1.3, 1.8))   # BP − RP, as the held-out check's
REFIT_FIT_TIME = "03:00:00"                # the prototype's giants: M2 and MW in 45–57 min a bin, injections 41–65


def _refit_bins(stage: str, run: str = NOISE_REFIT) -> list[dict]:
    """One stage's bin files of a noise run as fetched, by bin."""
    files = sorted((support.DATA / "runs" / run / stage).glob("bin_*.json"))
    return sorted((json.loads(f.read_text()) for f in files), key=lambda r: (r["bin"], r.get("replica", 0)))


def _var_u(r: dict, model: str) -> np.ndarray:
    """A quiet bin's held-out var u by lag under one model (NaN where a lag bin had too few pairs)."""
    return np.array([np.nan if x is None else x for x in r["heldout"][model]["gaussianised"]["var_z"]])


def _cross_field(tau):
    """p×, the chance two epochs τ apart are in different fields: 1 at the 1.8 h lag, ½ beyond (the pair model's)."""
    return np.where(np.asarray(tau) < 0.09, 1.0, 0.5)


def noise_refit_figures(write: bool = True) -> dict:
    """The noise model refitted in full (``NOISE_REFIT``; DR4 book, "The noise model refitted"). nrf01: what each part
    adds to a pair's variance against the time between its epochs, in a bright and a faint quiet bin (the model, at the
    bin's median σ). nrf02: the quiet stars' parts against G (κ, ℓ, τ_o, ν), beside the windows-out prototype
    (``NOISE_PARTS_QUIET``, on v1's 30-day drift). nrf03: the held-out var u at 1.8 h and at 1–8 yr against G under
    Gaia's errors, the renormalised errors, our white part and our three parts. nrf04: the colour check (κ, τ_o, ν by
    colour in three G ranges). nrf05: the giants' 25 bins (MW's held-out gain over M2, var z at 1.8 h, its worst σ
    quartile). nrf06: the injections' pulls of ln v. Numbers ``nrf``."""
    import matplotlib.pyplot as plt
    quiet = _refit_bins("quiet")
    proto = {r["bin"]: r for r in _refit_bins("quiet", NOISE_PARTS_QUIET)}
    colour = {name: _refit_bins(f"quiet-{name}") for name, *_ in COLOUR_SPLIT}
    giants, inject = _refit_bins("giants"), _refit_bins("giants-inject")
    edges = np.asarray(quiet[0]["lag_edges"])
    mid = np.sqrt(edges[:-1] * edges[1:])
    gm = np.array([np.mean(r["g_range"]) for r in quiet])
    th = [r["parts"]["slow1"] for r in quiet]
    er = [r["errors"]["slow1"] for r in quiet]
    eleven = [i for i, r in enumerate(quiet) if r["g_range"] == [11.0, 11.25]]   # the day-scale excess: ℓ to its bound
    nums = {}
    with ps.style():
        # nrf01: the parts of a pair's variance against lag
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.1), sharey=True)
        tau = np.geomspace(0.05, 3000, 400)
        for ax, b in zip(axes, (0, 6), strict=True):
            r, t = quiet[b], quiet[b]["parts"]["slow1"]
            sig = r["sigma_quartile_edges"][1]                         # the bin's median reported error
            parts = [("Gaia's reported error", np.full(tau.size, sig**2), ps.COLOURS[6]),
                     ("white excess", np.full(tau.size, (t["s"] - 1) * sig**2 + t["j"] ** 2), ps.COLOURS[1]),
                     ("field offset", t["tau_o"] ** 2 * _cross_field(tau), ps.COLOURS[2]),
                     ("slow term", t["kappa"] ** 2 * (1 - np.exp(-tau / t["ell"])), ps.COLOURS[0])]
            base = np.zeros(tau.size)
            for label, v, c in parts:                          # per epoch: half the pair's variance [ppt²]
                ax.fill_between(tau, 1e6 * base, 1e6 * (base + v), color=c, alpha=0.75, lw=0, label=label)
                base = base + v
            ax.set_xscale("log")
            ax.set_xlabel("Time between the two epochs [d]")
            ax.set_title(f"$G$ {r['g_range'][0]}--{r['g_range'][1]}")
        axes[0].set_ylabel("Variance per epoch [ppt$^2$]")
        axes[1].legend(frameon=False, fontsize=9, loc="upper left")
        ps.save(fig, "nrf01_parts_by_lag.pdf", write)
        # nrf02: the parts against G, refit beside the prototype
        fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH, 4.6), sharex=True)
        for ax, key, label, sc in zip(axes.flat, ("kappa", "ell", "tau_o", "nu"),
                                      ("Slow term $\\kappa$ [ppt]", "Its memory $\\ell$ [d]",
                                       "Field offset $\\tau_o$ [ppt]", "Tail $\\nu$"), (1e3, 1, 1e3, 1), strict=True):
            v = np.array([t[key] * sc for t in th])
            e = np.array([min(x[key] * sc, 1e4) for x in er])
            ok = np.array([i not in eleven for i in range(len(quiet))])
            pv = np.array([proto[r["bin"]]["parts"]["slow1"][key] * sc for r in quiet])
            ax.plot(gm, pv, "o", mfc="none", color=ps.COLOURS[5], label="before (30-day drift)", ms=6)
            ax.errorbar(gm[ok], v[ok], e[ok], fmt="o", color=ps.COLOURS[0], label="refit (daily drift)", ms=4,
                        capsize=2)
            ax.plot(gm[~ok], v[~ok], "x", color=ps.COLOURS[3], ms=7, label="$G$ 11--11.25: not determined")
            ax.set_ylabel(label)
            if key == "ell":
                ax.set_yscale("log")
                ax.set_ylim(5, 2e4)
        for ax in axes[1]:
            ax.set_xlabel("$G$ [mag]")
        axes[1, 1].legend(frameon=False, fontsize=8, loc="upper right")
        ps.save(fig, "nrf02_quiet_parts.pdf", write)
        # nrf03: held-out calibration against G
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, k, title in zip(axes, (0, len(mid) - 1), ("1.8 hours apart", "1--8 years apart"), strict=True):
            for m, label, c in NP_MODELS:
                ax.plot(gm, [_var_u(r, m)[k] for r in quiet], "o-", color=ps.COLOURS[c], label=label, ms=4)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set_yscale("log")
            ax.set_xlabel("$G$ [mag]")
            ax.set_title(title)
        axes[0].set_ylabel("Held-out variance of $u$")
        axes[0].set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.08))
        ps.save(fig, "nrf03_calibration.pdf", write)
        # nrf04: the colour check
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 2.9))
        cmid = {"blue": 0.85, "mid": 1.15, "red": 1.55}
        granges = [tuple(r["g_range"]) for r in colour["blue"]]
        for gi, gr in enumerate(granges):
            for ax, key, label, sc in zip(axes, ("kappa", "tau_o", "nu"),
                                          ("Slow term $\\kappa$ [ppt]", "Field offset $\\tau_o$ [ppt]", "Tail $\\nu$"),
                                          (1e3, 1e3, 1), strict=True):
                x = [cmid[n] for n in colour]
                y = [colour[n][gi]["parts"]["slow1"][key] * sc for n in colour]
                e = [colour[n][gi]["errors"]["slow1"][key] * sc for n in colour]
                ax.errorbar(np.array(x) + 0.02 * (gi - 1), y, e, fmt="o-", color=ps.COLOURS[gi], ms=4, capsize=2,
                            label=f"$G$ {gr[0]}--{gr[1]}")
                ax.set_xlabel("$BP-RP$ [mag]")
                ax.set_ylabel(label)
        axes[0].set_ylim(0, 2.0)
        axes[0].legend(frameon=False, fontsize=8)
        ps.save(fig, "nrf04_colour_check.pdf", write)
        # nrf05: the giants' bins
        if giants:
            ge = sorted({tuple(r["g_range"]) for r in giants})
            ce = sorted({tuple(r["colour_range"]) for r in giants})
            gain, vz, worst = (np.full((len(ge), len(ce)), np.nan) for _ in range(3))
            for r in giants:
                i, j = ge.index(tuple(r["g_range"])), ce.index(tuple(r["colour_range"]))
                fm = r["forms"]
                gain[i, j] = fm["MW"]["heldout_ll"] - fm["M2"]["heldout_ll"]
                c = fm["MW"]["c1"]
                vz[i, j] = c["lag"][0][0]
                q = np.array([x[0] for x in c["sigma_quartile"][0]])
                worst[i, j] = q[np.argmax(np.abs(q - 1))]
            fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 2.9), sharey=True)
            for ax, a, title, fmt in zip(axes, (gain, vz, worst),
                                         ("MW's gain over M2", "Var $z$ at 1.8 h", "worst $\\sigma$ quartile"),
                                         (".0f", ".2f", ".2f"), strict=True):
                ax.imshow(np.ones_like(a), cmap="Greys", vmin=0, vmax=10, aspect="auto", origin="lower")
                for i in range(len(ge)):
                    for j in range(len(ce)):
                        if np.isfinite(a[i, j]):
                            bad = (title.startswith("MW") and a[i, j] < 0) or \
                                (title.startswith("Var") and abs(a[i, j] - 1) > 0.1) or \
                                (title.startswith("worst") and abs(a[i, j] - 1) > 0.15)
                            ax.text(j, i, f"{a[i, j]:{fmt}}", ha="center", va="center", fontsize=8,
                                    color=ps.COLOURS[3] if bad else "k", weight="bold" if bad else "normal")
                ax.set_xticks(range(len(ce)), [f"{c[0]:g}--{c[1]:g}" for c in ce], rotation=45, fontsize=8)
                ax.set_xlabel("$BP-RP$")
                ax.set_title(title, fontsize=10)
            axes[0].set_yticks(range(len(ge)), [f"{g[0]:g}--{g[1]:g}" for g in ge])
            axes[0].set_ylabel("$G$ [mag]")
            ps.save(fig, "nrf05_giants.pdf", write)
        # nrf06: the injections
        if inject:
            pulls = np.array([(np.array(r["forms"]["MW"]["ln_v"]) - np.array(r["truth"]["ln_v"]))
                              / np.array(r["forms"]["MW"]["ln_v_err"]) for r in inject])
            diff = np.array([np.array(r["forms"]["MW"]["ln_v"]) - np.array(r["truth"]["ln_v"]) for r in inject])
            fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 2.9))
            for k, label in enumerate(("10th", "50th", "90th")):
                axes[0].hist(pulls[:, k], bins=np.linspace(-6, 6, 25), histtype="step", lw=1.5, color=ps.COLOURS[k],
                             label=f"{label} percentile of $\\sigma$")
                axes[1].hist(100 * diff[:, k], bins=np.linspace(-15, 15, 31), histtype="step", lw=1.5,
                             color=ps.COLOURS[k])
            axes[0].set_xlabel("Pull of $\\ln v$ [bootstrap errors]")
            axes[1].set_xlabel("Miss in variance [\\%]")
            axes[0].set_ylabel("Injections")
            axes[0].legend(frameon=False, fontsize=8)
            ps.save(fig, "nrf06_injections.pdf", write)
    # numbers
    ok = [i for i in range(len(quiet)) if i not in eleven]
    for key, w, sc, fmt in (("kappa", "Kappa", 1e3, ".2f"), ("ell", "Ell", 1, ".0f"), ("tau_o", "TauO", 1e3, ".2f"),
                            ("nu", "Nu", 1, ".1f"), ("s", "S", 1, ".1f"), ("j", "J", 1e3, ".2f")):
        v = np.array([th[i][key] * sc for i in ok])
        nums[f"nrf{w}Lo"], nums[f"nrf{w}Hi"] = f"{v.min():{fmt}}", f"{v.max():{fmt}}"
        d = np.array([abs(th[i][key] - proto[quiet[i]["bin"]]["parts"]["slow1"][key]) * sc for i in ok])
        nums[f"nrf{w}ChangeMax"] = f"{d.max():{fmt}}"
    nums["nrfKappaFaint"] = f"{1e3 * th[-1]['kappa']:.2f}"
    nums["nrfKappaEleven"] = f"{1e3 * th[eleven[0]]['kappa']:.1f}" if eleven else "--"
    for i, r in enumerate(quiet):
        nums[f"nrfG{NP_WORDS[i]}"] = f"{r['g_range'][0]}--{r['g_range'][1]}"
        for key, w, sc, fmt in (("kappa", "Kappa", 1e3, ".2f"), ("ell", "Ell", 1, ".0f"),
                                ("tau_o", "TauO", 1e3, ".2f"), ("nu", "Nu", 1, ".1f"), ("s", "S", 1, ".2f"),
                                ("j", "J", 1e3, ".2f")):
            e = er[i][key] * sc
            nums[f"nrf{w}{NP_WORDS[i]}"] = f"{th[i][key] * sc:{fmt}}"
            nums[f"nrf{w}Err{NP_WORDS[i]}"] = f"{e:{fmt}}" if e < 1e3 else "unbounded"
        nums[f"nrfStars{NP_WORDS[i]}"] = f"{r['stars_fitted']:,}".replace(",", "\\,")
        nums[f"nrfTwoSlowGain{NP_WORDS[i]}"] = f"{th[i]['nll'] - r['parts']['slow2']['nll']:.0f}"
    allv = {m: np.array([_var_u(r, m) for r in quiet]) for m, *_ in NP_MODELS}
    for m, w in (("reported", "Reported"), ("renormalised", "Renorm"), ("slow1", "Ours"), ("white", "White")):
        a = allv[m]
        nums[f"nrf{w}ShortLo"], nums[f"nrf{w}ShortHi"] = f"{np.nanmin(a[:, 0]):.2f}", f"{np.nanmax(a[:, 0]):.2f}"
        nums[f"nrf{w}LongLo"], nums[f"nrf{w}LongHi"] = f"{np.nanmin(a[:, -1]):.2f}", f"{np.nanmax(a[:, -1]):.2f}"
    a = allv["slow1"]
    bright = [i for i, r in enumerate(quiet) if r["g_range"][1] <= 11.6]
    faint = [i for i, r in enumerate(quiet) if r["g_range"][0] >= 11.6]
    nums["nrfOursShortBrightLo"], nums["nrfOursShortBrightHi"] = (f"{x:.2f}" for x in
                                                                  (np.nanmin(a[bright, 0]), np.nanmax(a[bright, 0])))
    nums["nrfOursShortFaintLo"], nums["nrfOursShortFaintHi"] = (f"{x:.2f}" for x in
                                                                (np.nanmin(a[faint, 0]), np.nanmax(a[faint, 0])))
    nums["nrfOursAllLo"], nums["nrfOursAllHi"] = f"{np.nanmin(a):.2f}", f"{np.nanmax(a):.2f}"
    for m, w in (("slow1", "Ours"), ("renormalised", "Renorm")):     # the spread over σ quartiles, 1.8–7 h pairs
        rat = [max(x["var_z"] for x in r["heldout"][m]["sigma_quartile"]["short"])
               / min(x["var_z"] for x in r["heldout"][m]["sigma_quartile"]["short"]) for r in quiet]
        nums[f"nrf{w}QRatioLo"], nums[f"nrf{w}QRatioHi"] = f"{min(rat):.1f}", f"{max(rat):.1f}"
    names = {"blue": "Blue", "mid": "Mid", "red": "Red"}
    for n, w in names.items():
        for gi, r in enumerate(colour[n]):
            for key, k, sc, fmt in (("kappa", "Kappa", 1e3, ".2f"), ("tau_o", "TauO", 1e3, ".2f"),
                                    ("nu", "Nu", 1, ".1f")):
                e = r["errors"]["slow1"][key] * sc
                nums[f"nrf{w}{k}{NP_WORDS[gi]}"] = f"{r['parts']['slow1'][key] * sc:{fmt}}"
                nums[f"nrf{w}{k}Err{NP_WORDS[gi]}"] = f"{e:{fmt}}"
            nums[f"nrf{w}Stars{NP_WORDS[gi]}"] = f"{r['stars_fitted']:,}".replace(",", "\\,")
            nums[f"nrf{w}VarLong{NP_WORDS[gi]}"] = f"{_var_u(r, 'slow1')[-1]:.2f}"
    nums["nrfGiantBins"] = str(len(giants))
    nums["nrfInjections"] = str(len(inject))
    if giants:
        g = np.array([r["forms"]["MW"]["heldout_ll"] - r["forms"]["M2"]["heldout_ll"] for r in giants])
        v = np.array([r["forms"]["MW"]["c1"]["lag"][0][0] for r in giants])
        q = np.array([[x[0] for x in r["forms"]["MW"]["c1"]["sigma_quartile"][0]] for r in giants])
        nums["nrfGiantMWWins"] = str(int(np.sum(g > 0)))
        nums["nrfGiantGainLo"], nums["nrfGiantGainHi"] = f"{g.min():.0f}", f"{g.max():.0f}"
        nums["nrfGiantVarLo"], nums["nrfGiantVarHi"] = f"{v.min():.2f}", f"{v.max():.2f}"
        nums["nrfGiantVarOut"] = str(int(np.sum(np.abs(v - 1) > 0.1)))
        nums["nrfGiantQLo"], nums["nrfGiantQHi"] = f"{q.min():.2f}", f"{q.max():.2f}"
        nums["nrfGiantQOut"] = str(int(np.sum(np.any(np.abs(q - 1) > 0.15, axis=1))))
        rep = np.array([r["error_models"]["reported"]["var_z"] for r in giants])
        ren = np.array([r["error_models"]["renormalised"]["var_z"] for r in giants])
        nums["nrfGiantReportedLo"], nums["nrfGiantReportedHi"] = f"{rep.min():.1f}", f"{rep.max():.1f}"
        nums["nrfGiantRenormLo"], nums["nrfGiantRenormHi"] = f"{ren.min():.2f}", f"{ren.max():.2f}"
    if inject:
        pulls = np.concatenate([(np.array(r["forms"]["MW"]["ln_v"]) - np.array(r["truth"]["ln_v"]))
                                / np.array(r["forms"]["MW"]["ln_v_err"]) for r in inject])
        diff = np.concatenate([np.array(r["forms"]["MW"]["ln_v"]) - np.array(r["truth"]["ln_v"]) for r in inject])
        nums["nrfInjectPullMean"], nums["nrfInjectPullWidth"] = f"{pulls.mean():.2f}", f"{pulls.std():.2f}"
        nums["nrfInjectMissMax"] = f"{100 * np.abs(diff).max():.0f}"
        nums["nrfInjectMissMedian"] = f"{100 * np.median(np.abs(diff)):.1f}"
        pq = np.array([(np.array(r["forms"]["MW"]["ln_v"]) - np.array(r["truth"]["ln_v"]))
                       / np.array(r["forms"]["MW"]["ln_v_err"]) for r in inject])
        dq = np.array([np.array(r["forms"][f]["ln_v"]) - np.array(r["truth"]["ln_v"]) for r in inject
                       for f in ("MW",)])
        d2 = np.array([np.array(r["forms"]["M2"]["ln_v"]) - np.array(r["truth"]["ln_v"]) for r in inject])
        for k, w in enumerate(("Ten", "Fifty", "Ninety")):
            nums[f"nrfInjectPull{w}"], nums[f"nrfInjectWidth{w}"] = f"{pq[:, k].mean():+.1f}", f"{pq[:, k].std():.1f}"
            nums[f"nrfInjectMiss{w}"] = f"{100 * np.median(dq[:, k]):+.1f}"
            nums[f"nrfInjectMtwoMiss{w}"] = f"{100 * np.median(d2[:, k]):+.1f}"
        nums["nrfInjectBelowFifty"] = str(int(np.sum(pq[:, 1] < 0)))
    if write:
        support.save_numbers(nums)
    return nums


CCD_PILOT = support.DATA / "runs" / "ccd-pilot-local"     # 12 quiet stars' per-CCD photometry, by DataLink (laptop)
CCD_PILOT_GROUPS = (("peak", 11.1, 11.5, 6, True), ("bright", 10.0, 10.5, 3, False), ("faint", 12.5, 13.0, 3, False))


def ccd_pilot_fetch(epochs=None, seed: int = 1):
    """The per-CCD pilot's stars and their DR4 photometry, at transit and CCD level (DR4 data model §11.1, §11.2;
    DataLink retrieval types EPOCH_PHOTOMETRY and EPOCH_PHOTOMETRY_CCD, one anonymous call each). The stars, from the
    campaign's quiet epochs (``dr4-campaign-v0/quiet/epochs.npz``, BP − RP < 1.3): at G 11.1–11.5 the six with the
    largest share of large-error epochs (σ over twice the star's median) among 3 000 drawn, and three drawn at random at
    G 10.0–10.5 and at 12.5–13.0 for comparison (``CCD_PILOT_GROUPS``). Writes ``stars.json`` and the two zips as served."""
    import os
    import shutil
    import tempfile
    import time

    from astroquery.gaia import Gaia
    CCD_PILOT.mkdir(parents=True, exist_ok=True)
    if not (CCD_PILOT / "stars.json").exists():
        d = np.load(epochs or support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz")
        G, sid, bp, sig, ok = d["G"], d["source_id"], d["bp_rp"], d["sigma"], d["mask"].astype(bool)
        rng = np.random.default_rng(seed)

        def large_share(k):
            x = sig[k][ok[k]]
            return float(np.mean(x > 2 * np.median(x))) if x.size > 30 else -1.0
        chosen = {}
        for name, lo, hi, n, top in CCD_PILOT_GROUPS:
            idx = np.flatnonzero((G > lo) & (G < hi) & (bp < 1.3))
            idx = rng.choice(idx, min(3000, idx.size), replace=False)
            f = np.array([large_share(k) for k in idx])
            idx, f = idx[f >= 0], f[f >= 0]
            pick = idx[np.argsort(f)[::-1][:n]] if top else rng.choice(idx, n, replace=False)
            chosen[name] = [dict(source_id=int(sid[k]), G=float(G[k]), bp_rp=float(bp[k]), large=large_share(k))
                            for k in pick]
        (CCD_PILOT / "stars.json").write_text(json.dumps(chosen, indent=1))
    ids = [x["source_id"] for v in json.loads((CCD_PILOT / "stars.json").read_text()).values() for x in v]
    for kind in ("EPOCH_PHOTOMETRY", "EPOCH_PHOTOMETRY_CCD"):
        dest = CCD_PILOT / f"{kind.lower()}.zip"
        for attempt in range(6):                       # the archive resets a connection now and then
            if dest.exists():
                break
            here, tmp = Path.cwd(), tempfile.mkdtemp()
            try:
                os.chdir(tmp)
                Gaia.load_data(ids=ids, retrieval_type=kind, data_release="Gaia DR4", data_structure="DATAMODEL_GAIA",
                               format="votable", valid_data=False, dump_to_file=True)
                shutil.move(next(Path(tmp).glob("datalink_output_*.zip")), dest)
            except ConnectionError:
                time.sleep(20 * (attempt + 1))
            finally:
                os.chdir(here)


def ccd_pilot_load() -> tuple[dict, dict]:
    """The pilot's transits, one row each, the CCD table joined to the transit table by ``transit_id``: ``af`` (n, 9)
    the AF1–AF9 fluxes and ``afe`` their errors, ``g``, ``ge`` the transit's G flux and error, ``t`` its time, ``fov``
    and ``row`` from ``transit_id``, ``sm_mag``, the flag arrays ``acq`` (transit_acq_flags), ``cacq`` (ccd_acq_flags,
    SM then AF1–9), ``cproc`` (ccd_proc_flags' first set, SM then AF1–9), ``pproc`` (phot_ccd_proc_flags, SM, AF1–9,
    BP, RP); ``group`` and ``large`` (σ/F over twice the star's median). Returns it and the stars."""
    import io
    import zipfile

    from astropy.io.votable import parse

    def table(name):
        z = zipfile.ZipFile(CCD_PILOT / name)
        return parse(io.BytesIO(z.read(z.namelist()[0]))).get_first_table().to_table()

    def cells(col, n, fill, dtype):
        out = np.full((len(col), n), fill, dtype)
        for i, x in enumerate(col):
            if x is np.ma.masked or x is None:
                continue
            a = np.ma.asarray(x)
            out[i, :min(n, a.size)] = np.ma.filled(a[:n].astype(dtype), fill)
        return out

    def plain(col):
        return np.ma.filled(np.ma.asarray(col).astype(float), np.nan)
    c, e = table("epoch_photometry_ccd.zip"), table("epoch_photometry.zip")
    at = {t: i for i, t in enumerate(np.asarray(e["transit_id"]))}
    j = np.array([at[t] for t in np.asarray(c["transit_id"])])
    tid = np.asarray(c["transit_id"])
    out = dict(source_id=np.asarray(c["source_id"]), transit_id=tid, sm_mag=plain(c["sm_mag"]),
               af=cells(c["af_flux"], 9, np.nan, float), afe=cells(c["af_flux_error"], 9, np.nan, float),
               acq=np.asarray(c["transit_acq_flags"]).astype(int), cacq=cells(c["ccd_acq_flags"], 10, 0, int) & 0xFF,
               cproc=cells(c["ccd_proc_flags"], 10, 0, int), pproc=cells(c["phot_ccd_proc_flags"], 12, 0, int),
               g=plain(e["g_flux"])[j], ge=plain(e["g_flux_error"])[j], t=plain(e["g_obs_time"])[j],
               fov=1 + ((tid >> 15) & 3), row=(tid >> 12) & 7)
    stars = json.loads((CCD_PILOT / "stars.json").read_text())
    group = {x["source_id"]: name for name, v in stars.items() for x in v}
    out["group"] = np.array([group[s] for s in out["source_id"]])
    out["large"] = np.zeros(len(tid), bool)
    out["rel"] = np.full(len(tid), np.nan)                    # the transit's flux over the star's median, minus 1
    for sid in group:
        m = (out["source_id"] == sid) & np.isfinite(out["g"])
        r = out["ge"][m] / out["g"][m]
        out["large"][np.flatnonzero(m)] = r > 2 * np.median(r)
        out["rel"][np.flatnonzero(m)] = out["g"][m] / np.median(out["g"][m]) - 1
    return out, stars


PCD_FLAGS = (("cproc", 8, "samples cut for saturation"), ("cacq", 2, "more than one gate"),
             ("cproc", 4, "fitted on part of the window"), ("pproc", 7, "rejected as an outlier"))


def ccd_pilot_figures(write: bool = True) -> dict:
    """The per-CCD pilot read (DR4 book, "Inside a transit: the per-CCD photometry"). pcd01: one G ≈ 11.2 star, its
    transits over the mission and, inside a run of large-error transits, its nine AF fluxes. pcd02: each CCD against its transit's G (their
    inverse-variance weighted mean, which G is exactly), in normal and large-error transits. pcd03: Gaia's transit error against the nine CCDs' scatter, and each transit's flux
    against its error. pcd04: the flags in large-error and normal transits. Numbers ``pcd``."""
    import matplotlib.pyplot as plt
    C, stars = ccd_pilot_load()
    peak = stars["peak"][0]["source_id"]
    n_ccd = np.sum(np.isfinite(C["af"]), 1)
    scatter = np.nanstd(C["af"], 1, ddof=1) / np.sqrt(n_ccd) / C["g"]          # the nine CCDs' scatter over √n, relative
    err = C["ge"] / C["g"]
    w = 1 / C["afe"] ** 2
    wmean = np.nansum(w * C["af"], 1) / np.nansum(np.where(np.isfinite(C["af"]), w, 0), 1)   # Gaia's G, exactly
    resid = 1e3 * (C["af"] / wmean[:, None] - 1)                              # each CCD against its transit's G [ppt]
    groups = (("peak", "$G$ 11.1--11.5", ps.COLOURS[3]), ("bright", "$G$ 10.0--10.5", ps.COLOURS[0]),
              ("faint", "$G$ 12.5--13.0", ps.COLOURS[1]))
    nums = {}
    with ps.style():
        # pcd01: one star over the mission and inside a run
        m = (C["source_id"] == peak) & np.isfinite(C["g"])
        o = np.flatnonzero(m)[np.argsort(C["t"][m])]
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
        ax = axes[0]
        for big, c, lab in ((False, ps.COLOURS[6], "normal transits"), (True, ps.COLOURS[3], "large-error transits")):
            k = o[C["large"][o] == big]
            ax.errorbar(ps.bjd(C["t"][k]), 1e3 * C["rel"][k], 1e3 * err[k], fmt="o", ms=3, color=c, lw=0.8, label=lab)
        ps.time_axis(ax)
        ax.set_ylabel("Transit flux [ppt]")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        run = o[(C["t"][o] > 2574.9) & (C["t"][o] < 2576.1)]
        ax = axes[1]
        for i, k in enumerate(run):
            x = 24 * (C["t"][k] - C["t"][run[0]])
            y = 1e3 * (C["af"][k] / np.median(C["g"][m]) - 1)
            ax.plot(np.full(9, x) + np.linspace(-0.25, 0.25, 9), y, "o", ms=3,
                    color=ps.COLOURS[3] if C["large"][k] else ps.COLOURS[6])
            ax.plot(x, 1e3 * C["rel"][k], "k_", ms=12, mew=2)
        ax.set_xlabel("Hours since the run's first transit")
        ax.set_ylabel("Flux on each CCD [ppt]")
        ps.save(fig, "pcd01_one_star.pdf", write)
        # pcd02: inside transits
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
        rng = np.random.default_rng(3)
        for ax, big, title in zip(axes, (False, True), ("Normal transits", "Large-error transits"), strict=True):
            k = np.flatnonzero((C["group"] == "peak") & (C["large"] == big) & (n_ccd >= 8))
            for i, kk in enumerate(rng.choice(k, 6, replace=False)):
                ax.plot(range(1, 10), resid[kk], "o-", ms=3, lw=1, color=ps.COLOURS[i % 5])
            ax.axhline(0, color="k", lw=0.8, ls=":")
            ax.set_xticks(range(1, 10), [f"AF{i}" for i in range(1, 10)], rotation=45, fontsize=8)
            ax.set_title(title)
        axes[0].set_ylabel("CCD flux against the transit's $G$ [ppt]")
        ps.save(fig, "pcd02_inside_transits.pdf", write)
        # pcd03: the error is the nine CCDs' scatter; large-error transits are faint
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.1))
        for g, lab, c in groups:
            k = (C["group"] == g) & (n_ccd >= 3) & np.isfinite(err)
            axes[0].loglog(1e3 * scatter[k], 1e3 * err[k], ".", ms=3, color=c, label=lab)
            axes[1].semilogx(1e3 * err[k], 1e3 * C["rel"][k], ".", ms=3, color=c)
        lim = [0.1, 100]
        axes[0].plot(lim, lim, "k:", lw=1)
        axes[0].set_xlabel("Nine CCDs' scatter$/\\sqrt{n}$ [ppt]")
        axes[0].set_ylabel("Gaia's transit error [ppt]")
        axes[0].legend(frameon=False, fontsize=8, markerscale=3)
        axes[1].axhline(0, color="k", lw=0.8, ls=":")
        axes[1].set_ylim(-120, 60)
        axes[1].set_xlabel("Gaia's transit error [ppt]")
        axes[1].set_ylabel("Transit flux [ppt]")
        ps.save(fig, "pcd03_error_and_bias.pdf", write)
        # pcd04: flags
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, (g, lab, c) in zip(axes, groups, strict=True):
            for b, big in enumerate((False, True)):
                k = (C["group"] == g) & (C["large"] == big) & np.isfinite(C["g"])
                share = [np.mean(np.any(((C[a][k][:, 1:10] >> bit) & 1) == 1, 1)) for a, bit, _ in PCD_FLAGS]
                ax.barh(np.arange(len(PCD_FLAGS)) + 0.2 * (1 - 2 * b), share, 0.4,
                        color=ps.COLOURS[3] if big else ps.COLOURS[6], label="large-error" if big else "normal")
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("Share of transits")
            ax.set_xlim(0, 1)
        axes[0].set_yticks(range(len(PCD_FLAGS)), [w for *_, w in PCD_FLAGS], fontsize=9)
        axes[0].invert_yaxis()
        axes[2].legend(frameon=False, fontsize=8, loc="lower right")
        ps.save(fig, "pcd04_flags.pdf", write)
    # numbers
    ok = np.isfinite(err) & (n_ccd >= 3)
    nums["pcdStars"] = str(len(set(C["source_id"])))
    nums["pcdTransits"] = str(int(np.sum(np.isfinite(C["g"]))))
    nums["pcdErrOverScatter"] = f"{np.median(err[ok] / scatter[ok]):.2f}"
    nums["pcdWeightedSame"] = f"{100 * np.mean(np.abs(C['g'][ok] / wmean[ok] - 1) < 1e-6):.0f}"   # G = weighted mean
    nums["pcdPlainSame"] = f"{100 * np.mean(np.abs(C['g'][ok] / np.nanmean(C['af'][ok], 1) - 1) < 1e-4):.0f}"
    for g, w in (("peak", "Peak"), ("bright", "Bright"), ("faint", "Faint")):
        for big, b in ((True, "Large"), (False, "Normal")):
            k = (C["group"] == g) & (C["large"] == big) & np.isfinite(C["g"])
            nums[f"pcd{w}{b}N"] = str(int(k.sum()))
            nums[f"pcd{w}{b}Bias"] = f"{1e3 * np.mean(C['rel'][k]):+.1f}"
            nums[f"pcd{w}{b}Sd"] = f"{1e3 * np.std(C['rel'][k]):.1f}"
            nums[f"pcd{w}{b}CcdRms"] = f"{np.nanmedian(np.sqrt(np.nanmean(resid[k] ** 2, 1))):.1f}"
            nums[f"pcd{w}{b}CcdErr"] = f"{1e3 * np.nanmedian(C['afe'][k] / C['af'][k]):.1f}"
            for a, bit, word in PCD_FLAGS:
                key = "".join(x.capitalize() for x in word.split()[:2])
                nums[f"pcd{w}{b}{key}"] = f"{100 * np.mean(np.any(((C[a][k][:, 1:10] >> bit) & 1) == 1, 1)):.0f}"
    astro = support.DATA / "runs" / "dr4-quiet-flags-v0" / "merge" / "AllSourceAstrometry.npz"
    if astro.exists():                                        # DR4's share of transits with two image peaks
        a = np.load(astro)
        at = {sid: i for i, sid in enumerate(a["source_id"])}
        mp = sorted((int(a["ipd_frac_multi_peak"][at[x["source_id"]]]) for x in stars["peak"]), reverse=True)
        nums["pcdMultiPeakA"], nums["pcdMultiPeakB"], nums["pcdMultiPeakC"] = (str(x) for x in mp[:3])
    k = np.flatnonzero(C["group"] == "peak")
    nums["pcdPeakLargeShare"] = f"{100 * np.mean(C['large'][k]):.0f}"
    if write:
        support.save_numbers(nums)
    return nums


TRANSIT_FLAGS = "dr4-transit-flags-v0"   # DR4's per-transit flags against the large-error epochs (2026-12-09)
TRANSIT_BATCHES = {"quiet": "dr4-mirror-quiet-v0/extract/quiet",        # the campaign's 309 820 quiet stars
                   "list": "dr4-mirror-v0/extract/list"}                 # the list, of which the pre-cut stars
PRECUT_IDS = "dr4-mirror-late-v0/ap-merge/precut.npz"                    # the campaign's 2.78 × 10⁶ pre-cut stars
TRANSIT_FLAG_BATCHES, TRANSIT_FLAG_PER_TASK = 256, 16                    # study 102's extract tasks; 16 tasks a stage


TFL_FLAGS = (("pproc_af_b7", "an AF CCD rejected as an outlier"), ("pproc_af_b6", "an AF CCD left out of the mean"),
             ("acq_b4", "the fainter window class"), ("n_obs_lt8", "fewer than 8 AF CCDs"))


def transit_flags_load(root=None) -> dict:
    """The two merges of ``dr4-transit-flags-v0`` (``quiet``, ``giants``), each ``flags.npz``'s arrays as a dict."""
    root = Path(root) if root else support.DATA / "runs" / TRANSIT_FLAGS
    return {s: dict(np.load(root / f"{s}-merge" / "flags.npz")) for s in ("quiet", "giants")}


def transit_flags_figures(write: bool = True, root=None) -> dict:
    """The transit flags read (DR4 book, "The transit flags over every star"; ``dr4-transit-flags-v0``). tfl01: the
    share of large-error transits by G, quiet stars and giants, and their mean flux deviation against normal transits'.
    tfl02: the runs, P(large | previous large) and P(large | previous normal), by G. tfl03: four flags' share of large
    and of normal transits by G (quiet stars). Numbers ``tfl``. Bins with fewer than 50 stars are left out."""
    import matplotlib.pyplot as plt
    D = transit_flags_load(root)
    q = D["quiet"]
    g = 0.5 * (q["g_edges"][1:] + q["g_edges"][:-1])
    names = list(q["features"])

    def ok(d):
        return d["stars"] >= 50

    def large_share(d):
        return d["transits"][:, 1] / np.maximum(d["transits"].sum(1), 1)

    def flag_share(d, f):
        if f == "n_obs_lt8":
            return d["n_obs"][:, :8, :].sum(1) / np.maximum(d["transits"], 1)
        return d["on"][:, names.index(f), :] / np.maximum(d["transits"], 1)

    who = (("quiet", "quiet stars", ps.COLOURS[0]), ("giants", "giants", ps.COLOURS[3]))
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0))
        for s, lab, c in who:
            d, m = D[s], ok(D[s])
            axes[0].plot(g[m], 100 * large_share(d)[m], "o-", ms=3, color=c, label=lab)
        axes[0].set_xlabel("$G$ [mag]")
        axes[0].set_ylabel("Large-error transits [\\%]")
        axes[0].legend(frameon=False)
        m = ok(q)
        for b, lab, c in ((1, "large-error", ps.COLOURS[3]), (0, "normal", ps.COLOURS[6])):
            axes[1].plot(g[m], 1e3 * q["delta_all"][m, b] / np.maximum(q["transits"][m, b], 1), "o-", ms=3, color=c,
                         label=lab)
        axes[1].axhline(0, color="k", lw=0.8, ls=":")
        axes[1].set_ylim(-5, 5)
        axes[1].set_xlabel("$G$ [mag]")
        axes[1].set_ylabel("Mean transit flux [ppt]")
        axes[1].set_title("Quiet stars", fontsize=10)
        axes[1].legend(frameon=False)
        ps.save(fig, "tfl01_large_share.pdf", write)

        fig, ax = plt.subplots(figsize=(0.6 * ps.WIDTH, 3.0))
        a = q["after"]
        for p_, lab, ls in ((1, "after a large-error transit", "-"), (0, "after a normal transit", "--")):
            ax.plot(g[m], 100 * a[m, p_, 1] / np.maximum(a[m, p_].sum(1), 1), ls, marker="o", ms=3,
                    color=ps.COLOURS[0], label=lab)
        ax.set_xlabel("$G$ [mag]")
        ax.set_ylabel("Chance of a large-error transit [\\%]")
        ax.set_title("Quiet stars, previous transit within 5 days", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ps.save(fig, "tfl02_runs.pdf", write)

        fig, axes = plt.subplots(2, 2, figsize=(ps.WIDTH, 4.8), sharex=True)
        for ax, (f, lab) in zip(axes.ravel(), TFL_FLAGS, strict=True):
            sh = flag_share(q, f)
            for b, l2, c in ((1, "large-error", ps.COLOURS[3]), (0, "normal", ps.COLOURS[6])):
                ax.plot(g[m], 100 * sh[m, b], "o-", ms=3, color=c, label=l2)
            ax.set_title(lab[0].upper() + lab[1:], fontsize=10)
            ax.set_ylim(0, 100)
        for ax in axes[1]:
            ax.set_xlabel("$G$ [mag]")
        for ax in axes[:, 0]:
            ax.set_ylabel("Share of transits [\\%]")
        axes[0, 0].legend(frameon=False)
        ps.save(fig, "tfl03_flags.pdf", write)

    nums = {}
    bands = (("Bright", 9.0, 11.0), ("Peak", 11.0, 11.5), ("Mid", 11.5, 12.0), ("Faint", 12.0, 13.0))
    for s, w in (("quiet", "Quiet"), ("giants", "Giants")):
        d = D[s]
        T = d["transits"]
        nums[f"tfl{w}Stars"] = f"{int(d['stars'].sum()):,}".replace(",", "\\,")
        nums[f"tfl{w}TransitsM"] = f"{T.sum() / 1e6:.0f}"
        nums[f"tfl{w}LargeShare"] = f"{100 * T[:, 1].sum() / T.sum():.1f}"
        for bw, lo, hi in bands:
            b = (q["g_edges"][:-1] >= lo - 1e-9) & (q["g_edges"][:-1] < hi - 1e-9)
            t = T[b].sum(0)
            a = d["after"][b].sum(0)
            nums[f"tfl{w}{bw}Large"] = f"{100 * t[1] / t.sum():.1f}"
            nums[f"tfl{w}{bw}DeltaLarge"] = f"{1e3 * d['delta_all'][b, 1].sum() / t[1]:+.1f}"
            nums[f"tfl{w}{bw}DeltaNormal"] = f"{1e3 * d['delta_all'][b, 0].sum() / t[0]:+.1f}"
            nums[f"tfl{w}{bw}RunLarge"] = f"{100 * a[1, 1] / a[1].sum():.0f}"
            nums[f"tfl{w}{bw}RunNormal"] = f"{100 * a[0, 1] / a[0].sum():.0f}"
            for f, _ in TFL_FLAGS:
                key = {"pproc_af_b7": "Outlier", "pproc_af_b6": "LeftOut", "acq_b4": "Window",
                       "n_obs_lt8": "FewCcd"}[f]
                on = (flag_share(d, f)[b] * T[b]).sum(0)
                nums[f"tfl{w}{bw}{key}L"] = f"{100 * on[1] / t[1]:.0f}"
                nums[f"tfl{w}{bw}{key}N"] = f"{100 * on[0] / t[0]:.0f}"
            if s == "quiet":                                  # the large share with the outlier-flagged transits cut
                o = (flag_share(d, "pproc_af_b7")[b] * T[b]).sum(0)
                nums[f"tfl{w}{bw}LargeCut"] = f"{100 * (t[1] - o[1]) / (t.sum() - o.sum()):.1f}"
    if write:
        support.save_numbers(nums)
    return nums


QUIET_EPOCHS = "runs/dr4-campaign-v0/quiet/epochs.npz"      # the campaign's quiet stars (under data/)
SLOW_LAGS = slow.LAG_EDGES                                          # pair lags [d] (observations.slow_excess)
SLOW_LONG = slow.LONG
SLOW_DPSI = slow.DPSI_EDGES


def slow_pairs(t, y, s, mask, group, n_groups, psi=None, seed: int = 0) -> dict:
    """``observations.slow_excess.pair_sums`` over these stars, each in a random star subset (``seed``)."""
    acc = slow.empty(n_groups, 1 if psi is None else len(slow.DPSI_EDGES) - 1)
    sub = np.random.default_rng(seed).integers(0, slow.SUBSETS, len(group))
    slow.pair_sums(acc, t, y, s, mask, group, sub, psi)
    return acc


SLOW_G_EDGES = np.array([11.5, 12.0, 12.25, 12.5, 12.75, 12.9, 13.0, 13.1, 13.25, 13.5])  # test 3: around G = 13
SLOW_COLOURS = np.array([0.6, 0.8, 1.0, 1.3, 1.8])                 # test 2: BP − RP bins
SLOW_G_CLASS = ((11.5, 12.75), (13.0, 13.5))                       # test 2: G either side of the window step
SLOW_PER_BIN = 5000                                                # stars drawn per group


def slow_term_inputs(root=None) -> dict:
    """The quiet stars for the slow-term tests: the campaign's epochs (``QUIET_EPOCHS``), unflagged (RUWE < 1.4, not a
    non-single star, ``ipd_frac_multi_peak`` ≤ 2, from ``dr4-quiet-flags-v0``), BP − RP < 1.8; with
    ``dr4-mirror-quiet-v0/merge/quiet_sources.npz`` (ra, dec, parallax), if fetched, matched by source_id."""
    data = Path(root) if root else support.DATA
    e = dict(np.load(data / QUIET_EPOCHS))
    a = np.load(data / "runs" / "dr4-quiet-flags-v0" / "merge" / "AllSourceAstrometry.npz")
    f = np.load(data / "runs" / "dr4-quiet-flags-v0" / "merge" / "AllSourceFlags.npz")
    ia = {x: i for i, x in enumerate(a["source_id"])}
    k = np.array([ia.get(x, -1) for x in e["source_id"]])
    clean = (k >= 0) & (e["bp_rp"] < 1.8)
    kk = np.where(k >= 0, k, 0)
    clean &= (a["ruwe"][kk] < 1.4) & (a["ipd_frac_multi_peak"][kk] <= 2) & (f["non_single_star"][kk] == 0)
    e["clean"] = clean
    src = data / "runs" / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz"
    if src.exists():
        q = np.load(src)
        iq = {x: i for i, x in enumerate(q["source_id"])}
        j = np.array([iq.get(x, -1) for x in e["source_id"]])
        for c in ("ra", "dec", "parallax", "parallax_error"):
            e[c] = np.where(j >= 0, np.asarray(q[c], float)[np.where(j >= 0, j, 0)], np.nan)
    return e


def slow_term_tests(write: bool = True, root=None, per_bin: int = SLOW_PER_BIN, seed: int = 0) -> dict:
    """Three tests of the slow term's origin, on the quiet stars' pairs (``slow_pairs``; the rise Δ = 2κ² from hours to
    years; DR4 book, "Where the slow term comes from"):

    1. **Geometry or time.** At the same lag, pairs whose scan angles ψ match (Δψ < 20°) against pairs at Δψ > 90°. A
       calibration error tied to the star's path through the focal plane is shared by matched pairs and cancels in
       their difference; a change of the star's own flux does not care about ψ. ψ from DR4's commanded scan law.
    2. **Dwarfs against subgiants.** At fixed G and BP − RP, the stars split by absolute magnitude M_G = G + 5 log₁₀(ϖ/100
       mas) into thirds (ϖ/σ_ϖ > 10): spots and activity belong to the dwarfs (the faintest third), the instrument does not
       know luminosity class.
    3. **The window step.** Δ in narrow G bins across G = 13, the 2D/1D window boundary (``SLOW_G_EDGES``): a step there
       is the instrument's; the stars' populations change smoothly with G.

    Tests 1 and 2 need ``quiet_sources.npz`` (``slow_term_inputs``) and are skipped without it. Figures stt01–stt03,
    numbers ``stt``."""
    e = slow_term_inputs(root)
    rng = np.random.default_rng(seed)
    G, c, ok = e["G"], e["bp_rp"], e["clean"]
    res = {}

    def draw(cells):
        grp = np.full(len(G), -1)
        for i, m in enumerate(cells):
            k = np.flatnonzero(m & ok)
            grp[rng.choice(k, min(per_bin, k.size), replace=False)] = i
        return grp

    def run(grp, n, psi=None):
        sel = np.flatnonzero(grp >= 0)
        acc = slow_pairs(e["t"][sel], e["y"][sel], e["sigma"][sel], e["mask"][sel], grp[sel], n,
                         None if psi is None else psi[sel])
        return slow.excess(acc)

    ge = SLOW_G_EDGES
    res["window"] = run(draw([(G >= ge[i]) & (G < ge[i + 1]) for i in range(len(ge) - 1)]), len(ge) - 1)
    if "parallax" in e:
        from gaia_asteroseismology.coordinates import radec_to_ecliptic_unit_vector
        from gaia_asteroseismology.observations.scan_law import ScanLaw
        law = ScanLaw.read(support.DATA / "runs" / "dr4-mirror-late-v0" / "scan-law" / "scan_law.npz")
        grp = draw([(G >= lo) & (G < hi) for lo, hi in SLOW_G_CLASS])
        sel = np.flatnonzero(grp >= 0)
        psi = np.full(e["t"].shape, np.nan)
        u = radec_to_ecliptic_unit_vector(e["ra"][sel], e["dec"][sel])
        tt, mm = e["t"][sel], e["mask"][sel]
        good = mm & law.covers(np.where(mm, tt, law.time[0][0]), np.ones(tt.shape, int))
        rows, cols = np.nonzero(good)
        psi_sel = np.full(tt.shape, np.nan)
        psi_sel[rows, cols] = law.scan_angles(tt[rows, cols], np.ones(rows.size, int), u[rows])
        psi[sel] = psi_sel
        res["geometry"] = run(grp, len(SLOW_G_CLASS), psi)
        mg = G + 5 * np.log10(np.clip(e["parallax"], 1e-3, None) / 100)
        sure = e["parallax"] / e["parallax_error"] > 10
        cells, names = [], []
        for gi, (lo, hi) in enumerate(SLOW_G_CLASS):
            for ci in range(len(SLOW_COLOURS) - 1):
                cell = (G >= lo) & (G < hi) & (c >= SLOW_COLOURS[ci]) & (c < SLOW_COLOURS[ci + 1]) & sure & ok
                if cell.sum() < 300:
                    continue
                q1, q2 = np.quantile(mg[cell], [1 / 3, 2 / 3])
                cells += [cell & (mg < q1), cell & (mg > q2)]
                names += [(gi, ci, "subgiant"), (gi, ci, "dwarf")]
        res["class"] = run(draw(cells), len(cells))
        res["class_cells"] = names
        res["class_mg"] = [float(np.median(mg[m & ok])) for m in cells]
    return res


def slow_term_figures(write: bool = True, res: dict | None = None) -> dict:
    """The slow-term tests read (``slow_term_tests``; DR4 book, "Where the slow term comes from"). stt01: the excess
    beyond the reported errors against lag, for G bins either side of 13; stt02: the rise κ = √(Δ/2) by narrow G bin
    across the window step. With ``quiet_sources.npz``, stt03: test 1 (Δψ) and stt04: test 2 (dwarfs, subgiants).
    Numbers ``stt``."""
    import matplotlib.pyplot as plt
    res = res or slow_term_tests(write=False)
    w, ge = res["window"], SLOW_G_EDGES
    lag = np.sqrt(SLOW_LAGS[1:] * SLOW_LAGS[:-1])
    nums = {}
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.62 * ps.WIDTH, 3.2))
        for i, c in ((1, ps.COLOURS[0]), (3, ps.COLOURS[1]), (6, ps.COLOURS[3]), (8, ps.COLOURS[2])):
            ax.errorbar(lag, w["e"][i, 0], w["e_err"][i, 0], fmt="o-", ms=3, color=c,
                        label=f"$G$ {ge[i]:.2f}--{ge[i + 1]:.2f}")
        ax.set_xscale("log")
        ax.set_xlabel("Time between the two epochs [d]")
        ax.set_ylabel("Excess beyond the errors [ppt$^2$]")
        ax.legend(frameon=False, fontsize=8)
        ps.save(fig, "stt01_excess_by_lag.pdf", write)
        fig, ax = plt.subplots(figsize=(0.62 * ps.WIDTH, 3.0))
        gm = 0.5 * (ge[1:] + ge[:-1])
        kap = np.sqrt(np.clip(w["rise"][:, 0], 0, None) / 2)
        kerr = w["rise_err"][:, 0] / (4 * np.maximum(kap, 1e-3))
        ax.errorbar(gm, kap, kerr, xerr=0.5 * np.diff(ge), fmt="o", ms=4, color=ps.COLOURS[0])
        ax.axvline(13.0, color="k", lw=0.8, ls=":")
        ax.text(13.02, 0.5, "2D | 1D windows", fontsize=8, rotation=90, va="bottom")
        ax.set_xlabel("$G$ [mag]")
        ax.set_ylabel("Slow term $\\kappa$ [ppt]")
        ax.set_ylim(0.4, 1.0)
        ps.save(fig, "stt02_window_step.pdf", write)
        if "geometry" in res:
            gmt = res["geometry"]
            fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
            labs = ("$\\Delta\\psi<20^\\circ$", "$20$--$90^\\circ$", "$>90^\\circ$")
            for ax, (gi, (lo, hi)) in zip(axes, enumerate(SLOW_G_CLASS), strict=True):
                for pb, (lab, c) in enumerate(zip(labs, (ps.COLOURS[0], ps.COLOURS[6], ps.COLOURS[3]), strict=True)):
                    k = gmt["pairs"][gi, pb] >= 20000                 # lag bins with enough pairs
                    ax.errorbar(lag[k], gmt["e"][gi, pb][k], gmt["e_err"][gi, pb][k], fmt="o-", ms=3, color=c,
                                label=lab)
                ax.set_xscale("log")
                ax.set_title(f"$G$ {lo}--{hi}", fontsize=10)
                ax.set_xlabel("Time between the two epochs [d]")
            axes[0].set_ylabel("Excess beyond the errors [ppt$^2$]")
            axes[0].legend(frameon=False, fontsize=8, title="scan angles differ by", title_fontsize=8)
            ps.save(fig, "stt03_scan_angle.pdf", write)
        if "class" in res:
            cl, names = res["class"], res["class_cells"]
            fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
            cm = 0.5 * (SLOW_COLOURS[1:] + SLOW_COLOURS[:-1])
            for gi, ax in enumerate(axes):
                for kind, c, off in (("dwarf", ps.COLOURS[3], 0.015), ("subgiant", ps.COLOURS[0], -0.015)):
                    idx = [k for k, (g, _, t) in enumerate(names) if g == gi and t == kind]
                    ci = [names[k][1] for k in idx]
                    kp = np.sqrt(np.clip(cl["rise"][idx, 0], 0, None) / 2)
                    ke = cl["rise_err"][idx, 0] / (4 * np.maximum(kp, 1e-3))
                    ax.errorbar(cm[ci] + off, kp, ke, fmt="o", ms=4, color=c, label=kind + "s")
                lo, hi = SLOW_G_CLASS[gi]
                ax.set_title(f"$G$ {lo}--{hi}", fontsize=10)
                ax.set_xlabel("$BP-RP$ [mag]")
            axes[0].set_ylabel("Slow term $\\kappa$ [ppt]")
            axes[0].legend(frameon=False)
            ps.save(fig, "stt04_dwarfs_subgiants.pdf", write)
            fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
            gm = 0.5 * (ge[1:] + ge[:-1])
            axes[0].plot(gm, [slow.half_lag(w["e"][i, 0]) for i in range(len(gm))], "o-", ms=4, color=ps.COLOURS[0])
            axes[0].axvline(13.0, color="k", lw=0.8, ls=":")
            axes[0].set_xlabel("$G$ [mag]")
            axes[0].set_ylabel("Half-rise lag [d]")
            axes[0].set_title("All quiet stars", fontsize=10)
            for gi, mk in enumerate(("o", "s")):
                lo, hi = SLOW_G_CLASS[gi]
                for kind, c in (("dwarf", ps.COLOURS[3]), ("subgiant", ps.COLOURS[0])):
                    idx = [k for k, (g, _, t) in enumerate(names) if g == gi and t == kind]
                    axes[1].plot(cm[[names[k][1] for k in idx]], [slow.half_lag(cl["e"][k, 0]) for k in idx],
                                 mk + ("-" if gi == 0 else "--"), ms=4, color=c, label=f"{kind}s, $G$ {lo}--{hi}")
            axes[1].set_xlabel("$BP-RP$ [mag]")
            axes[1].legend(frameon=False, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.25))
            axes[0].set_yscale("log")
            ps.save(fig, "stt05_memory.pdf", write)
    letters = "ABCDEFGHI"
    for i in range(len(ge) - 1):
        nums[f"sttG{letters[i]}"] = f"{ge[i]:.2f}--{ge[i + 1]:.2f}"
        nums[f"sttKappa{letters[i]}"] = f"{np.sqrt(max(w['rise'][i, 0], 0) / 2):.2f}"
        nums[f"sttRise{letters[i]}"] = f"{w['rise'][i, 0]:.2f}"
        nums[f"sttRiseErr{letters[i]}"] = f"{w['rise_err'][i, 0]:.2f}"
    for i, name in ((1, "Bright"), (8, "Faint")):
        for j, lab in enumerate(("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")):
            nums[f"sttE{name}{lab}"] = f"{w['e'][i, 0, j]:.2f}"
    nums["sttStarsPerBin"] = str(SLOW_PER_BIN)
    nums["sttPairsM"] = f"{w['pairs'].sum() / 1e6:.0f}"
    if "geometry" in res:
        g = res["geometry"]
        for gi, nm in enumerate(("Bright", "Faint")):
            for pb, pn in enumerate(("Match", "Mid", "Opposite")):
                nums[f"sttGeo{nm}{pn}"] = f"{g['rise'][gi, pb]:.2f}"
                nums[f"sttGeo{nm}{pn}Err"] = f"{g['rise_err'][gi, pb]:.2f}"
            d = g["e"][gi, 0] - g["e"][gi, 2]
            de = np.hypot(g["e_err"][gi, 0], g["e_err"][gi, 2])
            for j, lab in ((6, "Hundred"), (7, "Year"), (8, "Years"), (9, "Long")):
                nums[f"sttGeo{nm}Diff{lab}"] = f"{d[j]:+.2f}"
                nums[f"sttGeo{nm}Diff{lab}Err"] = f"{de[j]:.2f}"
    if "class" in res:
        cl, names = res["class"], res["class_cells"]
        for k, (gi, ci, kind) in enumerate(names):
            key = f"sttClass{'BF'[gi]}{'ABCD'[ci]}{kind.capitalize()}"
            nums[key] = f"{np.sqrt(max(cl['rise'][k, 0], 0) / 2):.2f}"
            nums[key + "Mg"] = f"{res['class_mg'][k]:.1f}"
            nums[key + "Half"] = f"{slow.half_lag(cl['e'][k, 0]):.0f}"
        for i in range(len(ge) - 1):
            nums[f"sttHalf{letters[i]}"] = f"{slow.half_lag(w['e'][i, 0]):.0f}"
    if write:
        support.save_numbers(nums)
    return nums


SLOW_EXCESS = "dr4-slow-excess-v0"     # the slow term in the pre-cut giants by luminosity (2026-12-09)
SCAN_LAW = "dr4-mirror-late-v0/scan-law/scan_law.npz"
SLOW_EXCESS_V1 = "dr4-slow-excess-v1"  # the same with the jackknife subsets fixed (``subsets``): its errors
SLOW_EXCESS_TASKS = 32                  # 32 tasks of 8 list batches
SLOW_EXCESS_MEM, SLOW_EXCESS_TIME = "4G", "00:45:00"     # laptop: a list batch in 12 s, 1.6 GB peak


def slow_excess_run(local: bool = False, name: str = SLOW_EXCESS):
    """The slow term measured in the pre-cut giants (``SLOW_EXCESS``; ``STUDY124_RUN=slow-excess``; Alexandre,
    2026-12-09: "Can we measure the slow term from the giants", then "Yes, build it"; ``tasks.slow_excess``; DR4 book,
    "Where the slow term comes from"). The luminous T1 giants' own signal swamps the slow term, but a red-clump or
    lower-RGB giant varies over hours by tens of ppm: past a few days it is quiet, at the giants' colours (BP − RP
    1–2 and beyond, where the evolved quiet stars give fewer than 350 stars per bin) and in the giants' class. The
    excess beyond the reported errors by lag, over every pre-cut star of the list's raw batches, by G (14 bins, none
    straddling 13), BP − RP (9 bins) and FLAME's luminosity (8 bins and one for no FLAME), with the scan-angle
    difference kept (ψ from DR4's commanded scan law):

    ==============  ===================  ==================================================================
    stage           task                 what it does
    ==============  ===================  ==================================================================
    giants          slow-excess          the list's 256 raw batches, the pre-cut stars only, 32 tasks of 8
    giants-merge    slow-excess-merge    the sums added; the excess, rise and jackknife errors by cell
    ==============  ===================  ==================================================================

    2 genx jobs, 33 tasks of 1 core. Measured on the laptop: a list-sized batch (1.1 × 10⁶ transits, 8 000 stars,
    8.6 × 10⁷ pairs) in 12 s at 1.6 GB peak; a task's 8 batches ~2 min of work plus reading 8 × ~0.5 GB from ceph. 4 GB
    and 45 min a task, worst 24 core-hours; expected minutes. Writes 32 sums files (~13 MB each) and the merge's two
    (~30 MB): ~0.45 GB on ceph, 36 files.

    Reading: by luminosity, where the stars' own signal takes over (the excess at 1–10 d above the white level); below
    it, κ by G and colour from the giants themselves, against the evolved quiet stars'; the step at G = 13; the part
    tied to the scan angle."""
    from gaia_asteroseismology.tasks import Run, Stage
    n = 1 if local else SLOW_EXCESS_TASKS
    per = -(-TRANSIT_FLAG_BATCHES // n) if not local else 1
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": SLOW_EXCESS_MEM,
                            "time": SLOW_EXCESS_TIME, "environment": CPU_ENV}
    small = {} if local else {**res, "mem": "4G", "time": "00:15:00"}
    cfg = {"batches": TRANSIT_BATCHES["list"], "n_batches": 1 if local else TRANSIT_FLAG_BATCHES, "per_task": per,
           "sources": PRECUT_IDS, "scan_law": SCAN_LAW}
    return Run(name, (
        Stage("giants", "slow-excess", cfg, count=n, resources=res),
        Stage("giants-merge", "slow-excess-merge", {"from_stage": "giants", "from_count": n}, resources=small,
              depends_on=("giants",)),
    ), description="Study 124: the slow term in the pre-cut giants, by G, colour and luminosity")


NOISE_REFIT_V3 = "dr4-noise-refit-v2"     # the refit v3: a weeks term and a drift, the G ≈ 11 term (2026-12-09)
V3_G = "9.5,10.8,11.0,11.25,11.6,12.0,12.5,12.9,13.0,13.25,13.5"   # no bin straddles 13 or the G ≈ 11 feature
V3_COLOUR_G = "11.6,12.9,13.5"            # the colour check's G bins: clean of the feature and of the step
V3_REPLICAS = 2                           # injections per G bin
V3_QUIET_MEM, V3_QUIET_TIME = "4G", "02:00:00"     # laptop: G 13.25–13.5, 4 000 stars, 9.8 × 10⁵ pairs: 195 s for the
                                                   # three fits, 21 s a bootstrap draw, 2.4 GB peak (two bins)
V3_INJECT_TIME = "01:00:00"
V3_PAIRS_MEM, V3_PAIRS_TIME = "4G", "00:45:00"     # a list-sized batch in < 1 s of work, 0.8 GB; reading dominates
V3_GIANTS_MEM, V3_GIANTS_TIME = "6G", "02:00:00"   # 32 pair files (~30 MB each), two fits and 8 draws


NOISE_REFIT_FOV = "dr4-noise-refit-fov-v0"   # the quiet refit v3 on DR4's known fields of view (2026-12-09)
CUT_G = "10.8,11.0,11.25,11.6,12.0,12.5"     # the large-error cut's bins: the G ≈ 11 feature and a control
FOV_EXCESS_TIME = "00:30:00"                 # the quiet excess: 6 s a bin on the laptop
NOISE_REFIT_PERIODS = "dr4-noise-refit-periods-v0"   # the quiet refit v3 per period of the mission (2026-12-09)
MISSION_PERIODS = (("p1", "0,1979"),        # to the 2nd decontamination (2015-06-03), the 1st's settling dropped
                   ("p2", "1979,2425"),     # 2nd to 3rd (2016-08-22)
                   ("p3", "2425,4000"))     # after the 3rd [TCB days since 2010.0]
PERIOD_SETTLE, PERIOD_MIN_EPOCHS = 3.0, 8   # days dropped after each decontamination; a star's epochs in a period


def noise_refit_periods_run(local: bool = False):
    """The quiet refit v3 per period of the mission (``NOISE_REFIT_PERIODS``; ``STUDY124_RUN=noise-refit-periods``;
    Alexandre, 2026-12-09: "Plan a refit with the noise terms split at the decontaminations?", "Yes, plan it"; note
    ``notes/dr4_book/instrument_events``). Each star's noise is several times larger before the decontamination of
    2016-08-22 than after it (evt02), and pairs years apart must reach into the noisy first years: a variance falling with
    mission time looks like a drift. Here every quiet stage is fitted on one period's epochs alone (``t_range``,
    ``tasks.noise_v3.period_mask``), the 3 days after each decontamination dropped, on the known-field run's quiet
    epochs (``NOISE_REFIT_FOV``: submit after its ``quiet-epochs`` has finished).

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    quiet-p1/p2/p3  noise-v3-quiet          ``noise_refit_v3_run``'s 10 G bins on the epochs of one period:
                                            to 2015-06-03 (median 9 epochs a star), to 2016-08-22 (21), after
                                            (55); stars with at least 8
    excess-p1/p2/p3 noise-v3-quiet-excess   the same stars and periods through the giants' excess estimator
    inject-p1       noise-v3-quiet          injections at the first period's times and errors: can a span of
                                            ten months measure the weeks term and the drift?
    ==============  ======================  =================================================================

    7 genx jobs, 70 tasks of 1 core (4 GB): quiet 30 (2 h), excess 30 (30 min), injections 10 (1 h). Worst 85
    core-hours, expected ~15 (the periods hold fewer pairs than the whole mission); about 1 h of wall time. On ceph ~70
    small JSON, no new epochs file. **Read** (fixed before the data): per G bin, s, j, κ_W, ℓ_W and the drift in each
    period with their bootstrap errors, and held-out var u within each period; the drift of p3 alone against the whole
    mission's (``dr4-noise-refit-fov-v0``) and against the excess estimator's p3 drift: if the two estimators agree
    within a period, the mission's drift and their disagreement came from the noise changing with time; κ_W and the
    white excess against period (p1 > p2 > p3, as evt02); the injections recover p1's terms within their errors."""
    from gaia_asteroseismology.tasks import Run, Stage
    fov = noise_refit_fov_run(local)
    main = next(s for s in fov.stages if s.name == "quiet")
    inject = next(s for s in fov.stages if s.name == "quiet-inject")
    excess = next(s for s in fov.stages if s.name == "quiet-excess")
    period = {"settle": PERIOD_SETTLE, "min_epochs": PERIOD_MIN_EPOCHS}
    stages = []
    for tag, rng in MISSION_PERIODS:
        stages.append(Stage(f"quiet-{tag}", main.task, {**main.config, **period, "t_range": rng}, main.count,
                            main.resources))
    for tag, rng in MISSION_PERIODS:
        stages.append(Stage(f"excess-{tag}", excess.task, {**excess.config, **period, "t_range": rng}, excess.count,
                            excess.resources))
    rng = dict(MISSION_PERIODS)["p1"]
    stages.append(Stage("inject-p1", inject.task, {**inject.config, **period, "t_range": rng, "replicas": 1},
                        1 if local else main.count, inject.resources))
    return Run(NOISE_REFIT_PERIODS, tuple(stages),
               description="Study 124: the quiet noise refit v3 per period of the mission, split at the "
                           "decontaminations, with the excess estimator and injections")
NOISE_REFIT_V4 = "dr4-noise-refit-v4-v0"     # the quiet refit v4: early levels and a long-memory term (2026-12-09)
V4_CUT = "1979,4000"                         # the cut stages' epochs: from the 2nd decontamination (2015-06-03) on
V4_QUIET_TIME = "01:00:00"   # laptop (campaign epochs): G 13.25–13.5, 4 000 stars, 9.8 × 10⁵ pairs, v4 and v3 in 169 s,
                             # a bootstrap draw ~21 s: ~6 min with 8 draws; G 11.0–11.25 with v4r 125 s


def noise_refit_v4_run(local: bool = False):
    """The quiet refit v4 (``NOISE_REFIT_V4``; ``STUDY124_RUN=noise-refit-v4``; Alexandre, 2026-12-09: "let's go to
    the plan", the plan approved; DR4 book, "The drift lives in the early epochs"). The drift was the early epochs (an
    excess of 3.9–5.9 ppt² before 2014-09 against 0.9–1.7 after) and a term that levels off near 1000 d after 2015-06.
    v4 (``noise_parts.fit_v4``) replaces the drift 2Dτ by a long-memory term 2κ_L²(1 − e^{−τ/ℓ_L}) and gives each epoch
    before 2015-06-03 a white level of its period's own, E₁ before 2014-09-23 and E₂ to 2015-06-03. On the known-field
    run's quiet epochs (``NOISE_REFIT_FOV``), the same 10 G bins (``V3_G``) and evolved stars, half fitted, half held out:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    quiet-v4        noise-v3-quiet          every epoch; v4 (with κ_r at G 10.8–11.6) and v3 beside it on the
                                            same pairs; held-out u by lag and by period (early pairs, late)
    quiet-v4-cut    noise-v3-quiet          epochs from 2015-06-03 (3 settling days dropped), v4 without E:
                                            does the same κ_L, ℓ_L come out without the early epochs?
    inject-v4       noise-v3-quiet          draws under ``INJECT_TRUTH_V4`` at the stars' own times and errors:
                                            can the fit tell E₁, E₂ from κ_L, ℓ_L?
    excess-cut      noise-v3-quiet-excess   the giants' excess estimator on the cut epochs: the giants' slow
                                            term without the early epochs
    ==============  ======================  =================================================================

    4 genx jobs, 40 tasks of 1 core (4 GB): quiet-v4 and quiet-v4-cut 10 each (1 h; laptop ~6 min for the heaviest
    bin, ``V4_QUIET_TIME``), injections 10 (1 h), excess 10 (30 min). Worst 35 core-hours, expected ~4; all at once,
    under 30 min of wall time. On ceph ~40 small JSON, no new epochs file.
    **Read** (fixed before the data), per G bin: (1) held-out var u within 1 ± 0.1 in every lag bin, past 1000 d too,
    and within 1 ± 0.15 for the pairs with an early epoch, where v3 fails both; (2) κ_L and ℓ_L of quiet-v4 and
    quiet-v4-cut within two bootstrap errors (the early levels took the early excess and nothing else); (3) E₁ > E₂ > 0,
    near eep01's levels (E₁ ≈ 2 ppt); (4) the injections recover every term within its errors; (5) read, without a
    bar: excess-cut's long-lag curve against κ_L, ℓ_L, and whether the two estimators still disagree."""
    from gaia_asteroseismology.tasks import Run, Stage
    fov = noise_refit_fov_run(local)
    main = next(s for s in fov.stages if s.name == "quiet")
    inject = next(s for s in fov.stages if s.name == "quiet-inject")
    excess = next(s for s in fov.stages if s.name == "quiet-excess")
    v4 = {"model": "v4"}
    cut = {"t_range": V4_CUT, "settle": PERIOD_SETTLE, "min_epochs": PERIOD_MIN_EPOCHS}
    res = main.resources if local else {**main.resources, "time": V4_QUIET_TIME}
    stages = (Stage("quiet-v4", main.task, {**main.config, **v4}, main.count, res),
              Stage("quiet-v4-cut", main.task, {**main.config, **v4, **cut, "no_early": True}, main.count, res),
              Stage("inject-v4", inject.task, {**inject.config, **v4, "replicas": 1}, 1 if local else main.count,
                    inject.resources),
              Stage("excess-cut", excess.task, {**excess.config, **cut}, excess.count, excess.resources))
    return Run(NOISE_REFIT_V4, stages,
               description="Study 124: the quiet noise refit v4: early-mission levels and a long-memory term in "
                           "place of the drift, with a cut at 2015-06, injections and the excess estimator")


NOISE_REFIT_V5 = "dr4-noise-refit-v5-v0"
V5_QUIET_TIME, V5_INJECT_TIME = "05:00:00", "03:00:00"   # v4 on rusty: fits 6–39 min, a v4r bootstrap draw over 20 min
                                                         # (G 11.25–12 ended its hour with no draw)


def noise_refit_v5_run(local: bool = False):
    """The quiet refit v5 (``NOISE_REFIT_V5``; ``STUDY124_RUN=noise-refit-v5``; Alexandre, 2026-12-09: "Drift +
    correlated early"; DR4 book, "The refit v4"). v4 failed its checks: its long-memory term ran to the 5000 d bound
    (after 2015-06 the slow term is the drift), and its white early levels gave the held-out early pairs the wrong shape
    (var u 0.75–0.85 at 0.2–1 d, 1.10–1.19 at 30–300 d). v5 (``noise_parts.fit_v5``) keeps v3's drift and gives the
    epochs before 2015-06-03 a correlated term of their own, a_{p(t)} x(t), x of correlation e^{−|τ|/ℓ_E}, with
    a = κ_E1 before 2014-09-23 and κ_E2 to 2015-06-03. On the known-field run's quiet epochs, the same 10 G bins and
    evolved stars, half fitted, half held out:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    quiet-v5        noise-v3-quiet          every epoch; v5 (with κ_r at G 10.8–11.6) and v3 beside it on the
                                            same pairs; held-out u by lag and by period (early pairs, late)
    inject-v5       noise-v3-quiet          draws under ``INJECT_TRUTH_V5`` at the stars' own times and errors:
                                            can the fit tell κ_E1, κ_E2, ℓ_E from the drift and the weeks term?
    ==============  ======================  =================================================================

    The cut (epochs from 2015-06) needs no new stage: ``dr4-noise-refit-v4-v0``'s quiet-v4-cut fitted v3 on it.
    2 genx jobs, 20 tasks of 1 core (4 GB): quiet-v5 10 (5 h, ``V5_QUIET_TIME``: three fits and 8 bootstrap draws),
    inject-v5 10 (3 h). Worst 80 core-hours, expected ~30; all at once, ~2–4 h of wall time. On ceph ~20 small JSON.
    **Read** (fixed before the data), per G bin: (1) held-out var u for the pairs with an early epoch within 1 ± 0.15
    in every lag bin (v4: 0.75–1.27), and the other lag bins as v3 (v5 changes nothing for later pairs); (2) v5's drift
    within two bootstrap errors of v3's on the cut epochs (quiet-v4-cut's v3: the early term took the early excess and
    nothing else); (3) κ_E1 ≥ κ_E2 > 0, and ℓ_E inside its bounds; (4) the injections recover every term within ~10 %;
    (5) read, without a bar: v5 against v3 in −ln L on the same pairs."""
    from gaia_asteroseismology.tasks import Run, Stage
    fov = noise_refit_fov_run(local)
    main = next(s for s in fov.stages if s.name == "quiet")
    inject = next(s for s in fov.stages if s.name == "quiet-inject")
    v5 = {"model": "v5"}
    res = main.resources if local else {**main.resources, "time": V5_QUIET_TIME}
    res_i = inject.resources if local else {**inject.resources, "time": V5_INJECT_TIME}
    stages = (Stage("quiet-v5", main.task, {**main.config, **v5}, main.count, res),
              Stage("inject-v5", inject.task, {**inject.config, **v5, "replicas": 1}, 1 if local else main.count,
                    res_i))
    return Run(NOISE_REFIT_V5, stages,
               description="Study 124: the quiet noise refit v5: v3's drift and a correlated term for the epochs "
                           "before 2015-06, with injections")


NOISE_V5_CALIBRATE = "dr4-noise-v5-calibrate-v0"
V5_CAL_TIME = "01:00:00"     # laptop 0.02–0.03 s a star (dense, ≤ 366 epochs); ×12 on rusty and 4 000 stars: ~20 min


def noise_v5_calibrate_run(local: bool = False):
    """v5 as each star's own likelihood (``NOISE_V5_CALIBRATE``; ``STUDY124_RUN=noise-v5-calibrate``; PLAN T1.31 (0)
    (ii); Alexandre, 2026-12-09: "Yes, start (0)", after "my main worry is that we're building a noise model which we
    can't evaluate as a likelihood"). The pair fit's Student-t estimated v5's terms; the per-star likelihood is a
    Gaussian of covariance λ C_noise + XΛXᵀ (``star_inference.instrument_kernel``), λ a per-star scale. On each G bin's
    held-out half (the stars ``dr4-noise-refit-v5-v0`` judged its pairs on), under that bin's fitted v5:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    calibrate       noise-v5-calibrate      per star: log L at λ = 1 and over λ's Inv-Gamma(ν/2, ν/2) prior,
                                            q = yᵀS⁻¹y/(n − 1), λ̂, and its pairs' z by lag at λ = 1 and λ̂
    ==============  ======================  =================================================================

    1 genx job, 10 tasks of 1 core, 4 GB, 1 h (``V5_CAL_TIME``). Worst 10 core-hours, expected ~3; all at once,
    ~30 min. On ceph 10 JSON files (~1 MB each, the per-star values).
    **Read** (fixed before the data), per G bin: (1) the scale mixture beats λ = 1 in held-out log L; (2) q's quantiles
    match the mixture's prediction (λ χ²/(n − 1)) within 20 %, where λ = 1's (χ²/(n − 1)) are far too narrow: the pair
    fit's tails are stars' own noise levels; (3) var z by lag within 1 ± 0.1 at each star's λ̂, every lag bin outside
    the saturation feature (G 10.8–12, 0.3–3 d): v5's covariance has the right shape within a star. Go: (1)–(3) in
    every bin, then v5 with the scale mixture is the per-star likelihood's noise. Else: refit the terms by the per-star
    likelihood (PLAN T1.31 (0) (ii), the third version)."""
    from gaia_asteroseismology.tasks import Run, Stage
    fov = noise_refit_fov_run(local)
    main = next(s for s in fov.stages if s.name == "quiet")
    keys = ("epochs", "flags", "sources", "instrument", "g_edges", "max_colour", "min_colour", "evolved_margin",
            "hold_out_sky", "max_stars", "per_bin", "seed", "windows")
    cfg = {k: main.config[k] for k in keys if k in main.config}
    cfg["theta_run"] = f"{NOISE_REFIT_V5}/quiet-v5"
    res = main.resources if local else {**main.resources, "time": V5_CAL_TIME}
    return Run(NOISE_V5_CALIBRATE, (Stage("calibrate", "noise-v5-calibrate", cfg, main.count, res),),
               description="Study 124: v5 as each held-out quiet star's own Gaussian likelihood, with a per-star "
                           "scale")


NOISE_V5_STAR = "dr4-noise-v5-star-v0"
V5_STAR_TIME = "00:45:00"    # laptop: 87 s to fit 4 000 simulated stars (39 passes of 2 s) and 2 s to judge 4 000;
#                              real data start further off (~200 passes): ~10 min; rusty ran the calibration at laptop speed
V5_STAR_MEM = "6G"           # laptop peak 2.7 GB at 4 000 stars of ≤ 200 epochs; batches capped by B N²


def noise_v5_star_run(local: bool = False):
    """v5's terms fitted by each quiet star's own likelihood (``NOISE_V5_STAR``; ``STUDY124_RUN=noise-v5-star``; PLAN
    T1.31 (0) (iii), T1.34 (1); Alexandre, 2026-12-09: "Yes, that order", after ``dr4-noise-v5-calibrate-v0``'s
    no-go: the typical star quieter than the pairs' variance, the stars' spread of noise levels narrower than the pairs'
    ν, ~1 % of the quiet stars not quiet). Per G bin, the same evolved quiet stars and halves as the calibration
    (``tasks.noise_v3._quiet_stars``); each star a multivariate Student-t (a Gaussian of covariance λ S(θ), its mean
    integrated out, λ from c Inv-Gamma(ν/2, ν/2) or an outlier class; ``star_inference.noise_star_fit``), started at
    ``dr4-noise-refit-v5-v0``'s pair fit:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    star-fit        noise-v5-star-fit       θ, ν, w, c_o on half 0 with sandwich errors; half 1 judged: its
                                            stars' probability integral transforms, held-out log L beside the
                                            pair fit's θ, var z by lag over the core stars
    star-inject     noise-v5-star-fit       the same on both halves redrawn under the pair fit's θ (ν 10,
                    --inject                w 1 %, c_o 300) at the stars' own times
    ==============  ======================  =================================================================

    2 genx jobs, 10 tasks each, 1 core, 6 GB, 45 min (``V5_STAR_TIME``, ``V5_STAR_MEM``). Worst 15 core-hours,
    expected ~3; all 20 at once, ~15 min. On ceph 20 JSON files (the fits ~10 kB; ``star_fit`` also each held-out
    star's values, ~1 MB).
    **Read** (fixed before the data), per G bin: (1) the injections recover every term, ν and w within 2 sandwich
    errors (3 for the ℓ's); (2) the held-out PIT is uniform: Kolmogorov–Smirnov distance below its 5 % critical value
    (or below 0.03 where thousands of stars make that bar finer than the model needs), no decile beyond 1.3 times the
    mean count; (3) var z by lag over the core stars at λ̄_k within 1 ± 0.1, every lag bin outside the saturation
    feature (G 10.8–12, 0.3–3 d) (λ̄_k from the star's own epochs reads ~0.97 on draws from the model); (4) the
    held-out log L beats the pair fit's θ in the same form. Also read, no bar: the terms against the pair fit's, w and
    the outlier stars (``star_r`` ≥ ½: who are they?), ν against the pairs'. Go: (1)–(4) in every bin, then this fit's
    θ, ν and w are v5's per-star likelihood, and the next step is T1.34's smooth, joint fit across G and colour. Else:
    the PIT and var z by lag say which part of S is wrong."""
    from gaia_asteroseismology.tasks import Run, Stage
    cal = noise_v5_calibrate_run(local)
    (stage,) = cal.stages
    cfg = {k: v for k, v in stage.config.items()}
    res = stage.resources if local else {**stage.resources, "time": V5_STAR_TIME, "mem": V5_STAR_MEM}
    return Run(NOISE_V5_STAR, (Stage("star-fit", "noise-v5-star-fit", cfg, stage.count, res),
                               Stage("star-inject", "noise-v5-star-fit", {**cfg, "inject": True}, stage.count, res)),
               description="Study 124: v5's terms fitted by each quiet star's own likelihood (Student-t per star, "
                           "an outlier class), judged held out, and injections")


NOISE_V5_STAR_V1 = "dr4-noise-v5-star-v1"
V5_STAR_V1_TIME = "03:30:00"  # 8 nodes: a pass costs 6.5x v0's (laptop, 1 000 stars of 40-160 epochs: 2.3 s against
#                               0.35 s); v0 took 4-12 min on rusty (~100 passes of <= 7 s with its errors), so v1 ~45 s a
#                               pass, ~90 passes started at v0's fit: ~70 min, plus the Monte Carlo PIT (one pass's cost)
V5_STAR_V1_MEM = "6G"         # laptop peak 2.0 GB at 1 000 stars; the nodes add per-star numbers, not matrices


QUIET_LABELS = "dr4-quiet-labels-v0"
QUIET_SOURCES = "dr4-mirror-quiet-v0/merge/quiet_sources.npz"
RVSXP_TABLE = "/mnt/home/aadam/ceph/gaia_dr4_rvsxp_labels.parquet"      # study 83's RVSXP_FILE (20 GB)
QUIET_LABEL_COLUMNS = ("rvsxp_teff,rvsxp_teff_err,rvsxp_logg,rvsxp_logg_err,rvsxp_m_h,rvsxp_m_h_err,rvsxp_ebv,"
                       "rvsxp_ebv_err,rvsxp_has_xp,rvsxp_chi2_per_pix,rvsxp_is_contaminated,rvsxp_n_modes")


def quiet_labels_run(local: bool = False):
    """The RVS/XP spectra's labels for the quiet stars (``QUIET_LABELS``; ``STUDY124_RUN=quiet-labels``; 2026-12-10,
    Alexandre: "Can we deredden the evolved cut with an extinction map? The one we infer with the RVS spectra").
    v1's noisier group lies toward the Galactic plane (19 % of the stars within 6° of it, 6-7 % above 20°), and the
    quiet sample's evolved cut (``tasks.noise_v3.evolved``: M_G 1 mag above a rough main sequence of slope 4.1 in
    BP-RP) is not dereddened: reddening moves a star ~2 mag in G per mag of colour, so a dwarf reddened by
    E(BP-RP) ≈ 0.5 passes it. The spectra give each star log g (evolved without the colours) and E(B-V) (the cut
    dereddened).

    =====  ==========  ====================================================================================
    stage  task        what it does
    =====  ==========  ====================================================================================
    cut    labels-cut  the labels table (study 83's) cut to the quiet sources (309 820) and its 12 columns
                       ``QUIET_LABEL_COLUMNS``: T_eff, log g, [M/H], E(B-V) with errors, and quality columns
    =====  ==========  ====================================================================================

    1 genx job, 1 task, 1 core, 8 GB, 30 min: the same cut on 2.78 million stars took 50 s and 2.2 GB
    (``dr4-rvsxp-labels-v0``). Worst 0.5 core-hours. On ceph one ``labels.npz`` (~20 MB) and the footer's
    ``schema.json``. Fetch ``cut/``. **Read**: the noisier group's share, log g and E(B-V) against the rest's; the
    evolved cut by the spectra's log g and dereddened, and how many of each bin's stars, and of the group, each keeps."""
    from gaia_asteroseismology.tasks import Run, Stage
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00",
                            "environment": {"POLARS_MAX_THREADS": "1", "OMP_NUM_THREADS": "1"}}
    return Run(QUIET_LABELS, (Stage("cut", "labels-cut", {"table": RVSXP_TABLE, "ids": QUIET_SOURCES,
                                                         "columns": QUIET_LABEL_COLUMNS}, resources=res),),
               description="Study 124: the RVS/XP spectra's labels (log g, E(B-V)) for the quiet stars")


def noise_v5_star_v1_run(local: bool = False):
    """v1 of the per-star fit: each star its own white level (``NOISE_V5_STAR_V1``; ``STUDY124_RUN=noise-v5-star-v1``;
    PLAN T1.34 (1); Alexandre, 2026-12-09: "Yes, build v1", after ``dr4-noise-v5-star-v0`` found the stars differ in
    white noise: a second group of noisier stars, 12-22 % of the stars in 5 bins, and var z under 1 at short lags).
    The same stars, halves and stages as ``noise_v5_star_run``, with ``--white-spread``: star k's white terms are
    ω_k (s σ² + j² + w_b² b), ln ω_k ~ N(−τ_W²/2, τ_W²) integrated over 8 Gauss-Hermite nodes, λ_k and the outlier
    class on top (``star_inference.noise_star_fit``); started at ``dr4-noise-v5-star-v0``'s fit of each bin
    (``--start-run``), whose θ is also the injections' truth (ν 10, w 1 %, c_o 300, τ_W 0.3).

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    star-fit        noise-v5-star-fit       θ, ν, w, c_o, τ_W on half 0 with sandwich errors, and each star's
                    --white-spread          posterior ω̄_k; half 1 judged: its stars' probability integral
                    --start-run             transforms of their log density (Monte Carlo, 400 draws a star),
                                            held-out log L beside v0's fit and the pair fit's θ, var z by lag
    star-inject     the same, --inject      on both halves redrawn under v0's θ and τ_W 0.3
    ==============  ======================  =================================================================

    2 genx jobs, 10 tasks each, 1 core, 6 GB, 3 h 30 (``V5_STAR_V1_TIME``, ``V5_STAR_V1_MEM``). Worst 70 core-hours,
    expected ~20; all 20 at once, ~1.5 h. On ceph 20 JSON files (``star_fit`` ~1.5 MB with each star's ω̄_k).
    **Read** (fixed before the data), per G bin: (1) the injections recover τ_W and every term within their errors,
    judged over the whole set of pulls (mean ~0, sd ~1, the expected count beyond 2 sigma); (2) the held-out PIT is
    uniform (Kolmogorov-Smirnov distance below its 5 % critical value, or below 0.03), in every bin outside the
    saturation feature (G 10.8-12.5); (3) var z by lag over the core stars at λ̄_k and ω̄_k within 1 ± 0.1 outside the
    saturation feature; (4) the held-out log L beats v0's fit. Also read, no bar: τ_W against G; v0's second group
    against ω̄_k (does the white spread absorb it, w falling to the true outliers?); each star's ω̄_k against its
    distance from the G thresholds (G = 13 window class), M_G and the scan angle. Go: (1)-(4), then v1 is the per-star
    likelihood and T1.34 (2), the joint fit across G and colour, follows. Else: the PIT and var z by lag say what is
    still wrong."""
    from gaia_asteroseismology.tasks import Run, Stage
    v0 = noise_v5_star_run(local)
    fit, inj = v0.stages
    extra = {"white_spread": True, "start_run": f"{NOISE_V5_STAR}/star-fit"}
    res = fit.resources if local else {**fit.resources, "time": V5_STAR_V1_TIME, "mem": V5_STAR_V1_MEM}
    return Run(NOISE_V5_STAR_V1, (Stage("star-fit", "noise-v5-star-fit", {**fit.config, **extra}, fit.count, res),
                                  Stage("star-inject", "noise-v5-star-fit", {**inj.config, **extra}, inj.count, res)),
               description="Study 124: v1 of the per-star fit, each quiet star its own white level, started at v0's "
                           "fit, judged held out, and injections")


NOISE_V5_STAR_V2 = "dr4-noise-v5-star-v2"
V2_G_EDGES = "9.5,10.8,11.0,11.25,11.6,12.0,12.5,12.85,13.0,13.25,13.5"   # v1's, the G ≈ 13 step's bin split at 12.85
V5_STAR_V2_TIME = "01:00:00"  # one white level: v0's tasks took 234-707 s on rusty, the window column +8 % a pass
#                              (laptop, 400 stars of ~100 epochs: 0.12 → 0.13 s)
V5_STAR_V2_SPREAD_TIME = "03:30:00"   # with the white spread: v1's took 449-4 093 s


def noise_v5_star_v2_run(local: bool = False):
    """v2 of the per-star fit: the instrument from **cool** quiet stars, the fainter AF window as a column
    (``NOISE_V5_STAR_V2``; ``STUDY124_RUN=noise-v5-star-v2``; PLAN T1.35 (2) (g), which takes in (1); Alexandre,
    2026-12-10: "make sure we marginalize over the star signal when we fit the instrument", "Yes, cool stars only",
    "Yes, build v2"). v1 found the stars' white levels in two groups; the group is mostly stars hotter than 6 200 K
    (vsh, vsg) and, at G ≈ 13, transits read in DR4's fainter AF window class (vsr), and not granulation (the laptop
    check, runbook: ~0.1 ppt at ~15–20 min, under 6 % of the group's excess). So, on v1's stars and halves:

    * only the stars below the hot-star cut (``noise_v3.cool_stars``: the spectra's T_eff < 6 200 K with a log g,
      ``dr4-quiet-labels-v0``; the giants are all below 5 500 K);
    * the epochs re-cleaned with the AF window (``dr4-quiet-window-v1``), each star's fainter-window offset a column
      integrated flat beside its mean (``noise_star_fit`` v2);
    * the G bins as v1's with the 12.9 edge moved to 12.85 (bit 4 is on in 11 % of transits at 12.8–12.9, 42 % at
      12.9–13.0).

    ================  ======================  =================================================================
    stage             task                    what it does
    ================  ======================  =================================================================
    star-fit          noise-v5-star-fit       one white level (v0's model): θ, ν, w, c_o on half 0, started at
                      --labels                v0's fit; half 1 judged (PIT, held-out log L beside v0's fit and
                      --window-column         the pair θ, var z by lag)
    star-fit-spread   the same,               each star its own white level (v1's model), started at v1's fit:
                      --white-spread          is a spread of white levels still needed?
    star-inject       the same, --inject      one white level, both halves redrawn under v0's fit (ν 10, w 1 %)
    ================  ======================  =================================================================

    3 genx jobs, 10 tasks each, 1 core, 6 GB; 1 h (``V5_STAR_V2_TIME``) for star-fit and star-inject (v0's took 4–12
    min), 3 h 30 for star-fit-spread (v1's took 7–68 min). Worst 55 core-hours, expected ~15; all 30 at once, ~1.2 h. On ceph 30 JSON files
    (~1.5 MB each with the per-star values). Needs on ceph: ``dr4-quiet-window-v1/quiet-epochs/epochs.npz``,
    ``dr4-quiet-labels-v0/cut/labels.npz``, ``dr4-noise-v5-star-v0/star-fit/``, ``dr4-noise-v5-star-v1/star-fit/``.
    **Read** (fixed before the data), per G bin: (1) the injections recover every term within 2 sandwich errors, judged
    over the set of pulls (mean ~0, sd ~1, the expected count beyond 2σ); (2) star-fit's held-out PIT uniform (KS below
    its 5 % critical value or 0.03, deciles within 1.3× the mean) and (3) var z by lag over the core stars at λ̄_k
    within 1 ± 0.1, both outside the saturation feature (G 10.8–12.5, 0.3–3 d); (4) one white-level group left: the
    outlier class's share w under 5 % in every bin (v0: 12–22 % in 5 bins), and star-fit-spread's τ_W below 0.3 or
    its held-out log L within 0.05 nats a star of star-fit's. Go: (1)–(4), then star-fit's θ, ν, w are the instrument
    (PLAN T1.35 (2) (g) writes its table). Else, by what fails: w still large at G ≈ 13 → the window column is not the
    whole step; w large at bright G among cool stars → the active subgiants (5 100–5 400 K, variability over days): a
    per-star activity term (a Harvey at days) or a log g bound; τ_W large → two white levels as classes."""
    from gaia_asteroseismology.tasks import Run, Stage
    v0 = noise_v5_star_run(local)
    fit, inj = v0.stages
    extra = {"labels": f"{QUIET_LABELS}/cut/labels.npz", "max_teff": HOT_CUT_TEFF, "window_column": True}
    if not local:
        extra.update({"epochs": f"{QUIET_WINDOW}/quiet-epochs/epochs.npz", "g_edges": V2_G_EDGES})
    one = {**fit.config, **extra, "start_run": f"{NOISE_V5_STAR}/star-fit"}
    spread = {**one, "white_spread": True, "start_run": f"{NOISE_V5_STAR_V1}/star-fit"}
    res = fit.resources if local else {**fit.resources, "time": V5_STAR_V2_TIME, "mem": V5_STAR_MEM}
    res_spread = fit.resources if local else {**res, "time": V5_STAR_V2_SPREAD_TIME}
    return Run(NOISE_V5_STAR_V2, (Stage("star-fit", "noise-v5-star-fit", one, fit.count, res),
                                  Stage("star-fit-spread", "noise-v5-star-fit", spread, fit.count, res_spread),
                                  Stage("star-inject", "noise-v5-star-fit", {**one, "inject": True}, inj.count, res)),
               description="Study 124: v2 of the per-star fit, the instrument from cool quiet stars with the AF "
                           "window as a column; one white level, the white spread beside it, and injections")


NOISE_V5_STAR_V3 = "dr4-noise-v5-star-v3"
V3_MAX_RATIO = 3.0            # epochs of error ratio r above this dropped (9.5 % at Sky Mapper 11–11.5, CCD sample)
V5_PERIODS_TIME = "00:45:00"  # laptop: 45 ms a star (search and model draws), ≤ 8 000 stars a bin: ~6 min + the load


def noise_v5_star_v3_run(local: bool = False):
    """v3 of the per-star fit: the unflagged variables out, saturation as a column, the worst epochs dropped
    (``NOISE_V5_STAR_V3``; ``STUDY124_RUN=noise-v5-star-v3``; PLAN T1.35; Alexandre, 2026-12-11: "we need the
    periodogram fit on the calibrator set", "Yes, plan v3"). v2 failed its read (runbook, 2026-12-11): the noisier
    class is the stars with periods of their own (7 of 9 in the CCD sample's overlap; 18 % of its quiet stars), and
    at G 10.8–12 the saturation offsets, which no noise term removes, inflate var z at 0.3–3 d. On v2's stars, bins,
    cool-star cut and window column:

    * **the periodic stars out** (``star_inference.periodic_stars``): each star's largest F for a sinusoid at 0.5–100 d
      under its own noise covariance (v2's fit of the bin), above the 99th percentile of the same stars redrawn from
      the model. The white-noise periodogram is not used: it flags 14–19 % of the model's own draws;
    * **saturation as a column** (``noise_star_fit`` v3): each star's f(r) = max(0, 1 − (r₀/r)²), r its error ratio,
      r₀ = 1.465, integrated flat with its own amplitude;
    * **the epochs of r > 3 dropped** (``V3_MAX_RATIO``; 9.5 % at Sky Mapper 11–11.5 in the CCD sample).

    ================  ======================  =================================================================
    stage             task                    what it does
    ================  ======================  =================================================================
    periods           noise-v5-periods        each star's F*, period, the threshold from model draws; writes
                                              ``periods_<i>.npz`` (source_id, f_star, period, periodic)
    star-fit          noise-v5-star-fit       one white level: θ, ν, w, c_o on half 0 without the periodic
                      --periods-run           stars, started at v2's fit; half 1 judged (PIT, log L, var z)
                      --saturation-column
                      --max-ratio 3
    star-fit-spread   the same,               each star its own white level, started at v2's spread fit
                      --white-spread
    star-inject       the same, --inject      both halves redrawn under v2's fit, the draws above the
                                              threshold dropped as the stars were (the cut's own bias)
    ================  ======================  =================================================================

    4 genx jobs of 10 tasks, 1 core, 6 GB: periods 45 min (``V5_PERIODS_TIME``), star-fit and star-inject 1 h,
    star-fit-spread 3 h 30; the three fits after periods. Worst 60 core-hours, expected ~15; ~10 min, then ~1.2 h. On
    ceph 10 npz (~0.5 MB) and 30 JSON (~1.5 MB). Needs on ceph: ``dr4-quiet-window-v1/quiet-epochs/epochs.npz``,
    ``dr4-quiet-labels-v0/cut/labels.npz``, ``dr4-noise-v5-star-v2/star-fit/``, ``dr4-noise-v5-star-v2/star-fit-spread/``.
    **Read** (fixed before the data), per G bin: (0) the cut: the model's own draws above F_cut 1 ± 0.5 %; the
    periodic share and its periods by G; of the CCD sample's quiet stars in the bins, the CCD reading's periodic stars
    (white Lomb–Scargle on CCD transits) found here in at least 70 %; (1) the injections recover every term within 2
    sandwich errors over the set of pulls (mean ~0, sd ~1), with the cut applied to the draws; (2) star-fit's held-out
    PIT uniform (KS below its 5 % critical value or 0.03, deciles within 1.3× the mean) and (3) var z by lag within
    1 ± 0.1 in **every** lag bin, now including the saturation feature (G 10.8–12.5, 0.3–3 d); (4) w under 5 % in
    every bin, and star-fit-spread's τ_W below 0.3 or its held-out log L within 0.05 nats a star of star-fit's. Go:
    (0)–(4), then star-fit's θ, ν, w are the instrument. Else, by what fails: var z still high at 0.3–3 d at G
    10.8–12 → the shape's r₀ or form is wrong for the epoch table's errors (refit r₀ per bin on the epochs); w or τ_W
    still large → a second population the period test misses (activity without a coherent period): a per-star
    activity term; the injections biased → the cut removes noise as well as stars (lower α)."""
    import inspect

    from gaia_asteroseismology.tasks import Run, Stage
    from gaia_asteroseismology.tasks.noise_v3 import noise_v5_periods
    v2 = noise_v5_star_v2_run(local)
    fit, spread, inj = v2.stages
    extra = {"saturation_column": True, "max_ratio": V3_MAX_RATIO, "periods_run": f"{NOISE_V5_STAR_V3}/periods"}
    keys = set(inspect.signature(noise_v5_periods).parameters) - {"ctx"}
    per_cfg = {k: v for k, v in fit.config.items() if k in keys}
    per_cfg.update({"theta_run": f"{NOISE_V5_STAR_V2}/star-fit", "saturation_column": True,
                    "max_ratio": V3_MAX_RATIO})
    res_per = fit.resources if local else {**fit.resources, "time": V5_PERIODS_TIME}
    after = ("periods",)
    return Run(NOISE_V5_STAR_V3, (
        Stage("periods", "noise-v5-periods", per_cfg, fit.count, res_per),
        Stage("star-fit", "noise-v5-star-fit",
              {**fit.config, **extra, "start_run": f"{NOISE_V5_STAR_V2}/star-fit"}, fit.count, fit.resources, after),
        Stage("star-fit-spread", "noise-v5-star-fit",
              {**spread.config, **extra, "start_run": f"{NOISE_V5_STAR_V2}/star-fit-spread"}, spread.count,
              spread.resources, after),
        Stage("star-inject", "noise-v5-star-fit",
              {**inj.config, **extra, "start_run": f"{NOISE_V5_STAR_V2}/star-fit"}, inj.count, inj.resources, after)),
        description="Study 124: v3 of the per-star fit: the periodic stars out (tested against the noise model), "
                    "saturation as a per-star column, the epochs of error ratio over 3 dropped")


NOISE_V5_STAR_V3_R1 = "dr4-noise-v5-star-v3-r1"
V3_R1_BINS = "6,9"            # the bins with a star whose window and saturation columns coincide (6 and 1 stars)


def noise_v5_star_v3_r1_run(local: bool = False):
    """v3 again on bins 6 and 9 only (``NOISE_V5_STAR_V3_R1``; ``STUDY124_RUN=noise-v5-star-v3-r1``; 2026-12-11).
    ``dr4-noise-v5-star-v3``'s star-fit and star-fit-spread stopped at G 12.5–12.85 on a covariance that was not
    positive definite: six of its stars have one fainter-window epoch that is also their one epoch with a rising
    saturation shape, so f ∝ g and XᵀS⁻¹X is singular (the laptop raised on it in ``periods``; the cluster's inverse
    passed garbage on). G 13.25–13.5 has one such star and its tasks finished, on the same garbage. Now a column that
    adds nothing is left out per star (``noise_star_fit.Chunk``), and the drift's constant is taken out of each star's
    kernel (exact: log p unchanged). The other eight bins have no such star and stand as v3 ran them (the drift change
    leaves them unchanged). Every stage of v3, on the two bins: 4 genx jobs of 2 tasks, the same resources; worst 12.5
    core-hours, expected ~3. Outputs named by G bin (``star_fit_0006.json``, ``periods_0006.npz``, …); the read takes
    bins 6 and 9 from here and the rest from ``dr4-noise-v5-star-v3``."""
    from gaia_asteroseismology.tasks import Run, Stage
    v3 = noise_v5_star_v3_run(local)
    stages = []
    for s in v3.stages:
        cfg = {**s.config, "bins": V3_R1_BINS}
        if "periods_run" in cfg:
            cfg["periods_run"] = f"{NOISE_V5_STAR_V3_R1}/periods"
        stages.append(Stage(s.name, s.task, cfg, len(V3_R1_BINS.split(",")), s.resources, s.depends_on))
    return Run(NOISE_V5_STAR_V3_R1, tuple(stages),
               description="Study 124: v3 of the per-star fit again on G bins 6 and 9, a column that adds nothing "
                           "left out per star")


NOISE_V5_STAR_V4 = "dr4-noise-v5-star-v4"
V4_R0 = "1.2,1.8,2.4"         # the onsets tried at G 10.8–12.5 (v3's 1.465 between the first two)
V4_R0_BINS = "1,2,3,4,5"      # G 10.8–12.5: where v3's var z stayed high at 0.3–3 d
V4_MARGIN_BAND = "0.5,1.0"    # [mag] above the rough main sequence: the stars the main sample leaves out
V4_MARGIN_BINS = "0,1,2,3,4"  # G 9.5–12
V4_FIT_TIME = "01:00:00"      # laptop, 1 thread (2026-12-11): bin 5 (4 000 + 4 000 stars) 265 s, 90 evaluations,
#                               3.6 GB; bin 3 74 s. v3's tasks took 2–2.6× longer a pass on rusty (80–430 s): ~12 min,
#                               ~25 min at twice the evaluations; the same for star-fit-r0 (no K_sat) and star-inject
V4_COLOUR_TIME = "00:30:00"   # a third of the stars, κ_W and ℓ_W only (~15 evaluations in the margin's thirds)
V4_MARGIN_TIME = "01:00:00"   # laptop bin 4: 114 s for the band's 907 + 969 stars, the full fit and its three thirds


def noise_v5_star_v4_run(local: bool = False):
    """v4 of the per-star fit: a day-scale saturation term, and is the weeks term the instrument's or the stars'?
    (``NOISE_V5_STAR_V4``; ``STUDY124_RUN=noise-v5-star-v4``; PLAN T1.35, plan "Adopt v3, plan v4" Part 2; Alexandre,
    2026-12-11: "Adopt v3, plan v4"). v3 (``dr4-noise-v5-star-v3``, bins 6 and 9 from ``-r1``) was better than v2 held
    out in every bin, but at G 10.8–12 var z stayed 1.06–1.21 at 0.3–3 d, its PIT failed in 6 of 10 bins, and it caught
    2 of the CCD sample's 19 periodic stars (their ~17 d periods sit inside the weeks term). With v2's θ the saturation
    column alone brings those lags to 0.93–1.01; the refit brings the excess back, and it covaries over about a day.
    On v3's stars, bins, cuts and periods (``periods_run`` v3's, bins 6 and 9 from ``-r1``; no new periods stage),
    started at v3's star-fit (bins 6 and 9 from ``-r1``):

    * **K_sat** (``noise_star_fit`` v4): K_sat(i, j) = κ_s² f_i f_j exp(−|t_i − t_j|/ℓ_s), ℓ_s in 0.1–10 d, beside
      each star's saturation column (which keeps the mean offset; K_sat lets it wander over days);
    * **r₀** (v3's own fallback): the onset r₀ ∈ {1.2, 1.8, 2.4} at G 10.8–12.5, no K_sat;
    * **colour thirds**: κ_W and ℓ_W refitted in each bin's BP − RP thirds, the rest held at v4's star-fit. Flat in
      colour → the instrument; rising with colour → the stars (stt04's test);
    * **the evolved margin**: the stars 0.5–1 mag above the main sequence at G 9.5–12, the same fit, then its colour
      thirds.

    ================  ======================  =================================================================
    stage             task                    what it does
    ================  ======================  =================================================================
    star-fit          noise-v5-star-fit       v4 (v3 + K_sat) on half 0, started at v3's fit; half 1 judged
                      --sat-kernel            (PIT, log L beside v3's θ, var z by lag with K_sat's part)
    star-fit-r0       the same, --r0          r₀ 1.2, 1.8, 2.4 at bins 1–5 (15 tasks), no K_sat, started at
                      1.2,1.8,2.4             v3's fit; judged by held-out var z and the PIT (log L is not
                                              comparable across column sets)
    star-inject       the same, --inject      both halves redrawn under v4's fitted θ (after star-fit) at the
                      --sat-kernel            stars' own times and f_i, the periods cut applied to the draws;
                                              recovers κ_s, ℓ_s apart from κ_W and the white part
    star-fit-colour   the same,               κ_W, ℓ_W in each bin's colour thirds (30 tasks), the rest held at
                      --colour-thirds         v4's star-fit (after it)
    star-fit-margin   the same,               the stars 0.5–1 mag above the main sequence, bins 0–4: v4 in full,
                      --margin-band 0.5,1     started at v4's star-fit of the bin, then κ_W, ℓ_W in its thirds
    ================  ======================  =================================================================

    5 genx jobs, 70 tasks of 1 core, 6 GB (laptop peak 3.6 GB); 1 h for star-fit, star-fit-r0, star-inject and
    star-fit-margin, 30 min for star-fit-colour (``V4_FIT_TIME``, from the laptop's tasks: 74–265 s a fit, rusty ~2.6×
    slower a pass). star-fit and star-fit-r0 first (25 tasks), the other three after star-fit (45). Worst 55
    core-hours, expected ~7; ~25 min, then ~25 min. On ceph ~70 JSON files (~1.5 MB the star-fit ones with per-star values, ~20 kB the
    others), no new epochs. Needs on ceph: v3's inputs (``dr4-quiet-window-v1/quiet-epochs/epochs.npz``,
    ``dr4-quiet-labels-v0/cut/labels.npz``), ``dr4-noise-v5-star-v3{,-r1}/star-fit/`` and ``…/periods/``. Fetch
    ``star-fit/``, ``star-fit-r0/``, ``star-inject/``, ``star-fit-colour/``, ``star-fit-margin/``.

    **Go/no-go** (fixed before the data), per G bin, for star-fit: (1) held-out var z within 1 ± 0.1 in every lag
    bin, G 10.8–12 at 0.3–3 d included; (2) the PIT: KS below its 5 % critical value or 0.03; (3) w under 5 %;
    (4) the injections recover every term within 2 sandwich errors (pull mean ~0, sd ~1), with ℓ_s off its bounds.
    Go: v4's star-fit replaces v3 in the noise table (one line in ``dr4_inputs``), and K_sat goes into the stage's
    kernel and the stream's simulation. Read, no bar: (5) star-fit-r0: whether an r₀ alone brings 0.3–3 d to
    1 ± 0.1 (then the onset, not a kernel, was the miss); the colour stage's verdict on the weeks term (κ_W, ℓ_W flat
    across thirds within their errors → the instrument; rising with BP − RP → the stars); the margin stage's (its
    terms within 2σ of the main sample's and flat in colour → the bright bins can take those stars); and the CCD
    sample's periodic stars' F* against v3's threshold (read on the laptop before planning: the label or the test?).
    Else, by what fails: var z still high at 0.3–3 d with ℓ_s at a bound → the excess is not f-shaped (another
    day-scale cause, ~3/4 of it by the CCD sample's read); κ_s at its floor and r₀ fixes it → adopt the onset; the
    injections confuse κ_s with κ_W → fix ℓ_s from the CCD sample's saturated share (1–3 d)."""
    from gaia_asteroseismology.tasks import Run, Stage
    v3 = {st.name: st for st in noise_v5_star_v3_run(local).stages}
    fit, inj = v3["star-fit"], v3["star-inject"]
    runs = f"{NOISE_V5_STAR_V3},{NOISE_V5_STAR_V3_R1}"
    common = {"periods_run": ",".join(f"{r}/periods" for r in runs.split(",")),
              "start_run": ",".join(f"{r}/star-fit" for r in runs.split(","))}
    base = {**fit.config, **common}
    own = f"{NOISE_V5_STAR_V4}/star-fit"
    res = fit.resources if local else {**fit.resources, "time": V4_FIT_TIME}
    res_colour = fit.resources if local else {**fit.resources, "time": V4_COLOUR_TIME}
    res_margin = fit.resources if local else {**fit.resources, "time": V4_MARGIN_TIME}
    after = ("star-fit",)
    n_r0 = len(V4_R0.split(",")) * len(V4_R0_BINS.split(","))
    return Run(NOISE_V5_STAR_V4, (
        Stage("star-fit", "noise-v5-star-fit", {**base, "sat_kernel": True}, fit.count, res),
        Stage("star-fit-r0", "noise-v5-star-fit", {**base, "r0": V4_R0, "bins": V4_R0_BINS}, n_r0, res),
        Stage("star-inject", "noise-v5-star-fit", {**inj.config, **common, "sat_kernel": True, "start_run": own},
              inj.count, res, after),
        Stage("star-fit-colour", "noise-v5-star-fit",
              {**base, "sat_kernel": True, "colour_thirds": True, "start_run": own}, 3 * fit.count, res_colour, after),
        Stage("star-fit-margin", "noise-v5-star-fit",
              {**base, "sat_kernel": True, "margin_band": V4_MARGIN_BAND, "bins": V4_MARGIN_BINS, "start_run": own},
              len(V4_MARGIN_BINS.split(",")), res_margin, after)),
        description="Study 124: v4 of the per-star fit: a day-scale saturation term beside the column, the onset r0, "
                    "the weeks term in colour thirds, and the stars 0.5-1 mag above the main sequence")


NOISE_V5_STAR_V5 = "dr4-noise-v5-star-v5"
V5_ARMS = "visit,day,psi,colour,all"   # ``noise_star_fit.ARMS``: one task per G bin and arm
V5_FIT_TIME = "01:00:00"      # laptop, 1 thread (2026-12-11): bin 3, "all", 1 318 + 1 353 stars, 92 s, 85 evaluations,
                              # 2.3 GB; the largest bins ~3× the stars, rusty ~2.6× slower a pass: ≲ 15 min
V5_SCAN_LAW = "dr4-mirror-late-v0/scan-law/scan_law.npz"


def noise_v5_star_v5_run(local: bool = False):
    """v5 of the per-star fit: terms on every epoch, from the epoch photometry alone (``NOISE_V5_STAR_V5``;
    ``STUDY124_RUN=noise-v5-star-v5``; PLAN T1.35; Alexandre, 2026-12-11: "we'll try to have a model that works on the
    epoch level photometry, so let's try to see if per visit random offset term. Also could a term that depends on psi
    somehow work?", then "Yes add a colour arm"). v4 (``dr4-noise-v5-star-v4``) was a no-go: K_sat's memory went to a
    bound, its gains were at G > 12.85 where nothing saturates, and var z at 0.3–3 d stayed 1.03–1.11 at G 10.8–12;
    the excess at a day is not on the epochs the error ratio flags (the on-board gate has no flag). v4's colour thirds
    found κ_W 13–45 % larger in the reddest third at G 11.25–13, flat above 13. On v3's stars, bins, cuts, periods and
    saturation column, started at v3's star-fit (bins 6 and 9 from ``-r1``), no K_sat, each epoch's scan angle ψ from
    DR4's commanded scan law (``V5_SCAN_LAW``), five arms per bin (``noise_star_fit`` v5):

    * **visit**: one random offset per visit (epochs chained by gaps < 0.5 d), κ_v;
    * **day**: (κ_d² + κ_df² 1[same field]) e^{−τ/ℓ_d}, ℓ_d in 0.05–10 d, on every epoch;
    * **psi**: cos 2kψ, sin 2kψ (k = 1–3) per field with amplitudes of prior variance τ_ψ²;
    * **colour**: κ_W(c) = κ_W γ^{c − 1}, one slope γ per bin;
    * **all**: the four together.

    ================  ======================  =================================================================
    stage             task                    what it does
    ================  ======================  =================================================================
    star-fit          noise-v5-star-fit       each arm on half 0 (50 tasks: 10 bins × 5 arms), started at v3's
                      --arms --scan-law       fit; half 1 judged: PIT, log L beside v3's θ, var z by lag with
                                              the new terms' part, and the ψ split (pairs ≥ 60 d apart at
                                              matched |Δψ| < 20° against crossed > 60°)
    star-inject       the same, --inject      both halves redrawn under "all"'s fitted θ (after star-fit) at
                      --arms all              the stars' own times, fields and ψ, the periods cut applied to the
                                              draws; recovers κ_v, κ_d, κ_df, ℓ_d, τ_ψ, γ beside the rest
    ================  ======================  =================================================================

    2 genx jobs, 60 tasks of 1 core, 6 GB; time per task ``V5_FIT_TIME`` from the laptop's timing. On ceph ~60 JSON
    files (~1.5 MB each with per-star values), no new epochs. Needs on ceph: v3's inputs, ``dr4-noise-v5-star-v3{,-r1}/
    star-fit/`` and ``…/periods/``, and ``V5_SCAN_LAW``. Fetch ``star-fit/`` and ``star-inject/``.

    **Go/no-go** (fixed before the data), per G bin, for the best arm by held-out log L: (1) held-out var z within
    1 ± 0.1 in every lag bin, G 10.8–12 at 0.3–3 d included; (2) the PIT: KS below its 5 % critical value or 0.03;
    (3) w under 5 %; (4) the injections recover every term within 2 sandwich errors (pull mean ~0, sd ~1), no new
    term's memory at a bound. Go: that arm's terms join the noise table (``dr4_inputs``) and, being quasiseparable
    (visit, day) or a few columns (ψ) or a per-star scale (colour), the stage's kernel and the stream's draws.
    Read, no bar: (5) which arm takes the 0.3–3 d excess at G 10.8–12, and in "all" which of κ_v, κ_d, κ_df, τ_ψ carry it
    (a visit offset alone cannot reach 0.3–3 d: a visit spans ≲ 6 h; a day term or ψ can); (6) the ψ split: matched
    and crossed var z apart under v3 and together under the ψ arm → the instrument's path; (7) γ by G: one slope across
    the gate's G and up to 13 → the instrument's colour calibration (then carried to the giants with sxg04's rise),
    γ at G 11.25–13 only → read with the stars. Else, by what fails: every arm's var z still high at 0.3–3 d → the
    excess is a property of the stars crossed on consecutive days (the scan law's nodes), to test by ecliptic latitude."""
    from gaia_asteroseismology.tasks import Run, Stage
    v3 = {st.name: st for st in noise_v5_star_v3_run(local).stages}
    fit, inj = v3["star-fit"], v3["star-inject"]
    runs = f"{NOISE_V5_STAR_V3},{NOISE_V5_STAR_V3_R1}"
    common = {"periods_run": ",".join(f"{r}/periods" for r in runs.split(",")), "scan_law": V5_SCAN_LAW}
    start = ",".join(f"{r}/star-fit" for r in runs.split(","))
    res = fit.resources if local else {**fit.resources, "time": V5_FIT_TIME}
    n_arms = len(V5_ARMS.split(","))
    return Run(NOISE_V5_STAR_V5, (
        Stage("star-fit", "noise-v5-star-fit", {**fit.config, **common, "start_run": start, "arms": V5_ARMS},
              n_arms * fit.count, res),
        Stage("star-inject", "noise-v5-star-fit",
              {**inj.config, **common, "arms": "all", "start_run": f"{NOISE_V5_STAR_V5}/star-fit", "start_arm": "all"},
              inj.count, res, ("star-fit",))),
        description="Study 124: v5 of the per-star fit: visit, day, scan-angle and colour terms on every epoch")


V3_ATTRIBUTION = support.DATA / "runs" / "noise-v3-attribution-local"   # the steps' held-out reads (laptop, seconds)
V3_STEPS = (("v2", "v2", {}),
            ("periods", "periodic stars out", {"periods": True}),
            ("ratio", "and epochs with $r>3$ out", {"periods": True, "max_ratio": V3_MAX_RATIO}),
            ("saturation", "and the saturation column", {"periods": True, "max_ratio": V3_MAX_RATIO,
                                                          "saturation_column": True}))
V3_DAY = (0.3, 3.0)           # d: the lags where saturation shows


def _v3_bin(b: int, stage: str = "star-fit", name: str = "star_fit") -> dict:
    """v3's file of G bin ``b``: bins 6 and 9 from the rerun (``NOISE_V5_STAR_V3_R1``)."""
    run = NOISE_V5_STAR_V3_R1 if str(b) in V3_R1_BINS.split(",") else NOISE_V5_STAR_V3
    ext = "npz" if stage == "periods" else "json"
    path = support.DATA / "runs" / run / stage / f"{name}_{b:04d}.{ext}"
    return dict(np.load(path)) if ext == "npz" else json.loads(path.read_text())


def noise_v3_attribution(bins=range(10), recompute: bool = False) -> list:
    """v2's θ on each bin's held-out stars with v3's changes added one at a time (``V3_STEPS``): v2's data, the periodic
    stars out, then the epochs with r > 3, then the saturation column; v3's refit is v3's own held-out read. Each step is
    ``nsf.evaluate`` at v2's fitted θ on the stars and epochs ``_quiet_stars`` gives with those options (seconds a bin
    on the laptop; cached in ``V3_ATTRIBUTION``). The last step is v3's ``held_out_start``, checked equal."""
    from types import SimpleNamespace

    from gaia_asteroseismology.star_inference import noise_star_fit as nsf
    cfg = next(st.config for st in noise_v5_star_v3_run().stages if st.name == "star-fit")
    edges = [float(v) for v in cfg["g_edges"].split(",")]
    ctx = SimpleNamespace(output_root=str(support.DATA / "runs" / "x"))
    out = []
    for b in bins:
        path = V3_ATTRIBUTION / f"bin_{b:04d}.json"
        if path.exists() and not recompute:
            out.append(json.loads(path.read_text()))
            continue
        v2 = json.loads((support.DATA / "runs" / NOISE_V5_STAR_V2 / "star-fit" / f"star_fit_{b:04d}.json")
                        .read_text())["fit"]
        run = NOISE_V5_STAR_V3_R1 if str(b) in V3_R1_BINS.split(",") else NOISE_V5_STAR_V3
        periods = f"{run}/periods/periods_{b:04d}.npz"
        row = {"bin": b, "g_range": edges[b:b + 2]}
        for key, _, kw in V3_STEPS:
            halves = nv3_cut._quiet_stars(ctx, cfg["epochs"], cfg["flags"], cfg["sources"], cfg["instrument"],
                                          edges[b], edges[b + 1], nv3_cut.MAX_COLOUR, nv3_cut.MIN_COLOUR,
                                          nv3_cut.EVOLVED_MARGIN, nv3_cut.HELD_OUT, 4000, cfg["windows"], 30,
                                          cfg["labels"], cfg["max_teff"], True, kw.get("saturation_column", False),
                                          kw.get("max_ratio", 0.0), periods if kw.get("periods") else "", {})
            h = nsf.evaluate(halves[1], v2["theta"], v2["nu"], v2["w"], v2["c_out"], np.random.default_rng(b),
                             per_bin=40)
            row[key] = {k: v for k, v in h.items() if not k.startswith("star_")}
        start = _v3_bin(b)["held_out_start"]["loglike"]
        if abs(row["saturation"]["loglike"] - start) > 1e-3:
            raise RuntimeError(f"bin {b}: the last step ({row['saturation']['loglike']}) is not v3's held_out_start "
                               f"({start})")
        V3_ATTRIBUTION.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
        out.append(row)
    return out


def noise_v5_star_v3_figures(write: bool = True) -> dict:
    """The per-star fit v3 read beside v2, and what made the difference (DR4 book, "The per-star fit v3"; Alexandre,
    2026-12-11: "make a section in the book, detailing these improvements and what was responsible for them, compare
    with the previous version, and I want to see G vs lag, the held out variance"). vtr01: held-out var z, every G bin ×
    every lag bin, under v2 and under v3. vtr02: the steps from v2 to v3 (``noise_v3_attribution``), held-out var z at
    0.3–3 d and at 3 d and beyond, by G. Numbers ``vtr`` (the book's table: by bin, the cut, the epochs dropped, w, the
    PIT's KS, the held-out log L of the refit (a column integrated flat changes the contrasts the restricted
    likelihood is over, so the steps compare by var z, not log L); the CCD sample's periodic stars against the cut)."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    v2 = [json.loads((support.DATA / "runs" / NOISE_V5_STAR_V2 / "star-fit" / f"star_fit_{b:04d}.json").read_text())
          for b in range(10)]
    v3 = [_v3_bin(b) for b in range(10)]
    sp = [_v3_bin(b, "star-fit-spread") for b in range(10)]
    inj = [_v3_bin(b, "star-inject", "star_inject") for b in range(10)]
    per = [_v3_bin(b, "periods", "periods") for b in range(10)]
    att = noise_v3_attribution()
    L = np.asarray(npt.LAG_EDGES)

    def vz(h):
        return [None if v is None else float(v) for v in h["by_lag"]["one"]["var_z"]]
    keep = [k for k in range(len(L) - 1) if any(vz(d["held_out"])[k] is not None for d in v3)]

    def lagtxt(x):
        return f"{x * 24:g}\\,h" if x < 1 else f"{x:g}\\,d"
    lag_labels = [f"{lagtxt(L[k])}--{lagtxt(L[k + 1])}" for k in keep]
    labels = [f"{d['g_range'][0]:g}--{d['g_range'][1]:g}" for d in v3]
    m2 = [[vz(d["held_out"])[k] for k in keep] for d in v2]
    m3 = [[vz(d["held_out"])[k] for k in keep] for d in v3]
    day = [k for k in keep if V3_DAY[0] <= L[k] < V3_DAY[1]]
    long_ = [k for k in keep if L[k] >= V3_DAY[1]]

    def mean_at(h, ks):
        v = [vz(h)[k] for k in ks if vz(h)[k] is not None]
        return float(np.mean(v))
    steps = [(lab, [a[key] for a in att]) for key, lab, _ in V3_STEPS] + [("v3: refitted", [d["held_out"] for d in v3])]
    G = np.arange(10)
    with ps.style():
        fig, axes = plt.subplots(2, 1, figsize=(ps.WIDTH, 7.6), sharex=True)
        for ax, rows, title in ((axes[0], m2, "v2"), (axes[1], m3, "v3")):
            im = _var_u_map(ax, rows, labels, lag_labels, title)
            ax.set_ylabel("$G$ [mag]")
            fig.colorbar(im, ax=ax, label="held-out var $z$")
        axes[1].set_xlabel("time between epochs")
        ps.save(fig, "vtr01_heldout_v2_v3.pdf", write)
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6), sharey=True)
        cols = [ps.COLOURS[k % len(ps.COLOURS)] for k in (3, 1, 2, 4, 0)]
        for (lab, hs), c, mk in zip(steps, cols, "osD^v", strict=True):
            for ax, ks in ((axes[0], day), (axes[1], long_)):
                ax.plot(G, [mean_at(h, ks) for h in hs], marker=mk, ms=5, color=c, label=lab,
                        lw=2.0 if lab.startswith("v3") or lab == "v2" else 1.0)
        for ax, title in ((axes[0], "0.3--3\\,d"), (axes[1], "3\\,d and longer")):
            ax.axhspan(0.9, 1.1, color="0.9", zorder=0)
            ax.axhline(1.0, color="0.5", lw=0.8)
            ax.set_xticks(G, labels, rotation=60, ha="right", fontsize=8)
            ax.set(xlabel="$G$ [mag]", title=title)
        axes[0].set_ylabel("held-out var $z$")
        axes[0].legend(frameon=False, fontsize=8, loc="upper right")
        fig.tight_layout()
        ps.save(fig, "vtr02_what_did_it.pdf", write)

    C = np.load(ROT_PERIODS)
    periodic = C["fap"] < ROT_FAP
    sid = np.concatenate([p["source_id"] for p in per])
    flag = dict(zip(sid.tolist(), np.concatenate([p["periodic"] for p in per]).tolist(), strict=True))
    tested = np.array([s in flag for s in C["source_id"].tolist()])
    caught = [flag[s] for s in C["source_id"][tested & periodic].tolist()]
    false = [flag[s] for s in C["source_id"][tested & ~periodic].tolist()]
    ccd_p = C["period"][tested & periodic]

    def num(x, f=".0f"):
        return f"{x:,{f}}".replace(",", "\\,")
    nums = {}
    for w, b in zip("ABCDEFGHIJ", range(10), strict=True):
        d2, d3 = v2[b], v3[b]
        nums.update({f"vtr{w}G": labels[b], f"vtr{w}Periodic": str(d3["periodic"]),
                     f"vtr{w}RatioDropped": num(d3["ratio_dropped"]),
                     f"vtr{w}Wtwo": f"{d2['fit']['w']:.3f}", f"vtr{w}Wthree": f"{d3['fit']['w']:.3f}",
                     f"vtr{w}KsTwo": f"{d2['held_out']['ks']:.3f}", f"vtr{w}KsThree": f"{d3['held_out']['ks']:.3f}",
                     f"vtr{w}KsCrit": f"{d3['held_out']['ks_critical_5pc']:.3f}",
                     f"vtr{w}DayTwo": f"{mean_at(d2['held_out'], day):.2f}",
                     f"vtr{w}DayThree": f"{mean_at(d3['held_out'], day):.2f}",
                     f"vtr{w}LlRefit": num(d3["held_out"]["loglike"] - d3["held_out_start"]["loglike"])})

    def rng_(xs, f=".2f"):
        return f"{min(xs):{f}}", f"{max(xs):{f}}"
    mid = [b for b in range(10) if 10.8 <= v3[b]["g_range"][0] < 12.0]
    faint = [b for b in range(10) if v3[b]["g_range"][0] >= 12.0]
    worst = [max(abs(x - 1) for x in r if x is not None) for r in m3]
    pull = {k: [(i["fit"]["values"][k] - i["truth"][k]) / i["fit"]["errors"][k] for i in inj
                if i["fit"]["errors"].get(k) and k in i["truth"]] for k in inj[0]["fit"]["errors"]}
    pull = {k: v for k, v in pull.items() if len(v) >= 7}
    for key, nm in (("DayTwo", [mean_at(v2[b]["held_out"], day) for b in mid]),
                    ("DayThree", [mean_at(v3[b]["held_out"], day) for b in mid]),
                    ("DayPeriods", [mean_at(att[b]["periods"], day) for b in mid]),
                    ("DayRatio", [mean_at(att[b]["ratio"], day) for b in mid]),
                    ("DayColumn", [mean_at(att[b]["saturation"], day) for b in mid]),
                    ("LongColumn", [mean_at(att[b]["saturation"], long_) for b in range(10)]),
                    ("LongThree", [mean_at(v3[b]["held_out"], long_) for b in range(10)]),
                    ("WtwoFaint", [v2[b]["fit"]["w"] for b in faint]),
                    ("WthreeFaint", [v3[b]["fit"]["w"] for b in faint]),
                    ("TauW", [s["fit"]["tau_w"] for s in sp]),
                    ("DrawsAbove", [100 * float(np.mean(p["f_null"] > p["f_cut"])) for p in per]),
                    ("PullMean", [float(np.mean(v)) for v in pull.values()]),
                    ("PullSd", [float(np.std(v)) for v in pull.values()])):
        nums[f"vtr{key}Lo"], nums[f"vtr{key}Hi"] = rng_(nm)
    nums["vtrPeriodicShareLo"], nums["vtrPeriodicShareHi"] = rng_([100 * float(np.mean(p["periodic"])) for p in per], ".1f")
    gain_start = [d["held_out"]["loglike"] - d["held_out_start"]["loglike"] for d in v3]
    gain_pairs = [d["held_out"]["loglike"] - d["held_out_pairs_theta"]["loglike"] for d in v3]
    gain_spread = [s["held_out"]["loglike"] - d["held_out"]["loglike"] for s, d in zip(sp, v3, strict=True)]
    nums.update({"vtrWorstLo": f"{min(worst):.2f}", "vtrWorstHi": f"{max(worst):.2f}",
                 "vtrWorstTwoHi": f"{max(max(abs(x - 1) for x in r if x is not None) for r in m2):.2f}",
                 "vtrKsFail": str(sum(d["held_out"]["ks"] > d["held_out"]["ks_critical_5pc"] for d in v3)),
                 "vtrKsFailTwo": str(sum(d["held_out"]["ks"] > d["held_out"]["ks_critical_5pc"] for d in v2)),
                 "vtrWover": str(sum(d["fit"]["w"] > 0.05 for d in v3)),
                 "vtrGainStartLo": num(min(gain_start)), "vtrGainStartHi": num(max(gain_start)),
                 "vtrGainPairsLo": num(min(gain_pairs)), "vtrGainPairsHi": num(max(gain_pairs)),
                 "vtrGainSpreadFaintLo": num(min(gain_spread[b] for b in faint)),
                 "vtrGainSpreadFaintHi": num(max(gain_spread[b] for b in faint)),
                 "vtrCcdTested": str(int((tested & periodic).sum())), "vtrCcdCaught": str(int(sum(caught))),
                 "vtrCcdQuiet": str(len(false)), "vtrCcdQuietCaught": str(int(sum(false))),
                 "vtrCcdPeriodMedian": f"{np.median(ccd_p):.0f}",
                 "vtrEllWLo": f"{min(d['fit']['theta']['ell_w'] for d in v3):.0f}",
                 "vtrEllWHi": f"{max(d['fit']['theta']['ell_w'] for d in v3):.0f}",
                 "vtrKappaWLo": f"{1e3 * min(d['fit']['theta']['kappa_w'] for d in v3):.2f}",
                 "vtrKappaWHi": f"{1e3 * max(d['fit']['theta']['kappa_w'] for d in v3):.2f}",
                 "vtrPeriodicAll": num(sum(d["periodic"] for d in v3)),
                 "vtrRatioDroppedAll": num(sum(d["ratio_dropped"] for d in v3))})
    if write:
        support.replace_numbers("vtr", nums)
    return nums


WEEKS_EXCESS = support.DATA / "runs" / "weeks-excess-local"   # the slow excess by lag and colour (laptop, cached)


def _v4_bin(b: int, stage: str = "star-fit", name: str = "star_fit", tag: str = "") -> dict:
    return json.loads((support.DATA / "runs" / NOISE_V5_STAR_V4 / stage / f"{name}_{b:04d}{tag}.json").read_text())


def weeks_excess(bins=range(10), recompute: bool = False, per_bin: int = 40) -> list:
    """The slow part of the quiet stars' noise measured directly (DR4 book, "What the weeks term is"): for each held-out
    star of v3's sample (its cuts, periods and columns; the stars v3 put in its outlier class, r_k ≥ ½, out), pairs of epochs by lag (``noise_parts.star_pairs_v3``,
    ``per_bin`` a lag bin), the window's and saturation's parts taken out, and each pair's d² less its variance under
    v3's θ without the slow terms (κ_W = D = 0): the excess E(τ) = ⟨d² − V_fast⟩, which a white noise would keep at 0 and
    the weeks term and the drift make 2κ_W²(1 − e^{−τ/ℓ_W}) + 2Dτ. By BP − RP third (v4's colour stage's edges), with
    the stars' bootstrap error. Laptop, ~1 min a bin; cached in ``WEEKS_EXCESS``."""
    from types import SimpleNamespace

    from gaia_asteroseismology.star_inference import noise_parts as npt
    from gaia_asteroseismology.star_inference import noise_star_fit as nsf
    cfg = next(st.config for st in noise_v5_star_v3_run().stages if st.name == "star-fit")
    edges = [float(v) for v in cfg["g_edges"].split(",")]
    ctx = SimpleNamespace(output_root=str(support.DATA / "runs" / "x"))
    L = np.asarray(npt.LAG_EDGES)
    out = []
    for b in bins:
        path = WEEKS_EXCESS / f"bin_{b:04d}.json"
        if path.exists() and not recompute:
            out.append(json.loads(path.read_text()))
            continue
        v3 = _v3_bin(b)
        theta = v3["fit"]["theta"]
        fast = {**theta, "kappa_w": 0.0, "drift": 0.0}
        cedges = _v4_bin(b, "star-fit-colour", tag="_colour0")["colour_edges"]
        run = NOISE_V5_STAR_V3_R1 if str(b) in V3_R1_BINS.split(",") else NOISE_V5_STAR_V3
        halves = nv3_cut._quiet_stars(ctx, cfg["epochs"], cfg["flags"], cfg["sources"], cfg["instrument"],
                                      edges[b], edges[b + 1], nv3_cut.MAX_COLOUR, nv3_cut.MIN_COLOUR,
                                      nv3_cut.EVOLVED_MARGIN, nv3_cut.HELD_OUT, 4000, cfg["windows"], 30,
                                      cfg["labels"], cfg["max_teff"], True, True, V3_MAX_RATIO,
                                      f"{run}/periods/periods_{b:04d}.npz", {})
        rng = np.random.default_rng(b)
        outlier = {int(i) for i, r in zip(v3["source_id"], v3["star_r"], strict=True) if r >= 0.5}
        n_all = len(halves[1])
        halves[1] = [s for s in halves[1] if s["source_id"] not in outlier]   # the outlier class out, as v3's pairs
        third = np.digitize([s["bp_rp"] for s in halves[1]], cedges)
        sums = np.zeros((len(halves[1]), len(L) - 1))
        counts = np.zeros_like(sums)
        for k, s in enumerate(halves[1]):
            P = npt.star_pairs_v3(np.asarray(s["t"]), nsf._columns_corrected(s), np.asarray(s["sigma"]), rng,
                                  per_bin=per_bin, fov=np.asarray(s["fov"]))
            ex = P["d"] ** 2 - npt.pair_variance(fast, P)
            lb = np.digitize(P["lag"], L) - 1
            ok = (lb >= 0) & (lb < len(L) - 1)
            np.add.at(sums[k], lb[ok], ex[ok])
            np.add.at(counts[k], lb[ok], 1)
        row = {"bin": b, "g_range": edges[b:b + 2], "colour_edges": cedges, "lag_edges": L.tolist(),
               "outliers_out": n_all - len(halves[1]),
               "theta": {k: theta[k] for k in ("kappa_w", "ell_w", "drift")}, "thirds": []}
        for c in range(4):                      # 0–2 the thirds, 3 every star
            sel = np.ones(third.size, bool) if c == 3 else third == c
            S, N = sums[sel], counts[sel]
            mean = S.sum(0) / np.maximum(N.sum(0), 1)
            boot = []
            for _ in range(200):
                i = rng.integers(0, sel.sum(), sel.sum())
                boot.append(S[i].sum(0) / np.maximum(N[i].sum(0), 1))
            row["thirds"].append({"stars": int(sel.sum()), "excess": mean.tolist(),
                                  "error": np.std(boot, axis=0).tolist(), "pairs": N.sum(0).astype(int).tolist()})
        WEEKS_EXCESS.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
        out.append(row)
    return out


WEEKS_PANELS = (0, 3, 5, 6, 7, 9)     # G bins shown in wkt01


def noise_v5_star_v4_figures(write: bool = True) -> dict:
    """The per-star fit v4 read, and the weeks term from first principles (DR4 book, "The per-star fit v4, and what the
    weeks term is"; Alexandre, 2026-12-11: "add two sections describing these results in detail … for the weeks term I
    am somewhat confused about this colour dependence … I still don't understand why this term even exists"). wkt01:
    the slow excess measured from the held-out pairs (``weeks_excess``), by lag, in BP − RP thirds, for six G bins, with
    v3's weeks term and drift. wkt02: κ_W and ℓ_W by colour third against G (v4's colour stage), and the margin band's
    thirds. vfo01: held-out var z by G and lag, v3 and v4. Numbers ``wkt`` and ``vfo``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    ex = weeks_excess()
    v3 = [_v3_bin(b) for b in range(10)]
    v4 = [_v4_bin(b) for b in range(10)]
    col = [[_v4_bin(b, "star-fit-colour", tag=f"_colour{c}") for c in range(3)] for b in range(10)]
    mar = [json.loads(p.read_text()) for p in sorted((support.DATA / "runs" / NOISE_V5_STAR_V4 / "star-fit-margin")
                                                    .glob("star_fit_*.json"))]
    L = np.asarray(npt.LAG_EDGES)
    mid = np.sqrt(L[:-1] * L[1:])
    labels = [f"{d['g_range'][0]:g}--{d['g_range'][1]:g}" for d in v3]
    G = np.array([np.mean(d["g_range"]) for d in v3])
    third_c = [ps.COLOURS[0], "0.45", ps.COLOURS[3]]
    third_l = ["bluest third", "middle third", "reddest third"]

    def vz(h):
        return [None if v is None else float(v) for v in h["by_lag"]["lam_post"]["var_z"]]
    keep = [k for k in range(len(L) - 1) if any(vz(d["held_out"])[k] is not None for d in v4)]

    def lagtxt(x):
        return f"{x * 24:g}\\,h" if x < 1 else f"{x:g}\\,d"
    lag_labels = [f"{lagtxt(L[k])}--{lagtxt(L[k + 1])}" for k in keep]
    if write:
        with ps.style():
            fig, axes = plt.subplots(2, 3, figsize=(ps.WIDTH, ps.WIDTH * 0.62), sharex=True)
            tt = np.geomspace(0.05, 3000, 200)
            for ax, b in zip(axes.flat, WEEKS_PANELS, strict=True):
                r = ex[b]
                for c in range(3):
                    t = r["thirds"][c]
                    y, e = 1e6 * np.array(t["excess"]), 1e6 * np.array(t["error"])
                    ok = np.array(t["pairs"]) >= 200
                    ax.errorbar(mid[ok] * (0.92 + 0.08 * c), y[ok], e[ok], color=third_c[c], marker="o", ms=3.5,
                                lw=1.2, capsize=0, label=third_l[c])
                th = r["theta"]
                model = 2 * th["kappa_w"] ** 2 * (1 - np.exp(-tt / th["ell_w"])) + 2 * th["drift"] * tt
                ax.plot(tt, 1e6 * model, color="k", lw=1.5, ls="--", label="v3's weeks term and drift")
                ax.axhline(0, color="0.6", lw=0.8)
                ax.set_xscale("log")
                ax.set_title(f"$G$ {labels[b]}", fontsize=11)
            for ax in axes[-1]:
                ax.set_xlabel("time between epochs [d]")
            for ax in axes[:, 0]:
                ax.set_ylabel("excess variance [ppt$^2$]")
            axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
            fig.tight_layout()
            ps.save(fig, "wkt01_slow_excess_by_colour.pdf", write)

            fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
            for c in range(3):
                kw = [1e3 * col[b][c]["fit"]["values"]["kappa_w"] for b in range(10)]
                kwe = [1e3 * (col[b][c]["fit"]["errors"]["kappa_w"] or 0) for b in range(10)]
                lw_ = [col[b][c]["fit"]["values"]["ell_w"] for b in range(10)]
                lwe = [col[b][c]["fit"]["errors"]["ell_w"] or 0 for b in range(10)]
                axes[0].errorbar(G + 0.03 * (c - 1), kw, kwe, color=third_c[c], marker="o", ms=4, lw=1.5,
                                 label=third_l[c])
                axes[1].errorbar(G + 0.03 * (c - 1), lw_, lwe, color=third_c[c], marker="o", ms=4, lw=1.5)
                mg = [np.mean(m["g_range"]) for m in mar]
                axes[0].plot(mg, [1e3 * m["colour_third_fits"][c]["fit"]["values"]["kappa_w"] for m in mar],
                             color=third_c[c], marker="s", mfc="none", ls=":", ms=5,
                             label="0.5--1 mag above the main sequence" if c == 1 else None)
            for ax in axes:
                ax.axvline(13.0, color="0.6", lw=0.8, ls=":")
                ax.set_xlabel("$G$ [mag]")
            axes[0].set_ylabel("weeks term $\\kappa_W$ [ppt]")
            axes[1].set(ylabel="its memory $\\ell_W$ [d]", ylim=(0, 60))
            axes[0].legend(frameon=False, fontsize=8, loc="upper left")
            fig.tight_layout()
            ps.save(fig, "wkt02_weeks_term_by_colour.pdf", write)

            fig, axes = plt.subplots(2, 1, figsize=(ps.WIDTH, ps.WIDTH * 0.95), sharex=True)
            for ax, rows, title in ((axes[0], [[vz(d["held_out"])[k] for k in keep] for d in v3], "v3"),
                                    (axes[1], [[vz(d["held_out"])[k] for k in keep] for d in v4],
                                     "v4: v3 and the day-scale saturation term")):
                im = _var_u_map(ax, rows, labels, lag_labels, title)
                ax.set_ylabel("$G$ [mag]")
                fig.colorbar(im, ax=ax, label="held-out var $z$")
            axes[1].set_xlabel("time between epochs")
            ps.save(fig, "vfo01_heldout_v3_v4.pdf", write)

    day = [k for k in keep if V3_DAY[0] <= L[k] < V3_DAY[1]]

    def mean_at(h, ks):
        v = [vz(h)[k] for k in ks if vz(h)[k] is not None]
        return float(np.mean(v)) if v else float("nan")
    nums = {}
    for w, b in zip("ABCDEFGHIJ", range(10), strict=True):
        d, th = v4[b], v4[b]["fit"]["theta"]
        kw = [1e3 * col[b][c]["fit"]["values"]["kappa_w"] for c in range(3)]
        nums.update({f"vfo{w}G": labels[b], f"vfo{w}KappaS": f"{1e3 * th['kappa_s']:.2f}",
                     f"vfo{w}EllS": f"{th['ell_s']:.2g}", f"vfo{w}DayThree": f"{mean_at(v3[b]['held_out'], day):.2f}",
                     f"vfo{w}DayFour": f"{mean_at(d['held_out'], day):.2f}",
                     f"vfo{w}Gain": f"{d['held_out']['loglike'] - d['held_out_start']['loglike']:.0f}",
                     f"vfo{w}Ks": f"{d['held_out']['ks']:.3f}", f"vfo{w}KsCrit": f"{d['held_out']['ks_critical_5pc']:.3f}",
                     f"vfo{w}W": f"{d['fit']['w']:.3f}",
                     f"vfo{w}Blue": f"{kw[0]:.2f}", f"vfo{w}Mid": f"{kw[1]:.2f}", f"vfo{w}Red": f"{kw[2]:.2f}",
                     f"vfo{w}Rise": f"{100 * (kw[2] / kw[0] - 1):+.0f}",
                     f"vfo{w}EllBlue": f"{col[b][0]['fit']['values']['ell_w']:.0f}",
                     f"vfo{w}EllRed": f"{col[b][2]['fit']['values']['ell_w']:.0f}",
                     f"vfo{w}Edges": f"{ex[b]['colour_edges'][0]:.2f}, {ex[b]['colour_edges'][1]:.2f}"})
    at_bound = sum(bool(d["fit"]["at_bound"].get("ell_s")) for d in v4)
    faint = [b for b in range(10) if v4[b]["g_range"][0] >= 12.85]
    gains = [v4[b]["held_out"]["loglike"] - v4[b]["held_out_start"]["loglike"] for b in range(10)]
    mid_b = [b for b in range(10) if 10.8 <= v4[b]["g_range"][0] < 12.0]
    rise = [kw for kw in [100 * (col[b][2]["fit"]["values"]["kappa_w"] / col[b][0]["fit"]["values"]["kappa_w"] - 1)
                          for b in range(10)]]
    inj = [_v4_bin(b, "star-inject", "star_inject") for b in range(10)]
    ps_k = [(i["fit"]["values"]["kappa_s"] - i["truth"]["kappa_s"]) / i["fit"]["errors"]["kappa_s"] for i in inj
            if i["fit"]["errors"].get("kappa_s")]
    # the measured excess at 30–300 d, every star, and the blue → red ratio there
    longk = [k for k in range(len(L) - 1) if 30 <= L[k] < 300]
    lt = [[float(np.mean([r["thirds"][c]["excess"][k] for k in longk])) for c in range(4)] for r in ex]
    shortk = [k for k in range(len(L) - 1) if L[k] < 0.3 and ex[0]["thirds"][3]["pairs"][k] >= 200]
    st = [float(np.mean([r["thirds"][3]["excess"][k] for k in shortk])) for r in ex]
    nums.update({"vfoEllSBound": str(at_bound), "vfoGainFaintLo": f"{min(gains[b] for b in faint):.0f}",
                 "vfoGainFaintHi": f"{max(gains[b] for b in faint):.0f}",
                 "vfoGainLo": f"{min(gains):.0f}", "vfoGainHi": f"{max(gains):.0f}",
                 "vfoDayFourLo": f"{min(mean_at(v4[b]['held_out'], day) for b in mid_b):.2f}",
                 "vfoDayFourHi": f"{max(mean_at(v4[b]['held_out'], day) for b in mid_b):.2f}",
                 "vfoKsFail": str(sum(d["held_out"]["ks"] > max(d["held_out"]["ks_critical_5pc"], 0.03) for d in v4)),
                 "vfoWover": str(sum(d["fit"]["w"] > 0.05 for d in v4)),
                 "vfoPullKappaSSd": f"{np.std(ps_k):.1f}", "vfoPullKappaSMax": f"{max(ps_k, key=abs):+.1f}",
                 "vfoRiseLo": f"{min(rise[3:8]):.0f}", "vfoRiseHi": f"{max(rise[3:8]):.0f}",
                 "vfoRiseFaintLo": f"{min(rise[8:]):+.0f}", "vfoRiseFaintHi": f"{max(rise[8:]):+.0f}",
                 "wktLongLo": f"{1e6 * min(r[3] for r in lt[:8]):.2f}", "wktLongHi": f"{1e6 * max(r[3] for r in lt[:8]):.2f}",
                 "wktLongFaintLo": f"{1e6 * min(r[3] for r in lt[8:]):.2f}",
                 "wktLongFaintHi": f"{1e6 * max(r[3] for r in lt[8:]):.2f}",
                 "wktShortAbs": f"{1e6 * max(abs(x) for x in st):.2f}",
                 "wktRedBlueLo": f"{min(r[2] / r[0] for r in lt[3:8]):.1f}",
                 "wktRedBlueHi": f"{max(r[2] / r[0] for r in lt[3:8]):.1f}",
                 "wktStars": f"{sum(r['thirds'][3]['stars'] for r in ex):,}".replace(",", "\\,")})
    if write:
        support.replace_numbers("vfo", {k: v for k, v in nums.items() if k.startswith("vfo")})
        support.replace_numbers("wkt", {k: v for k, v in nums.items() if k.startswith("wkt")})
    return nums


def _run_bins(run: str, stage: str, pattern: str = "bin_*.json") -> list:
    """A cluster run's per-bin JSON files of one stage, in bin order."""
    return [json.loads(f.read_text()) for f in sorted((support.DATA / "runs" / run / stage).glob(pattern))]


RVF_RANGE = (0.75, 1.25)      # rvf01–02's colour scale for var u


def _var_u_map(ax, rows, labels, lag_labels, title):
    """One G × lag grid of held-out var u, each cell's value written in it (None: no pairs, left blank)."""
    a = np.array([[np.nan if x is None else x for x in r] for r in rows], float)
    im = ax.imshow(a, cmap="RdBu_r", vmin=RVF_RANGE[0], vmax=RVF_RANGE[1], aspect="auto", origin="lower")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if np.isfinite(a[i, j]):
                far = abs(a[i, j] - 1) > 0.15
                ax.text(j, i, f"{a[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if far else "black", fontweight="bold" if far else "normal")
    ax.set_xticks(range(len(lag_labels)), lag_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title(title, fontsize=10)
    return im


def noise_refit_v5_figures(write: bool = True) -> dict:
    """The quiet refit v5 read (``NOISE_REFIT_V5``; DR4 book, "The refit v5"; Alexandre, 2026-12-09: "I want to see the
    variance on the held out set for all G bins and all lags bin for this new model"), beside v4's final read
    (``NOISE_REFIT_V4``). rvf01: held-out var u, every G bin × every lag bin, all pairs, under v5 (the main model:
    v5r at G 10.8–11.6). rvf02: the same for the pairs with an epoch before 2015-06, under v3 and under v5. rvf03:
    against G, the early term's amplitudes and memory, and v5's drift beside v3's on the epochs from 2015-06
    (``dr4-noise-refit-v4-v0``'s quiet-v4-cut). rvf04: as rvf02 for the pairs of later epochs only (Alexandre,
    2026-12-09: "add the late pairs panel", since the all-pairs map looks like v3's). Numbers ``rvf``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    q5 = _run_bins(NOISE_REFIT_V5, "quiet-v5")
    i5 = _run_bins(NOISE_REFIT_V5, "inject-v5", "inject_*.json")
    q4 = _run_bins(NOISE_REFIT_V4, "quiet-v4")
    c4 = _run_bins(NOISE_REFIT_V4, "quiet-v4-cut")
    L = np.asarray(npt.LAG_EDGES)
    keep = [k for k in range(len(L) - 1)
            if any(d["heldout"][d["main"]]["gaussianised"]["var_z"][k] is not None for d in q5)]

    def lagtxt(x):
        return f"{x * 24:g}\\,h" if x < 1 else f"{x:g}\\,d"
    lag_labels = [f"{lagtxt(L[k])}--{lagtxt(L[k + 1])}" for k in keep]
    labels = [f"{d['g_range'][0]:g}--{d['g_range'][1]:g}" for d in q5]

    def early(d, m, span="early"):
        return [None if (c := d["by_period"][m][span][k]) is None or c.get("pairs", 0) < 50 else c["var_z"]
                for k in keep]
    allp = [[d["heldout"][d["main"]]["gaussianised"]["var_z"][k] for k in keep] for d in q5]
    e5 = [early(d, d["main"]) for d in q5]
    e3 = [early(d, "v3") for d in q5]
    l5 = [early(d, d["main"], "late") for d in q5]
    l3 = [early(d, "v3", "late") for d in q5]
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 4.2))
        im = _var_u_map(ax, allp, labels, lag_labels, "")
        ax.set(xlabel="time between epochs", ylabel="$G$ [mag]")
        fig.colorbar(im, ax=ax, label="held-out var $u$")
        fig.tight_layout()
        ps.save(fig, "rvf01_heldout_all_pairs.pdf", write)
        fig, axes = plt.subplots(2, 1, figsize=(ps.WIDTH, 7.6), sharex=True)
        for ax, rows, title in ((axes[0], e3, "v3: the drift alone"),
                                (axes[1], e5, "v5: the drift and the early term")):
            im = _var_u_map(ax, rows, labels, lag_labels, title)
            ax.set_ylabel("$G$ [mag]")
            fig.colorbar(im, ax=ax, label="held-out var $u$")
        axes[1].set_xlabel("time between epochs")
        ps.save(fig, "rvf02_heldout_early_pairs.pdf", write)
        fig, axes = plt.subplots(2, 1, figsize=(ps.WIDTH, 7.6), sharex=True)
        for ax, rows, title in ((axes[0], l3, "v3: the drift alone"),
                                (axes[1], l5, "v5: the drift and the early term")):
            im = _var_u_map(ax, rows, labels, lag_labels, title)
            ax.set_ylabel("$G$ [mag]")
            fig.colorbar(im, ax=ax, label="held-out var $u$")
        axes[1].set_xlabel("time between epochs")
        ps.save(fig, "rvf04_heldout_later_pairs.pdf", write)
        G = np.array([np.mean(d["g_range"]) for d in q5])
        par = [d["parts"][d["main"]] for d in q5]
        err = [d["errors"] for d in q5]
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.0))
        for key, lab, col, mk in (("kappa_e1", "before 2014-09", ps.COLOURS[3], "o"),
                                  ("kappa_e2", "2014-09 to 2015-06", ps.COLOURS[1], "s")):
            axes[0].errorbar(G, [1e3 * p[key] for p in par], [1e3 * e[key] for e in err], fmt=mk, ms=5, color=col,
                             label=lab)
        axes[0].set(xlabel="$G$ [mag]", ylabel="early term's rms [ppt]", ylim=(0, None))
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].errorbar(G, [p["ell_e"] for p in par], [e["ell_e"] for e in err], fmt="o", ms=5, color=ps.COLOURS[0])
        axes[1].set(xlabel="$G$ [mag]", ylabel="its memory [d]", yscale="log")
        axes[2].errorbar(G - 0.03, [1e9 * p["drift"] for p in par], [1e9 * e["drift"] for e in err], fmt="o", ms=5,
                         color=ps.COLOURS[0], label="v5, every epoch")
        axes[2].plot(G + 0.03, [1e9 * c["parts"]["v3"]["drift"] for c in c4], "s", ms=5, mfc="none",
                     color=ps.COLOURS[3], label="v3, from 2015-06")
        axes[2].set(xlabel="$G$ [mag]", ylabel="drift [ppt$^2$ per 1000\\,d]", ylim=(0, None))
        axes[2].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        ps.save(fig, "rvf03_early_term_and_drift.pdf", write)

    def num(x, f=".0f"):
        return f"{x:,{f}}".replace(",", "\\,")
    nums = {}
    for w, d, c, d4 in zip("ABCDEFGHIJ", q5, c4, q4, strict=True):
        p, e = d["parts"][d["main"]], d["errors"]
        nums.update({f"rvf{w}G": labels["ABCDEFGHIJ".index(w)].replace("--", "--"),
                     f"rvf{w}KeOne": f"{1e3 * p['kappa_e1']:.2f}", f"rvf{w}KeOneErr": f"{1e3 * e['kappa_e1']:.2f}",
                     f"rvf{w}KeTwo": f"{1e3 * p['kappa_e2']:.2f}", f"rvf{w}KeTwoErr": f"{1e3 * e['kappa_e2']:.2f}",
                     f"rvf{w}EllE": f"{p['ell_e']:.0f}", f"rvf{w}EllEErr": f"{e['ell_e']:.0f}",
                     f"rvf{w}Drift": f"{1e9 * p['drift']:.2f}", f"rvf{w}DriftErr": f"{1e9 * e['drift']:.2f}",
                     f"rvf{w}DriftCut": f"{1e9 * c['parts']['v3']['drift']:.2f}",
                     f"rvf{w}NllVthree": num(d["parts"]["v3"]["nll"] - d["parts"]["v5"]["nll"]),
                     f"rvf{w}NllVfour": num(d4["parts"]["v4"]["nll"] - d["parts"]["v5"]["nll"])})
    day = [j for j, k in enumerate(keep) if L[k] >= 3.0]
    e5d = [x for r in e5 for j, x in enumerate(r) if j in day and x is not None]
    e3l = [x for r in e3 for j, x in enumerate(r) if L[keep[j]] >= 30 and x is not None]
    flat5 = [x for r in e5 for x in r if x is not None]
    out = [x for x in flat5 if abs(x - 1) > 0.15]
    ke1 = [1e3 * d["parts"][d["main"]]["kappa_e1"] for d in q5]
    ke2 = [1e3 * d["parts"][d["main"]]["kappa_e2"] for d in q5]
    dr5 = [1e9 * d["parts"][d["main"]]["drift"] for d in q5]
    drc = [1e9 * c["parts"]["v3"]["drift"] for c in c4]
    g3 = [d["parts"]["v3"]["nll"] - d["parts"]["v5"]["nll"] for d in q5]
    g4 = [d4["parts"]["v4"]["nll"] - d["parts"]["v5"]["nll"] for d, d4 in zip(q5, q4, strict=True)]
    terms = ("kappa_e1", "kappa_e2", "drift", "s", "kappa_w", "tau_o")
    dev = max(abs(i["fit"][k] / i["truth"][k] - 1) for i in i5 for k in terms)
    dev_e = max(abs(i["fit"]["ell_e"] / i["truth"]["ell_e"] - 1) for i in i5)
    ll4 = [d["parts"]["v4"]["ell_l"] for d in q4]
    llc = [c["parts"]["v4"]["ell_l"] for c in c4]
    gv4 = [d["parts"]["v3"]["nll"] - d["parts"]["v4"]["nll"] for d in q4]
    gc4 = [c["parts"]["v3"]["nll"] - c["parts"]["v4"]["nll"] for c in c4]
    e4 = [x for d in q4 for x in early(d, "v4") if x is not None]
    e14 = [1e3 * d["parts"][d["main"]]["early_1"] for d in q4]
    nums.update({
        "rvfEarlyDayLo": f"{min(e5d):.2f}", "rvfEarlyDayHi": f"{max(e5d):.2f}",
        "rvfEarlyVthreeLongHi": f"{max(e3l):.2f}", "rvfEarlyOut": str(len(out)), "rvfEarlyCells": str(len(flat5)),
        "rvfKeOneLo": f"{min(ke1):.2f}", "rvfKeOneHi": f"{max(ke1):.2f}",
        "rvfKeOneSqLo": f"{min(ke1) ** 2:.1f}", "rvfKeOneSqHi": f"{max(ke1) ** 2:.1f}",
        "rvfKeTwoLo": f"{min(ke2):.2f}", "rvfKeTwoHi": f"{max(ke2):.2f}",
        "rvfDriftLo": f"{min(dr5):.2f}", "rvfDriftHi": f"{max(dr5):.2f}",
        "rvfDriftCutLo": f"{min(drc):.2f}", "rvfDriftCutHi": f"{max(drc):.2f}",
        "rvfNllVthreeLo": num(min(g3)), "rvfNllVthreeHi": num(max(g3)),
        "rvfNllVfourLo": num(min(g4)), "rvfNllVfourHi": num(max(g4)),
        "rvfInjDevPct": f"{100 * dev:.0f}", "rvfInjEllEPct": f"{100 * dev_e:.0f}",
        "rvfMinutesHi": f"{max(d['seconds']['total'] for d in q5) / 60:.0f}",
        "rvfVfourEllLBound": str(sum(x >= 4000 for x in ll4)), "rvfVfourEllLCutBound": str(sum(x >= 4000 for x in llc)),
        "rvfVfourGainLo": num(min(gv4)), "rvfVfourGainHi": num(max(gv4)),
        "rvfVfourCutGainHi": num(max(gc4)),
        "rvfVfourEarlyLo": f"{min(e4):.2f}", "rvfVfourEarlyHi": f"{max(e4):.2f}",
        "rvfVfourEOneLo": f"{min(e14):.2f}", "rvfVfourEOneHi": f"{max(e14):.2f}",
        "rvfBins": str(len(q5))})
    thirty = [j for j, k in enumerate(keep) if L[k] >= 30.0]

    def cells(rows, cols):
        return [x for r in rows for j, x in enumerate(r) if j in cols and x is not None]

    def share(d, k):
        ne, nl = (d["by_period"]["v3"][sp][k] for sp in ("early", "late"))
        ne, nl = (0 if c is None else c["pairs"] for c in (ne, nl))
        return ne / (ne + nl) if ne + nl else np.nan
    sh_mid = [share(d, k) for d in q5 for k in keep if 10.0 <= L[k] < 100.0]
    sh_long = [share(d, k) for d in q5 for k in keep if L[k] >= 300.0]
    dv3 = [1e9 * d["parts"]["v3"]["drift"] for d in q5]
    nums.update({
        "rvfLateVthreeLo": f"{min(cells(l3, thirty)):.2f}", "rvfLateVthreeHi": f"{max(cells(l3, thirty)):.2f}",
        "rvfLateVfiveLo": f"{min(cells(l5, thirty)):.2f}", "rvfLateVfiveHi": f"{max(cells(l5, thirty)):.2f}",
        "rvfLateVthreeMed": f"{np.median(cells(l3, thirty)):.2f}", "rvfLateVfiveMed": f"{np.median(cells(l5, thirty)):.2f}",
        "rvfEarlyVthreeLongLo": f"{min(cells(e3, thirty)):.2f}",
        "rvfEarlyVfiveLongLo": f"{min(cells(e5, thirty)):.2f}", "rvfEarlyVfiveLongHi": f"{max(cells(e5, thirty)):.2f}",
        "rvfShareMidLo": f"{100 * np.nanmin(sh_mid):.0f}", "rvfShareMidHi": f"{100 * np.nanmax(sh_mid):.0f}",
        "rvfShareLongLo": f"{100 * np.nanmin(sh_long):.0f}", "rvfShareLongHi": f"{100 * np.nanmax(sh_long):.0f}",
        "rvfDriftVthreeLo": f"{min(dv3):.2f}", "rvfDriftVthreeHi": f"{max(dv3):.2f}",
        "rvfDriftDropPct": f"{100 * np.median(1 - np.array(dr5) / np.array(dv3)):.0f}"})
    if write:
        support.replace_numbers("rvf", nums)
    return nums


VSF_TWO_POP = 5.0     # c_o below this: the outlier class is a second population of stars, not outliers


def noise_v5_star_figures(write: bool = True) -> dict:
    """v5 as each star's likelihood, read (DR4 book, "v5 as each star's likelihood"; Alexandre, 2026-12-09: "can you
    create a section in the dr4 book about that, I am not sure I get it, now we completely crush the model v5 we built
    earlier?"): the calibration (``NOISE_V5_CALIBRATE``) and the per-star fit (``NOISE_V5_STAR``) beside the pair fit
    (``NOISE_REFIT_V5``). vsf01: the terms against G, the pair fit and the per-star fit. vsf02: the held-out
    Kolmogorov–Smirnov distance of the stars' probability integral transforms under the pair fit's terms and the
    per-star fit's, and the outlier class's share. vsf03: held-out var z by G and lag at each star's posterior scale.
    vsf04: two bins' transforms. Numbers ``vsf``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    fit = _run_bins(NOISE_V5_STAR, "star-fit", "star_fit_*.json")
    inj = _run_bins(NOISE_V5_STAR, "star-inject", "star_inject_*.json")
    cal = _run_bins(NOISE_V5_CALIBRATE, "calibrate", "calibrate_*.json")
    pair = _run_bins(NOISE_REFIT_V5, "quiet-v5")
    G = np.array([np.mean(d["g_range"]) for d in fit])
    labels = [f"{d['g_range'][0]:g}--{d['g_range'][1]:g}" for d in fit]
    L = np.asarray(npt.LAG_EDGES)
    keep = [k for k in range(len(L) - 1) if any(d["held_out"]["by_lag"]["lam_post"]["var_z"][k] is not None
                                                 for d in fit)]

    def lagtxt(x):
        return f"{x * 24:g}\\,h" if x < 1 else f"{x:g}\\,d"
    lag_labels = [f"{lagtxt(L[k])}--{lagtxt(L[k + 1])}" for k in keep]
    two = np.array([d["fit"]["values"]["c_out"] < VSF_TWO_POP for d in fit])
    with ps.style():
        fig, axes = plt.subplots(2, 3, figsize=(ps.WIDTH, 5.4), sharex=True)
        panels = (("s", 1.0, "error scale $s$"), ("j", 1e3, "jitter $j$ [ppt]"),
                  ("kappa_w", 1e3, "weeks term $\\kappa_W$ [ppt]"), ("tau_o", 1e3, "field offset $\\tau_o$ [ppt]"),
                  ("drift", 1e9, "drift [ppt$^2$ per 1000\\,d]"), ("kappa_e1", 1e3, "early term $\\kappa_{E1}$ [ppt]"))
        for ax, (k, f, lab) in zip(axes.flat, panels, strict=True):
            ax.errorbar(G - 0.03, [f * d["parts"][d["main"]][k] for d in pair],
                        [f * (d["errors"].get(k) or 0) for d in pair], fmt="s", ms=5, mfc="none",
                        color=ps.COLOURS[3], label="pairs")
            ax.errorbar(G + 0.03, [f * d["fit"]["values"][k] for d in fit],
                        [f * (d["fit"]["errors"][k] or 0) for d in fit], fmt="o", ms=5, color=ps.COLOURS[0],
                        label="each star")
            ax.set(ylabel=lab, ylim=(0, None))
        axes[0, 0].legend(frameon=False, fontsize=9)
        for ax in axes[1]:
            ax.set_xlabel("$G$ [mag]")
        fig.tight_layout()
        ps.save(fig, "vsf01_terms_pairs_and_stars.pdf", write)

        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2))
        axes[0].plot(G, [d["held_out_pairs_theta"]["ks"] for d in fit], "s", ms=6, mfc="none", color=ps.COLOURS[3],
                     label="pairs' terms")
        axes[0].plot(G, [d["held_out"]["ks"] for d in fit], "o", ms=6, color=ps.COLOURS[0], label="each star's fit")
        axes[0].plot(G, [d["held_out"]["ks_critical_5pc"] for d in fit], "_", ms=14, color="k",
                     label="5\\,\\% bar")
        axes[0].set(xlabel="$G$ [mag]", ylabel="held-out KS distance", yscale="log")
        axes[0].legend(frameon=False, fontsize=8)
        w = np.array([100 * d["fit"]["values"]["w"] for d in fit])
        axes[1].plot(G[two], w[two], "o", ms=7, color=ps.COLOURS[1], label="a second group ($\\times$2 variance)")
        axes[1].plot(G[~two], w[~two], "o", ms=7, mfc="none", color=ps.COLOURS[1], label="outliers")
        axes[1].set(xlabel="$G$ [mag]", ylabel="outlier class [\\% of stars]", ylim=(0, None))
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        ps.save(fig, "vsf02_pit_and_outliers.pdf", write)

        fig, ax = plt.subplots(figsize=(ps.WIDTH, 4.2))
        rows = [[d["held_out"]["by_lag"]["lam_post"]["var_z"][k] for k in keep] for d in fit]
        im = _var_u_map(ax, rows, labels, lag_labels, "")
        ax.set(xlabel="time between epochs", ylabel="$G$ [mag]")
        fig.colorbar(im, ax=ax, label="held-out var $z$")
        fig.tight_layout()
        ps.save(fig, "vsf03_heldout_var_z.pdf", write)

        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, b in zip(axes, (5, 8), strict=True):
            d = fit[b]
            for key, lab, col, ls in (("held_out_pairs_theta", "pairs' terms", ps.COLOURS[3], "--"),
                                      ("held_out", "each star's fit", ps.COLOURS[0], "-")):
                h = np.asarray(d[key]["pit_deciles"], float)
                ax.stairs(10 * h / h.sum(), np.linspace(0, 1, 11), color=col, ls=ls, lw=2, label=lab)
            ax.axhline(1, color="k", lw=0.8)
            ax.set(xlabel="the star's PIT", title=f"$G$ {labels[b]}")
        axes[0].set_ylabel("stars (1 = uniform)")
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        ps.save(fig, "vsf04_pit_two_bins.pdf", write)

    def rng_(xs, f=".2f"):
        return f"{min(xs):{f}}", f"{max(xs):{f}}"

    def num(x):
        return f"{x:,.0f}".replace(",", "\\,")
    nums = {}
    qmed = [np.median(d["star_q"]) for d in cal]
    q20 = [100 * np.mean(np.array(d["star_q"]) > 20) for d in cal]
    wide = [d["nu"] / (d["nu"] - 2) for d in cal]
    nums.update(dict(zip(("vsfCalQMedLo", "vsfCalQMedHi"), rng_(qmed), strict=True)))
    nums.update(dict(zip(("vsfCalOutLo", "vsfCalOutHi"), rng_(q20, ".1f"), strict=True)))
    nums.update(dict(zip(("vsfCalWideLo", "vsfCalWideHi"), rng_(wide, ".1f"), strict=True)))
    nums["vsfCalQMax"] = num(max(max(d["star_q"]) for d in cal))
    pulls = np.array([(d["fit"]["values"][k] - d["truth"][k]) / d["fit"]["errors"][k] for d in inj
                      for k in d["fit"]["free"] if d["fit"]["errors"][k] and k in d["truth"]])
    nums.update({"vsfInjPulls": str(pulls.size), "vsfInjMean": f"{pulls.mean() + 0.0:.2f}".replace("-0.00", "0.00"), "vsfInjSd": f"{pulls.std():.2f}",
                 "vsfInjOverTwo": str(int(np.sum(np.abs(pulls) > 2))),
                 "vsfInjExpect": f"{0.0455 * pulls.size:.0f}", "vsfInjOverThree": str(int(np.sum(np.abs(pulls) > 3)))})
    dl = [d["held_out"]["loglike"] - d["held_out_pairs_theta"]["loglike"] for d in fit]
    nums.update({"vsfDlogLLo": num(min(dl)), "vsfDlogLHi": num(max(dl))})
    nums.update(dict(zip(("vsfKsPairLo", "vsfKsPairHi"), rng_([d["held_out_pairs_theta"]["ks"] for d in fit], ".2f"),
                         strict=True)))
    nums.update(dict(zip(("vsfKsFitLo", "vsfKsFitHi"), rng_([d["held_out"]["ks"] for d in fit], ".3f"), strict=True)))
    ok = [d["held_out"]["ks"] < d["held_out"]["ks_critical_5pc"] for d in fit]
    nums["vsfPitPass"] = str(sum(ok))
    nums["vsfPitPassG"] = ", ".join(lab for lab, o in zip(labels, ok, strict=True) if o)
    nums["vsfBins"] = str(len(fit))
    vals = [d["fit"]["values"] for d in fit]
    nums.update(dict(zip(("vsfTwoWLo", "vsfTwoWHi"), rng_([100 * v["w"] for v, t in zip(vals, two, strict=True) if t],
                                                          ".0f"), strict=True)))
    nums.update(dict(zip(("vsfTwoCLo", "vsfTwoCHi"), rng_([v["c_out"] for v, t in zip(vals, two, strict=True) if t],
                                                          ".1f"), strict=True)))
    nums.update(dict(zip(("vsfOutWLo", "vsfOutWHi"), rng_([100 * v["w"] for v, t in zip(vals, two, strict=True)
                                                           if not t], ".1f"), strict=True)))
    nums.update(dict(zip(("vsfOutCLo", "vsfOutCHi"), rng_([v["c_out"] for v, t in zip(vals, two, strict=True) if not t],
                                                          ".0f"), strict=True)))
    nums["vsfTwoBins"] = str(int(two.sum()))
    nums["vsfTwoG"] = ", ".join(lab for lab, t in zip(labels, two, strict=True) if t)
    short = [j for j, k in enumerate(keep) if 0.15 <= L[k] < 10.0]
    low = [rows[i][j] for i in range(len(fit)) if two[i] and fit[i]["g_range"][0] >= 12.0 for j in short
           if rows[i][j] is not None]
    nums.update(dict(zip(("vsfShortLowLo", "vsfShortLowHi"), rng_(low), strict=True)))
    sat = [rows[i][j] for i in range(len(fit)) if 10.8 <= fit[i]["g_range"][0] < 11.6 for j in short
           if rows[i][j] is not None]
    nums["vsfSatHi"] = f"{max(sat):.2f}"
    nums.update(dict(zip(("vsfDriftLo", "vsfDriftHi"), rng_([1e9 * v["drift"] for v in vals]), strict=True)))
    nums.update(dict(zip(("vsfDriftPairLo", "vsfDriftPairHi"),
                         rng_([1e9 * d["parts"][d["main"]]["drift"] for d in pair]), strict=True)))
    nums.update(dict(zip(("vsfNuLo", "vsfNuHi"), rng_([v["nu"] for v in vals], ".0f"), strict=True)))
    nums.update(dict(zip(("vsfNuPairLo", "vsfNuPairHi"), rng_([d["parts"][d["main"]]["nu"] for d in pair], ".1f"),
                         strict=True)))
    nums.update(dict(zip(("vsfSRatioLo", "vsfSRatioHi"),
                         rng_([v["s"] / d["parts"][d["main"]]["s"] for v, d in zip(vals, pair, strict=True)]),
                         strict=True)))
    nums.update(dict(zip(("vsfJRatioLo", "vsfJRatioHi"),
                         rng_([v["j"] / d["parts"][d["main"]]["j"] for v, d in zip(vals, pair, strict=True)]),
                         strict=True)))
    nums.update(dict(zip(("vsfKwRatioLo", "vsfKwRatioHi"),
                         rng_([v["kappa_w"] / d["parts"][d["main"]]["kappa_w"] for v, d in zip(vals, pair,
                                                                                                 strict=True)]),
                         strict=True)))
    nums["vsfEllEBound"] = str(sum(v["ell_e"] < 1.01 for v in vals))
    nums["vsfMinutesHi"] = f"{max(d['seconds'] for d in fit + inj) / 60:.0f}"
    src = support.DATA / "runs" / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz"
    if src.exists():
        with np.load(src, allow_pickle=False) as z:
            sid, Gs, plx = np.asarray(z["source_id"], np.int64), z["phot_g_mean_mag"], z["parallax"]
        o = np.argsort(sid)
        dm, rise = [], []
        for d, t in zip(fit, two, strict=True):
            if not t:
                continue
            s_ = np.asarray(d["source_id"], np.int64)
            j = o[np.searchsorted(sid[o], s_)]
            M = Gs[j] + 5 * np.log10(plx[j] / 100)
            out = np.asarray(d["star_r"]) >= 0.5
            dm.append(np.median(M[~out]) - np.median(M[out]))
            if d["g_range"][0] >= 12.5 and d["g_range"][1] <= 13.0:
                e = np.quantile(Gs[j], [0, 0.2, 0.8, 1])
                rise.append((100 * out[Gs[j] <= e[1]].mean(), 100 * out[Gs[j] >= e[2]].mean()))
        nums.update(dict(zip(("vsfMgDiffLo", "vsfMgDiffHi"), rng_(dm), strict=True)))
        nums.update({"vsfRiseLowLo": f"{min(r[0] for r in rise):.0f}", "vsfRiseLowHi": f"{max(r[0] for r in rise):.0f}",
                     "vsfRiseHighLo": f"{min(r[1] for r in rise):.0f}",
                     "vsfRiseHighHi": f"{max(r[1] for r in rise):.0f}"})
    if write:
        support.replace_numbers("vsf", nums)
    return nums


V1_G_STEPS = (10.8, 12.5, 13.0)    # the large-error feature's edges (``CUT_G``) and the 2D/1D window boundary
V1_BARS = {"pull_mean": 0.25, "pull_sd": (0.8, 1.25), "over_two": 2.0, "ks_floor": 0.03, "var_z": 0.1}
V1_SATURATION = ((10.8, 12.5), (10.8, 12.0), (0.3, 3.0))   # PIT: bins inside G 10.8-12.5 not judged; var z: cells
#                                                             of G 10.8-12 at lags 0.3-3 d not judged (as v0)


def noise_v5_star_v1_verdict(fit: list, inj: list, start: list) -> dict:
    """v1 of the per-star fit read against ``noise_v5_star_v1_run``'s go/no-go (fixed before the data; the numeric
    bars here written 2026-12-10, before the run returned): (1) the injections' pulls (value − truth)/error over every
    fitted quantity and bin, τ_W included: |mean| ≤ 0.25, sd 0.8-1.25, beyond 2σ at most twice the Gaussian count;
    (2) each bin's held-out KS below max(its 5 % bar, 0.03), bins inside G 10.8-12.5 not judged; (3) held-out var z at
    λ̄_k, ω̄_k within 1 ± 0.1 in every cell, those of G 10.8-12 at lags 0.3-3 d not judged; (4) held-out log L above
    v0's fit (``start``, the same held-out stars) in every bin. ``fit``, ``inj``, ``start``: the bins' JSON, bin order."""
    from gaia_asteroseismology.star_inference import noise_parts as npt
    B = V1_BARS
    pulls = np.array([(d["fit"]["values"][k] - d["truth"][k]) / d["fit"]["errors"][k] for d in inj
                      for k in d["fit"]["free"] if d["fit"]["errors"].get(k) and k in d["truth"]])
    over = int(np.sum(np.abs(pulls) > 2))
    t1 = bool(pulls.size and abs(pulls.mean()) <= B["pull_mean"] and B["pull_sd"][0] <= pulls.std() <= B["pull_sd"][1]
              and over <= B["over_two"] * 0.0455 * pulls.size)
    (plo, phi), (vlo, vhi), (llo, lhi) = V1_SATURATION
    L = np.asarray(npt.LAG_EDGES)
    bins = []
    for d, s in zip(fit, start, strict=True):
        lo, hi = d["g_range"]
        h = d["held_out"]
        ks_ok = h["ks"] < max(h["ks_critical_5pc"], B["ks_floor"])
        judged_ks = not (lo >= plo and hi <= phi)
        cells = [(k, v) for k, v in enumerate(h["by_lag"]["lam_post"]["var_z"]) if v is not None
                 and not (lo >= vlo and hi <= vhi and L[k] >= llo and L[k + 1] <= lhi)]
        bad = [(float(L[k]), float(L[k + 1]), v) for k, v in cells if abs(v - 1) > B["var_z"]]
        bins.append({"g_range": [lo, hi], "ks": h["ks"], "ks_bar": max(h["ks_critical_5pc"], B["ks_floor"]),
                     "ks_ok": bool(ks_ok), "ks_judged": judged_ks, "var_z_bad": bad,
                     "dlogl_v0": h["loglike"] - d["held_out_start"]["loglike"],
                     "dlogl_pairs": h["loglike"] - d["held_out_pairs_theta"]["loglike"],
                     "tau_w": d["fit"]["values"]["tau_w"], "tau_w_err": d["fit"]["errors"].get("tau_w"),
                     "w": d["fit"]["values"]["w"], "w_v0": s["fit"]["values"]["w"],
                     "c_out": d["fit"]["values"]["c_out"], "c_out_v0": s["fit"]["values"]["c_out"],
                     "nu": d["fit"]["values"]["nu"], "nu_v0": s["fit"]["values"]["nu"],
                     "ks_v0": s["held_out"]["ks"]})
    tests = {"1_injections": t1, "2_pit": all(b["ks_ok"] for b in bins if b["ks_judged"]),
             "3_var_z": all(not b["var_z_bad"] for b in bins), "4_beats_v0": all(b["dlogl_v0"] > 0 for b in bins)}
    return {"pulls": {"n": int(pulls.size), "mean": float(pulls.mean()) if pulls.size else None,
                      "sd": float(pulls.std()) if pulls.size else None, "over_two": over,
                      "expected_over_two": 0.0455 * pulls.size, "over_three": int(np.sum(np.abs(pulls) > 3))},
            "bins": bins, "tests": tests, "go": all(tests.values())}


def omega_reads(stars: dict, steps=V1_G_STEPS, width: float = 0.2, seed: int = 0) -> dict:
    """Each star's posterior white level ω̄_k against what might set it (no bar): ``stars`` holds per star ``omega``,
    ``g`` and the G bin's ``bin``, optionally ``m_g`` (absolute G), ``r_v0`` (v0's outlier probability, held-out half)
    and ``r2`` (|⟨e^{2iψ}⟩| over its scan visits: 1 for one scan axis, 0 for all). Returns ln ω̄'s median in 0.1-mag
    G bins and its step across each of ``steps`` (median within ``width`` above minus below, bootstrap error, from
    the bins with ≥ 30 stars on both sides; none where the step is a bin edge, since ω̄ is relative to its bin); the
    Spearman correlation of ln ω̄ (less its bin's median) with M_G less its bin's median and with r2, and medians in
    their quintiles; v0's second group's (r_v0 ≥ ½) median ω̄ against the rest's and their shares above 1.5."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    lw = np.log(np.asarray(stars["omega"], float))
    g = np.asarray(stars["g"], float)
    b = np.asarray(stars["bin"], int)
    rel = lw - np.array([np.median(lw[b == k]) for k in b])
    edges = np.round(np.arange(np.floor(g.min() * 10) / 10, g.max() + 0.1, 0.1), 2)
    gb = np.digitize(g, edges) - 1
    out = {"g_centres": (edges[:-1] + 0.05).tolist(),
           "g_median": [float(np.median(lw[gb == k])) if np.sum(gb == k) >= 30 else None
                        for k in range(len(edges) - 1)],
           "steps": {}}
    for s in steps:   # within one bin only: ω̄ is relative to its bin's fit, so a bin edge is a step of its own
        both = [k for k in np.unique(b) if np.sum((b == k) & (g >= s - width) & (g < s)) >= 30
                and np.sum((b == k) & (g >= s) & (g < s + width)) >= 30]
        inside = np.isin(b, both)
        lo, hi = lw[inside & (g >= s - width) & (g < s)], lw[inside & (g >= s) & (g < s + width)]
        if both:
            boot = [np.median(rng.choice(hi, hi.size)) - np.median(rng.choice(lo, lo.size)) for _ in range(200)]
            out["steps"][s] = {"step": float(np.median(hi) - np.median(lo)), "error": float(np.std(boot)),
                               "stars": [int(lo.size), int(hi.size)]}

    def against(x, name):
        x = np.asarray(x, float)
        ok = np.isfinite(x)
        xr = x - np.array([np.nanmedian(x[b == k]) for k in b])
        q = np.nanquantile(xr[ok], np.linspace(0, 1, 6))
        cut = np.clip(np.digitize(xr, q[1:-1]), 0, 4)
        out[name] = {"spearman": float(spearmanr(xr[ok], rel[ok])[0]), "stars": int(ok.sum()),
                     "quintile_edges": q.tolist(),
                     "quintile_median": [float(np.median(rel[ok & (cut == k)])) for k in range(5)]}
    if "m_g" in stars:
        against(stars["m_g"], "m_g")
    if "r2" in stars:
        against(stars["r2"], "scan")
    if "r_v0" in stars:
        r = np.asarray(stars["r_v0"], float)
        ok = np.isfinite(r)
        two, rest = ok & (r >= 0.5), ok & (r < 0.5)
        om = np.exp(lw)
        out["second_group"] = {"stars": int(two.sum()),
                               "omega_median": float(np.median(om[two])) if two.any() else None,
                               "omega_median_rest": float(np.median(om[rest])) if rest.any() else None,
                               "above_1p5": float(np.mean(om[two] > 1.5)) if two.any() else None,
                               "above_1p5_rest": float(np.mean(om[rest] > 1.5)) if rest.any() else None}
    return out


def _v1_stars(fit: list, start: list, scan_law=None) -> dict:
    """Both halves' stars of v1's fit with ω̄_k, G, their bin, M_G (``quiet_sources.npz``, where found), v0's r_k
    (held-out half: the same stars) and, with a scan law, r2 over their visits within the quiet epochs' span."""
    sid, om, b, rv0 = [], [], [], []
    for k, (d, s) in enumerate(zip(fit, start, strict=True)):
        r0 = dict(zip(np.asarray(s.get("source_id", []), np.int64).tolist(), s.get("star_r", []), strict=True))
        for ids, w, held in ((d["source_id"], d["star_omega"], True),
                             (d.get("fit_source_id", []), d.get("fit_star_omega", []), False)):
            sid += list(ids)
            om += list(w)
            b += [k] * len(ids)
            rv0 += [r0.get(int(i), np.nan) if held else np.nan for i in ids]
    sid = np.asarray(sid, np.int64)
    out = {"source_id": sid, "omega": np.asarray(om, float), "bin": np.asarray(b), "r_v0": np.asarray(rv0, float)}
    src = support.DATA / "runs" / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz"
    if not src.exists():
        raise FileNotFoundError(f"{src}: the quiet stars' G, parallax and position")
    with np.load(src, allow_pickle=False) as z:
        qs = {k: np.asarray(z[k]) for k in ("source_id", "phot_g_mean_mag", "parallax", "ra", "dec")}
    o = np.argsort(qs["source_id"])
    i = np.clip(np.searchsorted(qs["source_id"][o], sid), 0, o.size - 1)
    found = qs["source_id"][o][i] == sid
    j = o[i]
    nan = np.full(sid.size, np.nan)
    out["g"] = np.where(found, qs["phot_g_mean_mag"][j], nan)
    plx = np.where(found, qs["parallax"][j], nan)
    out["m_g"] = np.where(plx > 0, out["g"] + 5 * np.log10(np.where(plx > 0, plx, 1) / 100), nan)
    if scan_law is not None:
        from gaia_asteroseismology.coordinates import radec_to_ecliptic_unit_vector
        u = radec_to_ecliptic_unit_vector(np.where(found, qs["ra"][j], 0), np.where(found, qs["dec"][j], 0))
        visits = scan_law.visit_angles(u[found], t_min=V1_EPOCH_SPAN[0], t_max=V1_EPOCH_SPAN[1])
        r2 = nan.copy()
        r2[found] = [abs(np.mean(np.exp(2j * v))) if v.size else np.nan for v in visits]
        out["r2"] = r2
    keep = np.isfinite(out["g"])
    return {k: v[keep] for k, v in out.items()}


V1_EPOCH_SPAN = (1666.4, 3672.0)   # the scan law's span, TCB d since 2010.0: every quiet epoch lies in it
SCAN_LAW = "dr4-mirror-late-v0/scan-law/scan_law.npz"


def noise_v5_star_v1_figures(write: bool = True, scan: bool = True) -> dict:
    """v1 of the per-star fit read (``NOISE_V5_STAR_V1``; written 2026-12-10, before the run returned; Alexandre:
    "Build both"): ``noise_v5_star_v1_verdict`` (the go/no-go) and ``omega_reads`` (ω̄_k against the G steps, M_G and,
    with ``scan``, the scan directions from the law, ``SCAN_LAW``). vso01: τ_W and the outlier class against G, v1
    beside v0. vso02: held-out KS, v1 beside v0, and the log L gained per star. vso03: held-out var z at λ̄_k, ω̄_k by
    G and lag. vso04: ln ω̄ against G (the steps marked), against M_G and against the scan's concentration, each less
    its bin's median. Numbers ``vso``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.star_inference import noise_parts as npt
    fit = _run_bins(NOISE_V5_STAR_V1, "star-fit", "star_fit_*.json")
    inj = _run_bins(NOISE_V5_STAR_V1, "star-inject", "star_inject_*.json")
    start = _run_bins(NOISE_V5_STAR, "star-fit", "star_fit_*.json")
    if not fit or len(fit) != len(start):
        raise FileNotFoundError(f"{NOISE_V5_STAR_V1}/star-fit and {NOISE_V5_STAR}/star-fit: fetch them first")
    ver = noise_v5_star_v1_verdict(fit, inj, start)
    law = ScanLaw.read(support.DATA / "runs" / SCAN_LAW) if scan else None
    stars = _v1_stars(fit, start, law)
    reads = omega_reads(stars)
    G = np.array([np.mean(b["g_range"]) for b in ver["bins"]])
    labels = [f"{b['g_range'][0]:g}--{b['g_range'][1]:g}" for b in ver["bins"]]
    n_held = np.array([d["held_out"]["stars"] for d in fit])
    L = np.asarray(npt.LAG_EDGES)
    keep = [k for k in range(len(L) - 1) if any(d["held_out"]["by_lag"]["lam_post"]["var_z"][k] is not None
                                                 for d in fit)]

    def lagtxt(x):
        return f"{x * 24:g}\\,h" if x < 1 else f"{x:g}\\,d"
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
        a.errorbar(G, [x["tau_w"] for x in ver["bins"]], [x["tau_w_err"] or 0 for x in ver["bins"]], fmt="o", ms=7,
                   color=ps.COLOURS[0])
        a.set(xlabel="$G$ [mag]", ylabel=r"spread of white level $\tau_W$", ylim=(0, None))
        b.plot(G, [100 * x["w_v0"] for x in ver["bins"]], "s", ms=7, mfc="none", color="0.45", label="v0")
        b.plot(G, [100 * x["w"] for x in ver["bins"]], "o", ms=7, color=ps.COLOURS[0], label="v1")
        b.set(xlabel="$G$ [mag]", ylabel="outlier class [\\% of stars]", ylim=(0, None))
        b.legend(frameon=False)
        fig.tight_layout()
        ps.save(fig, "vso01_white_spread_and_outliers.pdf", write)

        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
        a.plot(G, [x["ks_v0"] for x in ver["bins"]], "s", ms=7, mfc="none", color="0.45", label="v0")
        a.plot(G, [x["ks"] for x in ver["bins"]], "o", ms=7, color=ps.COLOURS[0], label="v1")
        a.plot(G, [x["ks_bar"] for x in ver["bins"]], "_", ms=16, color="k", label="bar")
        a.set(xlabel="$G$ [mag]", ylabel="held-out KS distance", yscale="log")
        a.legend(frameon=False, fontsize=9)
        b.plot(G, [x["dlogl_v0"] / n for x, n in zip(ver["bins"], n_held, strict=True)], "o", ms=7,
               color=ps.COLOURS[0])
        b.axhline(0, color="k", lw=0.8)
        b.set(xlabel="$G$ [mag]", ylabel="log $L$ gained per star, v1 $-$ v0")
        fig.tight_layout()
        ps.save(fig, "vso02_pit_and_loglike.pdf", write)

        fig, ax = plt.subplots(figsize=(ps.WIDTH, 4.2))
        rows = [[d["held_out"]["by_lag"]["lam_post"]["var_z"][k] for k in keep] for d in fit]
        im = _var_u_map(ax, rows, labels, [f"{lagtxt(L[k])}--{lagtxt(L[k + 1])}" for k in keep], "")
        ax.set(xlabel="time between epochs", ylabel="$G$ [mag]")
        fig.colorbar(im, ax=ax, label="held-out var $z$")
        fig.tight_layout()
        ps.save(fig, "vso03_heldout_var_z.pdf", write)

        panels = [("g", None)] + [(k, k) for k in ("m_g", "scan") if k in reads]
        fig, axes = plt.subplots(1, len(panels), figsize=(ps.WIDTH, 3.3), squeeze=False)
        a = axes[0, 0]
        m = np.array([np.nan if v is None else v for v in reads["g_median"]])
        a.plot(reads["g_centres"], m, "o-", ms=4, color=ps.COLOURS[0])
        for s in V1_G_STEPS:
            a.axvline(s, color="0.6", lw=1, ls="--")
        a.set(xlabel="$G$ [mag]", ylabel=r"median $\ln\bar\omega$")
        for ax, (k, _) in zip(axes[0, 1:], panels[1:], strict=True):
            q = reads[k]
            c = 0.5 * (np.array(q["quintile_edges"][:-1]) + np.array(q["quintile_edges"][1:]))
            ax.plot(c, q["quintile_median"], "o-", ms=6, color=ps.COLOURS[0])
            ax.axhline(0, color="k", lw=0.8)
            ax.set(xlabel={"m_g": r"$\Delta M_G$ in its bin [mag]", "scan": "scan concentration"}[k],
                   ylabel=r"$\Delta\ln\bar\omega$ in its bin")
        fig.tight_layout()
        ps.save(fig, "vso04_white_level_reads.pdf", write)

    def rng_(xs, f=".2f"):
        return f"{min(xs):{f}}", f"{max(xs):{f}}"

    def num(x):
        return f"{x:,.0f}".replace(",", "\\,")

    def sgn(x, f=".2f"):
        return f"{x:+{f}}".replace("-", "$-$")
    bins, p = ver["bins"], ver["pulls"]
    nums = {"vsoGo": "go" if ver["go"] else "no-go", "vsoBins": str(len(bins)),
            "vsoInjPulls": str(p["n"]), "vsoInjMean": sgn(p["mean"] + 0.0), "vsoInjSd": f"{p['sd']:.2f}",
            "vsoInjOverTwo": str(p["over_two"]), "vsoInjExpect": f"{p['expected_over_two']:.0f}",
            "vsoInjOverThree": str(p["over_three"]),
            "vsoPitPass": str(sum(b["ks_ok"] for b in bins)),
            "vsoPitPassJudged": str(sum(b["ks_ok"] for b in bins if b["ks_judged"])),
            "vsoPitJudged": str(sum(b["ks_judged"] for b in bins)),
            "vsoVarZBins": str(sum(not b["var_z_bad"] for b in bins)),
            "vsoBeatsVZero": str(sum(b["dlogl_v0"] > 0 for b in bins)),
            "vsoStars": num(len(stars["omega"]))}
    for name, key in (("Tau", "tau_w"), ("W", "w"), ("WVZero", "w_v0"), ("Nu", "nu"), ("NuVZero", "nu_v0")):
        f = ".0f" if name.startswith("Nu") else ".2f"
        scale = 100 if name.startswith("W") else 1
        nums.update(dict(zip((f"vso{name}Lo", f"vso{name}Hi"), rng_([scale * b[key] for b in bins], f),
                             strict=True)))
    nums.update(dict(zip(("vsoKsLo", "vsoKsHi"), rng_([b["ks"] for b in bins], ".3f"), strict=True)))
    nums.update(dict(zip(("vsoDlogLLo", "vsoDlogLHi"), (num(min(b["dlogl_v0"] for b in bins)),
                                                         num(max(b["dlogl_v0"] for b in bins))), strict=True)))
    for s, word in zip(V1_G_STEPS, ("A", "B", "C"), strict=True):
        if s in reads["steps"]:
            st = reads["steps"][s]
            nums[f"vsoStep{word}"] = sgn(st["step"])
            nums[f"vsoStep{word}Err"] = f"{st['error']:.2f}"
    for k, word in (("m_g", "Mg"), ("scan", "Scan")):
        if k in reads:
            nums[f"vsoRho{word}"] = sgn(reads[k]["spearman"])
    sg = reads.get("second_group")
    if sg and sg["stars"]:
        nums.update({"vsoTwoStars": num(sg["stars"]), "vsoTwoOmega": f"{sg['omega_median']:.2f}",
                     "vsoRestOmega": f"{sg['omega_median_rest']:.2f}", "vsoTwoAbove": f"{100 * sg['above_1p5']:.0f}",
                     "vsoRestAbove": f"{100 * sg['above_1p5_rest']:.0f}"})
    if write:
        support.replace_numbers("vso", nums)
    return {"verdict": ver, "reads": reads, "numbers": nums}


WILD_SIGMA = 5.0          # an epoch beyond 5 robust σ of its star's residuals is wild
PSI_MIN_LAG = 60.0
PSI_LAG_RANGES = ((60.0, 400.0), (400.0, 5000.0))   # the ψ read split by lag: a ψ effect is in both, slow signal in the first      # d: pairs of epochs further apart than the weeks term (ℓ_W ~ 25 d) and any visit
PSI_EDGES_DEG = np.arange(0, 91, 10)   # |Δψ| folded on [0°, 90°]: a blend repeats every 180° of ψ, is even in Δψ
SCAN_P = 0.01           # a star "depends on ψ" below this p-value
SHORT_LAGS_MIN = ((95.0, 120.0), (240.0, 270.0))   # the two fields' 106.5 min and the next 253.5 min [min]


def _v1_held_out_stars(fit: list, inputs: dict | None = None) -> list:
    """Each bin's held-out stars again (``tasks.noise_v3._quiet_stars`` on the v1 run's inputs, or ``inputs``), each
    with its ω̄_k, λ̄_k and v0's r_k from the fit files; one list per bin, in the files' order."""
    from gaia_asteroseismology.tasks import TaskContext
    from gaia_asteroseismology.tasks import noise_v3 as nv3
    cfg = {**noise_v5_star_v1_run(local=False).stages[0].config, **(inputs or {})}   # the run's own star cap
    ctx = TaskContext(NOISE_V5_STAR_V1, "scan", 0, 1, support.DATA / "runs" / NOISE_V5_STAR_V1)
    v0 = _run_bins(NOISE_V5_STAR, "star-fit", "star_fit_*.json")
    out = []
    for d, s in zip(fit, v0, strict=True):
        lo, hi = d["g_range"]
        halves = nv3._quiet_stars(ctx, cfg["epochs"], cfg["flags"], cfg["sources"], cfg["instrument"], lo, hi,
                                  cfg.get("max_colour", nv3.MAX_COLOUR), cfg.get("min_colour", nv3.MIN_COLOUR),
                                  cfg.get("evolved_margin", nv3.EVOLVED_MARGIN), cfg.get("hold_out_sky", nv3.HELD_OUT),
                                  cfg.get("max_stars", 4000), cfg.get("windows", nv3.CURRENT_WINDOWS),
                                  cfg.get("min_epochs", 30))
        held = {st["source_id"]: st for st in halves[1]}
        r0 = dict(zip(s["source_id"], s["star_r"], strict=True))
        stars = []
        for i, sid in enumerate(d["source_id"]):
            if sid in held:
                stars.append({**held[sid], "omega": d["star_omega"][i], "lam": d["star_lam_post"][i],
                              "r_v0": r0.get(sid, np.nan), "r": d["star_r"][i]})
        out.append(stars)
    return out


def scan_angle_reads(fit: list, bins: list, law, positions: dict) -> dict:
    """Per held-out star (``bins``: ``_v1_held_out_stars``): ψ at each epoch (the scan law, ``positions``: source_id →
    ecliptic unit vector), ``object_nuisance.scan_dependence`` under its own covariance λ̄_k S(θ, ω̄_k) (θ its bin's
    v1 fit), and its residuals (each field's weighted mean out) over their rms; the pairs' mean product by |Δψ|
    folded on [0°, 90°] (``PSI_EDGES_DEG``), pairs at least ``PSI_MIN_LAG`` apart, for v0's second group (r ≥ ½)
    and the rest, each star weighted equally; and each star's correlation of residuals at the two fields' 106.5 min and
    at 253.5 min (``SHORT_LAGS_MIN``): white noise adds none, a signal lasting hours (granulation) adds some."""
    from gaia_asteroseismology.star_inference import noise_star_fit as nsf
    from gaia_asteroseismology.star_inference.object_nuisance import scan_dependence
    from gaia_asteroseismology.tasks.slow_excess import scan_angles
    rows = []
    E = np.deg2rad(PSI_EDGES_DEG)
    sums = {g: np.zeros(len(E) - 1) for g in ("two", "rest")}
    lag_sums = {(g, L): np.zeros(len(E) - 1) for g in ("two", "rest") for L in PSI_LAG_RANGES}
    lag_counts = {(g, L): np.zeros(len(E) - 1) for g in ("two", "rest") for L in PSI_LAG_RANGES}
    counts = {g: np.zeros(len(E) - 1) for g in ("two", "rest")}
    stars_used = {"two": 0, "rest": 0}
    for d, stars in zip(fit, bins, strict=True):
        th = d["fit"]["theta"]
        for st in stars:
            u = positions.get(st["source_id"])
            if u is None:
                continue
            psi = scan_angles(law, np.asarray(st["t"], float), np.broadcast_to(u, (len(st["t"]), 3)))
            ok = np.isfinite(psi)
            if ok.sum() < 20:
                continue
            s = {k: np.asarray(st[k])[ok] for k in ("t", "y", "sigma", "fov")}
            S = st["lam"] * nsf._cov(th, nsf.Chunk([s], [0]), bool(th.get("kappa_r", 0.0)), omega=st["omega"])[0][0]
            S0 = st["lam"] * nsf._cov(th, nsf.Chunk([s], [0]), bool(th.get("kappa_r", 0.0)), omega=0.0)[0][0]
            k = ok.sum()
            test = scan_dependence(s["y"], S[:k, :k], psi[ok], s["fov"])
            group = "two" if st["r_v0"] >= 0.5 else "rest"
            row = {"source_id": st["source_id"], "bin": d["bin"], "omega": st["omega"], "r_v0": st["r_v0"], "r": st["r"],
                   "p": test["p"], "chi2": test["chi2"], "amp2": test["amplitude"][0],
                   "amp4": test["amplitude"][1], "group": group}
            rows.append(row)
            e = s["y"].copy()
            w = 1 / s["sigma"] ** 2
            for f in (1, 2):
                m = s["fov"] == f
                if m.any():
                    e[m] -= np.sum(w[m] * e[m]) / np.sum(w[m])
            row_white = float(np.mean(np.diag(S - S0)[:ok.sum()]))   # λ̄ω̄ W_ii: the star's white variance
            scale = 1.4826 * np.median(np.abs(e - np.median(e)))
            e /= scale                                          # robust: one wild epoch must not set the scale
            row["wild"] = int(np.sum(np.abs(e) > WILD_SIGMA))
            e = np.clip(e, -WILD_SIGMA, WILD_SIGMA)
            var_e = float(np.var(e)) * scale ** 2                # the residuals' variance, clipped, in y's units²
            e /= np.std(e)
            dt = np.abs(s["t"][:, None] - s["t"][None, :])
            X = np.stack([s["fov"] == f for f in (1, 2)], 1).astype(float)
            X = X[:, X.any(0)]
            P = np.eye(k) - X @ np.linalg.solve(X.T @ (w[:, None] * X), (w[:, None] * X).T)   # field means out
            Sk = P @ S[:k, :k] @ P.T                                # the model's covariance of these residuals
            R = Sk / np.sqrt(np.outer(np.diag(Sk), np.diag(Sk)))   # and its correlation of each pair
            for name, (a, b) in zip(("rho1", "rho2"), SHORT_LAGS_MIN, strict=True):
                m = np.triu((dt * 1440 >= a) & (dt * 1440 < b), 1)
                row[name] = float(np.mean((e[:, None] * e[None, :])[m])) if m.sum() >= 5 else np.nan
                row[name + "_model"] = float(np.mean(R[m])) if m.sum() >= 5 else np.nan
            dp = np.abs(np.angle(np.exp(2j * (psi[ok][:, None] - psi[ok][None, :])))) / 2   # |Δψ| folded, [0, π/2]
            sel = np.triu(dt > PSI_MIN_LAG, 1)
            h = np.histogram(dp[sel], E, weights=(e[:, None] * e[None, :])[sel])[0]
            c = np.histogram(dp[sel], E)[0]
            for L in PSI_LAG_RANGES:
                sl = np.triu((dt > L[0]) & (dt <= L[1]), 1)
                hl = np.histogram(dp[sl], E, weights=(e[:, None] * e[None, :])[sl])[0]
                cl = np.histogram(dp[sl], E)[0]
                lag_sums[(group, L)][cl > 0] += hl[cl > 0] / cl[cl > 0]
                lag_counts[(group, L)] += cl > 0
            row["ecl_lat"] = float(np.rad2deg(np.arcsin(np.clip(u[2], -1, 1))))
            row["epochs"] = int(k)
            near, far = c[0] > 0, c[4:].sum() > 0
            row["white"] = row_white
            row["v_psi"] = (float(h[0] / c[0] - h[4:].sum() / c[4:].sum()) * var_e) if near and far else np.nan
            has = c > 0                                     # each star counts once per |Δψ| bin
            sums[group][has] += h[has] / c[has]
            counts[group] += has
            stars_used[group] += 1
    corr = {g: (sums[g] / np.maximum(counts[g], 1)).tolist() for g in sums}
    lag_corr = {f"{g}_{int(L[0])}_{int(L[1])}": (lag_sums[(g, L)] / np.maximum(lag_counts[(g, L)], 1)).tolist()
                for g, L in lag_sums}
    return {"stars": rows, "pair_corr": corr, "pair_corr_lags": lag_corr, "pair_counts": {g: counts[g].tolist() for g in counts},
            "stars_used": stars_used, "psi_edges_deg": PSI_EDGES_DEG.tolist()}


def psi_variance_share(rows: list, fit: list, boots: int = 200, seed: int = 0) -> dict:
    """How much of the noisier group's extra white variance follows ψ: per bin where v0 found a second group (share
    above 5 %), the group's mean white variance λ̄ω̄ W_ii minus the rest's (Δ_white; means, as variances add), and the
    same for the variance that
    repeats with ψ across pairs more than ``PSI_MIN_LAG`` apart (``v_psi``: the residuals' variance times their mean
    product within 10° over that at 40–90°; Δ_ψ); the fraction Δ_ψ/Δ_white, per bin and pooled (Δs summed over
    bins), bootstrap errors over stars; and the typical star's white variance in the group over the rest's (medians,
    the bins' range)."""
    rng = np.random.default_rng(seed)
    g_of = {d["bin"]: 0.5 * sum(d["g_range"]) for d in fit}
    by = {}
    for r in rows:
        if np.isfinite(r.get("v_psi", np.nan)):
            by.setdefault(r["bin"], []).append(r)
    out, tot = [], np.zeros((boots + 1, 3))
    for k in sorted(by):
        rr = by[k]
        two = np.array([r["group"] == "two" for r in rr])
        if two.mean() <= 0.05:
            continue
        w = np.array([r["white"] for r in rr])
        v = np.array([r["v_psi"] for r in rr])
        it, ir = np.flatnonzero(two), np.flatnonzero(~two)
        stats = []
        for b in range(boots + 1):
            jt = it if b == 0 else rng.choice(it, it.size)
            jr = ir if b == 0 else rng.choice(ir, ir.size)
            stats.append((w[jt].mean() - w[jr].mean(), v[jt].mean() - v[jr].mean(),
                          np.median(w[jt]) / np.median(w[jr])))
        stats = np.array(stats)
        tot += stats
        frac = stats[:, 1] / stats[:, 0]
        out.append({"bin": k, "g": g_of[k], "d_white": stats[0, 0], "d_white_err": stats[1:, 0].std(),
                    "d_psi": stats[0, 1], "d_psi_err": stats[1:, 1].std(), "fraction": frac[0],
                    "fraction_err": frac[1:].std(), "white_ratio": stats[0, 2]})
    if not out:                                         # no bin with a second group
        return {"bins": [], "fraction": np.nan, "fraction_err": np.nan, "white_ratio_lo": np.nan,
                "white_ratio_hi": np.nan}
    f = tot[:, 1] / tot[:, 0]
    return {"bins": out, "fraction": float(f[0]), "fraction_err": float(f[1:].std()),
            "white_ratio_lo": float(min(q["white_ratio"] for q in out)),
            "white_ratio_hi": float(max(q["white_ratio"] for q in out))}


def noise_v1_scan_figures(write: bool = True, inputs: dict | None = None, examples: int = 4) -> dict:
    """Is v1's noisier group blended (2026-12-10; Alexandre: "plot the correlation as a function of scan angle and some
    light curves for this second group, where the light curve is plotted against psi instead of time")? On the
    held-out stars of ``NOISE_V5_STAR_V1`` (their epochs again: the quiet-epochs file must be fetched),
    ``scan_angle_reads``. vsp01: the pairs' correlation against |Δψ| (a blend: highest at 0° and falling to 90°; a
    single star: flat), second group against the rest, and the stars' p-values of scan dependence. vsp02: the
    ``examples`` second-group stars of highest ω̄ and as many of the rest at their G, flux against ψ. Numbers ``vsp``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.coordinates import radec_to_ecliptic_unit_vector
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    fit = _run_bins(NOISE_V5_STAR_V1, "star-fit", "star_fit_*.json")
    bins = _v1_held_out_stars(fit, inputs)
    with np.load(support.DATA / "runs" / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz") as z:
        u = radec_to_ecliptic_unit_vector(np.asarray(z["ra"], float), np.asarray(z["dec"], float))
        positions = dict(zip(np.asarray(z["source_id"], np.int64).tolist(), u, strict=True))
        gmag = dict(zip(np.asarray(z["source_id"], np.int64).tolist(), np.asarray(z["phot_g_mean_mag"], float),
                        strict=True))
    law = ScanLaw.read(support.DATA / "runs" / SCAN_LAW)
    res = scan_angle_reads(fit, bins, law, positions)
    rows = res["stars"]
    grp = np.array([r["group"] for r in rows])
    p = np.array([r["p"] for r in rows])
    om = np.array([r["omega"] for r in rows])
    centres = 0.5 * (PSI_EDGES_DEG[:-1] + PSI_EDGES_DEG[1:])
    by_id = {st["source_id"]: (st, d) for d, stars in zip(fit, bins, strict=True) for st in stars}
    two_ids = [r["source_id"] for r in sorted(rows, key=lambda r: -r["omega"])     # noisiest without a wild epoch:
               if r["group"] == "two" and r["wild"] == 0][:examples]               # noisy throughout, not once
    rest = [r for r in rows if r["group"] == "rest"]
    ctrl_ids = []
    for sid in two_ids:
        g = gmag.get(sid, np.nan)
        cand = sorted((r for r in rest if r["source_id"] not in ctrl_ids),
                      key=lambda r: (abs(gmag.get(r["source_id"], 99) - g), abs(r["omega"] - 1)))
        if cand:
            ctrl_ids.append(cand[0]["source_id"])
    with ps.style():
        fig, (a, b, c3) = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.4))
        for g, colour, label in (("rest", "0.45", "the rest"), ("two", ps.COLOURS[1], "noisier group")):
            a.plot(centres, res["pair_corr"][g], "o-", ms=6, color=colour, label=label)
        a.axhline(0, color="k", lw=0.8)
        a.set(xlabel=r"scan-angle difference $|\Delta\psi|$ [deg]", ylabel="correlation of epochs",
              xticks=(0, 30, 60, 90))
        a.legend(frameon=False)
        bins_p = np.linspace(0, 1, 21)
        for g, colour, label in (("rest", "0.45", "the rest"), ("two", ps.COLOURS[1], "noisier group")):
            b.hist(p[grp == g], bins_p, density=True, histtype="step", lw=2, color=colour, label=label)
        b.axhline(1, color="k", lw=0.8, ls="--")
        b.set(xlabel="p-value of scan dependence", ylabel="stars (1 = none)")
        for j, key in enumerate(("rho1", "rho2")):
            for g, colour, dx in (("rest", "0.45", -0.12), ("two", ps.COLOURS[1], 0.12)):
                v = np.array([r[key] - r[key + "_model"] for r in rows if r["group"] == g and np.isfinite(r[key])])
                if v.size:
                    err = 1.2533 * np.std(v) / np.sqrt(v.size)
                    c3.errorbar(j + dx, np.median(v), err, fmt="o", ms=7, color=colour)
        c3.axhline(0, color="k", lw=0.8)
        c3.set_xticks((0, 1), ("1.8\\,h", "4.2\\,h"))
        c3.set(xlim=(-0.5, 1.5), xlabel="time between epochs", ylabel="correlation beyond the model's")
        fig.tight_layout()
        ps.save(fig, "vsp01_scan_angle_correlation.pdf", write)

        n = len(two_ids)
        if n:
            fig, axes = plt.subplots(2, n, figsize=(ps.WIDTH, 4.6), sharex=True, squeeze=False)
            for row, ids, title in ((0, two_ids, "noisier group"), (1, ctrl_ids, "the rest")):
                for ax, sid in zip(axes[row], ids, strict=False):
                    st, d = by_id[sid]
                    psi = np.rad2deg(np.mod(_psi_of(law, st, positions[sid]), np.pi))
                    yy = 1e3 * np.asarray(st["y"])
                    lo, hi = np.percentile(yy, [1, 99])
                    pad = 0.3 * (hi - lo)
                    lo, hi = lo - pad, hi + pad
                    for f, colour in ((1, ps.COLOURS[0]), (2, ps.COLOURS[3])):
                        m = np.asarray(st["fov"]) == f
                        ax.plot(psi[m], np.clip(yy[m], lo, hi), ".", ms=3, color=colour)
                    ax.set_ylim(lo, hi)                     # epochs beyond it sit on the frame
                    edges = np.linspace(0, 180, 13)
                    k = np.digitize(psi, edges) - 1
                    med = [np.nanmedian(1e3 * np.asarray(st["y"])[k == j]) if np.sum(k == j) >= 3 else np.nan
                           for j in range(12)]
                    ax.plot(0.5 * (edges[:-1] + edges[1:]), med, "-", lw=2, color="k")
                    ax.set_title(f"$G$ {gmag.get(sid, np.nan):.2f}, $\\bar\\omega$ {st['omega']:.1f}", fontsize=8)
                axes[row, 0].set_ylabel(f"{title}\n$\\Delta F/F$ [ppt]")
            for ax in axes[1]:
                ax.set_xlabel(r"$\psi$ mod 180 [deg]")
            fig.tight_layout()
            ps.save(fig, "vsp02_light_curves_against_psi.pdf", write)
    share = psi_variance_share(rows, fit)
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
        g = np.array([q["g"] for q in share["bins"]])
        for key, colour, label, mk in (("d_white", "0.45", "white level", "s"), ("d_psi", ps.COLOURS[1],
                                                                                  "follows $\\psi$", "o")):
            v = np.array([q[key] for q in share["bins"]])
            e = np.array([q[key + "_err"] for q in share["bins"]])
            a.errorbar(g, 1e6 * v, 1e6 * e, fmt=mk, ms=7, color=colour, label=label)
        a.set_yscale("log")                             # the two differ by 10–1000: a log axis (only positives)
        a.set(xlabel="$G$ [mag]", ylabel="noisier group minus the rest [ppt$^2$]")
        a.legend(frameon=False, loc="upper left")
        f = np.array([q["fraction"] for q in share["bins"]])
        fe = np.array([q["fraction_err"] for q in share["bins"]])
        b.errorbar(g, 100 * f, 100 * fe, fmt="o", ms=7, color=ps.COLOURS[1])
        if np.isfinite(share["fraction"]):
            b.axhline(100 * share["fraction"], color=ps.COLOURS[1], lw=1.5, ls="--")
        b.axhline(0, color="k", lw=0.8)
        b.set(xlabel="$G$ [mag]", ylabel="share of the excess that follows $\\psi$ [\\%]")
        fig.tight_layout()
        ps.save(fig, "vsp03_psi_variance_share.pdf", write)
    nums = {"vspStarsTwo": str(res["stars_used"]["two"]), "vspStarsRest": f"{res['stars_used']['rest']:,}".replace(
        ",", "\\,"), "vspSigTwo": f"{100 * np.mean(p[grp == 'two'] < SCAN_P):.1f}",
            "vspSigRest": f"{100 * np.mean(p[grp == 'rest'] < SCAN_P):.1f}",
            "vspCorrZeroTwo": f"{res['pair_corr']['two'][0]:+.3f}".replace("-", "$-$"),
            "vspCorrNinetyTwo": f"{res['pair_corr']['two'][-1]:+.3f}".replace("-", "$-$"),
            "vspCorrZeroRest": f"{res['pair_corr']['rest'][0]:+.3f}".replace("-", "$-$"),
            "vspCorrNinetyRest": f"{res['pair_corr']['rest'][-1]:+.3f}".replace("-", "$-$")}
    for key, word in (("rho1", "One"), ("rho2", "Two")):
        for g, G in (("two", "Group"), ("rest", "Rest")):
            v = np.array([r[key] for r in rows if r["group"] == g and np.isfinite(r[key])])
            if v.size:
                nums[f"vspRho{word}{G}"] = f"{np.median(v):.2f}"
                nums[f"vspRho{word}{G}Err"] = f"{1.2533 * np.std(v) / np.sqrt(v.size):.2f}"
    for g, G in (("two", "Two"), ("rest", "Rest")):          # the peak: |Δψ| < 10° over the mean of 40–90°
        for L, word in zip(PSI_LAG_RANGES, ("Short", "Long"), strict=True):
            c = np.asarray(res["pair_corr_lags"][f"{g}_{int(L[0])}_{int(L[1])}"])
            nums[f"vspPeak{word}{G}"] = f"{c[0] - c[4:].mean():.3f}"
    lat = np.abs([r["ecl_lat"] for r in rows])
    for lo, hi, word in ((0, 30, "Low"), (30, 60, "Mid"), (60, 91, "High")):
        sl = (lat >= lo) & (lat < hi)
        nums[f"vspShareLat{word}"] = f"{100 * np.mean(grp[sl] == 'two'):.1f}"
    nums["vspPsiShare"] = f"{100 * share['fraction']:.0f}"
    nums["vspPsiShareErr"] = f"{100 * share['fraction_err']:.0f}"
    fr = [q["fraction"] for q in share["bins"]] or [np.nan]
    nums["vspPsiShareLo"] = f"{100 * min(fr):.0f}"
    nums["vspPsiShareHi"] = f"{100 * max(fr):.0f}"
    nums["vspWhiteRatioLo"] = f"{share['white_ratio_lo']:.1f}"
    nums["vspWhiteRatioHi"] = f"{share['white_ratio_hi']:.1f}"
    wild = np.array([r["wild"] > 0 for r in rows])
    nums["vspWildTwo"] = f"{100 * np.mean(wild[grp == 'two']):.0f}"
    nums["vspWildRest"] = f"{100 * np.mean(wild[grp == 'rest']):.0f}"
    for key, word in (("rho1", "One"), ("rho2", "Two")):
        for g, G in (("two", "Group"), ("rest", "Rest")):
            v = np.array([r[key] - r[key + "_model"] for r in rows if r["group"] == g and np.isfinite(r[key])])
            nums[f"vspExcess{word}{G}"] = f"{np.median(v):+.2f}".replace("-", "$-$")
            nums[f"vspExcess{word}{G}Err"] = f"{1.2533 * np.std(v) / np.sqrt(v.size):.2f}"
    hi = om >= 1.5
    if hi.any():
        nums["vspSigHighOmega"] = f"{100 * np.mean(p[hi] < SCAN_P):.1f}"
    if write:
        support.replace_numbers("vsp", nums)
    return {**res, "numbers": nums, "examples": {"two": two_ids, "rest": ctrl_ids}}


def _psi_of(law, st, u):
    from gaia_asteroseismology.tasks.slow_excess import scan_angles
    return scan_angles(law, np.asarray(st["t"], float), np.broadcast_to(u, (len(st["t"]), 3)))


ASTRO_TAILS = (("ruwe", 1.2, "Ruwe"), ("astrometric_excess_noise", 0.05, "Aen"),
               ("ipd_gof_harmonic_amplitude", 0.5, "Harm"), ("ipd_frac_odd_win", 0.0, "Odd"),
               ("ipd_frac_multi_peak", 0.0, "Multi"))   # DR4's signs of a companion or a crowded window, and their cuts


def noise_v1_astrometry(write: bool = True) -> dict:
    """v1's noisier group against DR4's astrometry (2026-12-10; Alexandre: "Didn't we include astrometry to figure
    this out, and what about RVs?"): over v1's held-out stars in the bins where v0 found a second group (its share
    above 5 %), each sign of ``ASTRO_TAILS``'s share in the group (v0's r ≥ ½) and in the rest, and the group's share
    among the stars with and without it; DR4's non-single-star flags (astrometric, spectroscopic from the epoch RVs,
    eclipsing) and variability flag, which the quiet sample already excludes. Numbers ``vsa``."""
    fit = _run_bins(NOISE_V5_STAR_V1, "star-fit", "star_fit_*.json")
    start = _run_bins(NOISE_V5_STAR, "star-fit", "star_fit_*.json")
    sid, b, r0 = [], [], []
    for k, (d, s0) in enumerate(zip(fit, start, strict=True)):
        rr = dict(zip(s0["source_id"], s0["star_r"], strict=True))
        sid += d["source_id"]
        b += [k] * len(d["source_id"])
        r0 += [rr.get(i, np.nan) for i in d["source_id"]]
    sid, b, r0 = np.asarray(sid, np.int64), np.asarray(b), np.asarray(r0, float)
    two = r0 >= 0.5
    m = np.isin(b, [k for k in np.unique(b) if np.mean(two[b == k]) > 0.05])
    root = support.DATA / "runs" / "dr4-quiet-flags-v0" / "merge"

    def column(table, col):
        with np.load(root / f"{table}.npz", allow_pickle=False) as z:
            ids, v = np.asarray(z["source_id"], np.int64), np.asarray(z[col])
        o = np.argsort(ids)
        i = np.clip(np.searchsorted(ids[o], sid), 0, o.size - 1)
        if not np.all(ids[o][i] == sid):
            raise ValueError(f"{table}: {int(np.sum(ids[o][i] != sid))} stars missing")
        return v[o][i]
    nums = {"vsaStars": f"{int(m.sum()):,}".replace(",", "\\,"), "vsaGroup": f"{int((m & two).sum()):,}".replace(
        ",", "\\,"), "vsaNss": str(int(np.sum(column("AllSourceFlags", "non_single_star")[m] > 0))),
            "vsaVariable": str(int(np.sum(column("AllSourceFlags", "phot_variable_flag")[m] == "VARIABLE")))}
    out = {}
    anysign = np.zeros(sid.size, bool)
    for col, cut, word in ASTRO_TAILS:
        x = column("AllSourceAstrometry", col).astype(float) > cut
        anysign |= x
        out[col] = {"cut": cut, "group": float(x[m & two].mean()), "rest": float(x[m & ~two].mean()),
                    "group_share_with": float(two[m & x].mean()) if (m & x).any() else None,
                    "group_share_without": float(two[m & ~x].mean())}
    out["any"] = {"group": float(anysign[m & two].mean()), "rest": float(anysign[m & ~two].mean()),
                  "group_share_with": float(two[m & anysign].mean()),
                  "group_share_without": float(two[m & ~anysign].mean())}
    for col, _, word in (*ASTRO_TAILS, ("any", None, "Any")):
        r = out[col]
        nums.update({f"vsa{word}Group": f"{100 * r['group']:.1f}", f"vsa{word}Rest": f"{100 * r['rest']:.1f}",
                     f"vsa{word}ShareWith": f"{100 * r['group_share_with']:.0f}" if r["group_share_with"] is not None
                     else "--", f"vsa{word}ShareWithout": f"{100 * r['group_share_without']:.0f}"})
    if write:
        support.replace_numbers("vsa", nums)
    return {"signs": out, "numbers": nums}


TEFF_EDGES = np.array([4000, 5000, 5500, 5800, 6000, 6200, 6400, 6600, 7000])   # [K]: the spectra's T_eff bins
LAT_GROUPS = ((0, 10, "within 10°"), (10, 30, "10–30°"), (30, 91, "above 30°"))   # |b| [deg]
LOGG_EVOLVED = 3.8          # the spectra's log g below which a star is evolved (subgiant or giant)
IDENTITY_COLOUR = ((0.6, 0.75), (0.75, 0.85), (0.85, 0.95), (0.95, 1.1), (1.1, 1.4))   # observed BP − RP
IDENTITY_TEFF = (5000, 5800, 6100, 6300, 6500, 7000)                               # the spectra's T_eff [K]


def noise_v1_group_identity(write: bool = True, labels: str = "") -> dict:
    """Who are v1's noisier stars (2026-12-10; Alexandre: "what are those stars in that second group that we picked
    up?? Those are weird")? Each held-out star of ``NOISE_V5_STAR_V1`` matched to the RVS/XP spectra's labels
    (``QUIET_LABELS``'s ``cut/labels.npz``, or ``labels``): T_eff, log g, [M/H], E(B − V). Its dereddened absolute
    magnitude and colour

        M_G,0 = G + 5 log10(ϖ/100 mas) − A_G,        (BP − RP)_0 = (BP − RP) − E(BP − RP),

    A_G and E(BP − RP) = A_BP − A_RP from MARCS for the star's own spectrum (``stars.synthetic_photometry``; A₀ = 3.1
    E(B − V)). Per bin, the group (v0's r ≥ ½) against the rest: median labels; the share each evolved cut keeps (the
    quiet sample's ``noise_v3.evolved`` on dereddened M_G,0 and colour; log g < ``LOGG_EVOLVED``). Over the bins with a
    second group, its share by T_eff (``TEFF_EDGES``) and Galactic latitude (``LAT_GROUPS``). And, independent of how
    each bin's fit classed its stars, each star's robust excess r = 1.4826 MAD(y)/median σ (each field's median
    out) by T_eff in every bin, and on a grid of observed BP − RP (``IDENTITY_COLOUR``: Gaia's calibration follows it)
    by the spectra's T_eff (``IDENTITY_TEFF``: the star's physics follows it). vsg01; numbers ``vsg``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    from gaia_asteroseismology.tasks import noise_v3 as nv3
    fit = _run_bins(NOISE_V5_STAR_V1, "star-fit", "star_fit_*.json")
    bins = _v1_held_out_stars(fit)
    path = Path(labels) if labels else support.DATA / "runs" / QUIET_LABELS / "cut" / "labels.npz"
    with np.load(path) as z:
        ls = np.asarray(z["source_id"], np.int64)
        lab = {c: np.asarray(z[f"rvsxp_{c}"], float) for c in ("teff", "logg", "logg_err", "m_h", "ebv")}
    with np.load(support.DATA / "runs" / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz") as z:
        qs = np.asarray(z["source_id"], np.int64)
        qv = {c: np.asarray(z[c], float) for c in ("phot_g_mean_mag", "bp_rp", "parallax", "b")}
    rows = [(d["bin"], st) for d, stars in zip(fit, bins, strict=True) for st in stars]
    sid = np.array([st["source_id"] for _, st in rows], np.int64)
    b = np.array([k for k, _ in rows])
    two = np.array([st["r_v0"] >= 0.5 for _, st in rows])

    def match(ids, cols):
        o = np.argsort(ids)
        i = np.clip(np.searchsorted(ids[o], sid), 0, ids.size - 1)
        hit = ids[o][i] == sid
        return hit, {c: np.where(hit, v[o][i], np.nan) for c, v in cols.items()}
    hl, L = match(ls, lab)
    _, Q = match(qs, qv)
    excess = np.empty(sid.size)
    for n, (_, st) in enumerate(rows):
        y, fov = np.asarray(st["y"], float).copy(), np.asarray(st["fov"])
        for f in (1, 2):
            m = fov == f
            if m.any():
                y[m] -= np.median(y[m])
        excess[n] = 1.4826 * np.median(np.abs(y - np.median(y))) / np.median(st["sigma"])
    syn = SyntheticPhotometry()
    feh = np.clip(L["m_h"], -2.0, 0.5)
    ebv = np.clip(L["ebv"], 0.0, None)
    a_g = syn.extinction("G", L["teff"], L["logg"], feh, ebv, extrapolate=True)
    e_br = (syn.extinction("BP", L["teff"], L["logg"], feh, ebv, extrapolate=True)
            - syn.extinction("RP", L["teff"], L["logg"], feh, ebv, extrapolate=True))
    mg = Q["phot_g_mean_mag"] + 5 * np.log10(np.clip(Q["parallax"], 1e-3, None) / 100)
    mg0, c0 = mg - a_g, Q["bp_rp"] - e_br
    ok = hl & np.isfinite(L["logg"]) & (L["logg_err"] < 0.3) & np.isfinite(a_g) & np.isfinite(e_br)
    dered = mg0 < nv3.main_sequence(c0) - nv3.EVOLVED_MARGIN
    evolved_g = L["logg"] < LOGG_EVOLVED
    lat = np.abs(Q["b"])
    group_bins = [k for k in np.unique(b) if two[b == k].mean() > 0.05]
    gb = ok & np.isin(b, group_bins)
    per_bin = {}
    for k in group_bins:
        s = ok & (b == k)
        t, r = s & two, s & ~two
        per_bin[int(k)] = {name: (float(np.median(v[t])), float(np.median(v[r]))) for name, v in
                           (("teff", L["teff"]), ("logg", L["logg"]), ("ebv", L["ebv"]), ("m_h", L["m_h"]),
                            ("mg0", mg0), ("c0", c0), ("lat", lat))}
        per_bin[int(k)]["kept_dered"] = (float(dered[t].mean()), float(dered[r].mean()))
        per_bin[int(k)]["kept_logg"] = (float(evolved_g[t].mean()), float(evolved_g[r].mean()))
    centres = 0.5 * (TEFF_EDGES[:-1] + TEFF_EDGES[1:])
    k_t = np.digitize(L["teff"], TEFF_EDGES) - 1
    share = {}
    for lo, hi, word in LAT_GROUPS:
        sl = gb & (lat >= lo) & (lat < hi)
        share[word] = [float(two[sl & (k_t == j)].mean()) if np.sum(sl & (k_t == j)) >= 40 else np.nan
                       for j in range(centres.size)]
    share_all = [float(two[gb & (k_t == j)].mean()) if np.sum(gb & (k_t == j)) >= 40 else np.nan
                 for j in range(centres.size)]
    g_ranges = ((9.5, 10.8), (10.8, 12.5), (12.5, 13.5))
    exc = {}
    for glo, ghi in g_ranges:
        sg = ok & (Q["phot_g_mean_mag"] >= glo) & (Q["phot_g_mean_mag"] < ghi)
        exc[(glo, ghi)] = [float(np.median(excess[sg & (k_t == j)])) if np.sum(sg & (k_t == j)) >= 40 else np.nan
                           for j in range(centres.size)]
    with ps.style():
        fig, (a, c) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        for (lo, hi, word), colour in zip(LAT_GROUPS, (ps.COLOURS[1], ps.COLOURS[0], "0.45"), strict=True):
            a.plot(centres, 100 * np.array(share[word]), "o-", ms=6, color=colour, label=f"$|b|$ {word}")
        a.set(xlabel=r"$T_{\rm eff}$ from the spectra [K]", ylabel="noisier group [\\% of stars]")
        a.legend(frameon=False, loc="upper left")
        for (glo, ghi), colour in zip(g_ranges, (ps.COLOURS[2], "0.45", ps.COLOURS[1]), strict=True):
            c.plot(centres, exc[(glo, ghi)], "o-", ms=6, color=colour, label=f"$G$ {glo}--{ghi}")
        c.set(xlabel=r"$T_{\rm eff}$ from the spectra [K]", ylabel="scatter over reported error")
        c.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "vsg01_group_by_temperature.pdf", write)

    def rng_(key, j, fmt):
        v = [per_bin[k][key][j] for k in per_bin]
        return fmt.format(min(v)), fmt.format(max(v))
    nums = {"vsgStars": f"{sid.size:,}".replace(",", "\\,"), "vsgLabelled": f"{100 * ok.mean():.0f}"}
    for key, word, fmt in (("teff", "Teff", "{:.0f}"), ("logg", "Logg", "{:.2f}"), ("ebv", "Ebv", "{:.2f}"),
                           ("m_h", "Mh", "{:.2f}"), ("lat", "Lat", "{:.0f}")):
        for j, who in ((0, "Group"), (1, "Rest")):
            lo, hi = rng_(key, j, fmt)
            nums[f"vsg{word}{who}Lo"], nums[f"vsg{word}{who}Hi"] = lo.replace("-", "$-$"), hi.replace("-", "$-$")
    d_mg = [per_bin[k]["mg0"][1] - per_bin[k]["mg0"][0] for k in per_bin]
    nums["vsgBrighterLo"], nums["vsgBrighterHi"] = f"{min(d_mg):.2f}", f"{max(d_mg):.2f}"
    for key, word in (("kept_dered", "Dered"), ("kept_logg", "Logg")):
        for j, who in ((0, "Group"), (1, "Rest")):
            v = [100 * per_bin[k][key][j] for k in per_bin]
            nums[f"vsgKept{word}{who}Lo"], nums[f"vsgKept{word}{who}Hi"] = f"{min(v):.0f}", f"{max(v):.0f}"
    for i, (clo, chi) in enumerate(IDENTITY_COLOUR):    # the star's temperature or Gaia's colour: the excess on both
        for j, (tlo, thi) in enumerate(zip(IDENTITY_TEFF[:-1], IDENTITY_TEFF[1:], strict=True)):
            sc = ok & (Q["bp_rp"] >= clo) & (Q["bp_rp"] < chi) & (L["teff"] >= tlo) & (L["teff"] < thi)
            nums[f"vsgGrid{'ABCDE'[i]}{'abcde'[j]}"] = f"{np.median(excess[sc]):.2f}" if sc.sum() >= 30 else "--"
    nums["vsgEvolvedLogg"] = f"{100 * evolved_g[ok].mean():.0f}"
    nums["vsgEvolvedDered"] = f"{100 * dered[ok].mean():.0f}"
    for j, word in ((3, "Cool"), (5, "Mid"), (6, "Warm"), (7, "Hot")):
        nums[f"vsgShare{word}"] = f"{100 * share_all[j]:.0f}"
        nums[f"vsgShare{word}T"] = f"{TEFF_EDGES[j]:.0f}--{TEFF_EDGES[j + 1]:.0f}"
    if write:
        support.replace_numbers("vsg", nums)
    return {"stars": {"source_id": sid, "bin": b, "two": two, "ok": ok, "teff": L["teff"], "logg": L["logg"],
                      "bp_rp": Q["bp_rp"], "c0": c0, "lat": lat, "excess": excess, "G": Q["phot_g_mean_mag"]},
            "per_bin": per_bin, "share": share, "share_all": share_all, "excess": {f"{k[0]}-{k[1]}": v for k, v in
                                                                                   exc.items()}, "numbers": nums}


HOT_TABLE = "hot_stars_table.npz"     # data/: one row per quiet star of the whole sample (held-out sky out), plain arrays
HOT_BATCH = 20_000                    # stars per batch through the 3 GB epochs file
HOT_LAGS = {"fields": (95.0, 120.0), "next": (240.0, 270.0), "spin": (340.0, 380.0), "day": (600.0, 2160.0)}
                                      # [min]: the two fields' 106.5 min, the next field 253.5 min, one spin (6 h),
                                      # 10 h to 1.5 d; a signal lasting longer than the lag correlates the pair
HOT_CLIP = 5.0                        # robust σ: epochs beyond it left out of the correlations
HOT_MIN_PAIRS = 5                     # pairs a star needs at a lag for its correlation


def _npz_memmap(path, key: str) -> np.ndarray:
    """Member ``key`` of an uncompressed ``.npz`` as a read-only memory map (np.load reads npz members whole)."""
    import zipfile

    from numpy.lib import format as npf
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(f"{key}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{path}: {key} is compressed, cannot be memory-mapped")
        with open(path, "rb") as fh:
            fh.seek(info.header_offset)
            head = fh.read(30)
            start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
            fh.seek(start)
            version = npf.read_magic(fh)
            read = npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0
            shape, fortran, dtype = read(fh)
            offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def noise_v1_hot_stars_table(refresh: bool = False) -> dict:
    """Every quiet star outside DR4's held-out sky (``NOISE_V5_STAR_V1``'s epochs file, both halves; ``fit_sample``
    marks those its bins draw on: evolved, BP − RP < 1.8, unflagged, G 9.5–13.5; ``evolved`` and ``flagged`` each
    rule alone), with the epochs ``_quiet_stars`` keeps (known field, the
    common windows out, the instrument's drift removed, at least 30), its robust excess

        r = 1.4826 MAD(y − ỹ_field) / median σ,

    ỹ_field each field's median; the correlation of its residuals z = (y − ỹ)/(1.4826 MAD) between epochs a lag apart,
    ρ = ⟨z_i z_j⟩ over pairs with |z| < ``HOT_CLIP`` at each of ``HOT_LAGS`` (white noise: 0; a signal of variance
    share f lasting longer than the lag: ~f); its G bin, half, Galactic and equatorial position, the spectra's labels (NaN where
    none) and, where the v0 per-star fit saw it, v0's class responsibility r_v0 (NaN elsewhere). One pass over the 3 GB
    epochs file in batches of ``HOT_BATCH``, memory-mapped (~1.5 min); cached in ``data/`` (``HOT_TABLE``)."""
    import warnings

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.stars.quality_flags import binary_or_blend
    from gaia_asteroseismology.tasks import noise_v3 as nv3
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    cache = support.DATA / HOT_TABLE
    if cache.exists() and not refresh:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    cfg = noise_v5_star_v1_run(local=False).stages[0].config
    runs = support.DATA / "runs"
    epochs = runs / cfg["epochs"]
    edges = np.array([float(x) for x in cfg["g_edges"].split(",")])
    with np.load(epochs, mmap_mode="r") as f:
        fit_rows = nv3.quiet_rows(f, runs / cfg["flags"], runs / cfg["sources"], edges[0], edges[-1])
        sid_all, G_all, C_all = (np.asarray(f[k]) for k in ("source_id", "G", "bp_rp"))
    rows = np.flatnonzero(~leave_out(sid_all, HELD_OUT))         # DR4's held-out sky never read
    drift = InstrumentFit.from_npz(runs / cfg["instrument"]).drift_curve()
    Y, S, M, T, F = (_npz_memmap(epochs, k) for k in ("y", "sigma", "mask", "t", "fov"))
    n = rows.size
    excess, n_ep, sig = np.full(n, np.nan), np.zeros(n, int), np.full(n, np.nan)
    rho = {name: np.full(n, np.nan) for name in HOT_LAGS}
    for a in range(0, n, HOT_BATCH):
        r = rows[a:a + HOT_BATCH]
        y, s, m, t, fv = (np.array(X[r]) for X in (Y, S, M, T, F))
        keep = m & np.isin(fv, (1, 2)) & ~in_common_windows(np.where(m, t, 0.0), cfg["windows"])
        y = np.where(keep, y, np.nan)
        if drift is not None:
            y[keep] -= drift(t[keep], np.zeros(int(keep.sum()), int))
        with warnings.catch_warnings():          # all-NaN rows (a star without a field) give NaN, left so
            warnings.simplefilter("ignore")
            for fld in (1, 2):
                med = np.nanmedian(np.where(fv == fld, y, np.nan), axis=1)
                y = np.where(fv == fld, y - np.nan_to_num(med)[:, None], y)
            mad = np.nanmedian(np.abs(y - np.nanmedian(y, axis=1)[:, None]), axis=1)
            sg = np.nanmedian(np.where(keep, s, np.nan), axis=1)
        excess[a:a + r.size] = 1.4826 * mad / sg
        z = (y - np.nanmedian(y, axis=1)[:, None]) / (1.4826 * mad[:, None])
        z = np.where(np.abs(z) < HOT_CLIP, z, np.nan)
        tm = t * 1440.0                                            # [min]
        for name, (lo, hi) in HOT_LAGS.items():                    # the residuals' correlation at each lag
            num, cnt = np.zeros(r.size), np.zeros(r.size)
            for k in (1, 2, 3):
                dt = tm[:, k:] - tm[:, :-k]
                p = z[:, k:] * z[:, :-k]
                w = (dt >= lo) & (dt < hi) & np.isfinite(p)
                num += np.where(w, p, 0.0).sum(axis=1)
                cnt += w.sum(axis=1)
            with np.errstate(invalid="ignore"):
                rho[name][a:a + r.size] = np.where(cnt >= HOT_MIN_PAIRS, num / cnt, np.nan)
        n_ep[a:a + r.size] = keep.sum(axis=1)
        sig[a:a + r.size] = sg
    sid, G, C = sid_all[rows], G_all[rows], C_all[rows]
    good = n_ep >= cfg.get("min_epochs", 30)
    with np.load(runs / cfg["sources"]) as z:
        qs = np.asarray(z["source_id"], np.int64)
        o = np.argsort(qs)
        j = np.clip(np.searchsorted(qs[o], sid), 0, qs.size - 1)
        plx, plx_e = (np.where(qs[o][j] == sid, np.asarray(z[c], float)[o][j], np.nan)
                      for c in ("parallax", "parallax_error"))
    out = {"source_id": sid, "G": G, "bp_rp": C, "bin": np.searchsorted(edges, G, side="right") - 1,
           "half": nv3._half(sid), "excess": np.where(good, excess, np.nan), "epochs": n_ep, "sigma": sig,
           "fit_sample": np.isin(rows, fit_rows), "evolved": nv3.evolved(G, C, plx, plx_e),
           "flagged": binary_or_blend(sid, runs / cfg["flags"])["flagged"], **{f"rho_{k}": v for k, v in rho.items()}}

    def match(ids, cols):
        o = np.argsort(ids)
        i = np.clip(np.searchsorted(ids[o], sid), 0, ids.size - 1)
        hit = ids[o][i] == sid
        return {c: np.where(hit, np.asarray(v, float)[o][i], np.nan) for c, v in cols.items()}
    with np.load(runs / cfg["sources"]) as z:
        out.update(match(np.asarray(z["source_id"], np.int64), {c: z[c] for c in ("l", "b", "ra", "dec", "parallax")}))
    with np.load(runs / QUIET_LABELS / "cut" / "labels.npz") as z:
        out.update(match(np.asarray(z["source_id"], np.int64),
                         {c: z[f"rvsxp_{c}"] for c in ("teff", "logg", "logg_err", "m_h", "ebv", "teff_err")}))
    v0 = _run_bins(NOISE_V5_STAR, "star-fit", "star_fit_*.json")
    out.update(match(np.concatenate([np.asarray(d["source_id"], np.int64) for d in v0]),
                     {"r_v0": np.concatenate([np.asarray(d["star_r"], float) for d in v0])}))
    np.savez(cache, **out)
    return out


def _hot_light_curves(source_id) -> list[dict]:
    """The light curves ``noise_v1_hot_stars_table`` measured, for the stars ``source_id`` (none in DR4's held-out
    sky): ``t`` [d], ``y`` (drift and each field's median out) and ``sigma`` [ppt], ``fov``, the epochs it keeps."""
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    sid = np.asarray(source_id, np.int64)
    if leave_out(sid, HELD_OUT).any():
        raise ValueError("a star in DR4's held-out sky")
    cfg = noise_v5_star_v1_run(local=False).stages[0].config
    runs = support.DATA / "runs"
    epochs = runs / cfg["epochs"]
    all_sid = np.asarray(_npz_memmap(epochs, "source_id"))
    o = np.argsort(all_sid)
    rows = o[np.searchsorted(all_sid[o], sid)]
    drift = InstrumentFit.from_npz(runs / cfg["instrument"]).drift_curve()
    Y, S, M, T, F = (_npz_memmap(epochs, k) for k in ("y", "sigma", "mask", "t", "fov"))
    out = []
    for r in rows:
        y, s, m, t, fv = (np.array(X[r]) for X in (Y, S, M, T, F))
        keep = m & np.isin(fv, (1, 2)) & ~in_common_windows(np.where(m, t, 0.0), cfg["windows"])
        t, y, s, fv = t[keep], y[keep], s[keep], fv[keep]
        if drift is not None:
            y = y - drift(t, np.zeros(t.size, int))
        for fld in (1, 2):
            if (fv == fld).any():
                y[fv == fld] -= np.median(y[fv == fld])
        out.append({"source_id": int(all_sid[r]), "t": t, "y": y, "sigma": s, "fov": fv})
    return out


HOT_TEFF = 6300.0                     # [K]: the hot stars of the periodogram classes (the excess has risen by here)
HOT_COOL = 6000.0                     # [K]: the cool stars, below it
HOT_NOISY, HOT_QUIET = 1.6, 1.1       # relative excess (``_hot_relative``) above which a star is noisy, below quiet
HOT_CLASS_STARS = 250                 # stars drawn per class for the periodograms
HOT_TOP = 100                         # and the hot stars of largest relative excess, all taken
HOT_BANDS = {"slow": (0.01, 0.3), "gdor": (0.3, 4.0), "dsct": (4.0, 50.0)}   # [d⁻¹]
HOT_DF = 2.5e-4                       # [d⁻¹]: the grid's step, about 1/(2 × the 5.4-year baseline)
HOT_VISIT_GAP = 1.5                   # [d]: epochs closer than this belong to one visit
HOT_PERIODOGRAMS = "hot_stars_periodograms.npz"   # data/: the periodogram reads, plain arrays


def _hot_relative(T: dict) -> np.ndarray:
    """Each star's excess over the median excess of the stars of 5 400–6 000 K in its half-magnitude of G (the
    excess grows with G: the error model's, not the star's), so that 1 is a typical cool star at its brightness."""
    G, e, te = T["G"], T["excess"], T["teff"]
    k = np.clip(np.floor((G - 7.5) / 0.5).astype(int), 0, 11)
    ref = np.isfinite(e) & (te >= 5400) & (te < 6000)
    out = np.full(e.size, np.nan)
    for j in np.unique(k):
        s = k == j
        if np.sum(s & ref) >= 30:
            out[s] = e[s] / np.median(e[s & ref])
    return out


def _visits(t, gap: float = HOT_VISIT_GAP) -> np.ndarray:
    """Each epoch's visit number: epochs (``t`` sorted) closer than ``gap`` days share one."""
    return np.concatenate([[0], np.cumsum(np.diff(t) > gap)])


def _hot_periodogram_row(lc: dict, seed: int) -> dict:
    """One star's Lomb–Scargle reads (epochs beyond ``HOT_CLIP`` robust σ out): in each of ``HOT_BANDS`` the highest
    power and its frequency, for the light curve, for it shuffled over all epochs (white noise on the same times),
    and shuffled within each visit (``HOT_VISIT_GAP``: keeps every signal slower than a visit, scrambles the hours)."""
    from astropy.timeseries import LombScargle
    t, y = lc["t"], lc["y"]
    mad = 1.4826 * np.median(np.abs(y - np.median(y)))
    keep = np.abs(y - np.median(y)) < HOT_CLIP * mad
    t, y = t[keep], y[keep]
    rng = np.random.default_rng(seed)
    yw = rng.permutation(y)
    v = _visits(t)
    yv = y.copy()
    for j in np.unique(v):
        idx = np.flatnonzero(v == j)
        yv[idx] = y[rng.permutation(idx)]
    row = {"n": t.size}
    for word, yy in (("", y), ("_white", yw), ("_visit", yv)):
        fr = np.arange(HOT_BANDS["slow"][0], HOT_BANDS["dsct"][1], HOT_DF)
        p = LombScargle(t, yy).power(fr, method="fast")
        for band, (lo, hi) in HOT_BANDS.items():
            s = (fr >= lo) & (fr < hi)
            i = np.argmax(p[s])
            row[f"{band}{word}"], row[f"{band}_f{word}"] = float(p[s][i]), float(fr[s][i])
    return row


def noise_v1_hot_stars_periodograms(refresh: bool = False, threads: int = 8) -> dict:
    """The pulsator test on the light curves. From the fit sample (``noise_v1_hot_stars_table``), four classes of
    ``HOT_CLASS_STARS`` stars each, by the spectra's T_eff (hot ≥ ``HOT_TEFF``, cool < ``HOT_COOL``) and relative excess
    (``_hot_relative``: noisy ≥ ``HOT_NOISY``, quiet < ``HOT_QUIET``), and the ``HOT_TOP`` hot stars of largest excess;
    each star's ``_hot_periodogram_row`` on a grid of step ``HOT_DF`` from 0.01 to 50 d⁻¹ (~3 × 1 100 periodograms,
    ~5 min on 8 threads). Cached in ``data/`` (``HOT_PERIODOGRAMS``)."""
    from concurrent.futures import ThreadPoolExecutor
    cache = support.DATA / HOT_PERIODOGRAMS
    if cache.exists() and not refresh:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    T = noise_v1_hot_stars_table()
    rel = _hot_relative(T)
    fs = T["fit_sample"] & np.isfinite(rel) & np.isfinite(T["teff"])
    hot, cool = T["teff"] >= HOT_TEFF, T["teff"] < HOT_COOL
    rng = np.random.default_rng(2026)
    classes = {"hot_noisy": fs & hot & (rel >= HOT_NOISY), "hot_quiet": fs & hot & (rel < HOT_QUIET),
               "cool_noisy": fs & cool & (rel >= HOT_NOISY), "cool_quiet": fs & cool & (rel < HOT_QUIET)}
    idx, cls = [], []
    for c, (name, s) in enumerate(classes.items()):
        pick = rng.choice(np.flatnonzero(s), min(HOT_CLASS_STARS, int(s.sum())), replace=False)
        idx += pick.tolist()
        cls += [c] * pick.size
    top = np.flatnonzero(fs & hot)[np.argsort(-rel[fs & hot])][:HOT_TOP]
    idx += top.tolist()
    cls += [len(classes)] * top.size
    idx, cls = np.array(idx), np.array(cls)
    lcs = _hot_light_curves(T["source_id"][idx])
    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(lambda a: _hot_periodogram_row(*a), zip(lcs, range(len(lcs)))))
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out.update(row=idx, cls=cls, classes=np.array([*classes, "hot_top"]), source_id=T["source_id"][idx],
               rel=rel[idx], teff=T["teff"][idx], logg=T["logg"][idx], G=T["G"][idx])
    np.savez(cache, **out)
    return out


HOT_CUT_TEFF = nv3_cut.HOT_CUT_TEFF    # [K]: the cut keeps stars with a spectral T_eff below this (and a label)
HOT_SKY_LEVEL = 3                     # HEALPix level of vsh05's maps (nside 8, 54 deg²)
HOT_SKY_MIN = 20                      # stars a pixel needs (vsh05)
HOT_REGIONS = (("inner Galaxy", lambda l, b: (np.abs(l) < 30) & (np.abs(b) < 10)),
               ("plane, 30-150 deg", lambda l, b: (np.abs(l) >= 30) & (np.abs(l) < 150) & (np.abs(b) < 10)),
               ("anticentre", lambda l, b: (np.abs(l) >= 150) & (np.abs(b) < 10)),
               ("|b| 10-30 deg", lambda l, b: (np.abs(b) >= 10) & (np.abs(b) < 30)),
               ("|b| 30-60 deg", lambda l, b: (np.abs(b) >= 30) & (np.abs(b) < 60)),
               ("|b| over 60 deg", lambda l, b: np.abs(b) >= 60))     # l wrapped to [−180°, 180°)


def hot_cut(teff, logg) -> np.ndarray:
    """The stars the cut keeps: a spectral T_eff below ``HOT_CUT_TEFF`` (and both labels). Above it every quiet star's
    excess steps up by ~12 % (5 900–6 100 K: 0.98–0.99 of the cool median; 6 250–6 400 K: 1.12–1.13), at every
    latitude and at low reddening too; adding log g (the strip's slant: warm stars of log g < 3.6) changes little."""
    teff, logg = np.asarray(teff, float), np.asarray(logg, float)
    return np.isfinite(teff) & np.isfinite(logg) & (teff < HOT_CUT_TEFF)


def _robust_spread(x) -> float:
    """1.4826 MAD of ln x."""
    v = np.log(np.asarray(x, float)[np.isfinite(x)])
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _hot_pixel_maps(T: dict, rel: np.ndarray, keep: np.ndarray, level: int = HOT_SKY_LEVEL) -> dict:
    """Per HEALPix pixel (nested, ICRS, ``level``) with at least ``HOT_SKY_MIN`` stars: the share hot (T_eff ≥
    ``HOT_CUT_TEFF`` among the labelled), v0's group share (held-out half), the median relative excess, all and
    ``keep``."""
    import healpy as hp
    ns = 2**level
    pix = hp.ang2pix(ns, T["ra"], T["dec"], nest=True, lonlat=True)
    n = hp.nside2npix(ns)
    lab = np.isfinite(T["teff"])
    held = np.isfinite(T["r_v0"])

    def stat(sel, v, f):
        out = np.full(n, np.nan)
        order = np.argsort(pix[sel])
        p, x = pix[sel][order], v[sel][order]
        cut = np.flatnonzero(np.diff(p)) + 1
        for pp, xx in zip(np.split(p, cut), np.split(x, cut), strict=True):
            if pp.size >= HOT_SKY_MIN:
                out[pp[0]] = f(xx)
        return out
    base = np.isfinite(rel)
    return {"hot": stat(base & lab, (T["teff"] >= HOT_CUT_TEFF).astype(float), np.mean),
            "group": stat(base & held, (T["r_v0"] >= 0.5).astype(float), np.mean),
            "group_cut": stat(base & held & keep, (T["r_v0"] >= 0.5).astype(float), np.mean),
            "rel": stat(base, rel, np.median), "rel_cut": stat(base & keep, rel, np.median)}


def noise_v1_hot_stars_cut(write: bool = True, sample: str = "fit") -> dict:
    """The cut (``hot_cut``) on the whole quiet sample outside DR4's held-out sky (``noise_v1_hot_stars_table``;
    ``sample`` "fit": the stars the noise fit's bins draw on, evolved, unflagged, G 9.5–13.5; "all": every quiet star of
    G 7.5–13.5, dwarfs and flagged too): per G bin the stars it removes, the relative excess (``_hot_relative``) before
    and after (median, spread 1.4826 MAD of ln r, 90th percentile, share above ``HOT_NOISY``), v0's group share before
    and after. vsh01: the excess on the Kiel diagram with the cut, and against T_eff; vsh02: what the cut removes by G
    bin and the excess's distribution before and after (``_all`` appended for "all"). Numbers ``vshFit``/``vshAll``."""
    import matplotlib.pyplot as plt
    T = noise_v1_hot_stars_table()
    rel = _hot_relative(T)
    S = (T["fit_sample"] if sample == "fit" else np.ones(rel.size, bool)) & np.isfinite(rel)
    keep = hot_cut(T["teff"], T["logg"])
    two, held = T["r_v0"] >= 0.5, np.isfinite(T["r_v0"])
    edges = [float(x) for x in noise_v5_star_v1_run(local=False).stages[0].config["g_edges"].split(",")]
    gb = T["bin"] if sample == "fit" else np.searchsorted(np.r_[7.5, 8.5, edges[1:]], T["G"], side="right") - 1
    labels = ([f"{a:.2f}--{b:.2f}" for a, b in zip(edges[:-1], edges[1:], strict=True)] if sample == "fit" else
              [f"{a:.2f}--{b:.2f}" for a, b in zip([7.5, 8.5, *edges[1:-1]], [8.5, *edges[1:]], strict=True)])
    per_bin = []
    for k in range(len(labels)):
        s = S & (gb == k)
        if not s.any():
            continue
        r0, r1 = rel[s], rel[s & keep]
        per_bin.append({"bin": k, "g": labels[k], "stars": int(s.sum()), "removed": int(np.sum(s & ~keep)),
                        "removed_share": float(np.mean(~keep[s])),
                        "median": (float(np.median(r0)), float(np.median(r1))),
                        "spread": (_robust_spread(r0), _robust_spread(r1)),
                        "q90": (float(np.quantile(r0, 0.9)), float(np.quantile(r1, 0.9))),
                        "noisy": (float(np.mean(r0 > HOT_NOISY)), float(np.mean(r1 > HOT_NOISY))),
                        "group": (float(two[s & held].mean()) if np.sum(s & held) >= 30 else np.nan,
                                  float(two[s & held & keep].mean()) if np.sum(s & held & keep) >= 30 else np.nan)})
    tot = {"stars": int(S.sum()), "removed": int(np.sum(S & ~keep)), "unlabelled": int(np.sum(S & ~np.isfinite(T["teff"]))),
           "median": (float(np.median(rel[S])), float(np.median(rel[S & keep]))),
           "spread": (_robust_spread(rel[S]), _robust_spread(rel[S & keep])),
           "q90": (float(np.quantile(rel[S], 0.9)), float(np.quantile(rel[S & keep], 0.9))),
           "noisy": (float(np.mean(rel[S] > HOT_NOISY)), float(np.mean(rel[S & keep] > HOT_NOISY))),
           "group": (float(two[S & held].mean()), float(two[S & held & keep].mean())),
           "group_removed": float(np.mean(~keep[S & held & two])), "rest_removed": float(np.mean(~keep[S & held & ~two]))}
    te, lg = T["teff"], T["logg"]
    t_edges, g_edges = np.arange(4400, 7001, 100), np.arange(2.0, 4.71, 0.1)
    grid = np.full((g_edges.size - 1, t_edges.size - 1), np.nan)
    it, ig = np.digitize(te, t_edges) - 1, np.digitize(lg, g_edges) - 1
    for i in range(g_edges.size - 1):
        for j in range(t_edges.size - 1):
            s = S & (ig == i) & (it == j)
            if s.sum() >= 30:
                grid[i, j] = np.median(rel[s])
    t_fine = np.arange(4500, 6901, 50)
    med_t = [np.median(rel[S & (te >= a) & (te < a + 50)]) if np.sum(S & (te >= a) & (te < a + 50)) >= 50 else np.nan
             for a in t_fine]
    noisy_t = [np.mean(rel[S & (te >= a) & (te < a + 50)] > HOT_NOISY)
               if np.sum(S & (te >= a) & (te < a + 50)) >= 50 else np.nan for a in t_fine]
    tag = "" if sample == "fit" else "_all"
    with ps.style():
        fig, (a, c) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        im = a.pcolormesh(t_edges, g_edges, grid, cmap=ps.DIVERGING, vmin=0.7, vmax=1.3, shading="flat")
        a.axvline(HOT_CUT_TEFF, color="k", lw=1.5, ls="--")
        a.set(xlim=(7000, 4400), ylim=(4.7, 2.0), xlabel=r"$T_{\rm eff}$ from the spectra [K]",
              ylabel=r"$\log g$ from the spectra")
        fig.colorbar(im, ax=a, label="scatter over the cool stars'")
        c.plot(t_fine + 25, med_t, "o-", ms=4, color=ps.COLOURS[0], label="median")
        c.set(xlabel=r"$T_{\rm eff}$ from the spectra [K]", ylabel="scatter over the cool stars'")
        c2 = c.twinx()
        c2.plot(t_fine + 25, 100 * np.array(noisy_t), "s-", ms=4, color=ps.COLOURS[3])
        c2.set_ylabel(f"stars above {HOT_NOISY} [\\%]", color=ps.COLOURS[3])
        c.axvline(HOT_CUT_TEFF, color="k", lw=1.5, ls="--")
        c.text(0.04, 0.92, "median", transform=c.transAxes, color=ps.COLOURS[0])
        fig.tight_layout()
        ps.save(fig, f"vsh01_excess_kiel{tag}.pdf", write)
        fig, (a, c) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        x = np.arange(len(per_bin))
        a.bar(x, [100 * p["removed_share"] for p in per_bin], color=ps.COLOURS[0])
        a.set_xticks(x, [p["g"] for p in per_bin], rotation=60, fontsize=9)
        a.set(xlabel="$G$ bin", ylabel="stars the cut removes [\\%]")
        hb = np.geomspace(0.4, 5, 60)
        c.hist(rel[S], hb, histtype="step", lw=2, color="0.45", label="all")
        c.hist(rel[S & keep], hb, histtype="step", lw=2, color=ps.COLOURS[0], label="kept")
        c.hist(rel[S & ~keep], hb, histtype="step", lw=2, color=ps.COLOURS[3], label="removed")
        c.set(xscale="log", yscale="log", xlabel="scatter over the cool stars'", ylabel="stars")
        c.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        c.xaxis.set_minor_formatter(plt.NullFormatter())
        c.legend(frameon=False, loc="upper right", fontsize=10)
        fig.tight_layout()
        ps.save(fig, f"vsh02_cut_by_bin{tag}.pdf", write)
    W = "Fit" if sample == "fit" else "All"        # vshFit…, vshAll…: neither prefix holds the other

    def pc(v):
        return f"{100 * v:.0f}"
    nums = {f"vsh{W}Teff": f"{HOT_CUT_TEFF:.0f}", f"vsh{W}Stars": f"{tot['stars']:,}".replace(",", "\\,"),
            f"vsh{W}Removed": f"{tot['removed']:,}".replace(",", "\\,"),
            f"vsh{W}RemovedShare": pc(tot["removed"] / tot["stars"]),
            f"vsh{W}GroupRemoved": pc(tot["group_removed"]), f"vsh{W}RestRemoved": pc(tot["rest_removed"]),
            f"vsh{W}Unlabelled": f"{tot['unlabelled']:,}".replace(",", "\\,")}
    for key, word, f in (("median", "Median", "{:.2f}"), ("spread", "Spread", "{:.3f}"), ("q90", "Qninety", "{:.2f}"),
                         ("noisy", "Noisy", None), ("group", "Group", None)):
        for j, when in ((0, "Before"), (1, "After")):
            v = tot[key][j]
            nums[f"vsh{W}{word}{when}"] = pc(v) if f is None else f.format(v)
    for p in per_bin:
        nums[f"vsh{W}Bin{'ABCDEFGHIJKL'[p['bin']]}Removed"] = pc(p["removed_share"])
    if write:
        support.replace_numbers(f"vsh{W}", nums)
    return {"per_bin": per_bin, "total": tot, "numbers": nums}


HOT_ETA = "dr4-quiet-refit-v2/unflagged/instrument.npz"   # the quiet stars' sky term η (level 4, nested, ICRS)


def _held_out_pixels(level: int) -> np.ndarray:
    """The HEALPix pixels (nested, ICRS, ``level``) that touch DR4's held-out sky: any of 64 sub-pixels' level-12
    pixels (as Gaia source_ids) in it."""
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    n = 12 * 4**level
    sub = 4 ** (12 - level)
    q = (np.arange(64) * sub // 64 + sub // 128).astype(np.int64)
    pix12 = np.arange(n, dtype=np.int64)[:, None] * sub + q[None, :]
    return leave_out((pix12 * ps.GAIA_ID_SHIFT).ravel(), HELD_OUT).reshape(n, 64).any(axis=1)


def noise_v1_hot_stars_sky(write: bool = True) -> dict:
    """The hot stars and the sky (fit sample, ``noise_v1_hot_stars_table``). vsh05: per level-``HOT_SKY_LEVEL`` pixel,
    the share of hot stars (T_eff ≥ ``HOT_CUT_TEFF``), v0's group share before and after the cut, the median relative
    excess before and after, and the quiet stars' sky term η (``HOT_ETA``: the extra jitter towards the inner Galaxy and
    the anticentre). vsh06: by region (``HOT_REGIONS``), the median excess before and after the cut beside the mean
    η, and the excess after the cut by ecliptic latitude |β| within each |b| band (Gaia's scanning law gives the
    fewest epochs near the ecliptic, which crosses the plane at the Galactic centre and anticentre). Spearman ρ of
    the level-4 pixels' median ln(excess) with η, before and after the cut. Numbers ``vshSky``."""
    import astropy.units as u
    import healpy as hp
    import matplotlib.pyplot as plt
    from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord
    from scipy.stats import spearmanr
    T = noise_v1_hot_stars_table()
    rel = _hot_relative(T)
    S = T["fit_sample"] & np.isfinite(rel)
    keep = hot_cut(T["teff"], T["logg"])
    sub = {k: v[S] for k, v in T.items()}
    maps = _hot_pixel_maps(sub, rel[S], keep[S])
    with np.load(support.DATA / "runs" / HOT_ETA) as z:
        eta, n_eta = np.asarray(z["eta"], float), np.asarray(z["n_pixel"])
    eta_level = int(round(np.log2(hp.npix2nside(eta.size))))
    eta_map = np.where((n_eta > 0) & ~_held_out_pixels(eta_level), eta, np.nan)   # the held-out sky never shown
    m4 = _hot_pixel_maps(sub, rel[S], keep[S], level=eta_level)
    rho = {}
    for key in ("rel", "rel_cut"):
        ok = np.isfinite(m4[key]) & np.isfinite(eta_map)
        rho[key] = (float(spearmanr(np.log(m4[key][ok]), eta_map[ok])[0]), int(ok.sum()))
    ok = np.isfinite(m4["hot"]) & np.isfinite(eta_map)
    rho["hot"] = (float(spearmanr(m4["hot"][ok], eta_map[ok])[0]), int(ok.sum()))
    l, b = (T["l"] + 180) % 360 - 180, T["b"]
    ra, dec = hp.pix2ang(hp.npix2nside(eta.size), np.arange(eta.size), nest=True, lonlat=True)
    gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    lp, bp = (gal.l.deg + 180) % 360 - 180, gal.b.deg
    regions = []
    for word, f in HOT_REGIONS:
        s = S & f(l, b)
        regions.append({"region": word, "stars": int(s.sum()), "before": float(np.median(rel[s])),
                        "after": float(np.median(rel[s & keep])), "hot": float(np.mean(~keep[s])),
                        "eta": float(np.nanmean(eta_map[f(lp, bp)]))})
    beta = SkyCoord(ra=T["ra"] * u.deg, dec=T["dec"] * u.deg).transform_to(BarycentricTrueEcliptic()).lat.deg
    beta_edges = (0, 15, 30, 45, 60, 90)
    b_bands = ((0, 10), (10, 30), (30, 90))
    by_beta = {}
    for blo, bhi in b_bands:
        row = []
        for a, c in zip(beta_edges[:-1], beta_edges[1:], strict=True):
            s = S & keep & (np.abs(b) >= blo) & (np.abs(b) < bhi) & (np.abs(beta) >= a) & (np.abs(beta) < c)
            row.append(float(np.median(rel[s])) if s.sum() >= 50 else np.nan)
        by_beta[(blo, bhi)] = row
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 7.6))
        ps.sky_map(fig, 321, 100 * maps["hot"], "hot stars [\\% of stars]", vmin=0, vmax=80)
        ps.sky_map(fig, 322, eta_map, r"quiet stars' sky term $\eta$", cmap=ps.DIVERGING, centre=0.0, vmin=-0.3,
                   vmax=0.3)
        ps.sky_map(fig, 323, 100 * maps["group"], "noisier group [\\%], all", vmin=0, vmax=25)
        ps.sky_map(fig, 324, 100 * maps["group_cut"], "noisier group [\\%], after the cut", vmin=0, vmax=25)
        ps.sky_map(fig, 325, maps["rel"], "median excess, all", cmap=ps.DIVERGING, centre=1.0, vmin=0.8, vmax=1.2)
        ps.sky_map(fig, 326, maps["rel_cut"], "median excess, after the cut", cmap=ps.DIVERGING, centre=1.0, vmin=0.8,
                   vmax=1.2)
        fig.tight_layout()
        ps.save(fig, "vsh05_hot_stars_sky.pdf", write)
        fig, (a, c) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.8))
        x = np.arange(len(regions))
        a.bar(x - 0.2, [r["before"] - 1 for r in regions], 0.4, bottom=1, color="0.6", label="all")
        a.bar(x + 0.2, [r["after"] - 1 for r in regions], 0.4, bottom=1, color=ps.COLOURS[0], label="after the cut")
        a.plot(x, [1 + r["eta"] for r in regions], "D", color=ps.COLOURS[3], ms=7, label=r"$1+\eta$, quiet stars' sky term")
        a.set_xticks(x, [r["region"].replace("|b|", "$|b|$").replace(" deg", r"$^\circ$").replace(" over ", " $>$ ")
                         for r in regions],
                     rotation=50, ha="right", fontsize=10)
        a.set(ylabel="median excess", ylim=(0.85, 1.2))
        a.axhline(1, color="0.3", lw=0.8)
        a.legend(frameon=False, fontsize=9, loc="upper right")
        bc = 0.5 * (np.array(beta_edges[:-1]) + np.array(beta_edges[1:]))
        for (blo, bhi), colour in zip(b_bands, (ps.COLOURS[3], ps.COLOURS[2], ps.COLOURS[0]), strict=True):
            c.plot(bc, by_beta[(blo, bhi)], "o-", color=colour, label=f"$|b|$ {blo}--{bhi}$^\\circ$")
        c.set(xlabel=r"ecliptic latitude $|\beta|$ [deg]", ylabel="median excess after the cut")
        c.legend(frameon=False, fontsize=10)
        fig.tight_layout()
        ps.save(fig, "vsh06_excess_by_region.pdf", write)
    nums = {"vshSkyRhoBefore": f"{rho['rel'][0]:.2f}", "vshSkyRhoAfter": f"{rho['rel_cut'][0]:.2f}",
            "vshSkyRhoHot": f"{rho['hot'][0]:.2f}", "vshSkyPixels": str(rho["rel"][1])}
    for r, word in zip(regions, ("Inner", "Plane", "Anti", "Low", "Mid", "High"), strict=True):
        nums[f"vshSky{word}Before"] = f"{100 * (r['before'] - 1):+.0f}".replace("-", "$-$")
        nums[f"vshSky{word}After"] = f"{100 * (r['after'] - 1):+.0f}".replace("-", "$-$")
        nums[f"vshSky{word}Hot"] = f"{100 * r['hot']:.0f}"
        nums[f"vshSky{word}Eta"] = f"{r['eta']:+.2f}".replace("-", "$-$")
    if write:
        support.replace_numbers("vshSky", nums)
    return {"regions": regions, "rho": rho, "by_beta": {f"{k[0]}-{k[1]}": v for k, v in by_beta.items()},
            "numbers": nums}


HOT_FAP = 0.01                        # a band's peak is a detection above the 99th percentile of the controls' peaks
HOT_EXAMPLES = 4                      # vsh04's rows: the hot stars of most significant δ Sct-band peak, a cool noisy one
HOT_CLASS_WORDS = {"hot_noisy": "hot, noisy", "hot_quiet": "hot, quiet", "cool_noisy": "cool, noisy",
                   "cool_quiet": "cool, quiet", "hot_top": "hot, noisiest 100"}


def _hot_spectrum(lc: dict, f_max: float = 50.0):
    """One star's Lomb–Scargle power in ppt² (A² = 4 P_psd/N, y in ppt; epochs beyond ``HOT_CLIP`` robust σ out) on
    the ``HOT_DF`` grid from 0.01 d⁻¹ to ``f_max``; returns (f [d⁻¹], power, t, y [ppt])."""
    from astropy.timeseries import LombScargle
    t, y = lc["t"], 1e3 * lc["y"]
    mad = 1.4826 * np.median(np.abs(y - np.median(y)))
    keep = np.abs(y - np.median(y)) < HOT_CLIP * mad
    t, y = t[keep], y[keep]
    fr = np.arange(0.01, f_max, HOT_DF)
    p = LombScargle(t, y, normalization="psd").power(fr, method="fast")
    return fr, 4 * p / t.size, t, y


def noise_v1_hot_stars_pulsators(write: bool = True) -> dict:
    """Are the hot noisy stars pulsators? (1) Over the whole fit sample (``noise_v1_hot_stars_table``), the residuals'
    correlation at the lags of Gaia's sampling (``HOT_LAGS``: the two fields' 106.5 min, 253.5 min, one 6 h spin, 10 h
    to 1.5 d) for hot (≥ ``HOT_TEFF``) and cool (< ``HOT_COOL``) stars, noisy (relative excess ≥ ``HOT_NOISY``) and
    quiet (< ``HOT_QUIET``): a signal lasting longer than a lag correlates its pairs, white noise (the instrument's,
    or pulsations faster than the lag) does not. (2) From ``noise_v1_hot_stars_periodograms``: per class and band
    (``HOT_BANDS``: slow, γ Dor, δ Sct) the share of stars whose highest peak exceeds the 99th percentile of the
    controls' peaks (``HOT_FAP``; white: shuffled over all epochs; visit: shuffled within visits, which keeps every
    signal slower than a visit), and of the detections the share at Gaia's sampling aliases (within 0.02 d⁻¹ of a
    multiple of 4 d⁻¹, the spin; of 13.52 d⁻¹, the fields' 106.5 min); and the share of stars whose peak beats their own
    visit-shuffled peak (½ without a signal faster than a visit; Wilcoxon's signed-rank p on the log ratio). (3) The excess on the Kiel diagram is vsh01.
    vsh03: (1) as covariance in units of the cool stars' variance, and (2)'s paired share; vsh04: light curves, spectra in µHz and folds of the hot stars of most significant δ Sct-band
    peak and of the most significant cool noisy star in the slow band. Numbers ``vshPul``."""
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    T = noise_v1_hot_stars_table()
    rel = _hot_relative(T)
    fs = T["fit_sample"] & np.isfinite(rel) & np.isfinite(T["teff"])
    hot, cool = T["teff"] >= HOT_TEFF, T["teff"] < HOT_COOL
    groups = {"hot_noisy": fs & hot & (rel >= HOT_NOISY), "hot_quiet": fs & hot & (rel < HOT_QUIET),
              "cool_noisy": fs & cool & (rel >= HOT_NOISY), "cool_quiet": fs & cool & (rel < HOT_QUIET)}
    lag_x = {"fields": 106.5 / 60, "next": 253.5 / 60, "spin": 6.0, "day": 24.0}   # [h], the day lag's middle
    rho = {g: {k: float(np.nanmedian(T[f"rho_{k}"][s])) for k in HOT_LAGS} for g, s in groups.items()}
    cov = {g: {k: float(np.nanmedian(T[f"rho_{k}"][s] * rel[s] ** 2)) for k in HOT_LAGS} for g, s in groups.items()}
    P = noise_v1_hot_stars_periodograms()
    names = [str(c) for c in P["classes"]]
    det = {}
    for band in HOT_BANDS:
        thr = {c: np.quantile(P[f"{band}_{c}"], 1 - HOT_FAP) for c in ("white", "visit")}   # all classes' controls
        for c, name in enumerate(names):
            s = P["cls"] == c
            row = {}
            for ctl in ("white", "visit"):
                d = P[band][s] > thr[ctl]
                row[ctl] = float(d.mean())
                row[f"{ctl}_control"] = float(np.mean(P[f"{band}_{ctl}"][s] > thr[ctl]))
            f = P[f"{band}_f"][s][P[band][s] > thr["visit"]]
            alias = (np.abs(f / 4.0 - np.round(f / 4.0)) * 4.0 < 0.02) | (np.abs(f - 13.52) < 0.02)
            row["alias"] = float(alias.mean()) if f.size else np.nan
            ratio = np.log(P[band][s] / P[f"{band}_visit"][s])       # the star against its own visit shuffle
            row["paired"], row["paired_p"] = float(np.mean(ratio > 0)), float(wilcoxon(ratio).pvalue)
            row["stars"] = int(s.sum())
            det[(band, name)] = row
    # the examples: the hot stars whose δ Sct-band peak stands furthest above their own visit-shuffled peak
    top = np.flatnonzero(np.isin(P["cls"], [names.index("hot_top"), names.index("hot_noisy")]))
    gain = P["dsct"][top] / P["dsct_visit"][top]
    pick = top[np.argsort(-gain)][: HOT_EXAMPLES - 1].tolist()
    cn = np.flatnonzero(P["cls"] == names.index("cool_noisy"))
    pick.append(int(cn[np.argmax(P["slow"][cn] / P["slow_visit"][cn])]))
    lcs = _hot_light_curves(P["source_id"][pick])
    examples = []
    with ps.style():
        fig, a = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        for (g, s), colour, mk in zip(groups.items(), (ps.COLOURS[3], ps.COLOURS[2], ps.COLOURS[0], "0.45"),
                                      ("o", "s", "D", "^"), strict=True):
            a[0].plot(list(lag_x.values()), [cov[g][k] for k in HOT_LAGS], mk + "-", color=colour,
                      label=HOT_CLASS_WORDS[g])
        a[0].set(xscale="log", xlabel="time between epochs [h]",
                 ylabel="covariance [cool stars' variance]")
        a[0].set_xticks(list(lag_x.values()), ["1.8", "4.2", "6", "24"])
        a[0].xaxis.set_minor_formatter(plt.NullFormatter())
        a[0].legend(frameon=False, fontsize=9, loc="upper right")
        x = np.arange(len(HOT_BANDS))
        w = 0.8 / len(names)
        for c, name in enumerate(names):
            v = np.array([det[(band, name)]["paired"] for band in HOT_BANDS])
            err = np.sqrt(v * (1 - v) / det[(next(iter(HOT_BANDS)), name)]["stars"])
            a[1].bar(x + (c - (len(names) - 1) / 2) * w, 100 * v, w, yerr=100 * err, capsize=2,
                     color=(ps.COLOURS[3], ps.COLOURS[2], ps.COLOURS[0], "0.45", ps.COLOURS[4])[c],
                     label=HOT_CLASS_WORDS[name])
        ctl = np.mean([det[(band, n)]["visit_control"] for band in HOT_BANDS for n in names])
        a[1].axhline(50, color="k", ls=":", lw=1.2)
        a[1].set_ylim(30, 85)
        a[1].set_xticks(x, [r"slow" "\n" r"1--35 $\mu$Hz", r"$\gamma$ Dor" "\n" r"3.5--46 $\mu$Hz",
                            r"$\delta$ Sct" "\n" r"46--580 $\mu$Hz"], fontsize=10)
        a[1].set(ylabel="peak above its visit shuffle [\\%]")
        a[1].legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "vsh03_pulsator_tests.pdf", write)
        fig, ax = plt.subplots(len(pick), 3, figsize=(ps.WIDTH, 2.0 * len(pick)),
                               gridspec_kw={"width_ratios": [1.3, 1.5, 1.0]})
        for i, (j, lc) in enumerate(zip(pick, lcs, strict=True)):
            fr, pw, t, y = _hot_spectrum(lc)
            band = "dsct" if i < len(pick) - 1 else "slow"
            lo, hi = HOT_BANDS[band]
            sb = (fr >= lo) & (fr < hi)
            f0 = float(fr[sb][np.argmax(pw[sb])])
            examples.append({"source_id": int(P["source_id"][j]), "teff": float(P["teff"][j]),
                             "logg": float(P["logg"][j]), "G": float(P["G"][j]), "rel": float(P["rel"][j]),
                             "f": f0, "nu_uHz": float(per_day_to_microhertz(f0)), "band": band,
                             "amp_ppt": float(np.sqrt(pw[sb].max()))})
            ax[i, 0].plot(ps.bjd(t), y, ".", ms=3, color="k")
            ax[i, 0].set_ylabel(r"$\Delta F/F$ [ppt]")
            ax[i, 0].text(0.03, 0.9, f"{P['teff'][j]:.0f} K, $\\log g$ {P['logg'][j]:.1f}", transform=ax[i, 0].transAxes,
                          fontsize=9)
            ax[i, 1].plot(per_day_to_microhertz(fr), pw, lw=0.5, color=ps.COLOURS[0])
            ax[i, 1].axvline(per_day_to_microhertz(f0), color=ps.COLOURS[3], lw=0.8, ls=":")
            ax[i, 1].set(xscale="log", ylabel="power [ppt$^2$]")
            ph = (t * f0) % 1.0
            ax[i, 2].plot(np.r_[ph, ph + 1], np.r_[y, y], ".", ms=3, color="k")
            ax[i, 2].set_title(f"{per_day_to_microhertz(f0):.1f} $\\mu$Hz", fontsize=10)
        ax[-1, 0].set_xlabel(ps.TIME_LABEL)
        ax[-1, 1].set_xlabel(r"frequency [$\mu$Hz]")
        ax[-1, 2].set_xlabel("phase")
        fig.tight_layout()
        ps.save(fig, "vsh04_example_light_curves.pdf", write)
    nums = {}
    for g, word in (("hot_noisy", "HotNoisy"), ("hot_quiet", "HotQuiet"), ("cool_noisy", "CoolNoisy"),
                    ("cool_quiet", "CoolQuiet")):
        nums[f"vshPul{word}Stars"] = f"{int(groups[g].sum()):,}".replace(",", "\\,")
        for k, lw in (("fields", "Fields"), ("spin", "Spin"), ("day", "Day")):
            nums[f"vshPul{word}Rho{lw}"] = f"{rho[g][k]:.2f}"
            nums[f"vshPul{word}Cov{lw}"] = f"{cov[g][k]:.2f}"
    for band, bw in (("slow", "Slow"), ("gdor", "Gdor"), ("dsct", "Dsct")):
        for name, nw in (("hot_noisy", "HotNoisy"), ("hot_quiet", "HotQuiet"), ("cool_noisy", "CoolNoisy"),
                         ("cool_quiet", "CoolQuiet"), ("hot_top", "HotTop")):
            nums[f"vshPul{bw}{nw}"] = f"{100 * det[(band, name)]['visit']:.0f}"
            nums[f"vshPul{bw}{nw}Paired"] = f"{100 * det[(band, name)]['paired']:.0f}"
    nums["vshPulControl"] = f"{100 * ctl:.1f}"
    if write:
        support.replace_numbers("vshPul", nums)
    return {"rho": rho, "cov": cov, "detections": {f"{b}/{n}": v for (b, n), v in det.items()},
            "examples": examples, "numbers": nums}


NCS_GIANTS = "dr4-npe-pilot-v0/pilot/candidates.npz"    # T1's range: 761 376 candidates (G, BP − RP)
NCS_SAMPLE = 60000                                        # points drawn per class for the diagrams


def noise_calibration_hr(write: bool = True, seed: int = 0) -> dict:
    """Where the quiet stars that calibrate the noise sit (2026-12-10; Alexandre: "where does our sample of so called
    evolved quiet stars sit in a HR diagram"). From ``noise_v1_hot_stars_table`` (every quiet star outside DR4's held-out
    sky: G 7.5–13.5, ϖ/σ_ϖ > 10, M_G > 2, RUWE < 1.4, not flagged variable), ncs01:

    left, the colour–magnitude diagram, M_G = G + 5 log₁₀(ϖ/100 mas) against the observed BP − RP, with the cuts:
    M_G = ``instrument_fit.QUIET_ABSOLUTE_MIN`` (the quiet sample), the evolved line M_G = MS(BP − RP) − 1,

        MS(c) = 4.67 + 4.1 (c − 0.82)                (``tasks.noise_v3.main_sequence``),

    and BP − RP = ``noise_v3.MAX_COLOUR``; the stars coloured by what they are now: the calibration sample (the fits'
    G 9.5–13.5, evolved, unflagged, and the hot cut's T_eff < ``HOT_CUT_TEFF``), those the hot cut removes, and the
    rest of the quiet stars;
    right, the same classes on the spectra's Kiel diagram beside T1's giants (``NCS_GIANTS`` outside the held-out
    sky, with the spectra's labels), whose noise the sample calibrates. Numbers ``ncs``: the counts at each cut."""
    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.star_inference.instrument_fit import QUIET_ABSOLUTE_MIN
    from gaia_asteroseismology.tasks import noise_v3 as nv3
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    T = noise_v1_hot_stars_table()
    rng = np.random.default_rng(seed)
    G, C = T["G"], T["bp_rp"]
    MG = G + 5 * np.log10(T["parallax"] / 100.0)
    keep = hot_cut(T["teff"], T["logg"])
    fit = T["fit_sample"]
    classes = (("other quiet stars", ~fit, "0.75"), ("removed by the hot cut", fit & ~keep, ps.COLOURS[2]),
               ("calibration sample", fit & keep, ps.COLOURS[0]))
    in_g = (G >= 9.5) & (G < 13.5)
    steps = (("Quiet", np.ones(G.size, bool)), ("InG", in_g), ("Evolved", in_g & T["evolved"]),
             ("Colour", in_g & T["evolved"] & (C < nv3.MAX_COLOUR)), ("Unflagged", fit), ("Cool", fit & keep))
    nums = {f"ncs{k}": f"{int(s.sum()):,}".replace(",", "\\,") for k, s in steps}
    nums["ncsCalMedianMG"], nums["ncsCalLoMG"], nums["ncsCalHiMG"] = (
        f"{v:.1f}" for v in np.percentile(MG[fit & keep], [50, 5, 95]))
    nums["ncsCalLoC"], nums["ncsCalHiC"] = (f"{v:.2f}" for v in np.percentile(C[fit & keep], [5, 95]))
    nums["ncsCalLoLogg"], nums["ncsCalHiLogg"] = (f"{v:.1f}" for v in np.nanpercentile(T["logg"][fit & keep], [5, 95]))
    with np.load(support.DATA / "runs" / NCS_GIANTS) as z:
        gid = np.asarray(z["source_id"], np.int64)
        gC = np.asarray(z["bp_rp"], float)
    out = ~leave_out(gid, HELD_OUT)
    gid, gC = gid[out], gC[out]
    with np.load(support.RVSXP_LABELS) as z:
        lid = np.asarray(z["source_id"], np.int64)
        o = np.argsort(lid)
        i = np.clip(np.searchsorted(lid[o], gid), 0, lid.size - 1)
        hit = lid[o][i] == gid
        gte = np.where(hit, np.asarray(z["rvsxp_teff"], float)[o][i], np.nan)
        glg = np.where(hit, np.asarray(z["rvsxp_logg"], float)[o][i], np.nan)
    gok = np.isfinite(gte) & np.isfinite(glg)
    nums["ncsGiantsLoC"], nums["ncsGiantsHiC"] = (f"{v:.2f}" for v in np.nanpercentile(gC, [5, 95]))
    nums["ncsGiantsLoLogg"], nums["ncsGiantsHiLogg"] = (f"{v:.1f}" for v in np.percentile(glg[gok], [5, 95]))

    def draw(mask):
        idx = np.flatnonzero(mask)
        return rng.choice(idx, min(NCS_SAMPLE, idx.size), replace=False)

    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.55 * ps.WIDTH), layout="constrained")
        for label, mask, colour in (classes[0], classes[2], classes[1]):    # the hot stars on top
            j = draw(mask & np.isfinite(MG))
            a.scatter(C[j], MG[j], s=1, lw=0, color=colour, alpha=0.5, rasterized=True, label=label)
        cc = np.linspace(-0.2, 3.5, 50)
        a.plot(cc, nv3.main_sequence(cc), "k:", lw=1.2, label="rough main sequence")
        a.plot(cc, nv3.main_sequence(cc) - nv3.EVOLVED_MARGIN, "k-", lw=1.8, label="evolved: 1 mag above it")
        a.axhline(QUIET_ABSOLUTE_MIN, color="k", ls="--", lw=1.2, label="quiet: $M_G > 2$")
        a.axvline(nv3.MAX_COLOUR, color="k", ls="-.", lw=1.2, label="BP $-$ RP $< 1.8$")
        a.set(xlim=(0.2, 3.8), ylim=(11, 1), xlabel="BP $-$ RP [mag]", ylabel="$M_G$ [mag]")
        from matplotlib.lines import Line2D
        dots = [Line2D([], [], ls="", marker="o", ms=5, color=c, label=w) for w, _, c in classes]
        lines = [h for h in a.get_lines()]
        a.legend(handles=dots + lines, loc="center right", bbox_to_anchor=(1.02, 0.6), frameon=False,
                 fontsize="x-small", handlelength=1.6)
        b.hist2d(gte[gok], glg[gok], bins=(np.linspace(3200, 7000, 120), np.linspace(0, 5, 120)), cmin=3,
                 cmap="Greys", norm="log", rasterized=True)
        for label, mask, colour in classes[1:]:
            j = draw(mask & np.isfinite(T["teff"]) & np.isfinite(T["logg"]))
            b.scatter(T["teff"][j], T["logg"][j], s=1, lw=0, color=colour, alpha=0.4, rasterized=True)
        b.axvline(HOT_CUT_TEFF, color="k", ls="-", lw=1.5)
        b.text(4300, 0.35, "T1's giants", fontsize="small")
        b.set(xlim=(7000, 3200), ylim=(5, 0), xlabel=r"$T_{\rm eff}$ from the spectra [K]",
              ylabel=r"$\log g$ from the spectra [dex]")
        ps.save(fig, "ncs01_calibration_hr.pdf", write)
    print(nums)
    if write:
        support.replace_numbers("ncs", nums)
    return {"numbers": nums}


VSR_G_SLICES = (9.5, 10.0, 10.4, 10.8, 11.0, 11.25, 11.6, 12.0, 12.5, 12.7, 12.85, 12.95, 13.0, 13.05, 13.15, 13.3,
                13.5)                                 # fine G slices for the remaining group (the fits' edges among them)
VSR_SPLIT_STARS = 20000                               # stars drawn (G 11.5–13.5) for the two-level test
VSR_SPLIT_DLNL = 6.0                                  # Δ ln L above which a light curve is "split" in two levels
VSR_NEAR, VSR_CONTROL, VSR_FAINT = (12.85, 13.0), (12.0, 12.5), (13.1, 13.5)


def _two_level(x, iterations: int = 80):
    """A light curve's residuals x as two Gaussians of one variance (EM): Δ ln L against one Gaussian, the minor
    level's offset from the major one (signed), its share, and which epochs are in it."""
    n = x.size
    v0 = np.var(x)
    ll1 = -0.5 * n * (np.log(2 * np.pi * v0) + 1)
    mu, f, v = np.percentile(x, [25, 75]).astype(float), 0.5, v0 / 2
    for _ in range(iterations):
        a = (1 - f) * np.exp(-0.5 * (x - mu[0]) ** 2 / v)
        b = f * np.exp(-0.5 * (x - mu[1]) ** 2 / v)
        r = b / (a + b + 1e-300)
        f = float(np.clip(r.mean(), 1e-3, 1 - 1e-3))
        mu = np.array([np.sum((1 - r) * x) / np.sum(1 - r), np.sum(r * x) / np.sum(r)])
        v = max(float(np.sum((1 - r) * (x - mu[0]) ** 2 + r * (x - mu[1]) ** 2) / n), 1e-12)
    ll2 = np.sum(np.log((1 - f) * np.exp(-0.5 * (x - mu[0]) ** 2 / v) + f * np.exp(-0.5 * (x - mu[1]) ** 2 / v)
                        + 1e-300)) - 0.5 * n * np.log(2 * np.pi * v)
    minor_is_1 = f < 0.5
    return {"dlnl": float(ll2 - ll1), "offset": float((mu[1] - mu[0]) if minor_is_1 else (mu[0] - mu[1])),
            "share": min(f, 1 - f), "minor": (r > 0.5) if minor_is_1 else (r < 0.5)}


def noise_v1_remaining_group(write: bool = True, seed: int = 1) -> dict:
    """The noisier group that the hot cut leaves (2026-12-10; Alexandre: "plot the properties of this subset
    remaining, in sky and G and color, and discuss your hypothesis"). On the fit sample below the cut
    (``noise_v1_hot_stars_table``, ``hot_cut``), the group is v0's class r_v0 ≥ ½ (held-out half only).

    vsr01: the group's share and the median excess r against G in ``VSR_G_SLICES`` (the fits' bin edges marked), and
    the share against the observed BP − RP and the spectra's T_eff. vsr02: the share on the sky and against ecliptic
    latitude |β|. vsr03, the test of the hypothesis that the rest is the instrument's G ≈ 13 step: each light curve
    of ``VSR_SPLIT_STARS`` stars (G 11.5–13.5; the field medians, the common windows and the instrument's drift out
    as for the table, epochs beyond 6 robust σ out) fitted as two levels of one width (``_two_level``); a star is
    split at Δ ln L > ``VSR_SPLIT_DLNL``. Against G: the share split and the gap between the levels; for the split
    stars near 13 (``VSR_NEAR``), below (``VSR_CONTROL``) and above (``VSR_FAINT``): the share whose minority level
    is the fainter, the minority epochs' share in field 1 against all epochs', and pairs within a day both in the
    minority against chance (an eclipse clusters in time; a per-transit effect does not). Numbers ``vsr``."""
    import astropy.units as u
    import healpy as hp
    import matplotlib.pyplot as plt
    import plot_style as ps
    from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    T = noise_v1_hot_stars_table()
    keep = T["fit_sample"] & hot_cut(T["teff"], T["logg"])
    seen = keep & np.isfinite(T["r_v0"])
    grp = seen & (T["r_v0"] >= 0.5)
    G, C, te = T["G"], T["bp_rp"], T["teff"]
    edges = np.array(VSR_G_SLICES)
    k = np.digitize(G, edges) - 1
    share_g = np.array([np.sum(grp & (k == j)) / max(np.sum(seen & (k == j)), 1) for j in range(edges.size - 1)])
    exc_g = np.array([np.nanmedian(T["excess"][keep & (k == j)]) for j in range(edges.size - 1)])
    c_edges, t_edges = np.arange(0.6, 1.85, 0.1), np.arange(4600, 6250, 100)

    def share_by(x, e):
        j = np.digitize(x, e) - 1
        return np.array([np.sum(grp & (j == i)) / np.sum(seen & (j == i)) if np.sum(seen & (j == i)) >= 50
                         else np.nan for i in range(e.size - 1)])
    share_c, share_t = share_by(C, c_edges), share_by(te, t_edges)
    beta = SkyCoord(ra=T["ra"] * u.deg, dec=T["dec"] * u.deg).transform_to(BarycentricTrueEcliptic()).lat.deg
    b_edges = np.array([0, 15, 30, 45, 60, 90])
    share_b = share_by(np.abs(beta), b_edges)
    level = 2
    pix = hp.ang2pix(2**level, T["ra"], T["dec"], nest=True, lonlat=True)
    npx = 12 * 4**level
    n_seen = np.bincount(pix[seen], minlength=npx)
    sky = np.where((n_seen >= 30) & ~_held_out_pixels(level),
                   np.bincount(pix[grp], minlength=npx) / np.maximum(n_seen, 1), np.nan)
    # the two-level test on the light curves
    cfg = noise_v5_star_v1_run(local=False).stages[0].config
    runs = support.DATA / "runs"
    epochs = runs / cfg["epochs"]
    with np.load(epochs, mmap_mode="r") as f:
        sid_all = np.asarray(f["source_id"], np.int64)
    order = np.argsort(sid_all)
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(keep & (G >= 11.5) & (G < 13.5))
    sel = np.sort(rng.choice(pool, min(VSR_SPLIT_STARS, pool.size), replace=False))
    rows = order[np.searchsorted(sid_all[order], T["source_id"][sel])]
    o2 = np.argsort(rows)
    rows, sel = rows[o2], sel[o2]
    drift = InstrumentFit.from_npz(runs / cfg["instrument"]).drift_curve()
    Y, M, Tt, F = (_npz_memmap(epochs, c) for c in ("y", "mask", "t", "fov"))
    res = {c: np.full(sel.size, np.nan) for c in ("dlnl", "offset", "share", "fov1_minor", "n_minor", "fov1_all",
                                                    "n_all", "both", "pairs", "chance")}
    example = None
    for a in range(0, rows.size, HOT_BATCH):
        r = rows[a:a + HOT_BATCH]
        y, mk, t, fv = (np.array(X[r]) for X in (Y, M, Tt, F))
        good = mk & np.isin(fv, (1, 2)) & ~in_common_windows(np.where(mk, t, 0.0), cfg["windows"])
        for i in range(r.size):
            x, tt, ff = y[i][good[i]], t[i][good[i]], fv[i][good[i]]
            if x.size < 30:
                continue
            if drift is not None:
                x = x - drift(tt, np.zeros(tt.size, int))
            for fld in (1, 2):
                if np.any(ff == fld):
                    x[ff == fld] -= np.median(x[ff == fld])
            sc = 1.4826 * np.median(np.abs(x - np.median(x)))
            ok = np.abs(x - np.median(x)) < 6 * sc
            x, tt, ff = 1e3 * x[ok], tt[ok], ff[ok]
            two = _two_level(x)
            j = a + i
            res["dlnl"][j], res["offset"][j], res["share"][j] = two["dlnl"], two["offset"], two["share"]
            mn = two["minor"]
            res["fov1_minor"][j], res["n_minor"][j] = np.sum(ff[mn] == 1), mn.sum()
            res["fov1_all"][j], res["n_all"][j] = np.sum(ff == 1), ff.size
            res["share"][j] = mn.mean()
            oo = np.argsort(tt)
            near = np.diff(tt[oo]) < 1.0
            mm = mn[oo]
            res["pairs"][j], res["both"][j] = near.sum(), np.sum(near & mm[1:] & mm[:-1])
            res["chance"][j] = mm.mean() ** 2 * near.sum()
            if (example is None and VSR_NEAR[0] <= G[sel[j]] < VSR_NEAR[1] and two["dlnl"] > 20
                    and two["offset"] < 0):
                example = {"x": x, "minor": mn, "G": float(G[sel[j]]), "offset": two["offset"]}
    Gs = G[sel]
    split = res["dlnl"] > VSR_SPLIT_DLNL
    ks = np.digitize(Gs, edges) - 1
    split_g = np.array([np.mean(split[(ks == j) & np.isfinite(res["dlnl"])]) if np.sum(ks == j) >= 100 else np.nan
                        for j in range(edges.size - 1)])
    groups = {}
    for name, (lo, hi) in (("Near", VSR_NEAR), ("Control", VSR_CONTROL), ("Faint", VSR_FAINT)):
        inr = (Gs >= lo) & (Gs < hi) & np.isfinite(res["dlnl"])
        s = split & inr
        groups[name] = {"n": int(s.sum()), "split": float(np.mean(split[inr])),
                        "fainter": float(np.mean(res["offset"][s] < 0)),
                        "fov1_minor": float(np.sum(res["fov1_minor"][s]) / np.sum(res["n_minor"][s])),
                        "fov1_all": float(np.sum(res["fov1_all"][s]) / np.sum(res["n_all"][s])),
                        "gap": float(np.median(np.abs(res["offset"][s]))), "minor": float(np.median(res["share"][s])),
                        "clustered": float(np.sum(res["both"][s]) / np.sum(res["pairs"][s])),
                        "chance": float(np.sum(res["chance"][s]) / np.sum(res["pairs"][s]))}
    nums = {"vsrGroup": str(int(grp.sum())), "vsrSeen": f"{int(seen.sum()):,}".replace(",", "\\,"),
            "vsrShare": f"{100 * grp.sum() / seen.sum():.1f}",
            "vsrStarsTested": f"{int(np.isfinite(res['dlnl']).sum()):,}".replace(",", "\\,"),
            "vsrDlnl": f"{VSR_SPLIT_DLNL:.0f}"}
    for lo_, hi_, w in ((10.8, 12.5, "Mid"), (12.5, 13.5, "Faint"), (9.5, 10.8, "Bright")):
        sl = (G >= lo_) & (G < hi_)
        nums[f"vsrShare{w}"] = f"{100 * np.sum(grp & sl) / np.sum(seen & sl):.1f}"
    for jj, lo_ in enumerate(edges[:-1]):
        for at, w in ((12.7, "Below"), (12.95, "Step")):
            if abs(lo_ - at) < 1e-6:
                nums[f"vsrExcess{w}"], nums[f"vsrShare{w}"] = f"{exc_g[jj]:.2f}", f"{100 * share_g[jj]:.1f}"
    lo_t = np.nanmin(share_t[np.isfinite(share_t)])
    nums["vsrTeffLo"], nums["vsrTeffHi"] = f"{100 * lo_t:.1f}", f"{100 * np.nanmax(share_t):.1f}"
    nums["vsrColourLo"], nums["vsrColourHi"] = f"{100 * np.nanmin(share_c):.1f}", f"{100 * np.nanmax(share_c):.1f}"
    nums["vsrBetaLo"], nums["vsrBetaHi"] = f"{100 * np.nanmin(share_b):.1f}", f"{100 * np.nanmax(share_b):.1f}"
    mid, faint = (G >= 10.8) & (G < 12.5), (G >= 12.5) & (G < 13.5)
    mid_t = np.array([np.sum(grp & mid & (te >= t0) & (te < t0 + 300)) / max(np.sum(seen & mid & (te >= t0)
                      & (te < t0 + 300)), 1) for t0 in (4600, 4900, 5200, 5500, 5800)])
    nums["vsrMidTeffLo"], nums["vsrMidTeffHi"] = f"{100 * mid_t.min():.1f}", f"{100 * mid_t.max():.1f}"
    bump = faint & (te >= 5200) & (te < 5400)
    nums["vsrFaintBump"] = f"{100 * np.sum(grp & bump) / np.sum(seen & bump):.1f}"
    nums["vsrFaintRest"] = f"{100 * np.sum(grp & faint & ~bump) / np.sum(seen & faint & ~bump):.1f}"
    with np.load(support.DATA / "runs" / NCS_GIANTS) as z:
        tg = np.asarray(z["G"], float)
    nums["vsrTargetsNear"] = f"{100 * np.mean((tg >= VSR_NEAR[0]) & (tg < VSR_NEAR[1])):.0f}"
    # DR4's own label: transit_acq_flags bit 4, the fainter AF window class (``dr4-transit-flags-v0``'s quiet merge)
    with np.load(support.DATA / "runs" / TRANSIT_FLAGS / "quiet-merge" / "flags.npz", allow_pickle=False) as z:
        fe, feat = z["g_edges"], list(z["features"])
        jb = feat.index("acq_b4")
        n_on, s_on = z["on"][:, jb].sum(axis=1), z["delta_on"][:, jb].sum(axis=1)
        n_all, s_all = z["transits"].sum(axis=1), z["delta_all"].sum(axis=1)
    wc_share = n_on / np.maximum(n_all, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        wc_off = s_on / n_on - (s_all - s_on) / (n_all - n_on)          # δ with the bit on minus off
    for lo_, w in ((12.7, "A"), (12.8, "B"), (12.9, "C"), (13.0, "D")):
        i_ = int(np.argmin(np.abs(fe[:-1] - lo_)))
        nums[f"vsrWc{w}Share"] = f"{100 * wc_share[i_]:.0f}"
        nums[f"vsrWc{w}Offset"] = f"{1e3 * wc_off[i_]:+.1f}".replace("-", "$-$")
    both = (wc_share > 0.005) & (wc_share < 0.995) & (fe[:-1] > 12.45) & (fe[:-1] < 13.05)
    nums["vsrWcOffsetLo"] = f"{-1e3 * np.max(wc_off[both]):.1f}"
    nums["vsrWcOffsetHi"] = f"{-1e3 * np.min(wc_off[both]):.1f}"
    nums["vsrTargetsAbove"] = f"{100 * np.mean(tg >= 12.5):.0f}"
    for name, d in groups.items():
        nums[f"vsrSplit{name}"] = f"{100 * d['split']:.0f}"
        nums[f"vsrFainter{name}"] = f"{100 * d['fainter']:.0f}"
        nums[f"vsrGap{name}"] = f"{d['gap']:.1f}"
        nums[f"vsrMinor{name}"] = f"{100 * d['minor']:.0f}"
        nums[f"vsrFovMinor{name}"] = f"{100 * d['fov1_minor']:.0f}"
        nums[f"vsrFovAll{name}"] = f"{100 * d['fov1_all']:.0f}"
        nums[f"vsrClustered{name}"] = f"{d['clustered']:.3f}"
        nums[f"vsrChance{name}"] = f"{d['chance']:.3f}"
        nums[f"vsrN{name}"] = str(d["n"])
    fit_edges = [float(x) for x in cfg["g_edges"].split(",")]
    with ps.style():
        fig, ax = plt.subplots(1, 3, figsize=(ps.WIDTH, 0.42 * ps.WIDTH), layout="constrained")
        a0 = ax[0]
        a0.step(edges, np.r_[100 * share_g, 100 * share_g[-1]], where="post", color=ps.COLOURS[3], lw=2)
        for e in fit_edges:
            a0.axvline(e, color="0.8", lw=0.8, zorder=-1)
        a0.set(xlabel="$G$ [mag]", ylabel="noisier group [\\% of stars]", xlim=(9.5, 13.5), ylim=(0, None))
        ax[1].step(c_edges, np.r_[100 * share_c, 100 * share_c[-1]], where="post", color=ps.COLOURS[3], lw=2)
        ax[1].set(xlabel="BP $-$ RP [mag]", ylim=(0, 15))
        ax[2].step(t_edges, np.r_[100 * share_t, 100 * share_t[-1]], where="post", color=ps.COLOURS[3], lw=2)
        ax[2].set(xlabel=r"$T_{\rm eff}$ from the spectra [K]", ylim=(0, 15), xlim=(6200, 4600))
        a0.set_ylim(0, 15)
        ps.save(fig, "vsr01_remaining_group.pdf", write)

        fig = plt.figure(figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        ps.sky_map(fig, 121, 100 * sky, "noisier group [\\% of stars]", vmin=0, vmax=12)
        axb = fig.add_subplot(122)
        axb.step(b_edges, np.r_[100 * share_b, 100 * share_b[-1]], where="post", color=ps.COLOURS[3], lw=2)
        axb.set(xlabel=r"ecliptic latitude $|\beta|$ [deg]", ylabel="noisier group [\\% of stars]", ylim=(0, 10),
                xlim=(0, 90))
        ps.save(fig, "vsr02_remaining_group_sky.pdf", write)

        fig, ax = plt.subplots(1, 3, figsize=(ps.WIDTH, 0.42 * ps.WIDTH), layout="constrained")
        ax[0].step(edges, np.r_[100 * split_g, 100 * split_g[-1]], where="post", color=ps.COLOURS[0], lw=2)
        for e in fit_edges:
            ax[0].axvline(e, color="0.8", lw=0.8, zorder=-1)
        ax[0].set(xlabel="$G$ [mag]", ylabel="light curves in two levels [\\%]", xlim=(11.5, 13.5), ylim=(0, None))
        names = ("Control", "Near", "Faint")
        words = ("12.0--\n12.5", "12.85--\n13.0", "13.1--\n13.5")
        xx = np.arange(3)
        ax[1].bar(xx - 0.2, [100 * groups[n]["fainter"] for n in names], 0.4, color=ps.COLOURS[3],
                  label="minority level fainter")
        ax[1].bar(xx + 0.2, [100 * groups[n]["fov1_minor"] for n in names], 0.4, color=ps.COLOURS[0],
                  label="minority epochs in field 1")
        ax[1].axhline(50, color="k", ls=":", lw=1)
        ax[1].set(xticks=xx, xlabel="$G$ [mag]", ylabel="split stars [\\%]", ylim=(0, 150), yticks=[0, 25, 50, 75, 100])
        ax[1].set_xticklabels(words, fontsize="x-small")
        ax[1].legend(loc="upper left", frameon=False, fontsize="x-small")
        if example is not None:
            bins = np.linspace(np.percentile(example["x"], 0.5), np.percentile(example["x"], 99.5), 30)
            ax[2].hist(example["x"][~example["minor"]], bins, color="0.6", label="major level")
            ax[2].hist(example["x"][example["minor"]], bins, color=ps.COLOURS[3], label="minority level")
            ax[2].set(xlabel=r"$\Delta F/F$ [ppt]", ylabel="epochs", title=f"one star, $G$ = {example['G']:.2f}")
            ax[2].legend(loc="upper left", frameon=False, fontsize="x-small")
        ps.save(fig, "vsr03_two_levels.pdf", write)
    print(nums)
    if write:
        support.replace_numbers("vsr", nums)
    return {"numbers": nums, "groups": groups}


NCS_G_EDGES = np.arange(8.0, 13.75, 0.25)                # the coverage map's cells: G
NCS_C_EDGES = np.arange(0.2, 4.05, 0.1)                   # and observed BP − RP
NCS_MIN_CAL = 20                                          # a cell is covered with at least this many calibration stars


def noise_calibration_coverage(write: bool = True) -> dict:
    """What the noise's calibration stars cover against where T1's targets are, in the plane the instrument terms
    depend on: apparent G and the observed BP − RP (2026-12-10; Alexandre: "I am still worried that our calibration
    sample lacks coverage"). The calibration sample is ``noise_calibration_hr``'s (the fits' G 9.5–13.5, evolved, BP − RP
    < 1.8, unflagged, the hot cut); T1's targets are ``NCS_GIANTS`` outside the held-out sky. ncs02: left, the targets'
    density with the calibration sample's outline (cells of ``NCS_MIN_CAL`` stars or more) and the evolved, unflagged
    quiet stars the colour cut drops; right, per cell of ``NCS_G_EDGES`` × ``NCS_C_EDGES`` holding targets, the number
    of calibration stars (cells with none hatched). Numbers ``ncc``: the targets' shares in covered cells, redder than
    the sample, brighter than its G; the redder quiet stars a looser colour cut would add."""
    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.tasks import noise_v3 as nv3
    from gaia_asteroseismology.validation.held_out_sky import HELD_OUT, leave_out
    T = noise_v1_hot_stars_table()
    G, C = T["G"], T["bp_rp"]
    cal = T["fit_sample"] & hot_cut(T["teff"], T["logg"])
    red = (G >= 9.5) & (G < 13.5) & T["evolved"] & ~T["flagged"] & (C >= nv3.MAX_COLOUR)
    with np.load(support.DATA / "runs" / NCS_GIANTS) as z:
        gid, tG, tC = np.asarray(z["source_id"], np.int64), np.asarray(z["G"], float), np.asarray(z["bp_rp"], float)
    out = ~leave_out(gid, HELD_OUT) & np.isfinite(tG) & np.isfinite(tC)
    tG, tC = tG[out], tC[out]
    n_cal = np.histogram2d(C[cal], G[cal], bins=(NCS_C_EDGES, NCS_G_EDGES))[0]
    n_tgt = np.histogram2d(tC, tG, bins=(NCS_C_EDGES, NCS_G_EDGES))[0]
    ic = np.clip(np.digitize(tC, NCS_C_EDGES) - 1, 0, NCS_C_EDGES.size - 2)
    ig = np.clip(np.digitize(tG, NCS_G_EDGES) - 1, 0, NCS_G_EDGES.size - 2)
    inside = (tC >= NCS_C_EDGES[0]) & (tC < NCS_C_EDGES[-1]) & (tG >= NCS_G_EDGES[0]) & (tG < NCS_G_EDGES[-1])
    covered = inside & (n_cal[ic, ig] >= NCS_MIN_CAL)
    c95 = float(np.percentile(C[cal], 95))
    nums = {"nccTargets": f"{tG.size:,}".replace(",", "\\,"), "nccCovered": f"{100 * covered.mean():.1f}",
            "nccMinCal": str(NCS_MIN_CAL), "nccRedder": f"{100 * np.mean(tC > c95):.0f}",
            "nccCalCNinetyFive": f"{c95:.2f}", "nccBrighter": f"{100 * np.mean(tG < 9.5):.0f}",
            "nccRedQuiet": f"{int(red.sum()):,}".replace(",", "\\,"),
            "nccTargetCMedian": f"{np.median(tC):.2f}"}
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.55 * ps.WIDTH), sharey=True)
        a.hist2d(tC, tG, bins=(NCS_C_EDGES, NCS_G_EDGES), cmin=1, cmap="Greys", norm="log", rasterized=True)
        cc, gg = 0.5 * (NCS_C_EDGES[1:] + NCS_C_EDGES[:-1]), 0.5 * (NCS_G_EDGES[1:] + NCS_G_EDGES[:-1])
        a.contour(cc, gg, (n_cal >= NCS_MIN_CAL).T.astype(float), levels=[0.5], colors=[ps.COLOURS[0]], linewidths=2.5)
        a.scatter(C[red], G[red], s=2, lw=0, color=ps.COLOURS[3], alpha=0.6, rasterized=True)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        a.legend(handles=[Patch(color="0.45", label="T1's targets"),
                          Line2D([], [], color=ps.COLOURS[0], lw=2.5, label="calibration sample"),
                          Line2D([], [], ls="", marker="o", ms=4, color=ps.COLOURS[3],
                                 label=r"evolved quiet, BP$-$RP $\geq 1.8$")],
                 loc="upper left", frameon=False, fontsize="x-small")
        a.set(xlim=(0.2, 4.0), ylim=(13.75, 7.6), xlabel="BP $-$ RP [mag]", ylabel="$G$ [mag]")
        show = np.where(n_tgt > 0, n_cal, np.nan)
        b.pcolormesh(NCS_C_EDGES, NCS_G_EDGES, np.where(show > 0, show, np.nan).T, cmap=ps.SEQUENTIAL, norm="log",
                     rasterized=True)
        empty = np.where((n_tgt > 0) & (n_cal == 0), 1.0, np.nan)
        b.pcolor(NCS_C_EDGES, NCS_G_EDGES, empty.T, hatch="///", alpha=0.0, edgecolor="0.6", lw=0)
        m = b.collections[0]
        fig.colorbar(m, ax=b, label="calibration stars per cell")
        b.set(xlim=(0.2, 4.0), xlabel="BP $-$ RP [mag]")
        b.text(3.9, 8.3, "hatched: targets,\nno calibration star", ha="right", va="top", fontsize="x-small")
        ps.save(fig, "ncs02_calibration_coverage.pdf", write)
    print(nums)
    if write:
        support.replace_numbers("ncc", nums)
    return {"numbers": nums}


FOV_EPOCHS_MEM, FOV_EPOCHS_TIME = "16G", "00:30:00"   # laptop: 50 of the 256 clean files, 48 588 stars, in 17 s and
                                                      # a 0.46 GB file; all 256: ~2.4 GB, ~1.5 min of work


def noise_refit_fov_run(local: bool = False):
    """The quiet refit v3 again on DR4's known field of view (``NOISE_REFIT_FOV``; ``STUDY124_RUN=noise-refit-fov``;
    Alexandre, 2026-12-09: "with the scanning law we know exactly which camera looked at the star", then "Yes, build
    it"; DR4 book, "The noise model as it stands"). The quiet epochs' file dropped each transit's field, so the pairs
    guessed it from 106.5 min partners and left half of them at p_× = ½ (a third of the epochs have no partner; where it
    guessed, the guess was always right: an efficiency loss, not a bias). ``quiet-epochs`` now keeps ``fov`` (decoded
    from the transit_id), and each bin also reports the year-by-year field offsets (``noise_parts.field_offset_years``:
    is a star's offset fixed over the mission, as the star model's ``fov_offsets`` assumes?).

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    quiet-epochs    quiet-epochs            the campaign's 256 clean quiet files into one epochs file, now with
                                            each transit's field of view
    quiet           noise-v3-quiet          ``noise_refit_v3_run``'s 10 G bins, on that file
    quiet-blue/     noise-v3-quiet          its colour check
    -mid/-red
    quiet-inject    noise-v3-quiet          its injections, each star's offsets placed in its real fields
    quiet-cut       noise-v3-quiet          G 10.8–12.5 (``CUT_G``: the G ≈ 11 feature's four bins and 12–12.5 as
                                            the control) with each star's large-error transits dropped
                                            (``drop_large``; Alexandre 2026-12-09: "Add the large-error cut
                                            stages")
    quiet-excess    noise-v3-quiet-excess   the 10 G bins' same quiet stars through the giants' excess estimator
                                            (raw and with the drift removed; three colours): the drift's test
                                            (Alexandre 2026-12-09: "we have tests for the drift?", "Yes, add it")
    ==============  ======================  =================================================================

    No giant stages: the giants' slow terms come from the excess curves, which do not use the field. 8 genx jobs, 52
    tasks of 1 core: quiet-epochs 1 (16 GB, 30 min), quiet 10 + 6 + cut 5 (4 GB, 2 h), injections 20 (4 GB, 1 h),
    excess 10 (4 GB, 30 min; laptop 6 s a bin). Worst 67.5 core-hours, expected ~14 (laptop: G 12.5–12.9 with 1 639 stars, the fits and the offsets in 72 s);
    about 1 h of wall time after quiet-epochs. On ceph one 2.4 GB epochs file and ~65 small JSON. **The cut's read**:
    held-out var u at 0.3–3 d in G 10.8–12.0 back within 0.9–1.1 (the large-error transits alone make the feature:
    the likelihood drops them, at ~1 % of the weight) or not (a term is needed, per configuration once the per-CCD
    sample names it); the control bin unchanged within errors. **The excess's read**: ``slow_two_terms`` on each bin's
    curve against the giants' (sxg05) and the likelihood's at the same G; on the laptop (G 12.0–12.5, the campaign's
    quiet epochs) it gave the giants' drift, 0.21 ppt² per 1000 d against the likelihood's 0.52, and κ_W 0.28 against
    0.41, the epoch cut and the clip ruled out as the cause: the two estimators, not the stars, differ. **Read**: the share of pairs at
    p_× = ½ (should be 0), τ_o and its error against ``dr4-noise-refit-v2``'s, every other part unchanged within its
    errors; the offsets' covariance across years against 2τ_o² (flat: fixed; falling: the fields' calibrations wander
    apart, and the same-field part of the weeks term and drift is theirs)."""
    from gaia_asteroseismology.tasks import Run, Stage
    v3 = noise_refit_v3_run(local)
    epochs = f"{NOISE_REFIT_FOV}/quiet-epochs/epochs.npz"
    first = Stage("quiet-epochs", "quiet-epochs", {"clean": "dr4-campaign-v0/clean-quiet", "batches": 256},
                  resources={} if local else {**RES["summary"], "mem": FOV_EPOCHS_MEM, "time": FOV_EPOCHS_TIME})
    quiet = [Stage(s.name, s.task, {**s.config, "epochs": epochs}, s.count, s.resources, ("quiet-epochs",))
             for s in v3.stages if s.task == "noise-v3-quiet"]
    main = next(s for s in quiet if s.name == "quiet")
    cut = Stage("quiet-cut", main.task, {**main.config, "g_edges": CUT_G, "drop_large": True},
                1 if local else len(CUT_G.split(",")) - 1, main.resources, ("quiet-epochs",))
    keys = ("epochs", "flags", "sources", "instrument", "g_edges", "windows")
    excess = Stage("quiet-excess", "noise-v3-quiet-excess", {k: main.config[k] for k in keys},
                   1 if local else len(V3_G.split(",")) - 1,
                   {} if local else {**main.resources, "time": FOV_EXCESS_TIME}, ("quiet-epochs",))
    return Run(NOISE_REFIT_FOV, (first, *quiet, cut, excess),
               description="Study 124: the quiet noise refit v3 on DR4's known fields of view, with the year-by-year "
                           "field offsets")


QUIET_WINDOW = "dr4-quiet-window-v1"     # the quiet stars re-cleaned with the AF window class (2026-12-10)
QUIET_RAW = "dr4-mirror-quiet-v0/extract/quiet"   # their 256 raw batches (the campaign's clean-quiet input)
QUIET_SCAN_LAW = "dr4-mirror-late-v0/scan-law/scan_law.npz"
QUIET_BATCHES, QUIET_PER_TASK = 256, 6               # the campaign's split: 43 tasks, done in r1 at 8 GB and 1 h
CLEAN_MEM, CLEAN_TIME = "8G", "01:00:00"


def quiet_window_run(local: bool = False):
    """The quiet stars re-cleaned so that every epoch keeps DR4's AF window class (``QUIET_WINDOW``;
    ``STUDY124_RUN=quiet-window``; Alexandre, 2026-12-10: "Yes, keep the bit", then "Plan the run"; DR4 book, "The group
    left: the G ≈ 13 step"; register A10). Near G ≈ 13 DR4 reads a star in two AF window classes, and the fainter class
    (``transit_acq_flags`` bit 4: on in 3 / 11 / 42 / 91 % of transits at G 12.7–13.1) reads 1.0–1.7 ppt fainter: the
    calibration stars left noisy after the hot cut. The reader now keeps the 3-bit field per row (``af_window`` =
    (transit_acq_flags >> 4) & 7); the campaign's clean files predate it, so this run makes them again and the quiet
    epochs file from them, for the noise model to take the class as a known regressor (a column 1[fainter window] in X).

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    clean-quiet     epochs-to-clean         the quiet stars' 256 raw batches (``QUIET_RAW``), 6 a task, as clean
                                            files with ``af_window``; the common windows of ``dr4-w1`` dropped
                                            (the campaign's files kept them: every fit since drops them anyway)
    quiet-epochs    quiet-epochs            the 256 clean files into one epochs file, with ``fov`` and now
                                            ``window`` (−1 for padding)
    ==============  ======================  =================================================================

    2 genx jobs, 44 tasks of 1 core: clean-quiet 43 (8 GB, 1 h: the campaign's clean-quiet, which finished in r1 at
    these settings; its raw batches are on ceph only, so no laptop timing), then quiet-epochs 1 (16 GB, 30 min; the
    laptop built it from 50 of the 256 files in 17 s). Worst 43.5 core-hours, expected ~15; all 43 cleaning tasks at
    once, ~1–1.5 h of wall time in all. On ceph: 256 clean files and 256 summaries in one directory (~0.3 GB: the
    campaign's were 270 MB), one ~2.5 GB epochs file. **Read** (fixed before the data): ``quiet-epochs/summary.json``'s
    ``with_window`` equals ``stars`` (~309 600) and ``common_windows_version`` is ``dr4-w1``; the clean summaries' stars
    match the campaign's per batch; bit 4's share by G rises from ~0 at G 12.7 to ~0.9 at 13.1 (register A10's check,
    on a few clean files fetched to the laptop)."""
    from gaia_asteroseismology.tasks import Run, Stage
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    n_batches = 1 if local else QUIET_BATCHES
    per = 1 if local else QUIET_PER_TASK
    return Run(QUIET_WINDOW, (
        Stage("clean-quiet", "epochs-to-clean", {"batches": QUIET_RAW, "sources": QUIET_SOURCES,
                                                 "scan_law": QUIET_SCAN_LAW, "per_task": per, "n_batches": n_batches},
              count=-(-n_batches // per), resources=genx(CLEAN_MEM, CLEAN_TIME)),
        Stage("quiet-epochs", "quiet-epochs", {"clean": f"{QUIET_WINDOW}/clean-quiet", "batches": n_batches},
              resources=genx(FOV_EPOCHS_MEM, FOV_EPOCHS_TIME), depends_on=("clean-quiet",)),
    ), description="Study 124: the quiet stars re-cleaned with DR4's AF window class per epoch, and their epochs file")


def noise_refit_v3_run(local: bool = False):
    """The noise model's refit v3 (``NOISE_REFIT_V3``; ``STUDY124_RUN=noise-refit-v3``; Alexandre, 2026-12-09: "let's
    plan the noise refit again", then "Yes, build it"; design ``giants_noise_v2.md``, "The refit v3"; DR4 book, "The slow
    term in the giants"). The slow part is a term of weeks and a drift (the giants' excess, sxg05), not v1's
    exponential; the G ≈ 11 transits carry a white excess of their own and maybe a shared part; dwarfs' activity is
    left out by fitting evolved stars only. Every stage is ``tasks.noise_v3``:

    ==============  ======================  =================================================================
    stage           task                    what it does
    ==============  ======================  =================================================================
    quiet           noise-v3-quiet          10 G bins (``V3_G``) of evolved quiet stars: v3, v3 with κ_r, and
                                            v1's one slow term; held-out z by lag; the main model bootstrapped
    quiet-blue/     noise-v3-quiet          the colour check: 2 G bins (``V3_COLOUR_G``) each, BP − RP < 1.0,
    -mid/-red                               1.0–1.3, 1.3–1.8
    quiet-inject    noise-v3-quiet          10 bins × 2 replicas drawn under a known v3 truth at the stars' own
                                            times and errors: the fit's recovery
    giant-pairs     noise-v3-giant-pairs    the list's 256 raw batches, 32 tasks of 8: giants below 120 L☉ by
                                            cell (8 G bins at BP − RP 1.0–1.6; 4 colours × 2 latitudes at G
                                            11.6–12.9), their pairs at lags ≥ 3 d, the drift removed
    giants          noise-v3-giants         16 cells: the same fits and check (after giant-pairs)
    ==============  ======================  =================================================================

    7 genx jobs, 84 tasks of 1 core: quiet 10 + 6 (4 GB, 2 h; laptop 4 min a bin, the cluster 4–5× slower), injections
    20 (4 GB, 1 h), pairs 32 (4 GB, 45 min), giants 16 (6 GB, 2 h). Worst 108 core-hours, expected ~25; 50 at once,
    ~1 h of wall time. On ceph: 32 pair files (~30 MB each, ~1 GB) and ~80 small JSON. **Read** (fixed before the data):
    held-out var u within 0.9–1.1 at every lag in every bin but G 10.8–11.6, for v3 against v1; ℓ_W within two bootstrap
    errors across G 9.5–12.9 and again across 12.9–13.5; D smooth in G; κ_r consistent with 0 outside G 10.8–11.6;
    evolved quiet stars and faint giants agree on κ_W, ℓ_W, D at the same G; the colour bins agree on the quiet side;
    the giants' red cells by latitude (crowding against chromatic calibration); injections recovered within two errors.
    Known before the run (laptop, G 11.25–11.6): no form of the G ≈ 11 term tried (the large-error epochs' shared part,
    a days term on every epoch, within or across fields) brings held-out var u under 1.18 at 0.3–3 d: likely a subset
    of stars; the per-CCD sample is to tell."""
    from gaia_asteroseismology.tasks import Run, Stage
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    small = {"max_stars": 300, "n_boot": 1} if local else {}
    quiet = {"epochs": QUIET_IDS, "flags": f"{QUIET_FLAGS}/merge", "sources": QUIET_SOURCES,
             "instrument": REFIT_INSTRUMENT, "windows": "dr4-w1", **small}
    n_g, n_c = len(V3_G.split(",")) - 1, len(V3_COLOUR_G.split(",")) - 1
    n_pairs = 1 if local else SLOW_EXCESS_TASKS
    per = 1 if local else -(-TRANSIT_FLAG_BATCHES // n_pairs)
    from gaia_asteroseismology.tasks.noise_v3 import GIANT_CELLS
    return Run(NOISE_REFIT_V3, (
        Stage("quiet", "noise-v3-quiet", {**quiet, "g_edges": V3_G}, count=1 if local else n_g,
              resources=genx(V3_QUIET_MEM, V3_QUIET_TIME)),
        *(Stage(f"quiet-{tag}", "noise-v3-quiet", {**quiet, "g_edges": V3_COLOUR_G, "min_colour": lo, "max_colour": hi},
                count=1 if local else n_c, resources=genx(V3_QUIET_MEM, V3_QUIET_TIME))
          for tag, lo, hi in COLOUR_SPLIT),
        Stage("quiet-inject", "noise-v3-quiet", {**quiet, "g_edges": V3_G, "inject": True, "replicas": V3_REPLICAS},
              count=1 if local else n_g * V3_REPLICAS, resources=genx(V3_QUIET_MEM, V3_INJECT_TIME)),
        Stage("giant-pairs", "noise-v3-giant-pairs",
              {"batches": TRANSIT_BATCHES["list"], "n_batches": 1 if local else TRANSIT_FLAG_BATCHES, "per_task": per,
               "sources": PRECUT_IDS, "instrument": REFIT_INSTRUMENT, "windows": "dr4-w1"},
              count=n_pairs, resources=genx(V3_PAIRS_MEM, V3_PAIRS_TIME)),
        Stage("giants", "noise-v3-giants", {"from_stage": "giant-pairs", "from_count": n_pairs,
                                            **({"n_boot": 1} if local else {})},
              count=1 if local else len(GIANT_CELLS), resources=genx(V3_GIANTS_MEM, V3_GIANTS_TIME),
              depends_on=("giant-pairs",)),
    ), description="Study 124: the noise refit v3: a weeks term and a drift, the G ~ 11 term, from evolved quiet stars "
                   "and faint giants, with injections and a colour and latitude check")


NMT_BINS = (6, 7)       # refit v3's quiet bins drawn: G 12.5–12.9 and 12.9–13.0 (the window step)


def noise_model_concept_figures(write: bool = True) -> dict:
    """The noise model as it stands, drawn for understanding (DR4 book, "The noise model as it stands"; Alexandre,
    2026-12-09: "create a figure to explain conceptually all the terms in the model"). nmt01: what each term of the v3
    model adds to one epoch's variance against the time to the other epoch, stacked, in two evolved quiet bins of
    ``dr4-noise-refit-v2`` (at the bin's median published σ). nmt02: what a giant adds on top, the slow-excess run's
    per-epoch excess by luminosity (left: the star's own signal grows with it) and by colour below 120 L☉ (right: an
    extra slow part that is not the star's). Numbers ``nmt`` (``nmc`` is another study's)."""
    import matplotlib.pyplot as plt
    quiet = {r["bin"]: r for r in _refit_bins("quiet", NOISE_REFIT_V3)}
    nums = {}
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.3), sharey=True)
        tau = np.geomspace(0.05, 2000, 400)
        for ax, b, w in zip(axes, NMT_BINS, "AB", strict=True):
            r = quiet[b]
            t = r["parts"][r["main"]]
            sig = r["sigma_quartile_edges"][1]
            parts = [("Gaia's reported error", np.full(tau.size, sig ** 2), ps.COLOURS[6]),
                     ("white excess", np.full(tau.size, (t["s"] - 1) * sig ** 2 + t["j"] ** 2), ps.COLOURS[1]),
                     ("field offset", t["tau_o"] ** 2 * _cross_field(tau), ps.COLOURS[2]),
                     ("weeks term", t["kappa_w"] ** 2 * (1 - np.exp(-tau / t["ell_w"])), ps.COLOURS[0]),
                     ("drift", t["drift"] * tau, ps.COLOURS[3])]
            base = np.zeros(tau.size)
            for label, v, c in parts:                          # per epoch: half the pair's variance [ppt²]
                ax.fill_between(tau, 1e6 * base, 1e6 * (base + v), color=c, alpha=0.8, lw=0, label=label)
                base = base + v
            ax.set_xscale("log")
            ax.set_xlabel("Time between the two epochs [d]")
            ax.set_title(f"Evolved quiet stars, $G$ {r['g_range'][0]:g}--{r['g_range'][1]:g}", fontsize=10)
            for k, f in (("s", 1), ("j", 1e3), ("kappa_w", 1e3), ("ell_w", 1), ("tau_o", 1e3), ("white_big", 1e3),
                         ("nu", 1)):
                nums[f"nmt{w}{k.replace('_', '').title()}"] = f"{t[k] * f:.2f}" if k != "ell_w" else f"{t[k]:.0f}"
            nums[f"nmt{w}Drift"] = f"{2e9 * t['drift']:.2f}"
            nums[f"nmt{w}Sigma"] = f"{1e3 * sig:.2f}"
            nums[f"nmt{w}Total"] = f"{1e6 * base[-1]:.1f}"
            nums[f"nmt{w}G"] = f"{r['g_range'][0]:g}--{r['g_range'][1]:g}"
        axes[0].set_ylabel("Variance per epoch [ppt$^2$]")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        ps.save(fig, "nmt01_terms_by_lag.pdf", write)
        # nmt02: what a giant adds, by luminosity and by colour
        S = slow_excess_load()
        lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.3), sharey=True)
        lum = (([0], r"0--20\,L$_\odot$"), ([2], r"40--70\,L$_\odot$"), ([4], r"120--250\,L$_\odot$"),
               ([6], r"500--1000\,L$_\odot$"))
        for (li, label), c in zip(lum, (ps.COLOURS[6], ps.COLOURS[0], ps.COLOURS[1], ps.COLOURS[3]), strict=True):
            r, _ = slow_excess_cells(S, SX_GOOD_G, (1.0, 1.4), li)
            axes[0].plot(lag, r["e"][0, 0] / 2, "o-", ms=3, color=c, label=label)
        axes[0].set_title("Giants by luminosity, $BP-RP$ 1.0--1.4", fontsize=10)
        cols = ((1.0, 1.6), (1.6, 2.0), (2.0, 2.5), (2.5, 3.0))
        for (a, b), c in zip(cols, (ps.COLOURS[6], ps.COLOURS[0], ps.COLOURS[1], ps.COLOURS[3]), strict=True):
            r, _ = slow_excess_cells(S, SX_GOOD_G, (a, b), SX_LOW_LUM)
            axes[1].plot(lag, r["e"][0, 0] / 2, "o-", ms=3, color=c, label=f"$BP-RP$ {a:g}--{b:g}")
        axes[1].set_title(r"Giants below 120\,L$_\odot$, by colour", fontsize=10)
        for ax in axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Time between the two epochs [d]")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        axes[0].set_ylabel("Excess per epoch [ppt$^2$]")
        from matplotlib.ticker import FormatStrFormatter, NullFormatter
        axes[0].yaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes[0].yaxis.set_minor_formatter(NullFormatter())
        axes[0].set_yticks([0.2, 0.5, 1, 2, 5])
        ps.save(fig, "nmt02_what_the_star_adds.pdf", write)
    # the refit's checks so far: colour, held-out calibration, injections
    col = {name: {r["bin"]: r for r in _refit_bins(f"quiet-{name}", NOISE_REFIT_V3)} for name, *_ in COLOUR_SPLIT}
    kw = [1e3 * c[0]["parts"]["v3"]["kappa_w"] for c in col.values() if 0 in c]
    nums["nmtColourKappaLo"], nums["nmtColourKappaHi"] = f"{min(kw):.2f}", f"{max(kw):.2f}"
    for name, c in col.items():
        if 0 in c:
            nums[f"nmtDrift{name.title()}"] = f"{2e9 * c[0]['parts']['v3']['drift']:.2f}"
    every = [*quiet.values(), *[x for c in col.values() for x in c.values()]]
    clean = [r for r in every if not (r["g_range"][0] >= 10.8 - 1e-9 and r["g_range"][1] <= 12.0 + 1e-9)
             and r["g_range"] != [12.9, 13.0]]               # the feature and its tail; the step's own bin
    for key, g, lags in (("Tail", [11.6, 12.0], slice(4, 6)), ("Step", [12.9, 13.0], slice(4, 7))):
        r = next((x for x in quiet.values() if x["g_range"] == g), None)
        if r is not None:
            v = _var_u(r, r["main"])[lags]
            nums[f"nmt{key}Lo"], nums[f"nmt{key}Hi"] = f"{np.nanmin(v):.2f}", f"{np.nanmax(v):.2f}"
    u = np.concatenate([_var_u(r, r["main"]) for r in clean])
    nums["nmtHeldLo"], nums["nmtHeldHi"] = f"{np.nanmin(u):.2f}", f"{np.nanmax(u):.2f}"
    nums["nmtHeldBins"] = str(len(clean))
    bump = [r for r in quiet.values() if r["g_range"][0] >= 10.8 - 1e-9 and r["g_range"][1] <= 11.6 + 1e-9]
    ub = np.concatenate([_var_u(r, r["main"])[4:6] for r in bump])
    nums["nmtBumpLo"], nums["nmtBumpHi"] = f"{np.nanmin(ub):.2f}", f"{np.nanmax(ub):.2f}"
    inj = [json.loads(f.read_text()) for f in
           sorted((support.DATA / "runs" / NOISE_REFIT_V3 / "quiet-inject").glob("inject_*.json"))]
    dev = [abs(r["fit"][k] / r["truth"][k] - 1) for r in inj for k in ("kappa_w", "ell_w", "drift", "s", "j", "tau_o")]
    nums["nmtInjections"] = str(len(inj))
    nums["nmtInjWorst"] = f"{100 * max(dev):.0f}"
    nums["nmtInjMedian"] = f"{100 * float(np.median(dev)):.1f}"
    if write:
        support.replace_numbers("nmt", nums)
    return nums


NRV_LAG_LABELS = ("1.8 h", "", "3.6--4.8 h", "4.8--7.2 h", "0.3--1 d", "1--3 d", "3--10 d", "10--30 d", "30--100 d", "100--300 d",
                  "300+ d")   # the held-out check's lag bins (``noise_parts.LAG_EDGES``); 0.09–0.15 d holds no pairs


def noise_refit_v3_figures(write: bool = True) -> dict:
    """The refit v3 read in full (``NOISE_REFIT_V3``; DR4 book, "The refit v3: results"; Alexandre, 2026-12-09: "let's
    have a section in the book to describe those results"). nrv01: the slow terms and the field offset against G, the
    evolved quiet stars' likelihood fit (bootstrap errors) beside the giants' excess curves (``_two_terms_of``). nrv02:
    the held-out var u by G bin and lag, the main model. Numbers ``nrv``: the quiet bins' parts, the colour check, the
    injections, the κ_r fits and the giants' cells."""
    import matplotlib.pyplot as plt
    quiet = sorted(_refit_bins("quiet", NOISE_REFIT_V3), key=lambda r: r["bin"])
    nums = {}
    gm = np.array([np.mean(r["g_range"]) for r in quiet])
    gw = np.array([np.diff(r["g_range"])[0] / 2 for r in quiet])

    def val(r, k, f):
        t, e = r["parts"][r["main"]], r.get("errors", {})
        return f * t[k], f * e.get(k, np.nan)
    S = slow_excess_load()
    giants = [(g, _two_terms_of(S, g)) for g in SX_TERMS_G]
    gg = np.array([np.mean(g) for g, _ in giants])
    with ps.style():
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.2))
        panels = (("kappa_w", 1e3, "kappa_w", 1.0, r"weeks term $\kappa_W$ [ppt]"),
                  ("drift", 2e9, "D", 2e3, r"drift, 2D$\times$1000\,d [ppt$^2$]"),
                  ("ell_w", 1.0, "ell_w", 1.0, r"weeks term's time $\ell_W$ [d]"))
        for ax, (k, f, gk, gf, label) in zip(axes, panels, strict=True):
            v = np.array([val(r, k, f) for r in quiet])
            ax.errorbar(gm, v[:, 0], v[:, 1], gw, fmt="o", ms=4, color=ps.COLOURS[0], capsize=0, label="quiet stars")
            ge = [(x[gk] * gf, (x["errors"] or {}).get(gk, np.nan) * gf) for _, x in giants]
            ax.errorbar(gg + 0.03, [a for a, _ in ge], [b for _, b in ge], fmt="s", ms=4, mfc="white",
                        color=ps.COLOURS[1], capsize=0, label="giants")
            ax.axvline(13.0, color="0.5", ls=":", lw=1)
            ax.axvspan(10.8, 11.6, color="0.9", lw=0, zorder=0)
            ax.set(xlabel="$G$ [mag]", title=label)
            ax.title.set_fontsize(10)
            ax.set_ylim(0, None)
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        ps.save(fig, "nrv01_terms_against_g.pdf", write)
        # nrv02: held-out var u by G and lag
        U = np.array([_var_u(r, r["main"]) for r in quiet])
        keep = [i for i in range(U.shape[1]) if np.isfinite(U[:, i]).any()]
        U = U[:, keep]
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.6))
        im = ax.imshow(U, cmap="RdBu_r", vmin=0.7, vmax=1.3, aspect="auto")
        for i in range(U.shape[0]):
            for j in range(U.shape[1]):
                ax.text(j, i, f"{U[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(U[i, j] - 1) > 0.2 else "black")
        ax.set_xticks(range(len(keep)), [NRV_LAG_LABELS[i] for i in keep], rotation=40, ha="right")
        ax.set_yticks(range(len(quiet)), [f"{r['g_range'][0]:g}--{r['g_range'][1]:g}" for r in quiet])
        ax.set(xlabel="Time between the two epochs", ylabel="$G$ [mag]")
        fig.colorbar(im, ax=ax, label="held-out var $u$ (1 = calibrated)")
        ps.save(fig, "nrv02_heldout_by_g_and_lag.pdf", write)
    # numbers: per bin
    for r in quiet:
        w = "ABCDEFGHIJ"[r["bin"]]
        t, e = r["parts"][r["main"]], r.get("errors", {})
        nums[f"nrv{w}G"] = f"{r['g_range'][0]:g}--{r['g_range'][1]:g}"
        nums[f"nrv{w}S"] = f"{t['s']:.2f}"
        nums[f"nrv{w}J"] = f"{1e3 * t['j']:.2f}"
        nums[f"nrv{w}Tauo"] = f"{1e3 * t['tau_o']:.2f}"
        nums[f"nrv{w}KappaW"] = f"{1e3 * t['kappa_w']:.2f}"
        nums[f"nrv{w}KappaWErr"] = f"{1e3 * e.get('kappa_w', np.nan):.2f}"
        nums[f"nrv{w}EllW"] = f"{t['ell_w']:.0f}"
        nums[f"nrv{w}EllWErr"] = f"{e.get('ell_w', np.nan):.0f}"
        nums[f"nrv{w}Drift"] = f"{2e9 * t['drift']:.2f}"
        nums[f"nrv{w}DriftErr"] = f"{2e9 * e.get('drift', np.nan):.2f}"
        nums[f"nrv{w}A"] = f"{1e3 * t.get('white_big', 0.0):.2f}"
        nums[f"nrv{w}Nu"] = f"{t['nu']:.1f}"
        nums[f"nrv{w}Main"] = r["main"]
        nums[f"nrv{w}Boot"] = str(r.get("boot_draws", 0))
        nums[f"nrv{w}Ur"] = f"{1e3 * r['parts']['v3r'].get('kappa_r', 0.0):.1f}"
        nums[f"nrv{w}EllR"] = f"{r['parts']['v3r'].get('ell_r', 0.0):.0f}"
        u = _var_u(r, r["main"])
        nums[f"nrv{w}UMax"] = f"{np.nanmax(np.abs(u - 1)) + 1 if np.nanmax(u) - 1 >= 1 - np.nanmin(u) else np.nanmin(u):.2f}"
    sel = lambda lo, hi: [r for r in quiet if r["g_range"][0] >= lo - 1e-9 and r["g_range"][1] <= hi + 1e-9]
    for key, lo, hi in (("Mid", 11.6, 12.9), ("Faint", 13.0, 13.5)):
        kw = [1e3 * r["parts"][r["main"]]["kappa_w"] for r in sel(lo, hi)]
        dr = [2e9 * r["parts"][r["main"]]["drift"] for r in sel(lo, hi)]
        lw = [r["parts"][r["main"]]["ell_w"] for r in sel(lo, hi)]
        nums[f"nrv{key}KappaLo"], nums[f"nrv{key}KappaHi"] = f"{min(kw):.2f}", f"{max(kw):.2f}"
        nums[f"nrv{key}DriftLo"], nums[f"nrv{key}DriftHi"] = f"{min(dr):.2f}", f"{max(dr):.2f}"
        nums[f"nrv{key}EllLo"], nums[f"nrv{key}EllHi"] = f"{min(lw):.0f}", f"{max(lw):.0f}"
    clean = [r for r in quiet if r["g_range"] in ([9.5, 10.8], [12.0, 12.5], [12.5, 12.9], [13.0, 13.25],
                                                    [13.25, 13.5])]
    uc = np.concatenate([_var_u(r, r["main"]) for r in clean])
    nums["nrvCleanBins"] = str(len(clean))
    nums["nrvCleanLo"], nums["nrvCleanHi"] = f"{np.nanmin(uc):.2f}", f"{np.nanmax(uc):.2f}"
    ub = np.concatenate([_var_u(r, r["main"])[4:6] for r in sel(10.8, 12.0)])
    nums["nrvBumpLo"], nums["nrvBumpHi"] = f"{np.nanmin(ub):.2f}", f"{np.nanmax(ub):.2f}"
    ub1 = np.concatenate([_var_u(r, "slow1")[4:6] for r in sel(10.8, 12.0)])
    nums["nrvBumpVoneLo"], nums["nrvBumpVoneHi"] = f"{np.nanmin(ub1):.2f}", f"{np.nanmax(ub1):.2f}"
    step = next(r for r in quiet if r["g_range"] == [12.9, 13.0])
    us = _var_u(step, step["main"])[3:7]
    nums["nrvStepLo"], nums["nrvStepHi"] = f"{np.nanmin(us):.2f}", f"{np.nanmax(us):.2f}"
    kr = [r["parts"]["v3r"] for r in sel(10.8, 12.0)]
    nums["nrvKrLo"], nums["nrvKrHi"] = f"{1e3 * min(x['kappa_r'] for x in kr):.1f}", \
        f"{1e3 * max(x['kappa_r'] for x in kr):.1f}"
    nums["nrvEllRBound"] = "30"
    # colour check
    for name, *_ in COLOUR_SPLIT:
        for r in _refit_bins(f"quiet-{name}", NOISE_REFIT_V3):
            t, e = r["parts"][r["main"]], r.get("errors", {})
            w = f"{name.title()}{'Bright' if r['bin'] == 0 else 'Faint'}"
            nums[f"nrvCol{w}KappaW"] = f"{1e3 * t['kappa_w']:.2f}"
            nums[f"nrvCol{w}Drift"] = f"{2e9 * t['drift']:.2f}"
            nums[f"nrvCol{w}DriftErr"] = f"{2e9 * e.get('drift', np.nan):.2f}"
            nums[f"nrvCol{w}EllW"] = f"{t['ell_w']:.0f}"
    # injections
    inj = [json.loads(f.read_text()) for f in
           sorted((support.DATA / "runs" / NOISE_REFIT_V3 / "quiet-inject").glob("inject_*.json"))]
    nums["nrvInjections"] = str(len(inj))
    for k, name in (("s", "S"), ("j", "J"), ("tau_o", "Tauo"), ("kappa_w", "KappaW"), ("ell_w", "EllW"),
                    ("drift", "Drift"), ("white_big", "A")):
        d = np.array([r["fit"][k] / r["truth"][k] - 1 for r in inj if r["truth"].get(k)])
        nums[f"nrvInj{name}Median"] = f"{100 * np.median(d):.1f}"
        nums[f"nrvInj{name}Worst"] = f"{100 * np.max(np.abs(d)):.0f}"
    # the giants' likelihood cells
    cells = [json.loads(f.read_text()) for f in sorted((support.DATA / "runs" / NOISE_REFIT_V3 / "giants")
                                                       .glob("cell_*.json"))]
    s_hi = np.exp(4.0)
    nums["nrvGiantCells"] = str(len(cells))
    nums["nrvGiantCellsAtBound"] = str(sum(c["parts"][c["main"]]["s"] > 0.99 * s_hi or
                                           c["parts"][c["main"]]["s"] > 0.99 * np.exp(2.0) for c in cells))
    if write:
        support.replace_numbers("nrv", nums)
    return nums

# Gaia's instrument events in DR4's span, from the literature review (notes/dr4_book/literature_calibration.tex,
# "A drift common to all stars, and the known events": Prusti et al. 2016; the DR4 documentation, Table 1.13)
NFV_COLOURS = {"blue": "Blue", "mid": "Mid", "red": "Red"}   # the colour check's stages
NFV_YEARS = (1, 4)     # the year separations whose field-offset covariance is the lasting part (5: few stars)


def _fov_bins(stage: str) -> dict:
    """A stage of the known-fields run by G range: bin files, or the excess files for ``quiet-excess``."""
    d = support.DATA / "runs" / NOISE_REFIT_FOV / stage
    pat = "excess_*.json" if stage == "quiet-excess" else "*_*.json"
    out = {}
    for f in sorted(d.glob(pat)):
        r = json.loads(f.read_text())
        out.setdefault(tuple(r["g_range"]), []).append(r)
    return out


def field_offset_split(r: dict) -> dict:
    """A quiet bin's field offset 2τ_o² split three ways [ppt²], from its year-by-year field offsets (``fields`` /
    ``offset_years``, ``noise_parts.field_offset_years``): the lasting part, the covariance of a star's yearly
    Δ = (field 2 − field 1) over years 1–4 apart (mean, 2τ_p²); the common part, the mean over stars of each year's Δ,
    squared and averaged (μ², the same for every star: a calibration, absorbed by τ_o when the pairs' mean is 0); and the
    rest, renewed within a year (2τ_y²). ``sound`` is False where a separation's covariance error exceeds 0.03 ppt²
    (bins where a few stars' Δ run wild)."""
    t = r["parts"][r["main"]]
    oy = r["fields"]["offset_years"]
    cov = [c for c in oy["cov_by_separation"] if NFV_YEARS[0] <= c["separation"] <= NFV_YEARS[1]]
    lasting = 1e6 * float(np.mean([c["cov"] for c in cov]))
    sound = all(c["error"] is not None and 1e6 * c["error"] < 0.03 for c in cov)
    mu2 = 1e6 * float(np.nanmean(np.square([np.nan if x is None else x for x in oy["mean_delta"]])))
    total = 2e6 * t["tau_o"] ** 2
    return {"total": total, "lasting": lasting, "common": mu2, "renewed": total - lasting - mu2, "sound": sound,
            "mu": float(np.sqrt(mu2))}


def noise_refit_fov_figures(write: bool = True) -> dict:
    """The quiet refit on DR4's known fields read (``NOISE_REFIT_FOV``; DR4 book, "The refit on known fields";
    Alexandre, 2026-12-09: "Write the fov results in the book, and the new form of the variance"). nfv01: against G,
    the drift from the pair likelihood and from the excess estimator on the same quiet stars (``slow_two_terms``), and
    the injections' recovered drift; and the held-out var u at 1–3 d with every transit and without the large-error
    ones (``quiet-cut``). nfv02: the field offset 2τ_o² by G, split into its lasting, common and renewed parts
    (``field_offset_split``). Numbers ``nfv``, the colour check's (``quiet-blue``/``-mid``/``-red``) too."""
    import matplotlib.pyplot as plt
    quiet = {g: v[0] for g, v in _fov_bins("quiet").items()}
    old = {tuple(r["g_range"]): r for r in _refit_bins("quiet", NOISE_REFIT_V3)}
    cut = {g: v[0] for g, v in _fov_bins("quiet-cut").items()}
    exc = {g: v[0] for g, v in _fov_bins("quiet-excess").items()}
    inj = _fov_bins("quiet-inject")
    gs = sorted(quiet)
    gm = np.array([np.mean(g) for g in gs])
    gw = np.array([(g[1] - g[0]) / 2 for g in gs])
    nums = {}
    lik = np.array([2e9 * quiet[g]["parts"][quiet[g]["main"]]["drift"] for g in gs])
    ex = [slow_two_terms(exc[g]["raw"]["e_all"], exc[g]["raw"]["e_err_all"]) for g in gs]
    exd = np.array([2e3 * x["D"] for x in ex])
    exe = np.array([2e3 * (x["errors"] or {}).get("D", np.nan) for x in ex])
    exk = np.array([x["kappa_w"] for x in ex])
    exdr = np.array([2e3 * slow_two_terms(exc[g]["drift_removed"]["e_all"], exc[g]["drift_removed"]["e_err_all"])["D"]
                     for g in gs])
    inj_ratio = {g: [r["fit"][k] / r["truth"][k] for r in inj[g] for k in ("s", "j", "kappa_w", "ell_w", "drift", "tau_o")]
                 for g in gs}
    inj_drift = np.array([np.median([r["fit"]["drift"] / r["truth"]["drift"] for r in inj[g]]) for g in gs])
    truth_drift = 2e9 * inj[gs[0]][0]["truth"]["drift"]
    gc = sorted(cut)
    U13 = lambda r: _var_u(r, r["main"])[5]       # 1–3 d
    U031 = lambda r: _var_u(r, r["main"])[4]      # 0.3–1 d
    split = {g: field_offset_split(quiet[g]) for g in gs}
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2))
        ax = axes[0]
        ax.errorbar(gm, lik, xerr=gw, fmt="o", ms=5, color=ps.COLOURS[0], capsize=0, label="pair likelihood")
        ax.errorbar(gm + 0.03, exd, exe, fmt="s", ms=5, mfc="white", color=ps.COLOURS[1], capsize=0,
                    label="excess estimator")
        ax.plot(gm, inj_drift * truth_drift, "x", ms=6, color="0.3", label="injected 0.2, recovered")
        ax.set(xlabel="$G$ [mag]", ylabel=r"drift [ppt$^2$ per 1000\,d]", ylim=(0, None))
        ax.set_title("Same quiet stars, two estimators", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax = axes[1]
        gcm = np.array([np.mean(g) for g in gc])
        ax.plot(gcm, [U13(quiet[g]) for g in gc], "o-", color=ps.COLOURS[0], label="every transit")
        ax.plot(gcm, [U13(cut[g]) for g in gc], "s--", mfc="white", color=ps.COLOURS[1],
                label=r"$\sigma > 2\times$ median dropped")
        ax.axhspan(0.9, 1.1, color="0.92", lw=0, zorder=0)
        ax.axhline(1, color="0.5", lw=1)
        ax.set(xlabel="$G$ [mag]", ylabel=r"held-out var $u$ at 1--3\,d", ylim=(0.9, 1.48))
        ax.set_title(r"The $G\approx11$ feature", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ps.save(fig, "nfv01_drift_and_cut.pdf", write)
        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.7, 3.2))
        good = [g for g in gs if split[g]["sound"]]
        x = np.arange(len(good))
        parts = (("lasting", "lasts the mission"), ("common", "same for every star"), ("renewed", "renewed within a year"))
        bottom = np.zeros(len(good))
        for k, (key, label) in enumerate(parts):
            v = np.array([max(split[g][key], 0.0) for g in good])
            ax.bar(x, v, bottom=bottom, color=ps.COLOURS[k], label=label, width=0.7)
            bottom += v
        ax.set_xticks(x, [f"{g[0]:g}--{g[1]:g}" for g in good], rotation=30, ha="right")
        ax.set(xlabel="$G$ [mag]", ylabel=r"field offset $2\tau_o^2$ [ppt$^2$]")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ps.save(fig, "nfv02_field_offset_split.pdf", write)
    # numbers
    for i, g in enumerate(gs):
        w = "ABCDEFGHIJ"[i]
        r, o = quiet[g], old[g]
        t, to = r["parts"][r["main"]], o["parts"][o["main"]]
        nums[f"nfv{w}G"] = f"{g[0]:g}--{g[1]:g}"
        nums[f"nfv{w}Tauo"] = f"{1e3 * t['tau_o']:.2f}"
        nums[f"nfv{w}TauoOld"] = f"{1e3 * to['tau_o']:.2f}"
        nums[f"nfv{w}Drift"] = f"{lik[i]:.2f}"
        nums[f"nfv{w}DriftExcess"] = f"{exd[i]:.2f}"
        nums[f"nfv{w}KappaW"] = f"{1e3 * t['kappa_w']:.2f}"
        nums[f"nfv{w}KappaWExcess"] = f"{exk[i]:.2f}"
        nums[f"nfv{w}SixHour"] = f"{_var_u(r, r['main'])[3]:.2f}"
        nums[f"nfv{w}SixHourOld"] = f"{_var_u(o, o['main'])[3]:.2f}"
        sp = split[g]
        for k in ("total", "lasting", "common", "renewed"):
            nums[f"nfv{w}Off{k.capitalize()}"] = f"{sp[k]:.3f}"
        nums[f"nfv{w}OffMu"] = f"{sp['mu']:.2f}"
        nums[f"nfv{w}OffSound"] = "yes" if sp["sound"] else "no"
        nums[f"nfv{w}LastShare"] = f"{100 * sp['lasting'] / sp['total']:.0f}"
        nums[f"nfv{w}CommonShare"] = f"{100 * sp['common'] / sp['total']:.0f}"
    for i, g in enumerate(gc):
        w = "ABCDE"[i]
        nums[f"nfvCut{w}G"] = f"{g[0]:g}--{g[1]:g}"
        nums[f"nfvCut{w}UThree"] = f"{U031(quiet[g]):.2f}, {U13(quiet[g]):.2f}"
        nums[f"nfvCut{w}UThreeCut"] = f"{U031(cut[g]):.2f}, {U13(cut[g]):.2f}"
        nums[f"nfvCut{w}PairsKept"] = f"{100 * cut[g]['pairs_fitted'] / quiet[g]['pairs_fitted']:.0f}"
        nums[f"nfvCut{w}EllR"] = f"{cut[g]['parts']['v3r'].get('ell_r', 0.0):.0f}"
    half = [r["fields"]["share_pairs_at_half"] for r in quiet.values()]
    withf = [r["fields"]["share_with_field"] for r in quiet.values()]
    nums["nfvPairsAtHalf"] = f"{max(half):.2f}"
    nums["nfvShareWithField"] = f"{100 * min(withf):.0f}"
    dt = [abs(quiet[g]["parts"][quiet[g]["main"]]["tau_o"] / old[g]["parts"][old[g]["main"]]["tau_o"] - 1) for g in gs]
    nums["nfvTauoChangeMax"] = f"{100 * max(dt):.0f}"
    six = [_var_u(quiet[g], quiet[g]["main"])[3] for g in gs]
    nums["nfvSixHourLo"], nums["nfvSixHourHi"] = f"{min(six):.2f}", f"{max(six):.2f}"
    ratio = lik / exd
    nums["nfvDriftRatioLo"], nums["nfvDriftRatioHi"] = f"{ratio.min():.1f}", f"{ratio.max():.1f}"
    nums["nfvDriftExcessLo"], nums["nfvDriftExcessHi"] = f"{np.min(exd):.2f}", f"{np.max(exd):.2f}"
    nums["nfvDriftLikLo"], nums["nfvDriftLikHi"] = f"{np.min(lik):.2f}", f"{np.max(lik):.2f}"
    nums["nfvDriftRemovedChangeMax"] = f"{np.max(np.abs(exdr - exd)):.2f}"
    nums["nfvInjDriftTruth"] = f"{truth_drift:.2f}"
    nums["nfvInjWorst"] = f"{100 * max(abs(x - 1) for v in inj_ratio.values() for x in v):.0f}"
    nums["nfvInjDriftWorst"] = f"{100 * np.max(np.abs(inj_drift - 1)):.0f}"
    nums["nfvInjectionsPerBin"] = str(len(inj[gs[0]]))
    good = [split[g] for g in gs if split[g]["sound"]]
    ls = [100 * s["lasting"] / s["total"] for s in good]
    nums["nfvLastShareLo"], nums["nfvLastShareHi"] = f"{min(ls):.0f}", f"{max(ls):.0f}"
    nums["nfvSoundBins"] = str(len(good))
    old_col = {c: {tuple(r["g_range"]): r for r in _refit_bins(f"quiet-{c}", NOISE_REFIT_V3)} for c in NFV_COLOURS}
    for c, cw in NFV_COLOURS.items():
        for g, v in _fov_bins(f"quiet-{c}").items():
            r, o = v[0], old_col[c][g]
            t, to = r["parts"][r["main"]], o["parts"][o["main"]]
            gw_ = "Bright" if g[1] <= 12.9 + 1e-9 else "Faint"
            sp = field_offset_split(r)
            key = f"nfvCol{cw}{gw_}"
            nums[f"{key}Tauo"] = f"{1e3 * t['tau_o']:.2f}"
            nums[f"{key}TauoOld"] = f"{1e3 * to['tau_o']:.2f}"
            nums[f"{key}KappaW"] = f"{1e3 * t['kappa_w']:.2f}"
            nums[f"{key}Drift"] = f"{2e9 * t['drift']:.2f}"
            nums[f"{key}LastShare"] = f"{100 * sp['lasting'] / sp['total']:.0f}" if sp["sound"] else "--"
            nums[f"{key}OffMu"] = f"{sp['mu']:.2f}"
            nums[f"{key}Sound"] = "yes" if sp["sound"] else "no"
            dk = max(abs(t[k] / to[k] - 1) for k in ("kappa_w", "drift", "s", "j"))
            nums[f"{key}OtherChange"] = f"{100 * dk:.0f}"
    if write:
        support.replace_numbers("nfv", nums)
    return nums


NPD_PERIODS = {"p1": "One", "p2": "Two", "p3": "Three"}   # the periods run's periods and their number-key names


def _periods_bins(stage: str) -> dict:
    """A stage of the periods run by G range."""
    out = {}
    for f in sorted((support.DATA / "runs" / NOISE_REFIT_PERIODS / stage).glob("*_*.json")):
        r = json.loads(f.read_text())
        out.setdefault(tuple(r["g_range"]), []).append(r)
    return out


def noise_refit_periods_figures(write: bool = True) -> dict:
    """The quiet refit per period of the mission read (``NOISE_REFIT_PERIODS``; DR4 book, "The refit by mission
    period"; Alexandre, 2026-12-09: "Yes, add a section"). Periods p1 (to the 2015-06-03 decontamination), p2 (to
    2016-08-22), p3 (after), against the whole mission's known-fields refit (``NOISE_REFIT_FOV``). npd01: against G, the
    drift from the pair likelihood and from the excess estimator (``slow_two_terms``, lag bins of fewer than
    ``SLOW_MIN_PAIRS`` pairs left out), whole mission and p3; and the held-out var u at 1–3 d per period. npd02: the
    excess against lag in one G bin, per period and over the mission. Numbers ``npd``."""
    import matplotlib.pyplot as plt
    mission = {g: v[0] for g, v in _fov_bins("quiet").items()}
    mexc = {g: v[0] for g, v in _fov_bins("quiet-excess").items()}
    quiet = {p: {g: v[0] for g, v in _periods_bins(f"quiet-{p}").items()} for p in NPD_PERIODS}
    exc = {p: {g: v[0] for g, v in _periods_bins(f"excess-{p}").items()} for p in NPD_PERIODS}
    inj = _periods_bins("inject-p1")
    gs = sorted(mission)
    gm = np.array([np.mean(g) for g in gs])
    gw = np.array([(g[1] - g[0]) / 2 for g in gs])
    lik_d = lambda r: 2e9 * r["parts"][r["main"]]["drift"]
    exc_f = lambda r: slow_two_terms(r["raw"]["e_all"], r["raw"]["e_err_all"], r["raw"]["pairs_all"])
    U13 = lambda r: _var_u(r, r["main"])[5]
    lik = {"all": np.array([lik_d(mission[g]) for g in gs])}
    exd = {"all": np.array([2e3 * exc_f(mexc[g])["D"] for g in gs])}
    for p in NPD_PERIODS:
        lik[p] = np.array([lik_d(quiet[p][g]) for g in gs])
        exd[p] = np.array([2e3 * exc_f(exc[p][g])["D"] for g in gs])
    nfit = {p: int(np.sum((np.arange(10) >= 4) & (np.asarray(exc[p][gs[0]]["raw"]["pairs_all"]) >= SLOW_MIN_PAIRS)))
            for p in NPD_PERIODS}
    show = gs[5]                      # G 12.0–12.5: many stars, no G ≈ 11 feature
    nums = {}
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2))
        ax = axes[0]
        for key, c, lab in (("all", ps.COLOURS[0], "whole mission"), ("p3", ps.COLOURS[2], "after 2016-08")):
            ax.errorbar(gm, lik[key], xerr=gw, fmt="o-", ms=5, color=c, capsize=0, label=f"likelihood, {lab}")
            ax.plot(gm, exd[key], "s--", ms=5, mfc="white", color=c, label=f"excess, {lab}")
        ax.set(xlabel="$G$ [mag]", ylabel=r"drift [ppt$^2$ per 1000\,d]", ylim=(0, None))
        ax.set_title("Two estimators, two spans", fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        ax = axes[1]
        for k, (p, lab) in enumerate((("p1", "to 2015-06"), ("p2", "2015-06 to 2016-08"), ("p3", "after 2016-08"))):
            ax.plot(gm, [U13(quiet[p][g]) for g in gs], "o-", ms=4, color=ps.COLOURS[k], label=lab)
        ax.plot(gm, [U13(mission[g]) for g in gs], "k--", lw=1.2, label="whole mission")
        ax.axhspan(0.9, 1.1, color="0.92", lw=0, zorder=0)
        ax.axhline(1, color="0.5", lw=1)
        ax.set(xlabel="$G$ [mag]", ylabel=r"held-out var $u$ at 1--3\,d")
        ax.set_title(r"The $G\approx11$ feature by period", fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        ps.save(fig, "npd01_drift_and_feature.pdf", write)
        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.7, 3.2))
        lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])
        for k, (p, lab) in enumerate((("p1", "to 2015-06"), ("p2", "2015-06 to 2016-08"), ("p3", "after 2016-08"))):
            r = exc[p][show]["raw"]
            m = np.asarray(r["pairs_all"]) >= SLOW_MIN_PAIRS
            ax.errorbar(lag[m], np.asarray(r["e_all"])[m], np.asarray(r["e_err_all"])[m], fmt="o-", ms=4,
                        color=ps.COLOURS[k], capsize=0, label=lab)
        r = mexc[show]["raw"]
        ax.plot(lag, r["e_all"], "k--", lw=1.2, label="whole mission")
        ax.set_xscale("log")
        ax.set(xlabel="time between epochs [d]", ylabel=r"excess variance [ppt$^2$]", ylim=(0, None))
        ax.set_title(rf"Quiet stars, $G$ {show[0]:g}--{show[1]:g}", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ps.save(fig, "npd02_excess_by_period.pdf", write)
    for i, g in enumerate(gs):
        w = "ABCDEFGHIJ"[i]
        nums[f"npd{w}G"] = f"{g[0]:g}--{g[1]:g}"
        for p, pw in NPD_PERIODS.items():
            r = quiet[p][g]
            t = r["parts"][r["main"]]
            nums[f"npd{w}Drift{pw}"] = f"{lik[p][i]:.2f}"
            nums[f"npd{w}Excess{pw}"] = f"{exd[p][i]:.2f}"
            nums[f"npd{w}U{pw}"] = f"{U13(r):.2f}"
            nums[f"npd{w}S{pw}"] = f"{t['s']:.2f}"
            nums[f"npd{w}Tauo{pw}"] = f"{1e3 * t['tau_o']:.2f}"
        nums[f"npd{w}UAll"] = f"{U13(mission[g]):.2f}"
        nums[f"npd{w}RatioThree"] = f"{lik['p3'][i] / exd['p3'][i]:.1f}"
    lo_hi = lambda v, f: (f"{np.min(v):{f}}", f"{np.max(v):{f}}")
    nums["npdDriftThreeLo"], nums["npdDriftThreeHi"] = lo_hi(lik["p3"], ".2f")
    nums["npdExcessThreeLo"], nums["npdExcessThreeHi"] = lo_hi(exd["p3"], ".2f")
    nums["npdRatioThreeLo"], nums["npdRatioThreeHi"] = lo_hi(lik["p3"] / exd["p3"], ".1f")
    nums["npdRatioAllLo"], nums["npdRatioAllHi"] = lo_hi(lik["all"] / exd["all"], ".1f")
    nums["npdDriftOneLo"], nums["npdDriftOneHi"] = lo_hi(lik["p1"], ".1f")
    nums["npdDriftTwoLo"], nums["npdDriftTwoHi"] = lo_hi(lik["p2"], ".2f")
    ir = [r["fit"]["drift"] / r["truth"]["drift"] for v in inj.values() for r in v]
    nums["npdInjDriftLo"], nums["npdInjDriftHi"] = lo_hi(ir, ".1f")
    nums["npdInjDriftTruth"] = f"{2e9 * next(iter(inj.values()))[0]['truth']['drift']:.2f}"
    it = [r["fit"]["tau_o"] / r["truth"]["tau_o"] - 1 for v in inj.values() for r in v]
    nums["npdInjTauoWorst"] = f"{100 * np.max(np.abs(it)):.0f}"
    feat = [i for i, g in enumerate(gs) if 11.0 - 1e-9 <= g[0] and g[1] <= 11.6 + 1e-9]
    for p, pw in NPD_PERIODS.items():
        nums[f"npdFeature{pw}Lo"], nums[f"npdFeature{pw}Hi"] = lo_hi([U13(quiet[p][gs[i]]) for i in feat], ".2f")
        nums[f"npdLagBins{pw}"] = str(nfit[p])
        e310 = [exc[p][g]["raw"]["e_all"][4] for g in gs]
        nums[f"npdThreeTen{pw}Lo"], nums[f"npdThreeTen{pw}Hi"] = lo_hi(e310, ".1f")
        nums[f"npdStars{pw}"] = f"{sum(quiet[p][g]['stars_fitted'] + quiet[p][g]['stars_held_out'] for g in gs):,}".replace(",", "\\,")
    nums["npdShowG"] = f"{show[0]:g}--{show[1]:g}"
    fall = 100 * (1 - lik["p3"] / lik["all"])
    nums["npdDriftFallLo"], nums["npdDriftFallHi"] = lo_hi(fall, ".0f")
    most = lik["p1"][lik["p1"] > 1.0]
    nums["npdDriftOneMostN"] = str(most.size)
    nums["npdDriftOneMostLo"], nums["npdDriftOneMostHi"] = lo_hi(most, ".0f")
    bright = [g for g in gs if g[1] <= 12.0 + 1e-9]
    spread = lambda k: max(np.ptp([quiet[p][g]["parts"][quiet[p][g]["main"]][k] for p in NPD_PERIODS])
                           / mission[g]["parts"][mission[g]["main"]][k] for g in bright)
    nums["npdSSpreadBright"] = f"{100 * spread('s'):.0f}"
    nums["npdTauoSpreadBright"] = f"{100 * spread('tau_o'):.0f}"
    if write:
        support.replace_numbers("npd", nums)
    return nums


CCS_SM_BINS = ((10.5, 10.8), (10.8, 11.1), (11.1, 11.4), (11.4, 11.7), (11.7, 12.0))   # the sample's quiet range
CCS_SHARE_EDGES = (0, 0.01, 0.2, 0.4, 0.6, 0.8, 0.99, 1.01)    # a transit's share of AF2–9 CCDs saturated


def ccd_sample_load(only: int | None = None, group: str | None = "quiet") -> dict:
    """The per-CCD sample's batches fetched so far (``data/dr4_ccd/sample/ccd/batch_*.zip``), read by
    ``ccd_photometry.read_zip`` and concatenated; ``only``: that batch file alone. ``group``: the sample's stars of that
    group alone (``ids.npz``'s ``group``: "quiet" or "giants"; None for both). A batch is a random draw from the whole
    sample, both groups and every magnitude range (2026-12-11: the first readings took the giants at Sky Mapper
    10.5–12 as quiet stars)."""
    from gaia_asteroseismology.observations import ccd_photometry as cp
    files = sorted((support.ROOT / CCD_SAMPLE / "ccd").glob("batch_*.zip"))
    if only is not None:
        files = [f for f in files if f.name == f"batch_{only:04d}.zip"]
    if not files:
        raise FileNotFoundError(f"no batch under {support.ROOT / CCD_SAMPLE / 'ccd'}")
    parts = [cp.read_zip(f) for f in files]
    out = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    ids = np.load(support.ROOT / CCD_SAMPLE / "ids.npz")
    o = np.argsort(ids["source_id"])
    pos = np.clip(np.searchsorted(ids["source_id"][o], out["source_id"]), 0, o.size - 1)
    found = ids["source_id"][o][pos] == out["source_id"]
    if not found.all():
        raise ValueError(f"{int((~found).sum())} rows of stars not in ids.npz")
    out["group"] = np.asarray(ids["group"])[o][pos].astype(str)
    if group is not None:
        keep = out["group"] == group
        out = {k: v[keep] for k, v in out.items()}
    out["batches"] = len(files)
    return out


def _star_relative(sid, x) -> np.ndarray:
    """x over its star's median, minus 1."""
    out = np.full(len(x), np.nan)
    for s in np.unique(sid):
        m = sid == s
        out[m] = x[m] / np.nanmedian(x[m]) - 1
    return out


def _lag_correlation(sid, t, v, lag_edges, min_n: int = 30, min_sd: float = 0.05) -> np.ndarray:
    """The mean over stars of v's normalised product between a star's transits, by lag bin."""
    acc = [[] for _ in range(len(lag_edges) - 1)]
    for s in np.unique(sid):
        m = (sid == s) & np.isfinite(t) & np.isfinite(v)
        if m.sum() < min_n or np.std(v[m]) < min_sd:
            continue
        x, tt = v[m] - v[m].mean(), t[m]
        i, j = np.triu_indices(tt.size, 1)
        lag, pr = np.abs(tt[j] - tt[i]), x[i] * x[j] / x.var()
        for b in range(len(lag_edges) - 1):
            k = (lag >= lag_edges[b]) & (lag < lag_edges[b + 1])
            if k.any():
                acc[b].append(pr[k].mean())
    return np.array([np.mean(a) if a else np.nan for a in acc])


CCS_EXAMPLE = 732901195144105984     # a quiet star at Sky Mapper 11.04–11.19, at the 11.13 gate (batch 0)


def _ccs_example_figure(C, q, gated, sat, write: bool) -> dict:
    """ccs00: one star's CCD-level data at the 11.13 gate. Top: its transits' exposure index over the mission (two
    levels: gated and full integration) and their flux, by gate and saturated share. Bottom: the nine AF fluxes inside
    four of its transits (gated; full, none saturated; full, part saturated; full, all saturated), saturated CCDs
    filled. Returns its numbers."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations import ccd_photometry as cp
    m = np.flatnonzero(C["source_id"] == CCS_EXAMPLE)
    if m.size == 0:
        return {}
    t = np.nanmedian(C["t"][m], 1)
    o = np.argsort(t)
    m, t = m[o], t[o]
    F, E, n = cp.transit_flux(C["af"][m], C["afe"][m])
    med = np.median(F)
    rel = 1e3 * (F / med - 1)
    satm = sat[m]                                                    # AF1–9
    fin = np.isfinite(C["af"][m])
    share = satm[:, 1:].sum(1) / np.maximum(fin[:, 1:].sum(1), 1)    # AF2–9, as elsewhere
    g = gated[m]
    kinds = (("gated", g & (share < 0.01)), ("full, none saturated", ~g & (share < 0.01)),
             ("full, part saturated", ~g & (share > 0.3) & (share < 0.7)), ("full, all saturated", ~g & (share > 0.99)))
    pick = []
    for _, k in kinds:                                               # the transit nearest its kind's median flux
        idx = np.flatnonzero(k & (n >= 8))
        pick.append(idx[np.argmin(np.abs(rel[idx] - np.median(rel[idx])))] if idx.size else None)
    cat_col = {"none": "0.55", "part": ps.COLOURS[1], "all": ps.COLOURS[3]}
    cat = np.where(share < 0.01, "none", np.where(share > 0.99, "all", "part"))
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 5.6))
        outer = fig.add_gridspec(2, 1, hspace=0.5)
        top = outer[0].subgridspec(1, 2, wspace=0.35)
        bottom = outer[1].subgridspec(1, 4, wspace=0.1)
        ax = fig.add_subplot(top[0])
        ax.plot(ps.bjd(t[g]), q[m][g], "o", ms=4, color=ps.COLOURS[0], label="gated")
        ax.plot(ps.bjd(t[~g]), q[m][~g], "s", ms=4, mfc="white", color="0.3", label="full integration")
        ax.set(xlabel=r"BJD$_{\rm TCB}-2\,450\,000$", ylabel=r"error$/\sqrt{\rm flux}$", ylim=(0.5, 1.8))
        ax.set_title("Each transit's integration", fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
        ax = fig.add_subplot(top[1])
        for c_, lab in (("none", "none saturated"), ("part", "part saturated"), ("all", "all saturated")):
            for gg, mk in ((True, "o"), (False, "s")):
                k = (cat == c_) & (g == gg)
                if k.any():
                    ax.plot(ps.bjd(t[k]), rel[k], mk, ms=4, color=cat_col[c_], label=lab if not gg else None)
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set(xlabel=r"BJD$_{\rm TCB}-2\,450\,000$", ylabel="transit flux [ppt]")
        ax.set_title("Each transit's flux (circles gated)", fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        for j, ((lab, _), k) in enumerate(zip(kinds, pick, strict=True)):
            ax = fig.add_subplot(bottom[j])
            if k is None:
                ax.set_axis_off()
                continue
            y = 1e3 * (C["af"][m[k]] / med - 1)
            ye = 1e3 * C["afe"][m[k]] / med
            x = np.arange(1, 10)
            sk = satm[k]
            ax.errorbar(x[~sk], y[~sk], ye[~sk], fmt="o", ms=4, mfc="white", color="0.3", capsize=0)
            ax.errorbar(x[sk], y[sk], ye[sk], fmt="s", ms=4, color=ps.COLOURS[3], capsize=0)
            ax.axhline(rel[k], color=ps.COLOURS[0], lw=1.5, ls="--")
            ax.axhline(0, color="k", lw=0.8, ls=":")
            ax.set_xticks([1, 3, 5, 7, 9], ["AF1", "AF3", "AF5", "AF7", "AF9"], fontsize=7)
            ax.set_ylim(-14, 18)
            ax.set_title(lab.replace(", ", ",\n"), fontsize=9)
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("CCD flux [ppt]")
        fig.text(0.5, 0.005, "red squares: saturation removed; dashed: the transit's $G$; dotted: the star's median",
                 ha="center", fontsize=8)
        ps.save(fig, "ccs00_one_star.pdf", write)
    nums = {"ccsExG": f"{np.median(C['sm_mag'][m]):.2f}", "ccsExTransits": str(m.size),
            "ccsExGated": str(int(g.sum())), "ccsExFull": str(int((~g).sum())),
            "ccsExGatedSat": str(int(np.sum(g & (share > 0.01)))),
            "ccsExFullAll": str(int(np.sum(~g & (share > 0.99)))),
            "ccsExFullPart": str(int(np.sum(~g & (share > 0.01) & (share <= 0.99)))),
            "ccsExFullNone": str(int(np.sum(~g & (share < 0.01)))),
            "ccsExAllFlux": f"{np.median(rel[~g & (share > 0.99)]):+.1f}",
            "ccsExNoneFlux": f"{np.median(rel[share < 0.01]):+.1f}"}
    return nums


def ccd_sample_figures(write: bool = True) -> dict:
    """The per-CCD sample read (DR4 book, "The gate and the saturation correction, read from the CCDs"; Alexandre,
    2026-12-09: "plot in detail what you found, how you read the gate from the ccd level information, how you find
    saturation, and what this implies, and also which flags you use and why they are wrong"). ccs01: the gate read off
    the CCDs, q's median against the Sky Mapper magnitude with the steps found, and q's two levels near the 11.1 step.
    ccs02: the flags against the magnitude (the share of transits with each) and what each flagged CCD's flux does
    against its transit's G; ccs00: one star at the 11.13 gate, its CCDs inside four transits. ccs03: a transit's flux and error against its share of saturated CCDs. ccs04: how long a
    star's saturated share and gate setting last, by lag. Numbers ``ccs``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations import ccd_photometry as cp
    C = ccd_sample_load()
    sid, sm = C["source_id"], C["sm_mag"]
    t = np.nanmedian(np.where(np.isfinite(C["t"]), C["t"], np.nan), 1)
    fin = np.isfinite(C["af"][:, 1:])                                  # AF2–9
    qk = cp.exposure_index(C["af"], C["afe"])
    q = cp.transit_index(C["af"], C["afe"])
    steps = cp.gate_steps(sm, q, lo=10.0, hi=12.6)
    which, gated = cp.gate_state(sm, q, steps)
    sat = cp.saturated(C["ccd_proc"])[:, 1:] & fin                     # AF2–9
    outl = cp.bit(C["phot_proc"][:, cp.AF29], cp.OUTLIER) & fin
    satcorr = cp.bit(C["phot_proc"][:, cp.AF29], cp.SATURATION_CORRECTION) & fin
    multi = cp.bit(C["ccd_acq"][:, cp.AF29], cp.MULTI_GATE) & fin
    F, E, n = cp.transit_flux(C["af"], C["afe"])
    res = 1e3 * (C["af"] / F[:, None] - 1)[:, 1:]                       # each AF2–9 CCD against its transit's G [ppt]
    rel = 1e3 * _star_relative(sid, F)
    erel = _star_relative(sid, E / F) + 1
    share = sat.sum(1) / np.maximum(fin.sum(1), 1)
    qr = qk[:, 1:9] / q[:, None]
    odd = fin & ((qr > 1.2) | (qr < 0.83))                              # a CCD read with another gate than its transit
    nums = {}
    with ps.style():
        # ccs01: the gate from the CCDs
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
        ax = axes[0]
        c, med = cp.q_profile(sm, q, lo=10.0, hi=12.6)
        c1, med1 = cp.q_profile(sm, qk[:, 0], lo=10.0, hi=12.6)
        ax.plot(c, med, "o-", ms=3, color=ps.COLOURS[0], label="AF2--AF9")
        ax.plot(c1, med1, "s--", ms=3, mfc="white", color=ps.COLOURS[1], label="AF1")
        for st in steps:
            ax.axvline(st, color="0.6", lw=1, ls=":")
        ax.set(xlabel="Sky Mapper magnitude", ylabel=r"CCD error$/\sqrt{\mathrm{flux}}$ [$\sqrt{e^-\,s^{-1}}$]")
        ax.set_title("A gate shortens the integration", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1]
        s11 = steps[int(np.argmin(np.abs(np.asarray(steps) - 11.1)))]
        near = np.abs(sm - s11) < 0.2
        hb = np.linspace(0.4, 1.4, 41)
        ax.hist(q[near & gated], hb, color=ps.COLOURS[3], alpha=0.8, label="gated")
        ax.hist(q[near & ~gated], hb, color=ps.COLOURS[6], alpha=0.8, label="full integration")
        ax.set(xlabel=r"transit's error$/\sqrt{\mathrm{flux}}$", ylabel="transits")
        ax.set_title(rf"Sky Mapper {s11 - 0.2:.1f}--{s11 + 0.2:.1f}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ps.save(fig, "ccs01_gate_from_ccds.pdf", write)
        # ccs02: the flags and what they mark
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2))
        edges = np.arange(10.0, 12.61, 0.1)
        cen = 0.5 * (edges[1:] + edges[:-1])
        kb = np.digitize(sm, edges) - 1

        def by_sm(v):
            return np.array([np.mean(v[kb == i]) if np.sum(kb == i) > 50 else np.nan for i in range(cen.size)])
        ax = axes[0]
        for v, lab, col in ((sat.any(1), "saturation removed", ps.COLOURS[3]),
                            (multi.any(1), "more than one gate", ps.COLOURS[0]),
                            (outl.any(1), "rejected as outlier", ps.COLOURS[1]),
                            (satcorr.any(1), "saturation correction", "0.4")):
            ax.plot(cen, 100 * by_sm(v), "o-", ms=3, color=col, label=lab)
        for st in steps:
            ax.axvline(st, color="0.6", lw=1, ls=":")
        ax.set(xlabel="Sky Mapper magnitude", ylabel="transits with the flag on an AF CCD [\\%]", ylim=(0, 72))
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        ax = axes[1]
        for v, lab, col in ((sat, "saturation removed", ps.COLOURS[3]), (fin & ~sat & ~outl, "no flag", "0.4"),
                            (outl, "rejected as outlier", ps.COLOURS[1]), (odd, "another gate than its transit", ps.COLOURS[0])):
            y = np.array([np.median(res[(kb == i)[:, None] & v]) if np.sum((kb == i)[:, None] & v) > 30 else np.nan
                          for i in range(cen.size)])
            ax.plot(cen, y, "o-", ms=3, color=col, label=lab)
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set(xlabel="Sky Mapper magnitude", ylabel="CCD flux against the transit's $G$ [ppt]", ylim=(-18, 9))
        ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
        ps.save(fig, "ccs02_flags.pdf", write)
        # ccs03: the transit against its saturated share
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.2))
        sc = [0.5 * (a + b) for a, b in zip(CCS_SHARE_EDGES[:-1], CCS_SHARE_EDGES[1:], strict=True)]
        sc[0], sc[-1] = 0.0, 1.0
        for k, (lo, hi) in enumerate(CCS_SM_BINS):
            m = (sm >= lo) & (sm < hi) & (n >= 6)
            fl, er = [], []
            for a, b in zip(CCS_SHARE_EDGES[:-1], CCS_SHARE_EDGES[1:], strict=True):
                kk = m & (share >= a) & (share < b)
                fl.append(np.median(rel[kk]) if kk.sum() > 30 else np.nan)
                er.append(np.median(erel[kk]) if kk.sum() > 30 else np.nan)
            lab = f"{lo:g}--{hi:g}"
            axes[0].plot(sc, fl, "o-", ms=3, color=ps.COLOURS[k], label=lab)
            axes[1].plot(sc, er, "o-", ms=3, color=ps.COLOURS[k], label=lab)
        axes[0].axhline(0, color="k", lw=0.8, ls=":")
        axes[0].set(xlabel="share of the transit's CCDs saturated", ylabel="transit flux against the star's median [ppt]")
        axes[1].axhline(1, color="k", lw=0.8, ls=":")
        axes[1].set(xlabel="share of the transit's CCDs saturated", ylabel="transit error over the star's median")
        axes[0].legend(frameon=False, fontsize=7, title="Sky Mapper", title_fontsize=7)
        ps.save(fig, "ccs03_saturated_share.pdf", write)
        # ccs04: how long they last
        lag_edges = np.array([0.05, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 3000])
        lagc = np.sqrt(lag_edges[1:] * lag_edges[:-1])
        bright = (sm > 10.8) & (sm < 11.6)
        cs = _lag_correlation(sid[bright], t[bright], share[bright], lag_edges)
        g11 = which == int(np.argmin(np.abs(np.asarray(steps) - 11.1)))
        cg = _lag_correlation(sid[g11], t[g11], gated[g11].astype(float), lag_edges, min_sd=0.2)
        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.7, 3.2))
        ax.semilogx(lagc, cs, "o-", color=ps.COLOURS[3], label="saturated share, $G$ 10.8--11.6")
        ax.semilogx(lagc, cg, "s--", mfc="white", color=ps.COLOURS[0], label=f"gate setting, step {s11:.2f}")
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set(xlabel="time between transits [d]", ylabel="correlation between a star's transits")
        ax.legend(frameon=False, fontsize=8)
        ps.save(fig, "ccs04_how_long.pdf", write)
    # numbers
    nums["ccsBatches"] = str(C["batches"])
    nums["ccsStars"] = str(len(np.unique(sid)))
    nums["ccsTransits"] = f"{len(sid):,}".replace(",", "\\,")
    for i, st in enumerate(steps):
        nums[f"ccsStep{'ABCDEFGH'[i]}"] = f"{st:.2f}"
    nums["ccsSteps"] = str(len(steps))
    names = [f"{st:.2f}" for st in steps]                     # the book's list: the count changes with the sample
    nums["ccsStepList"] = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    on = np.nanmedian(q[(sm > s11 - 0.15) & (sm < s11)])
    off = np.nanmedian(q[(sm > s11) & (sm < s11 + 0.15)])
    nums["ccsStepRatio"] = f"{on / off:.2f}"
    nums["ccsTimeRatio"] = f"{(on / off) ** 2:.1f}"
    shs = [np.mean(sat.any(1)[(sm >= lo) & (sm < hi)]) for lo, hi in CCS_SM_BINS]
    nums["ccsSatShareLo"], nums["ccsSatShareHi"] = f"{100 * min(shs):.0f}", f"{100 * max(shs):.0f}"
    nums["ccsSatCcdBiasLo"] = f"{np.nanmin([np.median(res[(kb == i)[:, None] & sat]) for i in range(cen.size) if np.sum((kb == i)[:, None] & sat) > 30]):.1f}"
    nums["ccsSatCcdBiasHi"] = f"{np.nanmax([np.median(res[(kb == i)[:, None] & sat]) for i in range(cen.size) if np.sum((kb == i)[:, None] & sat) > 30]):.1f}"
    nums["ccsOutlierBias"] = f"{-np.median(res[outl]):.0f}"          # how far below, written with a minus sign
    nums["ccsOutlierShare"] = f"{100 * outl[fin].mean():.1f}"
    nums["ccsSatCorrShare"] = f"{100 * satcorr[fin].mean():.0f}"
    nums["ccsSatCorrTransits"] = str(int(satcorr.any(1).sum()))
    nums["ccsMultiGateHi"] = f"{100 * np.nanmax(by_sm(multi.any(1))):.1f}"
    nums["ccsOddShare"] = f"{100 * odd[fin].mean():.0f}"
    nums["ccsMultiGivenOdd"] = f"{100 * multi[odd].mean():.1f}"
    nums["ccsMultiGivenNormal"] = f"{100 * multi[fin & ~odd].mean():.1f}"
    nums["ccsOddBias"] = f"{np.median(res[odd]):.1f}"
    allsat = (share > 0.99) & (n >= 6) & (sm >= 10.8) & (sm < 12.0)
    nums["ccsAllSatFlux"] = f"{np.median(rel[allsat]):+.1f}"
    nums["ccsAllSatErr"] = f"{np.median(erel[allsat]):.1f}"
    nosat = (share < 0.01) & (n >= 6) & (sm >= 10.8) & (sm < 12.0)
    nums["ccsNoSatFlux"] = f"{np.median(rel[nosat]):+.1f}"
    nums["ccsNoSatErr"] = f"{np.median(erel[nosat]):.2f}"
    i13, i30 = int(np.searchsorted(lag_edges, 1)), len(lagc) - 1
    nums["ccsSatCorrDays"] = f"{cs[i13]:.2f}"
    nums["ccsSatCorrLong"] = f"{cs[i30]:+.2f}"
    nums["ccsGateCorrDays"] = f"{cg[i13]:.2f}"
    nums["ccsGateCorrLong"] = f"{cg[i30]:+.2f}"
    offs = []
    for s_ in np.unique(sid[g11]):
        m = (sid == s_) & g11 & np.isfinite(rel)
        if m.sum() >= 30 and 3 <= gated[m].sum() <= m.sum() - 3:
            offs.append(np.median(rel[m & gated]) - np.median(rel[m & ~gated]))
    nums["ccsGateOffset"] = f"{np.median(offs):+.1f}"
    nums.update(_ccs_example_figure(C, q, gated, cp.saturated(C["ccd_proc"]) & np.isfinite(C["af"]), write))
    nums["ccsGateMixed"] = str(len(offs))
    if write:
        support.replace_numbers("ccs", nums)
    return nums


def _signed_tenth(x: float) -> str:
    """x to 0.1 with its sign, and a plain 0.0 where it rounds to zero."""
    v = f"{x:+.1f}"
    return "0.0" if v in ("+0.0", "-0.0") else v


CSR_RELATION = support.DATA / "runs" / "ccd-sample-local" / "saturation_relation.json"   # the fitted b(G, r)
ROT_PERIODS = support.DATA / "runs" / "ccd-sample-local" / "periods.npz"   # the sample's stars' periods (rot)


def saturation_relation_figures(write: bool = True) -> dict:
    """Can the epoch table stand in for the CCDs (DR4 book, "The gate and the saturation correction, read from the
    CCDs"; Alexandre, 2026-12-09: "let's build that relation")? On the per-CCD sample (``ccd_sample_load``), with
    ``saturation_offset``: the mean flux offset by Sky Mapper magnitude and error ratio, b(G, r), the epoch table's
    stand-in, against the oracle by saturated share, b_s(G, s), which needs the CCDs. csr01: b against r; the saturated
    share against r; and the covariance between a star's transits at 0.3–3 d that each removes, with errors from
    resampling stars. csr02: the binned offsets against the two-parameter form b = A max(0, 1 − (r₀/r)²), one (A, r₀)
    for every magnitude (Alexandre, 2026-12-09: "Yes, adopt it"). Writes the relation, the form and the oracle to
    ``CSR_RELATION``. Numbers ``csr``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations import ccd_photometry as cp
    from gaia_asteroseismology.observations import saturation_offset as so
    C = ccd_sample_load()
    sid, sm = C["source_id"], C["sm_mag"]
    t = np.nanmedian(np.where(np.isfinite(C["t"]), C["t"], np.nan), 1)
    fin = np.isfinite(C["af"])
    sat = cp.saturated(C["ccd_proc"]) & fin
    share = sat[:, 1:].sum(1) / np.maximum(fin[:, 1:].sum(1), 1)
    F, E, n = cp.transit_flux(C["af"], C["afe"])
    rel, ratio, err = so.star_relative(sid, F, E, np.isfinite(F) & np.isfinite(E) & (n >= 6))
    ok = so.usable(rel, ratio, sm)
    relation = so.fit(sm, ratio, rel, ok)
    oracle = so.fit(sm, share, rel, ok, x_edges=so.S_EDGES)
    share_by_r = so.fit(sm, ratio, share, ok)
    b, bs = so.apply(relation, sm, ratio), so.apply(oracle, sm, share)
    form = so.fit_form(ratio, rel, err, ok)
    bf = np.where(ok, so.apply_form(form, ratio), 0.0)
    wf = np.where(ok, 1 / (np.nan_to_num(err) ** 2 + so.FORM_FLOOR), 0.0)
    table_drop = float(np.sum(wf * np.nan_to_num(rel) ** 2) - np.sum(wf * np.nan_to_num(rel - b) ** 2))
    if write:
        CSR_RELATION.parent.mkdir(parents=True, exist_ok=True)
        CSR_RELATION.write_text(json.dumps({"relation": relation, "form": form, "oracle": oracle,
                                            "batches": int(C["batches"])}, indent=1))
    ge, re_ = np.asarray(so.G_EDGES), np.asarray(so.R_EDGES)
    rc = 0.5 * (re_[1:] + re_[:-1])
    res = []
    for a in range(len(ge) - 1):
        m = ok & (sm >= ge[a]) & (sm < ge[a + 1])
        cov = so.lag_covariance(sid, t, [rel, rel - b, rel - bs, rel - bf], err, m, (0.3, 3.0))
        c, bt = so.estimate(cov), so.bootstrap(cov)
        res.append({"raw": c[0], "raw_e": bt[:, 0].std(), "ratio": c[0] - c[1], "ratio_e": (bt[:, 0] - bt[:, 1]).std(),
                    "oracle": c[0] - c[2], "oracle_e": (bt[:, 0] - bt[:, 2]).std(),
                    "form": c[0] - c[3], "form_e": (bt[:, 0] - bt[:, 3]).std(), "stars": len(cov["weights"])})
    labels = [f"{ge[a]:g}--{ge[a + 1]:g}" for a in range(len(ge) - 1)]
    with ps.style():
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.1))
        for a, lab in enumerate(labels):
            nn = np.asarray(relation["n"][a]) >= so.MIN_CELL
            axes[0].plot(rc[nn], np.asarray(relation["offset"][a])[nn], "o-", ms=4, color=ps.COLOURS[a], label=lab)
            axes[1].plot(rc[nn], np.asarray(share_by_r["offset"][a])[nn], "o-", ms=4, color=ps.COLOURS[a], label=lab)
        axes[0].axhline(0, color="k", lw=0.8, ls=":")
        axes[0].set(xlabel="error ratio", ylabel="mean transit flux [ppt]")
        axes[0].legend(frameon=False, fontsize=7, title="Sky Mapper", title_fontsize=7)
        axes[1].set(xlabel="error ratio", ylabel="share of CCDs saturated", ylim=(0, 1))
        x = np.arange(len(labels))
        axes[2].errorbar(x - 0.12, [r_["ratio"] for r_ in res], [r_["ratio_e"] for r_ in res], fmt="o", ms=5,
                         color=ps.COLOURS[0], capsize=2, label="from the error (epoch table)")
        axes[2].errorbar(x + 0.12, [r_["oracle"] for r_ in res], [r_["oracle_e"] for r_ in res], fmt="s", ms=5,
                         color=ps.COLOURS[3], capsize=2, label="from the CCDs' flags")
        axes[2].axhline(0, color="k", lw=0.8, ls=":")
        axes[2].set_xticks(x, labels, fontsize=8)
        axes[2].set(xlabel="Sky Mapper magnitude", ylabel=r"day-scale covariance removed [ppt$^2$]")
        axes[2].legend(frameon=False, fontsize=7, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "csr01_error_stands_in.pdf", write)
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 2.9), sharey=True)
        edges = np.array([0.6, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0])
        xs = np.linspace(0.6, 6.0, 300)
        for a, ax in enumerate(axes):
            m = ok & (sm >= ge[a]) & (sm < ge[a + 1])
            k = np.digitize(ratio, edges) - 1
            cen, mu, er = [], [], []
            for j in range(len(edges) - 1):
                s_ = m & (k == j)
                if s_.sum() < so.MIN_CELL:
                    continue
                v = np.sum(wf[s_] * rel[s_]) / wf[s_].sum()
                cen.append(np.sqrt(edges[j] * edges[j + 1])), mu.append(v)
                er.append(np.sqrt(np.sum(wf[s_] * (rel[s_] - v) ** 2) / wf[s_].sum() / s_.sum()))
            ax.errorbar(cen, mu, er, fmt="o", ms=4, color="k", capsize=0, label="transits")
            ax.plot(xs, so.apply_form(form, xs), color=ps.COLOURS[1], lw=2, label="two-parameter form")
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 3, 5], ["1", "2", "3", "5"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_title(f"Sky Mapper {labels[a]}", fontsize=10)
            ax.set_xlabel("error ratio")
        axes[0].set_ylabel("mean transit flux [ppt]")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "csr02_simple_form.pdf", write)
    nums = {"csrBatches": str(C["batches"]), "csrStars": str(len(np.unique(sid[ok]))),
            "csrTransits": f"{int(ok.sum()):,}".replace(",", "\\,")}
    for a, w in enumerate("ABC"):
        r_ = res[a]
        nums[f"csr{w}G"] = labels[a]
        nums[f"csr{w}Stars"] = str(r_["stars"])
        for k in ("raw", "ratio", "oracle", "form"):
            nums[f"csr{w}{k.capitalize()}"] = f"{r_[k]:.2f}"
            nums[f"csr{w}{k.capitalize()}Err"] = f"{r_[k + '_e']:.2f}"
        nums[f"csr{w}OracleShare"] = f"{100 * r_['oracle'] / r_['raw']:.0f}" if r_["raw"] > 0 else "--"
        hi = np.asarray(relation["offset"][a])[(rc > 2) & (rc < 4)]
        nums[f"csr{w}OffsetHigh"] = f"{np.max(hi):+.1f}"
        nums[f"csr{w}ShareHigh"] = f"{np.max(np.asarray(share_by_r['offset'][a])[(rc > 2) & (rc < 4)]):.2f}"
    for a, w in enumerate("ABC"):                     # the relation's table: offset [ppt], share and transits per cell
        for j, rw in enumerate("ABCDEFGHI"):
            nn = relation["n"][a][j]
            nums[f"csr{w}Cell{rw}"] = _signed_tenth(relation["offset"][a][j]) if nn >= so.MIN_CELL else "--"
            nums[f"csr{w}Share{rw}"] = f"{share_by_r['offset'][a][j]:.2f}" if nn >= so.MIN_CELL else "--"
            nums[f"csr{w}N{rw}"] = str(nn)
    for j, rw in enumerate("ABCDEFGHI"):
        nums[f"csrEdge{rw}"] = f"{so.R_EDGES[j]:g}--{so.R_EDGES[j + 1]:g}"
    for a, w in enumerate("ABC"):                     # the oracle's table, by saturated share
        for j, sw in enumerate("ABCDEFG"):
            nums[f"csr{w}Oracle{sw}"] = _signed_tenth(oracle["offset"][a][j]) if oracle["n"][a][j] >= so.MIN_CELL else "--"
    nums["csrFormAmp"] = f"{form['amplitude']:.1f}"
    nums["csrFormThreshold"] = f"{form['threshold']:.2f}"
    nums["csrFormFloor"] = f"{so.FORM_FLOOR:g}"
    nums["csrFormChi"] = f"{form['chi2_drop']:,.0f}".replace(",", "\\,")
    nums["csrTableChi"] = f"{table_drop:,.0f}".replace(",", "\\,")
    nums["csrTableCells"] = str(int(np.sum(np.asarray(relation["n"]) >= so.MIN_CELL)))
    nums["csrMinCell"] = str(so.MIN_CELL)
    nums["csrMaxRel"] = f"{so.MAX_REL:g}"
    nums["csrRecovered"] = f"{100 * res[1]['ratio'] / res[1]['oracle']:.0f}"
    nums["csrLeftOut"] = f"{100 * np.mean(np.isfinite(ratio) & (ratio >= so.R_EDGES[-1])):.0f}"
    if write:
        support.replace_numbers("csr", nums)
    return nums


def _day_scale_parts(C) -> list[dict]:
    """By Sky Mapper range (``saturation_offset.G_EDGES``): the covariance between a star's transits 0.3–3 d apart,
    raw and after each correction (the adopted form from the error ratio; the oracle from the CCDs' flags), with
    errors from resampling stars. The same estimator as ``saturation_relation_figures``."""
    from gaia_asteroseismology.observations import ccd_photometry as cp
    from gaia_asteroseismology.observations import saturation_offset as so
    sid, sm = C["source_id"], C["sm_mag"]
    t = np.nanmedian(np.where(np.isfinite(C["t"]), C["t"], np.nan), 1)
    fin = np.isfinite(C["af"])
    share = (cp.saturated(C["ccd_proc"]) & fin)[:, 1:].sum(1) / np.maximum(fin[:, 1:].sum(1), 1)
    F, E, n = cp.transit_flux(C["af"], C["afe"])
    rel, ratio, err = so.star_relative(sid, F, E, np.isfinite(F) & np.isfinite(E) & (n >= 6))
    ok = so.usable(rel, ratio, sm)
    oracle = so.fit(sm, share, rel, ok, x_edges=so.S_EDGES)
    bs = so.apply(oracle, sm, share)
    bf = np.where(ok, so.apply_form(so.fit_form(ratio, rel, err, ok), ratio), 0.0)
    ge, out = np.asarray(so.G_EDGES), []
    for a in range(len(ge) - 1):
        m = ok & (sm >= ge[a]) & (sm < ge[a + 1])
        cov = so.lag_covariance(sid, t, [rel, rel - bf, rel - bs], err, m, (0.3, 3.0))
        c, bt = so.estimate(cov), so.bootstrap(cov)
        out.append({"label": f"{ge[a]:g}--{ge[a + 1]:g}", "raw": c[0], "raw_e": bt[:, 0].std(),
                    "form": c[1], "form_e": bt[:, 1].std(), "oracle": c[2], "oracle_e": bt[:, 2].std()})
    return out


def saturation_share_figure(write: bool = True) -> dict:
    """How much of the day-scale covariance saturation explains (DR4 book, "Correcting saturation from the epoch
    table"; Alexandre, 2026-12-11: "I want to see plots about this", after the second batch). csr03, left: by Sky Mapper
    range, the covariance between a star's transits 0.3–3 d apart before any correction and what is left after the
    CCD flags' correction (the oracle) and after the adopted form from the error ratio; right: the same, the two batches
    apart (a check that they agree). Numbers ``satx``."""
    import matplotlib.pyplot as plt
    files = sorted((support.ROOT / CCD_SAMPLE / "ccd").glob("batch_*.zip"))
    every = _day_scale_parts(ccd_sample_load())
    each = [_day_scale_parts(ccd_sample_load(int(f.stem.split("_")[1]))) for f in files]
    kinds = (("raw", "no correction", "k", "o"), ("oracle", "after the CCD flags", ps.COLOURS[3], "s"),
             ("form", "after the error-ratio form", ps.COLOURS[0], "D"))
    x = np.arange(len(every))
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4), sharey=True)
        for i, (k, lab, col, mk) in enumerate(kinds):
            axes[0].errorbar(x + (i - 1) * 0.18, [r[k] for r in every], [r[k + "_e"] for r in every], fmt=mk, ms=6,
                             color=col, capsize=2, label=lab)
            for b, part in enumerate(each):
                axes[1].errorbar(x + (i - 1) * 0.18 + (b - 0.5) * 0.07, [r[k] for r in part],
                                 [r[k + "_e"] for r in part], fmt=mk, ms=5, color=col, capsize=1.5,
                                 mfc=col if b == 0 else "white")
        for ax, title in zip(axes, (f"{len(files)} batches together", "each batch (filled: first; open: second)")):
            ax.axhline(0, color="k", lw=0.8, ls=":")
            ax.set_xticks(x, [r["label"] for r in every])
            ax.set(xlabel="Sky Mapper magnitude", title=title)
        axes[0].set_ylabel(r"covariance of transits 0.3--3\,d apart [ppt$^2$]")
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        ps.save(fig, "csr03_what_saturation_explains.pdf", write)
    nums = {}
    for a, r in zip("ABC", every):
        nums[f"satx{a}Left"] = f"{r['oracle']:.2f}"
        nums[f"satx{a}LeftErr"] = f"{r['oracle_e']:.2f}"
        nums[f"satx{a}LeftShare"] = f"{100 * r['oracle'] / r['raw']:.0f}" if r["raw"] > 0 else "--"
    if write:
        support.replace_numbers("satx", nums)
    return {"together": every, "each": each, **nums}


ROT_LAGS = np.array([0.02, 0.3, 1, 3, 10, 30, 100, 300, 1000])     # d: the lag bins of rot01
ROT_FAP = 1e-3                                                     # a star is periodic below this false-alarm chance
ROT_FREQ = np.linspace(1 / 100, 2, 40000)                          # d⁻¹: periods 0.5–100 d
ROT_PRECESSION = 63.0                                              # d: the spin axis's precession (the scanning law)


def _rot_pairs(sid, t, x, mask, edges, same: bool = True, cap: int = 200, seed: int = 0):
    """Products x_i x_j of two transits by lag bin: of one star (per star: sums and counts, for resampling stars), or of
    two different stars (pooled; at most ``cap`` partners a transit, drawn at random)."""
    rng = np.random.default_rng(seed)
    nb = len(edges) - 1
    if same:
        stars = np.unique(sid[mask])
        S, N = np.zeros((stars.size, nb)), np.zeros((stars.size, nb))
        for a, s_ in enumerate(stars):
            k = np.flatnonzero(mask & (sid == s_))
            i, j = np.triu_indices(k.size, 1)
            lag, pr = np.abs(t[k[j]] - t[k[i]]), x[k[i]] * x[k[j]]
            good = np.isfinite(pr)
            b = np.searchsorted(edges, lag[good], "right") - 1
            inb = (b >= 0) & (b < nb)
            np.add.at(S[a], b[inb], pr[good][inb])
            np.add.at(N[a], b[inb], 1)
        return S, N
    k = np.flatnonzero(mask)
    k = k[np.argsort(t[k])]
    tt, xx, ss = t[k], x[k], sid[k]
    S, N = np.zeros(nb), np.zeros(nb)
    for b in range(nb):
        a0, a1 = np.searchsorted(tt, tt + edges[b], "left"), np.searchsorted(tt, tt + edges[b + 1], "left")
        for q in range(tt.size):
            j = np.arange(max(a0[q], q + 1), a1[q])
            j = j[ss[j] != ss[q]]
            if j.size > cap:
                j = rng.choice(j, cap, replace=False)
            pr = xx[q] * xx[j]
            pr = pr[np.isfinite(pr)]
            S[b] += pr.sum()
            N[b] += pr.size
    return S, N


def _rot_mean(S, N, n_boot: int = 200, seed: int = 1):
    """The pooled mean product by lag bin and its error from resampling stars (rows of S, N)."""
    m = S.sum(0) / np.maximum(N.sum(0), 1)
    rng = np.random.default_rng(seed)
    bt = np.array([(lambda r: S[r].sum(0) / np.maximum(N[r].sum(0), 1))(rng.integers(0, S.shape[0], S.shape[0]))
                   for _ in range(n_boot)])
    return m, bt.std(0)


def _rot_sine(t, y, e, f):
    """Weighted least squares of y = c + a cos 2πft + b sin 2πft: the amplitude, the phase and the amplitude's error."""
    X = np.column_stack([np.ones_like(t), np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)])
    W = 1 / e ** 2
    A = X.T @ (X * W[:, None])
    beta = np.linalg.solve(A, X.T @ (W * y))
    cov = np.linalg.inv(A)
    amp = float(np.hypot(beta[1], beta[2]))
    amp_e = float(np.sqrt((beta[1] ** 2 * cov[1, 1] + beta[2] ** 2 * cov[2, 2]) / max(amp ** 2, 1e-30)))
    return amp, float(np.arctan2(beta[2], beta[1])), amp_e


def rotation_vs_instrument_figures(write: bool = True) -> dict:
    """What the quiet stars' day-scale covariance is: stars that vary, or the instrument (DR4 book, "Rotating stars
    in the quiet sample"; Alexandre, 2026-12-11: "what can this be", then "add a section in the book about this, I
    want to see the tests you made to tell the rotating stars from the instrument"). On the per-CCD sample's quiet stars
    (``ccd_sample_load``; the giants apart, 2026-12-11), each transit's flux over its star's median (``saturation_offset.star_relative``), in ppt:
    rot01, the mean product of two transits by lag, of one star and of two different stars (a shared, instrumental
    signal would correlate different stars observed at the same time), and of the whole transit against the CCDs'
    departures from their transit's mean (one CCD's calibration would show in the second); rot02, how the day-scale
    covariance is shared among stars (a property of a few stars, or of every star), and its level in the periodic
    stars, the others, and the sample's giants (not quiet stars: their own variability, for contrast); rot03, three
    periodic stars folded on their period, the two fields of view apart; rot04, two tests of the periods that do not
    select on the covariance: the fit in each field of view alone (a star's own light is the same in both) and the
    sampling's own periodogram at the period found (an alias of the scanning law would sit on its peaks), with the
    periods against the precession's 63 d and its fractions; rot05, the day-scale covariance by Sky Mapper range with
    every star, without the periodic stars, and without them after the CCD flags' saturation correction. Writes the
    stars' periods to ``ROT_PERIODS``. Numbers ``rot``."""
    import matplotlib.pyplot as plt
    from astropy.timeseries import LombScargle

    from gaia_asteroseismology.observations import ccd_photometry as cp
    from gaia_asteroseismology.observations import saturation_offset as so
    C = ccd_sample_load()
    sid, sm, tid = C["source_id"], C["sm_mag"], C["transit_id"]
    fov = 1 + ((tid >> 15) & 3)
    t = np.nanmedian(np.where(np.isfinite(C["t"]), C["t"], np.nan), 1)
    F, E, n = cp.transit_flux(C["af"], C["afe"])
    rel, ratio, err = so.star_relative(sid, F, E, np.isfinite(F) & np.isfinite(E) & (n >= 6))
    ok = so.usable(rel, ratio, sm) & np.isfinite(t)
    x = np.where(ok & (np.abs(rel) < so.MAX_REL), rel, np.nan)
    mid = ok & (sm >= 11) & (sm < 12)
    lagc = np.sqrt(ROT_LAGS[1:] * ROT_LAGS[:-1])
    # rot01: same star against two stars; the whole transit against one CCD's departure
    Ss, Ns = _rot_pairs(sid, t, x, mid, ROT_LAGS)
    same, same_e = _rot_mean(Ss, Ns)
    So, No = _rot_pairs(sid, t, x, mid, ROT_LAGS, same=False)
    other = So / np.maximum(No, 1)
    af = C["af"][:, 1:]
    ccd = np.full(af.shape, np.nan)
    for s_ in np.unique(sid[mid]):
        k = np.flatnonzero(mid & (sid == s_))
        ccd[k] = 1e3 * (af[k] / np.nanmedian(af[k], 0) - 1)
    dev = ccd - np.nanmean(ccd, 1, keepdims=True)
    dev = np.where(np.abs(dev) < so.MAX_REL, dev, np.nan)
    Sd, Nd = np.zeros_like(Ss), np.zeros_like(Ns)
    for c in range(dev.shape[1]):                                # each CCD's departure, its products by lag
        a_, b_ = _rot_pairs(sid, t, dev[:, c], mid, ROT_LAGS)
        Sd, Nd = Sd + a_, Nd + b_
    ccd_dev, ccd_dev_e = _rot_mean(Sd, Nd)
    # periods, and the per-star day-scale product
    L = np.load(support.DATA / "runs" / "dr4-quiet-labels-v0" / "cut" / "labels.npz")
    labelled = np.isin(sid, L["source_id"])
    rows = []
    for s_ in np.unique(sid[ok]):
        k = ok & (sid == s_)
        if k.sum() < 30:
            continue
        ls = LombScargle(t[k], rel[k], err[k])
        pw = ls.power(ROT_FREQ, method="fast")
        i = int(np.argmax(pw))
        fap = float(ls.false_alarm_probability(pw[i], minimum_frequency=ROT_FREQ[0], maximum_frequency=ROT_FREQ[-1]))
        win = LombScargle(t[k], np.ones(k.sum()), fit_mean=False, center_data=False).power(ROT_FREQ, method="fast")
        win_rank = float(np.mean(win < win[i]))                  # the sampling's own power at the period, as a rank
        a1 = a2 = p1 = p2 = e1 = e2 = np.nan
        for fv in (1, 2):
            kk = k & (fov == fv)
            if kk.sum() >= 12:
                amp, ph, ae = _rot_sine(t[kk], rel[kk], err[kk], ROT_FREQ[i])
                if fv == 1:
                    a1, p1, e1 = amp, ph, ae
                else:
                    a2, p2, e2 = amp, ph, ae
        a_, b_ = _rot_pairs(sid, t, x, ok & (sid == s_), np.array([0.3, 3.0]))
        day = float(a_[0, 0] / b_[0, 0]) if b_[0, 0] >= 10 else np.nan
        rows.append((s_, float(np.nanmedian(sm[k])), int(k.sum()), 1 / ROT_FREQ[i], fap, win_rank, a1, a2, p1, p2, e1,
                     e2, day, bool(labelled[k][0]), float(np.nanstd(x[k]))))
    R = {name: np.array([r[c] for r in rows]) for c, name in enumerate(
        ("source_id", "g", "n", "period", "fap", "win_rank", "amp1", "amp2", "phase1", "phase2", "amp1_e", "amp2_e",
         "day", "labelled", "rms"))}
    periodic = R["fap"] < ROT_FAP
    if write:
        ROT_PERIODS.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ROT_PERIODS, **R)
    # rot05: by Sky Mapper range, every star, the periodic stars out, and then the saturation correction
    fin = np.isfinite(C["af"])
    share = (cp.saturated(C["ccd_proc"]) & fin)[:, 1:].sum(1) / np.maximum(fin[:, 1:].sum(1), 1)
    oracle = so.fit(sm, share, rel, ok, x_edges=so.S_EDGES)
    bs = so.apply(oracle, sm, share)
    quiet_star = ~np.isin(sid, R["source_id"][periodic]) & np.isin(sid, R["source_id"])
    ge = np.asarray(so.G_EDGES)
    left = []
    for a in range(len(ge) - 1):
        g = ok & (sm >= ge[a]) & (sm < ge[a + 1]) & np.isin(sid, R["source_id"])
        out = {"label": f"{ge[a]:g}--{ge[a + 1]:g}"}
        for name, mm, y in (("all", g, rel), ("quiet", g & quiet_star, rel), ("quiet_sat", g & quiet_star, rel - bs)):
            cov = so.lag_covariance(sid, t, [y], err, mm, (0.3, 3.0))
            c, bt = so.estimate(cov), so.bootstrap(cov)
            out[name], out[name + "_e"] = float(c[0]), float(bt[:, 0].std())
        stars_g = np.isin(R["source_id"], np.unique(sid[g]))
        out["periodic_share"] = float(np.mean(periodic[stars_g]))
        left.append(out)
    # figures
    gold = ps.COLOURS
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4), sharey=True)
        axes[0].errorbar(lagc, same, same_e, fmt="o-", ms=5, color="k", capsize=2, label="two transits of one star")
        axes[0].plot(lagc, other, "s--", ms=5, color=gold[3], label="transits of two stars")
        axes[1].errorbar(lagc, same, same_e, fmt="o-", ms=5, color="k", capsize=2, label="the whole transit")
        axes[1].errorbar(lagc, ccd_dev, ccd_dev_e, fmt="D--", ms=5, color=gold[0], capsize=2,
                         label="one CCD against its transit")
        for ax, title in zip(axes, ("one star, or shared?", "the transit, or one CCD?")):
            ax.set_xscale("log")
            ax.axhline(0, color="k", lw=0.8, ls=":")
            ax.set(xlabel="time between transits [d]", title=title)
            ax.legend(frameon=False, fontsize=9)
        axes[0].set_ylabel(r"mean product [ppt$^2$]")
        ps.save(fig, "rot01_who_carries_it.pdf", write)

        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
        d = R["day"][np.isfinite(R["day"])]
        d = np.sort(np.clip(d, 0, None))[::-1]
        axes[0].plot(100 * np.arange(1, d.size + 1) / d.size, 100 * np.cumsum(d) / d.sum(), color="k", lw=2)
        axes[0].plot([0, 100], [0, 100], color="k", lw=0.8, ls=":")
        axes[0].set(xlabel="stars, largest first [\\%]", ylabel="share of the day-scale covariance [\\%]",
                    xlim=(0, 100), ylim=(0, 100), title="a few stars carry it")
        vals, errs, counts = [], [], []
        for gm in (periodic, ~periodic):                         # rot05's estimator, every Sky Mapper range together
            cov = so.lag_covariance(sid, t, [rel], err, ok & np.isin(sid, R["source_id"][gm]), (0.3, 3.0))
            vals.append(float(so.estimate(cov)[0]))
            errs.append(float(so.bootstrap(cov)[:, 0].std()))
            counts.append(int(gm.sum()))
        G_ = ccd_sample_load(group="giants")                     # the sample's giants, for contrast (not quiet stars)
        gt = np.nanmedian(np.where(np.isfinite(G_["t"]), G_["t"], np.nan), 1)
        gF, gE, gn = cp.transit_flux(G_["af"], G_["afe"])
        grel, gratio, gerr = so.star_relative(G_["source_id"], gF, gE, np.isfinite(gF) & np.isfinite(gE) & (gn >= 6))
        gok = so.usable(grel, gratio, G_["sm_mag"]) & np.isfinite(gt)
        cov = so.lag_covariance(G_["source_id"], gt, [grel], gerr, gok, (0.3, 3.0))
        vals.append(float(so.estimate(cov)[0]))
        errs.append(float(so.bootstrap(cov)[:, 0].std()))
        counts.append(len(cov["weights"]))
        group_cov = dict(zip(("periodic", "quiet", "giants"), zip(vals, errs)))
        axes[1].bar(range(3), vals, yerr=errs, color=[gold[3], gold[0], gold[5]], capsize=3)
        for i_, c_ in enumerate(counts):
            axes[1].text(i_, 0.02 * max(vals), f"{c_}", ha="center", va="bottom", color="white", fontsize=10)
        axes[1].set_xticks(range(3), ["periodic", "not\nperiodic", "giants"], fontsize=10)
        axes[1].set(ylabel=r"day-scale covariance [ppt$^2$]", title="quiet stars, and the giants")
        ps.save(fig, "rot02_few_stars.pdf", write)

        best = np.argsort(np.where(periodic, R["fap"], np.inf))[:3]
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.0), sharey=False)
        for ax, b in zip(axes, best):
            k = ok & (sid == R["source_id"][b])
            ph = (t[k] / R["period"][b]) % 1
            for fv, mk, col in ((1, "o", gold[0]), (2, "s", gold[3])):
                kk = fov[k] == fv
                ax.plot(np.r_[ph[kk], ph[kk] + 1], np.r_[rel[k][kk], rel[k][kk]], mk, ms=3, color=col,
                        mfc=col if fv == 1 else "white", label=f"field of view {fv}")
            ax.set(xlabel="phase", title=f"$G$ {R['g'][b]:.1f}, period {R['period'][b]:.1f} d")
        axes[0].set_ylabel("flux against the star's median [ppt]")
        axes[0].legend(frameon=False, fontsize=8)
        ps.save(fig, "rot03_rotators.pdf", write)

        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
        fp = periodic & np.isfinite(R["amp1"]) & np.isfinite(R["amp2"])
        axes[0].errorbar(R["amp1"][fp], R["amp2"][fp], R["amp2_e"][fp], R["amp1_e"][fp], fmt="o", ms=3,
                         color="k", alpha=0.6, elinewidth=0.6)
        hi = np.nanpercentile(np.r_[R["amp1"][fp], R["amp2"][fp]], 99)
        axes[0].plot([0, hi], [0, hi], color=gold[3], lw=1)
        axes[0].set(xlabel="amplitude in field of view 1 [ppt]", ylabel="amplitude in field of view 2 [ppt]",
                    title="the same light in both telescopes")
        bins = np.geomspace(0.5, 100, 30)
        axes[1].hist(R["period"][periodic], bins, color="k", histtype="step", lw=2)
        for q in range(1, 13):
            axes[1].axvline(ROT_PRECESSION / q, color=gold[3], lw=0.8, ls=":")
        axes[1].set(xscale="log", xlabel="period [d]", ylabel="periodic stars", title="periods (dotted: 63 d / 1 to 12)")
        ps.save(fig, "rot04_fields_and_sampling.pdf", write)

        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.62, 3.4))
        xx = np.arange(len(left))
        for i_, (key, lab, col, mk) in enumerate((("all", "every star", "k", "o"),
                                                   ("quiet", "periodic stars out", gold[0], "s"),
                                                   ("quiet_sat", "and saturation corrected", gold[3], "D"))):
            ax.errorbar(xx + (i_ - 1) * 0.18, [r[key] for r in left], [r[key + "_e"] for r in left], fmt=mk, ms=6,
                        color=col, capsize=2, label=lab)
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.set_xticks(xx, [r["label"] for r in left])
        ax.set(xlabel="Sky Mapper magnitude", ylabel=r"covariance 0.3--3\,d apart [ppt$^2$]",
               ylim=(0, 1.5 * max(r["all"] + r["all_e"] for r in left)))
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ps.save(fig, "rot05_what_is_left.pdf", write)
    # numbers
    day_bin = int(np.searchsorted(ROT_LAGS, 1.0, "right") - 1)          # the 1–3 d bin
    long_bin = int(np.searchsorted(ROT_LAGS, 100.0, "right") - 1)       # the 100–300 d bin
    fpr = periodic & np.isfinite(R["amp1"]) & np.isfinite(R["amp2"])
    pull = (R["amp2"] - R["amp1"])[fpr] / np.hypot(R["amp1_e"], R["amp2_e"])[fpr]
    dphi = np.abs(np.angle(np.exp(1j * (R["phase2"] - R["phase1"])[fpr])))
    near = np.zeros(R["period"].size, bool)
    for q in range(1, 13):
        near |= np.abs(np.log(R["period"] * q / ROT_PRECESSION)) < 0.03
    dd = np.sort(np.clip(R["day"][np.isfinite(R["day"])], 0, None))[::-1]
    nums = {"rotStars": str(len(R["source_id"])), "rotPeriodic": str(int(periodic.sum())),
            "rotPeriodicShare": f"{100 * periodic.mean():.0f}", "rotFap": support.sci(ROT_FAP, 0),
            "rotSameDay": f"{same[day_bin]:.1f}", "rotSameDayErr": f"{same_e[day_bin]:.1f}",
            "rotOtherDay": f"{other[day_bin]:.2f}", "rotSameLong": f"{same[long_bin]:.2f}",
            "rotCcdDay": f"{ccd_dev[day_bin]:.2f}", "rotCcdDayErr": f"{ccd_dev_e[day_bin]:.2f}",
            "rotTopTen": f"{100 * dd[:dd.size // 10].sum() / dd.sum():.0f}",
            **{f"rot{k.capitalize()}Day": f"{v[0]:.2f}" for k, v in group_cov.items()},
            **{f"rot{k.capitalize()}DayErr": f"{v[1]:.2f}" for k, v in group_cov.items()},
            "rotGiantStars": str(counts[2]),
            "rotFovPullSd": f"{np.std(pull):.2f}", "rotFovPullMed": f"{np.median(pull):+.2f}",
            "rotFovPhase": f"{np.degrees(np.median(dphi)):.0f}", "rotFovStars": str(int(fpr.sum())),
            "rotWindowHigh": f"{100 * np.mean(R['win_rank'][periodic] > 0.99):.0f}",
            "rotNearPrecession": f"{100 * np.mean(near[periodic]):.0f}",
            "rotNearPrecessionAll": f"{100 * np.mean(near[~periodic]):.0f}",
            "rotPeriodMedian": f"{np.median(R['period'][periodic]):.0f}"}
    for a, r in zip("ABC", left):
        nums[f"rot{a}G"] = r["label"]
        for key in ("all", "quiet", "quiet_sat"):
            nm = {"all": "All", "quiet": "Quiet", "quiet_sat": "QuietSat"}[key]
            nums[f"rot{a}{nm}"] = f"{r[key]:.2f}"
            nums[f"rot{a}{nm}Err"] = f"{r[key + '_e']:.2f}"
        nums[f"rot{a}Share"] = f"{100 * r['periodic_share']:.0f}"
    if write:
        support.replace_numbers("rot", nums)
    return nums


EEP_G = (("bright", 10.0, 11.6), ("mid", 11.6, 12.5), ("faint", 12.5, 13.5))     # the drift test's G groups
EEP_SAMPLE = support.DATA / "runs" / "early-epochs-local" / "sample.npz"         # 4 000 quiet stars per G bin (laptop)
EEP_PERIODS = ("before 2014-09", "2014-09 to 2015-06", "2015-06 to 2016-08", "after 2016-08")


def early_epochs_sample(n_per_bin: int = 4000, seed: int = 7) -> dict:
    """A seeded sample of the campaign's quiet stars (``dr4-campaign-v0/quiet/epochs.npz``), ``n_per_bin`` in each of
    five G bins from 10 to 13.5, cached at ``EEP_SAMPLE`` (the full file is 2.8 GB)."""
    if EEP_SAMPLE.exists():
        return dict(np.load(EEP_SAMPLE))
    d = np.load(support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz")
    G, rng = d["G"], np.random.default_rng(seed)
    bins = ((10.0, 10.8), (10.8, 11.6), (11.6, 12.5), (12.5, 13.0), (13.0, 13.5))
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero((G >= a) & (G < b)), n_per_bin, replace=False)
                                  for a, b in bins]))
    out = {k: d[k][idx] for k in ("source_id", "G", "bp_rp", "y", "sigma", "mask", "t")}
    EEP_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EEP_SAMPLE, **out)
    return out


def early_epochs_figures(write: bool = True) -> dict:
    """Does the drift live in the early epochs (DR4 book, "The drift lives in the early epochs"; Alexandre, 2026-12-09:
    "I feel like we read too fast that the drift origin is not in those epochs before the decontamination events")?
    On a sample of quiet stars (``early_epochs_sample``), with ``epoch_excess``: eep01, each epoch's excess about its
    star's level after 2016-08-22, by time. eep02: pairs at matched lags (300–1000 d) by the period of their earlier
    epoch, the later one after 2016-08-22. eep03: the pair excess against lag with every epoch and as the early periods
    are dropped. Numbers ``eep``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations import epoch_excess as ee
    d = early_epochs_sample()
    G, T, Y, S, M = d["G"], d["t"], d["y"], d["sigma"], d["mask"].astype(bool)
    tb = np.arange(1666.0, 3700.0, 60.0)
    lag_edges = np.array([3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1500.0, 2100.0])
    lagc = np.sqrt(lag_edges[1:] * lag_edges[:-1])
    MID, LONG, NEXT = 4, 6, 5                      # 300–1000 d, 1500–2100 d, 1000–1500 d
    prof, pairs = {}, {}
    for name, lo, hi in EEP_G:
        k = (G >= lo) & (G < hi)
        prof[name] = ee.epoch_profile(T[k], Y[k], S[k], M[k], tb)
        pairs[name] = ee.pair_classes(T[k], Y[k], S[k], M[k], lag_edges)

    def cls(pc, i, j, lb):
        return pc["sum"][i, j, lb] / pc["n"][i, j, lb]

    def kept(pc, k0):                              # every lag bin, pairs whose two epochs are in period k0 or later
        with np.errstate(invalid="ignore"):
            return pc["sum"][k0:, k0:].sum((0, 1)) / pc["n"][k0:, k0:].sum((0, 1))
    sel = (("every epoch", 0, "-", "o"), ("from 2014-09", 1, "--", "s"), ("from 2015-06", 2, "-.", "^"),
           ("from 2016-08", 3, ":", "D"))
    labels = {"bright": "$G$ 10--11.6", "mid": "$G$ 11.6--12.5", "faint": "$G$ 12.5--13.5"}
    nums = {}
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.2))
        tc = 0.5 * (tb[1:] + tb[:-1])
        for k, (name, *_) in enumerate(EEP_G):
            p = prof[name]
            ax.plot(ps.bjd(tc), np.where(p["n"] > 200, p["sum"] / np.maximum(p["n"], 1), np.nan), "o-", ms=3,
                    color=ps.COLOURS[k], label=labels[name])
        for e in ee.DECONTAMINATION_EDGES:
            ax.axvline(ps.bjd(e), color="0.5", lw=1, ls="--")
        ps.time_axis(ax)
        ax.set(ylabel=r"excess about the star's 2016--2020 level [ppt$^2$]", ylim=(0, None))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ps.save(fig, "eep01_excess_by_time.pdf", write)
        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.7, 3.2))
        x = np.arange(4)
        for k, (name, *_) in enumerate(EEP_G):
            ax.plot(x, [cls(pairs[name], i, 3, MID) for i in range(4)], "o-", color=ps.COLOURS[k], label=labels[name])
        ax.set_xticks(x, ["before\n2014-09", "2014-09 to\n2015-06", "2015-06 to\n2016-08", "after\n2016-08"], fontsize=8)
        ax.set(xlabel="earlier epoch taken", ylabel=r"pair excess at 300--1000\,d [ppt$^2$]", ylim=(0, None))
        ax.set_title("Same lags, later epoch after 2016-08", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ps.save(fig, "eep02_pairs_by_period.pdf", write)
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.0), sharey=False)
        for ax, (name, *_) in zip(axes, EEP_G, strict=True):
            for (lab, k0, ls, mk), col in zip(sel, (ps.COLOURS[3], ps.COLOURS[1], ps.COLOURS[0], "0.3"), strict=True):
                ax.semilogx(lagc, kept(pairs[name], k0), ls=ls, marker=mk, ms=4, color=col, label=lab)
            ax.set_title(labels[name], fontsize=10)
            ax.set_xlabel("time between epochs [d]")
        axes[0].set_ylabel(r"pair excess [ppt$^2$]")
        axes[0].legend(frameon=False, fontsize=7, title="epochs kept", title_fontsize=7)
        ps.save(fig, "eep03_excess_by_lag.pdf", write)
    for name, *_ in EEP_G:
        w = name.capitalize()
        p, pc = prof[name], pairs[name]
        e = p["sum"] / np.maximum(p["n"], 1)
        late = (tb[:-1] >= 2428) & (p["n"] > 200)
        nums[f"eep{w}First"] = f"{e[0]:.1f}"
        nums[f"eep{w}Late"] = f"{np.mean(e[late]):.1f}"
        for i, pw in enumerate(("Zero", "One", "Two", "Three")):
            nums[f"eep{w}Pair{pw}"] = f"{cls(pc, i, 3, MID):.2f}"
        a, f2 = kept(pc, 0), kept(pc, 2)
        nums[f"eep{w}LongAll"] = f"{a[LONG]:.2f}"
        nums[f"eep{w}LongFromTwo"] = f"{f2[LONG]:.2f}"
        nums[f"eep{w}RiseAll"] = f"{a[LONG] - a[MID]:.2f}"
        nums[f"eep{w}RiseFromTwo"] = f"{f2[LONG] - f2[MID]:.2f}"
        nums[f"eep{w}FlatFromTwo"] = f"{f2[LONG] - f2[NEXT]:+.2f}"
        nums[f"eep{w}EarlyLong"] = f"{100 * pc['pairs'][:2, :, LONG].sum() / pc['pairs'][:, :, LONG].sum():.0f}"
        nums[f"eep{w}EarlyMid"] = f"{100 * pc['pairs'][:2, :, MID].sum() / pc['pairs'][:, :, MID].sum():.0f}"
    nums["eepStars"] = f"{len(G):,}".replace(",", "\\,")
    keys = [n_.capitalize() for n_, *_ in EEP_G]
    for k in ("First", "Late", "PairZero", "PairThree", "RiseAll", "RiseFromTwo", "FlatFromTwo", "EarlyLong",
              "EarlyMid"):
        v = [float(nums[f"eep{w}{k}"]) for w in keys]
        fmt = "+.2f" if k == "FlatFromTwo" else (".0f" if k.startswith("Early") else (".1f" if k in ("First", "Late") else ".2f"))
        nums[f"eep{k}Lo"], nums[f"eep{k}Hi"] = f"{min(v):{fmt}}", f"{max(v):{fmt}}"
    if write:
        support.replace_numbers("eep", nums)
    return nums

GAIA_EVENTS = (("decontamination", ("2014-09-23", "2015-06-03", "2016-08-22")),
               ("refocus", ("2014-10-24", "2015-08-03", "2017-07-11", "2018-12-03")),
               ("safe mode", ("2017-06-05", "2018-02-18")),
               ("VPU7 off", ("2018-06-17",)),
               ("end of the ecliptic-pole scanning", ("2014-08-22",)))
DIMMING_WINDOWS = ((6874, 6880), (6898, 6902), (6912, 6924), (7124, 7126), (7150, 7156))   # BJD − 2 450 000
BRIGHT_WINDOW = (8001, 8011)


ERF_G = ((9.5, 10.8), (12.0, 12.5), (13.25, 13.5))   # the referee's G bins: a finite ℓ_L, and two at its bound
ERF_CUT, ERF_STARS, ERF_LONG = "1979,4000", 2000, 1450.0   # epochs from 2015-06-03; stars per bin; the long lag [d]
ERF_RESULT = support.DATA / "runs" / "estimator-referee-local" / "referee.json"


def _referee_stars(lo: float, hi: float, seed: int) -> dict:
    """The referee's stars (``estimator_referee_figures``): ``ERF_STARS`` evolved quiet stars of G [lo, hi) from the
    campaign's quiet epochs (fields guessed), epochs from ``ERF_CUT`` with the settling days and the common windows
    dropped, at least ``PERIOD_MIN_EPOCHS``, the instrument's drift removed."""
    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks import noise_v3 as task
    runs = support.DATA / "runs"
    with np.load(runs / "dr4-campaign-v0" / "quiet" / "epochs.npz", allow_pickle=False) as f:
        rows = task.quiet_rows(f, runs / "dr4-quiet-flags-v0" / "merge",
                               runs / "dr4-mirror-quiet-v0" / "merge" / "quiet_sources.npz", lo, hi)
        sid = np.asarray(f["source_id"], np.int64)[rows]
        y, s, m, t = (np.asarray(f[k][rows]) for k in ("y", "sigma", "mask", "t"))
    m = m.astype(bool) & np.isfinite(y) & np.isfinite(s) & (s > 0)
    m &= ~in_common_windows(np.where(m, t, 0.0), "dr4-w1")
    m &= task.period_mask(t, ERF_CUT, PERIOD_SETTLE)
    keep = np.flatnonzero(m.sum(1) >= PERIOD_MIN_EPOCHS)
    keep = np.sort(np.random.default_rng(seed).choice(keep, min(ERF_STARS, keep.size), replace=False))
    drift = InstrumentFit.from_npz(runs / "dr4-quiet-refit-v2" / "unflagged" / "instrument.npz").drift_curve()
    t, y, s, m = t[keep], y[keep], s[keep], m[keep]
    tm = np.where(m, t, np.nanmedian(np.where(m, t, np.nan)))
    y = y - np.asarray(drift(tm.ravel(), np.zeros(tm.size, int))).reshape(t.shape)
    return {"sid": sid[keep], "t": t, "y": y, "s": s, "m": m}


def _referee_pairs(st: dict, y, rng) -> dict:
    """The stars' pairs (``star_pairs_v3``, 40 per lag bin) in the refits' two halves."""
    from gaia_asteroseismology.star_inference import noise_parts as npt
    from gaia_asteroseismology.tasks import noise_v3 as task
    halves, out = task._half(st["sid"]), {}
    for h in (0, 1):
        rows = []
        for k in np.flatnonzero(halves == h):
            mk = st["m"][k]
            o = np.argsort(st["t"][k][mk])
            rows.append(npt.star_pairs_v3(st["t"][k][mk][o], y[k][mk][o], st["s"][k][mk][o], rng, per_bin=40))
        out[h] = task._stack(rows, list(range(len(rows))))
    return out


def estimator_referee(force: bool = False) -> list:
    """Which estimator of the slow term is right (Alexandre, 2026-12-09: "I tend to prefer the likelihood model", "Yes,
    run both")? On the campaign's quiet stars, epochs from 2015-06 (``_referee_stars``), per G bin of ``ERF_G``:

    * **the two estimators on the real stars**: the excess estimator (``slow_excess.stars_excess``) on all of them,
      its rise ⟨e⟩(1000–2100 d) − ⟨e⟩(< 0.1 d); v4 without E (``noise_parts.fit_v4``) on half 0, its rise
      S(``ERF_LONG``) − S(0.05 d) (``noise_parts.slow_part``); their ratio f;
    * **the held-out referee**: the fit and the fit with its slow part scaled by f (``noise_parts.scaled_slow``), judged
      on half 1 (``noise_parts.heldout_score``: −ln L and var u by lag);
    * **injections**: the same stars, times and errors drawn under the fit (Gaussian, ``simulate_v3``), both estimators
      run again: the share of the true rise each reads.

    Cached at ``ERF_RESULT`` (plain types); ~2 min on the laptop."""
    from gaia_asteroseismology.observations import slow_excess as slow
    from gaia_asteroseismology.star_inference import noise_parts as npt
    from gaia_asteroseismology.tasks.slow_excess import subsets
    if ERF_RESULT.exists() and not force:
        return json.loads(ERF_RESULT.read_text())
    res = []
    for b, (lo, hi) in enumerate(ERF_G):
        rng = np.random.default_rng(100 + b)
        st = _referee_stars(lo, hi, b)
        sub = subsets(st["sid"])

        def excess_rise(y, st=st, sub=sub):
            r = slow.stars_excess(st["t"], y, st["s"], st["m"], sub)
            e = r["e"][0, 0]
            return float(e[-1] - e[:2].mean()), e

        def lik_rise(th):
            return float(1e6 * (npt.slow_part(th, ERF_LONG) - npt.slow_part(th, 0.05)))
        rise_ex, e = excess_rise(st["y"])
        P = _referee_pairs(st, st["y"], rng)
        fit = npt.fit_v4(P[0], early=False)
        rise_lik = lik_rise(fit)
        f = rise_ex / rise_lik
        a, c = npt.heldout_score(P[1], fit), npt.heldout_score(P[1], npt.scaled_slow(fit, f))
        truth = {**fit, "nu": 1e9, "kappa_r": 0.0}
        yi = np.zeros_like(st["y"])
        for k in range(st["sid"].size):
            idx = np.flatnonzero(st["m"][k])
            o = idx[np.argsort(st["t"][k][idx])]
            yi[k][o] = npt.simulate_v3(st["t"][k][o], st["s"][k][o], truth, rng)
        inj_ex, _ = excess_rise(yi)
        inj_lik = lik_rise(npt.fit_v4(_referee_pairs(st, yi, rng)[0], early=False))
        res.append({"g": [lo, hi], "stars": int(st["sid"].size), "excess": e.tolist(), "rise_excess": rise_ex,
                    "rise_likelihood": rise_lik, "factor": f, "fit": {k: fit[k] for k in npt.NAMES_V4},
                    "heldout_fit": a, "heldout_scaled": c, "inj_truth": rise_lik, "inj_excess": inj_ex,
                    "inj_likelihood": inj_lik})
    ERF_RESULT.parent.mkdir(parents=True, exist_ok=True)
    ERF_RESULT.write_text(json.dumps(res, indent=1))
    return res


def estimator_referee_figures(write: bool = True) -> dict:
    """erf01: held-out var u by lag under the likelihood's slow part and under the excess estimator's, per G bin;
    erf02: the share of the true slow rise each estimator reads on injected stars, beside the excess estimator's share
    of the likelihood's on the real stars (``estimator_referee``). Numbers ``erf``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    res = estimator_referee()
    L = np.asarray(npt.LAG_EDGES)
    lc = np.sqrt(L[1:] * L[:-1])
    labels = [f"$G$ {lo:g}--{hi:g}" for lo, hi in ERF_G]
    with ps.style():
        fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, r, lab in zip(axes, res, labels, strict=True):
            for key, name, col, ls in (("heldout_fit", "likelihood", ps.COLOURS[0], "-"),
                                       ("heldout_scaled", "excess estimator", ps.COLOURS[3], "--")):
                v = np.array([np.nan if x is None else x for x in r[key]["var_u"]])
                ax.semilogx(lc, v, ls=ls, marker="o", ms=4, color=col, label=name)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("time between epochs [d]")
        axes[0].set_ylabel("held-out var $u$")
        axes[0].legend(frameon=False, fontsize=8, title="slow term from the", title_fontsize=8, loc="upper left")
        fig.tight_layout()
        ps.save(fig, "erf01_heldout_referee.pdf", write)
        fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.62, 3.0))
        x = np.arange(len(res))
        ax.plot(x - 0.15, [100 * r["inj_likelihood"] / r["inj_truth"] for r in res], "o", ms=7, color=ps.COLOURS[0],
                label="likelihood, injected stars")
        ax.plot(x, [100 * r["inj_excess"] / r["inj_truth"] for r in res], "s", ms=7, color=ps.COLOURS[3],
                label="excess estimator, injected stars")
        ax.plot(x + 0.15, [100 * r["factor"] for r in res], "D", ms=7, mfc="none", color=ps.COLOURS[3],
                label="excess estimator, real stars (of the likelihood's)")
        ax.axhline(100, color="k", lw=0.8, ls=":")
        ax.set_xticks(x, labels, fontsize=9)
        ax.set(ylabel=r"slow rise read [\% of the truth]", ylim=(0, 115))
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        fig.tight_layout()
        ps.save(fig, "erf02_injected_rise.pdf", write)
    nums = {"erfStars": str(ERF_STARS), "erfLong": f"{ERF_LONG:g}"}
    long_bins = lc > 100
    for w, r, lab in zip("ABC", res, labels, strict=True):
        vf = [x for x, k in zip(r["heldout_fit"]["var_u"], long_bins, strict=True) if k and x is not None]
        vs = [x for x, k in zip(r["heldout_scaled"]["var_u"], long_bins, strict=True) if k and x is not None]
        nums.update({f"erf{w}G": lab, f"erf{w}RiseEx": f"{r['rise_excess']:.2f}",
                     f"erf{w}RiseLik": f"{r['rise_likelihood']:.2f}", f"erf{w}Factor": f"{r['factor']:.2f}",
                     f"erf{w}NllGap": f"{r['heldout_scaled']['nll'] - r['heldout_fit']['nll']:,.0f}".replace(",", "\\,"),
                     f"erf{w}VarFitLo": f"{min(vf):.2f}", f"erf{w}VarFitHi": f"{max(vf):.2f}",
                     f"erf{w}VarScLo": f"{min(vs):.2f}", f"erf{w}VarScHi": f"{max(vs):.2f}",
                     f"erf{w}InjTruth": f"{r['inj_truth']:.2f}", f"erf{w}InjEx": f"{r['inj_excess']:.2f}",
                     f"erf{w}InjLik": f"{r['inj_likelihood']:.2f}",
                     f"erf{w}InjExPct": f"{100 * r['inj_excess'] / r['inj_truth']:.0f}",
                     f"erf{w}InjLikPct": f"{100 * r['inj_likelihood'] / r['inj_truth']:.0f}",
                     f"erf{w}TauoSq": f"{1e6 * r['fit']['tau_o'] ** 2:.2f}", f"erf{w}Nu": f"{r['fit']['nu']:.1f}",
                     f"erf{w}EllL": f"{r['fit']['ell_l']:,.0f}".replace(",", "\\,")})
    for k, fmt in (("Factor", ".2f"), ("InjExPct", ".0f"), ("InjLikPct", ".0f"), ("VarFitLo", ".2f"),
                   ("VarFitHi", ".2f"), ("VarScLo", ".2f"), ("VarScHi", ".2f"), ("Nu", ".1f"), ("TauoSq", ".2f")):
        v = [float(nums[f"erf{w}{k}"]) for w in "ABC"]
        nums[f"erf{k}Lo"], nums[f"erf{k}Hi"] = f"{min(v):{fmt}}", f"{max(v):{fmt}}"
    nums["erfFactorPctLo"] = f"{100 * float(nums['erfFactorLo']):.0f}"
    nums["erfFactorPctHi"] = f"{100 * float(nums['erfFactorHi']):.0f}"
    if write:
        support.replace_numbers("erf", nums)
    return nums


def _bjd_of_date(date: str) -> float:
    """A calendar date (UTC midnight) as BJD − 2 450 000, to the day (the light-travel time is minutes)."""
    from datetime import datetime
    d = datetime.fromisoformat(date) - datetime(2000, 1, 1, 12)
    return 2451545.0 + d.days + d.seconds / 86400 - 2450000.0


def instrument_events_figure(write: bool = True):
    """evt01 (the note ``notes/dr4_book/instrument_events.tex``; Alexandre, 2026-12-09: "make a document so I can read
    it"): the quiet stars' common drift in 1-day bins (``REFIT_INSTRUMENT``, the dimming windows already taken out),
    a 15-day running median over it, Gaia's events of the literature review as lines and our dimming windows shaded."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    m = InstrumentFit.from_npz(support.DATA / "runs" / REFIT_INSTRUMENT)
    e = np.asarray(m.drift_edges, float)
    t, d = ps.bjd(0.5 * (e[1:] + e[:-1])), 1e3 * np.asarray(m.drift, float)
    ok = np.isfinite(d)
    run = np.array([np.median(d[ok][max(0, i - 7):i + 8]) for i in range(ok.sum())])
    styles = {"decontamination": (ps.COLOURS[3], "-"), "refocus": (ps.COLOURS[1], "--"),
              "safe mode": (ps.COLOURS[4], ":"), "VPU7 off": (ps.COLOURS[5], "-."),
              "end of the ecliptic-pole scanning": (ps.COLOURS[2], "-")}
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.4))
        for a, b in DIMMING_WINDOWS:
            ax.axvspan(a, b, color="0.8", lw=0, zorder=0)
        ax.axvspan(*BRIGHT_WINDOW, color="#ffd27f", lw=0, zorder=0)
        ax.plot(t[ok], d[ok], ".", ms=2, color="0.55", zorder=1)
        ax.plot(t[ok], run, "-", lw=1.6, color=ps.COLOURS[0], zorder=2, label="common drift, 15-day median")
        for kind, dates in GAIA_EVENTS:
            c, ls = styles[kind]
            for i, date in enumerate(dates):
                ax.axvline(_bjd_of_date(date), color=c, ls=ls, lw=1.6, label=kind if i == 0 else None, zorder=3)
        ax.set_ylim(-0.6, 0.6)
        ax.set_ylabel("Flux of all quiet stars [ppt]")
        ps.time_axis(ax)
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
        ps.save(fig, "evt01_events_timeline.pdf", write)
    return instrument_periods(write)


EVT_PERIODS = (("before the 2nd decontamination", None, "2015-06-03"),
               ("2nd to 3rd decontamination", "2015-06-03", "2016-08-22"),
               ("after the 3rd decontamination", "2016-08-22", None),
               ("after the 3rd, first 450 d", "2016-08-22", 450))   # the middle period's length: a span control
EVT_G = ((11.6, 12.0), (12.0, 12.5), (12.5, 12.9))
EVT_SETTLE = 3.0      # days dropped after each decontamination (EDR3's practice, about 12 revolutions)


def instrument_periods(write: bool = True) -> dict:
    """evt02 and numbers ``evt``: the noise before, between and after the decontaminations. The common drift's
    day-to-day rms in each period (``REFIT_INSTRUMENT``), and the evolved quiet stars' excess by lag (the giants'
    estimator, ``observations.slow_excess``, on the campaign's quiet epochs, the drift and the dimming windows taken out)
    with each period's epochs alone, in three G bins."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks.noise_v3 import quiet_rows
    from gaia_asteroseismology.tasks.slow_excess import subsets
    runs = support.DATA / "runs"
    nums = {}
    m = InstrumentFit.from_npz(runs / REFIT_INSTRUMENT)
    e = np.asarray(m.drift_edges, float)
    td, d = 0.5 * (e[1:] + e[:-1]), 1e3 * np.asarray(m.drift, float)
    day = {k: _bjd_of_date(k) - float(ps.bjd(0.0)) for k in ("2014-09-23", "2015-06-03", "2016-08-22")}
    for w, (a, b) in zip("ABCD", ((-1e9, day["2014-09-23"]), (day["2014-09-23"], day["2015-06-03"]),
                                   (day["2015-06-03"], day["2016-08-22"]), (day["2016-08-22"], 1e9)), strict=True):
        sel = (td >= a) & (td < b) & np.isfinite(d)
        nums[f"evtDriftRms{w}"] = f"{np.std(d[sel]):.2f}"
    nums["evtDriftErr"] = f"{np.nanmedian(1e3 * np.asarray(m.drift_error, float)):.2f}"
    drift = m.drift_curve()

    def period(name, a, b):
        lo = -1e9 if a is None else day[a] + EVT_SETTLE
        hi = 1e9 if b is None else (lo + b if isinstance(b, (int, float)) else day[b])
        return lo, hi
    lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])
    curves = {}
    with np.load(runs / QUIET_EPOCHS.removeprefix("runs/")) as f:
        for g in EVT_G:
            rows = quiet_rows(f, runs / f"{QUIET_FLAGS}/merge", runs / QUIET_SOURCES, *g, 1.8, -10.0)
            sid = np.asarray(f["source_id"])[rows]
            y, s, mk, t = (np.asarray(f[k][rows]) for k in ("y", "sigma", "mask", "t"))
            mk = mk.astype(bool) & ~in_common_windows(np.where(mk, t, 0.0), "dr4-w1")
            y = y - np.asarray(drift(np.where(mk, t, day["2015-06-03"]).ravel(), np.zeros(t.size, int))).reshape(t.shape)
            for k, (name, a, b) in enumerate(EVT_PERIODS):
                lo, hi = period(name, a, b)
                w = mk & (t >= lo) & (t < hi)
                keep = w.sum(1) >= 10
                acc = slow.empty(1)
                slow.pair_sums(acc, t[keep], y[keep], s[keep], w[keep], np.zeros(keep.sum(), int), subsets(sid[keep]))
                ex = slow.excess(acc)
                curves[g, k] = (np.where(ex["pairs"][0, 0] > 200, ex["e"][0, 0], np.nan), ex["e_err"][0, 0])
    with ps.style():
        fig, axes = plt.subplots(1, len(EVT_G), figsize=(ps.WIDTH, 3.3), sharey=True)
        for ax, g in zip(axes, EVT_G, strict=True):
            for k, (name, *_) in enumerate(EVT_PERIODS[:3]):
                c, err = curves[g, k]
                ax.errorbar(lag, c, err, fmt="o-", ms=3, capsize=0, color=(ps.COLOURS[3], ps.COLOURS[2], ps.COLOURS[0])[k],
                            label=name)
            ax.set_xscale("log")
            ax.set_title(f"$G$ {g[0]:g}--{g[1]:g}", fontsize=11)
        fig.supxlabel("Time between the two epochs [d]", fontsize=13)
        axes[0].set_ylabel("Excess per pair [ppt$^2$]")
        axes[0].set_ylim(0, None)
        axes[0].legend(fontsize=8, loc="upper left")
        ps.save(fig, "evt02_noise_by_period.pdf", write)
    for gi, g in enumerate(EVT_G):
        for k in range(len(EVT_PERIODS)):
            c = curves[g, k][0]
            w = f"G{'ABC'[gi]}P{'ABCD'[k]}"
            nums[f"evt{w}Short"] = f"{np.nanmean(c[1:3]):.2f}"          # 0.1–1 d
            nums[f"evt{w}Month"] = f"{c[6]:.2f}"                          # 30–100 d
            nums[f"evt{w}Long"] = f"{c[7]:.2f}" if np.isfinite(c[7]) else "--"   # 100–300 d
    if write:
        support.replace_numbers("evt", nums)
    return nums

def slow_excess_load(root=None) -> dict:
    """The slow-excess run's merged sums (``giants-merge/sums.npz``) as a dict: ``dr4-slow-excess-v1``'s once fetched
    (its jackknife errors sound), else v0's."""
    runs = support.DATA / "runs"
    v1 = runs / SLOW_EXCESS_V1 / "giants-merge" / "sums.npz"
    root = Path(root) if root else (runs / SLOW_EXCESS_V1 if v1.exists() else runs / SLOW_EXCESS)
    return {**dict(np.load(root / "giants-merge" / "sums.npz")), "sound_errors": root.name != SLOW_EXCESS}


def slow_excess_cells(S: dict, g=(0, 99), colour=(0, 99), lum=None, by_psi: bool = False):
    """The excess (``observations.slow_excess.excess``) of the cells in a G range, a colour range and the luminosity bins
    ``lum`` (indices; None: all), summed; with every Δψ together unless ``by_psi``. Returns it and the stars."""
    ge, ce, le = S["g_edges"], S["colour_edges"], S["lum_edges"]
    shape = (len(ge) - 1, len(ce) - 1, len(le))
    gi = (ge[:-1] >= g[0] - 1e-9) & (ge[1:] <= g[1] + 1e-9)
    ci = (ce[:-1] >= colour[0] - 1e-9) & (ce[1:] <= colour[1] + 1e-9)
    li = np.zeros(shape[2], bool)
    li[list(range(shape[2])) if lum is None else lum] = True
    m = np.zeros(shape, bool)
    m[np.ix_(gi, ci, li)] = True
    m = m.ravel()
    acc = {k: S[k][:, m].sum(1, keepdims=True) for k in ("sum", "n", "pairs")}
    if not by_psi:
        acc = {k: v.sum(2, keepdims=True) for k, v in acc.items()}
    return slow.excess(acc), int(S["stars"][m].sum())


def _days_rise(e) -> float:
    """The rise of the excess from 3–10 d to 300–2100 d [ppt²]: the slow part after a star's own fast signal (hours) has
    decorrelated."""
    return float(np.mean(e[8:10]) - e[4])


SX_GOOD_G = (11.6, 12.75)            # G away from the G ≈ 11 feature and the window step
SX_LOW_LUM = [0, 1, 2, 3]            # luminosity bins below 120 L☉
def _two_terms_of(S: dict, g) -> dict:
    """``slow_two_terms`` of the giants below 120 L☉ at BP − RP 1.0–1.6 in G range ``g``, weighted where the run's
    errors are sound."""
    r, _ = slow_excess_cells(S, g, (1.0, 1.6), SX_LOW_LUM)
    return slow_two_terms(r["e"][0, 0], r["e_err"][0, 0] if S.get("sound_errors") else None)


SX_TERMS_G = ((9.0, 10.0), (10.0, 10.8), (10.8, 11.0), (11.0, 11.25), (11.6, 12.0), (12.0, 12.5), (12.5, 12.75),
              (12.75, 12.9), (12.9, 13.0))   # the run's G bins for the two-term fit, the G ≈ 11.25–11.6 bump left out


SLOW_MIN_PAIRS = 1000      # the fewest pairs a lag bin needs to enter slow_two_terms


def slow_two_terms(e, e_err=None, pairs=None) -> dict:
    """The slow part of an excess curve (lag bins from 3–10 d on, after a giant's own fast signal), fitted by least
    squares as c + 2 D τ + 2 κ_W² (1 − e^{−τ/ℓ_W}): a term of weeks and a drift that grows with the lag and does not
    level off within the mission (an exponential's ℓ runs to its bound there). The constant c takes each giant's own
    variance, which the excess estimator weighs out star by star: this, not ``noise_parts.fit_v3``, is the giants'
    measure of the two terms (the likelihood cannot set a giant's own variance apart, 2026-12-09). Weighted by
    ``e_err`` where it is finite and positive (v1's jackknife), unweighted otherwise (v0's errors are void); the
    parameters' errors from the weighted fit's Jacobian, scaled by √(χ²/dof) where χ² exceeds the 2 degrees of
    freedom (the jackknife errors are a few thousandths of a ppt²: the two terms describe the curves to a few per
    cent, not to their precision) (None unweighted). Returns c, D [ppt² d⁻¹], κ_W [ppt],
    ℓ_W [d], their errors and the rms residual [ppt²]. With ``pairs`` (each lag bin's pair count), bins of fewer than
    ``SLOW_MIN_PAIRS`` pairs are left out: an excess run on part of the mission has no pairs at its longest lags, and
    those bins read 0, not missing (``dr4-noise-refit-periods-v0``, 2026-12-09)."""
    from scipy.optimize import least_squares
    keep = np.arange(slow.LAG_EDGES.size - 1) >= 4
    if pairs is not None:
        keep &= np.asarray(pairs, float) >= SLOW_MIN_PAIRS
    lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])[keep]
    y = np.asarray(e, float)[keep]
    err = None if e_err is None else np.asarray(e_err, float)[keep]
    weighted = err is not None and bool(np.all(np.isfinite(err) & (err > 0)))
    w = 1 / err if weighted else np.ones(y.size)

    def model(p, x):
        return p[0] + 2 * p[1] * x + 2 * p[2] ** 2 * (1 - np.exp(-x / p[3]))
    r = least_squares(lambda p: (model(p, lag) - y) * w, [y[0], 1e-4, 0.3, 15.0],
                      bounds=([-5, 0, 0, 1], [5, 0.01, 5, 100]))
    errs, chi2 = None, None
    if weighted and y.size > 4:                          # no errors where the bins only just fix the 4 parameters
        chi2 = float(np.sum(r.fun ** 2))
        inflate = max(1.0, chi2 / (y.size - 4))          # the data are more precise than the model: errors scaled up
        cov = np.linalg.pinv(r.jac.T @ r.jac) * inflate
        errs = dict(zip(("c", "D", "kappa_w", "ell_w"), np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(), strict=True))
    res = (model(r.x, lag) - y)
    return {"c": r.x[0], "D": r.x[1], "kappa_w": r.x[2], "ell_w": r.x[3], "errors": errs, "chi2": chi2,
            "rms": float(np.sqrt(np.mean(res ** 2))), "model": lambda x: model(r.x, x)}


def slow_excess_figures(write: bool = True, root=None) -> dict:
    """The slow term in the pre-cut giants (``dr4-slow-excess-v0``; DR4 book, "The slow term in the giants"),
    preliminary: the run's jackknife errors are void (every star in one subset), the means are not. sxg01: the excess
    against lag by luminosity. sxg02: maps over luminosity × colour of the star's own fast signal (the rise from hours
    to 3–10 d) and of the slow rise after it (3–10 d to years), with the instrument's level marked. sxg03: κ from the
    giants below 120 L☉ by G against the evolved quiet stars', and the G ≈ 11 bump. sxg04: κ by colour, giants below
    120 L☉ and the quiet subgiants. Numbers ``sxg``."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FormatStrFormatter, NullFormatter
    S = slow_excess_load(root)
    ge, ce, le = S["g_edges"], S["colour_edges"], S["lum_edges"]
    lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])
    r, _ = slow_excess_cells(S, SX_GOOD_G, (1.0, 1.6), SX_LOW_LUM)
    kappa_inst = np.sqrt(_days_rise(r["e"][0, 0]) / 2)          # the instrument's level: low-luminosity, blue giants
    num = json.loads((support.DATA / "numbers.json").read_text())   # section 2.18's quiet stars (``slow_term_figures``)
    quiet_g = (0.5 * (SLOW_G_EDGES[1:] + SLOW_G_EDGES[:-1]), [float(num[f"sttKappa{w}"]) for w in "ABCDEFGHI"])
    quiet_c = (0.5 * (SLOW_COLOURS[1:] + SLOW_COLOURS[:-1]),
               [float(num[f"sttClassB{w}Subgiant"]) for w in "ABCD"])
    lum_lab = [f"{le[i]:g}--{le[i + 1]:g}" for i in range(len(le) - 1)]
    lum_lab[-1] = f"$>${le[-2]:g}"
    nums = {}
    with ps.style():
        # sxg01: the excess against lag by luminosity
        fig, ax = plt.subplots(figsize=(0.7 * ps.WIDTH, 3.4))
        cols = plt.cm.viridis(np.linspace(0, 0.9, 6))
        for c, li in zip(cols, (0, 2, 3, 4, 5, 7), strict=True):
            r, n = slow_excess_cells(S, SX_GOOD_G, (1.0, 1.4), [li])
            ax.plot(lag, r["e"][0, 0], "o-", ms=3, color=c, label=f"{lum_lab[li]} L$_\\odot$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time between the two epochs [d]")
        ax.set_ylabel("Excess beyond the errors [ppt$^2$]")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([0.4, 0.6, 1, 2, 4, 6])
        ax.set_title(f"Giants, $G$ {SX_GOOD_G[0]}--{SX_GOOD_G[1]}, $BP-RP$ 1.0--1.4", fontsize=10)
        ax.legend(frameon=False, fontsize=8, title="luminosity", title_fontsize=8)
        ps.save(fig, "sxg01_excess_by_luminosity.pdf", write)
        # sxg02: maps over luminosity × colour
        nl, nc = len(le) - 1, len(ce) - 1
        fast, slow_m, stars = (np.full((nl, nc), np.nan) for _ in range(3))
        for li in range(nl):
            for ci in range(nc):
                r, n = slow_excess_cells(S, SX_GOOD_G, (ce[ci], ce[ci + 1]), [li])
                stars[li, ci] = n
                if n >= 300:
                    e = r["e"][0, 0]
                    fast[li, ci] = max(e[4] - e[0], 1e-2)
                    slow_m[li, ci] = max(_days_rise(e), 1e-2)
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6), sharey=True)
        for ax, z, title in ((axes[0], fast, "Own fast signal: hours to 3--10 d"),
                             (axes[1], slow_m, "Slow rise: 3--10 d to years")):
            im = ax.pcolormesh(np.arange(nc + 1), np.arange(nl + 1), z, norm=LogNorm(0.05, 20), cmap="magma")
            ax.set_xticks(np.arange(nc + 1), [f"{x:g}" for x in ce], fontsize=7, rotation=90)
            ax.set_xlabel("$BP-RP$ [mag]")
            ax.set_title(title, fontsize=9)
            fig.colorbar(im, ax=ax, label="[ppt$^2$]", shrink=0.9)
        inst = np.abs(slow_m - 2 * kappa_inst ** 2) < 0.4 * 2 * kappa_inst ** 2      # within 40 % of it
        for li in range(nl):
            for ci in range(nc):
                if inst[li, ci]:
                    axes[1].add_patch(plt.Rectangle((ci, li), 1, 1, fill=False, ec="cyan", lw=1.5))
        axes[0].set_yticks(np.arange(nl + 1), [f"{x:g}" for x in le[:-1]] + [""], fontsize=7)
        axes[0].set_ylabel("Luminosity [L$_\\odot$]")
        ps.save(fig, "sxg02_who_dominates.pdf", write)
        # sxg03: κ by G, giants below 120 L☉ and the evolved quiet stars; the G ≈ 11 bump
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.1))
        gm, kap = [], []
        for a, b in zip(ge[:-1], ge[1:], strict=True):
            if a >= 13.0:
                break
            r, n = slow_excess_cells(S, (a, b), (1.0, 1.6), SX_LOW_LUM)
            gm.append(0.5 * (a + b))
            kap.append(np.sqrt(max(_days_rise(r["e"][0, 0]), 0) / 2))
        axes[0].plot(gm, kap, "o-", ms=4, color=ps.COLOURS[3], label="giants $<$120 L$_\\odot$")
        axes[0].plot(quiet_g[0], quiet_g[1], "s--", ms=4, color=ps.COLOURS[0], label="quiet stars (2.18)")
        axes[0].axvline(13.0, color="k", lw=0.8, ls=":")
        axes[0].axvspan(10.8, 11.6, color="0.9", zorder=0)
        axes[0].set_xlabel("$G$ [mag]")
        axes[0].set_ylabel("Slow term $\\kappa$ [ppt]")
        axes[0].legend(frameon=False, fontsize=8)
        for (g, c, lab) in (((11.25, 11.6), ps.COLOURS[3], "$G$ 11.25--11.6"),
                            ((12.0, 12.5), ps.COLOURS[0], "$G$ 12.0--12.5")):
            r, n = slow_excess_cells(S, g, (1.0, 1.6), SX_LOW_LUM)
            axes[1].plot(lag, r["e"][0, 0], "o-", ms=3, color=c, label=lab)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Time between the two epochs [d]")
        axes[1].set_ylabel("Excess beyond the errors [ppt$^2$]")
        axes[1].legend(frameon=False, fontsize=8)
        ps.save(fig, "sxg03_giants_by_g.pdf", write)
        # sxg04: κ by colour
        fig, ax = plt.subplots(figsize=(0.62 * ps.WIDTH, 3.1))
        cm_, kc = [], []
        for a, b in zip(ce[:-1], ce[1:], strict=True):
            r, n = slow_excess_cells(S, SX_GOOD_G, (a, b), SX_LOW_LUM)
            if n < 300:
                continue
            cm_.append(0.5 * (a + b))
            kc.append(np.sqrt(max(_days_rise(r["e"][0, 0]), 0) / 2))
        ax.plot(cm_, kc, "o-", ms=4, color=ps.COLOURS[3], label="giants $<$120 L$_\\odot$")
        ax.plot(quiet_c[0], quiet_c[1], "s--", ms=4, color=ps.COLOURS[0], label="quiet subgiants")
        ax.set_xlabel("$BP-RP$ [mag]")
        ax.set_ylabel("Slow term $\\kappa$ [ppt]")
        ax.set_title(f"$G$ {SX_GOOD_G[0]}--{SX_GOOD_G[1]}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ps.save(fig, "sxg04_giants_by_colour.pdf", write)
        # sxg05: the two slow terms
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        x = np.geomspace(3, 2000, 200)
        for (a, b), c in zip(((10.0, 10.8), (12.0, 12.5), (12.9, 13.0)), ps.COLOURS, strict=False):
            r, _ = slow_excess_cells(S, (a, b), (1.0, 1.6), SX_LOW_LUM)
            e = r["e"][0, 0]
            f = slow_two_terms(e)
            base = f["model"](lag[4])
            axes[0].plot(lag[4:], e[4:] - base, "o", color=c, label=f"$G$ {a:g}--{b:g}")
            axes[0].plot(x, f["model"](x) - base, "-", color=c)
            axes[0].plot(x, 2 * f["kappa_w"] ** 2 * (np.exp(-lag[4] / f["ell_w"]) - np.exp(-x / f["ell_w"])), ":",
                         color=c)
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Time between the two epochs [d]")
        axes[0].set_ylabel("Rise since 3--10 d [ppt$^2$]")
        axes[0].legend(frameon=False, fontsize=8)
        fits = [_two_terms_of(S, gb) for gb in SX_TERMS_G]
        gm = [0.5 * (a + b) for a, b in SX_TERMS_G]
        ek = [f["errors"]["kappa_w"] if f["errors"] else 0.0 for f in fits]
        ed = [0.5 * f["errors"]["D"] * 1000 / np.sqrt(f["D"] * 1000) if f["errors"] else 0.0 for f in fits]
        axes[1].errorbar(gm, [f["kappa_w"] for f in fits], ek, fmt="o-", color=ps.COLOURS[0], capsize=2,
                         label="weeks term $\\kappa_W$")
        axes[1].errorbar(gm, [np.sqrt(f["D"] * 1000) for f in fits], ed, fmt="s--", color=ps.COLOURS[1], capsize=2,
                         label="drift after 1000 d")
        axes[1].axvspan(11.25, 11.6, color="0.9", zorder=0)
        axes[1].set_xlabel("$G$ [mag]")
        axes[1].set_ylabel("rms [ppt]")
        axes[1].legend(frameon=False, fontsize=8)
        ps.save(fig, "sxg05_two_slow_terms.pdf", write)
    # numbers
    nums["sxgStars"] = f"{int(S['stars'].sum()):,}".replace(",", "\\,")
    nums["sxgKappaInstrument"] = f"{kappa_inst:.2f}"
    nums["sxgPairsG"] = f"{S['pairs'].sum() / 1e9:.1f}"
    for li in range(len(le) - 1):
        r, n = slow_excess_cells(S, SX_GOOD_G, (1.0, 1.4), [li])
        e = r["e"][0, 0]
        w = "ABCDEFGH"[li]
        nums[f"sxgLum{w}"] = lum_lab[li].replace("$>$", "$>$")
        nums[f"sxgLum{w}Stars"] = f"{n:,}".replace(",", "\\,")
        nums[f"sxgLum{w}Fast"] = f"{e[4] - e[0]:.2f}"
        nums[f"sxgLum{w}Slow"] = f"{_days_rise(e):.2f}"
    for (a, b), w in zip(((9.0, 10.8), (11.25, 11.6), (12.0, 12.75), (12.75, 12.9), (12.9, 13.0)),
                         ("Bright", "Bump", "Mid", "Edge", "Step"), strict=True):
        r, n = slow_excess_cells(S, (a, b), (1.0, 1.6), SX_LOW_LUM)
        e = r["e"][0, 0]
        nums[f"sxgKappa{w}"] = f"{np.sqrt(max(_days_rise(e), 0) / 2):.2f}"
        nums[f"sxgHalf{w}"] = f"{slow.half_lag(e):.0f}"
        if w == "Bump":
            nums["sxgBumpDay"] = f"{e[3]:.2f}"
            nums["sxgBumpDip"] = f"{e[5]:.2f}"
    for (a, b), w in zip(((0.8, 1.6), (1.6, 1.8), (1.8, 2.0), (2.0, 2.5), (2.5, 3.0)),
                         ("Blue", "RedA", "RedB", "RedC", "RedD"), strict=True):
        r, n = slow_excess_cells(S, SX_GOOD_G, (a, b), SX_LOW_LUM)
        nums[f"sxgColour{w}"] = f"{np.sqrt(max(_days_rise(r['e'][0, 0]), 0) / 2):.2f}"
        nums[f"sxgColour{w}Stars"] = f"{n:,}".replace(",", "\\,")
    r, n = slow_excess_cells(S, SX_GOOD_G, (1.0, 1.6), SX_LOW_LUM, by_psi=True)
    for j, lab in ((8, "Years"), (9, "Long")):
        nums[f"sxgPsiDiff{lab}"] = f"{r['e'][0, 0, j] - r['e'][0, 2, j]:+.2f}"
    for gb, w in zip(SX_TERMS_G, "ABCDEFGHI", strict=True):
        f = _two_terms_of(S, gb)
        nums[f"sxgTerm{w}KappaW"] = f"{f['kappa_w']:.2f}"
        nums[f"sxgTerm{w}EllW"] = f"{f['ell_w']:.0f}"
        nums[f"sxgTerm{w}Drift"] = f"{2 * f['D'] * 1000:.2f}"
        nums[f"sxgTerm{w}Rms"] = f"{f['rms']:.3f}"
        if f["errors"]:
            nums[f"sxgTerm{w}KappaWErr"] = f"{f['errors']['kappa_w']:.2f}"
            nums[f"sxgTerm{w}EllWErr"] = f"{f['errors']['ell_w']:.0f}"
            nums[f"sxgTerm{w}DriftErr"] = f"{2 * f['errors']['D'] * 1000:.2f}"
            nums[f"sxgTerm{w}Chi"] = f"{f['chi2']:.0f}"
    if write:
        support.replace_numbers("sxg", nums)
    return nums


def transit_flags_run(local: bool = False):
    """DR4's per-transit flags against the large-error epochs (``TRANSIT_FLAGS``; ``STUDY124_RUN=transit-flags``;
    Alexandre, 2026-12-09: "build both to be run on the cluster"; ``tasks.transit_flags``; DR4 book, "Inside a transit").
    The per-CCD pilot found a large-error epoch to be a transit whose nine CCDs disagree, faint at G ≈ 11 and in runs,
    with "samples cut for saturation" its strongest per-CCD flag. This run asks the same of the flags the epoch table
    keeps (``phot_ccd_proc_flags`` per CCD: bit 0 a saturation correction, bit 7 an outlier CCD; ``transit_acq_flags``:
    the AF window; ``transit_proc_flags``; ``g_n_obs``), over every star, by G in 0.1 mag:

    ==============  ===================  ==================================================================
    stage           task                 what it does
    ==============  ===================  ==================================================================
    quiet           transit-flags        the quiet stars' 256 raw batches, 16 tasks of 16 batches
    quiet-merge     transit-flags-merge  their sums, shares and mean flux deviation
    giants          transit-flags        the list's 256 raw batches, the pre-cut stars only
    giants-merge    transit-flags-merge  the same
    ==============  ===================  ==================================================================

    4 genx jobs, 34 tasks of 1 core. Measured on the laptop: a list-sized batch (~10⁶ transits) in under a second, ~1 GB;
    the read from ceph dominates (a list batch ~0.5 GB, a quiet batch ~40 MB). 4 GB and 30 min a task, worst 17 core-hours;
    expected minutes. Writes 34 small npz and their summaries (~1 MB each). Reading: by G, each feature's share of large
    against normal transits and its mean deviation; whether a flag marks the large-error transits at G 10.8–11.6 (the
    pilot's 37 % against 2 % for an outlier CCD, from 12 stars), and P(large | previous large) against P(large | previous
    normal) for the runs."""
    from gaia_asteroseismology.tasks import Run, Stage
    n = 1 if local else -(-TRANSIT_FLAG_BATCHES // TRANSIT_FLAG_PER_TASK)
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:30:00",
                            "environment": CPU_ENV}
    small = {} if local else {**res, "mem": "2G", "time": "00:15:00"}
    opts = {"n_batches": 1 if local else TRANSIT_FLAG_BATCHES, "per_task": 1 if local else TRANSIT_FLAG_PER_TASK}
    return Run(TRANSIT_FLAGS, (
        Stage("quiet", "transit-flags", {**opts, "batches": TRANSIT_BATCHES["quiet"]}, count=n, resources=res),
        Stage("quiet-merge", "transit-flags-merge", {"from_stage": "quiet", "from_count": n}, resources=small,
              depends_on=("quiet",)),
        Stage("giants", "transit-flags", {**opts, "batches": TRANSIT_BATCHES["list"], "ids": PRECUT_IDS}, count=n,
              resources=res),
        Stage("giants-merge", "transit-flags-merge", {"from_stage": "giants", "from_count": n}, resources=small,
              depends_on=("giants",)),
    ), description="Study 124: DR4's per-transit flags against the large-error epochs, quiet stars and pre-cut giants")


CCD_SAMPLE = "data/dr4_ccd/sample"        # the per-CCD sample's raw batches, under the project folder (login node)
CCD_SAMPLE_GROUPS = (("quiet", 10.5, 12.0, 2000), ("quiet", 9.5, 10.5, 500), ("quiet", 12.0, 13.5, 500),
                     ("giants", 8.0, 13.0, 1000))
QUIET_SOURCES = "dr4-mirror-quiet-v0/merge/quiet_sources.npz"
CCD_PER_CALL = 10   # stars a per-CCD call: ~10x a transit table's bytes; at 50 the archive reset (2026-12-08), 12 took ~130 s


def ccd_sample_ids(root=None, seed: int = 2026) -> np.ndarray:
    """The per-CCD sample (``CCD_SAMPLE_GROUPS``): quiet stars drawn at random by G (2 000 at 10.5–12, where the
    day-scale excess is, 500 either side) from the campaign's quiet sources, and 1 000 pre-cut stars at G 8–13 (the
    giants) from ``PRECUT_IDS``; written once to ``CCD_SAMPLE/ids.npz`` (``source_id``, ``group``, ``g``) and read back
    after, so every part of a fetch asks for the same stars."""
    root = Path(root) if root else support.ROOT
    out = root / CCD_SAMPLE / "ids.npz"
    if out.exists():
        with np.load(out) as f:
            return np.asarray(f["source_id"], np.int64)
    rng = np.random.default_rng(seed)
    src = {"quiet": np.load(root / QUIET_SOURCES), "giants": np.load(root / PRECUT_IDS)}
    sid, grp, gmag = [], [], []
    for name, lo, hi, n in CCD_SAMPLE_GROUPS:
        g = np.asarray(src[name]["phot_g_mean_mag"], float)
        k = np.flatnonzero((g >= lo) & (g < hi))
        k = rng.choice(k, min(n, k.size), replace=False)
        sid.append(np.asarray(src[name]["source_id"], np.int64)[k])
        grp.append(np.full(k.size, name))
        gmag.append(g[k])
    sid, grp, gmag = np.concatenate(sid), np.concatenate(grp), np.concatenate(gmag)
    _, first = np.unique(sid, return_index=True)                 # a star in two groups asked for once
    first = np.sort(first)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, source_id=sid[first], group=grp[first], g=gmag[first])
    return sid[first]


def ccd_sample_fetch(part: int = 0, parts: int = 1, root=None, load=None, wait: float = 30.0):
    """The per-CCD sample's DR4 photometry, on a login node in tmux, as study 82's fetch (Alexandre; ESA's archive by
    DataLink, anonymous, 50 stars a call; resumable; ``part`` of ``parts`` processes): for the stars of
    ``ccd_sample_ids``, EPOCH_PHOTOMETRY_CCD (the nine AF fluxes, the Sky Mapper, each CCD's flags) into
    ``CCD_SAMPLE/ccd/batch_<k>.zip`` and EPOCH_PHOTOMETRY (the transit's G, error and flags) into ``CCD_SAMPLE/fov``,
    500 stars a batch, ``CCD_PER_CALL`` a per-CCD call (50 a call reset the connection, 2026-12-08), 50 a transit-table
    call. ~4 000 stars: ~400 per-CCD calls at ~110 s (the pilot: ~130 s for 12 stars) and 80 transit-table calls."""
    from gaia_asteroseismology.observations import gaia_archive as archive
    root = Path(root) if root else support.ROOT
    ids = ccd_sample_ids(root)
    kw = {} if load is None else {"load": load}
    for kind, sub, per_call in (("EPOCH_PHOTOMETRY_CCD", "ccd", CCD_PER_CALL), ("EPOCH_PHOTOMETRY", "fov", 50)):
        archive.fetch_raw_epochs(ids, root / CCD_SAMPLE / sub, per_call=per_call, per_file=500, part=part,
                                 parts=parts, wait=wait, retrieval_type=kind, **kw)


def noise_refit_run(local: bool = False):
    """The noise model refitted in full (``NOISE_REFIT``; ``STUDY124_RUN=noise-refit``; Alexandre, 2026-12-08: "plan a
    full refit of the noise model, which includes giants for what they can constrain, i.e. the redder color and the more
    luminous G bands"). Each part from the stars that can measure it:

    * **the white part, from the giants**, in all 25 (G, colour) bins of ``short_lag`` (G 8–13, BP − RP 1–6): at 1.8 h
      a giant's own signal has not moved, so its pairs measure the instrument, at the giants' own colours and
      brightness, which the quiet stars do not reach (97 % of them bluer than 1.6, none brighter than G 9.4). MW (the
      free form in σ, the prototype's choice) beside M2, judged on held-out pairs (by σ quartile too), the 6 h pairs'
      field ratio f, bootstrapped; injections (2 per bin) check that MW recovers a known ln v(σ).
    * **the fields' offset, the slow term and the outliers' tail, from the quiet stars**, by G (the 8 bins of
      ``NOISE_PARTS_G``): at days to years a giant's pairs are its own signal, so only constant stars measure the slow
      term. Fitted again on the instrument without the common windows and the flagged stars (``REFIT_INSTRUMENT``,
      ``dr4-quiet-refit-v2``'s, the drift in 1-day bins, removed first; quiet-v1 used v0's, the windows in).
    * **the colour check**: the same parts in three colour bins (``COLOUR_SPLIT``: BP − RP < 1.0, 1.0–1.3, 1.3–1.8) on
      coarse G bins (``COLOUR_SPLIT_G``; 821 unflagged red stars at G 9.5–11.6 outside the held-out sky, ~2 200 at
      11.6–12.5, ~10 000 at 12.5–13.5). The slow term is carried from the quiet stars to the giants at their G: the
      check says whether it depends on colour up to 1.8; past 1.8 (most giants) it stays an extrapolation, as below
      G 9.5 (from 9.5–10.8).

    ==============  =====================  =================================================================
    stage           task                   what it does
    ==============  =====================  =================================================================
    giants          noise-scale-fit        25 bins, M2 and MW, held-out judgement, 6 h pairs, bootstrapped
    giants-inject   noise-scale-fit        25 bins × 2 replicas under a known truth: MW's recovery
    quiet           quiet-noise-parts      8 G bins, every part, windows out, the refitted drift
    quiet-blue/     quiet-noise-parts      3 coarse G bins each, BP − RP < 1.0, 1.0–1.3, 1.3–1.8
    -mid/-red
    ==============  =====================  =================================================================

    6 jobs, 92 genx tasks of 1 core: the giants' 75 at 8 GB and 3 h (the prototype's: 41–65 min), the quiet stars' 17 at
    4 GB and 2 h (quiet-v1's: 5–33 min). Worst 259 core-hours, expected ~85; 50 tasks at once (genx's per-user cap),
    ~3 h of wall time. On ceph ~170 small files (~50 MB): each bin's JSON, and the giants' per-star npz.
    **Submit after dr4-quiet-refit-v2 has finished** (its ``unflagged/instrument.npz``; autoslurm has no dependency on
    another run). Reading (fixed before the data): MW over M2 on held-out log-likelihood in every bin, held-out Var u
    within 1 ± 0.1 at 1.8 h overall and within ± 0.15 in every σ quartile, the injections' ln v within their bootstrap;
    the quiet parts against quiet-v1's (the drift's change); the colour bins' κ, τ_o and ν within two bootstrap errors
    of one another in each G bin for the slow term to be carried to the giants unchanged (else a colour term)."""
    from gaia_asteroseismology.tasks import Run, Stage
    i = dr4_inputs.inputs_of(PAIRS_V1)
    genx = (lambda mem, time: {}) if local else (lambda mem, time: {**RES["summary"], "mem": mem, "time": time})
    small = {"max_stars": 300, "n_boot": 1} if local else {}
    giants = {"pairs": f"{PAIRS_V1}/short-lag", "from_count": 1 if local else TASKS, "thermometer": i["thermometer"],
              "hold_out_sky": "test", "forms": "M2,MW", "instrument": REFIT_INSTRUMENT, **small}
    quiet = {"epochs": QUIET_IDS, "flags": f"{QUIET_FLAGS}/merge", "instrument": REFIT_INSTRUMENT, "windows": "dr4-w1",
             **small}
    n_bins = 2 if local else NOISE_BINS
    n_g, n_c = len(NOISE_PARTS_G.split(",")) - 1, len(COLOUR_SPLIT_G.split(",")) - 1
    return Run(NOISE_REFIT, (
        Stage("giants", "noise-scale-fit", giants, count=n_bins, resources=genx("8G", REFIT_FIT_TIME)),
        Stage("giants-inject", "noise-scale-fit", {**giants, "inject": True}, count=n_bins * NOISE_REPLICAS,
              resources=genx("8G", REFIT_FIT_TIME)),
        Stage("quiet", "quiet-noise-parts", {**quiet, "g_edges": NOISE_PARTS_G}, count=1 if local else n_g,
              resources=genx("4G", NOISE_PARTS_RERUN_TIME)),
        *(Stage(f"quiet-{tag}", "quiet-noise-parts", {**quiet, "g_edges": COLOUR_SPLIT_G, "min_colour": lo,
                                                      "max_colour": hi},
                count=1 if local else n_c, resources=genx("4G", NOISE_PARTS_RERUN_TIME))
          for tag, lo, hi in COLOUR_SPLIT),
    ), description="Study 124: the noise model refitted in full: the giants' white part (MW) in all 25 G x colour "
                   "bins with injections, the quiet stars' parts by G on the windows-free drift, and by colour")


def noise_parts_rerun():
    """The quiet stage of ``NOISE_PARTS`` again for the four bins that hit their 1 h limit (2026-12-08; the giants and
    the other four bins completed): ``quiet-noise-parts`` with ``bins`` = NOISE_PARTS_RERUN_BINS, same options and
    seeds, so each bin is what v0 would have written. The task now writes its fit and check before the bootstrap and
    after each draw, so a timeout keeps what was done. Sized on the laptop with the fixes: G 11.25–11.6 at
    full size (4 000 stars, 1.09 M pairs) fits in 129 s and bootstraps in ~13 s a draw, 155 s with two draws (before,
    the two-term refits crawled to Nelder–Mead's cap); v0's cluster tasks ran 4–5× slower than the laptop, so ~25 min a
    bin; 2 h each."""
    from gaia_asteroseismology.tasks import Run, Stage
    bins = NOISE_PARTS_RERUN_BINS.split(",")
    return Run(NOISE_PARTS_RERUN, (
        Stage("quiet", "quiet-noise-parts", {"epochs": QUIET_IDS, "flags": f"{QUIET_FLAGS}/merge",
                                             "instrument": f"{QUIET_REFIT}/unflagged/instrument.npz",
                                             "g_edges": NOISE_PARTS_G, "bins": NOISE_PARTS_RERUN_BINS},
              count=len(bins), resources={**RES["summary"], "mem": "4G", "time": NOISE_PARTS_RERUN_TIME}),
    ), description="Study 124: the noise-parts prototype's quiet stage again for the four G bins that ran out of time")


NP_MODELS = (("reported", "Gaia's errors", 3), ("renormalised", "Renormalised", 2), ("white", "Ours, white only", 6),
             ("slow1", "Ours", 0))     # (key, label, plot_style colour)
NP_WORDS = ("A", "B", "C", "D", "E", "F", "G", "H")


def noise_parts_bins() -> list[dict]:
    """The quiet stars' eight bins: ``NOISE_PARTS_QUIET``'s (the common windows' epochs dropped) once fetched, else the
    prototype's (v0's four and the rerun's four, the windows' epochs in), each with its held-out check gaussianised
    (``noise_parts.gaussianised``): v0's bins ran before that check, so it is rebuilt from their stored fits on the same
    held-out pairs (``quiet_noise.bin_tables``, deterministic in the seed; checked against a rerun bin: the same pairs,
    var z within 0.001), cached in ``data/runs/NOISE_PARTS_RERUN/recheck/``."""
    from gaia_asteroseismology.tasks.quiet_noise import bin_tables, heldout_check
    runs = support.DATA / "runs"
    cache = runs / NOISE_PARTS_RERUN / "recheck"
    n_bins = len(NOISE_PARTS_G.split(",")) - 1
    v1 = sorted((runs / NOISE_PARTS_QUIET / "quiet").glob("bin_*.json"))
    if len(v1) == n_bins:
        return sorted((json.loads(f.read_text()) for f in v1), key=lambda r: r["bin"])
    out = []
    for run in (NOISE_PARTS, NOISE_PARTS_RERUN):
        for f in sorted((runs / run / "quiet").glob("bin_*.json")):
            r = json.loads(f.read_text())
            if "gaussianised" not in r["heldout"]["slow1"]:
                c = cache / f.name
                if not c.exists():
                    _, tab = bin_tables(runs / QUIET_IDS, runs / QUIET_FLAGS / "merge",
                                        runs / QUIET_REFIT / "unflagged" / "instrument.npz", *r["g_range"], r["bin"],
                                        windows="kept")      # as v0 ran: the common windows' epochs in
                    cache.mkdir(parents=True, exist_ok=True)
                    c.write_text(json.dumps(heldout_check(tab, r["parts"])[0], indent=1))
                r["heldout"] = json.loads(c.read_text())
            out.append(r)
    out.sort(key=lambda r: r["bin"])
    if [r["bin"] for r in out] != list(range(len(NOISE_PARTS_G.split(",")) - 1)):
        raise RuntimeError(f"bins {[r['bin'] for r in out]}: fetch both runs' quiet/")
    return out


def noise_parts_figures(write: bool = True) -> dict:
    """rnp01, rnp02: the noise-parts prototype read (DR4 book, "The calibration run"). The held-out var u (z mapped
    through each model's own distribution: 1 when calibrated) of the quiet stars' pairs under Gaia's published errors,
    the renormalised errors, our white part alone and our three parts; rnp01 against lag for a bright bin and the
    G ≈ 11 bin, rnp02 at 1.8 h and at 1–8 yr against G. With the giants' two bins (MW against M2, the error models by
    quartile of σ). Numbers ``rnp``."""
    import matplotlib.pyplot as plt
    bins = noise_parts_bins()
    edges = np.asarray(bins[0]["lag_edges"])
    mid = np.sqrt(edges[:-1] * edges[1:])

    def vu(r, m, k=None):
        v = np.array([np.nan if x is None else x for x in r["heldout"][m]["gaussianised"]["var_z"]])
        return v if k is None else v[k]

    gm = [np.mean(r["g_range"]) for r in bins]
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, b in zip(axes, (0, 3), strict=True):
            r = bins[b]
            for m, label, c in NP_MODELS:
                v = vu(r, m)
                ok = np.isfinite(v)
                ax.plot(mid[ok], v[ok], "o-", color=ps.COLOURS[c], label=label, ms=4)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Time between epochs [d]")
            ax.set_title(f"$G$ {r['g_range'][0]}--{r['g_range'][1]}")
        axes[0].set_ylabel("Held-out variance of $z$")
        axes[0].set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
        axes[0].legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.57))
        ps.save(fig, "rnp01_calibration_by_lag.pdf", write)
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), sharey=True)
        for ax, k, title in zip(axes, (0, len(mid) - 1), ("1.8 hours apart", "1--8 years apart"), strict=True):
            for m, label, c in NP_MODELS:
                if m == "white":
                    continue
                ax.plot(gm, [vu(r, m, k) for r in bins], "o-", color=ps.COLOURS[c], label=label, ms=4)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set_yscale("log")
            ax.set_xlabel("$G$ [mag]")
            ax.set_title(title)
        axes[0].set_ylabel("Held-out variance of $z$")
        axes[0].set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
        axes[0].legend(frameon=False, fontsize=9)
        ps.save(fig, "rnp02_calibration_by_magnitude.pdf", write)
    nums = {}
    allv = {m: np.array([vu(r, m) for r in bins]) for m, *_ in NP_MODELS}
    for m, w in (("reported", "Reported"), ("renormalised", "Renorm"), ("slow1", "Ours"), ("white", "White")):
        a = allv[m]
        nums[f"rnp{w}ShortLo"], nums[f"rnp{w}ShortHi"] = (f"{x:.2f}" for x in (np.nanmin(a[:, 0]), np.nanmax(a[:, 0])))
        nums[f"rnp{w}LongLo"], nums[f"rnp{w}LongHi"] = (f"{x:.2f}" for x in (np.nanmin(a[:, -1]), np.nanmax(a[:, -1])))
        nums[f"rnp{w}AllLo"], nums[f"rnp{w}AllHi"] = (f"{x:.2f}" for x in (np.nanmin(a), np.nanmax(a)))
    day = slice(4, 6)                                   # 0.3–3 d
    eleven = [i for i, r in enumerate(bins) if 11.0 <= r["g_range"][0] < 11.6]
    nums["rnpOursDayEleven"] = f"{np.nanmax(allv['slow1'][eleven][:, day]):.2f}"
    nums["rnpRenormDayEleven"] = f"{np.nanmax(allv['renormalised'][eleven][:, day]):.2f}"
    others = [i for i in range(len(bins)) if i not in eleven]
    nums["rnpOursOtherLo"] = f"{np.nanmin(allv['slow1'][others]):.2f}"
    nums["rnpOursOtherHi"] = f"{np.nanmax(allv['slow1'][others]):.2f}"
    th = [r["parts"]["slow1"] for r in bins]
    for key, w, sc, fmt in (("kappa", "Kappa", 1e3, ".2f"), ("ell", "Ell", 1, ".0f"), ("tau_o", "TauO", 1e3, ".2f"),
                            ("s", "S", 1, ".1f"), ("nu", "Nu", 1, ".1f")):
        v = np.array([t[key] * sc for t in th])
        keep = v[[i for i in others]] if key in ("kappa", "ell") else v
        nums[f"rnp{w}Lo"], nums[f"rnp{w}Hi"] = (f"{x:{fmt}}" for x in (keep.min(), keep.max()))
    nums["rnpSEleven"] = f"{max(th[i]['s'] for i in eleven):.1f}"
    for i, r in enumerate(bins):
        nums[f"rnpG{NP_WORDS[i]}"] = f"{r['g_range'][0]}--{r['g_range'][1]}"
    gi = sorted((support.DATA / "runs" / NOISE_PARTS / "giants").glob("bin_*.json"))
    for w, f in zip(("A", "B"), gi, strict=True):
        r = json.loads(f.read_text())
        fm = r["forms"]
        nums[f"rnpGiantG{w}"] = f"{r['g_range'][0]}--{r['g_range'][1]}"
        nums[f"rnpGiantLlGain{w}"] = f"{fm['MW']['heldout_ll'] - fm['M2']['heldout_ll']:.0f}"
        nums[f"rnpGiantMW{w}"] = f"{fm['MW']['c1']['all'][0]:.2f}"
        q = [x[0] for x in fm["MW"]["c1"]["sigma_quartile"][0]]
        nums[f"rnpGiantMWQLo{w}"], nums[f"rnpGiantMWQHi{w}"] = f"{min(q):.2f}", f"{max(q):.2f}"
        q = [x[0] for x in fm["M2"]["c1"]["sigma_quartile"][0]]
        nums[f"rnpGiantMtwoQLo{w}"], nums[f"rnpGiantMtwoQHi{w}"] = f"{min(q):.2f}", f"{max(q):.2f}"
        em = r["error_models"]
        nums[f"rnpGiantReported{w}"] = f"{em['reported']['var_z']:.2f}"
        nums[f"rnpGiantRenorm{w}"] = f"{em['renormalised']['var_z']:.2f}"
        q = [x[0] for x in em["renormalised"]["c1"]["sigma_quartile"][0]]
        nums[f"rnpGiantRenormQLo{w}"], nums[f"rnpGiantRenormQHi{w}"] = f"{q[0]:.2f}", f"{q[-1]:.2f}"
    inj = []
    for f in sorted((support.DATA / "runs" / NOISE_PARTS / "giants-inject").glob("bin_*.json")):
        r = json.loads(f.read_text())
        t = np.array(r["truth"]["ln_v"])
        mw = r["forms"]["MW"]
        diff = np.abs(np.array(mw["ln_v"]) - t)
        inj.append((np.max(diff / np.array(mw["ln_v_err"])), np.max(diff)))
    nums["rnpInjectMWMaxPull"] = f"{max(x[0] for x in inj):.1f}"
    nums["rnpInjectMWMaxDiff"] = f"{100 * max(x[1] for x in inj):.0f}"          # per cent in variance
    nums["rnpInjectN"] = str(len(inj))
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("rnp", nums)
    return nums


SIG_CLEAN = "dr4-campaign-v0/clean-quiet"          # the quiet stars' clean files (field of view, scan angle per epoch)
SIG_G = (11.1, 11.5)                               # the day-scale excess's core
SIG_CONTROLS = {"bright": (10.6, 10.9), "faint": (11.8, 12.2)}
SIG_LAGS = ((0.05, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, 3000.0))
SIG_FOV_G = tuple(np.round(np.arange(10.5, 12.55, 0.1), 2))


def _sig_star(t, y, sg, drift):
    """One star's epochs, time-sorted: residuals about the small-σ epochs' median (drift removed), and which epochs are
    large (σ over twice the star's median σ)."""
    o = np.argsort(t)
    t, y, sg = t[o], y[o] - drift(t[o], np.zeros(t.size, int)), sg[o]
    big = sg > 2 * np.median(sg)
    return o, t, y - np.median(y[~big]) if (~big).sum() > 10 else y - np.median(y), big


TAIL_LAGS = (("short", 0.0, 0.3), ("mid", 0.3, 30.0), ("long", 30.0, 1e4))   # lag groups [d]
TAIL_GAUSS = 0.0027                     # P(|z| > 3) for a unit Gaussian


def _tail_star(z, zc, a, b, n, groups):
    """One star's pairs (z over the pooled width of its lag group, and ``zc`` calibrated in σ too; epochs a < b of n):
    the counts of ``tail_sources`` per lag group (pairs, |z| > 3 pooled, calibrated, calibrated and scaled by the
    star's own robust width in the group; the pairs
    left when the outlier epochs' are dropped, and their |z| > 3 at the last step), and the outlier epochs."""
    zs = np.empty_like(zc)
    for g in np.unique(groups):
        sel = groups == g
        zs[sel] = zc[sel] / max(1.4826 * np.median(np.abs(zc[sel])), 1e-12)
    hit = np.abs(zs) > 3
    per = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    bad = np.bincount(a, hit, n) + np.bincount(b, hit, n)
    out = (per >= 10) & (bad > 0.5 * per)
    keep = ~(out[a] | out[b])
    rows = np.zeros((len(TAIL_LAGS), 6))
    for g in range(len(TAIL_LAGS)):
        sel = groups == g
        rows[g] = (sel.sum(), (np.abs(z[sel]) > 3).sum(), (np.abs(zc[sel]) > 3).sum(), hit[sel].sum(),
                   (sel & keep).sum(), (hit & sel & keep).sum())
    return rows, int(out.sum())


def _calibrate(stars, key, deciles: bool = True):
    """z divided by its pooled robust width (1.4826 median |z|) in each lag group, and with ``deciles`` in each decile
    of the predicted variance within it: the pooled model's dependence on σ corrected empirically, as a free curve in
    σ (MW) would."""
    z = np.concatenate([st[key] for st in stars])
    g = np.concatenate([st["grp"] for st in stars])
    v = np.concatenate([st["V"] for st in stars])
    width = np.ones(z.size)
    for k in np.unique(g):
        sel = np.flatnonzero(g == k)
        cell = (np.digitize(v[sel], np.quantile(v[sel], np.linspace(0.1, 0.9, 9))) if deciles
                else np.zeros(sel.size, int))
        w = np.array([1.4826 * np.median(np.abs(z[sel][cell == c])) for c in range(10)])
        width[sel] = w[cell]
    cuts = np.cumsum([0] + [st[key].size for st in stars])
    return [z[cuts[i]:cuts[i + 1]] / width[cuts[i]:cuts[i + 1]] for i in range(len(stars))]


def tail_sources(write: bool = True, max_stars: int = 1500) -> dict:
    """rtl01: where the quiet stars' heavy-tailed pairs come from (Alexandre, 2026-12-07: "if we use a student-t
    likelihood for the pairs, do we actually get to use a Gaussian likelihood for the real data?"). The held-out half of
    each of the eight bins (``quiet_noise.bin_tables``' hash, its unflagged stars, BP − RP < 1.8, the held-out sky out,
    the common windows dropped), at most ``max_stars`` stars, every pair of each star, z under the bin's fitted parts
    (the prototype's one-slow-term fit, ``noise_parts_bins``). The tails are measured against the core: P(|z/w| > 3)
    over a Gaussian's 0.27 %, w a robust width (1.4826 median |z|), so a Gaussian of any variance reads 1 and only the
    shape counts. By lag group, after four cumulative steps that each narrow the set w is measured on: (1) pooled, w per
    lag group; (2) calibrated in σ: w per decile of the predicted variance (``_calibrate``; a wrong dependence on σ, which MW would fix); (3) each star's own
    width in the group (a variance per star the pooled model lacks); (4) the pairs of outlier epochs dropped, an epoch
    being an outlier when over half of its (≥ 10) pairs have |z| > 3 at step 3, about 4σ off by itself (the likelihood's
    Cauchy component takes those). What is left is noise heavy-tailed epoch by epoch. The same steps on a Gaussian null:
    each star's epochs drawn white with variance s σ² + j² (the bin's parts) at its own times and errors, so the steps'
    own effect (a width measured from a few dozen pairs) is the null's. Numbers ``rtail``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import noise_parts as npt
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.stars.quality_flags import binary_or_blend
    from gaia_asteroseismology.tasks.quiet_noise import MAX_COLOUR
    from gaia_asteroseismology.validation.held_out_sky import leave_out
    runs = support.DATA / "runs"
    drift = InstrumentFit.from_npz(runs / QUIET_REFIT / "unflagged" / "instrument.npz").drift_curve()
    f = QuietEpochs()
    sid, G, C = np.asarray(f["source_id"], np.int64), f["G"], f["bp_rp"]
    fl = binary_or_blend(sid, runs / QUIET_FLAGS / "merge")
    half = (sid.astype(np.uint64) * np.uint64(2654435761) >> np.uint64(20)) & np.uint64(1)
    ok = ~leave_out(sid, "test") & fl["matched"] & ~fl["flagged"] & (C < MAX_COLOUR) & (half == 1)
    rng = np.random.default_rng(11)
    edges = [x[1] for x in TAIL_LAGS[1:]]
    res = []
    for r in noise_parts_bins():
        th = r["parts"]["slow1"]
        lo, hi = r["g_range"]
        pool = np.flatnonzero(ok & (G >= lo) & (G < hi))
        idx = np.sort(rng.choice(pool, min(max_stars, pool.size), replace=False))
        Y, S, M, T = (f[key][idx] for key in ("y", "sigma", "mask", "t"))
        stars = []
        for k in range(idx.size):
            mk = M[k]
            if mk.sum() < 30:
                continue
            o = np.argsort(T[k][mk])
            t, sg = T[k][mk][o], S[k][mk][o]
            y = Y[k][mk][o] - drift(t, np.zeros(t.size, int))
            fv = npt.fields(t)
            a, b = np.triu_indices(t.size, 1)
            lag = t[b] - t[a]
            known = (fv[a] > 0) & (fv[b] > 0)
            p = np.where(known, (fv[a] != fv[b]).astype(float), 0.5)
            V = npt.variance(th, sg[a] ** 2 + sg[b] ** 2, lag, p)
            w = th["s"] * sg ** 2 + th["j"] ** 2
            e = rng.normal(0.0, np.sqrt(w))
            stars.append({"n": t.size, "a": a, "b": b, "grp": np.digitize(lag, edges), "V": V,
                          "data": (y[b] - y[a]) / np.sqrt(V), "null": (e[b] - e[a]) / np.sqrt(w[a] + w[b])})
        acc = {"data": np.zeros((len(TAIL_LAGS), 6)), "null": np.zeros((len(TAIL_LAGS), 6))}
        n_out = {"data": 0, "null": 0}
        for key in acc:
            for st, zp, zc in zip(stars, _calibrate(stars, key, False), _calibrate(stars, key), strict=True):
                rows, no = _tail_star(zp, zc, st["a"], st["b"], st["n"], st["grp"])
                acc[key] += rows
                n_out[key] += no
        n_ep = sum(st["n"] for st in stars)
        ratio = {key: (v[:, [1, 2, 3, 5]] / v[:, [0, 0, 0, 4]] / TAIL_GAUSS) for key, v in acc.items()}
        res.append({"g_range": [lo, hi], "stars": len(stars), "epochs": n_ep, "outlier_share": n_out["data"] / n_ep,
                    "outlier_share_null": n_out["null"] / n_ep, "pairs": acc["data"][:, 0].tolist(),
                    "data": ratio["data"].tolist(), "null": ratio["null"].tolist()})
        print(lo, hi, "outlier epochs %.2f %%" % (100 * n_out["data"] / n_ep), {key: np.round(v, 2).tolist()
                                                                       for key, v in ratio.items()}, flush=True)
    out_dir = runs / "dr4-renormalisation-test-local"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tail_sources.json").write_text(json.dumps(res, indent=1))
    if not write:
        return {"bins": res}
    gm = np.array([np.mean(r["g_range"]) for r in res])
    D, N = np.array([r["data"] for r in res]), np.array([r["null"] for r in res])   # (bin, lag group, step)
    labels = ("Pooled", "Calibrated in $\\sigma$", "+ each star's own width", "+ outlier epochs dropped")
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH), sharey=True)
        for ax, g, title in zip(axes, (0, 2), ("Pairs under 7 hours apart", "Pairs over a month apart"), strict=True):
            for step, c in zip(range(4), (0, 1, 2, 3), strict=True):
                ax.plot(gm, D[:, g, step], "o-", color=ps.COLOURS[c], label=labels[step], ms=4)
            ax.plot(gm, N[:, g, 3], "k--", lw=1, label="Gaussian noise, every step")
            ax.axhline(1, color="grey", lw=0.8)
            ax.set_xlabel(r"$G$ [mag]")
            ax.set_title(title)
        axes[0].set_ylabel(r"Pairs beyond $3\sigma$ / Gaussian")
        axes[0].legend(fontsize="small", loc="upper left")
        axes[0].set_ylim(0, 14)
        ps.save(fig, "rtl01_tail_sources.pdf", write)
    rng_of = lambda a: (f"{np.min(a):.1f}", f"{np.max(a):.1f}")       # noqa: E731
    nums = {}
    for g, gname in ((0, "Short"), (2, "Long")):
        for step, sname in enumerate(("Pooled", "Sigma", "Star", "Clean")):
            nums[f"rtail{sname}{gname}Lo"], nums[f"rtail{sname}{gname}Hi"] = rng_of(D[:, g, step])
        nums[f"rtailNull{gname}Lo"], nums[f"rtailNull{gname}Hi"] = rng_of(N[:, g, 3])
    nus = np.array([4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100])
    mc = np.random.default_rng(0)
    ref = []
    for nu in nus:          # a pair of Student-t epochs: its tail share beyond 3 core widths, over a Gaussian's
        d = mc.standard_t(nu, 2_000_000) - mc.standard_t(nu, 2_000_000)
        ref.append(np.mean(np.abs(d) > 3 * 1.4826 * np.median(np.abs(d))) / TAIL_GAUSS)
    nu_of = lambda x: np.exp(np.interp(-np.log(x), -np.log(ref), np.log(nus)))      # noqa: E731
    for g, gname in ((0, "Short"), (2, "Long")):
        nu_g = nu_of(D[:, g, 3] / N[:, g, 3])          # the data's excess over the null at the last step
        nums[f"rtailNu{gname}Lo"], nums[f"rtailNu{gname}Hi"] = f"{nu_g.min():.0f}", f"{nu_g.max():.0f}"
        for r, v in zip(res, nu_g, strict=True):
            r.setdefault("nu_equivalent", {})[gname.lower()] = float(v)
    pooled = nu_of(D[:, :, 0].min(axis=1)), nu_of(D[:, :, 0].max(axis=1))
    nums["rtailNuPooledLo"], nums["rtailNuPooledHi"] = f"{pooled[1].min():.0f}", f"{pooled[0].max():.0f}"
    (out_dir / "tail_sources.json").write_text(json.dumps(res, indent=1))
    out = np.array([r["outlier_share"] for r in res]) * 100
    nums["rtailOutlierLo"], nums["rtailOutlierHi"] = f"{out.min():.2f}", f"{out.max():.2f}"
    nums["rtailOutlierNull"] = f"{100 * max(r['outlier_share_null'] for r in res):.3f}"
    nums["rtailStars"] = f"{max_stars:,}".replace(",", "\\,")
    support.replace_numbers("rtail", nums)
    return {"bins": res, "numbers": nums}


def sigma_term_diagnostics(write: bool = True) -> dict:
    """rsg01: what the day-scale excess at G ≈ 11 is made of (PLAN T1.30 (i.1); DR4 book, "The day scale at G ≈ 11").
    Quiet stars (unflagged, BP − RP < 1.8, held-out sky out, the drift removed); an epoch is large when its σ is over
    twice its star's median. (a) Level or scatter: the residuals' covariance E[r_a r_b] by lag for two large epochs,
    one of each, and two small, in SIG_G and the controls. (b) Runs: P(large | the other epoch large)/P(large) by lag,
    the share of a star's runs of large epochs with the same sign, and the large epochs' mean shift. (c) From the clean
    files (true field of view per epoch): P(large) by field of view against G; the large epochs per day across stars (one
    per star and day) over the binomial spread; and whether different stars' large epochs step together on the same day
    and field of view (cross-star covariance against each star moved by its own random number of days, 30 draws).
    Numbers ``rsig``."""
    import h5py
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.observations.common_dimming import in_common_windows
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.stars.quality_flags import binary_or_blend
    from gaia_asteroseismology.validation.held_out_sky import leave_out
    runs = support.DATA / "runs"
    drift = InstrumentFit.from_npz(runs / QUIET_REFIT / "unflagged" / "instrument.npz").drift_curve()
    f = QuietEpochs()
    sid, G, C = f["source_id"], f["G"], f["bp_rp"]
    fl = binary_or_blend(sid, runs / QUIET_FLAGS / "merge")
    ok = ~leave_out(sid, "test") & fl["matched"] & ~fl["flagged"] & (C < 1.8)
    rng = np.random.default_rng(5)
    groups = {"core": SIG_G, **SIG_CONTROLS}
    lagres = {}
    for name, (lo, hi) in groups.items():
        pool = np.flatnonzero(ok & (G >= lo) & (G < hi))
        idx = np.sort(rng.choice(pool, min(3000, pool.size), replace=False))
        cov = {k: np.zeros((len(SIG_LAGS), 2)) for k in ("LL", "LS", "SS")}
        cond = np.zeros((len(SIG_LAGS), 2))
        p_large, same, shift = [], [0, 0], []
        Y, S, M, T = (f[key][idx] for key in ("y", "sigma", "mask", "t"))     # one read per group
        for k in range(idx.size):
            mk = M[k]
            if mk.sum() < 30:
                continue
            _, t, r, big = _sig_star(T[k][mk], Y[k][mk], S[k][mk], drift)
            p_large.append(big.mean())
            if big.sum() >= 3 and (~big).sum() >= 10:
                shift.append(np.mean(r[big]) / np.std(r[~big]))
            a, b = np.triu_indices(t.size, 1)
            lag = t[b] - t[a]
            li = np.digitize(lag, [x[0] for x in SIG_LAGS[1:]])
            pr = r[a] * r[b]
            nl = len(SIG_LAGS)
            for key, sel in (("LL", big[a] & big[b]), ("LS", big[a] ^ big[b]), ("SS", ~big[a] & ~big[b])):
                cov[key][:, 0] += np.bincount(li[sel], pr[sel], nl)
                cov[key][:, 1] += np.bincount(li[sel], minlength=nl)
            cond[:, 0] += np.bincount(li[big[a] & big[b]], minlength=nl)
            cond[:, 1] += np.bincount(li[big[a]], minlength=nl)
            edges = np.diff(np.r_[0, big.astype(int), 0])
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            sg = np.array([np.sign(np.mean(r[s0:e0])) for s0, e0 in zip(starts, ends, strict=True) if e0 - s0 >= 2])
            if sg.size >= 2:
                same[0] += int((sg[:, None] == sg[None, :])[np.triu_indices(sg.size, 1)].sum())
                same[1] += sg.size * (sg.size - 1) // 2
        p = float(np.mean(p_large))
        lagres[name] = {"cov": {k: (1e6 * v[:, 0] / np.maximum(v[:, 1], 1)).tolist() for k, v in cov.items()},
                        "cond": (cond[:, 0] / np.maximum(cond[:, 1], 1) / p).tolist(), "p_large": p,
                        "same_sign": same[0] / max(same[1], 1), "shift": float(np.mean(shift))}
    # (c) the clean files
    fov_counts = np.zeros((len(SIG_FOV_G) - 1, 2, 2))
    cells = {name: [] for name in groups}
    for path in sorted((runs / SIG_CLEAN).glob("clean_*.h5")):
        with h5py.File(path) as h:
            src = {k: h[f"sources/{k}"][()] for k in ("source_id", "start", "count", "G", "bp_rp")}
            lc = {k: h[f"lightcurves/{k}"][()] for k in ("time", "value", "error", "band", "fov", "flag")}
        s_id = src["source_id"]
        fq = binary_or_blend(s_id, runs / QUIET_FLAGS / "merge")
        good = ~leave_out(s_id, "test") & fq["matched"] & ~fq["flagged"] & (src["bp_rp"] < 1.8)
        for k in np.flatnonzero(good & (src["G"] >= SIG_FOV_G[0]) & (src["G"] < SIG_FOV_G[-1])):
            s = slice(src["start"][k], src["start"][k] + src["count"][k])
            g = (lc["band"][s] == 0) & ((lc["flag"][s] & 1) == 0) & ~in_common_windows(lc["time"][s])
            if g.sum() < 30:
                continue
            v = lc["value"][s][g]
            o, t, r, big = _sig_star(lc["time"][s][g], v / np.median(v) - 1, lc["error"][s][g] / np.median(v), drift)
            fov = lc["fov"][s][g][o]
            gb = np.searchsorted(SIG_FOV_G, src["G"][k], side="right") - 1
            for j, fv in enumerate((1, 2)):
                fov_counts[gb, j] += [big[fov == fv].sum(), (fov == fv).sum()]
            for name, (lo, hi) in groups.items():
                if lo <= src["G"][k] < hi:
                    cells[name].append(np.column_stack([np.full(t.size, float(s_id[k] % 2**52)),
                                                        np.floor(t), fov, big, 1e3 * r]))

    def cross(a):
        key = a[:, 1] * 10 + a[:, 2]
        o = np.lexsort((a[:, 0], key))
        a, key = a[o], key[o]
        first = np.r_[True, (key[1:] != key[:-1]) | (a[1:, 0] != a[:-1, 0])]
        a, key = a[first], key[first]
        _, start, cnt = np.unique(key, return_index=True, return_counts=True)
        num = den = 0.0
        for s0, c in zip(start, cnt, strict=True):
            if c > 1:
                rr = a[s0:s0 + c, 4]
                num += rr.sum() ** 2 - (rr ** 2).sum()
                den += c * (c - 1)
        return num / den

    crossres = {}
    for name, rows in cells.items():
        A = np.vstack(rows)
        big = A[A[:, 3] == 1]
        stars, inv = np.unique(big[:, 0], return_inverse=True)
        null = []
        for _ in range(30):
            b = big.copy()
            b[:, 1] = b[:, 1] + rng.integers(-400, 400, stars.size)[inv]
            null.append(cross(b))
        sd = np.unique(A[:, :2], axis=0)                                 # (star, day) seen
        sdl = np.unique(A[A[:, 3] == 1][:, :2], axis=0)                  # (star, day) with a large epoch
        days, n_seen = np.unique(sd[:, 1], return_counts=True)
        n_large = np.zeros(days.size)
        dl, cl = np.unique(sdl[:, 1], return_counts=True)
        n_large[np.searchsorted(days, dl)] = cl
        dd = np.column_stack([n_large, n_seen])[n_seen >= 10]
        q = np.mean(dd[:, 0] / dd[:, 1])
        crossres[name] = {"cross": cross(big), "null": float(np.mean(null)), "null_sd": float(np.std(null)),
                          "within": float(np.var(big[:, 4])), "stars": int(np.unique(A[:, 0]).size),
                          "day_over": float(np.var(dd[:, 0] / dd[:, 1]) / np.mean(q * (1 - q) / dd[:, 1]))}
    gm = 0.5 * (np.array(SIG_FOV_G[:-1]) + np.array(SIG_FOV_G[1:]))
    pf = fov_counts[:, :, 0] / np.maximum(fov_counts[:, :, 1], 1)
    lag_mid = [np.sqrt(a * b) for a, b in SIG_LAGS]
    with ps.style():
        fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0))
        ax = axes[0]
        for key, label, c in (("LL", "Both large", 3), ("LS", "One large", 2), ("SS", "Both small", 0)):
            v = np.array(lagres["core"]["cov"][key])
            ax.plot(lag_mid, np.clip(v, 0.05, None), "o-", color=ps.COLOURS[c], label=label, ms=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time between epochs [d]")
        ax.set_ylabel(r"Shared residual [ppt$^2$]")
        ax.set_title(f"$G$ {SIG_G[0]}--{SIG_G[1]}")
        ax.legend(frameon=False, fontsize=9)
        ax = axes[1]
        for j, (label, c) in enumerate((("Preceding field", 0), ("Following field", 3))):
            ax.plot(gm, 100 * pf[:, j], "o-", color=ps.COLOURS[c], label=label, ms=4)
        ax.set_xlabel("$G$ [mag]")
        ax.set_ylabel(r"Large-$\sigma$ epochs [\%]")
        ax.legend(frameon=False, fontsize=9)
        ps.save(fig, "rsg01_day_scale_anatomy.pdf", write)
    core, cr = lagres["core"], crossres["core"]
    ll = np.array(core["cov"]["LL"])
    w = slice(1, 6)                                                     # 0.1–30 d: the e-folding time of the shared part
    slope = np.polyfit(np.array(lag_mid)[w], np.log(np.clip(ll[w], 1e-3, None)), 1)[0]
    i_core = [i for i, x in enumerate(gm) if SIG_G[0] <= x < SIG_G[1]]
    nums = {"rsigCovLLDay": f"{max(ll[2], ll[3]):.0f}", "rsigCovLLHours": f"{ll[0]:.0f}",
            "rsigCovLLLong": f"{ll[-1]:.1f}", "rsigCovSSDay": f"{max(core['cov']['SS'][2], core['cov']['SS'][3]):.1f}",
            "rsigEll": f"{-1 / slope:.0f}", "rsigCondDay": f"{max(core['cond'][2], core['cond'][3]):.1f}",
            "rsigCondLong": f"{core['cond'][-1]:.1f}", "rsigSameSign": f"{100 * core['same_sign']:.0f}",
            "rsigShiftBright": f"{lagres['bright']['shift']:.1f}", "rsigShiftCore": f"{core['shift']:.1f}",
            "rsigPLarge": f"{100 * core['p_large']:.0f}",
            "rsigFovPre": f"{100 * np.mean(pf[i_core, 0]):.0f}", "rsigFovFol": f"{100 * np.mean(pf[i_core, 1]):.0f}",
            "rsigFovRatioLo": f"{np.nanmin(pf[:, 1] / pf[:, 0]):.1f}", "rsigFovRatioHi": f"{np.nanmax(pf[:, 1] / pf[:, 0]):.1f}",
            "rsigDayOver": f"{cr['day_over']:.1f}", "rsigDayOverBright": f"{crossres['bright']['day_over']:.1f}",
            "rsigDayOverFaint": f"{crossres['faint']['day_over']:.1f}",
            "rsigCross": f"{cr['cross']:.1f}", "rsigCrossNull": f"{cr['null']:.1f}", "rsigCrossNullSd": f"{cr['null_sd']:.1f}",
            "rsigCrossExcess": f"{cr['cross'] - cr['null']:.1f}", "rsigStars": str(cr["stars"])}
    print(json.dumps(nums, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cov"} for k, v in lagres.items()}, indent=1))
    print(json.dumps(crossres, indent=1))
    if write:
        (runs / RENORM_TEST / "sigma_term.json").write_text(json.dumps({"lags": lagres, "cross": crossres,
                                                                         "fov": pf.tolist(), "g": gm.tolist()}))
        support.replace_numbers("rsig", nums)
    return nums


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


EXTINCTION_RUN = "dr4-short-lag-extinction-v0"   # experiment 2 (2026-12-07)
BC_GRID = "data/bc_marcs"                        # MARCS's tables on ceph (study 83's)


def extinction_run(local: bool = False):
    """Experiment 2 (``EXTINCTION_RUN``; ``STUDY124_RUN=extinction``; Alexandre, 2026-12-07: "run the extinction
    split", "that should be running on the cluster"): is the giants' rise of white noise with colour the instrument's
    (it follows the observed G and BP − RP) or the stars' (their intrinsic colour)? From ``dr4-short-lag-v2``'s shards
    without DR4's held-out sky, each (G, colour) bin's stars in three thirds of A₀ (thermometer v5), j at both lags and
    j(0) in each, with each third's median E(BP − RP) for the stars' own spectra (MARCS), intrinsic colour, observed
    colour and ℓ (``tasks.short_lag.fit_by_extinction``). At fixed observed colour a dustier star is intrinsically
    bluer: no change across the thirds, the instrument's; the change the colour trend predicts, the stars'."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(EXTINCTION_RUN, (
        Stage("extinction", "short-lag-luminosity",
              {"from_dir": f"{PAIRS_V1}/short-lag", "from_count": 1 if local else TASKS,
               "thermometer": dr4_inputs.inputs_of(EXTINCTION_RUN)["thermometer"], "hold_out_sky": "test",
               "split": "a0", "bc_grid": BC_GRID},
              # measured on the laptop (2026-12-07): 1 shard 46 s, 0.50 GB; 4 shards 224 s, 0.76 GB, so all 32
              # ~30 min and ~3.2 GB at peak
              resources={} if local else {**RES["short-lag"], "mem": "8G", "time": "02:00:00"}),
    ), description="Study 124, experiment 2: the giants' white noise by extinction at fixed G and colour (the "
                   "instrument the same, the stars' intrinsic colour not)")


EXTINCTION_ROW = 1                     # gwn10's G bin, 9.5–10.8: every colour measured, j(0) from 0.4 to 5.5 ppt


def extinction_figure(write: bool = True) -> dict:
    """gwn10: experiment 2 (``extinction_run``, fetched), in one G bin (``EXTINCTION_ROW``): each colour bin's three
    thirds by A₀, j(0) against the observed BP − RP (left) and against the intrinsic (BP − RP)₀ (right), the grey line
    through the least dusty thirds at each panel's colour, a thin line joining each bin's thirds. If the noise is the instrument's the thirds
    sit on one curve on the left and the dusty ones stand above it on the right (bluer, as noisy); if the stars', the
    reverse. Numbers ``gwx`` over every bin: the change from the least to the most dusty third measured and as the
    stars' intrinsic colour predicts (S_c Δ(BP − RP)₀, S_c the across-bin slope at fixed G), the slope through the origin
    of one on the other (1 the stars', 0 the instrument's), the medians of each shift, and j at each lag alone."""
    import matplotlib.pyplot as plt
    with np.load(support.DATA / "runs" / EXTINCTION_RUN / "extinction" / "short_lag_extinction.npz") as z:
        t = dict(z)
    ln_j = np.log(np.where(t["j0"] > 0, t["j0"], np.nan))
    with np.errstate(all="ignore"):
        level = np.nanmean(ln_j, axis=2)                   # each bin's mean ln j(0)
    col = np.nanmean(t["colour"], axis=2)
    nG, nC = level.shape
    s_c = np.full((nG, nC), np.nan)
    for gi in range(nG):
        ok = np.isfinite(level[gi]) & np.isfinite(col[gi])
        if ok.sum() >= 2:
            s_c[gi, ok] = np.gradient(level[gi, ok], col[gi, ok])
    meas = ln_j[:, :, -1] - ln_j[:, :, 0]
    d_c0 = t["c0"][:, :, -1] - t["c0"][:, :, 0]
    pred = s_c * d_c0
    d_a0 = t["a0"][:, :, -1] - t["a0"][:, :, 0]
    d_ell = t["ell_star"][:, :, -1] - t["ell_star"][:, :, 0]
    js = np.log(t["j_short"])
    meas_short = js[:, :, -1] - js[:, :, 0]
    ok = np.isfinite(meas) & np.isfinite(pred)
    gi = EXTINCTION_ROW
    shades = ("#f2c48d", "#c8742c", "#5c2a0b")              # least to most dusty third
    words = ("least dusty third", "middle third", "most dusty third")
    j_ppt = 1e3 * t["j0"][gi]
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.25 * ps.WIDTH, 0.55 * ps.WIDTH), sharey=True)
        for ax, xs, title in ((axs[0], t["colour"][gi], "Against the colour Gaia sees"),
                              (axs[1], t["c0"][gi], "Against the star's own colour")):
            keep = np.isfinite(j_ppt[:, 0])
            ax.plot(xs[keep, 0], j_ppt[keep, 0], "-", color="0.6", lw=2, zorder=0)
            for ci in np.flatnonzero(keep):
                ax.plot(xs[ci], j_ppt[ci], "-", color="0.75", lw=1, zorder=1)
            for k in range(3):
                ax.plot(xs[keep, k], j_ppt[keep, k], "o", ms=9, color=shades[k], mec="k", mew=0.5, label=words[k],
                        zorder=2)
            ax.set_yscale("log")
            ax.set_yticks([0.5, 1, 2, 5])
            ax.set_yticklabels(["0.5", "1", "2", "5"])
            ax.minorticks_off()
            ax.set_title(title)
        axs[0].set_xlabel("Observed $BP-RP$ [mag]")
        axs[1].set_xlabel("Intrinsic $(BP-RP)_0$ [mag]")
        axs[0].set_ylabel("Extra white noise $j(0)$ [ppt]")
        axs[0].legend(frameon=False, loc="upper left")
        ps.save(fig, "gwn10_white_noise_by_extinction.pdf", write)
    x, y = pred[ok], meas[ok]
    slope = float(np.sum(x * y) / np.sum(x * x))           # through the origin: 1 the stars', 0 the instrument's
    nums = {"gwxBins": str(int(ok.sum())), "gwxStars": f"{int(np.nansum(t['stars'])):,}".replace(",", "\\,"),
            "gwxSlope": f"{slope:.2f}", "gwxMeasMedian": f"{np.median(y):+.2f}",
            "gwxPredMedian": f"{np.median(x):+.2f}", "gwxDcMedian": f"{np.median(d_c0[ok]):+.2f}",
            "gwxDaMedian": f"{np.median(d_a0[ok]):.2f}", "gwxDellMedian": f"{np.median(d_ell[ok]):+.2f}",
            "gwxShortMedian": f"{np.nanmedian(meas_short[ok]):+.2f}",
            "gwxNextMedian": f"{np.nanmedian((np.log(t['j_next'][:, :, -1]) - np.log(t['j_next'][:, :, 0]))[ok]):+.2f}",
            "gwxPerThird": f"{np.nanmedian(t['stars']):,.0f}".replace(",", "\\,"),
            "gwxMeasLo": f"{y.min():+.2f}", "gwxMeasHi": f"{y.max():+.2f}",
            "gwxPredLo": f"{x.min():+.2f}", "gwxPredHi": f"{x.max():+.2f}",
            "gwxScMedian": f"{np.nanmedian(s_c[ok]):.2f}",
            "gwxPositive": str(int(np.sum(y > 0))),
            "gwxCloser": str(int(np.sum(np.abs(y - x) < np.abs(y))))}
    nums = _signed(nums)
    print(json.dumps(nums, indent=1))
    print("measured", np.round(meas, 2), "\npredicted", np.round(pred, 2), "\nd_c0", np.round(d_c0, 2),
          "\nd_a0", np.round(d_a0, 2), "\nd_ell", np.round(d_ell, 2), "\nshort", np.round(meas_short, 2))
    if write:
        support.replace_numbers("gwx", nums)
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

    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.validation.held_out_sky import fold_by_sky, held_out_by_sky
    with np.load(support.DATA / "runs" / "dr4-thermometer-v5" / "slim" / "thermometer.npz") as z:
        th = {k: z[k] for k in ("source_id", "ell", "teff", "status")}
    with np.load(support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz") as z:
        G = z["phot_g_mean_mag"]
    band = (th["status"] == 0) & ps.t1_inside(th["teff"], th["ell"]) & T1.in_g(G)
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


def _giants_sky():
    """What gwn07 and gwn08 share: the giants' measured sky (``giants_sky_noise``), each giant's reported σ, pair weights,
    level-4 pixels with at least ``SKY_MIN_STARS`` giants, the inner plane (|b| < 10°, |ℓ| < 30°) and |b| > 20°."""
    import glob

    import astropy.units as u
    from astropy.coordinates import SkyCoord

    from gaia_asteroseismology.validation.held_out_sky import healpix_nested_radec
    o = giants_sky_noise()
    sid, w = o["source_id"].astype(np.int64), o["n"].astype(float)
    sig_id, sig = [], []
    for path in sorted(glob.glob(str(support.DATA / "runs" / "dr4-short-lag-v2" / "short-lag" / "short_lag_*.npz"))):
        with np.load(path) as z:
            sig_id.append(z["source_id"])
            sig.append(z["sigma"])
    sig_id, sig = np.concatenate(sig_id), np.concatenate(sig)
    order = np.argsort(sig_id)
    n_pix = 12 * 4**SKY_LEVEL
    pix = (sid // ps.GAIA_ID_SHIFT) >> (2 * (12 - SKY_LEVEL))
    ra, dec = healpix_nested_radec(sid // ps.GAIA_ID_SHIFT, 12)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = (g.l.deg + 180) % 360 - 180, g.b.deg
    return {**o, "sid": sid, "w": w, "sigma": sig[order][np.searchsorted(sig_id[order], sid)], "pix": pix,
            "n_pix": n_pix, "W": np.bincount(pix, w, n_pix), "good": np.bincount(pix, minlength=n_pix) >= SKY_MIN_STARS,
            "inner": (np.abs(b) < 10) & (np.abs(l) < 30), "high": np.abs(b) > 20}


def _pixel_mean(k, v):
    return np.where(k["good"], np.bincount(k["pix"], k["w"] * v, k["n_pix"]) / np.maximum(k["W"], 1e-12), np.nan)


def _inner_excess(k, v):
    """The inner plane against |b| > 20°, pair-weighted, in per cent."""
    w, inner, high = k["w"], k["inner"], k["high"]
    return 100 * (np.average(v[inner], weights=w[inner]) / np.average(v[high], weights=w[high]) - 1)


def _quiet_term(k, fit):
    """Per giant, 1 + (j_q² − ⟨j_q²⟩_cell) / (m_cell σ²): an instrument's quiet-star sky term (its jitter j_q = j₀ e^η,
    the cell mean removed) over the giant's measured variance (gwn07's right panel)."""
    jq2 = fit.jitter(k["sid"], k["G"], k["bp_rp"]) ** 2
    cell = k["cell"]
    mean_j = np.array([np.mean(jq2[cell == c]) if np.any(cell == c) else np.nan for c in range(25)])
    return 1.0 + (jq2 - mean_j[cell]) / (k["cell_mean"][cell] * k["sigma"] ** 2)


def giants_vs_quiet_figure(write: bool = True) -> dict:
    """gwn07: the giants' own white noise on the sky beside what the quiet stars' sky term would impose on them (the
    design note's "The giants' own sky map"; Alexandre, 2026-12-06: "put the sky maps ... in the book"). Left, per
    level-4 pixel, the pair-weighted mean of the giants' variance relative to their (G, colour) cell
    (``giants_sky_noise``); right, for the same giants, 1 + (j_q² − ⟨j_q²⟩_cell) / (m_cell σ²), the quiet stars' term
    (``INSTRUMENT``'s jitter j_q = j₀ e^η, its cell mean removed) over each giant's measured variance, m_cell the cell's
    pair-weighted mean and σ the giant's reported error. Numbers ``gwq``: the two maps' rank correlation over pixels, and the inner
    plane (|b| < 10°, |ℓ| < 30°) against |b| > 20° in each."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    k = _giants_sky()
    quiet = _quiet_term(k, InstrumentFit.from_npz(support.DATA / "runs" / INSTRUMENT))
    giants_map, quiet_map = _pixel_mean(k, k["x"]), _pixel_mean(k, quiet)
    good = k["good"]
    rho = spearmanr(giants_map[good], quiet_map[good])[0]
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        kw = dict(cmap="RdBu_r", centre=1.0, vmin=0.7, vmax=1.3)
        ps.sky_map(fig, 121, giants_map, "Relative white-noise variance", title="Giants, measured", **kw)
        ps.sky_map(fig, 122, quiet_map, "Relative white-noise variance", title="Quiet stars' sky term",
                   latitude_label=False, **kw)
        ps.save(fig, "gwn07_giants_vs_quiet_sky.pdf", write)
    return {"gwqGiants": f"{int(k['sid'].size):,}".replace(",", r"\,"), "gwqRho": f"{rho:.2f}",
            "gwqInnerGiants": f"{_inner_excess(k, k['x']):+.1f}", "gwqInnerQuiet": f"{_inner_excess(k, quiet):+.1f}",
            "gwqPixels": str(int(good.sum()))}


QUIET_REFIT = "dr4-quiet-refit-v0"        # the quiet stars' refits, all and unflagged (cluster, 2026-12-07; data)
QUIET_G_EDGES = (7.5, 8.5, 9.5, 10.5, 10.8, 11.6, 12.5, 13.5)   # as bright-v0's refit (study 83's INSTRUMENT_G_EDGES)


def quiet_flags(root=None) -> dict:
    """The quiet stars' binary and blend flags from ``dr4-quiet-flags-v0``'s merge (``quality_flags.binary_or_blend``,
    the rule the giants' +3.3 % used), for every star of ``QUIET_IDS`` in its order."""
    from gaia_asteroseismology.stars.quality_flags import binary_or_blend
    with np.load(support.DATA / "runs" / QUIET_IDS) as z:
        sid = z["source_id"].astype(np.int64)
    return binary_or_blend(sid, root or support.DATA / "runs" / QUIET_FLAGS / "merge")


def quiet_refit(which: str = "unflagged", stars: int = 0, seed: int = 0, iterations: int = 4) -> Path:
    """The quiet stars' instrument refitted on the laptop as bright-v0's refit was (``instrument-fit`` with
    ``--star-excess``, ``QUIET_G_EDGES``, drift bins of 30 d, the whole sky; no scale check): ``which`` = ``all`` (the
    control: today's code on the same stars, against ``INSTRUMENT``) or ``unflagged`` (without ``quiet_flags``'
    binaries and blends). ``stars`` > 0: a random subset of that many, to time it. Writes ``instrument.npz`` and
    ``summary.json`` under ``data/runs/QUIET_REFIT/<which>[-<stars>]/``."""
    import json
    import time
    from dataclasses import replace

    from gaia_asteroseismology.star_inference import instrument_fit as fit
    from gaia_asteroseismology.tasks.instrument import epochs_windows
    if which not in ("all", "unflagged"):
        raise ValueError(f"which: 'all' or 'unflagged', not {which!r}")
    t0 = time.time()
    with np.load(support.DATA / "runs" / QUIET_IDS, allow_pickle=False) as f:
        sid = f["source_id"].astype(np.int64)
        keep = np.ones(sid.size, bool)
        n_flagged = 0
        if which == "unflagged":
            fl = quiet_flags()
            keep, n_flagged = ~fl["flagged"], int(fl["flagged"].sum())
        if stars:
            pick = np.random.default_rng(seed).choice(np.flatnonzero(keep), min(stars, int(keep.sum())), replace=False)
            keep = np.zeros(sid.size, bool)
            keep[pick] = True
        rows = np.flatnonzero(keep)
        q = fit.QuietStars(sid[rows], f["G"][rows], f["bp_rp"][rows], f["y"][rows], f["sigma"][rows],
                           f["mask"][rows].astype(bool), f["t"][rows])
        windows = epochs_windows(f)
    print(f"{which}: {rows.size} quiet stars ({n_flagged} flagged left out), read in {time.time() - t0:.0f} s", flush=True)
    m = fit.fit_instrument(q, g_edges=QUIET_G_EDGES, iterations=iterations, drift_bin=30.0, star_excess=True,
                           log=lambda s: print(s, flush=True))
    m = replace(m, common_windows=windows)
    out = support.DATA / "runs" / QUIET_REFIT / (which + (f"-{stars}" if stars else ""))
    out.mkdir(parents=True, exist_ok=True)
    m.to_npz(out / "instrument.npz")
    lists = lambda a: np.where(np.isfinite(a), a, None).tolist()   # noqa: E731
    summary = {"which": which, "stars": int(rows.size), "flagged_left_out": n_flagged, "seconds": time.time() - t0,
               "g_edges": list(QUIET_G_EDGES), "j0": lists(m.j0), "eps": lists(m.eps), "n_bin": m.n_bin.tolist(),
               "eta_rms": float(np.sqrt(np.average(m.eta**2, weights=np.maximum(m.n_pixel, 1e-12)))),
               "common_windows": windows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{which}: done in {summary['seconds'] / 60:.1f} min, η rms {summary['eta_rms']:.3f}", flush=True)
    return out


def quiet_refit_figure(write: bool = True) -> dict:
    """gwn08: what the quiet stars' sky term would put on the giants, fitted on every quiet star (today's code, the
    control ``all``) and without the flagged ones (``unflagged``), beside the giants' measured sky (gwn07's left
    panel). Numbers ``gwr``: the flagged share of the quiet stars (all; inner plane, |b| > 20°), the inner-plane excess
    and the rank correlation with the giants' map for each fit, the η rms of each, and the control's inner-plane
    excess against ``INSTRUMENT``'s (``gwqInnerQuiet``), which says how much of a change is the code's rather than the
    flags'."""
    import astropy.units as u
    import matplotlib.pyplot as plt
    from astropy.coordinates import SkyCoord
    from scipy.stats import spearmanr

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.validation.held_out_sky import healpix_nested_radec
    k = _giants_sky()
    giants_map, good = _pixel_mean(k, k["x"]), k["good"]
    root = support.DATA / "runs" / QUIET_REFIT
    maps, nums = {}, {}
    for which, word in (("all", "All"), ("unflagged", "Unflagged")):
        fit = InstrumentFit.from_npz(root / which / "instrument.npz")
        term = _quiet_term(k, fit)
        maps[which] = _pixel_mean(k, term)
        eta_rms = float(np.sqrt(np.average(fit.eta**2, weights=np.maximum(fit.n_pixel, 1e-12))))
        nums.update({f"gwrInner{word}": f"{_inner_excess(k, term):+.1f}",
                     f"gwrRho{word}": f"{spearmanr(giants_map[good], maps[which][good])[0]:.2f}".replace("-0.00", "0.00"),
                     f"gwrEta{word}": f"{eta_rms:.3f}"})
    fl = quiet_flags()
    ra, dec = healpix_nested_radec(fl["source_id"] // ps.GAIA_ID_SHIFT, 12)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = (g.l.deg + 180) % 360 - 180, g.b.deg
    inner, high = (np.abs(b) < 10) & (np.abs(l) < 30), np.abs(b) > 20
    nums.update({"gwrQuiet": f"{fl['source_id'].size:,}".replace(",", r"\,"),
                 "gwrFlagged": f"{100 * fl['flagged'].mean():.1f}",
                 "gwrFlaggedInner": f"{100 * fl['flagged'][inner].mean():.1f}",
                 "gwrFlaggedHigh": f"{100 * fl['flagged'][high].mean():.1f}",
                 "gwrUnmatched": f"{int((~fl['matched']).sum()):,}".replace(",", r"\,")})
    with ps.style():
        fig = plt.figure(figsize=(1.5 * ps.WIDTH, 0.42 * ps.WIDTH))
        kw = dict(cmap="RdBu_r", centre=1.0, vmin=0.7, vmax=1.3)
        ps.sky_map(fig, 131, giants_map, "Relative white-noise variance", title="Giants, measured", **kw)
        ps.sky_map(fig, 132, maps["all"], "Relative white-noise variance", title="Quiet stars, all",
                   latitude_label=False, **kw)
        ps.sky_map(fig, 133, maps["unflagged"], "Relative white-noise variance", title="Quiet stars, unflagged",
                   latitude_label=False, **kw)
        ps.save(fig, "gwn08_quiet_refit_sky.pdf", write)
    if write:
        support.replace_numbers("gwr", nums)
    return nums


NOISE_PROBE = "dr4-noise-scale-probe-local"     # the laptop's re-runs of the campaign's injections (2026-12-07; data)
GH_NODES = np.polynomial.hermite_e.hermegauss(8)[0]           # pair_noise.NODES' Gauss–Hermite nodes


def _noise_scale_bins():
    """The campaign's 25 real bins (``fit/bin_*.json``) and 50 injections (``inject/bin_*.json``), as read."""
    root = support.DATA / "runs" / NOISE_SCALE
    real = [json.loads(p.read_text()) for p in sorted((root / "fit").glob("bin_*.json"))]
    inj = [json.loads(p.read_text()) for p in sorted((root / "inject").glob("bin_*.json"))]
    return real, inj


SIX_HOUR = "dr4-six-hour-local"           # the fields' scales from the 6 h pairs (2026-12-07)


def six_hour_check(write: bool = True) -> dict:
    """The two fields of view's error scales from the 6 h pairs (``pair_noise.six_hour_pairs``: two epochs of one
    field one spin apart, the difference of two pairs sharing an epoch, the star's offset and the shared epoch
    cancelled; Alexandre 2026-12-07: "add their difference"), fitted with M5 (``pair_noise.six_hour_fit``: the stars'
    j_i and b_i integrated, 8 bootstraps), per bin of the noise-scale campaign (its stars: held-out sky dropped, 6 000
    at most, seed the bin), written to ``data/runs/SIX_HOUR/bins.json``; figure nsc06 (f by bin, the pairs' M5
    beside it; the 6 h pairs' f against M5's); numbers ``nsh``. A model-free version (median Δ² against σ², within
    stars or pooled) failed on injections with the star's signal on, so the 6 h pairs go through the likelihood."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.star_inference import pair_noise as pn
    from gaia_asteroseismology.tasks import noise_scale as ns
    from gaia_asteroseismology.validation.held_out_sky import leave_out
    out_dir = support.DATA / "runs" / SIX_HOUR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "bins.json"
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        paths = [support.DATA / "runs" / PAIRS_V1 / "short-lag" / f"short_lag_{i:04d}.npz" for i in range(32)]
        rows = []
        for b in range(ns.N_BINS):
            g_range, c_range, gi, ci = ns.bin_edges(b)
            table = pn.read_bin(paths, g_range, c_range, keep=lambda s: ~leave_out(s, "test"), min_pairs=12,
                                max_stars=6000, seed=b)
            sr = float(np.median(np.r_[table["sigma1"], table["sigma2"]]))
            same = pn.six_hour_pairs(table)
            fit = pn.six_hour_fit(same, sr, seed=b)
            g = ns._globals(fit)
            rows.append({"bin": b, "g_range": list(g_range), "colour_range": list(c_range), "gi": gi, "ci": ci,
                         "stars": table["n_stars"], "differences": int(same["d"].size),
                         "field_1": int(np.sum(same["field1"] == 1)), "f": float(fit["f"]), "f_err": fit["f_err"],
                         "converged": bool(fit["converged"]), "iterations": fit["iterations"], **g})
            print(f"bin {b}: f {float(fit['f']):+.3f} ± {fit['f_err']:.3f}, s_ref {g['s_ref']:.2f}", flush=True)
        cache.write_text(json.dumps(rows, indent=1))
    real, _ = _noise_scale_bins()
    f5 = np.array([r["forms"]["M5"]["fit"]["fov_ln_ratio"] for r in real])
    f5_err = np.array([r["forms"]["M5"]["errors"]["fov_ln_ratio"] for r in real])
    f, fe = np.array([r["f"] for r in rows]), np.array([r["f_err"] for r in rows])
    G_mid = np.array([0.5 * sum(r["g_range"]) for r in rows])
    ci = np.array([r["ci"] for r in rows])
    colours = sorted({tuple(r["colour_range"]) for r in rows})
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.4 * ps.WIDTH, 0.6 * ps.WIDTH))
        for k, cr in enumerate(colours):
            m = ci == k
            axs[0].errorbar(G_mid[m] + 0.06 * (k - 2), f[m], fe[m], fmt="o-", ms=6, lw=1.5, color=ps.COLOURS[k],
                            label=f"$BP-RP$ {cr[0]:.1f}--{cr[1]:.1f}")
            axs[1].errorbar(f5[m], f[m], fe[m], f5_err[m], fmt="o", ms=6, lw=1, color=ps.COLOURS[k])
        axs[0].axhline(0, color="k", ls=":", lw=1)
        axs[0].set_xlabel("$G$ [mag]")
        axs[0].set_ylabel("$f=\\ln(s_2/s_1)$, 6\\,h pairs")
        lim = [min(f.min(), f5.min()) - 0.1, max(f.max(), f5.max()) + 0.1]
        axs[1].plot(lim, lim, "k:", lw=1)
        axs[1].axhline(0, color="0.6", lw=0.8)
        axs[1].axvline(0, color="0.6", lw=0.8)
        axs[1].set_xlabel("$f$ from the pairs (M5)")
        axs[1].set_ylabel("$f$ from the 6\\,h pairs")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(colours), frameon=False, bbox_to_anchor=(0.5, 1.1))
        ps.save(fig, "nsc06_six_hour_scales.pdf", write)
    sig = np.abs(f) > 3 * fe
    small = np.abs(f) <= np.maximum(0.05, 2 * fe)
    nums = {"nshBins": str(len(rows)), "nshFLo": f"{f.min():+.2f}", "nshFHi": f"{f.max():+.2f}",
            "nshSignificant": str(int(sig.sum())), "nshPass": str(int(small.sum())),
            "nshMedianFErr": f"{np.median(fe):.3f}",
            "nshDifferences": f"{sum(r['differences'] for r in rows):,}".replace(",", "\\,"),
            "nshAgree": str(int(np.sum(np.abs(f - f5) < 2 * np.hypot(fe, f5_err)))),
            "nshCorr": f"{np.corrcoef(f, f5)[0, 1]:.2f}", "nshMedianAbsF": f"{np.median(np.abs(f)):.2f}",
            "nshPerBin": f"{np.median([r['differences'] for r in rows]) / 1e3:.0f}"}
    names = ("One", "Two", "Three", "Four", "Five")
    for k in range(len(colours)):
        m = ci == k
        nums[f"nshColour{names[k]}Lo"] = f"{f[m].min():+.2f}"
        nums[f"nshColour{names[k]}Hi"] = f"{f[m].max():+.2f}"
    nums["nshOrdered"] = str(int(sum(np.all(np.diff(f[[r["gi"] == g for r in rows]][np.argsort(ci[[r["gi"] == g for r in rows]])]) < 0)
                                     for g in sorted({r["gi"] for r in rows}))))
    nums = _signed(nums)
    if write:
        support.replace_numbers("nsh", nums)
    return nums


RENORMALISATION_BANDS = (("Gfov", "$G$, per transit"), ("Gccd", "$G$, per CCD"), ("Bp", "$BP$"), ("Rp", "$RP$"))
AF_CCDS = 9                                   # the astrometric field's CCDs a G transit averages


def renormalisation_figure(write: bool = True) -> dict:
    """ren01: Gaia's error renormalisation for DR4's epoch photometry (DPAC CU5, Evans et al.; published 2026-12-02)
    against our own noise. Left, at T1's G, a/F per transit beside the quiet stars' jitter j₀
    (``dr4-quiet-refit-v0/unflagged``, pooled over colour as √(Σ n j₀² / Σ n); s = 1 there, so j₀ and a/F are the
    same quantity). Right, the giants (their own j is not drawn: on the c–j ridge it trades with s and collapses in
    some bins, so only their total is compared): one dot per bin, the noise per epoch over the reported σ at the
    bin's median σ, ours √(s + j²/σ²) (v1, M1/M2 at σ_ref) against Gaia's √(1 + a²/σ²). Numbers ``ren``: the added error's range
    in T1's G, the transit/CCD ratio and the share of the added variance common to a transit's CCDs (ρ, from
    a_fov² = a_ccd² (ρ + (1 − ρ)/N)), the ratio to our j₀, and the noise ratios."""
    import matplotlib.pyplot as plt

    v1 = json.loads((support.DATA / "runs" / NOISE_SCALE_V1 / "summary" / "summary.json").read_text())["bins"]
    quiet = json.loads((support.DATA / "runs" / "dr4-quiet-refit-v0" / "unflagged" / "summary.json").read_text())
    # the quiet stars' jitter by G bin and colour
    ge = np.array(quiet["g_edges"])
    q_mid = 0.5 * (ge[1:] + ge[:-1])
    j0 = np.array([[np.nan if x is None else x for x in r] for r in quiet["j0"]], float)
    n_q = np.array(quiet["n_bin"], float)
    # the giants' v1 bins
    g_mid = np.array([0.5 * sum(b["g_range"]) for b in v1])
    ci = np.array([sorted({tuple(x["colour_range"]) for x in v1}).index(tuple(b["colour_range"])) for b in v1])
    colours = sorted({tuple(x["colour_range"]) for x in v1})
    sr = np.array([b["sigma_ref"] for b in v1])
    j_rel = np.array([b["j_rel"] for b in v1])                 # j over σ_ref; on the c–j ridge it can collapse to 0
    s_ref = np.array([b["s_ref"] for b in v1])
    ours = np.sqrt(s_ref + j_rel**2)
    a_g = renorm.relative(g_mid)
    gaia = np.sqrt(1 + (a_g / sr) ** 2)
    # the added error per transit against per CCD
    t1 = np.arange(8.25, 13.0, 0.5)
    ratio = renorm.relative(t1, "Gfov") / renorm.relative(t1, "Gccd")
    rho = (ratio**2 - 1 / AF_CCDS) / (1 - 1 / AF_CCDS)
    pooled = np.sqrt(np.nansum(np.where(n_q >= 20, n_q * j0**2, 0), 1) / np.sum(np.where(n_q >= 20, n_q, 0), 1))
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.25 * ps.WIDTH, 0.55 * ps.WIDTH))
        gg = np.linspace(7.5, 13.5, 200)
        axs[0].plot(gg, 1e3 * renorm.relative(gg), color="k", lw=2.5, label="Gaia")
        axs[0].plot(q_mid, 1e3 * pooled, "o-", ms=8, lw=2.5, color=ps.COLOURS[0], label="Ours")
        axs[0].set_xlabel("$G$ [mag]")
        axs[0].set_ylabel("Added noise per epoch [ppt]")
        axs[0].set_ylim(0, None)
        axs[0].set_title("Quiet stars")
        axs[0].legend(frameon=False)
        lim = [1, 3.6]
        axs[1].plot(lim, lim, "k:", lw=1.5)
        sc = axs[1].scatter(gaia, ours, c=[np.mean(colours[k]) for k in ci], cmap="RdYlBu_r", s=70,
                            edgecolor="k", lw=0.5, vmin=1.0, vmax=4.0)
        axs[1].text(3.5, 1.06, "ours lower", ha="right", va="bottom")
        axs[1].text(2.6, 3.45, "ours higher", ha="center", va="top")
        axs[1].set_xlim(lim)
        axs[1].set_ylim(lim)
        axs[1].set_xlabel("Gaia: noise / reported $\\sigma$")
        axs[1].set_ylabel("Ours: noise / reported $\\sigma$")
        axs[1].set_title("Giants")
        fig.colorbar(sc, ax=axs[1], label="$BP-RP$ [mag]")
        ps.save(fig, "ren01_gaia_renormalisation.pdf", write)
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.65 * ps.WIDTH, 0.5 * ps.WIDTH))
        m = np.linspace(5, 20, 400)
        for k, (band, word) in enumerate(RENORMALISATION_BANDS):
            ax.plot(m, 1e3 * renorm.relative(m, band), color=ps.COLOURS[k], lw=2, label=word)
        ax.axvspan(8, 13, color="0.9", zorder=0)
        ax.text(10.5, 0.75, "T1", ha="center")
        ax.set_yscale("log")
        ax.set_ylim(0.6, None)
        ax.set_xlabel("Magnitude")
        ax.set_ylabel("Gaia's added error [ppt]")
        ax.legend(frameon=False)
        ps.save(fig, "ren02_gaia_renormalisation_tables.pdf", write)
    in_t1 = 1e3 * renorm.relative(t1)
    a_q = renorm.relative(q_mid)
    rq = (a_q[:, None] / j0)[n_q >= 20]
    nums = {"renLo": f"{in_t1.min():.2f}", "renHi": f"{in_t1.max():.2f}",
            "renCcdLo": f"{1e3 * renorm.relative(t1, 'Gccd').min():.2f}",
            "renCcdHi": f"{1e3 * renorm.relative(t1, 'Gccd').max():.2f}",
            "renTransitCcdLo": f"{ratio.min():.2f}", "renTransitCcdHi": f"{ratio.max():.2f}",
            "renTransitCcdMedian": f"{np.median(ratio):.2f}", "renRhoMedian": f"{np.median(rho):.2f}",
            "renIndependent": f"{1 / np.sqrt(AF_CCDS):.2f}",
            "renOverQuietMedian": f"{np.median(rq):.1f}", "renOverQuietLo": f"{rq.min():.1f}",
            "renOverQuietHi": f"{rq.max():.1f}",
            "renRhoAtEleven": f"{rho[np.argmin(np.abs(t1 - 11.25))]:.1f}",
            "renGaiaNoiseLo": f"{gaia.min():.1f}", "renGaiaNoiseHi": f"{gaia.max():.1f}",
            "renOurNoiseLo": f"{ours.min():.1f}", "renOurNoiseHi": f"{ours.max():.1f}",
            "renOursOverGaiaMedian": f"{np.median(ours / gaia):.2f}",
            "renBlueOursLo": f"{ours[ci == 0].min():.1f}", "renBlueOursHi": f"{ours[ci == 0].max():.1f}",
            "renBlueGaiaLo": f"{gaia[ci == 0].min():.1f}", "renBlueGaiaHi": f"{gaia[ci == 0].max():.1f}",
            "renRedOursLo": f"{ours[ci == ci.max()].min():.1f}", "renRedOursHi": f"{ours[ci == ci.max()].max():.1f}",
            "renRedGaiaLo": f"{gaia[ci == ci.max()].min():.1f}", "renRedGaiaHi": f"{gaia[ci == ci.max()].max():.1f}",
            "renBlueSigmaLo": f"{1e3 * sr[ci == 0].min():.2f}", "renBlueSigmaHi": f"{1e3 * sr[ci == 0].max():.2f}",
            "renRedSigmaLo": f"{1e3 * sr[ci == ci.max()].min():.2f}",
            "renRedSigmaHi": f"{1e3 * sr[ci == ci.max()].max():.2f}",
            "renSigmaLo": f"{1e3 * sr.min():.2f}", "renSigmaHi": f"{1e3 * sr.max():.2f}",
            "renSrefLo": f"{s_ref.min():.1f}", "renSrefHi": f"{s_ref.max():.1f}"}
    print(json.dumps(nums, indent=1))
    print("transit/ccd by G", dict(zip(t1, np.round(ratio, 2))), "rho", np.round(rho, 2))
    if write:
        support.replace_numbers("ren", nums)
    return nums


RENORM_TEST = "dr4-renormalisation-test-local"   # the quiet stars' noise against lag, the four noise models (2026-12-07)
RT_G = ((7.5, 9.5), (9.5, 10.8), (10.8, 11.6), (11.6, 12.5), (12.5, 13.5))   # its G groups (T1's bins, the quiet range)
RT_LAGS = np.array([0.06, 0.09, 0.15, 0.2, 0.3, 1, 3, 10, 30, 100, 300, 3000])   # its lag bins [d]
RT_STARS = 2000                                   # quiet stars drawn per G group
RT_MODELS = (("white", "$\\sigma^2 + j_0^2$"), ("drift", "$\\sigma^2 + j_0^2$, drift"),
             ("gaia", "$\\sigma^2 + a^2$"), ("both", "$\\sigma^2 + a^2 + j_0^2$"))
RT_COLOURS = (0.5, 0.85, 1.0, 1.3, 1.6, 2.0, 2.5, 4.0)   # the pilot's colour bins
RT_PILOT_G = (9.5, 10.8, 11.6, 12.5, 13.5)               # its G bins
RT_Z = np.linspace(0, 10, 4001)                          # |z| histogram edges


def _robust_excess(d, v, offset=False):
    """Half the robust variance of pair differences d (MAD, its median removed if ``offset``) minus half the median
    of their reported variances v = σ_i² + σ_j²: the noise the reported errors miss, at the pairs' lag."""
    q = d - np.median(d) if offset else d
    return 0.5 * ((1.4826 * np.median(np.abs(q))) ** 2 - np.median(v))


def renormalisation_test(write: bool = True) -> dict:
    """The quiet stars' noise against lag, and four noise models checked lag by lag (2026-12-07; laptop, numpy).

    Quiet stars of ``dr4-campaign-v0/quiet`` (the held-out sky left out), RT_STARS drawn per G group of RT_G. For every
    pair of a star's epochs i < j at lag τ = t_j − t_i:

    * the excess X(τ) = ½ MAD²(y_j − y_i) − ½ median(σ_i² + σ_j²), per star and lag bin (RT_LAGS), the median over
      stars; at the first bin (Gaia's 106.5 min, field 1 to field 2) the star's median difference (the fields' offset)
      is removed first. Its square root over Gaia's a/F per transit is ren03.
    * z = (r_j − r_i)/√(V_i + V_j) under four models of the epoch's variance V, r = y − d(t) with the drift or y without:
      white, V = σ² + j² (j the unflagged refit's j₀ e^{η}, no drift); drift, the same with the refit's drift d(t);
      gaia, V = σ² + a² (Gaia's renormalisation, no drift); both, V = σ² + a² + j². Pooled over the group's pairs:
      var z clipped at |z| < 5 and (1.4826 median |z|)², by lag bin (ren04).

    The pilot (ren05): the same X at 106.5 min for the quiet stars (all with BP − RP ≥ 1.3, 20 000 bluer drawn) and for
    the giants (``dr4-short-lag-v2``, 8 of 32 files, the held-out sky left out), per G × colour bin (RT_PILOT_G ×
    RT_COLOURS). And the error-quartile split (ren06): X at 106.5 min of the pairs pooled by quartile of σ_i² + σ_j²,
    in G 9.5–10.8 and 11–11.6, for the giants and the quiet stars. Writes ``data/runs/RENORM_TEST/test.json``."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.validation.held_out_sky import leave_out

    rng = np.random.default_rng(7)
    inst = InstrumentFit.from_npz(support.DATA / "runs" / QUIET_REFIT / "unflagged" / "instrument.npz")
    drift = inst.drift_curve()
    f = QuietEpochs()
    sid, G, C = f["source_id"], f["G"], f["bp_rp"]
    keep = ~leave_out(sid, "test")
    nl = len(RT_LAGS) - 1
    first = np.abs(0.5 * (RT_LAGS[0] + RT_LAGS[1]) - 106.5 / 1440) < 0.02     # the 106.5 min bin is the first
    assert first
    out = {"lag_edges": RT_LAGS.tolist(), "groups": [], "models": [m for m, _ in RT_MODELS]}
    for lo, hi in RT_G:
        pool = np.flatnonzero(keep & (G >= lo) & (G < hi))
        idx = np.sort(rng.choice(pool, min(RT_STARS, len(pool)), replace=False))
        y, s, m, t = (f[k][idx] for k in ("y", "sigma", "mask", "t"))
        j = inst.jitter(sid[idx], G[idx], C[idx])
        aF = renorm.relative(G[idx], "Gfov")
        ex = np.full((len(idx), nl), np.nan)
        hist = np.zeros((len(RT_MODELS), nl, len(RT_Z) - 1))
        z2 = np.zeros((len(RT_MODELS), nl))
        nz = np.zeros((len(RT_MODELS), nl))
        for k in range(len(idx)):
            mk = m[k]
            tt, yy, ss = t[k][mk], y[k][mk], s[k][mk]
            if len(tt) < 30:
                continue
            a, b = np.triu_indices(len(tt), 1)
            lag = tt[b] - tt[a]
            d = yy[b] - yy[a]
            v = ss[a] ** 2 + ss[b] ** 2
            lb = np.digitize(lag, RT_LAGS) - 1
            ok = (lb >= 0) & (lb < nl)
            for l in range(nl):
                w = lb == l
                if w.sum() >= 10:
                    ex[k, l] = _robust_excess(d[w], v[w], offset=(l == 0))
            dd = drift(tt, np.zeros(len(tt), int)) if drift is not None else np.zeros(len(tt))
            d_drift = d - (dd[b] - dd[a])
            for mi, (name, _) in enumerate(RT_MODELS):
                extra = {"white": j[k] ** 2, "drift": j[k] ** 2, "gaia": aF[k] ** 2, "both": aF[k] ** 2 + j[k] ** 2}[name]
                z = (d_drift if name in ("drift", "both") else d) / np.sqrt(v + 2 * extra)
                az = np.abs(z[ok])
                hist[mi] += np.histogram2d(lb[ok], az, bins=[np.arange(nl + 1), RT_Z])[0]
                c = az < 5
                z2[mi] += np.bincount(lb[ok][c], az[c] ** 2, nl)
                nz[mi] += np.bincount(lb[ok][c], None, nl)
        cum = np.cumsum(hist, axis=2)
        med = np.array([[RT_Z[1:][np.searchsorted(cum[mi, l], 0.5 * cum[mi, l, -1])] for l in range(nl)]
                        for mi in range(len(RT_MODELS))])
        tail3 = 1 - cum[:, :, np.searchsorted(RT_Z, 3.0) - 1] / cum[:, :, -1]
        xm = np.nanmedian(ex, axis=0)
        out["groups"].append({
            "G": [lo, hi], "stars": int(len(idx)), "G_median": float(np.median(G[idx])),
            "sigma_median": float(np.median(s[m])), "aF": float(renorm.relative(np.median(G[idx]), "Gfov")),
            "j_median": float(np.median(j)),
            "excess": (np.sign(xm) * np.sqrt(np.abs(xm))).tolist(),
            "var_z": (z2 / nz).tolist(), "var_z_robust": ((1.4826 * med) ** 2).tolist(), "above3": tail3.tolist(),
            "pairs": cum[0, :, -1].tolist()})
        print(lo, hi, "excess/aF", np.round(np.sqrt(np.abs(xm)) / out["groups"][-1]["aF"], 2), flush=True)
        for mi, (name, _) in enumerate(RT_MODELS):
            print("   ", f"{name:6s}", np.round(z2[mi] / nz[mi], 2), flush=True)
    # the pilot: quiet stars and giants at 106.5 min, per G × colour
    red = np.flatnonzero(keep & (G >= RT_PILOT_G[0]) & (C >= 1.3))
    blue = np.flatnonzero(keep & (G >= RT_PILOT_G[0]) & (C < 1.3))
    idx = np.sort(np.r_[red, rng.choice(blue, 20000, replace=False)])
    y, s, m, t = (f[k][idx] for k in ("y", "sigma", "mask", "t"))
    qx = np.full(len(idx), np.nan)
    q_d, q_v, q_g = [], [], []
    for k in range(len(idx)):
        mk = m[k]
        tt, yy, ss = t[k][mk], y[k][mk], s[k][mk]
        a, b = np.nonzero(np.abs(tt[None, :] - tt[:, None] - 106.5 / 1440) < 0.01)
        if len(a) >= 10:
            dk = yy[b] - yy[a]
            qx[k] = _robust_excess(dk, ss[a] ** 2 + ss[b] ** 2, offset=True)
            q_d.append(dk - np.median(dk))
            q_v.append(ss[a] ** 2 + ss[b] ** 2)
            q_g.append(np.full(len(a), G[idx][k]))
    quiet = (G[idx], C[idx], qx)
    gG, gC, gx, g_d, g_v, g_g = [], [], [], [], [], []
    for n in range(8):
        g = np.load(support.DATA / "runs" / "dr4-short-lag-v2" / "short-lag" / f"short_lag_{n:04d}.npz")
        out_sky = ~leave_out(g["source_id"], "test")
        d = g["short_d"]
        v = g["short_sigma1"].astype(float) ** 2 + g["short_sigma2"].astype(float) ** 2
        for st, c, gk, ok in zip(g["short_start"], g["short_count"], g["G"], out_sky, strict=True):
            if c >= 10 and ok:
                dk = d[st:st + c]
                gx.append(_robust_excess(dk, v[st:st + c], offset=True))
                g_d.append(dk - np.median(dk))
                g_v.append(v[st:st + c])
                g_g.append(np.full(c, gk))
            else:
                gx.append(np.nan)
        gG.append(g["G"])
        gC.append(g["bp_rp"])
    giants = (np.concatenate(gG), np.concatenate(gC), np.array(gx))
    out["pilot"] = {"G_edges": list(RT_PILOT_G), "colour_edges": list(RT_COLOURS)}
    for name, (GG, CC, X) in (("quiet", quiet), ("giants", giants)):
        tab = []
        for a, b in zip(RT_PILOT_G[:-1], RT_PILOT_G[1:]):
            row = []
            for c0, c1 in zip(RT_COLOURS[:-1], RT_COLOURS[1:]):
                w = (GG >= a) & (GG < b) & (CC >= c0) & (CC < c1) & np.isfinite(X)
                xm = float(np.median(X[w])) if w.sum() >= 15 else None
                row.append([int(w.sum()), None if xm is None else float(np.sign(xm) * np.sqrt(abs(xm)))])
            tab.append(row)
        out["pilot"][name] = tab
    # the error-quartile split at 106.5 min
    out["quartiles"] = {}
    for name, (D, V, GG) in (("giants", (g_d, g_v, g_g)), ("quiet", (q_d, q_v, q_g))):
        D, V, GG = (np.concatenate(x) for x in (D, V, GG))
        rows = []
        for lo, hi in ((9.5, 10.8), (11.0, 11.6)):
            w = (GG >= lo) & (GG < hi)
            q = np.quantile(V[w], [0, 0.25, 0.5, 0.75, 1])
            cells = []
            for a, b in zip(q[:-1], q[1:]):
                u = w & (V >= a) & (V <= b)
                mad2 = (1.4826 * np.median(np.abs(D[u]))) ** 2
                mv = np.median(V[u])
                cells.append({"sigma": float(np.sqrt(mv / 2)), "noise": float(np.sqrt(mad2 / 2)),
                              "excess": float(np.sqrt(max(mad2 - mv, 0) / 2)), "pairs": int(u.sum())})
            rows.append({"G": [lo, hi], "cells": cells})
        out["quartiles"][name] = rows
    path = support.DATA / "runs" / RENORM_TEST / "test.json"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
    return out


def _rt_lags() -> np.ndarray:
    """The lag bins' representative lags [d]: Gaia's 106.5 and 253.5 min and its 6 h spin, else geometric centres."""
    mid = np.sqrt(RT_LAGS[1:] * RT_LAGS[:-1])
    mid[0], mid[2], mid[3] = 106.5 / 1440, 253.5 / 1440, 0.25
    return mid


def renormalisation_test_figures(write: bool = True) -> dict:
    """ren03–ren07 from ``renormalisation_test``'s test.json (2026-12-07). ren03, a sketch: what the excess at lag τ
    holds (white noise, the fields' offset, a slow part) and which of j₀ and a reads which; ren04, the quiet stars'
    excess against lag over Gaia's a/F, per G group; ren05, var z against lag for three noise models (the drift
    changes nothing and is left out), the core (robust) above and with the tails (clipped at 5) below; ren06, the pilot:
    the white noise at 106.5 min against colour, quiet stars beside giants; ren07, that noise against σ by quartile,
    giants and quiet stars, at G 9.5–10.8 and 11–11.6. Numbers ``rlag``."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    d = json.loads((support.DATA / "runs" / RENORM_TEST / "test.json").read_text())
    lags = _rt_lags()
    ok = np.array([g is not None and np.isfinite(g) for g in d["groups"][0]["excess"]])
    hours = lags * 24
    ticks = ([1.775, 6, 24, 240, 2400, 24000], ["1.8 h", "6 h", "1 d", "10 d", "100 d", "1000 d"])

    def lag_axis(ax):
        ax.set_xscale("log")
        ax.set_xticks(*ticks)
        ax.xaxis.set_minor_locator(mt.NullLocator())
        ax.set_xlabel("Time between the two epochs")

    # ren03: the sketch
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.9 * ps.WIDTH, 0.55 * ps.WIDTH))
        tau = np.geomspace(1.5, 30000, 400)                       # hours
        w2, c2, tc, o2 = 0.6, 0.45, 300.0, 0.25
        slow = c2 * (1 - np.exp(-tau / tc))
        ax.fill_between(tau, 0, w2, color=ps.COLOURS[0], alpha=0.35, lw=0)
        ax.fill_between(tau, w2, w2 + slow, color=ps.COLOURS[2], alpha=0.45, lw=0)
        ax.plot(tau, w2 + slow, color="k", lw=2.5)
        for th, lab in ((1.775, "same orbit,\nother field"), (4.225, None)):
            ax.plot([th, th], [w2 + c2 * (1 - np.exp(-th / tc)), w2 + c2 * (1 - np.exp(-th / tc)) + o2], color=ps.COLOURS[3],
                    lw=4, solid_capstyle="butt")
        ax.text(5.2, w2 + o2 / 2, "fields'\noffset", color=ps.COLOURS[3], ha="left", va="center")
        ax.text(60, 0.3, "white noise", ha="center")
        ax.text(5000, w2 + 0.2, "slow noise", ha="center")
        ax.axhline(w2, color=ps.COLOURS[0], ls="--", lw=1.5)
        ax.axhline(w2 + c2 + o2 / 2, color="k", ls=":", lw=1.5)
        ax.text(29000, w2 - 0.03, "our $j_0^2$", color=ps.COLOURS[0], ha="right", va="top")
        ax.text(1.6, w2 + c2 + o2 / 2 + 0.03, "Gaia's $a^2$", ha="left", va="bottom")
        lag_axis(ax)
        ax.set_xlim(1.5, 30000)
        ax.set_ylim(0, 1.6)
        ax.set_yticks([])
        ax.set_ylabel("Extra variance per epoch")
        ps.save(fig, "ren03_noise_against_lag_sketch.pdf", write)

    # ren04: measured excess over Gaia's a/F
    shade = ("#9ecae1", "#4292c6", ps.COLOURS[3], "#08519c", "#08306b")
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.9 * ps.WIDTH, 0.6 * ps.WIDTH))
        for g, col in zip(d["groups"], shade, strict=True):
            x = np.array(g["excess"], float)
            ax.plot(hours[ok], x[ok] / g["aF"], "o-", color=col, lw=2.5, ms=7,
                    label=f"$G$ {g['G'][0]:g}--{g['G'][1]:g}")
        ax.axhline(1, color="k", ls=":", lw=1.5)
        ax.text(1.9, 1.03, "Gaia's $a$", va="bottom")
        lag_axis(ax)
        ax.set_ylim(0, 1.75)
        ax.set_ylabel("Extra scatter / Gaia's $a$")
        ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.93))
        ps.save(fig, "ren04_quiet_noise_against_lag.pdf", write)

    # ren05: var z by lag, three models
    shown = [1, 2, 4]
    models = [("white", "$\\sigma^2 + j_0^2$ (ours)", ps.COLOURS[0]), ("gaia", "$\\sigma^2 + a^2$ (Gaia)", "k"),
              ("both", "$\\sigma^2 + a^2 + j_0^2$", ps.COLOURS[2])]
    with ps.style():
        fig, axs = plt.subplots(2, 3, figsize=(1.6 * ps.WIDTH, 0.85 * ps.WIDTH), sharex=True, sharey="row")
        for col, gi in enumerate(shown):
            g = d["groups"][gi]
            for row, key in enumerate(("var_z_robust", "var_z")):
                ax = axs[row, col]
                ax.axhspan(0.95, 1.05, color="0.85", zorder=0)
                ax.axhline(1, color="k", ls=":", lw=1)
                for name, word, c in models:
                    v = np.array(g[key][d["models"].index(name)], float)
                    ax.plot(hours[ok], v[ok], "o-", color=c, lw=2.2, ms=6, label=word)
                lag_axis(ax)
                if row == 0:
                    ax.set_title(f"$G$ {g['G'][0]:g}--{g['G'][1]:g}")
                    ax.set_xlabel("")
            axs[0, 0].set_ylabel("var $z$, core")
            axs[1, 0].set_ylabel("var $z$, with tails")
        for ax in axs[1]:
            ax.set_xticks(*([1.775, 24, 2400], ["1.8 h", "1 d", "100 d"]))
        axs[0, 0].set_ylim(0.25, 3.0)
        axs[1, 0].set_ylim(0.25, 3.5)
        axs[0, 0].legend(frameon=False, loc="upper left", fontsize="small")
        ps.save(fig, "ren05_noise_models_by_lag.pdf", write)

    # ren06: the pilot
    pil = d["pilot"]
    ce = np.array(pil["colour_edges"])
    cm = 0.5 * (ce[1:] + ce[:-1])
    with ps.style():
        fig, axs = plt.subplots(1, 4, figsize=(1.6 * ps.WIDTH, 0.45 * ps.WIDTH), sharey=True)
        for i, ax in enumerate(axs):
            for name, mk, col, word in (("quiet", "o", ps.COLOURS[1], "Quiet stars"), ("giants", "s", ps.COLOURS[3], "Giants")):
                row = pil[name][i]
                y = np.array([np.nan if x[1] is None else 1e3 * x[1] for x in row])
                ax.plot(cm, y, mk + "-", color=col, ms=8, lw=2.5, label=word)
            ax.set_title(f"$G$ {pil['G_edges'][i]:g}--{pil['G_edges'][i + 1]:g}")
            ax.set_xlabel("$BP-RP$ [mag]")
            ax.set_xlim(0.5, 3.4)
        axs[0].set_ylabel("Extra white scatter [ppt]")
        axs[0].set_ylim(0, 2.6)
        axs[0].legend(frameon=False, loc="upper left")
        ps.save(fig, "ren06_red_dwarf_pilot.pdf", write)

    # ren07: noise against σ by quartile
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.2 * ps.WIDTH, 0.55 * ps.WIDTH), sharey=True)
        for ax, gi in zip(axs, (0, 1), strict=True):
            for name, mk, col, word in (("quiet", "o", ps.COLOURS[1], "Quiet stars"), ("giants", "s", ps.COLOURS[3], "Giants")):
                cells = d["quartiles"][name][gi]["cells"]
                sg = np.array([c["sigma"] for c in cells]) * 1e3
                ex = np.array([c["excess"] for c in cells]) * 1e3
                ax.plot(sg, ex, mk + "-", color=col, ms=8, lw=2.5, label=word)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(mt.FixedLocator([0.5, 1, 2, 3]))
            ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(mt.NullFormatter())
            ax.yaxis.set_major_locator(mt.FixedLocator([0.5, 1, 2, 5]))
            ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(mt.NullFormatter())
            g = d["quartiles"]["giants"][gi]["G"]
            ax.set_title(f"$G$ {g[0]:g}--{g[1]:g}")
            ax.set_xlabel("Reported $\\sigma$ [ppt]")
            ax.set_xlim(0.35, 4)
            ax.set_ylim(0.4, 7)
            s0 = np.array([0.4, 3.5])
            ax.plot(s0, 1.7 * s0, "k:", lw=1.5)
        axs[1].text(1.6, 1.7 * 2.6, "$\\propto\\sigma$", ha="right")
        axs[0].set_ylabel("Extra scatter per epoch [ppt]")
        axs[0].legend(frameon=False, loc="upper left")
        ps.save(fig, "ren07_noise_against_sigma.pdf", write)

    # numbers
    G = d["groups"]
    mi = {m: d["models"].index(m) for m in d["models"]}
    li = {"short": 0, "long": len(lags) - 1}
    words = ("A", "B", "C", "D", "E")            # the G groups, bright to faint
    nums = {"rlagStars": f"{sum(g['stars'] for g in G):,}".replace(",", "\\,"), "rlagPerGroup": f"{RT_STARS:,}".replace(",", "\\,")}
    for w, g in zip(words, G, strict=True):
        x = np.array(g["excess"], float) / g["aF"]
        nums[f"rlagShort{w}"] = f"{x[0]:.2f}"
        nums[f"rlagLong{w}"] = f"{x[-1]:.2f}"
        nums[f"rlagSixHour{w}"] = f"{x[3]:.2f}"
        nums[f"rlagFourHour{w}"] = f"{x[2]:.2f}"
        for m in ("white", "gaia", "both"):
            M = m.capitalize()
            for L, k in li.items():
                nums[f"rlag{M}{L.capitalize()}Core{w}"] = f"{g['var_z_robust'][mi[m]][k]:.2f}"
                nums[f"rlag{M}{L.capitalize()}Tails{w}"] = f"{g['var_z'][mi[m]][k]:.2f}"
        nums[f"rlagAbove{w}"] = f"{100 * g['above3'][mi['white']][0]:.1f}"
    dz = max(abs(a - b) for g in G for a, b in zip(g["var_z"][mi["white"]], g["var_z"][mi["drift"]], strict=True)
             if np.isfinite(a) and np.isfinite(b))
    nums["rlagDriftMax"] = f"{dz:.2f}"
    peak = np.array(G[2]["excess"], float) / G[2]["aF"]
    nums["rlagBumpPeak"] = f"{np.nanmax(peak):.1f}"
    nums["rlagBumpCore"] = f"{np.nanmax(G[2]['var_z_robust'][mi['white']]):.1f}"
    for name in ("quiet", "giants"):
        cells = d["quartiles"][name][1]["cells"]
        W = name.capitalize()
        nums[f"rlag{W}TopSigma"] = f"{1e3 * cells[-1]['sigma']:.1f}"
        nums[f"rlag{W}TopNoise"] = f"{1e3 * cells[-1]['excess']:.1f}"
        nums[f"rlag{W}LowNoise"] = f"{1e3 * cells[0]['excess']:.2f}"
        nums[f"rlag{W}RatioLo"] = f"{min(c['noise'] / c['sigma'] for c in cells):.1f}"
        nums[f"rlag{W}RatioHi"] = f"{max(c['noise'] / c['sigma'] for c in cells):.1f}"
    for gi, w in ((2, "Mid"), (3, "Faint")):            # the pilot's G 11.6–12.5 and 12.5–13.5, BP − RP 1.3 to 4
        for name in ("quiet", "giants"):
            row = pil[name][gi]
            nums[f"rlagPilot{name.capitalize()}{w}Lo"] = f"{1e3 * row[3][1]:.2f}"
            nums[f"rlagPilot{name.capitalize()}{w}Hi"] = f"{1e3 * row[6][1]:.2f}"
    nums["rlagPilotRedQuiet"] = str(sum(x[0] for r in pil["quiet"] for x in r[4:]))
    red = [1e3 * pil["giants"][i][6][1] for i in (0, 1)]          # the reddest giants at G < 11.6
    nums["rlagRedBrightLo"], nums["rlagRedBrightHi"] = f"{min(red):.1f}", f"{max(red):.1f}"
    # the fields' offset: X(253.5 min) − X(6 h) = ½ ⟨(o₁ − o₂)²⟩ (the first crosses the fields, the second not); its rms
    gb = G[1]
    off2 = 2 * (gb["excess"][2] ** 2 - gb["excess"][3] ** 2)
    nums["rlagOffsetB"] = f"{1e3 * np.sqrt(off2):.1f}"
    inst = np.load(support.DATA / "runs" / QUIET_REFIT / "unflagged" / "instrument.npz")
    nums["rlagDriftRms"] = f"{1e3 * np.sqrt(np.mean(inst['drift'] ** 2)):.2f}"
    eps = inst["eps"][np.isfinite(inst["eps"])]
    nums["rlagEpsLo"], nums["rlagEpsHi"] = f"{100 * eps.min():.1f}", f"{100 * eps.max():.1f}"
    v1 = json.loads((support.DATA / "runs" / NOISE_SCALE_V1 / "summary" / "summary.json").read_text())["bins"]
    at11 = [b["s_ref"] for b in v1 if b["s_ref"] is not None and b["g_range"][0] == 10.8]
    nb = [b["s_ref"] for b in v1 if b["s_ref"] is not None and b["g_range"][0] in (9.5, 11.6)]
    nums["rlagSrefElevenLo"], nums["rlagSrefElevenHi"] = f"{min(at11):.1f}", f"{max(at11):.1f}"
    nums["rlagSrefNextLo"], nums["rlagSrefNextHi"] = f"{min(nb):.1f}", f"{max(nb):.1f}"
    nums["rlagJElevenMax"] = f"{max(b['j_rel'] for b in v1 if b['g_range'][0] == 10.8):.3f}"
    nums["rlagCElevenLo"] = f"{min(b['c'] for b in v1 if b['g_range'][0] == 10.8):.1f}"
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("rlag", nums)
    return nums


RT_BUMP_G = (10.0, 10.5, 10.8, 11.0, 11.25, 11.5, 11.75, 12.0, 12.5)   # the day-scale test's G steps
RT_BIG = 1e-3                                                         # a "large" reported σ [relative flux]


def renormalisation_bump(write: bool = True) -> dict:
    """ren08, is the quiet stars' day-scale excess at G ≈ 11 theirs or the instrument's (Alexandre, 2026-12-07: "that's
    the dwarf signal, isn't it")? 1 500 quiet stars per step of RT_BUMP_G (held-out sky left out); per star, the excess X
    (``_robust_excess``) of the pairs 0.3–3 d apart with every epoch, and with only the epochs of σ < RT_BIG, and at 1.8 h
    (offset removed); the median over stars, and over the blue (BP − RP < 0.85) and red (> 1.3) stars apart. And whether the
    large-σ epochs come in runs: P(both epochs of a 0.3–3 d pair large) over the mean of P(large)². A stellar signal
    would not peak in a narrow range of G, nor leave with the large-σ epochs. Numbers ``rbump``."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.validation.held_out_sky import leave_out

    f = QuietEpochs()
    sid, G, C = f["source_id"], f["G"], f["bp_rp"]
    keep = ~leave_out(sid, "test")
    rng = np.random.default_rng(11)
    rows = []
    for lo, hi in zip(RT_BUMP_G[:-1], RT_BUMP_G[1:]):
        idx = np.sort(rng.choice(np.flatnonzero(keep & (G >= lo) & (G < hi)), 1500, replace=False))
        y, s, m, t = (f[k][idx] for k in ("y", "sigma", "mask", "t"))
        day_all, day_small, short, col, pb, both, n_day = [], [], [], [], [], 0, 0
        for k in range(len(idx)):
            mk = m[k]
            tt, yy, ss = t[k][mk], y[k][mk], s[k][mk]
            if len(tt) < 30:
                continue
            a, b = np.triu_indices(len(tt), 1)
            lag = tt[b] - tt[a]
            d = yy[b] - yy[a]
            v = ss[a] ** 2 + ss[b] ** 2
            day = (lag > 0.3) & (lag < 3)
            sh = np.abs(lag - 106.5 / 1440) < 0.01
            small = day & (ss[a] < RT_BIG) & (ss[b] < RT_BIG)
            if day.sum() < 10 or sh.sum() < 10:
                continue
            day_all.append(_robust_excess(d[day], v[day]))
            day_small.append(_robust_excess(d[small], v[small]) if small.sum() >= 10 else np.nan)
            short.append(_robust_excess(d[sh], v[sh], offset=True))
            col.append(C[idx][k])
            big = ss > RT_BIG
            pb.append(big.mean())
            both += int((big[a] & big[b] & day).sum())
            n_day += int(day.sum())
        col = np.array(col)
        da = np.array(day_all)
        root = lambda x: float(np.sign(x) * np.sqrt(abs(x)))    # noqa: E731
        rows.append({"G": [lo, hi], "stars": len(col), "day": root(np.median(da)),
                     "day_small": root(np.nanmedian(day_small)), "short": root(np.median(short)),
                     "day_blue": root(np.median(da[col < 0.85])), "day_red": root(np.median(da[col > 1.3])),
                     "big": float(np.mean(pb)), "clustering": both / n_day / float(np.mean(np.array(pb) ** 2))})
        print(rows[-1], flush=True)
    gm = np.array([0.5 * sum(r["G"]) for r in rows])
    with ps.style():
        fig, ax = plt.subplots(figsize=(0.85 * ps.WIDTH, 0.55 * ps.WIDTH))
        ax.plot(gm, [1e3 * r["day"] for r in rows], "o-", color=ps.COLOURS[3], lw=2.5, ms=8, label="0.3--3 d, every epoch")
        ax.plot(gm, [1e3 * r["day_small"] for r in rows], "s-", color=ps.COLOURS[0], lw=2.5, ms=8,
                label="0.3--3 d, $\\sigma<1$\\,ppt only")
        ax.plot(gm, [1e3 * r["short"] for r in rows], "^--", color="0.4", lw=2, ms=7, label="1.8 h, every epoch")
        ax.set_xlabel("$G$ [mag]")
        ax.set_ylabel("Extra scatter per epoch [ppt]")
        ax.set_ylim(0, None)
        ax.legend(frameon=False, loc="upper left")
        ps.save(fig, "ren08_day_scale_excess.pdf", write)
    peak = max(rows, key=lambda r: r["day"])
    small = [r["day_small"] for r in rows]
    nums = {"rbumpPeakG": f"{peak['G'][0]:g}--{peak['G'][1]:g}", "rbumpPeak": f"{1e3 * peak['day']:.1f}",
            "rbumpPeakBlue": f"{1e3 * peak['day_blue']:.1f}", "rbumpPeakRed": f"{1e3 * peak['day_red']:.1f}",
            "rbumpLow": f"{1e3 * rows[1]['day']:.2f}", "rbumpHigh": f"{1e3 * rows[-1]['day']:.2f}",
            "rbumpSmallLo": f"{1e3 * min(small):.2f}", "rbumpSmallHi": f"{1e3 * max(small):.2f}",
            "rbumpBigPeak": f"{100 * peak['big']:.0f}", "rbumpBigFaint": f"{100 * rows[-1]['big']:.0f}",
            "rbumpClusterLo": f"{min(r['clustering'] for r in rows):.1f}",
            "rbumpClusterHi": f"{max(r['clustering'] for r in rows):.1f}",
            "rbumpClusterPeak": f"{peak['clustering']:.1f}"}
    print(json.dumps(nums, indent=1))
    if write:
        path = support.DATA / "runs" / RENORM_TEST / "bump.json"
        path.write_text(json.dumps(rows, indent=1))
        support.replace_numbers("rbump", nums)
    return nums


BLEND_G = ((9.5, 10.8), (10.8, 11.6), (11.6, 12.5), (12.5, 13.5))   # the blending test's G groups
BLEND_STARS = 700                                                   # quiet stars drawn per group and class


def blending_test(write: bool = True) -> dict:
    """Do blends drive the quiet stars' noise (Alexandre, 2026-12-07: "for subgiants, blending is more of an issue")?
    Per G group of BLEND_G, BLEND_STARS quiet stars (held-out sky left out) of each class: flagged as blends (image
    multi-peak or a resolved pair, ``quality_flags.binary_or_blend``'s signs), flagged as binaries (RUWE or
    non_single_star, not blends), unflagged, and unflagged in crowded (|b| < 10°) and sparse (|b| > 30°) sky; each
    star's excess beyond σ (``_robust_excess``) at 106.5 min (offset removed), 6 h and lags over 100 d, the median over
    the stars. The table goes to the DR4 book; numbers ``rblend``. Writes ``data/runs/RENORM_TEST/blending.json``."""
    import astropy.units as u
    import healpy as hp
    from astropy.coordinates import SkyCoord

    from gaia_asteroseismology.stars.quality_flags import binary_or_blend
    from gaia_asteroseismology.validation.held_out_sky import leave_out
    f = QuietEpochs()
    sid, G = f["source_id"], f["G"]
    keep = ~leave_out(sid, "test")
    fl = binary_or_blend(sid, support.DATA / "runs" / QUIET_FLAGS / "merge")
    blend = fl["multi_peak"] | fl["resolved_pair"]
    binary = (fl["ruwe"] | fl["non_single_star"]) & ~blend
    clean = fl["matched"] & ~fl["flagged"]
    th, ph = hp.pix2ang(2 ** 12, sid // 2 ** 35, nest=True)
    b = np.abs(SkyCoord(ra=np.degrees(ph) * u.deg, dec=(90 - np.degrees(th)) * u.deg).galactic.b.deg)
    rng = np.random.default_rng(9)
    classes = (("Unflagged", clean), ("Blend", blend), ("Binary", binary), ("Crowded", clean & (b < 10)),
               ("Sparse", clean & (b > 30)))

    def measure(sel):
        idx = np.sort(rng.choice(np.flatnonzero(sel), min(BLEND_STARS, int(sel.sum())), replace=False))
        y, s, m, t = (f[k][idx] for k in ("y", "sigma", "mask", "t"))
        acc = [[], [], []]
        for k in range(len(idx)):
            mk = m[k]
            tt, yy, ss = t[k][mk], y[k][mk], s[k][mk]
            if len(tt) < 30:
                continue
            a, bb = np.triu_indices(len(tt), 1)
            lag = tt[bb] - tt[a]
            d = yy[bb] - yy[a]
            v = ss[a] ** 2 + ss[bb] ** 2
            sh, six, lg = np.abs(lag - 106.5 / 1440) < 0.01, (lag > 0.2) & (lag < 0.3), lag > 100
            if sh.sum() < 10 or six.sum() < 5 or lg.sum() < 20:
                continue
            acc[0].append(_robust_excess(d[sh], v[sh], offset=True))
            acc[1].append(_robust_excess(d[six], v[six]))
            acc[2].append(_robust_excess(d[lg], v[lg]))
        med = [float(np.median(x)) for x in acc]
        return len(acc[0]), [float(np.sign(x) * np.sqrt(abs(x))) for x in med]

    rows = []
    for lo, hi in BLEND_G:
        w = keep & (G >= lo) & (G < hi)
        for name, sel in classes:
            n, x = measure(w & sel)
            rows.append({"G": [lo, hi], "class": name, "stars": n, "short": x[0], "six": x[1], "long": x[2]})
            print(rows[-1], flush=True)
    shares = {"blend": float(blend[fl["matched"]].mean()), "binary": float(binary[fl["matched"]].mean()),
              "unflagged": float(clean[fl["matched"]].mean())}
    nums = {f"rblendShare{k.capitalize()}": f"{100 * v:.0f}" for k, v in shares.items()}
    nums["rblendStars"] = str(BLEND_STARS)
    words = ("A", "B", "C", "D")
    lagw = {"short": "Short", "six": "Six", "long": "Long"}
    for r in rows:
        w = words[[g for g, _ in BLEND_G].index(r["G"][0])]
        for k, lw in lagw.items():
            nums[f"rblend{r['class']}{lw}{w}"] = f"{1e3 * r[k]:.2f}"
    ratio = [r_b[k] / r_c[k] for r_b, r_c in zip(rows[1::5], rows[0::5], strict=True) for k in lagw]
    sparse = [abs(r_c[k] / r_s[k] - 1) for r_c, r_s in zip(rows[3::5], rows[4::5], strict=True) for k in lagw]
    nums.update(rblendBlendLo=f"{100 * (min(ratio) - 1):.0f}", rblendBlendHi=f"{100 * (max(ratio) - 1):.0f}",
                rblendCrowdMax=f"{100 * max(sparse):.0f}")
    print(json.dumps(nums, indent=1))
    if write:
        (support.DATA / "runs" / RENORM_TEST / "blending.json").write_text(json.dumps({"rows": rows, "shares": shares},
                                                                                      indent=1))
        support.replace_numbers("rblend", nums)
    return nums


def noise_model_figures(write: bool = True) -> dict:
    """nsc04, how the forms differ in two bins (a bright and a faint one): the noise each predicts over Gaia's error,
    sqrt(v(σ))/σ against σ for M0–M2 (v = s(σ)σ² + j², j the population's median), and the held-out var z by σ quartile
    (M0–M2, short lag) and by scan-angle sextant (M2, M3); nsc05, the held-out log likelihood each step adds, per bin. Numbers ``nmc``: the nested steps that
    lose held-out likelihood, the forms' iterations, the two bins' quartiles."""
    import matplotlib
    import matplotlib.pyplot as plt
    real, _ = _noise_scale_bins()
    shown = (7, 22)
    forms = ("M0", "M1", "M2")
    col = {"M0": ps.COLOURS[5], "M1": ps.COLOURS[0], "M2": ps.COLOURS[3], "M3": ps.COLOURS[1]}
    with ps.style():
        fig, axs = plt.subplots(2, 3, figsize=(1.6 * ps.WIDTH, 0.9 * ps.WIDTH))
        for row, b in zip(axs, shown, strict=True):
            r = real[b]
            sr = r["sigma_ref"]
            lo, hi = r["sigma_quantiles"][0], r["sigma_quantiles"][2]
            sig = np.geomspace(lo, hi, 100)
            for m in forms:
                f = r["forms"][m]["fit"]
                v = f["s_ref"] * (sig / sr) ** f["c"] * sig ** 2 + (f["j_rel"] * sr) ** 2
                row[0].plot(sig * 1e3, np.sqrt(v) / sig, lw=2, color=col[m], label=m)
                q = [x[0] for x in r["forms"][m]["c1"]["sigma_quartile"][0]]
                e = [x[1] for x in r["forms"][m]["c1"]["sigma_quartile"][0]]
                row[1].errorbar(np.arange(1, 5), q, e, fmt="o-", ms=6, lw=2, color=col[m], label=m)
            for m in ("M2", "M3"):
                q = [x[0] for x in r["forms"][m]["c1"]["psi_sextant"]]
                e = [x[1] for x in r["forms"][m]["c1"]["psi_sextant"]]
                off = -0.08 if m == "M2" else 0.08
                row[2].errorbar(np.arange(1, 7) + off, q, e, fmt="o-", ms=6, lw=2, color=col[m], label=m)
            row[0].axhline(1, color="k", ls=":", lw=1)
            row[0].set_xscale("log")
            row[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 0.7, 1.0, 1.5, 2.0]))
            row[0].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            row[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            row[0].set_ylabel("Noise / Gaia's error")
            g, c = r["g_range"], r["colour_range"]
            row[0].set_title(f"$G$ {g[0]}--{g[1]}, $BP-RP$ {c[0]}--{c[1]}", loc="left")
            for ax in row[1:]:
                ax.axhspan(0.97, 1.03, color="0.85", zorder=0)
                ax.axhline(1, color="k", ls=":", lw=1)
                ax.set_ylabel("Held-out var $z$")
            row[1].set_xticks(range(1, 5))
            row[2].set_xticks(range(1, 7))
        axs[1, 0].set_xlabel("Gaia's error $\\sigma$ [ppt]")
        axs[1, 1].set_xlabel("Quartile of $\\sigma$ within star")
        axs[1, 2].set_xlabel("Scan-angle sextant")
        axs[0, 1].legend(frameon=False)
        axs[0, 2].legend(frameon=False)
        ps.save(fig, "nsc04_noise_models_compared.pdf", write)
    steps = (("M1", "M0", "M1 over M0"), ("M2", "M1", "M2 over M1"), ("M3", "M2", "M3 over M2"),
             ("M4", "M2", "M4 over M2"), ("M5", "M2", "M5 over M2"))
    G_mid = np.array([0.5 * sum(r["g_range"]) for r in real])
    with ps.style():
        fig, ax = plt.subplots(figsize=(1.1 * ps.WIDTH, 0.6 * ps.WIDTH))
        rng = np.random.default_rng(0)
        for k, (a, b0, label) in enumerate(steps):
            gain = np.array([r["forms"][a]["heldout_ll"] - r["forms"][b0]["heldout_ll"] for r in real])
            x = k + rng.uniform(-0.2, 0.2, len(gain))
            ax.scatter(x, gain, s=30, c=G_mid, cmap=ps.SEQUENTIAL, vmin=8, vmax=13, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [np.median(gain)] * 2, color="k", lw=2)
        ax.axhline(0, color="k", ls=":", lw=1)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_xticks(range(len(steps)), [s[2] for s in steps])
        ax.set_ylabel("Held-out log likelihood gained")
        sm = plt.cm.ScalarMappable(cmap=ps.SEQUENTIAL, norm=plt.Normalize(8, 13))
        fig.colorbar(sm, ax=ax, label="Bin's $G$ [mag]")
        ps.save(fig, "nsc05_noise_model_gains.pdf", write)
    ll = {m: np.array([r["forms"][m]["heldout_ll"] for r in real]) for m in ("M1", "M2", "M3", "M4", "M5")}
    nested = np.array([ll["M2"] - ll["M1"]] + [ll[m] - ll["M2"] for m in ("M3", "M4", "M5")])
    iters = {m: np.array([r["forms"][m]["fit"]["iterations"] for r in real]) for m in ("M2", "M3")}
    quart = {(b, m): [x[0] for x in real[b]["forms"][m]["c1"]["sigma_quartile"][0]] for b in shown for m in forms}
    nums = {"nmcSteps": str(nested.size), "nmcLossFive": str(int(np.sum(nested < -5))),
            "nmcLossAny": str(int(np.sum(nested < 0))), "nmcWorstLoss": f"{-nested.min():.0f}",
            "nmcItersMTwo": f"{np.median(iters['M2']):.0f}", "nmcItersMThree": f"{np.median(iters['M3']):.0f}",
            "nmcBrightMZeroLo": f"{quart[shown[0], 'M0'][0]:.2f}", "nmcBrightMZeroHi": f"{quart[shown[0], 'M0'][3]:.2f}",
            "nmcFaintMZeroLo": f"{quart[shown[1], 'M0'][0]:.2f}", "nmcFaintMZeroHi": f"{quart[shown[1], 'M0'][3]:.2f}",
            "nmcFaintMOneLo": f"{quart[shown[1], 'M1'][0]:.2f}", "nmcFaintMTwoLo": f"{quart[shown[1], 'M2'][0]:.2f}"}
    if write:
        support.replace_numbers("nmc", nums)
    return nums


def _campaign(name: str) -> dict:
    """One noise-scale campaign as fetched: its summary's judged bins (by bin), the real fits and the injections."""
    root = support.DATA / "runs" / name
    summ = json.loads((root / "summary" / "summary.json").read_text())
    return {"summary": summ, "judged": {b["bin"]: b for b in summ["bins"]},
            "verdict": json.loads((root / "verdict" / "verdict.json").read_text()),
            "real": [json.loads(p.read_text()) for p in sorted((root / "fit").glob("bin_*.json"))],
            "inject": [json.loads(p.read_text()) for p in sorted((root / "inject").glob("bin_*.json"))]}


def _tail_ratio(c3: dict) -> float:
    """C3's larger of the two sides' |z| > 3 shares over the prediction."""
    return max(c3["above_3"], c3["below_3"]) / c3["pred_3_each_side"]


def noise_scale_v1_figures(write: bool = True) -> dict:
    """The second campaign, ``dr4-noise-scale-v1`` (z from E[V], the likelihood-change stopping rule, the 6 h pairs
    in every bin and injection), beside v0. nsv01: the checks per bin, v0 open and dashed, v1 filled: held-out var z,
    C1's worst σ quartile, C3's |z| > 3 excess (each of the chosen form). nsv02: M2's fit, v1 against v0, per bin: s at
    σ_ref, c, and ln v at the bin's median σ. nsv03: the injections' pulls, v0 against v1: ln v at the three σ
    percentiles and (v1) the 6 h pairs' f. nsv04: the 6 h pairs on the cluster: f by G and colour on the real bins,
    errors scaled by the injections' pull width, and the injections' f (truth 0) by colour. Numbers ``nsv``."""
    import matplotlib.pyplot as plt
    v0, v1 = _campaign(NOISE_SCALE), _campaign(NOISE_SCALE_V1)
    real = v1["real"]
    G_mid = np.array([0.5 * sum(r["g_range"]) for r in real])
    ci = np.array([r["ci"] for r in real])
    colours = sorted({tuple(r["colour_range"]) for r in real})
    bins = [r["bin"] for r in real]
    labels = [f"$BP-RP$ {cr[0]:.1f}--{cr[1]:.1f}" for cr in colours]

    def per_bin(run, fn):
        return np.array([fn(run["judged"][b]) for b in bins], float)

    checks = (("Held-out variance of $z$", lambda j: j["var_z"], (0.97, 1.03)),
              ("Worst $\\sigma$ quartile's $|\\mathrm{var}\\,z-1|$", lambda j: abs(j["c1_worst_quartile"]), (0, 0.03)),
              ("$|z|>3$ over the prediction", lambda j: max(j["c3_ratios"][:2]), (1 / 1.5, 1.5)))
    with ps.style():
        fig, axs = plt.subplots(1, 3, figsize=(1.5 * ps.WIDTH, 0.45 * ps.WIDTH))
        for ax, (label, fn, band) in zip(axs, checks, strict=True):
            y0, y1 = per_bin(v0, fn), per_bin(v1, fn)
            for k in range(len(colours)):
                m = ci == k
                ax.plot(G_mid[m], y0[m], "o--", ms=6, mfc="white", lw=1, color=ps.COLOURS[k])
                ax.plot(G_mid[m], y1[m], "o-", ms=6, lw=1.5, color=ps.COLOURS[k], label=labels[k])
            ax.axhspan(*band, color="0.88", zorder=0)
            ax.set_xlabel("$G$ [mag]")
            ax.set_ylabel(label)
        axs[0].set_title("v0 open, v1 filled", fontsize="medium")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(colours), frameon=False, bbox_to_anchor=(0.5, 1.1))
        ps.save(fig, "nsv01_v1_checks.pdf", write)

    def m2(run):
        return [next(r for r in run["real"] if r["bin"] == b)["forms"]["M2"] for b in bins]
    f0, f1 = m2(v0), m2(v1)
    pars = (("$s$ at median $\\sigma$", lambda f: f["fit"]["s_ref"], "log"),
            ("Slope $c$", lambda f: f["fit"]["c"], None),
            ("$\\ln v$ at median $\\sigma$", lambda f: f["ln_v"][1], None))
    with ps.style():
        fig, axs = plt.subplots(1, 3, figsize=(1.5 * ps.WIDTH, 0.48 * ps.WIDTH))
        for ax, (label, fn, scale) in zip(axs, pars, strict=True):
            x, y = np.array([fn(f) for f in f0]), np.array([fn(f) for f in f1])
            for k in range(len(colours)):
                m = ci == k
                ax.plot(x[m], y[m], "o", ms=7, color=ps.COLOURS[k], label=labels[k])
            lim = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lim, lim, "k:", lw=1)
            ax.set_xlabel(f"v0: {label}")
            ax.set_ylabel(f"v1: {label}")
            if scale:
                ax.set_xscale(scale)
                ax.set_yscale(scale)
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(colours), frameon=False, bbox_to_anchor=(0.5, 1.1))
        ps.save(fig, "nsv02_v1_fits.pdf", write)

    def pulls(run):
        out = []
        for r in run["inject"]:
            m = r["forms"]["M2"]
            out.append((np.array(m["ln_v"]) - np.array(r["truth"]["ln_v"])) / np.array(m["ln_v_err"]))
        return np.array(out)
    p0, p1 = pulls(v0), pulls(v1)
    inj = v1["inject"]
    f_inj = np.array([r["six_hour"]["fit"]["fov_ln_ratio"] for r in inj])
    fe_inj = np.array([r["six_hour"]["errors"]["fov_ln_ratio"] for r in inj])
    ci_inj = np.array([r["ci"] for r in inj])
    width = float(np.std(f_inj / fe_inj, ddof=1))
    edges = np.linspace(-8, 6, 29)
    with ps.style():
        fig, axs = plt.subplots(1, 4, figsize=(1.6 * ps.WIDTH, 0.42 * ps.WIDTH), sharey=True)
        for q, ax in enumerate(axs[:3]):
            ax.hist(np.clip(p0[:, q], -8, 6), edges, histtype="step", lw=1.5, color="0.5", ls="--", label="v0")
            ax.hist(np.clip(p1[:, q], -8, 6), edges, histtype="step", lw=2, color=ps.COLOURS[0], label="v1")
            ax.axvline(0, color="k", lw=1, ls=":")
            ax.set_xlabel(f"$\\ln v$ pull, {(10, 50, 90)[q]}th pct.")
        axs[3].hist(np.clip(f_inj / fe_inj, -8, 6), edges, histtype="step", lw=2, color=ps.COLOURS[2])
        axs[3].axvline(0, color="k", lw=1, ls=":")
        axs[3].set_xlabel("6\\,h pairs' $f$ pull")
        axs[0].set_ylabel("Injections")
        axs[0].legend(frameon=False)
        ps.save(fig, "nsv03_v1_injections.pdf", write)

    six = [v1["judged"][b] for b in bins]
    f = np.array([j["fov_ln_ratio"] for j in six])
    fe = np.array([j["fov_err"] for j in six]) * width
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.3 * ps.WIDTH, 0.5 * ps.WIDTH), sharey=True)
        for k in range(len(colours)):
            m = ci == k
            axs[0].errorbar(G_mid[m] + 0.06 * (k - 2), f[m], fe[m], fmt="o-", ms=6, lw=1.5, color=ps.COLOURS[k],
                            label=labels[k])
            mi = ci_inj == k
            gi = np.array([0.5 * sum(r["g_range"]) for r in inj])[mi]
            axs[1].errorbar(gi + 0.06 * (k - 2), f_inj[mi], fe_inj[mi] * width, fmt="o", ms=5, lw=1,
                            color=ps.COLOURS[k])
        for ax in axs:
            ax.axhline(0, color="k", ls=":", lw=1)
            ax.set_xlabel("$G$ [mag]")
        axs[0].set_ylabel("$f=\\ln(s_2/s_1)$, 6\\,h pairs")
        axs[0].set_title("Data", fontsize="medium")
        axs[1].set_title("Injections (true $f=0$)", fontsize="medium")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.15))
        ps.save(fig, "nsv04_v1_six_hour.pdf", write)

    vz0, vz1 = per_bin(v0, lambda j: j["var_z"]), per_bin(v1, lambda j: j["var_z"])
    wq1 = per_bin(v1, lambda j: abs(j["c1_worst_quartile"]))
    t1 = per_bin(v1, lambda j: max(j["c3_ratios"][:2]))
    t1lo = per_bin(v1, lambda j: min(j["c3_ratios"][:2]))
    five = np.array([v1["judged"][b]["c3_ratios"][2] for b in bins if b != 4])
    inj_t = np.array([_tail_ratio(r["forms"]["M2"]["c3"]) for r in inj])
    s0 = np.array([x["fit"]["s_ref"] for x in f0])
    s1 = np.array([x["fit"]["s_ref"] for x in f1])
    lv = np.array([x["ln_v"][1] for x in f1]) - np.array([x["ln_v"][1] for x in f0])
    c5 = v1["summary"]["c5"]
    by_colour = [f_inj[ci_inj == k].mean() for k in range(len(colours))]
    sig = np.abs(f) > 3 * fe
    names = ("One", "Two", "Three", "Four", "Five")
    passes = v1["verdict"]["passes"]
    nums = {"nsvPassed": str(sum(bool(v) for v in passes.values())), "nsvChecks": str(len(passes)),
            "nsvVarZLo": f"{vz1.min():.2f}", "nsvVarZHi": f"{vz1.max():.2f}", "nsvVarZMedian": f"{np.median(vz1):.3f}",
            "nsvVarZOldLo": f"{vz0.min():.2f}", "nsvVarZOldHi": f"{vz0.max():.2f}",
            "nsvWorstQLo": f"{100 * wq1.min():.0f}", "nsvWorstQHi": f"{100 * wq1.max():.0f}",
            "nsvWorstQMedian": f"{100 * np.median(wq1):.0f}",
            "nsvTailLo": f"{t1lo.min():.1f}", "nsvTailHi": f"{t1.max():.1f}", "nsvTailMedian": f"{np.median(t1):.1f}",
            "nsvFiveLo": f"{five.min():.1f}", "nsvFiveHi": f"{five.max():.1f}",
            "nsvInjTailLo": f"{inj_t.min():.1f}", "nsvInjTailHi": f"{inj_t.max():.1f}",
            "nsvSChangeMedian": f"{100 * np.median(np.abs(s1 / s0 - 1)):.0f}",
            "nsvSChangeMax": f"{100 * np.max(np.abs(s1 / s0 - 1)):.0f}",
            "nsvLnVChangeMedian": f"{100 * np.median(np.abs(lv)):.1f}",
            "nsvPullTen": f"{c5['ln_v_q10']['mean']:+.1f}", "nsvPullFifty": f"{c5['ln_v_q50']['mean']:+.1f}",
            "nsvPullNinety": f"{c5['ln_v_q90']['mean']:+.1f}",
            "nsvWidthTen": f"{c5['ln_v_q10']['width']:.1f}", "nsvWidthFifty": f"{c5['ln_v_q50']['width']:.1f}",
            "nsvWidthNinety": f"{c5['ln_v_q90']['width']:.1f}",
            "nsvFPull": f"{c5['six_hour_f_pulls']['mean']:+.2f}", "nsvFWidth": f"{width:.1f}",
            "nsvFInjSd": f"{f_inj.std(ddof=1):.3f}", "nsvFInjColLo": f"{min(by_colour):+.3f}",
            "nsvFInjColHi": f"{max(by_colour):+.3f}",
            "nsvFLo": f"{f.min():+.2f}", "nsvFHi": f"{f.max():+.2f}", "nsvSignificant": str(int(sig.sum())),
            "nsvBins": str(len(bins)), "nsvInjections": str(len(inj)),
            "nsvChosenMOne": str(v1["summary"]["forms_chosen"]["M1"]),
            "nsvChosenMTwo": str(v1["summary"]["forms_chosen"]["M2"]),
            "nsvSkyImproved": str(v1["verdict"]["sky_term"]["bins_improved"]),
            "nsvCSixStars": str(v1["verdict"]["c6"]["stars"]),
            "nsvCSixNew": f"{v1['verdict']['c6']['new_chi2_median']:.2f}",
            "nsvFailFour": str(sum(not v1["judged"][b]["c4_ok"] for b in bins)),
            "nsvPassTwo": str(sum(bool(v1["judged"][b]["c2"]) for b in bins)),
            "nsvPassLag": str(sum(bool(v1["judged"][b]["c1_lag"]) for b in bins)),
            "nsvPassLagOld": str(sum(bool(v0["judged"][b]["c1_lag"]) for b in bins))}
    for k in range(len(colours)):
        m = ci == k
        nums[f"nsvColour{names[k]}Lo"] = f"{f[m].min():+.2f}"
        nums[f"nsvColour{names[k]}Hi"] = f"{f[m].max():+.2f}"
    nums = _signed(nums)
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("nsv", nums)
    return nums


def quiet_refit_jitter_figure(write: bool = True) -> dict:
    """gwn09: the cluster's two quiet-star fits (``dr4-quiet-refit-v0``), every quiet star (``all``) and without the
    binaries and blends (``unflagged``): left, j₀ by G and colour, both; right, the share of stars the fit calls
    variable, both. Numbers ``gwj``."""
    import matplotlib.pyplot as plt
    root = support.DATA / "runs" / "dr4-quiet-refit-v0"
    A, U = (json.loads((root / w / "summary.json").read_text()) for w in ("all", "unflagged"))

    def arr(s, k):
        return np.array([[np.nan if x is None else x for x in r] for r in s[k]], float)
    ge = np.array(A["g_edges"])
    mid = 0.5 * (ge[1:] + ge[:-1])
    ok = arr(A, "n_bin") >= 20
    words = ("$BP-RP<0.85$", "0.85--1.3", "$>1.3$")
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(1.2 * ps.WIDTH, 0.5 * ps.WIDTH))
        for k in range(3):
            m = ok[:, k]
            for s, style, lab in ((A, "o--", None), (U, "o-", words[k])):
                y = (1e3 * arr(s, "j0"), arr(s, "variable"))
                kw = dict(ms=6, lw=1.5 if s is U else 1, color=ps.COLOURS[k], mfc=None if s is U else "white")
                axs[0].plot(mid[m], y[0][m, k], style, label=lab, **kw)
                axs[1].plot(mid[m], y[1][m, k], style, **kw)
        axs[0].set_ylabel("Jitter $j_0$ [ppt]")
        axs[1].set_ylabel("Share flagged variable")
        axs[0].set_ylim(0, None)
        axs[1].set_ylim(0, 1)
        for ax in axs:
            ax.set_xlabel("$G$ [mag]")
        axs[0].set_title("all open, unflagged filled", fontsize="medium")
        axs[0].legend(frameon=False)
        ps.save(fig, "gwn09_quiet_refit_jitter.pdf", write)
    r = (arr(U, "j0") / arr(A, "j0"))[ok]
    va, vu = arr(A, "variable")[ok], arr(U, "variable")[ok]
    nums = {"gwjStarsAll": f"{A['stars']:,}".replace(",", "\\,"), "gwjStarsUnflagged": f"{U['stars']:,}".replace(",", "\\,"),
            "gwjLeftOut": f"{U['flagged_left_out']:,}".replace(",", "\\,"),
            "gwjRatioLo": f"{100 * (r.min() - 1):+.1f}", "gwjRatioHi": f"{100 * (r.max() - 1):+.1f}",
            "gwjRatioMedian": f"{100 * (np.median(r) - 1):+.1f}",
            "gwjEpsMedian": f"{100 * (np.nanmedian(arr(U, 'eps')[ok] / arr(A, 'eps')[ok]) - 1):+.0f}",
            "gwjEtaAll": f"{A['eta_rms']:.3f}", "gwjEtaUnflagged": f"{U['eta_rms']:.3f}",
            "gwjVariableDrop": f"{100 * np.median(va - vu):.0f}",
            "gwjVariableAllLo": f"{va.min():.2f}", "gwjVariableAllHi": f"{va.max():.2f}"}
    nums = _signed(nums)
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("gwj", nums)
    return nums


def noise_scale_figures(write: bool = True) -> dict:
    """nsc01, the real bins under M2 (s at σ_ref, c, the population's median j and the held-out var z, by G and
    colour; open markers where the population of ln j_i is wider than 1); nsc02, the injections' ln v error at the
    bin's 10th, 50th and 90th σ percentile with its bootstrap error (filled red: the three where j fell to zero).
    Numbers ``nsc``: the verdict's checks, the real bins' ranges, the collapsed populations, and the injections'
    biases and pulls. (nsc03, the probes, from ``noise_probe_figure``.)"""
    import matplotlib.pyplot as plt
    real, inj = _noise_scale_bins()
    summ = json.loads((support.DATA / "runs" / NOISE_SCALE / "summary" / "summary.json").read_text())
    verdict = json.loads((support.DATA / "runs" / NOISE_SCALE / "verdict" / "verdict.json").read_text())
    judged = {b["bin"]: b for b in summ["bins"]}
    G_mid = np.array([0.5 * sum(r["g_range"]) for r in real])
    ci = np.array([r["ci"] for r in real])
    m2 = [r["forms"]["M2"]["fit"] for r in real]
    s = np.array([f["s_ref"] for f in m2])
    c = np.array([f["c"] for f in m2])
    sig_ref = np.array([r["sigma_ref"] for r in real])
    j_ppt = np.array([f["j_rel"] for f in m2]) * sig_ref * 1e3
    sig_j = np.array([f["sigma_j"] for f in m2])
    var_z = np.array([r["forms"]["M2"]["c1"]["all"][0] for r in real])
    colours = sorted({tuple(r["colour_range"]) for r in real})
    with ps.style():
        fig, axs = plt.subplots(1, 4, figsize=(1.6 * ps.WIDTH, 0.42 * ps.WIDTH))
        panels = ((s, "Error scale $s$ at median $\\sigma$", "log"), (c, "Slope $c$ of $\\ln s$ in $\\ln\\sigma$", None),
                  (np.maximum(j_ppt, 1e-3), "Median extra noise $j$ [ppt]", "log"),
                  (var_z, "Held-out variance of $z$", None))
        for ax, (y, label, scale) in zip(axs, panels, strict=True):
            for k, cr in enumerate(colours):
                m = ci == k
                ax.plot(G_mid[m], y[m], "-", lw=1.5, color=ps.COLOURS[k])
                wide = m & (sig_j > 1)
                ax.plot(G_mid[m & ~wide], y[m & ~wide], "o", ms=6, color=ps.COLOURS[k],
                        label=f"$BP-RP$ {cr[0]:.1f}--{cr[1]:.1f}")
                ax.plot(G_mid[wide], y[wide], "o", ms=6, mfc="white", color=ps.COLOURS[k])
            ax.set_xlabel("$G$ [mag]")
            ax.set_ylabel(label)
            if scale:
                ax.set_yscale(scale)
        axs[3].axhspan(0.97, 1.03, color="0.85", zorder=0)
        axs[3].axhline(1.0, color="k", lw=1, ls=":")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=len(colours), frameon=False, bbox_to_anchor=(0.5, 1.08))
        ps.save(fig, "nsc01_noise_scale_fits.pdf", write)
    rows = []
    for r in inj:
        f, t, m = r["forms"]["M2"]["fit"], r["truth"], r["forms"]["M2"]
        rows.append((r["bin"], r["replica"], np.array(m["ln_v"]) - np.array(t["ln_v"]), np.array(m["ln_v_err"]),
                     f["j_rel"] < 0.1, f, t))
    collapsed = [x for x in rows if x[4]]
    with ps.style():
        fig, axs = plt.subplots(1, 3, figsize=(1.6 * ps.WIDTH, 0.42 * ps.WIDTH), sharey=True)
        for q, ax in enumerate(axs):
            for b, rep, dl, e, col, _, _ in rows:
                x = b + (0.2 if rep else -0.2)
                ax.errorbar(x, 100 * dl[q], 100 * e[q], fmt="o", ms=5, color=ps.COLOURS[3] if col else ps.COLOURS[0],
                            mfc=ps.COLOURS[3] if col else "white", lw=1)
            ax.axhline(0, color="k", lw=1, ls=":")
            ax.set_xlabel("Bin ($G$ slowest, colour fastest)")
            ax.set_title(f"{(10, 50, 90)[q]}th percentile of $\\sigma$")
        axs[0].set_ylabel("Fitted minus true $\\ln v$ [\\%]")
        ps.save(fig, "nsc02_noise_scale_injections.pdf", write)
    dl = np.array([x[2] for x in rows])
    e = np.array([x[3] for x in rows])
    ok = np.array([not x[4] for x in rows])
    pulls = dl / e
    c5 = summ["c5"]
    gains = np.array([[judged[r["bin"]]["heldout_gain_vs_m0"][f] for f in ("M1", "M2", "M3", "M4", "M5")]
                      for r in real])
    c3 = np.array([max(judged[r["bin"]]["c3_ratios"][:2]) for r in real])
    worst_q = np.array([judged[r["bin"]]["c1_worst_quartile"] for r in real])
    wide = sig_j > 5
    c6 = verdict["c6"]
    nums = {
        "nscBins": str(len(real)), "nscInjections": str(len(inj)),
        "nscPassed": str(sum(bool(v) for v in verdict["passes"].values())),
        "nscChecks": str(len(verdict["passes"])),
        "nscVarZLo": f"{var_z.min():.2f}", "nscVarZHi": f"{var_z.max():.2f}",
        "nscWorstQLo": f"{100 * worst_q.min():.0f}", "nscWorstQHi": f"{100 * worst_q.max():.0f}",
        "nscTailLo": f"{np.sort(c3)[0]:.1f}", "nscTailHi": f"{np.sort(c3)[-1]:.1f}",
        "nscSLo": f"{s.min():.2f}", "nscSHi": f"{s.max():.1f}", "nscCLo": f"{c.min():+.2f}", "nscCHi": f"{c.max():+.2f}",
        "nscGainMOne": f"{np.median(gains[:, 0]):.0f}", "nscGainMTwo": f"{np.median(gains[:, 1] - gains[:, 0]):.0f}",
        "nscGainMThree": f"{np.median(gains[:, 2] - gains[:, 1]):.0f}",
        "nscGainMFour": f"{np.median(gains[:, 3] - gains[:, 1]):.0f}",
        "nscGainMFive": f"{np.median(gains[:, 4] - gains[:, 1]):.0f}",
        "nscWideBins": str(int(wide.sum())), "nscWideSigLo": f"{sig_j[wide].min():.0f}",
        "nscWideSigHi": f"{sig_j[wide].max():.0f}",
        "nscZeroJBins": str(int(np.sum(np.array([f["j_rel"] for f in m2]) < 0.01))),
        "nscCollapsed": str(len(collapsed)),
        "nscBiasTen": f"{100 * np.median(dl[ok, 0]):+.1f}", "nscBiasFifty": f"{100 * np.median(dl[ok, 1]):+.1f}",
        "nscBiasNinety": f"{100 * np.median(dl[ok, 2]):+.1f}",
        "nscBiasTenCollapsed": f"{100 * min(x[2][0] for x in collapsed):+.0f}",
        "nscErrFifty": f"{100 * np.median(e[:, 1]):.1f}",
        "nscPullTen": f"{c5['ln_v_q10']['mean']:+.1f}", "nscPullFifty": f"{c5['ln_v_q50']['mean']:+.1f}",
        "nscPullNinety": f"{c5['ln_v_q90']['mean']:+.1f}",
        "nscWidthTen": f"{c5['ln_v_q10']['width']:.1f}", "nscWidthFifty": f"{c5['ln_v_q50']['width']:.1f}",
        "nscWidthNinety": f"{c5['ln_v_q90']['width']:.1f}",
        "nscPullFiftyOk": f"{np.mean(pulls[ok, 1]):+.1f}", "nscWidthFiftyOk": f"{np.std(pulls[ok, 1], ddof=1):.1f}",
        "nscJInjLo": f"{min(x[5]['j_rel'] for x in rows if not x[4]):.2f}",
        "nscJInjHi": f"{max(x[5]['j_rel'] for x in rows if not x[4]):.2f}",
        "nscSigBZero": str(int(sum(x[5]["sigma_b"] < 0.05 for x in rows))),
        "nscCSixStars": str(c6["stars"]), "nscCSixNew": f"{c6['new_chi2_median']:.3f}",
        "nscCSixOld": f"{c6['old_chi2_median']:.3f}", "nscCSixOldFail": f"{100 * c6['old_fail_01']:.1f}",
        "nscSkyGain": f"{verdict['sky_term']['total_gain']:.0f}", "nscSkyImproved": str(verdict["sky_term"]["bins_improved"]),
    }
    for k, (b, _rep, d, _e, _col, f, t) in zip(("A", "B", "C"), collapsed, strict=False):
        nums.update({f"nscCol{k}Bin": str(b), f"nscCol{k}STrue": f"{t['s_ref']:.2f}", f"nscCol{k}SFit": f"{f['s_ref']:.2f}",
                     f"nscCol{k}CTrue": f"{t['c']:+.2f}", f"nscCol{k}CFit": f"{f['c']:+.2f}",
                     f"nscCol{k}Ten": f"{100 * d[0]:+.0f}", f"nscCol{k}Fifty": f"{100 * d[1]:+.0f}",
                     f"nscCol{k}Ninety": f"{100 * d[2]:+.0f}"})
    for key, word in (("c1_sigma_quartiles", "Quart"), ("c1_psi", "Psi"), ("c1_sky", "Sky"), ("c1_lag", "Lag"),
                      ("c1_ecliptic", "Ecl"), ("fov", "Fov"), ("c2", "Two"), ("c3", "Three"), ("c4_ok", "Four")):
        nums[f"nscFail{word}"] = str(sum(not judged[r["bin"]][key] for r in real))
    five = np.array([judged[r["bin"]]["c3_ratios"][2] for r in real if r["bin"] != 4])
    eps = np.array([f["eps"] for f in m2])
    nums.update({"nscFiveLo": f"{five.min():.1f}", "nscFiveHi": f"{five.max():.1f}",
                 "nscFiveBinFour": f"{judged[4]['c3_ratios'][2]:.0f}", "nscFThree": f"{summ['f3_chi2']:.0f}",
                 "nscEpsLo": f"{100 * eps.min():.2f}", "nscEpsHi": f"{100 * eps.max():.2f}"})
    iv = np.array([r["forms"]["M2"]["c1"]["all"][0] for r in inj])
    it = np.array([max(r["forms"]["M2"]["c3"]["above_3"], r["forms"]["M2"]["c3"]["below_3"])
                   / r["forms"]["M2"]["c3"]["pred_3_each_side"] for r in inj])
    nums.update({"nscInjVarZLo": f"{iv.min():.2f}", "nscInjVarZHi": f"{iv.max():.2f}",
                 "nscInjTailLo": f"{it.min():.1f}", "nscInjTailHi": f"{it.max():.1f}"})
    for key, word in (("c1_worst_psi", "Psi"), ("c1_worst_sky", "Sky"), ("c1_worst_lag", "Lag"),
                      ("c1_worst_ecliptic", "Ecl")):
        nums[f"nscWorst{word}"] = f"{100 * max(judged[r['bin']][key] for r in real):.0f}"
    fov = np.array([judged[r["bin"]]["fov_ln_ratio"] for r in real])
    faint = [judged[r["bin"]] for r in real if r["g_range"][0] >= 11.6]
    nums.update({"nscFovLo": f"{fov.min():+.2f}", "nscFovHi": f"{fov.max():+.2f}",
                 "nscCTwoFaintLo": f"{min(j['c2_slope'] for j in faint):.1f}",
                 "nscCTwoFaintHi": f"{max(j['c2_slope'] for j in faint):.1f}",
                 "nscCTwoModelLo": f"{min(j['c2_model'] for j in faint):.0f}",
                 "nscCTwoModelHi": f"{max(j['c2_model'] for j in faint):.0f}"})
    b13 = next(r for r in real if r["bin"] == 13)["forms"]["M2"]["fit"]
    jn = np.exp(b13["ln_j"] + b13["sigma_j"] * GH_NODES)
    nums.update({"nscThirteenMu": f"{b13['ln_j']:.0f}", "nscThirteenSig": f"{b13['sigma_j']:.0f}",
                 "nscThirteenJSix": f"{jn[5]:.1f}", "nscThirteenS": f"{b13['s_ref']:.1f}",
                 "nscThirteenC": f"{b13['c']:+.2f}"})
    nums.update({"nscChosenMOne": str(summ["forms_chosen"]["M1"]), "nscChosenMTwo": str(summ["forms_chosen"]["M2"])})
    nums = _signed(nums)
    if write:
        support.replace_numbers("nsc", nums)
    return nums


def _signed(nums: dict) -> dict:
    """A leading sign as a maths sign (a hyphen otherwise)."""
    return {k: (rf"\ensuremath{{{v[0]}}}{v[1:]}" if v[:1] in "+-" else v) for k, v in nums.items()}


def noise_probe_numbers(write: bool = True) -> dict:
    """Numbers ``nsp`` from the probes on disk (``NOISE_PROBE``; those not yet run are skipped): the laptop's refit
    of injection 8 against the cluster's, injection 18 without the star signal, injection 0 without the signal and
    without the outliers, and the cluster's L-BFGS iteration counts."""
    root = support.DATA / "runs" / NOISE_PROBE

    def rec(name, tag="free"):
        p = root / name
        if not p.exists():
            return None
        return next((json.loads(x) for x in p.read_text().splitlines() if json.loads(x)["tag"] == tag), None)

    _, inj = _noise_scale_bins()
    by_index = {r["bin"] + 25 * r["replica"]: r["forms"]["M2"] for r in inj}
    its = [m["fit"]["iterations"] for m in by_index.values()]
    nums = {"nspItLo": str(min(its)), "nspItHi": str(max(its))}
    r8 = rec("inject_8_repro.jsonl")
    if r8:
        c8 = by_index[8]["fit"]
        nums.update({"nspEightJLaptop": f"{r8['j_rel']:.2f}", "nspEightBLaptop": f"{r8['b_rel']:.3f}",
                     "nspEightJCluster": f"{c8['j_rel']:.2f}", "nspEightBCluster": f"{c8['b_rel']:.1f}",
                     "nspEightFiftyLaptop": f"{100 * r8['dlnv'][1]:+.0f}",
                     "nspEightFiftyCluster": f"{100 * (by_index[8]['ln_v'][1] - inj[8]['truth']['ln_v'][1]):+.1f}",
                     "nspEightDeltaNll": f"{r8['nll_train'] - c8['nll']:.0f}"})
    for name, key in (("inject_8_signal_0.jsonl", "EightNoSig"), ("inject_0_signal_0.jsonl", "ZeroNoSig"),
                      ("inject_0_nooutlier.jsonl", "ZeroNoOut"), ("inject_18_signal_0.jsonl", "EighteenNoSig")):
        r = rec(name)
        if r:
            nums.update({f"nsp{key}J": f"{r['j_rel']:.2f}", f"nsp{key}S": f"{r['s_ref']:.2f}",
                         f"nsp{key}STrue": f"{r['truth']['s_ref']:.2f}", f"nsp{key}C": f"{r['c']:+.2f}",
                         f"nsp{key}CTrue": f"{r['truth']['c']:+.2f}", f"nsp{key}B": f"{r['b_rel']:.1f}",
                         f"nsp{key}Ten": f"{100 * r['dlnv'][0]:+.1f}", f"nsp{key}Fifty": f"{100 * r['dlnv'][1]:+.1f}",
                         f"nsp{key}Ninety": f"{100 * r['dlnv'][2]:+.1f}"})
    prof = root / "inject_0_profile.jsonl"
    if prof.exists():
        rows = [json.loads(x) for x in prof.read_text().splitlines()]
        free = next(r for r in rows if r["tag"] == "free")
        nums["nspProfFreeNll"] = f"{free['nll_train']:.1f}"
        nums["nspProfFreeMatches"] = "yes" if abs(free["nll_train"] - by_index[0]["fit"]["nll"]) < 0.5 else "no"
        for r in rows:
            if "mj_fixed" in r:
                w = {"-0.511": "Six", "-1.204": "Three", "-2.303": "One", "-4.605": "Hundredth"}[f"{r['mj_fixed']:.3f}"]
                nums.update({f"nspProf{w}Delta": f"{r['nll_train'] - free['nll_train']:.0f}",
                             f"nspProf{w}It": str(r["iterations"]), f"nspProf{w}B": f"{r['b_rel']:.1f}",
                             f"nspProf{w}Fifty": f"{100 * r['dlnv'][1]:+.1f}"})
    for b, word in ((0, "Zero"), (13, "Thirteen")):
        p = root / f"real_{b}.json"
        if p.exists():
            r = json.loads(p.read_text())
            for way, w in (("logmean", "Log"), ("mean", "Mean")):
                x = r[way]
                nums.update({f"nspReal{word}{w}VarZ": f"{x.get('var_z', x.get('var_z_clipped5')):.3f}",
                             f"nspReal{word}{w}Three": f"{100 * x['above3']:.2f}",
                             f"nspReal{word}{w}QLo": f"{min(x['quartiles']):.2f}",
                             f"nspReal{word}{w}QHi": f"{max(x['quartiles']):.2f}"})
    nums = _signed(nums)
    if write:
        support.replace_numbers("nsp", nums)
    return nums


def _probe_table(b: int):
    """Bin b's table as the campaign read it (``noise-scale-fit``: the held-out sky dropped, ≤ 6 000 stars, seed b),
    its σ_ref, the bin's σ percentiles and the visit halves."""
    from gaia_asteroseismology.star_inference import pair_noise as pn
    from gaia_asteroseismology.tasks import noise_scale as ns
    from gaia_asteroseismology.validation.held_out_sky import leave_out
    g_range, c_range, _, _ = ns.bin_edges(b)
    paths = [support.DATA / "runs" / "dr4-short-lag-v2" / "short-lag" / f"short_lag_{i:04d}.npz" for i in range(32)]
    table = pn.read_bin(paths, g_range, c_range, keep=lambda s: ~leave_out(s, "test"), min_pairs=12, max_stars=6000,
                        seed=b)
    table["ell"] = np.zeros(table["n_stars"])                    # M2 does not use ℓ
    sig = np.r_[table["sigma1"], table["sigma2"]]
    half = pn.split_by_visit(table, seed=b)
    return table, float(np.median(sig)), np.quantile(sig, ns.SIGMA_QUANTILES), half == 0, half == 1


def noise_probe(index: int, mode: str, *args) -> list:
    """Injection ``index`` of the campaign again on the laptop (same table, truth and seeds), M2 crossed-fitted, one
    record per fit to ``NOISE_PROBE/inject_<index>_<mode>.jsonl``. ``mode``: ``repro``; ``signal S`` (the star signal
    scaled by S); ``nooutlier`` (truth ε = 0); ``profile LNJ ...`` (μ_j fixed at each ln j, σ_ref units, the rest
    fitted). Each record: the fitted globals, the training NLL, the held-out log likelihood, fitted minus true ln v at
    the σ percentiles, the held-out var z."""
    import time

    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference import pair_noise as pn
    from gaia_asteroseismology.tasks import noise_scale as ns
    b = index % ns.N_BINS
    table, sigma_ref, sig_q, train, test = _probe_table(b)
    rng = np.random.default_rng(1000 + index)
    truth = {"s_ref": float(rng.uniform(*ns.TRUTH_S)), "c": float(rng.uniform(*ns.TRUTH_C)), "j": ns.TRUTH_J,
             "eps": ns.TRUTH_EPS}
    if mode == "signal":
        truth["signal"] = float(args[0])
    if mode == "nooutlier":
        truth["eps"] = 0.0
    table["d"], sim = pn.simulate(table, truth, seed=2000 + index)
    sr = sim["sigma_ref"]
    true_lnv = np.log(truth["s_ref"] * (sig_q / sr) ** truth["c"] * sig_q ** 2 + (ns.TRUTH_J * sr) ** 2)
    kw = {"sigma_ref": sigma_ref, "ell_ref": 0.0, "max_iter": 3000}
    out = support.DATA / "runs" / NOISE_PROBE / f"inject_{index}_{mode}{'_' + args[0] if mode == 'signal' else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []

    def report(tag, f, t0, extra=None):
        held = pn.offsets(table, f, train)
        ev = pn.evaluate(table, f, test, train=train, offsets=held)
        g = ns._globals(f)
        rec = {"index": index, "bin": b, "mode": mode, "tag": tag,
               "truth": {k: truth[k] for k in ("s_ref", "c", "j", "eps")} | {"signal": truth.get("signal", 1.0)},
               **{k: g[k] for k in ("s_ref", "c", "j_rel", "sigma_j", "b_rel", "sigma_b", "eps")},
               "nll_train": f["nll"], "heldout_ll": float(np.sum(ev["star_log_predictive"])),
               "dlnv": (pn.log_v(f, sig_q) - true_lnv).tolist(),
               "var_z": pn.cells(table, ev["z"], test, np.zeros(table["n_stars"], int))["all"][0],
               "converged": f["converged"], "iterations": f["iterations"], "seconds": round(time.time() - t0, 1),
               **(extra or {})}
        records.append(rec)
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    t0 = time.time()
    base = pn.fit_crossed(table, "M2", train, test, **kw)
    report("free", base, t0)
    if mode == "profile":
        free = pn.FREE["M2"]
        pn.FREE["M2"] = tuple(k for k in free if k != "mj")
        try:
            for lnj in map(float, args):
                t0 = time.time()
                start = pn._params(base)
                start["mj"] = jnp.asarray(lnj)
                first = pn.fit_form(table, "M2", train, start=start, **kw)
                f = pn.fit_crossed(table, "M2", train, test, start=pn._params(first), **kw)
                report(f"mj={lnj:+.3f}", f, t0, {"mj_fixed": lnj})
        finally:
            pn.FREE["M2"] = free
    return records


def real_probe(b: int) -> dict:
    """Real bin b refitted under M2 as the campaign did, and its held-out z two ways: V at exp⟨ln j_i⟩, exp⟨ln b_i⟩
    (the campaign's C1) and V at ⟨j_i²⟩, ⟨b_i⟩ (the posterior means the variance needs). Writes
    ``NOISE_PROBE/real_<b>.json``: each way's var z (clipped at 5), the share beyond 3 and 5, the σ-quartile cells."""
    import time

    from gaia_asteroseismology.star_inference import pair_noise as pn
    from gaia_asteroseismology.tasks import noise_scale as ns
    t0 = time.time()
    table, sigma_ref, _, train, test = _probe_table(b)
    f = pn.fit_crossed(table, "M2", train, test, sigma_ref=sigma_ref, ell_ref=0.0, max_iter=3000)
    held = pn.offsets(table, f, train)
    ev = pn.evaluate(table, f, test, train=train, offsets=held)
    post = np.exp(pn.star_posterior(table, f, train))
    xn, _ = pn._nodes()
    lnj = float(f["mj"]) + np.exp(float(f["lsj"])) * xn
    lnb = float(f["mb"]) + np.exp(float(f["lsb"])) * xn
    ej2 = np.sum(post.sum(axis=2) * np.exp(2 * lnj)[None, :], axis=1)
    eb = np.sum(post.sum(axis=1) * np.exp(lnb)[None, :], axis=1)
    idx = np.flatnonzero(test)
    s1, s2, _, lam, _ = (a[idx] for a in pn._units(table, sigma_ref))
    star = table["star"][idx]
    u = pn.scale_at(f, s1 * sigma_ref, 1) * s1 ** 2 + pn.scale_at(f, s2 * sigma_ref, 2) * s2 ** 2
    V_mean = u + 2 * ej2[star] + eb[star] * lam
    g = ns._globals(f)
    out = {"bin": b, "stars": table["n_stars"], "seconds": round(time.time() - t0),
           **{k: g[k] for k in ("s_ref", "c", "j_rel", "sigma_j", "b_rel", "sigma_b", "eps")},
           "V_ratio_median": float(np.median(V_mean / ev["V"]))}
    for name, z in (("logmean", ev["z"]), ("mean", ev["r"] / np.sqrt(V_mean + held[1][star]))):
        c1 = pn.cells(table, z, test, np.zeros(table["n_stars"], int))
        out[name] = {"var_z": c1["all"][0], "above3": float(np.mean(np.abs(z) > 3)),
                     "above5": float(np.mean(np.abs(z) > 5)),
                     "quartiles": [x[0] for lagq in c1["sigma_quartile"] for x in lagq]}
    p = support.DATA / "runs" / NOISE_PROBE / f"real_{b}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    return out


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
    if sys.argv[1:2] == ["quiet-refit"]:      # python studies/124_giants_white_noise.py quiet-refit all|unflagged [N]
        quiet_refit(sys.argv[2], stars=int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif sys.argv[1:2] == ["quiet-refit-v2-figures"]:     # qrw01: the daily drift, read
        quiet_refit_v2_figures()
    elif sys.argv[1:2] == ["quiet-refit-v1-figures"]:     # qrv01–04: the instrument without the windows, read
        quiet_refit_v1_figures()
    elif sys.argv[1:2] == ["quiet-refit-figure"]:
        quiet_refit_figure()
    elif sys.argv[1:2] == ["noise-probe"]:     # noise-probe INDEX repro|nooutlier|signal S|profile LNJ...
        noise_probe(int(sys.argv[2]), sys.argv[3], *sys.argv[4:])
    elif sys.argv[1:2] == ["real-probe"]:      # real-probe BIN
        real_probe(int(sys.argv[2]))
    elif sys.argv[1:2] == ["noise-scale-figures"]:
        noise_scale_figures()
    elif sys.argv[1:2] == ["six-hour"]:
        six_hour_check()
    elif sys.argv[1:2] == ["noise-scale-v1-figures"]:
        noise_scale_v1_figures()
    elif sys.argv[1:2] == ["quiet-refit-jitter"]:
        quiet_refit_jitter_figure()
    elif sys.argv[1:2] == ["extinction"]:
        extinction_figure()
    elif sys.argv[1:2] == ["renormalisation"]:
        renormalisation_figure()
    elif sys.argv[1:2] == ["renormalisation-test"]:     # the quiet stars against lag (writes test.json)
        renormalisation_test()
    elif sys.argv[1:2] == ["renormalisation-test-figures"]:
        renormalisation_test_figures()
    elif sys.argv[1:2] == ["renormalisation-bump"]:     # the day-scale excess at G ≈ 11: the stars' or the instrument's
        renormalisation_bump()
    elif sys.argv[1:2] == ["tail-sources"]:             # rtl01: where the pairs' heavy tails come from
        print(json.dumps(tail_sources()["numbers"], indent=1))
    elif sys.argv[1:2] == ["sigma-term-diagnostics"]:   # rsg01: what the G ≈ 11 day-scale excess is made of
        sigma_term_diagnostics()
    elif sys.argv[1:2] == ["noise-parts-figures"]:   # rnp01, rnp02: the noise-parts prototype read
        noise_parts_figures()
    elif sys.argv[1:2] == ["blending-test"]:     # do blends drive the quiet stars' noise (DR4 book table)
        blending_test()
    elif sys.argv[1:2] == ["ccd-sample-fetch"]:         # the per-CCD sample, login node in tmux (Alexandre)
        args = sys.argv[2:]
        ccd_sample_fetch(int(args[args.index("--part") + 1]) if "--part" in args else 0,
                         int(args[args.index("--parts") + 1]) if "--parts" in args else 1)
    elif sys.argv[1:2] == ["ccd-pilot-fetch"]:          # 12 quiet stars' per-CCD photometry by DataLink (laptop)
        ccd_pilot_fetch()
    elif sys.argv[1:2] == ["ccd-pilot-figures"]:        # pcd01–04: inside a transit
        print(json.dumps(ccd_pilot_figures(), indent=1))
    elif sys.argv[1:2] == ["transit-flags-figures"]:    # tfl01–03: the flags over every star
        transit_flags_figures()
    elif sys.argv[1:2] == ["slow-term-tests"]:          # stt01–04: where the slow term comes from
        slow_term_figures()
    elif sys.argv[1:2] == ["slow-excess-figures"]:      # sxg01–04: the slow term in the giants
        slow_excess_figures()
    elif sys.argv[1:2] == ["noise-model-concept"]:      # nmt01–02: the noise model's terms, and what a giant adds
        noise_model_concept_figures()
    elif sys.argv[1:2] == ["noise-refit-v3-figures"]:   # nrv01–02: the refit v3 read in full
        print(json.dumps(noise_refit_v3_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-refit-fov-figures"]:   # nfv01–02: the refit on known fields read
        print(json.dumps(noise_refit_fov_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-refit-periods-figures"]:   # npd01–02: the refit by mission period
        print(json.dumps(noise_refit_periods_figures(), indent=1))
    elif sys.argv[1:2] == ["ccd-sample-figures"]:       # ccs01–04: the gate and saturation from the CCDs
        print(json.dumps(ccd_sample_figures(), indent=1))
    elif sys.argv[1:2] == ["saturation-relation-figures"]:   # csr01: the error ratio for the CCDs
        print(json.dumps(saturation_relation_figures(), indent=1))
    elif sys.argv[1:2] == ["rotation-figures"]:      # rot01–05: rotating stars or the instrument
        print(json.dumps(rotation_vs_instrument_figures(), indent=1))
    elif sys.argv[1:2] == ["saturation-share-figure"]:   # csr03: how much of the day-scale covariance saturation explains
        print(json.dumps(saturation_share_figure(), indent=1, default=float))
    elif sys.argv[1:2] == ["early-epochs-figures"]:     # eep01–03: does the drift live in the early epochs
        print(json.dumps(early_epochs_figures(), indent=1))
    elif sys.argv[1:2] == ["estimator-referee-figures"]:   # erf01–02: which estimator of the slow term is right
        print(json.dumps(estimator_referee_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-v1-group-identity"]:  # vsg01: the noisier group against the spectra's labels
        print(noise_v1_group_identity()["numbers"])
    elif sys.argv[1:2] == ["noise-v1-remaining-group"]:  # vsr01–03: the group the hot cut leaves, the G ≈ 13 test
        print(json.dumps(noise_v1_remaining_group()["groups"], indent=1))
    elif sys.argv[1:2] == ["noise-calibration-coverage"]:  # ncs02: calibration stars against T1's targets, G × colour
        print(noise_calibration_coverage()["numbers"])
    elif sys.argv[1:2] == ["noise-calibration-hr"]:  # ncs01: the calibration sample on the HR and Kiel diagrams
        print(noise_calibration_hr()["numbers"])
    elif sys.argv[1:2] == ["noise-v1-hot-stars"]:  # vsh01–06: the hot stars' cut, pulsator tests and sky
        if "--refresh" in sys.argv:                  # the per-star table (~20 s) and periodograms (~10 min) again
            noise_v1_hot_stars_table(refresh=True)
            noise_v1_hot_stars_periodograms(refresh=True)
        for smp in ("fit", "all"):
            print(json.dumps(noise_v1_hot_stars_cut(sample=smp)["total"]))
        print(json.dumps(noise_v1_hot_stars_sky()["regions"], indent=1))
        print(json.dumps(noise_v1_hot_stars_pulsators()["examples"], indent=1))
    elif sys.argv[1:2] == ["noise-v1-astrometry"]:     # vsa: the noisier group against DR4's astrometry
        print(noise_v1_astrometry()["numbers"])
    elif sys.argv[1:2] == ["noise-v1-scan-figures"]:   # vsp01–02: the noisier group against the scan angle
        r = noise_v1_scan_figures()
        print(r["numbers"], r["stars_used"])
    elif sys.argv[1:2] == ["noise-v5-star-v1-figures"]:   # vso01–04: v1 of the per-star fit, read
        r = noise_v5_star_v1_figures(scan="--no-scan" not in sys.argv)
        print(r["verdict"]["tests"], r["verdict"]["go"], r["numbers"])
    elif sys.argv[1:2] == ["noise-v5-star-figures"]:   # vsf01–04: v5 as each star's likelihood, read
        print(json.dumps(noise_v5_star_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-v5-star-v3-figures"]:   # vtr01–02: v3 beside v2, held out, and what did it
        print(json.dumps(noise_v5_star_v3_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-v5-star-v4-figures"]:   # wkt01–02, vfo01: v4's read, the weeks term by colour
        print(json.dumps(noise_v5_star_v4_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-refit-v5-figures"]:   # rvf01–03: the refit v5 read, every G and lag bin held out
        print(json.dumps(noise_refit_v5_figures(), indent=1))
    elif sys.argv[1:2] == ["instrument-events"]:        # evt01: the common drift against Gaia's events
        print(json.dumps(instrument_events_figure(), indent=1))
    elif sys.argv[1:2] == ["noise-refit-figures"]:     # nrf01–06: the noise model refitted in full, read
        print(json.dumps(noise_refit_figures(), indent=1))
    elif sys.argv[1:2] == ["noise-model-figures"]:
        noise_model_figures()
    else:
        main()
