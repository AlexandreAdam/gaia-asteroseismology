"""
Study 83: the DR4 campaign, from DR4's tables to the per-star stage's pilot, every step on the cluster (T1.18; audit D6).

DR4 comes from rusty's Gaia mirror (``SOURCE = "mirror"``, decided 2026-12-01): study 102's ``dr4-mirror-v0`` selects
and pre-cuts in DR4 itself and writes the pre-cut stars, the quiet stars, the scan law and 256 raw batches of each
(``INPUTS``). The fallback (``"archive"``): study 81 downloads DR4's tables, study 82 identifies the list's stars,
pre-cuts them (``dr4-list-v0``) and fetches their epochs. Then:

**Run ``dr4-campaign-v0``** (Slurm; planned after the fetch, on the machine that submits, so that its arrays are
   sized from the fetched ids):

   ===============  ======================  =========================================================================
   stage            task                    what it does
   ===============  ======================  =========================================================================
   clean-list       epochs-to-clean         each raw batch of the list to a clean file (``PER_TASK`` batches a task)
   clean-quiet      epochs-to-clean         the same for the quiet stars
   quiet            quiet-epochs            the quiet stars' G rows into the instrument fit's input
   instrument       instrument-fit          jitter j(Ω, G, colour), outliers, the drift d(t)
   dust             dust-prior              each pre-cut star's prior on A₀ (16 shards), at ``ZERO_POINT``
   dust-summary     dust-prior-summary      the shards into one file
   metallicity      metallicity-validation  DR4's GSP-Spec and GSP-Phot against APOGEE and GALAH (study 61's)
   infrared         infrared-match          each pre-cut star's 2MASS J, H, K_s (AllWISE, study 42's catalogue)
   thermometer      thermometer             each star's (ℓ, τ, [Fe/H]) and covariance (``THERMO_TASKS`` shards)
   thermo-summary   thermometer-summary     the shards into ``thermometer.npz``, the population fit's measurements
   pilot            pilot-select            the stage's pilot: 2000 stars in (G epochs × S/N) cells, rich oversampled
   stars            star-stage              the pilot's stars by production's route (P2, 2026-12-01, as the rehearsal
                                            v1 runs it): study 62's network proposing, importance sampling under the
                                            exact likelihood (LSP in), 4 096 draws, k̂ flagging, every draw stored; the
                                            thermometer's (ℓ, τ) as the network's context (A100s)
   merge            star-merge              the shards into ``stars.h5``, with each star's LSP-capture flag
   rung1            star-stage              the ladder's rung 1: the flagged and failed stars again at 16 384 draws
   merge1           star-merge              the rung merged over the stage (``--over-stage merge``)
   ===============  ======================  =========================================================================

   **The pilot** (decided 2026-11-28): the grid costs ~5 A100-minutes a star, so T1's ~1.6 × 10⁵ stars (DR3's count,
   study 37) would be ~13 000 GPU-hours, a month on the 16 GPUs a user may hold; the pilot is 2000 stars, ~170
   GPU-hours, drawn in cells of G epochs (sparse < 55, typical 55–94, rich ≥ 95: lab notebook A62, WP12) × study 55's
five S/N strata, 125 a cell, 150 for the rich. The whole of T1 waits for the NPE method (T1.19 (d)); in the staged first
look at DR4 (``design/T1_production_rehearsal_and_dr4_first_look.md``, proposed) the pilot is step D2. The population fit waits for a
   population sample (the staged first look's D4): a stratified pilot is not one.

The run holds 15 jobs (≤ 50) and, at 10⁶ pre-cut stars, 404 array tasks (≤ 500 submitted): clean-list 100, clean-quiet
30, dust 16, thermometer 50, stars 100, rung1 100, the rest one each. CPU stages go to ``genx`` (rusty's shared nodes) with one core each, sized
from the laptop: ~10 s a batch of 1000 stars to clean (three bands), 0.3 s per 1000 quiet stars to gather, study 63's
fit at 3 × 10⁴ quiet stars (5–10 min) scaled to 3 × 10⁵. With the NPE route (P2) a star takes about 10 A100-seconds
and a task's setup and compilation about 5 minutes (study 87; the rehearsal's pilot r2: 9 s a star in the median), so
20 stars a task take about 10 minutes: worst case 200 GPU-hours (100 + 100 A100 tasks of 1 h), expected about 15
(the grid's ~170 avoided) and ~190 CPU-hours besides the GPU tasks' cores (the thermometer: 0.1 s a star, ~30
CPU-hours at 10⁶ stars, 100 worst case). **Before submitting**: MARCS's tables copied to ``BC_GRID`` on ceph (24 MB, not
in git), the AllWISE catalogue run (``infrared-catalogue-v0``) present, study 61's survey files present. Wall time: the CPU stages under two
hours once running; the pilot's stage some 12 hours at 16 GPUs at once (the per-user cap), a day at worst.

**Run ``dr4-thermometer-v2``: the thermometer without GSP-Phot** (decided 2026-12-02 by Alexandre;
``DR4_CAMPAIGN_STEP=thermometer``; v2 on 2026-12-03: v1 read DR4's GSP-Spec flags as numbers and found no clean star,
so it runs again with its own ``metallicity`` validation first, ``tasks.metallicity.clean_gspspec`` fixed). On DR4's band stars GSP-Phot's [M/H] reads 0.24 dex above GSP-Spec with 0.26 dex
scatter and piles at its grid's edge (+0.8), so the ladder keeps clean GSP-Spec only; every other star is fitted at the
population's [Fe/H] (−0.2 ± 0.3), its spread carried into (ℓ, τ). The campaign's thermometer (GSP-Phot in) was
cancelled. Stages: ``metallicity`` (the campaign's validation again, 30 min), ``thermometer`` (the campaign's, the same inputs, 100 genx tasks of one core, 8 GB, 8 h; 54–57
min measured for the two r3 tasks that finished with the table cache, 99b6ad1; v2 on 2026-12-03: 53 min to
2.9 h on identical shards, 31 past 3 h, by node, so 8 h), ``thermo-summary``, and ``slim`` (the book's copy without covariances, ~120 MB
to fetch). 4 jobs, 103 tasks, worst case ~300 CPU-hours, expected ~100; at 50 genx jobs at once two waves, ~2 h. The
bright pilot (below) and the law (study 84) read its ``thermo-summary/thermometer.npz``.

**Run ``dr4-thermometer-v3``: the step at 3 800 K fixed** (2026-12-03, Alexandre; ``DR4_CAMPAIGN_STEP=thermometer-v3``).
v1 and v2 dropped the likelihood's −Σ log σ_x while the floors jumped at 3 800 K, so every star near 3 800 K was offered
~2 nats more below it, and the stars within ~100 K piled below the boundary (2.4 times as many per kelvin below as
above on DR4; study 117, the DR4 book's "A step at 3 800 K"). v3 restores the term and ramps the floors over
3 600–4 000 K. Stages: ``thermometer`` (v2's inputs and its metallicity validation, on ``THERMO_V3_NODES`` = 4 whole
rome nodes, 128 cores, 500 GB, 1.5 h each: 128 worker processes a node, ~700 000 stars a node, 1 400 at a time
(``THERMO_CHUNK``), checkpointed every 5 min;
v2's 100 one-core genx tasks took ~8 h of wall time for ~90 CPU-hours of work, held back by the 50-job limit and
shared, slower genx nodes), ``thermo-summary``, ``slim``. 3 jobs, 6 tasks; worst case 768 core-hours (4 × 128 × 1.5 h),
expected ~100 (~10–20 min a node of fitting). On ceph: 100 shards (~1.8 GB), the summary (~0.4 GB) and the slim copy (~180 MB). The pilots and the law
switch to its summary once it is read.

**Run ``dr4-bright-grid-v0``: the first look's per-star stage** (decided 2026-12-02 by Alexandre;
``DR4_CAMPAIGN_STEP=bright``). The faint stars' coverage failure is unexplained (A66: background and Laplace ruled out,
the template control fails too) and sbc-v0 has not run, so the first look runs the grid, the deterministic route with
no network, on the stars whose likelihoods are sharpest: S/N ≥ 3 at first, S/N ≥ 1 once sbc-v0 found the inference
calibrated where the data inform (2026-12-02, A66; below S/N ~1 the posterior is the prior's). The campaign's NPE pilot, stars, rung1 and merge1 were
cancelled before they started; this run reads the campaign's ``clean-list`` and ``instrument`` and ``dr4-thermometer-v2``'s summary:

   ======  ============  ======================================================================================
   stage   task          what it does
   ======  ============  ======================================================================================
   pilot   pilot-select  S/N ≥ 1 in study 55's two top bands, 1–3 and ≥ 3 (``BRIGHT_STRATA``), at most 150 in
                         each of the six cells (sparse, typical, rich × the two bands; ``BRIGHT_CELL_COUNTS``; all
                         of a cell with fewer), inside T1's band by the thermometer: at most 900 stars. 1 genx task,
                         16 GB, 2 h
   stars   star-stage    the grid (``--method grid``, the fixed blend prior, ``STAGE_OPTIONS``: 8 LSP bands, 15
                         min a star at most, 225 min a task): ``BRIGHT_TASKS`` = 90 tasks of 10 stars, one A100 and
                         one CPU each, 32 GB, 4 h
   merge   star-merge    the shards into ``stars.h5``: the first look's end (study 84 reads it). 1 genx task
   ======  ============  ======================================================================================

3 jobs, 92 tasks; worst case 360 A100-hours (90 × 4 h), expected ~75 (900 stars × ~5 A100-min); at 16 GPUs at once
six waves, ~5–6 h of wall time. On ceph: ``pilot.h5`` (~5 MB), 45 shards and ``stars.h5`` (a few hundred MB at most).
A stratified bright pilot is not a population sample: the law on it (study 84) is a check, not the result.

**Run ``dr4-bright-grid-v1``: the bright pilot again** (2026-12-03, Alexandre; ``DR4_CAMPAIGN_STEP=bright-v1``). v0
stopped at 142 stars: its light curves kept the five May-2015 common-dimming windows, which pulled ν_max low, and its star
tasks ran out of memory after ~4 stars. v1 takes the inputs adopted since:

   ==========  ===============  ===================================================================================
   stage       task             what it does
   ==========  ===============  ===================================================================================
   clean-list  epochs-to-clean  the list's 256 raw batches cleaned again, the common windows dropped (register C7;
                                counted ``in_common_windows``): 43 genx tasks of 6 batches, 1 core, 8 GB, 1 h
   pilot       pilot-select     v0's strata and cells (S/N 1–3 and ≥ 3 × sparse, typical, rich; ≤ 900 stars), the
                                held-out sky skipped, on the kept instrument refit (``dr4-bright-grid-v0/instrument``)
                                and thermometer v2's summary: 1 genx task, 16 GB, 3 h (v0's took 1 h 45 min)
   ==========  ===============  ===================================================================================

2 jobs, 44 tasks; worst case 46 CPU-hours, ~1 h to clean then ≤ 2 h to select. On ceph: 256 clean files (~6 MB) and
their summaries, ~1.5 GB; ``pilot.h5`` (~5 MB) and ``candidates.npz`` (~45 MB). Thermometer v2's summary must exist
when the pilot starts; if not, the pilot fails at once and ``resubmit`` reruns it alone. No per-star stage: its run
follows once one DR4 star's memory and time are measured on the current code.

**Run ``dr4-rvsxp-labels-v0``: the RVS and XP labels cut to our stars** (2026-12-03, Alexandre;
``DR4_CAMPAIGN_STEP=rvsxp-cut``). A file of labels from RVS and XP spectra fits for our stars, given to Alexandre
(``~/ceph/gaia_dr4_rvsxp_labels.parquet``: ``rvsxp_teff``, ``rvsxp_logg``, ``rvsxp_m_h``, ``rvsxp_alpha_m``), is 20 GB,
too large to fetch (~2 h). One genx task (``labels-cut``) reads its footer (schema, rows, row groups: ``schema.json``)
and keeps the rows of the pre-cut stars (``PRECUT``, 2.78 × 10⁶, by the file's key) and its numeric ``rvsxp_*``
columns, floats as float32: ``labels.npz``, ~2.78 × 10⁶ × (key + a few columns) ≈ 100 MB to fetch. 4 CPUs (the
Parquet reader's threads), 32 GB, 2 h; 1 job, worst 8 core-hours; it reads the 20 GB once and writes two files.

**Run ``dr4-thermometer-v4``: T_eff and [M/H] from the spectra** (2026-12-03, Alexandre: "RVS/XP temperature becomes the
standard"; ``DR4_CAMPAIGN_STEP=thermometer-v4``; PLAN T1.23). The labels (``dr4-rvsxp-labels-v0``'s ``labels.npz``; Andy
Casey's χ² fits of model spectra) scatter by ~30 K against APOGEE in T1's band, three times less than our colours, but
already use Gaia's colours: each usable star's T_eff (σ 30 K, the scatter, not the reported error) is taken from them
alone and the photometry gives A₀ and L at each T_eff (``stars.thermometer.fit_star``'s ``teff_obs``, a cut, no
feedback from the colours to T); [M/H] from them too (σ 1.2 × reported, ≥ 0.03 dex), before GSP-Spec
(``stars.spectral_labels``). Stars without usable labels (~0.4 %) keep v3's photometric fit (``teff_source`` 0). v3's
inputs otherwise; its four whole rome nodes (128 workers, 1.5 h each), the summary and the slim copy: 3 jobs, 6 tasks, worst
4 × 128 × 1.5 = 768 core-hours, expected ~4 × 128 × 1.2 h ≈ 600 (v3's 69 min a node: v4's fits cost the same, three
per star); writes 4 shards (~200 MB), the summary and its slim copy (~150 MB).

**Run ``dr4-thermometer-v5``: L from K_s given the spectra** (2026-12-04, Alexandre: "let's get the extinction from the XP
spectra"; ``DR4_CAMPAIGN_STEP=thermometer-v5``; PLAN T1.24; study 123). No fit: every star with usable labels takes
T_eff, [M/H], log g and A₀ = 3.1 E(B − V) from them (σ_A = max(3.1 σ_E,rep, 0.05 A₀), study 123's three-cornered hat
against APOGEE's infrared A_K and our dust map), and ℓ from K_s and the parallax through MARCS's BC_K and A_K, the
nearest log g's tables where MARCS has a hole (``stars.label_luminosity``; task ``thermometer-labels``); the 3 × 3
covariance propagated. G, BP and RP do not enter (the labels used them); stars without usable labels take status 7 and
leave T1. ~21 µs a star (laptop, 2×10⁵ stars): one genx task of 1 core, 16 GB, 30 min for the 2.78 × 10⁶; the summary
and the slim copy as before. 3 jobs, 3 tasks, worst 1.2 core-hours; writes one shard (~250 MB), the summary and its
slim copy (~170 MB).

**Run ``dr4-npe-pilot-v1``: the retrained network on the grid pilot's stars** (2026-12-04, Alexandre: "network should
be trained enough that we can run pilots with them"; ``DR4_CAMPAIGN_STEP=npe-pilot-v1``). Study 119's unguided head
(500k steps), under its own prior ``t1-dr4``, on the grid pilot's 300 stars (``pilot.h5``), so that each star's NPE-IS
posterior is scored against its grid posterior; the giants' instrument (study 124's floor v1) and thermometer v5;
4 096 importance draws, rung 1 at 16 384 on the flagged and failed. Stages ``stars`` (20 A100 tasks of 15 stars, 1 CPU,
32 GB, 1 h, stopping at 50 min), ``merge``, ``rung1`` (the same), ``merge1``: 4 jobs, 42 tasks, worst 40 A100-hours,
expected ~3 (300 stars × ~10 A100-s and setup). Submit after the head's export and ``dr4-instrument-giants-v1``'s
instrument exist. The conditioned head follows from these posteriors (study 115's loop).

**Run ``dr4-grid-pilot-v0``: the grid on DR4's informative stars** (2026-12-03, Alexandre: "run the grid on a set of pilot
stars at high SNR"; ``DR4_CAMPAIGN_STEP=grid-pilot``). On DR4 S/N ≥ 3 is not high (the candidates' median is 3.7; 1.4 ×
10⁵ have S/N ≥ 10), so the pilot takes S/N 3–10 and ≥ 10 × the three sampling cells, 50 a cell, 300 stars, in T1's band
by thermometer v3 (done; the band only: the S/N and the sampling cells do not depend on it, and the few stars v4 puts
outside the band are set aside when the run is read; 2026-12-04, Alexandre: no task waits for another run), outside the
held-out sky, from the network pilot's
clean files (the widened windows). The grid on each under the interim prior ``t1-dr4`` (the retrained networks' own, so
these posteriors are the benchmark their NPE-IS is scored against on the same stars), with a per-star budget of 30 min
(``star-stage --star-minutes``; v0's per-grid budget let three-reference stars run 54 min) and 64 GB (one DR4 star peaks
at ~28 GB). Stages: ``pilot`` (1 genx task, 16 GB, 3 h), ``stars`` (``GRID_PILOT_TASKS`` = 75 A100 tasks of 4 stars, one
CPU, 64 GB, 3 h, stopping at 165 min), ``merge``. 3 jobs, 77 tasks; worst 225 A100-hours (75 × 3 h; ≤ 150 by the star
budget), expected ~100 (v0's stars: 18–54 min, now capped at 30); 16 GPUs at once: ~10 h of wall time. On ceph:
``pilot.h5`` (~2 MB), 75 shards and ``stars.h5`` (~100 MB).

**Run ``dr4-npe-pilot-v0``: the network's pilot** (2026-12-03, Alexandre; ``DR4_CAMPAIGN_STEP=npe-pilot``): to see
the pipeline in action on DR4 before the campaign is replanned from the start. The list cleaned again with the common
windows widened (6874–6881, 6896.5–6902, 6911.5–6924; register C7), the pilot drawn again as v1's, and the network's
route on every pilot star: unguided NPE-IS (study 62's G-band head with the LSP, the thermometer's (ℓ, τ) as its
context, 512 head draws, 4 096 importance draws under the exact likelihood), then rung 1 on the flagged and failed stars
(16 384 draws). Guided NPE-IS, the population-conditioned arm (PLAN c′.1), follows on the same stars once built.

   ==========  ===============  ===================================================================================
   stage       task             what it does
   ==========  ===============  ===================================================================================
   clean-list  epochs-to-clean  43 genx tasks of 6 batches, 1 core, 8 GB, 1 h
   pilot       pilot-select     1 genx task, 16 GB, 3 h; ≤ 900 stars
   stars       star-stage       ``NPE_PILOT_TASKS`` = 20 A100 tasks of ≤ 45 stars, 1 CPU, 32 GB, 1 h (stops at 50 min)
   merge       star-merge       1 genx task
   rung1       star-stage       the flagged and failed stars at 16 384 draws: 20 A100 tasks, the same resources
   merge1      star-merge       1 genx task, laid over ``merge``
   ==========  ===============  ===================================================================================

6 jobs, 86 tasks; worst case 40 A100-hours (40 × 1 h) and ~50 CPU-hours; expected ~5 A100-hours (900 stars × ~10
A100-s and 20 × 5 min of setup, rung 1 on a fraction). On ceph: ~1.5 GB of clean files, the pilot, 40 shards with every
draw stored (~4 096 × 7 floats a star, ~0.2 GB in all), ``stars.h5`` twice. Thermometer v2's summary must exist when
the pilot starts.

**Run ``dr4-clean-window-v0``: the list cleaned again with the AF window field** (2026-12-10, Alexandre: "Add the
window column to the giants' likelihood", then "Yes, plan it"; register A10; DR4 book ``sec:drb_g13``). Near G ≈ 13 DR4
reads a star in two AF window classes, and transits in the fainter one (``transit_acq_flags`` bit 4) read 1.0–1.7 ppt
fainter. The giants' likelihood now integrates that offset as a flat column, from each row's ``af_window``; the clean
files made before 2026-12-10 (``dr4-npe-pilot-v0``'s, every pilot since) lack it, and ``star-stage`` refuses them. This
run makes the list's clean files again with the reader that keeps it, as ``dr4-quiet-window-v1`` did for the quiet stars
(passed: ``with_window`` equal to ``stars``). The pilot is not redrawn here: which pilot a next per-star run reads from
these files is its own decision.

   ==========  ===============  ===================================================================================
   stage       task             what it does
   ==========  ===============  ===================================================================================
   clean-list  epochs-to-clean  the list's 256 raw batches (``dr4-mirror-v0/extract/list``), 6 a task, as clean files
                                with ``af_window``: 43 genx tasks, 1 core, 8 GB, 1 h (the campaign's split and
                                resources, done in each earlier clean-list at these settings)
   ==========  ===============  ===================================================================================

1 job, 43 tasks; worst 43 CPU-hours, expected ~15 (the earlier clean-lists took 15–40 min a task); all 43 at once,
~1 h of wall time. On ceph: 512 files in one directory (a clean file and a summary per batch, ~1.5 GB, as
``dr4-npe-pilot-v0``'s). **Read** (fixed before the data): each fetched clean file carries ``af_window`` on every row
(``tasks.pipeline.refuse_no_window`` passes) and its summary's stars match ``dr4-npe-pilot-v0``'s for the same batch; the common windows' version is the current one;
on a few clean files, bit 4's share by G rises from ~0 at G 12.7 to ~0.9 at G 13.1. Then ``dr4_inputs.CURRENT["clean"]``
moves to ``CLEAN["window-v0"]`` (the runs on the old files frozen first).

**On ceph** (under the project folder): the raw batches ~45 MB each (study 82: 1000 for 10⁶ stars, ~45 GB; 300
quiet, ~14 GB); clean-list ~2000 files (a clean file of ~6 MB and a summary per batch, one directory: under 10⁴),
clean-quiet ~600; the quiet stars' input ~2 GB; the dust priors 17 files; the pilot ~15 MB; 100 stage shards and
``stars.h5``. Nothing lists a directory: every task opens its own files by name.

Usage (Alexandre; ``GAIA_SEISMO_ROOT`` the project folder on ceph, as for study 81):

    DR4_CAMPAIGN_STEP=early gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty   # dust and 2MASS, ahead
    gaia-seismo-jobs submit dr4-early-v0 --context --resources
    gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty     # after study 102's dr4-mirror-v0
    gaia-seismo-jobs submit dr4-campaign-v0 --context --resources
    DR4_CAMPAIGN_STEP=thermometer gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # no GSP-Phot
    gaia-seismo-jobs submit dr4-thermometer-v2 --context --resources
    DR4_CAMPAIGN_STEP=thermometer-v3 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # the step fixed
    DR4_CAMPAIGN_STEP=thermometer-v4 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # T_eff from spectra
    DR4_CAMPAIGN_STEP=thermometer-v5 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # L from K_s
    DR4_CAMPAIGN_STEP=npe-pilot-v1 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # study 119's head
    DR4_CAMPAIGN_STEP=grid-pilot gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # after v4's summary
    gaia-seismo-jobs submit dr4-thermometer-v3 --context --resources
    DR4_CAMPAIGN_STEP=bright-v1 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # v1: re-clean, pilot
    gaia-seismo-jobs submit dr4-bright-grid-v1 --context --resources          # after dr4-thermometer-v2's summary
    DR4_CAMPAIGN_STEP=npe-pilot gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # the network's pilot
    gaia-seismo-jobs submit dr4-npe-pilot-v0 --context --resources            # after the widened windows are on rusty
    DR4_CAMPAIGN_STEP=clean-window gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # af_window
    gaia-seismo-jobs submit dr4-clean-window-v0 --context --resources
    DR4_CAMPAIGN_STEP=rvsxp-cut gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # RVS/XP labels
    gaia-seismo-jobs submit dr4-rvsxp-labels-v0 --context --resources
    DR4_CAMPAIGN_STEP=bright gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty  # after instrument and
    gaia-seismo-jobs submit dr4-bright-grid-v0 --context --resources              # dr4-thermometer-v2's summary
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dr4_inputs  # noqa: E402
import study_support as support  # noqa: E402

from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

NAME = "dr4-campaign-v0"
SOURCE = "mirror"             # where DR4 comes from: rusty's Gaia mirror (study 102, decided 2026-12-01), or "archive"
INPUTS = {                    # each source's files under the project folder
    # the pre-cut stars with their astrophysical parameters and the scan law from study 102's late step (the tables
    # locked on the mirror on 2026-12-02, read after the extraction)
    # the quiet stars from the rerun at QUIET_SHARE 0.09 (decided 2026-12-02: ~3.1e5 instead of 206 601)
    "mirror": {"precut": "dr4-mirror-late-v0/ap-merge/precut.npz",
               "quiet": "dr4-mirror-quiet-v0/merge/quiet_sources.npz", "quiet_epochs": "dr4-mirror-quiet-v0/extract",
               "photometry": "dr4-new-sources-v0/bridge/photometry.npz",       # study 105: every star's DR3-system G, BP, RP
               "scan_law": "dr4-mirror-late-v0/scan-law/scan_law.npz", "epochs": "dr4-mirror-v0/extract",
               "batches": 256, "per_task": 6},     # study 102's EXTRACT_TASKS batches of ~4000 stars, ~40 s each
    "archive": {"precut": "dr4-list-v0/list/precut.npz", "quiet": "data/dr4_tables/quiet_sources.npz",
                "scan_law": "data/dr4_tables/scan_law.npz", "epochs": "data/dr4_epochs",
                "batches": None, "per_task": 10},  # studies 81 and 82 (the fallback): batches of PER_FILE stars
}
TABLES = "data/dr4_tables"                       # study 81's outputs (the archive's path)
EPOCHS = INPUTS[SOURCE]["epochs"]
PRECUT = INPUTS[SOURCE]["precut"]
QUIET = INPUTS[SOURCE]["quiet"]
SCAN_LAW = INPUTS[SOURCE]["scan_law"]
ZERO_POINT = "0.0"            # mas, stated (register C2), as the pre-cut's
PER_FILE = 1000               # stars a raw batch (study 82's; the mirror's are one a gaia_source file group)
PER_TASK = INPUTS[SOURCE]["per_task"]          # batches an epochs-to-clean task
PILOT_EPOCH_STRATA = "0,55,95,1e9"          # G epochs: sparse, typical, rich (A62, WP12)
PILOT_CELL_COUNTS = ",".join(["125"] * 10 + ["150"] * 5)   # (epochs, S/N) cells, epoch-major: 2000, rich oversampled
PILOT_TASKS = 100             # 20 stars a task, ~5 A100-minutes each
THERMO_TASKS = 100            # 0.1 s a star: ~2.8 × 10⁴ stars, ~45 min a task at DR4's 2.78 × 10⁶ (2026-12-02)
LIST_FILE = "december-list-refine-v0/summary/list.npz"   # DR3's mean magnitudes (the thermometer's, decided 2026-11-28)
BC_GRID = "data/bc_marcs"     # MARCS's bolometric corrections on ceph (24 MB, copied there: not in git)
# the stages that need neither the astrophysical parameters nor the scan law (locked on the mirror on 2026-12-02), run
# ahead as their own run (DR4_CAMPAIGN_STEP=early) on the extraction's pre-cut stars; the campaign reads their outputs
EARLY_NAME = "dr4-early-v0"
EARLY_SOURCES = "dr4-mirror-v0/merge/precut.npz"   # the same stars as the late step's file (joined by source_id)
DUST = f"{EARLY_NAME}/dust-summary/dust_prior.npz"
MATCH = f"{EARLY_NAME}/infrared/match.npz"
DUST_TASKS = 16               # 1.33 ms a star (study 57): ~4 minutes a task at 2.8 × 10⁶ stars
ESTIMATES = {"list": 1_000_000, "quiet": 300_000}   # before the release: the plan's sizes until the ids exist

# the first look's per-star stage (decided 2026-12-02 by Alexandre; DR4_CAMPAIGN_STEP=bright): the grid, first on the
# bright stars only (S/N ≥ 3) while the faint stars' coverage failure was unexplained, then at S/N ≥ 1 once sbc-v0
# found the inference calibrated (A66); a run of its own on the campaign's clean files, instrument and thermometer (the
# campaign's NPE pilot, stars, rung 1 cancelled)
BRIGHT_NAME = "dr4-bright-grid-v0"
# v1 (2026-12-03, Alexandre): v0 stopped at 142 stars, the May 2015 common dimming pulling ν_max low; the list cleaned again
# with the common windows dropped (``epochs-to-clean``, register C7), the pilot drawn again on it with the kept refit
# (``INSTRUMENT``) and thermometer v2 (``THERMO_SUMMARY``). Its per-star stage is a run of its own, sized after the
# memory profile (``BRIGHT_V1_STARS``)
BRIGHT_V1 = "dr4-bright-grid-v1"
# the network's pilot (2026-12-03, Alexandre: "see the pipeline in action"; the campaign to be replanned from the start
# later): the list cleaned again with the widened windows, the pilot drawn again, unguided NPE-IS on every pilot star
# (study 62's head, the rehearsal's route P2) and rung 1 on the flagged; guided NPE-IS (PLAN c′.1) follows as a second
# arm on the same stars once built
NPE_PILOT = "dr4-npe-pilot-v0"
NPE_PILOT_TASKS = 20          # ≤ 900 stars, 45 a task: ~5 min of setup and compilation, ~10 A100-s a star (study 87)
CLEAN_WINDOW = "dr4-clean-window-v0"   # the list cleaned again with each row's AF window field (2026-12-10, A10)
# the instrument fitted again (2026-12-03, Alexandre): r1 ran without the star-excess model, so a few hundred stars
# that are not quiet set 176 pixels' jitter (study 108's catalogue), and its G bin 10.5–11.5 mixed the window-and-gating
# feature at G 10.8–11.6 into one colour bin's jitter. The refit is the bright run's first stage, so that Slurm starts
# the pilot only once it is done (one bundle: tonight's order, instrument → pilot → stars → merge)
INSTRUMENT_G_EDGES = "7.5,8.5,9.5,10.5,10.8,11.6,12.5,13.5"
INSTRUMENT = dr4_inputs.INSTRUMENTS["bright-v0"]          # this run's refit, every later run's base
BRIGHT_STRATA = "1,3,1e9"                  # study 55's two top S/N bands, 1–3 and ≥ 3 (the middle added 2026-12-02
                                            # after sbc-v0: the inference calibrated where the data inform, A66)
BRIGHT_CELL_COUNTS = ",".join(["150"] * 6)  # epoch-major: (sparse, typical, rich) × (S/N 1–3, ≥ 3), at most 900 stars
BRIGHT_TASKS = 90                           # 10 stars a task: ~50 min in the median at ~5 A100-min a star, 150 at the cap

CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           # ceph releases an HDF5 file lock late after close: v1's clean-list re-opened its own new files to check
           # them and 14 of 43 tasks failed "unable to lock file, errno 11" (2026-12-03); each task writes its own files
           "HDF5_USE_FILE_LOCKING": "FALSE"}


def genx(mem: str, time: str) -> dict:
    return {"partition": "genx", "cpus_per_task": 1, "mem": mem, "time": time, "environment": CPU_ENV}


# clean: the mirror's batches hold ~11 000 stars and ~10⁶ transits each (2026-12-02)
RES = {"clean": genx("8G", "01:00:00"), "quiet": genx("16G", "01:00:00"),
       "instrument": genx("32G", "04:00:00"), "dust": genx("32G", "01:00:00"), "dust-summary": genx("8G", "00:20:00"),
       "metallicity": genx("16G", "00:30:00"), "pilot": genx("16G", "02:00:00"),
       "infrared": genx("64G", "04:00:00"), "thermometer": genx("8G", "08:00:00"),     # infrared: one task, 2.8e6 stars; thermometer: 54–57 min measured (r3), the slowest unknown
       "thermo-summary": genx("8G", "00:20:00"),
       "stars": {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
                 "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}},
       "merge": genx("16G", "00:30:00")}
RES["bright"] = {**RES["stars"], "time": "04:00:00"}
RES["thermometer-labels"] = genx("16G", "00:30:00")     # v5: ~21 µs a star, 2.78 × 10⁶ in ~1 min (laptop, 2026-12-04)
RES["thermometer-node"] = {"partition": "gen", "constraint": "rome", "cpus_per_task": 128, "mem": "500G",
                           "time": "01:30:00", "environment": {**CPU_ENV, "OMP_NUM_THREADS": "1"}}
# a whole rome node: 128 worker processes of one thread each (~1.5 GB of tables each); OMP set, or the bundle sets it to
# the node's 128 for every worker
RES["pilot-v1"] = genx("16G", "03:00:00")         # v0's pilot took 1 h 45 min of its 2 h (2026-12-03)
RES["grid-pilot"] = {**RES["stars"], "mem": "64G", "time": "03:00:00"}   # one DR4 star peaks at ~28 GB (the profile)
RES["instrument-refit"] = genx("32G", "04:00:00")   # r1: 2.5 h; the star-excess model costs nothing more (20 000 stars:
                                                    # 117 s with, 116 s without, 2026-12-03)   # task_minutes 225 stops a task before it
STAGE_OPTIONS = {"prior": "t1-v1", "lsp_bands": 8, "max_minutes": 15.0, "task_minutes": 225.0}   # the runs that named none ran under t1-v1 (decision 3, 2026-12-05)
HEAD = dr4_inputs.HEADS["template-v0"]   # study 62's network (P2, 2026-12-01: the rehearsal's route)
BLEND_PRIOR = "fixed"         # stated (runbook D2); decided 2026-12-02 by Alexandre: the validated likelihood, the
                              # physical prior as its own A/B run on the pilot later (F6, study 101)
NPE = {"method": "npe-is", "head": HEAD, "head_draws": 512, "is_draws": 4096, "batch": 64,       # study 66 v1's
       "blend_prior": BLEND_PRIOR}
RUNG1 = {"method": "npe-is", "head": HEAD, "head_draws": 512, "is_draws": 16384, "batch": 16,    # the ladder's rung 1
         "blend_prior": BLEND_PRIOR}
THERMOMETER = f"{NAME}/thermo-summary/thermometer.npz"   # the head's context (L, T_eff), required on real epochs
# the thermometer again without GSP-Phot (decided 2026-12-02 by Alexandre: clean GSP-Spec or the population's prior),
# as a run of its own (DR4_CAMPAIGN_STEP=thermometer) beside the campaign's; the bright pilot and the law read it
THERMO_NAME = "dr4-thermometer-v2"     # v1 (2026-12-02) found no clean GSP-Spec star: the flags read as numbers
THERMO_SUMMARY = dr4_inputs.THERMOMETERS["v2"]
# v3 (2026-12-03, Alexandre): the likelihood's −Σ log σ restored and the floors ramped over 3 600–4 000 K (study 117:
# v1 and v2 piled the stars within ~100 K of 3 800 K below it); v2's metallicity validation reused. The pilots and the
# law move to its summary once it is read
THERMO_V3 = "dr4-thermometer-v3"
THERMO_V3_NODES = 4           # whole rome nodes, 128 workers each (2026-12-03: v2's 100 one-core genx tasks took ~8 h of
THERMO_V3_WORKERS = 128       # wall time against ~90 CPU-hours of work: the 50-job limit and shared, slow genx nodes)
THERMO_CHUNK = 1400           # stars a worker takes at a time: ~4 chunks a worker, ~130 table builds each (500: ~190);
# v3 (2026-12-03, chunks of 500, code 8457d8e) took 69 min a node, 0.76 core-s a star with 128 processes, ~16× a laptop
# core's: the node's memory bandwidth (each star ~9 passes over 1.25 MB grids); the fit's traffic since cut by two
# thirds, the same results to 1e-9, and each node checkpointed every 5 min (a rerun after a time limit resumes)
# the bright pilot cuts to T1's band by v1's (ℓ, T_eff) (2026-12-03, Alexandre: posteriors before v2 runs): the grid's
# posteriors do not read the thermometer, only the selection does, and v1's (ℓ, τ) differ from v2's by tens of K
# (the prior's [Fe/H]); the law (study 84) reads v2's
SLIM_THERMO_COLUMNS = ("source_id", "ell", "tau", "feh", "feh_measured", "feh_source", "teff", "teff_sd", "a0", "chi2",
                       "n_bands", "status")       # the book's copy (study 102's slim-thermo): no covariances, ~120 MB
METALLICITY = {"apogee": "data/reference_surveys/allStarLite-dr17-synspec_rev1.fits",
               "galah": "data/reference_surveys/galah_dr4_allstar_240705.fits"}


def early(local: bool = False) -> Run:
    """The stages run ahead (``EARLY_NAME``; DR4_CAMPAIGN_STEP=early): the dust prior on every pre-cut star (16 shards,
    then the summary) and the 2MASS match through AllWISE (one task holding the 96 blocks), both reading only the
    extraction's pre-cut file; the campaign's thermometer reads ``DUST`` and ``MATCH``."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else DUST_TASKS
    return Run(EARLY_NAME, (
        Stage("dust", "dust-prior", {"star_file": EARLY_SOURCES, "map_dir": "dust_maps", "zero_point": ZERO_POINT},
              count=n, resources=res("dust")),
        Stage("dust-summary", "dust-prior-summary", {"from_stage": "dust", "from_count": n},
              resources=res("dust-summary"), depends_on=("dust",)),
        Stage("infrared", "infrared-match", {"gaia_file": EARLY_SOURCES, "catalogue_run": "infrared-catalogue-v0",
                                             "catalogue_stage": "allwise", "n_blocks": 96}, resources=res("infrared")),
    ), description="Study 83, ahead of the campaign: the dust prior and the 2MASS match of DR4's pre-cut stars")


def bright(local: bool = False) -> Run:
    """The first look's per-star stage (``BRIGHT_NAME``; DR4_CAMPAIGN_STEP=bright; decided 2026-12-02): the pilot on
    the stars at S/N ≥ 1 (``BRIGHT_STRATA``: 1–3 and ≥ 3; ``BRIGHT_CELL_COUNTS`` in the six epoch × S/N cells,
    inside T1's band by the thermometer, none in the held-out lune), the grid on them (no network, no rung 1), and the merge, reading the
    campaign's clean files, the instrument fitted again as its first stage (``INSTRUMENT``: star excess on, the G
    bins split at 10.8 and 11.6; r1 2.5 h) and thermometer v1 (``dr4_inputs.RUNS``: the selection only: the selection only; done). A stratified bright pilot is not a population sample: the law on it is a check."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else BRIGHT_TASKS
    k = batch_counts()
    inputs = dr4_inputs.inputs_of(BRIGHT_NAME)
    instrument = f"{NAME}/instrument/instrument.npz" if local else INSTRUMENT   # local: the campaign's own fit
    refit = () if local else (Stage("instrument", "instrument-fit",
                                    {"epochs": f"{NAME}/quiet/epochs.npz", "star_excess": True,
                                     "g_edges": INSTRUMENT_G_EDGES}, resources=res("instrument-refit")),)
    pilot = {"clean": f"{NAME}/clean-list", "batches": k["list"], "instrument": instrument,
             "strata": BRIGHT_STRATA, "epoch_strata": PILOT_EPOCH_STRATA, "cell_counts": BRIGHT_CELL_COUNTS,
             "thermometer": inputs["thermometer"], "hold_out_sky": "test"}   # the held-out lune: not fitted (2026-12-03)
    stage = {**STAGE_OPTIONS, "lightcurves": f"{BRIGHT_NAME}/pilot/pilot.h5",
             "instrument": instrument, "method": "grid", "blend_prior": BLEND_PRIOR}
    return Run(BRIGHT_NAME, refit + (
        Stage("pilot", "pilot-select", pilot, resources=res("pilot"), depends_on=("instrument",) if refit else ()),
        Stage("stars", "star-stage", stage, count=n, resources=res("bright"), depends_on=("pilot",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n}, resources=res("merge"),
              depends_on=("stars",)),
    ), description="Study 83, the first look's stage: the grid on the pilot at S/N ≥ 1 (two bands, T1's band)")


def bright_v1(local: bool = False) -> Run:
    """The bright pilot again (``BRIGHT_V1``; DR4_CAMPAIGN_STEP=bright-v1; 2026-12-03): the list's raw batches cleaned
    again, the common windows dropped (``clean-list``, as the campaign's), then the pilot drawn on them (``pilot``: v0's
    strata and cells, the held-out sky skipped), reading the kept refit (``INSTRUMENT``) and thermometer v2's summary
    (``THERMO_SUMMARY``, which must exist when the pilot starts). No per-star stage: its run follows, sized apart."""
    src = INPUTS[SOURCE]
    k = batch_counts()
    res = (lambda name: {}) if local else (lambda name: RES[name])
    per_task = src["per_task"]
    inputs = dr4_inputs.inputs_of(BRIGHT_V1)
    pilot = {"clean": f"{BRIGHT_V1}/clean-list", "batches": k["list"], "instrument": inputs["instrument"],
             "strata": BRIGHT_STRATA, "epoch_strata": PILOT_EPOCH_STRATA, "cell_counts": BRIGHT_CELL_COUNTS,
             "thermometer": inputs["thermometer"], "hold_out_sky": "test"}
    return Run(BRIGHT_V1, (
        Stage("clean-list", "epochs-to-clean", {"batches": f"{src['epochs']}/list", "sources": src["precut"],
                                                "scan_law": src["scan_law"], "per_task": per_task,
                                                "n_batches": k["list"]},
              count=math.ceil(k["list"] / per_task), resources=res("clean")),
        Stage("pilot", "pilot-select", pilot, resources=res("pilot-v1"), depends_on=("clean-list",)),
    ), description="Study 83, the bright pilot again: the list cleaned with the common windows dropped, the pilot "
                   "on the kept instrument refit and thermometer v2")


def npe_pilot(local: bool = False) -> Run:
    """The network's pilot (``NPE_PILOT``; DR4_CAMPAIGN_STEP=npe-pilot; 2026-12-03): the list cleaned again with the
    widened common windows, the pilot drawn again as v1's (the kept refit, thermometer v2, the held-out sky skipped),
    unguided NPE-IS on every pilot star (``NPE``: 512 head draws, 4 096 importance draws, the thermometer's (ℓ, τ) as
    the head's context), the merge, rung 1 on the flagged and failed stars at 16 384 draws (``RUNG1``), and its merge
    over the first."""
    src = INPUTS[SOURCE]
    k = batch_counts()
    res = (lambda name: {}) if local else (lambda name: RES[name])
    per_task = src["per_task"]
    n = 1 if local else NPE_PILOT_TASKS
    inputs = dr4_inputs.inputs_of(NPE_PILOT)
    pilot = {"clean": f"{NPE_PILOT}/clean-list", "batches": k["list"], "instrument": inputs["instrument"],
             "strata": BRIGHT_STRATA, "epoch_strata": PILOT_EPOCH_STRATA, "cell_counts": BRIGHT_CELL_COUNTS,
             "thermometer": inputs["thermometer"], "hold_out_sky": "test"}
    stage = {**STAGE_OPTIONS, **NPE, "head": inputs["head"], "task_minutes": 50.0,
             "lightcurves": f"{NPE_PILOT}/pilot/pilot.h5", "instrument": inputs["instrument"],
             "thermometer": inputs["thermometer"]}
    return Run(NPE_PILOT, (
        Stage("clean-list", "epochs-to-clean", {"batches": f"{src['epochs']}/list", "sources": src["precut"],
                                                "scan_law": src["scan_law"], "per_task": per_task,
                                                "n_batches": k["list"]},
              count=math.ceil(k["list"] / per_task), resources=res("clean")),
        Stage("pilot", "pilot-select", pilot, resources=res("pilot-v1"), depends_on=("clean-list",)),
        Stage("stars", "star-stage", stage, count=n, resources=res("stars"), depends_on=("pilot",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n}, resources=res("merge"),
              depends_on=("stars",)),
        Stage("rung1", "star-stage", {**stage, **RUNG1, "fallback_from": f"{NPE_PILOT}/merge/stars.h5"},
              count=n, resources=res("stars"), depends_on=("merge",)),
        Stage("merge1", "star-merge", {"from_stage": "rung1", "from_count": n, "over_stage": "merge"},
              resources=res("merge"), depends_on=("rung1",)),
    ), description="Study 83, the network's pilot: the list cleaned with the widened windows, the pilot, unguided "
                   "NPE-IS on every pilot star and rung 1")


def clean_window(local: bool = False, counts: dict | None = None) -> Run:
    """The list cleaned again with each row's AF window field (``CLEAN_WINDOW``; DR4_CAMPAIGN_STEP=clean-window;
    2026-12-10; register A10): the campaign's ``clean-list`` stage alone, on the reader that keeps ``af_window``."""
    src = INPUTS[SOURCE]
    k = counts or batch_counts()
    per_task = 1 if local else src["per_task"]
    return Run(CLEAN_WINDOW, (
        Stage("clean-list", "epochs-to-clean", {"batches": f"{src['epochs']}/list", "sources": src["precut"],
                                                "scan_law": src["scan_law"], "per_task": per_task,
                                                "n_batches": k["list"]},
              count=math.ceil(k["list"] / per_task), resources={} if local else RES["clean"]),
    ), description="Study 83: the list cleaned again with DR4's AF window field on every epoch (register A10)")


def thermometer_stage(precut: str, src: dict, res, metallicity: str = f"{NAME}/metallicity/summary.json") -> Stage:
    """The thermometer on every pre-cut star (``THERMO_TASKS`` shards), its [Fe/H]'s errors inflated by the metallicity
    validation ``metallicity``."""
    return Stage("thermometer", "thermometer", {"sources": precut, "list_file": LIST_FILE,
                                                **({"photometry": src["photometry"]} if src.get("photometry") else {}),
                                                "match": MATCH, "dust": DUST,         # the early run's (``early``)
                                                "metallicity": metallicity,
                                                "zero_point": ZERO_POINT, "bc_grid": BC_GRID},
                 count=THERMO_TASKS, resources=res("thermometer"))


def thermometer_run(local: bool = False) -> Run:
    """The thermometer without GSP-Phot (``THERMO_NAME``; DR4_CAMPAIGN_STEP=thermometer; decided 2026-12-02): its 100
    shards, the summary (``THERMO_SUMMARY``, the bright pilot's and the law's), and the book's slim copy (``slim``, to
    fetch), after its own metallicity validation (v2: the campaign's counted no clean GSP-Spec star); the early run's dust
    and 2MASS."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    src = INPUTS[SOURCE]
    return Run(THERMO_NAME, (
        Stage("metallicity", "metallicity-validation", {"candidates": src["precut"], "list_file": src["precut"],
                                                        **METALLICITY}, resources=res("metallicity")),
        dataclasses.replace(thermometer_stage(src["precut"], src, res, f"{THERMO_NAME}/metallicity/summary.json"),
                            depends_on=("metallicity",)),
        Stage("thermo-summary", "thermometer-summary", {"from_stage": "thermometer", "from_count": THERMO_TASKS},
              resources=res("thermo-summary"), depends_on=("thermometer",)),
        Stage("slim", "mirror-slim", {"source": THERMO_SUMMARY, "columns": ",".join(SLIM_THERMO_COLUMNS),
                                      "name": "thermometer.npz"}, resources=res("thermo-summary"),
              depends_on=("thermo-summary",)),
    ), description="Study 83: the thermometer again, without GSP-Phot ([Fe/H] from clean GSP-Spec or the prior)")


def thermometer_v3(local: bool = False) -> Run:
    """The thermometer again with the step at 3 800 K fixed (``THERMO_V3``; DR4_CAMPAIGN_STEP=thermometer-v3; 2026-12-03):
    v2's inputs and metallicity validation, its 100 shards, the summary and the slim copy."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    src = INPUTS[SOURCE]
    fit = thermometer_stage(src["precut"], src, res, f"{THERMO_NAME}/metallicity/summary.json")
    fit = dataclasses.replace(fit, count=1 if local else THERMO_V3_NODES, resources=res("thermometer-node"),
                              config={**fit.config, "workers": 2 if local else THERMO_V3_WORKERS,
                                                      "chunk": THERMO_CHUNK, "checkpoint_minutes": 5.0})
    return Run(THERMO_V3, (
        fit,
        Stage("thermo-summary", "thermometer-summary", {"from_stage": "thermometer", "from_count": fit.count},
              resources=res("thermo-summary"), depends_on=("thermometer",)),
        Stage("slim", "mirror-slim", {"source": f"{THERMO_V3}/thermo-summary/thermometer.npz",
                                      "columns": ",".join(SLIM_THERMO_COLUMNS), "name": "thermometer.npz"},
              resources=res("thermo-summary"), depends_on=("thermo-summary",)),
    ), description="Study 83: the thermometer v3, the step at 3 800 K fixed (the likelihood's −Σ log σ, ramped floors)")


def thermometer_v4(local: bool = False) -> Run:
    """The thermometer with T_eff and [M/H] from the spectra's labels (``THERMO_V4``; DR4_CAMPAIGN_STEP=thermometer-v4;
    2026-12-03): v3's run with ``--labels`` (``RVSXP_NAME``'s cut), the summary and the slim copy."""
    run = thermometer_v3(local)
    fit = run.stages[0]
    labels = f"{RVSXP_NAME}/cut/labels.npz"
    stages = (dataclasses.replace(fit, config={**fit.config, "labels": labels}),
              run.stages[1],
              dataclasses.replace(run.stages[2], config={**run.stages[2].config,
                                                         "source": f"{THERMO_V4}/thermo-summary/thermometer.npz",
                                                         "columns": ",".join((*SLIM_THERMO_COLUMNS, "teff_source",
                                                                              "teff_obs"))}))
    return Run(THERMO_V4, stages, description="Study 83: the thermometer v4, T_eff and [M/H] from the RVS/XP spectra's "
                                              "labels, A₀ and L from the photometry given them")


def thermometer_v5(local: bool = False) -> Run:
    """The luminosity from K_s given the spectra's labels (``THERMO_V5``; DR4_CAMPAIGN_STEP=thermometer-v5; 2026-12-04;
    study 123): one ``thermometer-labels`` task over every pre-cut star, the summary and the slim copy (with
    ``teff_source``, ``teff_obs``, ``a0_sd`` and ``filled``)."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    src = INPUTS[SOURCE]
    return Run(THERMO_V5, (
        Stage("thermometer", "thermometer-labels", {"sources": src["precut"], "match": MATCH,
                                                    "labels": f"{RVSXP_NAME}/cut/labels.npz",
                                                    "zero_point": ZERO_POINT, "bc_grid": BC_GRID},
              resources=res("thermometer-labels")),
        Stage("thermo-summary", "thermometer-summary", {"from_stage": "thermometer", "from_count": 1},
              resources=res("thermo-summary"), depends_on=("thermometer",)),
        Stage("slim", "mirror-slim", {"source": dr4_inputs.THERMOMETERS["v5"],
                                      "columns": ",".join((*SLIM_THERMO_COLUMNS, "teff_source", "teff_obs", "a0_sd",
                                                           "filled")), "name": "thermometer.npz"},
              resources=res("thermo-summary"), depends_on=("thermo-summary",)),
    ), description="Study 83: the thermometer v5, L from K_s and the parallax given the RVS/XP spectra's T_eff, log g, "
                   "[M/H] and extinction (no fit)")


NPE_PILOT_V1 = "dr4-npe-pilot-v1"
NPE_PILOT_V1_TASKS = 20                                     # 300 stars, 15 a task


def npe_pilot_v1(local: bool = False) -> Run:
    """The retrained network on the grid pilot's stars (``NPE_PILOT_V1``; DR4_CAMPAIGN_STEP=npe-pilot-v1; 2026-12-04):
    the same 300 stars (``GRID_PILOT``'s ``pilot.h5``), so that each star's NPE-IS posterior is scored against its grid
    posterior; study 119's unguided head under its own prior ``t1-dr4``, the giants' instrument (``dr4_inputs.RUNS``
    ``dr4-npe-pilot-v1``: every star's jitter at least its measured white noise) and thermometer v5; 4 096 importance
    draws, then rung 1 at 16 384 on the flagged and failed stars. The conditioned network follows from these posteriors
    (a law fit, its population centres, the conditioned pass: study 115's loop)."""
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else NPE_PILOT_V1_TASKS
    inputs = dr4_inputs.inputs_of(NPE_PILOT_V1)
    stage = {**STAGE_OPTIONS, **NPE, "head": inputs["head"], "prior": inputs["prior"], "task_minutes": 50.0,
             "lightcurves": f"{GRID_PILOT}/pilot/pilot.h5", "instrument": inputs["instrument"],
             "thermometer": inputs["thermometer"]}
    return Run(NPE_PILOT_V1, (
        Stage("stars", "star-stage", stage, count=n, resources=res("stars")),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n}, resources=res("merge"),
              depends_on=("stars",)),
        Stage("rung1", "star-stage", {**stage, **RUNG1, "head": inputs["head"], "fallback_from": f"{NPE_PILOT_V1}/merge/stars.h5"},
              count=n, resources=res("stars"), depends_on=("merge",)),
        Stage("merge1", "star-merge", {"from_stage": "rung1", "from_count": n, "over_stage": "merge"},
              resources=res("merge"), depends_on=("rung1",)),
    ), description="Study 83, the retrained network's pilot: unguided NPE-IS (study 119's head, t1-dr4, the giants' "
                   "instrument, thermometer v5) on the grid pilot's 300 stars, and rung 1")


def grid_pilot(local: bool = False) -> Run:
    """The grid pilot (``GRID_PILOT``; DR4_CAMPAIGN_STEP=grid-pilot; 2026-12-03): 300 stars in T1's band by thermometer
    v3 (``dr4_inputs.RUNS``, done: the band only), outside the held-out sky, at S/N 3–10 and ≥ 10
    in the three sampling cells, 50 a cell, from the network pilot's clean files (the widened common windows); the grid
    on each (``GRID_PILOT_STAGE``: the interim prior ``t1-dr4``, the new networks' own; 30 min a star at most, 15 a
    reference grid; the fixed blend prior; the kept instrument refit); the merge."""
    k = batch_counts()
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else GRID_PILOT_TASKS
    inputs = dr4_inputs.inputs_of(GRID_PILOT)
    pilot = {"clean": inputs["clean"], "batches": k["list"], "instrument": inputs["instrument"],
             "strata": GRID_PILOT_STRATA, "epoch_strata": PILOT_EPOCH_STRATA, "cell_counts": GRID_PILOT_CELL_COUNTS,
             "thermometer": inputs["thermometer"], "hold_out_sky": "test"}
    stage = {**GRID_PILOT_STAGE, "lightcurves": f"{GRID_PILOT}/pilot/pilot.h5", "instrument": inputs["instrument"]}
    return Run(GRID_PILOT, (
        Stage("pilot", "pilot-select", pilot, resources=res("pilot-v1")),
        Stage("stars", "star-stage", stage, count=n, resources=res("grid-pilot"), depends_on=("pilot",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n}, resources=res("merge"),
              depends_on=("stars",)),
    ), description="Study 83, the grid pilot: 300 stars at S/N 3–10 and ≥ 10 in T1's band by thermometer v4, the grid "
                   "under t1-dr4 with a per-star budget")


def n_ids(path) -> int | None:
    """How many distinct stars a sources file holds (None if it is not there yet)."""
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as f:
        return int(np.unique(f["source_id"]).size)


def batch_counts(root=None, source: str = SOURCE) -> dict:
    """The raw batches of the list and the quiet stars: the mirror's fixed count (one a extract task); for the archive,
    from the ids files under ``root`` (the project folder), or the estimates before they exist."""
    src = INPUTS[source]
    if src["batches"]:
        return {"list": src["batches"], "quiet": src["batches"]}
    root = Path(root) if root else support.ROOT
    out = {}
    for kind, path in (("list", src["precut"]), ("quiet", src["quiet"])):
        n = n_ids(root / path)
        out[kind] = math.ceil((n if n is not None else ESTIMATES[kind]) / PER_FILE)
    return out


THERMO_V4 = "dr4-thermometer-v4"
THERMO_V5 = "dr4-thermometer-v5"
# the grid pilot (2026-12-03, Alexandre: "run the grid on a set of pilot stars at high SNR"): DR4's informative stars by
# the deterministic route, and the benchmark the retrained networks (study 119) are scored against on the same stars
GRID_PILOT = "dr4-grid-pilot-v0"
GRID_PILOT_STRATA = "3,10,1e9"                 # S/N 3–10 and ≥ 10 (DR4's median S/N is 3.7: ≥ 3 is not high on DR4)
GRID_PILOT_CELL_COUNTS = ",".join(["50"] * 6)  # (sparse, typical, rich) × the two bands: 300 stars
GRID_PILOT_TASKS = 75                          # 4 stars a task, one at a time
                                               # no task waiting for v4; stars outside v4's band set aside when read)
GRID_PILOT_STAGE = {"lsp_bands": 8, "max_minutes": 15.0, "star_minutes": 30.0, "task_minutes": 165.0,
                    "method": "grid", "blend_prior": "fixed", "prior": "t1-dr4"}
RVSXP_NAME = "dr4-rvsxp-labels-v0"
RVSXP_FILE = "/mnt/home/aadam/ceph/gaia_dr4_rvsxp_labels.parquet"    # given to Alexandre, 2026-12-03 (20 GB)
RES["labels-cut"] = {"partition": "genx", "cpus_per_task": 4, "mem": "32G", "time": "02:00:00",
                     "environment": {**CPU_ENV, "POLARS_MAX_THREADS": "4"}}


def rvsxp_cut(local: bool = False) -> Run:
    """The RVS and XP labels cut to the pre-cut stars (``RVSXP_NAME``; DR4_CAMPAIGN_STEP=rvsxp-cut; 2026-12-03)."""
    return Run(RVSXP_NAME, (Stage("cut", "labels-cut", {"table": RVSXP_FILE, "ids": PRECUT},
                                  resources={} if local else RES["labels-cut"]),),
               description="Study 83: the RVS and XP spectra fits' labels cut to the pre-cut stars and their columns")


def run(local: bool = False, root: str = "", counts: dict | None = None, source: str | None = None) -> Run:
    """The campaign (module docstring). ``local``: the tests' run (no dust maps or survey catalogues: those stages
    left out; tiny grids; ``counts`` the batches; the archive's layout, which the tests build). ``source``: "mirror"
    (``SOURCE``) or "archive" (``INPUTS``)."""
    step = "" if local else os.environ.get("DR4_CAMPAIGN_STEP", "")
    if step == "early":
        return early()
    if step == "bright":
        return bright()
    if step == "bright-v1":
        return bright_v1()
    if step == "npe-pilot":
        return npe_pilot()
    if step == "grid-pilot":
        return grid_pilot()
    if step == "npe-pilot-v1":
        return npe_pilot_v1()
    if step == "thermometer-v5":
        return thermometer_v5()
    if step == "thermometer-v4":
        return thermometer_v4()
    if step == "thermometer-v3":
        return thermometer_v3()
    if step == "thermometer":
        return thermometer_run()
    if step == "clean-window":
        return clean_window()
    if step == "rvsxp-cut":
        return rvsxp_cut()
    source = source or ("archive" if local else SOURCE)
    src = INPUTS[source]
    precut, quiet_file, scan_law, epochs, per_task = (src[k] for k in ("precut", "quiet", "scan_law", "epochs",
                                                                       "per_task"))
    k = counts or batch_counts(root or None, source)
    res = (lambda name: {}) if local else (lambda name: RES[name])
    tasks = {kind: math.ceil(k[kind] / per_task) for kind in k}
    stage = {**STAGE_OPTIONS, "lightcurves": f"{NAME}/pilot/pilot.h5", "instrument": f"{NAME}/instrument/instrument.npz"}
    if not local:                                  # P2: production's route, as the rehearsal runs it
        stage = {**stage, **NPE, "thermometer": THERMOMETER}
    pilot = {"clean": f"{NAME}/clean-list", "batches": k["list"], "instrument": f"{NAME}/instrument/instrument.npz",
             "epoch_strata": PILOT_EPOCH_STRATA, "cell_counts": PILOT_CELL_COUNTS}
    if not local:                                  # decided 2026-12-02: the pilot inside T1's (ℓ, T_eff) box
        pilot["thermometer"] = THERMOMETER
    n_stars = PILOT_TASKS
    if local:
        stage.update({"max_cells": 150, "max_minutes": 0.2, "lsp_points": 8, "lsp_bands": 2, "n_q": 2, "n_s": 2,
                      "chunk": 512, "task_minutes": 0.0})
        pilot.update({"strata": "0,1e9", "epoch_strata": "0,1e9", "cell_counts": "1"})   # one star: the chain
        n_stars = 1
    stages = [
        Stage("clean-list", "epochs-to-clean", {"batches": f"{epochs}/list", "sources": precut, "scan_law": scan_law,
                                                "per_task": per_task, "n_batches": k["list"]},
              count=tasks["list"], resources=res("clean")),
        Stage("clean-quiet", "epochs-to-clean", {"batches": f"{src.get('quiet_epochs', epochs)}/quiet",
                                                 "sources": quiet_file,
                                                 "scan_law": scan_law, "per_task": per_task, "n_batches": k["quiet"]},
              count=tasks["quiet"], resources=res("clean")),
        Stage("quiet", "quiet-epochs", {"clean": f"{NAME}/clean-quiet", "batches": k["quiet"]}, resources=res("quiet"),
              depends_on=("clean-quiet",)),
        Stage("instrument", "instrument-fit", {"epochs": f"{NAME}/quiet/epochs.npz"}, resources=res("instrument"),
              depends_on=("quiet",)),
    ]
    if not local:
        stages += [
            Stage("metallicity", "metallicity-validation", {"candidates": precut, "list_file": precut, **METALLICITY},
                  resources=res("metallicity")),
            dataclasses.replace(thermometer_stage(precut, src, res), depends_on=("metallicity",)),
            Stage("thermo-summary", "thermometer-summary", {"from_stage": "thermometer", "from_count": THERMO_TASKS},
                  resources=res("thermo-summary"), depends_on=("thermometer",)),
        ]
    stages += [
        Stage("pilot", "pilot-select", pilot, resources=res("pilot"),
              depends_on=("clean-list", "instrument") if local else ("clean-list", "instrument", "thermo-summary")),
        Stage("stars", "star-stage", stage, count=n_stars, resources=res("stars"),
              depends_on=("pilot",) if local else ("pilot", "thermo-summary")),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n_stars}, resources=res("merge"),
              depends_on=("stars",)),
    ]
    if not local:                                  # the ladder's rung 1 on the flagged and failed stars, merged over
        stages += [
            Stage("rung1", "star-stage", {**stage, **RUNG1, "fallback_from": f"{NAME}/merge/stars.h5"},
                  count=n_stars, resources=res("stars"), depends_on=("merge",)),
            Stage("merge1", "star-merge", {"from_stage": "rung1", "from_count": n_stars, "over_stage": "merge"},
                  resources=res("merge"), depends_on=("rung1",)),
        ]
    return Run(NAME, tuple(stages), description=f"Study 83: the DR4 campaign from the {source}, clean files to the stage's pilot")
