# DR4 runbook: what we do, in what order, and what to do when it goes wrong

Written 2026-11-29 for Alexandre and for any Claude session working on the release. **Read this, not the lab notebook,
when something happens on or after December 2.** Each line points to the chapter or file that holds the detail, for
when the detail is needed. Companions: `design/dr4_checklist.md` (what to change in the code for DR4: the register's
rows), `design/dr4_assumptions.md` (the register), `design/T1_production_rehearsal_and_dr4_first_look.md` §4 (the
staged first look, D0–D5). Keep this file current: a step that changes, a failure we meet, a number we measure, goes
here the same day.

## 1. Roles and hard rules

| who | does | never |
|---|---|---|
| **Alexandre** | decides what runs; runs everything that reaches the cluster: `asl software update`, `gaia-seismo-jobs plan/submit`, cancels, `rsync` fetches; the mirror's path and listing (D0, study 102); the login-node downloads only as the fallback (studies 81, 82) | — |
| **Claude sessions** | build and test code; plan bundles on the laptop (offline); write the resource view; read fetched results; `asl status`, `asl inspect`; keep this file | ssh, rsync, scp, srun, sbatch, scancel, module commands; submitting; touching ceph; anything on the cluster beyond `asl status` and `asl inspect` |

**Limits (rusty, per user):** 16 GPUs and 16 running GPU jobs; 256 cores and 50 running jobs in `genx`; 500 submitted
array tasks per partition (each task counts); at most **50 Slurm jobs per submission** (an array is one job). Small CPU
tasks in `genx` only (whole-node partitions charge 64–128 cores a task); GPU tasks 1 CPU. Ceph: data only, no `find` or
recursive `du`, under 10⁴ files a directory. Details: `CLAUDE.md`, `design/cluster_resources.md`.

**Running code:** a job runs whatever checkout is installed **when its task starts**, not when it was planned. An
`asl software update` while runs are queued changes their code. Before updating, check that queued runs' tasks are
unchanged by the new commits, or update only between runs.

## 2. What we believe, on one page

**The model (settled for DR4):**
- The per-star likelihood: the template (three modes and granulation at the scaling relation's spacing) as a measuring
  stick, not a model of the star; ν_c ≈ ν_max at Gaia's resolution, no calibration term (A57, A58, A60: G3 closed by
  study 77 on Kepler light curves and model N).
- c (the spacing's factor) and s (the shape) are free and **integrated**, never profiled (A60: integrated scores level
  with the fixed template; profiling costs 0.5–1 nat a star).
- A long secondary period (LSP) term in every star (T1.13): it cuts LSP captures by three and costs no measurements
  (A61, study 78). Captured stars are absorbed by the population's **contamination component** (A63: fitted share
  3.6 %, exponents unbiased).
- The capture flag: |log ν_c − log f_L| < 0.6 dex, a catalogue column, not a cut (A61; about one flagged star in six
  is captured). LSPs faster than the 300-day prior edge are captured 5–7× more often: the edge scales with ν_max
  **after** DR4 (a retraining).
- Δν: single stars carry almost none; the population sums weak information (A62). The Δν relation stays in the law.

**T1's selection (changed 2026-12-02, top raised to log L 3.4 on 2026-12-03; the lab notebook's A69, A70):**
- **The band, not the box.** 2.0 ≤ log L ≤ 3.4, T_eff ≥ 3300 K, log₁₀ T_eff ≤ 3.6802 − 0.0816 (log L − 2.0)
  (`amortized.domain.T1`; the box, log L 2.5–3.7 and 3300–5200 K, kept as `t1-box` for the earlier studies). By MIST
  69 % RGB against the box's 57 % (27 % early AGB, 2 % core-helium, 2 % thermally pulsing AGB; 88 % of the RGB between
  its luminosity edges kept): the hot edge removes the core-helium burners, the top edge (the branch's tip) the AGB
  above it, the bottom edge the red clump. 868 485 DR4 stars by GSP-Phot and FLAME (dr29; 787 170 with the top at 3.2);
  the pilot cuts on our thermometer's (ℓ, T_eff). **Why 3.4, not 3.2** (decided 2026-12-03 by Alexandre): S/N rises
  with luminosity and reaches 1 at log L ≈ 3.3 (table below), so a top at 3.2 cut off the stars measurable one by one;
  3.4 is the RGB's tip, above which MIST has nothing but thermally pulsing AGB. The hot edge is fitted to MIST's ridge
  on 2.0–3.2 and extended: 300 K above the ridge at 2.0–3.0, 420 K at 3.3 (a little looser at the top).
- **The per-star cut: S/N ≥ 1.** A star locks on to its ν_max between S/N 0.6 and 1.5 (study 103, bw03: the
  posterior narrows from the prior's 0.78 dex to 0.11 dex, 0.5 → 4.6 bits); below S/N 1 its posterior is its prior.
  The likelihood is calibrated above and below (A70); the cut is about information, not trust.
- **Where the cut falls in the band** (the amplitude relation, A ∝ νmax^−0.71 calibrated on Kepler, against the
  per-epoch noise, ~2 ppt at every G from 9 to 13: the per-transit floor and the instrument's jitter, so S/N is set by
  the amplitude, that is by the luminosity, not by the magnitude):

  | log L | νmax [µHz] | amplitude [ppt] | S/N | at twice the relation |
  |---|---|---|---|---|
  | 2.00 | 18 | 0.14 | 0.06 | 0.12 |
  | 2.25 | 9.2 | 0.23 | 0.10 | 0.21 |
  | 2.50 | 4.6 | 0.39 | 0.18 | 0.35 |
  | 2.75 | 2.3 | 0.67 | 0.30 | 0.60 |
  | 3.00 | 1.2 | 1.14 | 0.51 | 1.02 |
  | 3.20 | 0.66 | 1.75 | 0.78 | 1.56 |
  | 3.40 | 0.38 | 2.68 | 1.20 | 2.39 |

  (At G = 11, the per-epoch noise 2.24 ppt, the simulator's; T_eff 300 K below the hot edge, on the branch's ridge.)
  **DR4's measured noise is ~1.1 ppt per epoch (2026-12-03, the instrument fit's quiet stars), half the simulator's:
  on DR4 read the last column, "at twice the relation", as the relation itself**: S/N 1 at log L ≈ 3.0.
  A star on the relation reaches S/N 1 at log L ≈ 3.3 (at ≈ 3.0 with twice the relation's amplitude); below that,
  the S/N ≥ 1 stars are large-amplitude ones (study 71 put T1's S/N ≥ 3 stars mostly among DR3's variables).
  **The per-star sample is the band's upper part, log L ≳ 3.0 (about 190 000 DR4 stars from 3.0 to 3.4); the rest of the band, the Kepler regime
  (log L 2.0–2.5, S/N 0.06–0.2) included, is measured collectively**: the law fitted on the per-star sample predicts
  their νmax, tested on their likelihoods jointly (open question, A70: the amplitude must be reweighted in the
  population fit first). Reproduce: `python studies/103_sbc.py --band-snr` (numbers `sbn…`).
- **The populations along the branch** (MIST as in dr29, per 0.1 dex of log L, below the hot edge, extended past the
  band's top, and above 3300 K; DR4's stars by FLAME and GSP-Phot; `dr4_book_checks.phases_by_luminosity`; the book's
  dr29 shows the RGB's share per pixel, dr30 each phase's, so that where they mix is seen). **These shape the
  population law's mixture terms.** In all, by MIST:

  | selection | RGB | early AGB | core-He | TP-AGB | DR4 stars |
  |---|---|---|---|---|---|
  | the box before (log L 2.5–3.7, 3300–5200 K) | 57 % | 19 % | 17 % | 7 % | 699 486 |
  | the band, top at 3.2 (2026-12-02) | 69 % | 27 % | 2 % | 1 % | 787 170 |
  | **the band, top at 3.4 (2026-12-03)** | **69 %** | **27 %** | **2 %** | **2 %** | **868 485** |

  The totals hide where the phases sit; per slice of log L:

  | log L | RGB | early AGB | core-He | TP-AGB | DR4 stars | S/N on the relation |
  |---|---|---|---|---|---|---|
  | 2.0–2.1 | 91 % | 4 % | 6 % | 0 % | 135 346 | 0.06–0.08 |
  | 2.1–2.2 | 55 % | 43 % | 2 % | 0 % | 86 623 | 0.08–0.09 |
  | 2.2–2.3 | 57 % | 41 % | 1 % | 0 % | 82 088 | 0.09–0.12 |
  | 2.3–2.4 | 67 % | 31 % | 2 % | 0 % | 63 076 | 0.12–0.14 |
  | 2.4–2.5 | 72 % | 27 % | 1 % | 0 % | 58 748 | 0.14–0.18 |
  | 2.5–2.7 | 72–73 % | 26–27 % | ≤ 1 % | 0 % | 98 957 | 0.18–0.27 |
  | 2.7–2.9 | 77–81 % | 19–22 % | 0 % | 0 % | 99 221 | 0.27–0.41 |
  | 2.9–3.0 | 79 % | 18 % | 0 % | 2 % | 50 428 | 0.41–0.51 |
  | 3.0–3.1 | 77 % | 2 % | 0 % | 21 % | 51 998 | 0.51–0.63 |
  | 3.1–3.2 | 69 % | 0 % | 0 % | 30 % | 59 190 | 0.63–0.78 |
  | 3.2–3.3 | 70 % | 0 % | 1 % | 29 % | 47 303 | 0.78–0.97 |
  | 3.3–3.4 | 38 % | 1 % | 14 % | 47 % | 33 970 | 0.97–1.20 |
  | 3.4–3.8 (outside) | 0 % | 1–2 % | 0 % | 98–99 % | 28 901 | 1.20–2.81 |

  (S/N at G = 11 on the amplitude relation at the slice's edges, as in the table above.) What it means for the law:
  (i) **the early AGB is the contaminant below log L 3.0**, 20–43 %, largest at 2.1–2.3, the AGB bump, where the
  helium-shell burners pile up; it fades by 3.0. (ii) **The thermally pulsing AGB is the contaminant above 3.0**, 21–47 %,
  in exactly the slices that carry the per-star S/N. (iii) Core-helium burners only at 3.3–3.4 (14 %: intermediate-mass
  stars past the hot edge's looser top) and at the very bottom (6 %, the clump's tail). (iv) Above 3.4, TP-AGB only: a
  separate population (semi-regular and Mira-like pulsators, possibly another law), outside the band, a sample of its
  own later. So the law needs at least an RGB component and an AGB component (early and TP-AGB may share one, with a
  luminosity-dependent weight from MIST as a prior), and the per-star sample (3.0–3.4) is ~30–50 % AGB by MIST: the AGB
  term is not a small correction there. The shares are MIST's through an assumed star-formation history: a prior, not a
  measurement.
- **No retraining for the band.** The per-star stars (log L ≳ 3.0, νmax ≲ 1.2 µHz) are inside study 62's training
  (log L 2.5–3.7, νmax ≤ 4.6 µHz); the first look runs the grid, whose range reaches 23 µHz. Caveats: the relation's
  normalization (a factor ~2 moves the boundary to log L ~2.8, still inside); DR4's instrument fit (fetched
  2026-12-03) finds the noise half the simulator's, which moves the boundary down to log L ~3.0. The pilot's S/N counts by luminosity check it on DR4.

**The per-star method (production route, not yet validated):** study 62's head (`template-head-lsp-gband-v0`, G only,
7 parameters with the LSP) proposes; importance sampling against the exact likelihood (NPE-IS); k̂ flags bad proposals;
the fallback ladder takes flagged stars (rung 1: 16 384 draws; rung 2 not built; nested sampling last). The grid is a
fallback and a check only: its bias leans the same way on every star (A44, A51). Study 89 (running) scores NPE-IS, S1
and T against 130 nested-sampling references and sets K and the k̂ threshold.

**Key numbers:**

| quantity | value | source |
|---|---|---|
| December list (DR3) | 3.9 × 10⁶ candidates; 2.71 × 10⁶ of them in T1's G range (8–13) | study 50, A34 |
| **DR4's pre-cut (measured 2026-12-02)** | **2 784 066** stars (query cuts 4 833 007); 309 820 quiet (after the rerun); 92.6 G epochs a star after cleaning against 74 by `phot_g_n_obs`/9 (open: §4, finding 4) | study 102, 83 |
| T1 after all cuts | the band (log L 2.0–3.4): 868 485 DR4 stars (GSP-Phot, FLAME; 787 170 with the top at 3.2, the box 699 486), ~192 000 of them at log L 3.0–3.4 where S/N nears 1; the per-star share at S/N ≥ 1 ~10–26 % before DR4 (study 71, the box; the pilot's summary gives DR4's) | dr29, study 71 |
| NPE-IS, 16 384 draws | 7–12 A100-s a star; a one-star task 4.8 min (setup and compilation) | study 87, A54 |
| the grid | ~5 A100-min a star | study 83's sizing |
| a nested-sampling reference | 1.3–5.3 A100-h a star (two runs), more with the LSP | A54, study 88 |
| the likelihood | 0.5 ms a call at batch 16 384, 1.0 ms at 512 (A100) | study 92 |
| T1 on NPE-IS at 12 s a star | ~530 A100-h, ~1.4 days at 16 GPUs | arithmetic |
| GPU budget at the cap | ~380 A100-h a day | 16 GPUs × 24 h |
| the population fit | 398 stars with the contamination term: 7.8 laptop-hours (not yet vectorized) | A63 |
| raw epochs on ceph | ~45 MB a batch of 1000 stars: ~125 GB for DR4's 2.78 × 10⁶ pre-cut stars, ~9 GB quiet | study 83, 102 |

## 3. Before the release (T−2, T−1)

| # | step | who | done when |
|---|---|---|---|
| P1 | Study 89 read (K, k̂ threshold, NPE-IS against S1, the failing cells) | Claude | numbers in A54 |
| P2 | **The campaign's stage set to the NPE route**: study 83's `stars` stage still runs the grid by default (`star-stage` with no `--method`); with P1, `--method npe-is --head …` and the ladder's rung 1, its time limit from study 87 | Claude, Alexandre's go | study 83 planned with it, a local test green |
| P3 | The head on DR4-like inputs (T1.19 (a): jitter, bad epochs kept, ε) | Claude | k̂ and ν_c shifts by stratum written down |
| P4 | Rehearsal v1, 50-star pilot through the NPE route (T1.21) | Claude builds, Alexandre submits | the law's chain runs end to end |
| P5 | Prerequisites on ceph, checked by Alexandre: MARCS grid at `data/bc_marcs`, `infrared-catalogue-v0` present, study 61's survey files at `data/reference_surveys/`, the dust maps at `dust_maps`, the December list `december-list-refine-v0/summary/list.npz` | Alexandre | each path listed |
| P6 | The drill (§7) | both | the runbook amended |
| P7 | A60 and A61's decisions accepted; the flag as a column of the per-star row (WP7) | Alexandre; Claude | committed |
| P8 | The software installed at a known commit, no update while runs are queued (§1) | Alexandre | the commit noted here |
| P9 | The Gaia DR4 mirror on rusty: its path, the tables' directories and one file's first lines sent to Claude (D0 step 1) | Alexandre | study 102's check planned |

## 4. The release: steps, commands, go/no-go

### Where we are (2026-12-03, 03:30 UTC)

| step | run | state |
|---|---|---|
| D0 check | `dr4-mirror-check-v0` | **passed** (7591063) after three fixes: DR4's own layout, polars for zstd, the locked tables left out |
| D0 extraction | `dr4-mirror-v0` | **done**: 256 tasks of ~4 min, merge 1 min. Go D0 (below), with the pre-cut at 2.78 × 10⁶ |
| D0 figures | `dr4-mirror-slim-v0` | done; dr11–dr13, dr25 (colour–magnitude), dr26 (the new sources' sky) drawn from data; the dry-run figures removed |
| new sources | `dr4-new-sources-v0` (study 105) | **done** (findings 1) |
| early campaign | `dr4-early-v0` (study 83, `DR4_CAMPAIGN_STEP=early`) | **done**: the dust prior (16 tasks) and the 2MASS match (one task, 63 s for 2.78 × 10⁶ stars) |
| locked tables | `Astrophysical_parameters/Ap*`, `Auxiliary/CommandedScanLaw` | **readable** (the owner fixed the permissions, 13:30 UTC) |
| late step | `dr4-mirror-late-v0` (study 102, `GAIA_DR4_MIRROR_STEP=late`) | **done** (findings 2); its slim copy `dr4-mirror-slim-ap-v0` fetched, dr27 drawn |
| quiet rerun | `dr4-mirror-quiet-v0` (`QUIET_SHARE_RERUN` 0.09) | **done**: 309 820 quiet stars |
| campaign | `dr4-campaign-v0` (study 83; bundles r1–r4) | **done where it matters**: clean-list, clean-quiet (findings 4), metallicity, quiet, instrument (r1). Its thermometer (r1–r4: the time-outs, then GSP-Phot dropped) and its NPE pilot, stars, rung1, merge1 cancelled before they started |
| thermometer | `dr4-thermometer-v1` (study 83, `DR4_CAMPAIGN_STEP=thermometer`; a1a4dd4) | **done, not used** (02:40 UTC): 2 784 066 stars, 2 741 106 fitted, 42 960 no K_s, none failed or off the grid; 40–97 min a task (12 timed out at 2 h, rerun at 3 h as `-r1`). **But no star took GSP-Spec** (`feh_source` gspspec 0): finding 9 |
| thermometer v2 | `dr4-thermometer-v2` (study 83, `DR4_CAMPAIGN_STEP=thermometer`) | **metallicity validated** (fetched 2026-12-03): clean GSP-Spec for 64 % of the 2 784 066 stars (v1: none); against APOGEE (61 726 stars) +0.04 dex, scatter 0.11, outliers 0.1 %, pull 4.8 (the thermometer inflates GSP-Spec's errors by it); against GALAH +0.06, 0.12, pull 1.8; the offset runs with T_eff (−0.06 at 3300–4000 K, +0.07 at 4500–5200 K, APOGEE), not corrected; only 895 clean APOGEE matches below 4000 K. GSP-Phot +0.19 dex, scatter 0.19, pull 19.5 against APOGEE (out, as decided). **31 tasks timed out** (2026-12-03): metallicity done; thermometer 69 of 100 done, tasks 2–16 and 25–40 past 3 h; summary and slim cancelled. The shards are alike (stars dealt in turn) yet took 53 min (most) to 2.9 h (17, 41, 42), the slow ones neighbours in task number: the node, not the stars. Resubmitted at 8 h a task: `gs-dr4-thermometer-v2-r1` (thermometer 7600649, 31 tasks, all running at 14:19 UTC → summary 7600680 → slim 7600681), ≤ 249 CPU-h, ~1–3 h. Was: submitted 04:41 UTC (metallicity 7598926 → thermometer 7598927 → summary 7598928 → slim 7598929); was planned, held (decided 2026-12-03 by Alexandre: submitted tonight, after the posterior-sample tests and the audit session's held-out set): its own metallicity validation, then the thermometer with the flags fixed, summary, slim |
| instrument refit | the first stage of `dr4-bright-grid-v0` (`instrument`, 2026-12-03) | **done, kept** (7598922, 2.5 h, exit 0; **adopted 2026-12-03 by Alexandre** as DR4's instrument: `dr4-bright-grid-v0/instrument/instrument.npz`, which `INSTRUMENT` in study 83 names; v1 reads it, no refit; its limits, all conservative, in the DR4 book's instrument chapter): the campaign's quiet stars, `--star-excess`, G bins split at 10.8 and 11.6; its log: j₀ 0.71 ppt, ε 0.015, η rms 0.10, drift rms 5.8×10⁻⁵, the share flagged variable rising over the iterations to 0.45 (to look at when fetched) |
| bright grid | `dr4-bright-grid-v0` (study 83, `DR4_CAMPAIGN_STEP=bright`) | **stopped** (2026-12-03, 14:35 UTC, Alexandre: stars and merge cancelled; 142 stars finished, kept as the before; study 112's sheets show the May 2015 common dimming pulling ν_max low; to rerun as `dr4-bright-grid-v1` from the clean-up with the common windows dropped). Was failing (12:50 UTC): pilot done (900 stars; 601 168 held out, 1 392 262 outside the box, 31 961 without thermometer). Stars tasks 0–15 **out of memory** (32 GB host) after 4 stars each, ~2.4 h; 16–31 running, 58 pending, merge waiting. Each star took **1 086–3 241 s**, not ~5 min: nearly every DR4 star hits the grid's 15-minute budget, which is per LSP reference (1–3 a star), and its cells reach 3 000–22 000. Ten stars a task cannot fit 4 h; the memory grows by star or with the cells (not yet known which). Shards are appended star by star, so finished stars survive a resubmit. Next: profile one DR4 star's memory and time, then size again (fewer stars a task, more memory, a per-star budget) |
| calibration | `sbc-v0` (study 103) | **running**, released: 8/10 at 20:20 UTC, then its summary; fetch and read (bw01) |
| bright v1 | `dr4-bright-grid-v1` (study 83, `DR4_CAMPAIGN_STEP=bright-v1`) | **pilot running** (`-r2`, 18:54 UTC, job 7603375, on thermometer v2's summary). Before: **clean-list done (all 43); pilot failed at once** (~17:15 UTC: thermometer v2's summary not there yet, as expected); `resubmit` reruns the pilot alone once the summary exists. Before: **resubmitted** 16:50 UTC as `-r1` (Alexandre; 29 clean-list tasks, locking off, then the pilot), **with the windows as they are**: three edges are half a day to a day tight (6880–6881 at up to 7 %, 6896.5–6898 at 3–4 %, 6911.5–6912 at 2.7 %, against ~1 %; the audit session's finding, measured here 2026-12-03), to widen for later runs. Earlier: **14 of 43 clean-list tasks failed** (2026-12-03, ~16:50 UTC): `unable to lock file, errno 11` when the check re-opened the task's own new file on ceph (a lock released late). Fixed in the bundle: `HDF5_USE_FILE_LOCKING=FALSE` in every CPU task's environment (`CPU_ENV`); v1 replanned, its submission kept in `record.json`. To do: cancel the stuck pilot (7601749, its dependency failed), wait for the other clean-list tasks to end, then `resubmit` (the failed indices and the pilot). Was: submitted 16:29 UTC (clean-list → pilot 7601749; rusty's code 0a33cdf): clean-list again with the common windows dropped (43 genx tasks, 8 GB, 1 h) → pilot (16 GB, 3 h) on the kept refit and thermometer v2's summary (must exist when the pilot starts; if not, the pilot fails at once and `resubmit` reruns it alone). No per-star stage: its run follows the memory profile |
| network's pilot | `dr4-npe-pilot-v0` (study 83, `DR4_CAMPAIGN_STEP=npe-pilot`; Alexandre 2026-12-03: "see the pipeline in action", the campaign to be replanned from the start later) | **first posteriors read** (2026-12-03, ~21:00 UTC, 19 of 20 shards, study 118, the DR4 book's "The network's pilot"): 855 stars, **94 % flagged** (rehearsal pilot r2: 20 %), median effective draws 10 of 4 096 (rehearsal 90), k̂ 2.8 (0.35). The head's proposals miss DR4's likelihoods: posterior less proposal, median over stars, log σ_L −2.3 dex, log Q −1.0 (rehearsal −0.4, +0.2); ν_max is placed low in both (+1.1, rehearsal +2.3), but DR4's bright posteriors are three times narrower (0.33 dex against 1.07), and only 28 % of the proposal's draws fall within two widths (rehearsal 44 %): the rehearsal's pilot never tested bright stars. Light curves alike in scale (rms ~3 ppt), G rows only in both; the G errors differ (DR4's bright pilot ~0.5 ppt, rehearsal ~1.9, training ~3): the suspect, untested. **rung1 and merge1 cancelled** (Alexandre, 2026-12-03: four times the draws cannot close two decades); stars and merge run on. Next: both networks retrained for DR4 (study 119, `network-dr4-v0`, §D2c; your call 2026-12-03, the laptop test T1.22 (d) skipped); the pilot then rerun on them. Before: **running** (`-r1`, 18:54 UTC, after thermometer v2's summary: pilot 7603370 → stars 7603371 (20 A100) → merge → rung1 → merge1; the clean-list's 43 tasks done at the first submission, whose pilot failed waiting for the thermometer). First submitted 17:43 UTC on 6bada5a (the windows widened; HDF5 locking off). Planned: clean-list with the **widened windows** (6874–6881, 6896.5–6902, 6911.5–6924) → pilot → unguided NPE-IS on every pilot star (20 A100 tasks, 1 h) → merge → rung 1 (16 384 draws) → merge1; 6 jobs, 86 tasks, worst 40 A100-h and 87 CPU-h, expected ~5 A100-h. Needs the windows on rusty (commit, update) and thermometer v2's summary. Guided NPE-IS (PLAN c′.1, the population-conditioned arm) to build next, then run on the same stars |
| thermometer v3 | `dr4-thermometer-v3` (study 83, `DR4_CAMPAIGN_STEP=thermometer-v3`) | **running** (submitted 19:23 UTC on 8457d8e): nodes 0 and 1 done at ~20:32 UTC, **69 min each** (4 146 s; 0.76 core-s a star with 128 processes, ~16× a laptop core: the node's memory bandwidth, each star ~9 passes over the 1.25 MB (T, A₀) grids, not the cores); nodes 2 and 3 started ~20:32 UTC, expected ~21:45 UTC, inside 1.5 h. The `gen` partition's per-user core cap lets 2 nodes of 128 run at once: two waves (to note in design/cluster_resources.md). **Since (2026-12-03, uncommitted):** the fit's grid traffic cut by two thirds (1-D weights, in-place sums, the meshes built once, no repeated iteration once log g is unchanged; the same results to 1e-9; 12 against 34 ms a star on a laptop core, twice the throughput at 12 processes), chunks of 1 400 (`THERMO_CHUNK`: ~130 table builds a worker against ~190), and each node checkpointed every 5 min (`--checkpoint-minutes`; a rerun after a time limit fits only the rest). For the next thermometer run, not this one. Planned (2026-12-03): the step at 3 800 K fixed. v1 and v2 dropped the likelihood's −Σ log σ_x while the floors jumped at 3 800 K: ~2 nats more for every star below it, the stars within ~100 K piled below (2.4× as many per kelvin below as above on DR4; on simulated giants 12 % of those truly 10–100 K above fitted below; study 117, the DR4 book's "A step at 3 800 K"). Fixed in `stars.thermometer` (the term kept; `floors` ramped over 3 600–4 000 K; tests). v2's inputs and metallicity validation; **on 4 whole rome nodes** (`gen`, `-C rome`, 128 cores, 500 GB, 1.5 h; the thermometer task's new `--workers 128`, a pool tested to give the same shard as one worker; v2's 100 one-core genx tasks took ~8 h of wall time for ~90 CPU-hours, held by the 50-job limit and shared, slower nodes); was planned as 100 genx tasks, 8 GB, 8 h; now worst 768 core-hours, expected ~100, ~15–25 min of wall time. After it: the pilots and the law switch to its summary (`THERMO_SUMMARY`), the pilots select again |
| thermometer: grid-edge stars | (2026-12-03, built) | stars whose T_eff posterior sits on the grid's end (5 600 K or 3 000 K) now get status 6 `grid_edge` (values kept, every reader takes status 0 only); `thermometer-summary` sets it from the stored T_eff for shards made before. v1: 24 849 at 5 600 K (GSP-Phot's T_eff 6 400–17 000 K: hot stars), none in T1's band. v2's summary gets it if this is on rusty when its summary job starts |
| EM on the conditioned network | study 115 (`EM_RUN=rehearsal` / `dr4`; Alexandre 2026-12-03: "run EM on this arm") | **built, planned** (2026-12-03): study 95's `pop-seven-d` (study 99's best: law-level bias below the gold references' floor, ~3× production's effective draws) given each star's population, a Gaussian in (log₁₀ ν_c, log₁₀ Δν) predicted by the previous round's law from the star's own (ℓ̂, τ̂, [Fe/H]^) (`population-centres`), its draws reweighted to the exact likelihood as any NPE-IS (`star-stage --population`), then the population fit; 3 rounds. `em-rehearsal-v0` (12 jobs, 132 A100-h worst) after `rehearsal-v1-law` (3 000 simulated stars, the true law known; 19 jobs, 110 A100-h worst; replanned with HDF5 locking off); `em-dr4-v0` (13 jobs, 76 A100-h worst) after `dr4-npe-pilot-v0`. Checked locally on the rehearsal pilot r2's 25-star fit: its predicted widths ~0.26 dex (clipped to the head's 0.2) and centres ~1.6 widths off: a poor round-0 law starts the loop narrow and off-centre; the weights stay exact |
| EM pilot on network-dr4-v1 | study 115 (`EM_RUN=dr4-v1`; Alexandre 2026-12-06: "prepare the EM pilot with the network") | **read; round 1 lost to a wrong flag, refit pending** (2026-12-08: round 1's draws were good; the stage flagged them on k̂ of w = Lπ/q, heavy-tailed by design under a narrow population (s_d 0.03 against the data's 0.48 dex), instead of k̂ of w N(y; m, s), the target the conditioned network was given and the population fit's integrand near it. Re-flagged from the stored draws (study 115 `reflag`, local `merge-1-reflag/stars.h5`): **196 ok, 103 flagged, k̂ median 0.57 (of w: 1.49), ESS 81 (of w: 8)**; against round 0, 82 gained, 32 lost. The stage now flags conditioned rounds on w N (`importance_terms.population_density`, `weight_diagnostics`; w's own in `k_hat_star`, `is_ess_star`). **Round 1 refitted on the laptop** (study 115 `refit`, fit-1's options, thermometer v5's `thermo-summary/` and quality v2's `flags/` fetched 2026-12-08: the same fit of round 0's file reproduces fit-0, the same 115 stars, every parameter within 0.003; quality v1 gives the same 5 left out and the same fits): **159 stars; a_g +0.66 ± 0.09 (pull −3.9), b_ν +1.57 ± 1.35, a_ρ +0.42 ± 0.05 (−1.6), b_Δν −1.42 ± 1.17; s_ν 0.108, s_Δ 0.060 dex**; every exponent toward the textbook (a_ρ by 2.1 combined errors). The loop works; the pilot is stratified with the old noise, so not a law. Next (2026-12-08, planned): `em-dr4-v2` (rounds 1–3 with the fixed stage) and the method ladder (`ladder-sim-v0`, `ladder-em-v0`), rows below. The DR4 book's § "The EM pilot" corrected.) Was: **read, failed at round 1** (2026-12-07, from the fetched files and `asl status --cached`; study 115 `pilot-figures`, numbers `emp`, emp01, DR4 book § "The EM pilot"): round 0 (unguided) 147 kept, 153 flagged, k̂ median 0.71, ESS 37, posteriors 0.36 dex wide (grid 0.19), kept stars agree with the grid (85 % within 1σ); its fit on 115 stars off the textbook law (a_g 0.57 ± 0.10, a_ρ 0.30 ± 0.03): a stratified, half-flagged pilot, not a measurement. Round 1 (conditioned, centres consistent with the data, widths in the training range) k̂ median 1.49, 298 of 300 flagged, so `fit-1` failed ("0 usable star(s) of 300") and rounds 2–3 were cancelled. Not separable here: the network (short of its steps), the old noise, the narrow populations. Next: the loop on simulations first. Before: **failed, rebuilt** (2026-12-06): submitted 23:25 on de2bde0 (receipt 9f85b5c5), every `stars-0` task failed at once: no `network-dr4-v1/one-b/model_00.eqx`. one-b continues the training in one-a's folder (`--model-stage one-a`), so the finished model would be `one-a/model_00.eqx`; and the training stopped short of its 10⁶ steps (one-b ran 18.8 h; Alexandre: "the network hasn't finished training"). Now a `head` stage first (`export-head --step -1`, new: the latest checkpoint of `network-dr4-v1/one-a/model_00/`, Alexandre: "let's just pick the latest checkpoint"), every round reading `em-dr4-v1/head/model.eqx`; `dr4_inputs.HEADS["dr4-v1"]` corrected to `one-a/`. Resubmitted 2026-12-06 23:51 on 979ab22 (bundle `gs-em-dr4-v1_20261206234536`, receipt 675b1b99; 16 jobs, 52 tasks): check the head stage's chosen step (`asl inspect gs-em-dr4-v1 --job head --log`). Built, planned (2026-12-06): `em-dr4-v1` on the grid pilot's 300 stars (`dr4-grid-pilot-v0/pilot/pilot.h5`), network-dr4-v1's `one-b/model_00.eqx` for both arms: round 0 unguided (`stars-0`, `--null-population`) and its fit, then 3 rounds of centres → conditioned stage → merge → fit; t1-dr4, giants-v1 (the old noise: a pilot of the loop), thermometer v5, the fit with quality t1-v2. 15 jobs, 51 tasks, worst 56 A100-h and 59 CPU-h (stages 10 × 1 A100 × 1 h; fits 1 A100, 64 GB, 4 h). **Submit only after network-dr4-v1's one-b has finished** (autoslurm has no dependency on another run yet). Compare round 0 with `dr4-npe-pilot-v1` (v0 network, same stars) and every round with the grid |
| EM pilot again, the flag fixed | `em-dr4-v2` (study 115, `EM_RUN=dr4-v2`; Alexandre 2026-12-08: "replan the EM pilot") | **done, fetched, read** (2026-12-08; `--read em-dr4-v2`; laptop checks in the session's scratch, not yet a study function). **The flag works**: flagged 34–35 % a round (round 0 51 %, v1's round 1 100 %), ESS median 65–81 (round 0 37), k̂ median 0.57–0.60; round 1 reproduces the laptop's re-flag and refit exactly (159 stars, every exponent). **Each star's posterior is the same every round**: stars ok in two rounds, ν_max and Δν medians move 0.03–0.08 of a width (median |z|), widths equal; against round 0 the medians agree and the widths are 15 % narrower, still 1.2× the grid's (round 0 1.3×), so the conditioned proposals do not cut the posterior. **The law does not settle**: a_g 0.66 / 0.69 / 0.67, a_rho 0.42 / 0.31 / 0.31, b_ν 1.6 / 0.8 / 1.2 (±1–1.4), b_Δν −1.4 / +1.0 / +2.3, the scatters collapsing in round 2 (log s_ν −2.2 → −5.3 → −3.0). Not the star set alone: on round 1's stars, rounds 2 and 3's draws give a_g 0.77, 0.73, b_Δν +1.2, +1.6, a_rho 0.38, 0.30. So the fit on ~160 stars' importance draws (ESS ~70, the fitted scatters far below the posteriors' 0.25 dex) carries Monte Carlo noise about as large as its stated errors, largest in b_Δν and the scatters, and the loop has nothing to converge (the posteriors are exact, the population only changes efficiency and which stars pass the flag, ~54 changing between kept and flagged a round). Every fit sits off the textbook (a_g 0.52–0.77 against 1, a_rho 0.30–0.42 against 0.5): the stratified 300-star pilot and the old noise, not a result. **Next**: the ladder's rung 2 (the truth fit against the draws' fit on ~2 000 stars) says how much of this is the draws; no more EM rounds on the pilot. Figures emv01–03 (posteriors by round, predicted against measured, the law against the textbook), numbers `emv`, DR4 book "The second run, em-dr4-v2" (study 115 `v2-figures`; the same-star refits `with_status`, `refit`, in `data/runs/em-dr4-v1-local/v2-merge-*`). Was **submitted** (Alexandre, 2026-12-08 11:13, on ac01ab7; jobs 7640120–7640131, receipt 98fecd93). Was **planned** (2026-12-08, offline on the laptop; commit, `asl software update`, plan, submit: §D-plan-1208). em-dr4-v1's rounds 1–3 again with the stage flagging conditioned rounds on k̂ of w N (272e1fe). Reuses em-dr4-v1's head, round 0's merged draws and fit-0 (round 0 is unconditioned: its flag was right); same stars, prior, instrument (giants-v1, the old noise), thermometer v5, quality v2. 12 jobs, 39 tasks: per round a genx centre (8 GB, 20 min), 10 A100 tasks of 30 min (round 1 took 7–10 min a task of 30 stars), a merge and the fit on a genx core (8 GB, 1 h; fit-0 took 136 s on an A100, 38 s and 2.3 GB on the laptop). Worst 15 A100-h and 20.5 CPU-h; expected ~6 A100-h (30 tasks of ~10 min and the start-up), ~2 h of wall time. Writes 3 × (centres, 10 shards, `stars.h5` ~60 MB, fit), ~200 MB. **Read**: each round's θ̂, step, flagged share and k̂ (`python studies/115_em_conditioned.py --read em-dr4-v2`); round 1 against the laptop's refit of v1's draws (159 stars, a_g +0.66 ± 0.09). Go: rounds 2–3 keep most stars (flagged < 40 %) and the step shrinks round to round |
| the method ladder, rungs 1–2 | `ladder-sim-v0` (study 131, `LADDER_STEP=sim`; PLAN T1.32; Alexandre 2026-12-08: "write the testing ladder into a cluster campaign") | **done, fetched; rung 1 no-go, read in progress** (2026-12-08; fetched `merge`, `merge1`, the 7 fits, both predictive checks, `instrument/` and the survey's truth, survey.json and thermometer, ~0.6 GB). **Rung 1: the stage measures nothing on the simulated stars.** 2 016 stars, 141 flagged (7 %; 246 through rung 1), k̂ median 0.40, ESS 185; but the posterior half-width in log ν_max is **1.30 dex at every G quartile** (DR4's em-dr4-v1 round 0: 0.36, em-dr4-v2: 0.25), the medians 1.0 dex below the truth (pulls −0.8 ± 0.5, every quartile and spectrum kind alike), and they **anticorrelate with the truth** (r = −0.29; with L_obs +0.26, where the truth has −0.90). Well-behaved weights with prior-wide posteriors: the likelihood itself carries no information on these light curves. **Why: the survey was too quiet** (2026-12-08, `select/` fetched): its giants' signals came from the Kepler amplitude relation (0.86 ppt at 1 µHz), and DR4's T1-range giants are 5–6× louder at fixed νmax; the selection's own ŝ: median 1.2 ppt against DR4's 3.1, S/N 0.52 against 3.7 (DR4's grid pilot, same median G: 8.9 ppt against 2.0). Nearly every simulated star had S/N < 1, where the posterior is the prior's: rung 1 tested a regime the DR4 pilots never ran in, not the stage. (A grid check on 3 bright stars was stopped after 70 min, unneeded once the forward model reproduced v0's ŝ.) **Superseded by `ladder-sim-v1`** (next row). **Rung 2: the truth fit passes** (a_g 1.01 ± 0.05, b_ν −0.41 ± 0.97, a_ρ 0.49 ± 0.02, b_Δν 0.28 ± 0.59; pulls +0.1, +0.1, −0.3, +0.5; per G quartile likewise), so the fit and the selection term are right (but μ_l, the LSP mean, pulls −9.2: t1-dr4's LSP support, as the docstring warned). **The stage's fit fails** (1 046 stars; a_g 0.53, a_ρ 0.39, its covariance NaN; fit-contam's errors: −4.5σ and −1.4σ), as it must on prior-wide posteriors. **Rung 3 (`ladder-em-v0`) waits** until rung 1 is understood. Was **submitted** (Alexandre, 2026-12-08 11:28, on ac01ab7; receipt 33bc1582; the first submit at 11:13 stopped at the install, C10). Was **planned** (2026-12-08; §D-plan-1208). Study 66 v1's chain at its law size (~3 000 simulated stars drawn, ~2 000 kept; raw DR4 batches, the reader, the instrument planted and fitted, T1's cut, richer light curves) with network-dr4-v1's head (`em-dr4-v1/head/model.eqx`, null population) under t1-dr4: rung 1, each star's posterior against its truth; rung 2, the law from the true y (exact posteriors) and from the stage's draws. Replaces `rehearsal-v1-law` (study 62's network; never submitted). 19 jobs, 59 tasks: survey (genx, 32 GB, 4 h), clean-up and instrument fit (genx), 20 + 20 A100 tasks (2 h; ~11 A100-h expected at em-dr4-v1's 20 s a star), 7 fits on genx (16 GB, 3 h), 2 predictive checks (A100, 1 h). Worst 82 A100-h, 113.5 CPU-h. Ceph ~3 GB in ~200 files. Go/no-go fixed before the data in study 131's docstring (rung 1: bright half's pulls median within ±0.3, width 0.7–1.5, flagged after rung 1 < 20 %; rung 2: the truth fit's pulls within ±2, then the stage's) |
| the method ladder, rungs 1–2 again | `ladder-sim-v1` (study 131, `LADDER_STEP=sim`; Alexandre 2026-12-08: "Recalibrate the amplitude law on DR4 and plan ladder-sim-v1") | **cancelled before it started** (Alexandre, 2026-12-08, all 19 jobs pending, nothing spent): the audit (`design/simulation_vs_dr4_audit.md`) found the survey's white noise 2.3 ppt per epoch against DR4's 0.87 (the simulator's illustrative error curve and a 1.2 ppt planted jitter), so even with DR4's amplitudes the median S/N would be ~1.4 against DR4's 3.7, and rung 0 (ŝ, noise-subtracted) would not have caught it; also the fit in the old box (ℓ 2.5–3.7) where DR4 uses the band (ℓ 2.0–3.4), no slow noise, 42 % of LSPs outside t1-dr4. Next: a v2 survey DR4-like in noise too, and rung 0 on S/N as well as ŝ, built as `ladder-sim-v2` (next row). Was **submitted** (Alexandre, 2026-12-08 16:33, on 303900d, planned there at 16:32; receipt 0e3ffc20; the survey stage's config checked: `amplitude` dr4, `lsp_fraction` 0.1). Fetch as v0 (merge, merge1, the fits, predictive, instrument, select, and the survey's truth, survey.json, thermometer); read rung 0 first (`survey_check`). Book: "The method ladder's first run" (§ sec:drb_ladder_v0; study 131 `v0-figures`, lad02–03, numbers `mlv`). Was **planned** (2026-12-08, offline). v0's chain, the survey with **DR4's amplitude relation** (`population_model.AMPLITUDES["dr4"]`: A₀ 5.0 ppt at 1 µHz and 5934 K, b −0.69, σ 0.09 dex; the Kepler relation's 0.86 ppt, −0.71, 0.1) and an **LSP share of 0.1** (v0: 0.4); truth.npz now records each star's amplitude. **The calibration** (study 131 `calibrate`, figure lad01, numbers `mla`, `data/ladder/amplitude_dr4.json`): DR4's ŝ for 60 000 of the 761 376 T1-range stars of `dr4-npe-pilot-v0`'s `candidates.npz`, the noise re-based from bright-v0's jitter to the giants' floor on `dr4-quiet-refit-v2` (ŝ median 3.17 → 3.14 ppt), νmax from thermometer v5 (1.2 M☉) with v0's scatter of true about expected (0.19 dex), fitted forward through the population's own amplitude model and ŝ's own estimator with an excess white noise (0.56 ppt). Loss by LSP share 0 / 0.1 / 0.2 / 0.4: 0.18 / 0.23 / 0.29 / 0.49, A₀ 5.3 / 5.0 / 4.8 / 4.0 ppt: DR4's spread at fixed νmax is one lognormal, no room for v0's heavy LSP tail; 0.1 keeps ~200 LSP stars for the stage. The method on v0's own survey recovers its relation within 0.03 dex in A₀, 0.05 in b (σ 0.15 for 0.10); the old relation through the model lands on v0's measured ŝ. Residual by colour within ±0.06 dex but at the lowest νmax (+0.15, 4 % of stars). Not modelled: the simulation plants no colour-rising white noise (DR4's giants' floor, 1–6 ppt beyond BP − RP 2.5). **Rung 0 added to the reading** (fixed before the data): the selected stars' ŝ medians by expected νmax within ±0.1 dex of DR4's on 0.3–10 µHz (`survey_check`), else rungs 1–3 are not read. Resources as v0: 19 jobs, 59 tasks, worst 82 A100-h and 113.5 CPU-h (louder stars may cost the stage more per star; v0's 2 h tasks had room); ceph ~3 GB, ~200 files. `ladder-em-v0` will read v1. |
| the method ladder, rungs 1–2, DR4-like survey | `ladder-sim-v2` (study 131, `LADDER_STEP=sim`; Alexandre 2026-12-08: "Core and cheap (A–I)", the audit's fixes A–I) | **done except `fit-nosel`, first read** (2026-12-09, laptop; numbers saved as `lvt` by study 131 `v2-figures`, which supersede the ones below): **rung 0 go** on every check (noise −0.08 to 0, S/N 0 to +0.06, n_g within 0.02 dex; BP − RP within 0.10 mag; loud share 1.19×). **Rung 1**: pulls pass in the bright half (ok stars, 959: ν_max median −0.22, width 0.94; Δν +0.17, width 0.67, its posteriors a little wide; the same in each spectrum kind and G quartile), but **33 % still flagged** after rung 1 (47 % after the stage; go needs < 20 %), 62 % of the large-amplitude stars. **Rung 2**: the truth fit's four exponents within ±0.8 (a_g −0.76, b_ν +0.62, a_ρ −0.62, b_Δν +0.62); its ℓ and τ parameters' pulls (μ_ℓ −12, τ₀ −21, σ_τ +38) are against a **stale truth**: `fit.json`'s truth is the parametric population (μ_ℓ 3.1) while fix B draws from DR4's table (ℓ mean 2.63, sd 0.41), so those are not judgeable until the truth is the table's. The stage's fit: b_ν −2.7, b_Δν −2.8, log s_Δν +46 (it wants a far larger Δν scatter: wrong Δν on some stars?); by G quartile a_g −6.7, −5.1, −4.2, −1.6. **`fit-nosel` empty** on the laptop (no done marker: failed or not fetched; its log is Alexandre's to check). Rung 3 (`ladder-em-v0`) waits. Book: "The method ladder's second run" (§ sec:drb_ladder_v2; study 131 `v2-figures`, lad04–06, numbers `lvt`). Recomputed there: the bright half's ok stars are 962 (G ≤ the stage's median), ν_max width 0.95, Δν width 0.66; the table's ℓ mean 2.62 (sd 0.41); the stale-truth parameters are five (σ_ℓ +7.6 and β −6.8 as well); the stage's full fit a_g −1.9, a_ρ +0.9 (both within ±2). Was **submitted** (Alexandre, 2026-12-08 21:42, on 7401966 pushed and installed, planned there at 21:41: bundle `gs-ladder-sim-v2_20261208214159`, receipt 3fde5b85; 19 jobs). Was **planned** (2026-12-08, offline). v1's chain with the survey DR4-like in its noise and population (study 131 docstring, "ladder-sim-v2"): **A, F, I** the planted instrument is `dr4-quiet-refit-v2`'s (`quiet_stars.DR4Instrument`: j₀ by G × colour, η, the daily drift, the giants' floor), reported errors σ_G(G) × lognormal (0.24, σ_ln 0.24; DR4's giants 0.44–0.63 ppt), quiet stars with DR4's errors, variable share and ε 0.3 %, giants' ε log-uniform 0.1–1 %, bad epochs at `dr4-w1`'s windows; the instrument fitted as DR4's (`drift_bin` 1, `star_excess`, DR4's G edges, 4 iterations); **B, E** T1's population from DR4 (`population_inference/t1_dr4_table.py`, study 131 `table`: ℓ̂ 1.8–3.6, DR4's branch ridge and width, donors' G, σ_ℓ̂, σ_τ̂, corr, A₀ with E(BP − RP) = 0.40 A₀, large-amplitude share per bin and a power-law rms above 50 ppt, index 2.08), fits with `domain: "t1"`; **C** LSP periods log-uniform within t1-dr4's support, σ_L/A from OGLE donors only; **G** transit loss 0.045; **H** `BlendPrior` + `ScanFloor`. **Laptop check** (3 000 giants, 4 000 quiet stars; local run `data/runs/ladder-v2-local`, not for the cluster): the extended rung 0 passes every check: noise and S/N medians by G within 0.06 dex of DR4's (v0: +0.31–0.43, −0.72–−0.87 dex), n_g 54/87/145 (DR4 52/86/149), BP − RP 1.46/2.06/3.23 (DR4 1.46/1.99/3.35), ŝ > 50 ppt 1.4× DR4's (v0 2.7×), ℓ̂ 2.04/2.55/3.37 (DR4 2.07/2.56/3.35), T_eff median 4055 K (DR4 4056); the daily-bin instrument fit recovers the planted j₀ within 0.1 ppt and the drift (0.18 against 0.16 ppt rms), in 59 s and 1.2 GB on 4 000 quiet stars; its variable share 22–43 % against the 29–70 % planted (DR4's own fitted share is likely below its truth: second order). **Rung 0 extended** (fixed before the data, `survey_check`, `rung0 RUN`, DR4's numbers in `data/ladder/rung0_dr4.json`): ŝ by expected νmax, noise, S/N and n_g by G within ±0.1 dex, BP − RP within 0.15 mag, the share above 50 ppt within ×1.5; rungs 1–3 read only on its go. Not fixed: slow correlated noise (enters with the likelihood's, T1.31), the intrinsic scatter about the law, the G ≈ 11 excess. Resources as v0: 19 jobs, 59 tasks, worst 82 A100-h and 113.5 CPU-h (instrument fit genx 16 GB, 2 h); ceph ~3 GB, ~200 files. Fetch as v0, plus `select/`; read rung 0 first. |
| the method ladder, the giants' floor check | `ladder-floor-v0` (study 131, `LADDER_STEP=floor`; Alexandre 2026-12-09: "Plan the check") | **done, read 2026-12-10: the cause is confirmed** (`floor-read`, lad08, `lfc`). (i) base reproduces v2: 72 % of the 164 wrong stars wrong again, 10 % flagged (82 % ≥ 70 %). (ii) with the floor 12 % wrong (≤ 25 % and under half of 72 %), 64 % right, 24 % flagged; their pull median 4.3 → 0.56, robust width 3.7 → 1.0. (iii) controls under the floor: median −0.08, width 0.93 (base +0.25, 0.97); 18 % flagged against 13 %. v2's flagged stars: 79 % still flagged in base, 60 % with the floor (the floor explains about a quarter of the flagging). Next: ladder-sim-v3 builds the giants' instrument from the simulated giants as DR4's chain does (`instrument-giants --table`). Was **submitted** (Alexandre, 2026-12-09 23:23, on 5f6163a, planned there at 23:23; jobs 7654081–7654090, receipt 45150c3c). Fetched 2026-12-10: `select/` (364 stars, none lost), `floor-instrument/` (the planted floor table), `merge-base/`: base's stage reproduces v2's (per star the median moves by ~¼ of the posterior width, controls' pulls correlate 0.94; 88 % of the wrong stars wrong again or flagged at the stage, a preview of test (i)). Still to fetch: `merge-floor/`, `merge1-base/`, `merge1-floor/`. **Read**: `python studies/131_method_ladder.py floor-read` (written 2026-12-10 before rung 1 ran: tests (i)–(iii), the refutation, the verdict; figure lad08, numbers `lfc`). Was **planned** (2026-12-09, offline on the laptop). Why: ladder-sim-v2's 164 unflagged stars with a ν_max pull beyond 3 (20–35 % below 1 µHz, confidently wrong, ~4.5× too high, more often the redder: 10 / 28 / 47 % for BP − RP 2–2.5 / 2.5–3 / > 3) and its flags rising with colour; suspect, the survey plants the giants' floor (up to 6.4 ppt) and the stage's quiet-star instrument has none (planted white noise 1.18 ppt median on those stars, applied 0.71). The same 364 stars (`studies/ladder_floor_sample.py`: 164 wrong, 100 flagged, 100 matched controls) from v2's clean list through v2's stage and rung 1 twice: `base` (v2's instrument) and `floor` (the same plus the planted floor, `instrument-giants --from-instrument`). 10 jobs, 22 tasks: `floor-instrument` and `select` (genx, 1 core, 4 and 8 GB, 15 and 60 min), per arm 4 + 4 A100 tasks (1 core, 32 GB, 1 h) and 2 merges (genx, 16 GB, 30 min). Worst 16 A100-h, 18.75 CPU-h; expected ~6 A100-h (364 stars × ~15 s, rung 1 on ~40 % × ~36 s, per arm), ~1 h of wall time (8 GPU tasks at once). Ceph: ~30 files, ~1 GB (v2's merged file is 0.37 MB a star: per arm the shards, the merge, rung 1 and its merge, ~0.5 GB). Go/no-go fixed in study 131's docstring: confirmed if `base` reproduces (≥ 70 % of the wrong stars wrong or flagged again), `floor` leaves ≤ 25 % wrong and fewer than half of `base`'s, the controls stay calibrated; refuted if within 10 points. If confirmed: ladder-sim-v3 with the giants' instrument built from the simulated giants, as DR4's. |
| the method ladder, rung 3 | `ladder-em-v0` (study 131, `LADDER_STEP=em`) | **built, plan after ladder-sim-v2 is read** (it reads `ladder-sim-v2/merge1` and `fit/`, its fits in the band `t1`; v0's rung 1 was a no-go, v1 cancelled). Study 115's loop on rung 1's stars, round 0 = rung 1's draws and rung 2's fit, the fits with rung 2's options (the truth's pulls each round). 12 jobs, 69 tasks: per round a genx centre, 20 A100 tasks of 1 h, a merge, a genx fit (16 GB, 3 h). Worst 60 A100-h, 71.5 CPU-h. Go: every round's pulls within ±2, no drift beyond the errors. Rung 4 (the noise ablation, T1.31) is not built: the likelihood's switches first |
| the giants' noise with s fitted | study 124 (`STUDY124_RUN=noise-scale`; Alexandre 2026-12-06: "plan the jobs for the noise fits, all to be done on the cluster in a single campaign"; design `giants_noise_v2.md`, "The campaign") | **done, rejected** (2026-12-07; fetched: summary, verdict, checks merges, fit and inject JSON): 2 of 13 checks pass (C1 beats M0, C6). The scale is real (M1 gains a median 3 418 in held-out log likelihood; s 0.65–10.5 rising with colour), but held-out var z 1.06–1.17, σ quartiles off 7–32 %, |z| > 3 2.5–4.2 × the prediction; C5's ln v pulls −2.0/−1.7/−0.6. Read in the DR4 book, "The giants' noise with the error scale fitted": C1's z used exp⟨ln j⟩ (Jensen: with ⟨j²⟩ var z is 1.00 on bins 0 and 13); c–j and j–b ridges; the j population's quadrature collapsing (σ_j 8–25) at G 10.8–11.6; L-BFGS stopping on ridges (8–36 iterations; the laptop's refit of injection 8 152 worse in log likelihood than the cluster's). giants-v2 not written; pilots stay on giants-v1. Probes: study 124 `noise-probe`, `real-probe` (data `dr4-noise-scale-probe-local`). Was **running, resubmitted** (2026-12-07 00:06 ET on 607f424, receipt b5687357): a plain `submit` resubmits every stage, not only the failed one, so the 23:17 submission (16a97bf1) was cancelled whole, its `fit`/`inject` ~50 min in; next time cancel the old submission first. At 05:12 UTC: `fit` 5/25, `checks-old` 2/10 done, 8 running, none killed. Before: **`checks-old` out of memory** (2026-12-07 04:54 UTC): 8 of its 10 tasks killed at 8 GB after 10–13 stars each; `fit` (1/25 done) and `inject` (20/50) still running. Cause: `grid_evaluator._compiled` keys its cache by the noise model's identity, and each star builds its own, so every star kept its compiled likelihood (measured locally: +0.45 GB a star, 1.7 → 3.5 GB over 5 stars) until 16 had piled up. Fixed: `forget_compiled()` after each star in `star-checks` (flat, 1.66 → 1.84 GB over 5 stars). `checks-new` has the same bug and hasn't started, so it gets the fix if the commit is installed before it runs; `checks-old` reruns with a plain `submit` once the run has stopped (only it and the stages after it lack done markers). The star stage's loop may leak the same way (the bright grid's out-of-memory, row above): not yet checked. Was **built, planned** (2026-12-06): `dr4-noise-scale-v0`: `fit` (25 bins × forms M0–M5, C1–C4, C1's ecliptic bands and the FoV check, and the sky term judged on held-out pairs, added 2026-12-06), `inject` (C5, 50), `summary` (F2, F3, the verdict, `noise_table.npz`), `instrument` (the candidate giants-v2, the sky term kept on the curves), `stars`/`merge` (C6: dr4-npe-pilot-v1's stage under it), `checks-new`/`checks-old` and merges, `verdict` (`verdict.json`). 11 jobs, 121 tasks, worst 20 A100-h and 237 CPU-h; independent of every running job. Fetch `summary/summary.json`, `summary/noise_table.npz`, `verdict/verdict.json`, the `fit/` and `inject/` `bin_*.json`. giants-v2 enters `dr4_inputs` only if `verdict.json` accepts. First submitted 23:13 on e36bf02 (old sectors; receipt f017c2d8), **cancelled** by Alexandre minutes later; **resubmitted 2026-12-06 23:17:51 on de2bde0** with the balanced folds (receipt 16a97bf1) |
| the giants' noise with s fitted, v1 | `dr4-noise-scale-v1` (study 124, `STUDY124_RUN=noise-scale-v1`; Alexandre 2026-12-07: "let's fix the z formula and the stopping rule", then "let's run this on the cluster") | **done, rejected** (2026-12-07; fetched: summary, verdict, merge, checks-new-merge, `fit/` and `inject/` JSON): 2 of 13 checks pass (C1 beats M0, C6: 142 stars, χ² median 0.99, 0 fail). **The z fix worked**: held-out var z 1.00–1.03 in every bin (v0 1.06–1.17). Still failing: σ quartiles (worst 3–36 %, median 10 %; worst at G 10.8–11.6), C3's tails (|z| > 3 1.3–3 × the prediction on each side, beyond 5 0.5–1.3 ×: the Gaussian core plus a Cauchy is the wrong shape between 3 and 5σ), C5's ln v pulls (−1.3/−1.6/−0.7), C4 in 3 bins, C2, the sky term (worse in 23 of 25). Forms: M2 22, M1 3, M5 none. **The 6 h pairs: injections unbiased** (f pulls mean 0.01, width 1.6: the 8-draw bootstrap errors 1.6 × too small); on the data f +0.05 to +0.30 at BP − RP 1–1.6, −0.11 to −0.24 at 2.5–6, the same in every G row: the method does not make the colour pattern. By colour column the injections' f (truth 0, star signal on) averages −0.012 to +0.008, scatter 0.017 over all 50: flat in colour. The injections pass C3 (ratios 0.8–1.2), so the data's 3–5σ excess is the noise's shape, not the check's. Was **planned** (2026-12-07; committed for submission, see PLAN's Done log): v0's campaign on the fixed `pair_noise`: held-out z from each star's posterior mean of V (E[j_i²], E[b_i], and M3's scan-angle factor, which v0's z left out), L-BFGS stopped when the total nll falls by < 0.01 nats over 20 iterations (was: mean per-pair gradient < 1e-6). C6's old-noise checks are v0's (`dr4-noise-scale-v0/checks-old-merge`), not rerun. **The 6 h pairs in the fit task** (Alexandre: "include it in the campaign"): M5 on two epochs of one field one spin apart (two pairs sharing an epoch; `noise_scale.six_hour_record`), 8 bootstraps; the FoV check reads it (`fov_source` six_hour), the pairs' M5 beside it; on injections f's truth is 0 (`c5.six_hour_f_pulls`, reported). Locally on all 25 bins (laptop, `dr4-six-hour-local`): f from −0.24 to +0.30, errors ~0.02, 18 bins beyond 3σ, falling with colour in every G row. 9 jobs, 110 tasks: fit 25 × 6 h, inject 50 × 4 h (genx, 1 CPU, 8 GB), stars 20 × A100 1 h; worst 20 GPU-h and 392 CPU-h. Measured on the laptop (bins 7 and 22, all forms, ~5.5 cores): 2.5 min a bin without the bootstraps, so the 1-core tasks should take ~1–2 h. Same fits as v0 there (held-out ll within 0.1 except M4, ℓ not set locally), but var z 1.13 → 1.008 and 1.13 → 1.013, σ quartiles 0.97–1.05, sextants 0.97–1.06. Writes ~100 files, < 1 GB, like v0. Fetch as v0. |
| the quiet stars' binary and blend flags | `dr4-quiet-flags-check`, then `-v0` (study 124, `STUDY124_RUN=quiet-flags-check` / `quiet-flags`; Alexandre 2026-12-06: "plan it", after the giants' own sky map, measured without the pair-count biases, came out unrelated to the quiet stars' η: rank correlation 0.00 over level-4 pixels; giants' inner plane +5.0 %, +3.3 % without flagged stars) | **v0 done** (2026-12-07, `asl status`: 32/32 match, merge done); **the refit is a laptop step, not submitted** (an audit asked): study 124's `quiet_flags` (RUWE > 1.4, multi-peak > 10 %, `non_single_star`, a resolved pair: the giants' rule), `quiet_refit` (bright-v0's refit settings, no scale check; 20 000 stars in 232 s and 2.2 GB, so ~1 h for all 309 638) and figure gwn08 (giants measured, quiet term from every star, quiet term without the flagged), numbers `gwr`. **The control, `quiet-refit all`, done** (2026-12-07, 67 min, `data/runs/dr4-quiet-refit-local/all/`): same 309 638 stars and bins as bright-v0, η rms 0.102 (bright-v0 0.101), j₀ 1–10 % higher in every bin, **ε about 5× lower (0.09–0.32 of bright-v0's)**: R3's Cauchy outlier component (63992ec) in place of the 10σ Gaussian, as that commit foresaw. So compare the unflagged fit with this control, never with bright-v0. `merge/` fetched 2026-12-07: all 309 638 matched, **72 291 flagged (23 %)** (non_single_star 48 322, resolved pair 41 571, multi-peak 4 192, RUWE 0: the quiet sample was cut at 1.4). The rule now lives in `stars.quality_flags.binary_or_blend`. `quiet-refit unflagged` running on the laptop since 07:55; then `quiet-refit-figure`. The same two fits planned on the cluster: next row. Was **v0 submitted** (Alexandre, 2026-12-06 23:20, on de2bde0; receipt 6ea7c2b1): 32 match tasks of 45 min, 8 GB, and a merge; worst 24.5 CPU-hours, ~8 min a task expected. Sized by the check (done; receipt dd8b6889; read from its log by `asl inspect`, `gaia-seismo-jobs fetch` still failing): 2 cells, 1 002 stars in 17 s, and the quiet stars in 1 788 cells. Fetch v0's `merge/` by rsync. Planned (2026-12-06): `mirror-match` of RUWE, `astrometric_excess_noise`, `ipd_frac_multi_peak`, `ipd_frac_odd_win`, `ipd_gof_harmonic_amplitude`/`_phase`, `non_single_star`, `phot_variable_flag` and DR4's resolved pairs (AllSourceAstrometry, AllSourceFlags, NssMultiplicity) for the 309 638 quiet stars bright-v0 fitted (`dr4-campaign-v0/quiet/epochs.npz`, whole sky), then a merge. **The check first**: 2 genx jobs of 1 task (two cells), worst 1 CPU-hour; its done marker's `seconds` sizes the full run (placeholder 32 match tasks of 2 h, 8 GB: worst 64.5 CPU-hours). AllSourceAstrometry holds every DR4 source, so its cells may cost more than study 129's tables. Writes a few files of ~30 MB. Then, on the laptop: the quiet stars' jitter and η without the flagged stars, beside the giants' own sky map |
| the quiet stars' refit (cluster) | `dr4-quiet-refit-v0` (study 124, `STUDY124_RUN=quiet-refit`; Alexandre 2026-12-07: "let's plan the quiet star fit on the cluster") | **done, read** (2026-12-07; `all/`, `unflagged/` fetched): the same to 1e-8 as the laptop's runs. Leaving out the 72 291 flagged stars moves j₀ by −1.1 to +1.9 % (median −0.3 %), ε by −3 %, η rms 0.102 → 0.106; the share flagged variable falls ~5 points (0.43 → 0.38 at the bright end; 0.64 unchanged at G 12.5–13.5). **Binaries and blends do not set the quiet stars' jitter.** Was **submitted** (Alexandre, 2026-12-07 09:58, on 2c55a7b; receipt ce6e0d98; jobs `all` 7631753, `unflagged` 7631754; expect ~1.5–2 h each). Planned: `instrument-fit` twice with bright-v0's refit settings (`--star-excess`, G edges 7.5–13.5 split at 10.8 and 11.6, 30-day drift, whole sky, no scale check): `unflagged` with `--leave-out-flagged dr4-quiet-flags-v0/merge` (new), `all` the control. 2 genx jobs of 1 task, 1 CPU, 32 GB, 4 h; worst 8 CPU-hours; bright-v0's stage on the same stars took 2.5 h with its scale check. Writes `instrument.npz` and `summary.json` per stage (~a few MB). Then gwn08 from these files. |
| the instrument without the common windows | `dr4-quiet-refit-v1` (study 124, `STUDY124_RUN=quiet-refit-v1`; Alexandre 2026-12-07: "Yes, plan it", after the quiet epochs file was found to keep the windows) | **done, fetched, read** (2026-12-08, `data/runs/dr4-quiet-refit-v1/`). Against v0's `unflagged` (same 237 347 stars, same bins): **windows_dropped 486 239** (not ~380 k: that count was over the whole quiet file); j₀ 0.2–1.7 % lower in every bin; ε 0.45–1.26×, mostly lower (the windows' epochs were outliers); η unchanged (rms 0.113 both, correlation 0.955, differences 0.034 rms against errors 0.024); the variable share within 0.03. **The drift moved only in the windows' months**: outside them by 0.003 ppt rms (a common offset of ~0.008 ppt from the centring), inside **+0.96 ppt at TCB 1696–1726 d** (−0.22 → +0.74 ppt) and 0.01–0.04 elsewhere. The cause, from the quiet epochs' daily medians (outside the windows, ~11 000 epochs a day): after the 1699–1704.5 window the stars come back **+2.0 ppt bright and relax over ~8 days** (1704–1711), and 1688–1693 swings −0.8 → +1.0 ppt; with the windows in, the dimming hid it in the 30-day mean. **The whole first year is like this**: rms of the daily medians 0.72 ppt at 1660–1730 d, 0.29 at 1730–1990 (13 % of epochs; 29 days beyond ±0.5 ppt, all before 1978 d), against 0.045–0.062 ppt every year after (largest 0.22). A 30-day drift cannot follow it: it is common-mode noise at 1–30 d lags, the size of the quiet stars' κ (0.5–1 ppt) and τ_o. The giants' 1.8 h pairs cancel it. **Decided (Alexandre, 2026-12-08: "run this drift bin")**: the instrument again with 1-day drift bins, `dr4-quiet-refit-v2` (next row), and `dr4-noise-refit-v1` pointed at it. Figures qrv01–04, numbers `qrv`, DR4 book "The instrument without the common windows" (study 124 `quiet-refit-v1-figures`; the daily common mode cached in `data/runs/dr4-quiet-refit-v1/local/daily.npz`). The first year's pattern is a 12-day sawtooth (17 jumps up of 0.2–1.2 ppt, BJD 6956–7158, steady decline between), after a +2.1 ppt transient at BJD 6902. Floor (`instrument/`) identical to `unflagged/` but for `giant_j0`. Was **done** (2026-12-08, Alexandre). Was **running** (2026-12-08, `asl status --cached`: 1 running, 1 waiting; submitted by Alexandre on 16c4807). Was **planned** (2026-12-07). **dr4-noise-refit-v1 waits for its `unflagged/instrument.npz`.** `unflagged`: `instrument-fit` as v0's `unflagged` (bright-v0's settings, flagged binaries and blends out), now dropping the windows (summary `windows_dropped`, expect ~380 k epochs); v0's `unflagged` is the control. `instrument`: the giants' floor (`instrument-giants`, giants-v1's table, clean) on it: the candidate successor of giants-v1, the instrument every star stage reads. 2 genx jobs of 1 task, 1 CPU; 32 GB 4 h, then 4 GB 15 min; worst 4.25 CPU-hours; v0's fit took ~1.5–2 h. Writes 2 × (`instrument.npz` + `summary.json`), a few MB. **Read**: j₀, ε, η and the drift against v0's `unflagged`, by G; the drift in the windows' months most of all. **Go** to make it the instrument in use (`dr4_inputs.INSTRUMENTS`) only on your word. |
| the instrument with a daily drift | `dr4-quiet-refit-v2` (study 124, `STUDY124_RUN=quiet-refit-v2`; Alexandre 2026-12-08: "run this drift bin") | **done, fetched, read** (2026-12-08; fit 2.0 h, 18.3 GB). Same 237 347 stars and bins as v1; 2 006 drift bins (1 890 with epochs), error median 0.010 ppt. **The daily common mode left after the drift**, rms by period (TCB 1660–1730 / 1730–1990 / 1990–2800 / 2800–3700 d; daily medians of the unflagged stars, windows out): none 0.76 / 0.29 / 0.060 / 0.056 ppt, v1 (30 d) 0.56 / 0.28 / 0.055 / 0.049, **v2 (1 d) 0.18 / 0.13 / 0.034 / 0.030**; days beyond ±0.5 ppt 33 → 23 → 4; the drift follows the daily medians (correlation 0.94, slope 1.00). What remains in the first year is within-day (the sawtooth's slope, ~0.05–0.1 ppt a day). Against v1: j₀ −3.3 to +4.3 % (median +1.3 %), ε within 0.87–1.29 (1.61 in a 34-star bin), η correlation 0.978, change 0.024 rms (its errors 0.024), the variable share within 0.02; the floor the same table. **Go for `dr4-noise-refit-v1`** (it reads this file). Figure qrw01, numbers `qrw`, DR4 book "The daily drift" (study 124 `quiet-refit-v2-figures`). Whether v2 becomes the instrument in use (`dr4_inputs.INSTRUMENTS`, then every star stage) is your decision. Was **submitted** (Alexandre, 2026-12-08 10:10, on ac01ab7; jobs 7639572–7639573, receipt a4d6ade9). Was **planned** (2026-12-08). v1's two stages, stars and resources with `drift_bin` 1 d: 2 genx jobs of 1 task, 1 CPU; 32 GB 4 h (v1: 2.1 h, 18.3 GB), then 4 GB 15 min; worst 4.25 CPU-hours. Writes 2 × (`instrument.npz` + `summary.json`), a few MB. **Why**: v1's drift in 30-day bins leaves the first year's day-to-day common mode (0.3–0.8 ppt rms) in every star's residuals at 1–30 d lags, the size of the quiet stars' slow term; ~11 000 epochs a day give a daily bin ~0.01 ppt. **Laptop check** (2026-12-08, 20 000 unflagged stars, windows out): the daily common mode left after the drift, rms by period (TCB 1660–1730 / 1730–1990 / 1990–2800 / 2800–3700 d): 30-day bins 0.56 / 0.29 / 0.067 / 0.066 ppt, 1-day bins 0.11 / 0.08 / 0.040 / 0.038; j₀ within 1.5 %; the same speed (27 s either way on 5 000 stars; a 68-min laptop run was the laptop, not the bins). **Read**: the daily common mode after the drift (rms by period, against qrv01's), j₀, ε, η against v1. **Then submit `dr4-noise-refit-v1`** (it reads `dr4-quiet-refit-v2/unflagged/instrument.npz`). Fetch `unflagged/` and `instrument/` by rsync. |
| networks for DR4 | `network-dr4-v0` (study 119; PLAN T1.22 (e); the model book's Table "T1's networks") | **submitted** (Alexandre, 2026-12-03 23:25 UTC, on 8a58a6b; receipt b528c714): library → validation (10) → unguided, conditioned (A100s, ~6 h each expected). Built and planned the same day: both networks, unguided and population-conditioned, retrained with the star token reading the row count alone (no G, colour, L, T_eff, sky position), no band flags, the periodogram's 8 peaks, on the v3 stream (DR4's noise: errors × 0.15–1.2, median 1.3 ppt against v2's 2.3; the instrument's ψ floor from study 109's quiet stars), the prior `t1-dr4` (`stars.seismic_prior`, T1's one definition, also the stage's interim prior): ν_c's core to 2 d⁻¹ (23 µHz; was 5.8 µHz), the LSP from 30 d with P_L ≥ clip(10/ν_c, 30, 1000 d) (38 % of DR4's candidates have LSPs below the old 300 d edge), and the periodogram to 2.4 d⁻¹ (was 0.6), for T1's domain from log L 2.0; study 95 v1's recipe otherwise. **NPE-IS with these networks must run `star-stage --prior t1-dr4`.** 4 jobs, 13 tasks; worst 48 A100-h and 1 590 CPU-h, expected ~12 A100-h (two 6 h trainings at once); ~3 GB on ceph. Commands in §D2c |
| RVS/XP labels | `dr4-rvsxp-labels-v0` (study 83's `rvsxp-cut`, `labels-cut`; the file `~/ceph/gaia_dr4_rvsxp_labels.parquet`, **from Andy Casey**, 2026-12-03: fits of each star's RVS and XP spectra, 20 091 780 rows) | **done, read** (2026-12-03; the DR4 book §4.5): 2 771 779 of the 2 784 066 pre-cut stars matched, 44 columns (T_eff, log g, [M/H], [α/M], v_mic, E(B−V), each with errors; RVS-only and XP-only solutions; χ², modes, flags). The combined solution equals XP's. In T1's band (929 504 stars): Gaia's colours used for all but 46, the parallax for 89 % (so our thermometer must not multiply its T_eff by our own G/BP/RP likelihood); T_eff against APOGEE −53 K, scatter 24–36 K in every bin (1.3× the reported 25 K), against GALAH −25 K, 45–62 K; the cool end's scale between the surveys (RVS/XP − APOGEE −124 K, − GALAH +26 K at 3 300–3 600 K; the surveys differ by ~150 K there); [M/H] against APOGEE +0.02, 0.04 dex, running +0.05 → −0.07 from 3 500 to 5 100 K. **The method: a χ² fit of model spectra** (Andy, 2026-12-03), not a model trained on survey labels: the APOGEE comparison is an independent test, and the temperature scale is the synthetic grid's own (hence between APOGEE's and GALAH's at the cool end). Still to ask, for the methods section: the grid, line list and any tuning to benchmark stars. **Thermometer v4 submitted** (Alexandre, 2026-12-03 23:48 UTC, on 0e694e3; receipt fd1916e6; `DR4_CAMPAIGN_STEP=thermometer-v4`, `dr4-thermometer-v4`): T_eff from the labels alone (σ 30 K: the scatter against APOGEE does not follow the reported error, study 121), A₀ and L from the photometry given it, [M/H] from the labels (σ 1.2 × reported, ≥ 0.03); v3's four rome nodes, 3 jobs, worst 769 core-hours; the temperature scale's offset is register row H3 |
| thermometer v4 | `dr4-thermometer-v4` (study 83, `DR4_CAMPAIGN_STEP=thermometer-v4`) | **done, read, superseded by v5** (slim copy fetched 2026-12-04): 2 626 794 fitted, 903 546 in T1's band, 99.6 % of the band's T_eff from the spectra, median σ_τ 0.0032 (v3 0.0050); v4 − v3 +24 K, scatter 75 K (+39 to +60 K below 4 000 K). Its own HR diagram has stripes, a 3 300 K wall and a hot edge: 54 926 stars (6 304 in the band) whose written T_eff is not the spectra's (24 528 without usable labels, the colours' T_eff; 24 463 whose spectra fall outside MARCS at their log g, pinned to the grid's edge; 5 935 moved ~200 K into the nearest T with a model, at log L ≈ 3.9). The spectra's T_eff on v4's L is clean. Its clump matches v3's in L (1.788 vs 1.781, width 0.076 vs 0.077); its A₀ follows the labels' E(B − V) better (scatter 0.20 against 0.28 mag in the band). Figures: `data/thermometer_v4_check/` |
| thermometer v5 | `dr4-thermometer-v5` (study 83, `DR4_CAMPAIGN_STEP=thermometer-v5`; PLAN T1.24; study 123; Alexandre 2026-12-04: "let's get the extinction from the XP spectra") | **done, read** (2026-12-04, slim copy fetched): **go**. 879 058 in T1's band (v4 903 546: 4 430 in, 28 918 out, mostly no labels or v4's pinned stars); 19 908 filled from another log g, 13 in the band; in the band ℓ is v4's to 0.0011 dex (scatter 0.0085), as study 123 predicted to 0.0003; the HR diagram clean (rxa04); the clump unchanged. **Every reader moves to v5.** From the summary's log: 2 620 679 fitted, 41 471 no K_s, 27 937 no usable labels, 93 979 with the spectra's T_eff within 30 K of 3 000 or 5 600 K (status 6, `edge_status`), 0 failed; median σ_ℓ 0.020, σ_τ 0.0029; 64 s of work. Submitted (Alexandre, 2026-12-04 10:38, on 61c4e52; receipt c4d1b538): thermometer → thermo-summary → slim. Built and planned the same day: no fit; T_eff, log g, [M/H] and A₀ = 3.1 E(B − V) from the labels, ℓ from K_s and the parallax (`thermometer-labels`, `stars.label_luminosity`), MARCS's holes filled from the nearest log g (+0.03 mag); stars without usable labels status 7, out of T1. σ_A = max(3.1 σ_E,rep, 0.05 A₀) (study 123: three-cornered hat against APOGEE's infrared A_K and the dust map; the labels 0.05 mag, the infrared 0.17–0.26, the map 0.09–0.54). The clump (study 123) stays 0.075–0.08 dex wide at every A₀ with the spectra's A₀ (v3: 0.07 → 0.11). 3 jobs, 3 genx tasks, worst 1.2 core-hours; ~1 min of work. Commands in §D1c. **Then every reader moves to v5** (instead of v4) |
| giants' white noise | `dr4-short-lag-v0` (study 124; PLAN T1.25; Alexandre 2026-12-04: "turn this into a study") | **floor v1 done** (2026-12-04, from the logs): 169 066 held-out stars dropped, 734 480 fitted; the 8 sky folds move the table by 0.4 % (median), 6.4 % at most; `dr4-instrument-giants-v1/instrument/instrument.npz` written. Was resubmitted 2026-12-04 14:42 on d6a089e as `-r1` (summary 7613642 → instrument 7613643; the first submission, 14:09 on 752c1e1, failed at once: no `--from-dir` before d6a089e). Planned (2026-12-04, Alexandre: the held-out sky is kept even from the noise model): v0's table and its floor (`dr4-instrument-giants-v0`, done 13:45) included DR4's held-out sky, ~18 % of the stars; **v0 retired**. `dr4-instrument-giants-v1` (study 124, `STUDY124_RUN=instrument`): the table refitted from v0's shards with the held-out stars dropped, and 8 more times each sky sector left out (cross-validation), then the instrument file; 2 genx jobs, worst 6.25 core-hours. Every later star stage reads `dr4-instrument-giants-v1/instrument/instrument.npz`. Before: **done, read** (2026-12-04, summary fetched): 903 512 giants, 25 G × colour bins (figure gwn02). The white noise at zero lag rises with colour: 0.3–0.8 ppt at BP − RP 1–1.6, 1–3 ppt at 2.5–3.2, 1.7–6.3 ppt beyond 3.2, against an applied ~0.7: **the red giants' jitter is 1.5–9 × too small** (no quiet star so red). The grid pilot's ν_max excess follows colour (−0.16 dex at BP − RP < 2, +0.73 beyond 3.2). **Recalibration built** (Alexandre): j = max(j₀ e^η, j_g(G, colour)), `InstrumentFit.with_giants`, run `dr4-instrument-giants-v0` (study 124, `STUDY124_RUN=instrument`, one genx task; §D5), **submitted** (Alexandre, 2026-12-04 13:44, on 30e3a04; receipt 714193c8); every later star stage to read `dr4-instrument-giants-v0/instrument/instrument.npz`. Was **running** (resubmitted 2026-12-04 11:52 on 7801326 as `-r1`: short-lag 7612285, summary 7612286; the first submission, 11:46 on 61c4e52, failed at once: no `short-lag` task before the update). Local result (2026-12-04): on the two pilots' 1 200 giants, their pairs 1.8 h and 4.2 h apart give an extra white noise of 0.8–1.4 and 1.05–1.7 ppt, and 0.6–1.3 ppt at zero lag (between the linear and quadratic extrapolations), at or above the applied jitter (0.63–0.75) and twice Gaia's reported σ (0.46–0.67): the jitter is the instrument's, not the stars'; below G 11 it is 40–80 % low. The run: every T1 candidate in the network pilot's clean files, by G × colour. Commands in §D5 |
| NPE pilot v1 | `dr4-npe-pilot-v1` (study 83, `DR4_CAMPAIGN_STEP=npe-pilot-v1`; Alexandre 2026-12-04: "let's run the NPE pilot") | **done, read** (2026-12-05; `merge1/` fetched; study 112 `npe_vs_grid`, gpn01, numbers `gpn`, DR4 book): 207 ok, 86 flagged of 293; agrees with the grid below BP−RP 2.5 (median Δ 0.00 dex, 94 % within 2σ), 0.26 dex lower beyond; the red excess over the scaling relation falls from +0.73 to +0.16 dex at BP−RP > 3.2 (floor v1 or the network: the grid refit with floor v1 separates them). Submitted by Alexandre, 2026-12-04 22:46, on 589601e; receipt 72021d46: study 119's unguided head (500k steps) on the grid pilot's 300 stars, prior t1-dr4, floor v1, thermometer v5; stars (20 A100) → merge → rung1 → merge1. To score each star against its grid posterior; the conditioned head follows (study 115's loop). |
| white noise by luminosity | `dr4-short-lag-luminosity-v0` (study 124, `STUDY124_RUN=luminosity`; experiment 1, Alexandre 2026-12-04: "how do we know this model separates the physics from the instrument?") | **done, read** (2026-12-04; `luminosity/` fetched; gwn05, numbers `gwl`, DR4 book §2.3): d ln j(0)/dℓ positive in all 23 measured bins, median 0.39 (0.03–0.74; instrument 0, granulation-like ~1.15); j(0) up ~20 % across a bin's ℓ span. Confounded with sky (farther = lower latitude, crowded): next, the same split within latitude bins. The run's file has trends in only 3 bins (zero-width intervals got zero weight); `luminosity_trends` now fits unweighted. Submitted by Alexandre, 2026-12-04 23:04, on 67bef52; receipt 45a42ebd. Planned (2026-12-04): at fixed G and colour (the instrument the same), j(0) in three luminosity quantiles (thermometer v5), from `dr4-short-lag-v0`'s shards without the held-out sky; 1 genx job, 16 GB, up to 4 h. Flat: the instrument's; a trend: the stars' share. Then `luminosity_figure` (gwn05). |
| white noise by extinction | `dr4-short-lag-extinction-v0` (study 124, `STUDY124_RUN=extinction`; experiment 2, Alexandre 2026-12-07: "run the extinction split", then "that should be running on the cluster") | **done, read** (2026-12-07; `extinction/` fetched; 70 min, 1.8 GB peak; gwn10, numbers `gwx`, DR4 book §2.3): 658 818 giants in 23 bins, thirds of ~7 200; from the least to the most dusty third A₀ +0.85 mag, (BP − RP)₀ −0.14 mag (median). The stars' reading predicts Δ ln j(0) −0.05 to −0.42 (median −0.16); measured −0.06 to +0.26 (median +0.13), positive in 22 of 23 bins; at the lags themselves +0.04 (1.8 h) and +0.01 (4.2 h). **The noise follows the observed colour: the rise with colour is the instrument's, not the stars'.** Submitted (Alexandre, 2026-12-07 14:57 ET, on 6add604; job 7633882, receipt f2a7d5c1). Before: **failed at once** (14:54 ET, job 7633863, receipt 0d1b5dcd): submitted on 6072941, which lacks the task's `--split`/`--bc-grid` options (exit 2, seconds; nothing written): the code must be committed and pushed, then `asl software update`, plan and submit again. Planned (2026-12-07): at fixed G and observed BP − RP, the giants in thirds of A₀ (thermometer v5), j at both lags and j(0) in each, with each third's median E(BP − RP) for the stars' own spectra (MARCS on ceph, `data/bc_marcs`), intrinsic colour and ℓ (`short-lag-luminosity --split a0`, `short_lag.fit_by_extinction`), from `dr4-short-lag-v2`'s shards without the held-out sky. A dustier star is intrinsically bluer: no change across the thirds, the instrument's colour term; the change the across-bin colour trend predicts, the stars'. Laptop dry run (300 stars a third): the dustiest third +0.09 in ln j(0) (median), the stars' prediction −0.15. 1 genx job, 1 CPU, 8 GB, 2 h (measured: 4 shards 224 s, 0.76 GB; all 32 ~30 min, ~3.2 GB); worst 2 CPU-hours; writes `extinction/short_lag_extinction.npz` and `summary.json`. Fetch `extinction/`; then `python studies/124_giants_white_noise.py extinction` (gwn10, numbers `gwx`). |
| noise against lag; red-dwarf pilot; j at G≈11 | `dr4-renormalisation-test-local` (study 124, laptop, ~25 s: `renormalisation-test`, then `renormalisation-test-figures`; Alexandre 2026-12-07: "run the renormalization test first, then the pilot", then "run the held-out z check by lag with the drift") | **done, read** (2026-12-07; ren03–ren07, numbers `rlag`, DR4 book §§ on noise against lag, the pilot and j at G≈11). Quiet stars, 2 000 per G group, held-out sky left out. (1) The excess X(τ) = ½ Var(y_j − y_i) − ½(σ_i² + σ_j²) over Gaia's a/F: 0.5–0.7 at 1.8 h (= our j₀); bright stars flat from 6 h to years at ~0.8; faint (12.5–13.5) rising to 0.99 over months (slow noise); G 10.8–11.6 a day-scale peak at 1.6; the fields' offset o₁ − o₂ ~0.6 ppt rms. (2) Pair z by lag: σ² + j₀² fits the core at 1.8 h (var z 1.1, 1.0), too narrow at long lags (1.4–1.6); **the drift changes var z by ≤ 0.01** (one curve for all stars, rms 0.06 ppt; the excess is per star); σ² + a² fits the whole scatter (tails) at long lags (1.0–1.1) but is too wide at short ones; **σ² + a² + j₀² is too wide everywhere** (a already holds the white part). (3) Pilot: the quiet stars' white noise rises with colour as the giants' does (G 11.6–12.5, BP − RP 1.3→4: 0.47→0.86 vs 0.54→1.04 ppt): **the colour trend is instrumental**. (4) At G 11–11.6 the noise ∝ σ (1.8–2.1 σ; top-quartile σ 2.7 ppt), giants and quiet stars alike: s σ² takes it, j → 0, c < 0 (the c–j degeneracy); no flag marks the large-σ epochs. (5) The day-scale excess at G ≈ 11 is the instrument's, not the dwarfs' (Alexandre asked, 2026-12-07; `renormalisation-bump`, ren08, numbers `rbump`): it peaks at 3.3 ppt at G 11.25–11.5 (0.93 at 10.5–10.8, 0.48 at 12–12.5), the same for blue and red stars, and goes away with the σ > 1 ppt epochs (0.42–0.81 ppt at every G); those epochs come in runs of days (2.3× chance at the peak). Numbers of (5) with the common windows taken out (2026-12-07); (1)–(4) were read with them in, and the rerun moved every value by ≤ 4 %. Open: is the faint quiet stars' slow noise theirs or the instrument's; the noise model's third part (a slow instrumental term) awaits a decision. |
| do blends make the quiet stars' noise | `dr4-renormalisation-test-local` (study 124, laptop, ~10 min: `blending-test`; Alexandre 2026-12-07: "for subgiants, blending is more of an issue", then "add the study you did about blending in the book, very important reference") | **done, read** (2026-12-07; `blending.json`, numbers `rblend`, DR4 book § "Do blends make the noise?", Table tab:drb_blending). 700 quiet stars per G group (9.5–13.5) and kind, held-out sky left out; noise beyond σ at 1.8 h, 6 h, > 100 d. Blends (multi-peak or resolved pair, 14% of matched quiet stars) add 7–27% (most at G 10.8–11.6; common windows taken out, 2026-12-07); binaries (RUWE or NSS, not blends, 10%) add almost nothing; crowded (|b| < 10°) vs sparse (|b| > 30°) unflagged stars differ by ≤ 20% both ways (sampling noise). **Decision: calibrate on unflagged quiet stars only; no blending term for the giants; leave flagged blends out.** Repeat if the flags or the quiet selection change. |
| noise model in three parts: prototype | `dr4-noise-parts-proto-v0` (study 124, `STUDY124_RUN=noise-parts`; Alexandre 2026-12-07: "go ahead with the two-bin prototype", "this should run on the cluster", "checks to compare the calibration of our noise model vs the reported errors and the renormalized errors") | **FAILED in part (2026-12-08, `asl status`): giants 2/2, giants-inject 4/4 and quiet bins 1, 5, 6, 7 done; quiet bins 0, 2, 3, 4 (G 9.5–10.8, 11–12) TIMEOUT at 1 h, nothing written.** Cause: at G 11–11.6 the slow term collapses (κ = 0, s ≈ 4.8 at 11.25–11.6) and the two-term fit runs off (κ → 10⁶³, ℓ → ∞), so each of its 8 bootstrap refits crawls to Nelder–Mead's cap; the cluster is also ~4–5× slower than the laptop (fits 430–830 s against ~105 s), my sizing's error. Fixed (uncommitted): ℓ bounded to `ELL_RANGE`, only the one-term fit bootstrapped, `bin_<i>.json` written before the bootstrap and after each draw, `--bins` to rerun some; the rerun `dr4-noise-parts-proto-v0-rerun` (bins 0, 2, 3, 4; 4 genx tasks of 2 h, worst 8 CPU-h; sized on the laptop: the hard bin 155 s with the fixes) **submitted 2026-12-07 20:50** (code 8d2a767, job 7636202, receipt `c2399e21`); fetched 2026-12-08 (by rsync, into `~/Projects/data/runs` again, moved). **Read, all 8 bins** (study 124 `noise-parts-figures`, rnp01–rnp02, numbers `rnp`, DR4 book "What the prototype found"; v0's 4 bins re-judged from their stored fits on the same held-out pairs, `quiet_noise.bin_tables`, cached in `…-rerun/recheck/`): held-out Var u (z through each model's own distribution) — published σ 1.75–4.55 at every lag; renormalised 0.53–1.08 at 1.8 h, 0.74–1.21 at 1–8 yr, up to 2.48 at 0.3–3 d for G 11–11.6; **ours 0.85–1.15 at every lag outside G 11–11.6** (there up to 1.26 at 0.3–3 d: the day-scale runs, not stationary); white part alone 1.21–1.75 at 1–8 yr. κ 0.53–1.03 ppt, ℓ 20–141 d, τ_o 0–0.47 ppt, s 2.0–4.8, ν 3.8–7.0. The two-term fit degenerate everywhere. Giants: MW injection misses ≤ 10 % in variance (lowest knot of one replica, M2 the same), up to 4.8 bootstrap errors (they understate). **Go for the three parts with MW**; open: a σ-tied term for G 11–11.6's day scale (planned 2026-12-08: PLAN T1.30 (i), diagnostics first). **The quiet stars kept the common windows (found 2026-12-08, Alexandre asked):** `dr4-campaign-v0/quiet/epochs.npz` and `clean-quiet/` were cleaned before the windows were widened and keep them (`windows_from_times` → `kept`; 380 k of 27 M epochs, 1.4 %), and no reader dropped them, so the renormalisation tests (ren03–ren08), the blending table, this run's quiet half (v0 and rerun) and the first σ-term diagnostics had them in; the giants' pairs (`dr4-short-lag-v2`) are clean (0 of 2.6 M). Masked, the large-σ epochs' shared step at 0.3–1 d drops 62 → 25 ppt² at G 11.2 and 104 → 3 at 10.8 but stays 29–27 at 11.3–11.4: the feature is real, narrower in G than it looked. Fixed: study 124 reads the quiet epochs through `QuietEpochs` (mask without `in_common_windows`), `quiet-noise-parts --windows` (default the current version) drops them; the laptop analyses redone; the quiet stage again as `dr4-noise-parts-quiet-v1` (`STUDY124_RUN=noise-parts-quiet`, 8 genx tasks of 2 h); **done, fetched and read** (2026-12-08; study 124 `noise-parts-figures` now reads it, rnp01–02 and numbers `rnp` redrawn): taking the windows out changed almost nothing: κ ≤ 0.03 ppt, s ≤ 0.14, ν ≤ 0.2, held-out Var u ≤ 0.02 at every lag, the G 11–11.6 day-scale excess unchanged (1.27 at 0.3–3 d: not the windows); only ℓ moved (50 → 164 d at G 10.8–11, 141 → 65 d at 11.6–12), barely constrained. The quiet sample stops at BP − RP 1.8 (97 % bluer than 1.6) and G ≈ 9.4: the slow term and ν are measured on stars bluer than the giants (open: a colour check). Was **submitted** (Alexandre, 2026-12-07 23:28, on 1e304bd; job 7637437, receipt 6681fe71). **Still open (older, T1.28 R5):** every instrument fitted on the quiet epochs (bright-v0, giants-v1, `dr4-quiet-refit-v0`, whose drift these analyses subtract) has the windows' epochs in. **Fixed in the code (2026-12-07, Alexandre: "now that all the noise models use the bad data window")**: `instrument-fit` now drops them from an epochs file that kept them (`--keep-common-windows` to keep; summary `windows_dropped`, and the fit records `dr4-w1`); the fitted files above still need refitting (bright-v0 is giants-v1's base, the instrument in use). Outlier distributions, for the record: the pair fits use a Student-t (ν 3.8–7.0 fitted); the instrument fit and every per-star likelihood the Gaussian + ε Cauchy (A37); never compared in one likelihood (DP17, the ablation T1.31). DR4 book § "The noise model in detail, and how z is computed". **Where the pairs' tails come from** (2026-12-07, Alexandre: "if we use a student-t likelihood for the pairs, do we actually get to use a Gaussian likelihood for the real data?"; `tail-sources`, numbers `rtail`, rtl01): measured against the core, pooled pairs are 4–8× (short lags) and 5–11× (long) a Gaussian's share beyond 3 widths (ν 4–7, the pair fit's); each star's own width takes most of the long-lag tail, outlier epochs (0.15–0.37 %) most of the rest; left over the Gaussian null, a mild per-epoch tail, ν ≈ 10–25. **A Gaussian per star with its own variance and the Cauchy component is the right structure**; the residual tail is T1.31's outlier arm (Student-t ν ≈ 15). Fetched by rsync (into `~/Projects/data/runs` by mistake, moved). **Read (v0's done parts):** giants, MW beats M2 on held-out ll in both bins (+223, +1 695 nats); held-out var z at 1.8 h 1.02, 1.05 overall and flat by σ quartile (bin 11: MW 1.06/0.97/1.10/0.94, M2 0.93/0.89/1.13/0.86); published σ alone 2.8, 3.0; renormalised 0.79, 1.04 overall but **0.46→1.23 and 0.33→1.60 across the σ quartiles** (a constant a(G) is too wide at small σ, too narrow at large). Injections: MW recovers ln v(σ) within its errors in all 4 (M2 off by 1.6σ at the low knot once). Quiet bins 1, 5, 6, 7: one slow term, κ 0.53–1.0 ppt, ℓ 20–100 d, τ_o 0.23–0.48 ppt, s 2.0–3.1, ν 3.8–6.4; held-out z matches the fitted Student-t at every lag (the clipped var z 0.7–1.0 is what a t of ν ≈ 4 gives when calibrated: now also reported `gaussianised`); published σ: var z 1.8–3.3, rising with lag; renormalised 0.5–0.7 at hours, 0.9–1.2 at years; the white part alone 0.8–1.0 at hours, 1.3–1.7 at years. The two-term fit is degenerate in every bin. Was **submitted 2026-12-07 18:44** (code 6d767a0, receipt `1a513b45`). rusty genx, 3 jobs, 14 tasks, 1 CPU each: `giants` (2 × 8 GB, 6 h; `noise-scale-fit` M2 vs MW, the free form in σ, bins 6 and 11 = G 9.5–10.8 and 10.8–11.6 at BP − RP 1.6–2.0), `giants-inject` (4 × 8 GB, 4 h; MW recovers a known noise), `quiet` (8 × 4 GB, 1 h; `quiet-noise-parts` per G bin 9.5–13.5: s, j, τ_o, ν and one or two slow terms on half the stars, held-out z on the other half). Worst case 36 CPU-h; expected wall 2–4 h, all 14 at once. Ceph: 14 small JSON files (+ run records). Each reports held-out var z under ours, Gaia's published σ alone and the renormalised σ² + 2a(G)² (`head["error_models"]` for the giants, `heldout` in `bin_<i>.json` for the quiet). Laptop check (300 stars, bin 11): MW beats M2 on held-out ll; published var z 2.9, renormalised 0.98; injection recovered. Go: MW ≥ M2 held-out in both bins, injection within its bootstrap, quiet long-lag var z within 1 ± 0.1 with the slow term(s). Fail: inspect `bin_<i>.json` `parts`/`errors`; a slow term with κ → 0 at G ≈ 11 is expected (the day-scale runs are not stationary). Book § "The calibration run". |
| the noise model refitted in full | `dr4-noise-refit-v1` (study 124, `STUDY124_RUN=noise-refit`; Alexandre 2026-12-08: "plan a full refit of the noise model, which includes giants for what they can constrain, i.e. the redder color and the more luminous G bands") | **done, fetched, read** (2026-12-08; all 6 stages, `data/runs/dr4-noise-refit-v1/`). **Go: three of five gates fail, one at the edge; your decision.** (1) MW over M2 in **24 of 25** giant bins (gain up to 2 094; M2 wins by 75 at G 9.5–10.8, BP − RP 3.2–6, where MW is still calibrated). (2) Held-out at 1.8 h: giants Var z 0.97–1.06 in all 25; quiet Var u 0.92–0.98 faint, **0.88–0.93 bright** (noise over-predicted, safe side). (3) σ quartiles: giants 0.90–1.16, 2 bins out by ≤ 0.01 (lowest quartile, red), lowest quartile > 1 in most bins. (4) **Injections fail**: MW low by −3.2 / −3.9 / +0.9 % in variance at σ’s 10th/50th/90th percentile (M2 −3.0 / −1.8 / −0.5), pulls −1.1 / −3.0 / +1.4, widths 1.5–1.8 (bootstrap errors ~1.6× too small). (5) **Colour fails**: κ at G 12.5–13.5 = 0.79 / 0.96 / 1.10 ± 0.01 ppt blue → red; ν at bright G 5.9 / 5.3 / 4.4; τ_o agrees. Quiet parts: s 1.9–4.8, j 0.13–0.46 ppt, τ_o 0.20–0.47 ppt, κ 0.52–1.01 ppt, ℓ 23–164 d (unbounded at G 9.5–10.8, 11.6–12), ν 4.0–6.6; **G 11–11.25 not determined** (κ 2.2 ppt, ℓ at its 10⁴ d bound, τ_o 0: the day-scale excess). **The daily drift changed nothing** against the 30-day prototype (κ ≤ 0.02 ppt, τ_o ≤ 0.04): the slow term is per star, not common mode. Held-out Var u, ours 0.85–1.27 over all lags; white only 1.15–1.74 at years. One slow term kept (a second improves 4 bins, the optimiser fails in 3). Figures nrf01–06, numbers `nrf`, DR4 book "The noise model refitted in full" (study 124 `noise-refit-figures`). **Decisions waiting**: accept the refit; the colour term’s form (a slope in BP − RP, or the reddest quiet bin for all giants); whether to correct MW by the injections; the G ≈ 11 day-scale term (T1.30 (i)). Then the model into the per-star likelihood. Was **submitted** (Alexandre, 2026-12-08 15:51, on ac01ab7, planned again at 15:51 so that it reads v2's instrument; jobs 7642812–7642817, receipt ed449d4c). Was **planned** (2026-12-08; §D-plan-1208). **Submit after `dr4-quiet-refit-v2` has finished** (every fit reads its `unflagged/instrument.npz`: the drift in 1-day bins and the sky term, without the windows and the flagged stars; was v1's until v1's read, 2026-12-08). Each part from the stars that measure it: **giants** (`giants`, 25 G × colour bins, G 8–13, BP − RP 1–6: the white part, M2 and MW, held-out by σ quartile, the 6 h pairs' field ratio, bootstrapped; `giants-inject`, 2 replicas a bin) where the quiet stars do not reach (97 % bluer than 1.6, none brighter than G 9.4); **quiet stars** (`quiet`, 8 G bins: white, fields' offset, slow term, ν; windows out); **the colour check** (`quiet-blue/-mid/-red`, BP − RP < 1.0, 1.0–1.3, 1.3–1.8 on G 9.5–11.6, 11.6–12.5, 12.5–13.5; `quiet-noise-parts --min-colour`, new; 821 unflagged red stars at the bright end): whether the slow term carried to the giants depends on colour. The slow term past BP − RP 1.8 and below G 9.5 stays an extrapolation. 6 genx jobs, 92 tasks of 1 core: giants 75 × (8 GB, 3 h; the prototype's 41–65 min), quiet 17 × (4 GB, 2 h; quiet-v1's 5–33 min). Worst 259 CPU-h, expected ~85; 50 at once, ~3 h. Ceph ~170 small files (~50 MB). Fetch `giants/`, `giants-inject/`, `quiet*/` by rsync. Go: MW over M2 in every bin, held-out Var u at 1.8 h within 1 ± 0.1 (σ quartiles ± 0.15), injections within their bootstrap; the colour bins' κ, τ_o, ν within two bootstrap errors of one another (else a colour term) |
| inside a transit: per-CCD photometry | `ccd-pilot-local` (study 124 `ccd-pilot-fetch`, `ccd-pilot-figures`; laptop, ESA DataLink; Alexandre 2026-12-09: "could we actually fetch the raw level CCD fluxes") | **pilot done, read** (2026-12-09). **Rusty's mirror has no per-CCD table** (`Photometry/` holds `EpochPhotometry`, `SyntheticPhotometryGspc` only; Alexandre's `ls`); ESA serves `EPOCH_PHOTOMETRY_CCD` by DataLink (anonymous, 50 sources a call, ~130 s a call of 12 stars; the archive resets a connection now and then: retry). 12 quiet stars (6 at G 11.1–11.5 chosen as the most extreme of 3 000, 3 + 3 random at 10–10.5 and 12.5–13), 1 068 transits. **The epoch's G is the inverse-variance weighted mean of the AF fluxes** (100 %, to 10⁻⁶) and **its error is the nine CCDs' scatter/√n** (median ratio 1.03): a large-error epoch is a transit whose CCDs disagree (rms 13 ppt against 1.7 normal; each CCD's error ~1 ppt). At the peak large-error transits are **faint, −13 ppt on average** (normal +0.2), in runs. Flags (any AF CCD, large/normal): samples cut for saturation (`ccd_proc_flags` bit 8) 64/38 % at the peak, 97/38 % at G 10–10.5; more than one gate 17/8 %; outlier CCD (`phot_ccd_proc_flags` bit 7) 37/2 %; none separates cleanly. Two of the six peak stars have double images in 19–23 % of transits (likely pairs). DR4 book "Inside a transit", figures pcd01–04, numbers `pcd`. **Next**: a random sample at G 10.5–12 and of giants (a few thousand stars, <100 calls); the transit table's flags over all quiet stars on the cluster (raw batches keep `phot_ccd_proc_flags`). |
| DR4's per-transit flags against the large-error epochs | `dr4-transit-flags-v0` (study 124, `STUDY124_RUN=transit-flags`; `tasks.transit_flags`; Alexandre 2026-12-09: "build both to be run on the cluster") | **done, read** (submitted 2026-12-08 on ff6f13f, jobs 7646224–7646227, 34 tasks in minutes; merges rsynced to `data/runs/dr4-transit-flags-v0/{quiet,giants}-merge`). 307 925 quiet stars (24.5 M transits) and 2 725 414 pre-cut giants (227 M); large (r > 2 median) 7.9 % and 8.7 %. **The large share peaks at G 11–11.5** (quiet 22.6 %, giants 20.2 %; 10–12 % at G 9–11, 5–7 % past 12), the same in both: an instrument effect, not the stars. **Large transits do not lose light on average** (quiet mean δ +0.2 ppt at the peak, within ±1 ppt at G 9–13): the pilot's −13 ppt was its six most extreme stars. **Runs are weak**: P(large | previous large within 5 d) 0.35 against 0.27 at the peak. **No flag marks them**: the best, an AF CCD rejected as an outlier (`phot_ccd_proc_flags` bit 7), is on in 21–29 % of large transits at G 9–12 (45–65 % past 12) against ≤1 % of normal ones, lowest at the peak; bit 6 (excluded from the mean) 65/44 % at the peak; the acquisition flags' window-class bits (4–6) and `transit_proc_flags` bit 13 switch at G 12–13, where large transits favour the fainter window class (25/8 %); fewer than 8 AF CCDs 4/1 % (8 of 9 is common: ~20 % of all transits). Giants' large transits are brighter (+3 to +8 ppt against +0.3 to +1), their own signal. So cutting on flags cannot remove the excess (bit 7 would take the peak's large share from 22.6 to ~19 %). Over every star's raw batch (quiet `dr4-mirror-quiet-v0/extract/quiet`, 309 820 stars; giants `dr4-mirror-v0/extract/list` restricted to the pre-cut `dr4-mirror-late-v0/ap-merge/precut.npz`), by G in 0.1 mag, large-error (σ/F over 2 × the star's median) against normal transits: each flag bit's share (`phot_ccd_proc_flags` bits 0–8 on any AF CCD and on the SM, `transit_acq_flags` and `transit_proc_flags` bits 0–15), the mean flux deviation with it on, `g_n_obs`, and P(large \| previous transit within 5 d large or normal). 4 genx jobs, 34 tasks of 1 core: 2 × 16 tasks of 16 batches (4 GB, 30 min), 2 merges (2 GB, 15 min); worst 16.5 CPU-h, expected minutes (a list-sized batch of 10⁶ transits in 0.6 s on the laptop, ~1 GB). Writes 34 small npz + summaries, ~1 MB each. Fetch `quiet-merge/` and `giants-merge/` by rsync. **Read**: does any flag mark the large-error transits at G 10.8–11.6 (pilot: outlier CCD 37 % against 2 %, saturation correction rare); their mean deviation (pilot: −13 ppt); the runs. |
| where the slow term comes from | laptop (study 124 `slow-term-tests`; the campaign's quiet epochs; DR4 book "Where the slow term comes from"; Alexandre 2026-12-09: "run the tests") | **test 3 done** (2026-12-09): from the pairs directly (weighted excess beyond the errors by lag, 5 000 unflagged stars per bin), κ is flat at ~0.53 ppt for G 11.5–12.75 and **steps to 0.87 ppt at G 12.75–13.1**, at the 2D/1D window boundary: the faint-end slow term is the instrument's. The excess is not one exponential: below 13 it creeps up in every decade of lag with no plateau; above, a weeks-long term (jump at 10–100 d) is added. Hence ℓ's wandering with G. **Tests 1 and 2 done** (2026-12-09, after rsyncing `dr4-mirror-quiet-v0/merge/quiet_sources.npz`; `slow-term-tests` ~3 min): (1) matched scan angles lower the long-lag excess by 0.03–0.27 ppt², a tenth to a fifth of the slow term; (2) **subgiants' κ is flat in colour** (0.52–0.58 ppt below G 12.75, 0.78–0.88 above), **dwarfs' grows with colour** (0.45→1.04, 0.84→1.24): the colour term is dwarf activity, the instrument's level is the subgiants'. Memory (half-rise lag, one exponential fits nowhere): subgiants below 13 hundreds of days, every star above 13 three to four weeks, dwarfs weeks to months; the mix is why ℓ wandered. Noise model: bins must not straddle G = 13; two slow terms or a fixed ℓ per G class. |
| the slow term in the giants | `dr4-slow-excess-v0` (study 124, `STUDY124_RUN=slow-excess`; `tasks.slow_excess`, `observations.slow_excess`; Alexandre 2026-12-09: "Can we measure the slow term from the giants" / "Yes, build it") | **done, read (preliminary)** 2026-12-09: 2,721,328 giants, 8.7 × 10⁹ pairs; figures sxg01–04, numbers `sxg`, DR4 book `sec:drb_slow_giants`. Instrument's slow term below 120 L☉ at BP − RP 0.8–1.6 (κ ≈ 0.48 ppt, as the quiet stars); stars' own slow signal above 120 L☉; an extra slow term grows with colour beyond 1.6. The slow part from 3–10 d on is **a weeks term at every G** (κ_W 0.35–0.41 ppt, ℓ_W 25–28 d below 12.75; 0.92 ppt, 13 d at 12.9–13) **plus a drift that never levels off** (0.18–0.24 ppt² per 1000 d): figure sxg05; the refit v3 design revised to these two terms. **Bug**: the jackknife subsets were `source_id % 16`, all 0 for Gaia ids, so the run's errors are void (means valid); fixed with a hash (`tasks.slow_excess.subsets`); rerun as `dr4-slow-excess-v1` for errors. The excess beyond the errors by lag over every pre-cut star of the list's 256 raw batches, by G (14 bins, none straddling 13) × BP − RP (9) × FLAME luminosity (8 + no FLAME), with the scan-angle difference (ψ from `dr4-mirror-late-v0/scan-law`). 2 genx jobs: `giants` 32 tasks of 8 batches (1 CPU, 4 GB, 45 min) and `giants-merge` (4 GB, 15 min); worst 24.25 CPU-hours, expected minutes (laptop: a list-sized batch in 12 s, 1.6 GB). On ceph ~0.45 GB in 36 files. Fetch `giants-merge/` (~30 MB). **Reading**: by luminosity, where the stars' own signal takes over (excess at 1–10 d above the white level); below it κ by G and colour against the evolved quiet stars'; the step at 13; the scan-angle part. Then the refit v3 (`design/giants_noise_v2.md`, "The refit v3"). |
| the noise refit v3 | `dr4-noise-refit-v2` (study 124, `STUDY124_RUN=noise-refit-v3`; `tasks.noise_v3`, `star_inference.noise_parts` v3; Alexandre 2026-12-09: "let's plan the noise refit again" / "Yes, build it") | **done, read** (2026-12-09, fetched quiet, colour, inject, giants; bins 8–9's bootstraps at 7 and 5 of 8 draws; DR4 book `sec:drb_refit_v3`, figures nrv01–02, numbers `nrv`, `study 124 noise-refit-v3-figures`): held-out var u 0.92–1.04 at every lag in 5 of 10 bins (G 9.5–10.8, 12.0–12.9, 13.0–13.5); fails at G 10.8–12.0, 0.3–3 d (1.11–1.31; v1 the same; κ_r's ℓ_r at its 30 d bound everywhere), at the step 12.9–13.0 (0.84–0.92, 5 h–10 d), and 0.90–0.94 at 5–7 h (the 6 h same-field pairs charged ½ of the field offset: the known-field refit, row below). κ_W 0.40–0.48 ppt at 11.6–12.9, 0.82–0.91 above, flat in colour, as the giants'; drift 0.49–0.78 ppt² per 1000 d (2–3× the giants'), up with colour. Injections: median within 2 %, worst 13 % (a 30 %). Giants' likelihood: 13 of 16 cells at s's bound (rejected, as decided). Was **submitted** 2026-12-09 on b86a367 (jobs 7648508–7648514); **partial read** the same day: evolved quiet stars κ_W 0.41–0.46 ppt at G < 12.9 in every colour, 0.87–0.88 above, ℓ_W 18–22 d; D 0.53–0.65 ppt² per 1000 d at BP − RP < 1.3, 1.3–1.7 at 1.3–1.8; held-out var u 0.88–1.06 at every lag but G 10.8–11.25 (1.11–1.27 at 0.3–3 d); injections recovered within a few %. **The `giants` stage is not usable** (s at its bound, ν ≈ 2.5: a giant's own variance, design "The giants' likelihood fit fails"): the giants' terms come from `dr4-slow-excess-v1`'s curves instead. A weeks term and a drift in place of v1's exponential, a white excess of the large-error epochs and their shared part (κ_r), from **evolved** quiet stars (M_G a magnitude above a rough main sequence, ϖ/σ_ϖ > 5: 123 386) in 10 G bins, a colour check (3 × 2 bins), 20 injections, and from **giants below 120 L☉** (pairs ≥ 3 d, the drift removed) in 16 cells (8 G; 4 colours × 2 latitudes). 7 genx jobs, 84 tasks of 1 core: worst 108 CPU-hours, expected ~25, ~1 h wall. On ceph ~1 GB (32 pair files) + ~80 JSON. Fetch every stage but `giant-pairs`. Laptop, before the run: G 13.25–13.5 evolved stars κ_W 0.82 ppt, ℓ_W 20 d, drift 1.0 ppt² per 1000 d, held-out var u 0.95–1.04 (v1: 1.08 at 300–3000 d); **G 11.25–11.6 not calibrated by any form of the G ≈ 11 term tried** (var u 1.18–1.31 at 0.3–3 d): likely a subset of stars. **Read**: as the study's docstring. |
| the quiet refit on known fields | `dr4-noise-refit-fov-v0` (study 124, `STUDY124_RUN=noise-refit-fov`; `tasks.noise_v3`, `noise_parts.epoch_fields`, `field_offset_years`; Alexandre 2026-12-09: "with the scanning law we know exactly which camera looked at the star", then "Yes, build it"; design `giants_noise_v2.md`, "The known field of view") | **submitted** (Alexandre, 2026-12-09 ~12:00, on 4a5fec5 installed, planned there at 11:57: bundle `gs-dr4-noise-refit-fov-v0_20261209115725`; 8 jobs, 52 tasks). Fetch `quiet`, `quiet-blue`, `quiet-mid`, `quiet-red`, `quiet-inject`, `quiet-cut`, `quiet-excess` (not `quiet-epochs`, 2.4 GB). Was **planned** 2026-12-09 (offline; needs the commit pushed first: the quiet task reads `fov` only from it). The quiet epochs had dropped each transit's field, so half the refit's pairs sat at p_× = ½ (the timing guess, right wherever it guessed). `quiet-epochs` rebuilt from `dr4-campaign-v0/clean-quiet` (256 files) with `fov`, then `dr4-noise-refit-v2`'s quiet stages on it (10 G bins, colour check 3 × 2, 20 injections); no giant stages. Each bin also reports the year-by-year field offsets. 6 genx jobs, 37 tasks of 1 core: quiet-epochs 16 GB 30 min, quiet 4 GB 2 h, injections 4 GB 1 h; worst 52.5 CPU-hours, expected ~12, ~1 h wall after quiet-epochs. On ceph one ~2.4 GB epochs file and ~60 JSON. Fetch `quiet*/` (JSON only), not `quiet-epochs/`. Laptop (G 12.5–12.9, 50 of 256 files): no pair at ½; the offsets' covariance across years 0.02–0.05 ppt² against 2τ_o² ≈ 0.11: only ~40 % of the offset lasts a year. **Read**: pairs at ½ (0); τ_o and the other parts against `dr4-noise-refit-v2`; the covariance across years by separation against 2τ_o². **Added 2026-12-09** (Alexandre: "Add the large-error cut stages"): `quiet-cut`, G 10.8–12.5 (`CUT_G`: the G ≈ 11 feature's four bins and 12–12.5 as the control) with each star's transits of σ > 2 × its median dropped (`drop_large`; 14–22 % of the epochs at G 10.8–12, ~1 % of the inverse-variance weight; locally at G 11.25–11.6 it removes 21 % of the pairs). Read: held-out var u at 0.3–3 d in G 10.8–12.0 back within 0.9–1.1 or not; the control unchanged. **Added 2026-12-09** (Alexandre: "we have tests for the drift?" / "Yes, add it"): `quiet-excess`, the 10 G bins' same quiet stars through the giants' excess estimator (`noise-v3-quiet-excess`; raw and drift-removed; three colours; 30 min each). **On the laptop it already answers the question at G 12.0–12.5**: on the quiet stars the giants' estimator gives the giants' drift, 0.21 ppt² per 1000 d (likelihood 0.52), κ_W 0.28 (likelihood 0.41); the estimator's epoch cut (σ ≤ 1.5 × median) and clip (16 to 200) change nothing. So the stars agree and the two estimators differ: the Student-t's scale against a clipped, weighted variance; which one the star likelihood needs is the next question. Now 8 jobs, 52 tasks, worst 67.5 CPU-hours (planned offline). **Fetched and read 2026-12-09** (quiet, quiet-cut, quiet-excess, quiet-inject complete; the colour checks partial). (1) Fields: every epoch has its field, no pair at ½; τ_o, κ_W, the drift and s move by a few per cent from `dr4-noise-refit-v2`, and held-out var u at 4.8–7.2 h stays 0.92–0.99: the ½ guess was not what set it below 1. Across years the offsets' covariance is 0.04–0.05 ppt² against 2τ_o² ≈ 0.12 (G 12.5–12.9): about a third of the offset lasts a year. (2) Cut: dropping σ > 2 × median brings held-out var u at 0.3–3 d in G 10.8–12.0 from 1.11–1.31 to 1.04–1.16 and ℓ_r off its bound (2–4 d); G 11.25–11.6 at 1–3 d still 1.16; the control 12.0–12.5 unchanged. The large-error transits carry a part of the G ≈ 11 feature, not all of it. (3) Excess against likelihood, all 10 bins: the excess estimator's drift 0.20–0.31 ppt² per 1000 d (0.48 at the step bin) against the likelihood's 0.47–1.08, 2–3.5× lower everywhere; removing the common drift changes nothing. (4) Injections (Gaussian, drift 0.20, κ_W 0.40): the likelihood recovers the drift within 7 % and every other part within 6 % in all 10 bins. So the likelihood is right on data drawn from its own model, and the real noise is not such data: non-stationarity (the periods run, `dr4-noise-refit-periods-v0`) is the first suspect, the Student-t's tails the second. **Book**: DR4 book, "The refit on known fields, and the variance's new form" (figures nfv01–02, numbers `nfv`, `noise-refit-fov-figures`): of 2τ_o² only 16–35 % lasts the mission (year covariance), the rest is renewed within a year, and at G 12.9–13.0 56 % is an offset common to every star (μ = 0.66 ppt between the telescopes); the proposed form moves μ to the mean and splits τ_o into lasting τ_p and renewed τ_y (same-field pairs then carry 2τ_y²(1 − ρ_y)). Colour stages (fetched later, in the book's "By colour"): τ_o 5–10 % lower with known fields, everything else within 5 %; drift still grows with colour; the common offset past G 12.9 falls blue → red (0.44 unsound, 0.26, 0.16 ppt); the lasting share grows toward the red (29, 36, 45 % at G 11.6–12.9). |
| the quiet refit by mission period | `dr4-noise-refit-periods-v0` (study 124, `STUDY124_RUN=noise-refit-periods`; `tasks.noise_v3` with `t_range`, `settle`, `min_epochs`; Alexandre 2026-12-09: "Yes, plan it" for a refit split at the decontaminations; note `notes/dr4_book/instrument_events.pdf`) | **submitted** (Alexandre, 2026-12-09 12:48, on 42fd696 installed; bundle `gs-dr4-noise-refit-periods-v0_20261209124819`; 7 jobs, 70 tasks). Reads the fov run's epochs file (its `quiet-epochs` finished first). Periods p1 (to the 2015-06-03 decontamination, day 1979), p2 (to 2016-08-22, day 2425), p3 (after), each dropping 3 settling days after a decontamination and stars with fewer than 8 epochs in the period. Stages `quiet-p1/p2/p3` (the 10 G bins, 2 h each), `excess-p1/p2/p3` (the excess estimator, 30 min each), `inject-p1` (10 injections, 1 h). 7 genx jobs, 70 tasks of 1 core, 4 GB; worst 85 CPU-hours, expected ~15; all 70 run at once, ~1 h wall. On ceph ~80 JSON, a few MB. Fetch all seven stages. Laptop timing (G 12.5–12.9): p1 49 s, 2727 stars, 0.21 M pairs; p3 167 s, 4000 stars, 0.82 M pairs. Already there: within p1 the fitted drift is 13 ppt² per 1000 d (noise falling through the year), within p3 0.70, about the full mission's: **the drift does not go away in the quiet years**; κ_W 0.33 → 0.42, s 2.8 → 1.5. **Read**: per period, the parts against `dr4-noise-refit-v2`; the drift in p3 against the full mission; the excess estimator against the likelihood in each period; held-out var u per period. **Fetched and read 2026-12-09, complete** (all seven stages, every bin; first a partial fetch, then the rest). The excess curves' empty long-lag bins read 0 (p1 has none past 300 d, p2 none past 1000 d): fit only bins with ≥ 1000 pairs (`slow_two_terms(..., pairs)` does, 2026-12-09). (1) The noise falls with time: the excess at 3–10 d is 0.6–2.1 ppt² in p1, 0.5–2.2 in p2, 0.3–1.4 in p3 (about half). (2) Within p3 (2016-08-22 on, the quiet years, ~1250 d), all 10 bins: the excess drift is 0.11–0.21 ppt² per 1000 d against 0.20–0.48 over the mission, the likelihood's 0.39–0.87 against 0.47–1.08: both fall, the ratio is 2.6–4.1 (mission 2.1–3.4). p2 (~450 d, 5 lag bins in the excess fit) gives 0.17–1.82 against 0.18–0.87, the excess at its bound 0 in G 13.0–13.5: too short to say more. **A noise changing over the mission is real but does not reconcile the two estimators.** Next suspect: the Student-t's tails against the clipped mean, or the renewed field offsets (DR4 book, the variance's new form). (3) Within p1 (~310 d) the likelihood's drift is 5–13 with ℓ_W at its 3 d bound: the p1 injections (drift 0.20) come back at 0–3.5× it, so the drift is not identifiable within one year, but 5–13 is far beyond that spread: the noise grows through the first year. (4) Held-out var u per period stays as over the mission (the G ≈ 11 feature at 1–3 d, G 11.0–11.6, Gaussianised as in the book: 1.19–1.37 in p1, 1.38–1.48 in p2, 1.24–1.35 in p3, so it is not an early-mission effect). (5) Levels: at G < 12, s differs between periods by at most 15 % of its mission value, τ_o by up to 32 %; fainter, s falls from p1 to p3 (G 12.5–12.9: 2.81, 2.39, 1.46) and τ_o by 10–40 %; in p1 and p2 κ_W and ℓ_W are poorly set (ℓ_W at the 3 d bound in most bins, κ_W 0 at G 11.2–11.6 in p2). **Book**: DR4 book, "The refit by mission period" (figures npd01–02, numbers `npd`, `noise-refit-periods-figures`); `slow_two_terms` now takes the lag bins' pair counts and leaves out bins under 1000 pairs (`SLOW_MIN_PAIRS`). That decision (keep the stationary model) was **revised the same day** (Alexandre: "I feel like we read too fast that the drift origin is not in those epochs before the decontamination events"): at matched lags the excess is carried by the early epochs (`observations.epoch_excess`, study 124 `early-epochs-figures`, eep01–03, numbers `eep`, 20 000 campaign quiet stars cached at `data/runs/early-epochs-local/sample.npz`; **Book**: "The early epochs carry an excess", corrected the same day: the late flatness below is the excess estimator's low reading, withdrawn). Epoch excess about the 2016–2020 level 3.9–5.9 ppt² before 2014-09 against 0.9–1.7 after 2016-08 (flat), rising before each decontamination; pairs at 300–1000 d with an epoch before 2014-09 4.35–6.79 against 1.34–2.23; from 2015-06 on the excess is flat past 1000 d (+0.02 to +0.09), while with every epoch it climbs 0.79–1.16 from 300–1000 to 1500–2100 d, where 86–88 % of pairs have an epoch before 2015-06. Next: give the epochs before 2015-06 their own level (or drop them from the noise fit) and replace the drift by a long-memory term; the estimators' disagreement within p3 is a separate open question. |
| the quiet refit v4 | `dr4-noise-refit-v4-v0` (study 124, `STUDY124_RUN=noise-refit-v4`; `tasks.noise_v3` `--model v4`, `noise_parts.fit_v4`; Alexandre 2026-12-09: "let's go to the plan", plan approved) | **done, read 2026-12-09: fails its go/no-go** (fetched complete: quiet-v4 and the cut 10 of 10, inject-v4 9 of 10 (G 13.25–13.5 missing), excess-cut 10; G 11.25–12.0 quiet-v4 has no bootstrap, 0 draws after a ~2 300 s fit). (1) Held-out var u by lag, v4 = v3 to 0.01–0.04 in every lag bin: past 100 d 0.95–1.04 in all bins (passes), but 1.10–1.30 at 0.3–3 d in G 10.8–12.0 (the saturation feature, v4r does not fix it) and 0.84–0.86 at 0.15–3 d in G 12.9–13.0. Early pairs: v4 lowers them from v3's 0.83–1.35 to 0.75–1.27, but at G ≥ 11.6 with the wrong shape: 0.75–0.85 at 0.2–1 d and 1.10–1.19 at 30–300 d, so the early excess is **not white per epoch**: it grows with the lag, a correlated term within the early years. (2) κ_L all-epochs vs cut within 2σ in 6 of 8 bins with errors; 4.7σ at G 10.8–11.0 (1.25 vs 0.62 ppt), 4.4σ at 13.25–13.5 (1.65 vs 1.36): with every epoch the long term takes some of the early excess. (3) E₁ > E₂ > 0 in 7 of 10 bins (E₁ = 0 at G 11.25–11.6, E₁ < E₂ at 12.9–13.25); E₁ 0.3–1.2 ppt, E₁² ≤ 1.4 ppt², far below eep01's 3.9–5.9 ppt². (4) Injections recover every term within ~10 % (ℓ_L 0.75 at G 10.8–11.0); some bootstrap errors are degenerate (σ tiny), so read ratios. (5) ℓ_L ≥ 4 000 d in 8 of 10 bins with every epoch and 7 of 10 on the cut; v4 against v3 in −ln L: 104–3 399 with every epoch, ≈ 0 on the cut (but G 10.8–11.6: 20–428): **after 2015-06 the long term is the drift**; v4's gain is the early epochs. Decision pending (Alexandre): v4 does not go downstream. Options: keep the drift and model the early epochs as a correlated term of their own, or leave the epochs before 2015-06 out of the noise model. Earlier, **partial read** (2026-12-09: first submit 16:04 ran 42fd696, the 30 v4 tasks failed on `--model`, excess-cut done; resubmitted as -r1 on a8f9772). **Partial read** (quiet-v4 2 of 10 bins, cut 10, injections 3, excess 10): early pairs' held-out var u 0.86–1.15 with v4 against v3's 0.96–1.24 (fixed); E₁ 0.53–0.67, E₂ 0.41 ppt (E₁ > E₂ > 0, but E₁² ≈ 0.3–0.45 ppt², far below eep01's excess); κ_L, ℓ_L all-epochs vs cut agree at G 9.5–10.8 (ℓ_L 828 vs 614 ± 220 d), not at 10.8–11.0 (ℓ_L at the 5000 d bound vs 763 ± 240; κ_L 1.25 vs 0.62 ppt); **on the cut epochs ℓ_L sits at the bound in 7 of 10 bins (G ≥ 11 but 11.6–12) and v4's −ln L equals v3's: after 2015-06 the likelihood still sees a drift**; excess-cut rises too from 300–1000 to 1000–3000 d (+0.10–0.32 ppt²) but at 1/2–1/3 of the likelihood's rise: the estimators' disagreement survives the cut. Injections recover every term (ℓ_L 0.75 ± 0.10 in one bin). The last lag bin is 300–3000 d, so "past 1000 d" cannot be read on its own (a gap in the check). The G 10.8–11.25 0.2–3 d bins (1.1–1.2) are the saturation feature, unchanged by v4. **Which estimator is right** (Alexandre: "I tend to prefer the likelihood model", "Yes, run both"; laptop, campaign epochs from 2015-06, 2 000 stars per bin at G 9.5–10.8, 12.0–12.5, 13.25–13.5; kept: `noise_parts.slow_part`/`scaled_slow`/`heldout_score`, `slow_excess.stars_excess`, study 124 `estimator-referee-figures`, erf01–02, numbers `erf`, cached `data/runs/estimator-referee-local/referee.json`): (1) held-out referee: the v4 fit against the same fit with its slow part scaled to the excess estimator's rise (×0.39–0.57): the fit wins on held-out −ln L in every bin (by 224, 1 062, 956) and keeps var u at 300–3000 d at 0.94–1.04, the scaled one 1.07–1.22; (2) injections under the fit (Gaussian): the likelihood reads 96–102 % of the true rise, the excess estimator 78–81 %. **The likelihood is right**; the excess estimator reads low by ~20 % on Gaussian noise and by 2–3× on real noise (heavy tails, ν ≈ 4–6, against its clip and weights). Consequence: the early-epochs reading (eep, model-free) overstated how flat the late curve is; the drift-like term after 2015-06 is real. The drift replaced by a long-memory term 2κ_L²(1 − e^{−τ/ℓ_L}) (ℓ_L 100–5000 d) and white levels E₁ (before 2014-09-23), E₂ (to 2015-06-03) for the early epochs; v3 fitted beside it on the same pairs. On the fov run's quiet epochs, no dependency (its quiet-epochs exists). 4 genx jobs, 40 tasks of 1 core, 4 GB: quiet-v4 10 (1 h), quiet-v4-cut 10 (epochs from 2015-06-03, no E; 1 h), inject-v4 10 (1 h), excess-cut 10 (30 min). Worst 35 core-h, expected ~4 (laptop: heaviest bin ~6 min with 8 draws). **Laptop preview** (campaign epochs, fields guessed; G 13.25–13.5 and 11.0–11.25): ℓ_L at or near its 5000 d bound (4 691, 5 000; the cut 4 008), E₁ 0.63–0.68 ppt, E₂ 0.40–0.56 ppt, Δ(−ln L) against v3 149–655: the likelihood still sees a drift after 2015-06, against the excess estimator's flat curve (eep03); the run decides on the known-field epochs. Ceph ~40 JSON. **Go/no-go fixed before the data** (study docstring): held-out var u within 1 ± 0.1 in every lag bin and within ± 0.15 for early pairs; κ_L, ℓ_L of quiet-v4 and the cut within 2σ; E₁ > E₂ > 0; injections recover. If it passes, v4 replaces the drift downstream (simulation, amortized stream, instrument task): its own plan. (**Book**: "The refit v4", with the partial read's status; "Which estimator of the slow term is right"; "The early epochs carry an excess" corrected: the early excess stands, "flat after 2015-06" and "the drift is the early epochs" withdrawn) |
| the quiet refit v5 | `dr4-noise-refit-v5-v0` (study 124, `STUDY124_RUN=noise-refit-v5`; `tasks.noise_v3` `--model v5`, `noise_parts.fit_v5`; Alexandre 2026-12-09: "Drift + correlated early", after v4 failed) | **done, read 2026-12-09: passes in substance** (**Book**: "The refit v5", rvf01–04 (rvf04 the later pairs: the all-pairs map looks like v3's because v3's larger drift made later pairs too narrow and early ones too wide, averaging near 1), numbers `rvf`, `noise-refit-v5-figures`; then "What the noise fits have taught us"; fetched complete, every bin with its 8 bootstrap draws, injections with 4; the longest task 31 min against 5 h requested: next time 1 h for quiet, 30 min for injections). (1) Early pairs' held-out var u within 1 ± 0.15 in every lag bin from 3 d on, in all 10 bins (v3: up to 1.35 at 30–3 000 d); 6 cells out, all under 3 d and the same with v3: 1.24–1.34 at 1–3 d at G 10.8–11.25 (the saturation feature), 1.16–1.25 at 0.06–0.15 d at G 12.5–13.0, 0.82 at 0.15 d at 11.6. All pairs and late pairs by lag as v3 (the saturation feature at G 10.8–11.6, 0.3–3 d, and the step bin 12.9–13.0 remain, separate questions). (2) v5's drift 0.17–0.42 ppt² per 1000 d against v3 on the cut epochs 0.21–0.42: within 2σ in 7 of 10 bins; at G 11.6–12.9 v5's is 10–15 % lower, 2.7–4.9σ by v5's bootstrap alone (0.01). (3) κ_E1 ≥ κ_E2 > 0 in every bin: κ_E1 1.27–2.13 ppt (κ_E1² 1.6–4.5 ppt²), κ_E2 0.51–1.04; ℓ_E inside its bounds, 4–20 d at G ≥ 12, 65–105 d at G < 11.25, 752 at 11.25–11.6. (4) Injections: every v5 term within 8 % (ℓ_E within 16 %, the drift within 3 %); ℓ_r poorly recovered (0.5–0.95) where κ_r is fitted. (5) v5 beats v3 by 106–4 263 in −ln L and v4 by 44–864 in every bin. Decision pending (Alexandre): adopt v5 downstream (simulation, amortized stream, instrument task: its own plan), or first add a white early level for the short-lag early cells. **Laptop preview** (campaign epochs, fields guessed, in-sample; G 12.0–12.5 and 11.25–11.6, ~450 k pairs): v5 beats v4 by 621 and 215 in −ln L and v3 by 1 807 and 302; κ_E1 1.7 ppt (κ_E1² ≈ 3 ppt², near eep01's excess), κ_E2 0.4–0.7, ℓ_E 7–38 d; the drift 0.18–0.23 against v3's 0.29–0.32 ppt² per 1000 d; early pairs' var u 0.79–1.13 (v4 0.67–1.21). Timing: v5 ≈ v4, v5r 1.7× v4 (laptop 64–109 s; rusty ~12× slower per fit). v3's drift kept, and the epochs before 2015-06-03 given a correlated term a_{p(t)} x(t), x of correlation e^{−|τ|/ℓ_E} (ℓ_E 1–1000 d), a = κ_E1 before 2014-09-23, κ_E2 to 2015-06-03: two early epochs close in time share it, a pair with one early epoch carries a² at any lag (v4's white levels gave too much at hours and too little at 30–300 d). Stages `quiet-v5` (10 G bins, v5, v5r at G 10.8–11.6, v3 beside them; 5 h: v4's G 11.25–12 bins ran out of their hour before a bootstrap draw) and `inject-v5` (10, 3 h); the cut needs no stage (quiet-v4-cut's v3). 2 genx jobs, 20 tasks of 1 core, 4 GB; worst 80 core-h. Ceph ~20 JSON. **Go/no-go fixed before the data** (study docstring): early pairs' held-out var u within 1 ± 0.15 in every lag bin; v5's drift within 2σ of v3's on the cut epochs; κ_E1 ≥ κ_E2 > 0 and ℓ_E inside its bounds; injections within ~10 %. |
| v5 as each star's likelihood | `dr4-noise-v5-calibrate-v0` (study 124, `STUDY124_RUN=noise-v5-calibrate`; task `noise-v5-calibrate`; `star_inference.instrument_kernel`; PLAN T1.31 (0); Alexandre 2026-12-09: "Yes, start (0)") | **done, read 2026-12-09: no-go as built; the cause is clear.** Submitted 22:47 on 5e101bf (job 7653854); every task 1.5–2 min (request 15 min next time). Fetched into `data/runs/dr4-noise-v5-calibrate-v0/calibrate/` (the rsync was run from `~/Projects`, not the repo: run fetches from the repo root). Read offline from each star's q, n and log L at λ = 1 (log L(λ) = log L(1) − (n/2) ln λ − ½ q (n − 1)(1/λ − 1), the nuisance part aside; it reproduces the saved mixture to a median 0.1–0.3). (1) **A convention error, mine:** the pair fit's V is the Student-t's *variance* (`noise_parts._student_nll` takes the scale V(ν − 2)/ν), so the matching per-star scale is λ(ν − 2)/ν with λ ~ Inv-Gamma(ν/2, ν/2); the run used λ alone, too wide by ν/(ν − 2) = 1.3–1.9 (`instrument_kernel.scale_nodes`, to fix). (2) **The typical star is quieter than the pair fit's variance:** median q 0.69–0.97 (λ = 1 predicts 0.99); the stars' own scale distribution, fitted to q, is Inv-Gamma with ν 7–17 and a factor c 0.71–0.99 (q < 20), narrower than the pairs' ν 4.2–8.6 implies even corrected: the pairs' tail is mostly within stars, not between them (as `tail-sources` found). (3) **A tail of 0.1–1.4 % of stars with q > 20 (up to 2.7 × 10⁴), most at G 11–12.9:** variable or bad stars in the quiet sample, which no scale prior takes; they dominate the summed log L (the top 5 % of stars carry 81–100 % of the mixture's gain) and every var z by lag (16–44 at λ = 1; still 1.2–3.3 at λ̂, which stops at the grid's 20). Checks: (i) the mixture beats λ = 1 in every bin, but by those stars; (ii) q's quantiles miss the mixture's by more than 20 % in every bin, as run and corrected; (iii) var z cannot be read (pairs not kept; the tail stars dominate). By the rule fixed before the data: refit the terms by the per-star likelihood, with a per-star scale of its own prior and an outlier class for the q > 20 stars; v1 also keeps a robust var z (stars with q < 20) and widens λ's grid. Was built, planned offline (2026-12-09). v5's terms as one star's covariance (each term a tinygp quasiseparable kernel: the early and large-error terms as `Modulated` exponentials, the drift as an exponential of memory 10⁶ d, the field offset a column of prior 2τ_o²); tests: differencing it gives back `pair_variance` (to 0.2 %), the fast likelihood equals the dense Gaussian. The per-star likelihood is Gaussian with a per-star scale λ ~ Inv-Gamma(ν/2, ν/2) (the pair fit's Student-t as a mixture over stars), averaged over 8 nodes. The run judges each bin's held-out stars (the v5 run's) under that bin's v5, dense numpy (no JAX compilation): log L at λ = 1 and over λ's prior, q = yᵀS⁻¹y/(n − 1), λ̂, pairs' z by lag at λ = 1 and λ̂. 1 genx job, 10 tasks of 1 core, 4 GB, 1 h (laptop 0.02–0.03 s a star); worst 10 core-h. Ceph 10 JSON (~1 MB). Fetch `calibrate/`. **Go/no-go fixed before the data**: the mixture beats λ = 1; q's quantiles within 20 % of the mixture's prediction; var z by lag within 1 ± 0.1 at λ̂ outside the saturation feature. Else refit the terms by the per-star likelihood. Open for the ablation: the per-star likelihood is multiband (G, BP, RP reduced to one GP on the transits, the noise diagonal per row); v5 is G-band correlated noise, which that reduction does not take. |
| v5 fitted by each star's likelihood | `dr4-noise-v5-star-v0` (study 124, `STUDY124_RUN=noise-v5-star`; task `noise-v5-star-fit`; `star_inference.noise_star_fit`; PLAN T1.31 (0) (ii) third version, T1.34 (1); design `noise_pipeline.md`; Alexandre 2026-12-09: "Yes, that order") | **done, read 2026-12-09: no-go, with a clear diagnosis.** Submitted on 2c4220e; tasks 4–12 min (injections 6–10). (1) **Injections pass as a whole**: 135 pulls, mean 0.0, sd 1.02, 5 beyond 2σ (6 expected), none beyond 3 (the bar "every term within 2σ in every bin" was too strict for 135 tests). (4) **Held-out log L beats the pair θ in every bin**, by 225–15 336; the pair θ as a per-star likelihood is far off (held-out KS 0.20–0.31). (2) **PIT**: uniform in bins 0, 7, 8, 9 (KS 0.017–0.027), not in 1–6 (0.036–0.124; deciles humped: the stars' noise levels are not one inverse gamma). (3) **var z at λ̄**: fails in most bins: 0.63–0.94 at 0.15–10 d in bins 5–9 (the model too wide at short lags for the core stars), 1.12–1.39 at 0.2–10 d in bins 1–3 (the saturation feature, beyond its excluded zone), marginal in 0 and 4. **The diagnosis**: where the outlier class turns into a second population (bins 0, 6–9: w 12–22 %, c_o ≈ 2, ν 22–41) the PIT passes but short-lag z is too narrow; where it stays small (bins 1–5: w 0.2–1.4 %, c_o 92–3600, true outliers) the PIT fails. So the stars differ in their **white noise**, not by one overall scale: one S × λ cannot fit both. The second population is not told apart by colour, RUWE or epochs; it is 0.0–0.27 mag more luminous (M_G) and grows toward G 13 (bins 6–7: 9–10 % → 18–22 % across the bin). **Terms**: the drift is 0.16–0.27 ppt² per 1000 d at every G (pairs 0.17–0.42); s lower and j higher than the pairs'; ν 9–41 (pairs 4–9); ℓ_E at its 1 d bound in 4 bins. Next: v1 with a per-star white level (S_k = ω_k W_k + C_corr, ω_k log-normal by quadrature, λ_k on top). Was built, planned offline (2026-12-09). Per G bin, the calibration's stars and halves: each star a multivariate Student-t (Gaussian of covariance λ S(θ), the mean integrated out with a flat prior, λ from c Inv-Gamma(ν/2, ν/2), c = (ν − 2)/ν, or an outlier class of share w), θ, ν, w, c_o fitted on half 0 from the pair fit, sandwich errors; half 1 judged (PIT, held-out log L beside the pair θ, var z by lag over core stars); injections under the pair θ (ν 10, w 1 %). Built-in lesson: a wide mean prior scaled by λ biases every λ low (ν → 2, amplitudes × 2.2 on simulated stars): the mean must be integrated flat. Laptop: 4 000 simulated stars fit in 87 s, judged in 2 s, peak 2.7 GB; recovers ν, w and every term within ~2σ, PIT uniform, var z 0.94–1.0 (λ̄ from the star's own epochs reads ~0.97). 2 genx jobs (`star-fit`, `star-inject`), 10 tasks each, 1 core, 6 GB, 45 min; worst 15 core-h, expected ~3; ~15 min wall. Ceph 20 JSON (~10 MB). Fetch `star-fit/` and `star-inject/`. **Go/no-go fixed before the data** (study docstring): injections within 2 sandwich errors (3 for the ℓ's); held-out PIT uniform (KS below its 5 % bar or 0.03; deciles within 1.3× the mean); var z at λ̄ within 1 ± 0.1 outside the saturation feature; held-out log L beats the pair θ. Go → T1.34 (2), and this θ, ν, w are the ablation's v5. |
| v5 per star, v1: each star its own white level | `dr4-noise-v5-star-v1` (study 124, `STUDY124_RUN=noise-v5-star-v1`; task `noise-v5-star-fit --white-spread --start-run dr4-noise-v5-star-v0/star-fit`; `star_inference.noise_star_fit`; PLAN T1.34 (1); Alexandre 2026-12-09: "Yes, build v1") | **done, read 2026-12-10: no-go** (`noise-v5-star-v1-figures`, vso01–04, `vso`). (1) injections pass: 144 pulls, mean −0.05, sd 0.98, 6 beyond 2σ (7 expected), none beyond 3. (2) PIT fails everywhere (KS 0.063–0.362) and is humped in the middle where τ_W is large (bins 0, 4–9: τ_W 0.40–1.25): the model's log densities spread wider than the stars'; where τ_W is small (bins 1–3) v1 is v0. (3) var z fails in 9 bins. (4) log L beats v0 in 9 of 10 bins (+0.04 to +0.53 per star; bin 2 −0.001). The outlier class does not shrink: w up to 50 % (bin 5, c_o 2.4), ν 5–110. **The finding**: v0's second group is the white level: its stars' median ω̄ is 1.49 against 0.94, half of them above 1.5 against 3 % of the rest. So the stars' white levels are two groups, not a log-normal spread; the log-normal stretches τ_W to ~1 and still leans on the outlier class. ω̄ against M_G: Spearman −0.10 (the most luminous fifth slightly noisier); against the scan's concentration: none (−0.01). The G thresholds cannot be read from this run: all three (10.8, 12.5, 13) are bin edges and ω̄ is relative to each bin's fit (the read reports no step there). Laptop check: 8 Gauss–Hermite nodes bias τ_W low at large τ_W (1.0 → 0.86 at 150 epochs; PIT still passes), a secondary issue. **Follow-up reads, 2026-12-10** (book sec:drb_v1_star): astrometry (`noise-v1-astrometry`, `vsa`): every soft companion sign (RUWE > 1.2, excess noise, IPD harmonic, odd window, multi-peak) is 2–6× commoner in the group, but 78 % of it shows none and ln ω̄ hardly tracks them (ρ ≤ 0.08); DR4 NSS/RV binaries were already excluded. Scan angle (`noise-v1-scan-figures`, vsp01–02, `vsp`; needs `dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz`, 2.95 GB, fetched): pairs > 60 d apart at |Δψ| < 10° correlate +0.086 in the group against +0.020 in the rest, gone by 30°; the same at lags 60–400 d and 400–5000 d, equal median lags at every |Δψ|, no ecliptic-latitude dependence; 15.5 % of the group ψ-dependent at p < 0.01 against 6.6 % of the rest. Wild epochs (> 5 robust σ) equally common (59 vs 60 %). A visit's two fields share ψ; beyond the model the group's 1.8 h correlation exceeds the rest's by 0.11 and 4.2 h by 0.05 (ψ part ≈ 0.06): a hint of an hour-scale signal. Reading: part of the group is companions at the window's edge, but the variance that follows ψ is 0–4 % of the group's extra variance by bin (vsp03; the typical group star has 1.8–4.6× the rest's white variance, through λ̄ as well as ω̄): almost none of it. Next (proposed): two white levels as classes (ω ∈ {1, ω₂}, share w₂) with λ on top, and bins straddling G = 10.8 and 13. Was **submitted 2026-12-09 on 951a214 (resubmit `-r1`, jobs 7654228/7654229; the first submission, 7654166/7, failed at once with exit 2: its pull raced the push and ran 5f6163a, without `--white-spread`. Check `code:` in the submit line before reading results).** Needs v0's `star-fit/` on ceph (it is: v0 wrote it there). The v0 fit with the white terms scaled per star: S_k = C_corr + ω_k W_k, ln ω_k ~ N(−τ_W²/2, τ_W²) integrated over 8 Gauss–Hermite nodes, λ_k and the outlier class on top; started at v0's fit of each bin, whose θ is also the injections' truth (ν 10, w 1 %, c_o 300, τ_W 0.3). Held out: the PIT of each star's log density (Monte Carlo, 400 draws a star; equals the F-distribution PIT with one node), log L beside v0's fit (`held_out_start`) and the pair θ, var z by lag at λ̄_k and ω̄_k. Writes each star's ω̄_k (held-out `star_omega` with `source_id`; fitted half `fit_star_omega` with `fit_source_id`). Laptop: a pass costs 6.5× v0's (2.3 s against 0.35 s at 1 000 stars of 40–160 epochs); the MC PIT one pass's cost; peak 2.0 GB. On 300 simulated stars with τ_W 0.4 and ν 12: τ_W 0.42 ± 0.04, ν 11.0 ± 1.5, ω̄_k against the true ω r = 0.70; v0 on the same stars reads the white spread as ν 7.1 and fits worse by Δlog L = 20. 2 genx jobs (`star-fit`, `star-inject`), 10 tasks each, 1 core, 6 GB, 3 h 30; worst 70 core-h, expected ~20; ~1.5 h wall. Ceph 20 JSON (~15 MB). Fetch `star-fit/` and `star-inject/`. **Go/no-go fixed before the data** (study docstring): injections recover τ_W and every term (pulls as a whole); held-out PIT uniform outside G 10.8–12.5 (KS below its 5 % bar or 0.03); var z within 1 ± 0.1 outside the saturation feature; held-out log L beats v0's fit. Read, no bar: τ_W against G, v0's second group against ω̄_k, ω̄_k against distance from G = 13, M_G, scan angle. **Read**: `python studies/124_giants_white_noise.py noise-v5-star-v1-figures` (written 2026-12-10 before the run returned: the four tests with numeric bars, ω̄_k against the G steps 10.8/12.5/13, M_G and the scan's concentration from the law's visits (`ScanLaw.visit_angles`; `--no-scan` to skip); figures vso01–04, numbers `vso`). Go → T1.34 (2). |
| is the quiet stars' excess granulation | laptop check, no run (2026-12-10; Alexandre: "make sure we marginalize over the star signal when we fit the instrument … some kind of Harvey spectrum?") | **done, read: no.** Each of `dr4-noise-v5-star-v1`'s 27 442 held-out stars (99.7 % with spectra labels, `dr4-quiet-labels-v0`): ν_max from log g and T_eff, granulation from Kallinger et al. 2014 (two Harvey terms, Kepler-calibrated for subgiants below ~6 200 K). ν_max median 680 µHz (rest) and 526 µHz (v0's group, r ≥ ½); granulation rms 0.090 and 0.105 ppt, timescale ~15 and ~20 min (white at Gaia's spacing; ~0.002 correlation at 1.8 h). The group's extra white variance is ≥ 0.18 ppt² a star (a lower bound: (ω̄ − 1) j²), granulation's 0.011: under 6 %. ω̄ against the predicted granulation variance, T_eff < 6 200 K: Spearman 0.008 (−0.09 to +0.07 per bin). The group's share by T_eff: 5 % below 6 200 K, 11 % at 6 200–6 600, 15 % at 6 600–7 000 (as vsh/vsg). **Decision (Alexandre, 2026-12-10: "Yes, cool stars only")**: the instrument is fitted on cool quiet stars (`hot_cut`), by each star's GP likelihood (PLAN T1.35 (2) (g), which takes in (1)); any activity term is a days-scale Harvey for the cool active subgiants, not granulation. Not in the book yet. |
| v5 per star, v2: cool stars, the AF window as a column | `dr4-noise-v5-star-v2` (study 124, `STUDY124_RUN=noise-v5-star-v2`; task `noise-v5-star-fit --labels --window-column`; `star_inference.noise_star_fit` v2; PLAN T1.35 (2) (g); Alexandre 2026-12-10: "Yes, cool stars only", "Yes, build v2") | **built, planned offline (2026-12-10, on uncommitted code): commit and push, then `asl software update`, then plan again and check `code_id` before submitting.** v1's stars and halves, only those below the hot-star cut (`noise_v3.cool_stars`: the spectra's T_eff < 6 200 K with a log g, `dr4-quiet-labels-v0`), on the re-cleaned epochs (`dr4-quiet-window-v1`), each star's fainter-AF-window offset (bit 4) a column integrated flat beside its mean (X = [1, g], d = n − p; tests: blind to the offset, equal to the dense restricted likelihood, gradient by differences), the G bins as v1's with 12.9 moved to 12.85. Stages: `star-fit` (one white level, started at v0), `star-fit-spread` (v1's white spread, started at v1), `star-inject` (one level). 3 genx jobs, 30 tasks of 1 core, 6 GB; 1 h (v0's took 4–12 min; the column +8 % a pass on the laptop) and 3 h 30 for the spread (v1's 7–68 min). Worst 55 core-h, expected ~15; ~1.2 h wall. Ceph: 30 JSON (~1.5 MB each). Needs on ceph: the window-v1 epochs, the labels, v0's and v1's `star-fit/`. Fetch `star-fit/`, `star-fit-spread/`, `star-inject/`. **Go/no-go fixed before the data** (study docstring): injections' pulls mean ~0, sd ~1; star-fit's held-out PIT uniform and var z within 1 ± 0.1 (outside G 10.8–12.5, 0.3–3 d); w under 5 % in every bin and the spread's τ_W below 0.3 or its log L within 0.05 nats a star. Else: w at G ≈ 13 → the column is not the whole step; w at bright G → the active subgiants (a days Harvey or a log g bound); τ_W large → two white classes. **Fetched and read 2026-12-11: no-go.** Injections pass (pulls mean −0.46…+0.33, sd 0.85–1.29; w's sd 1.78, one at 5.3). w (the noisier class's share) 10 % at G 9.5–10.8, 0.3–1 % at 10.8–12.0, 9–18 % at 12.0–13.5 (17.7 % at 12.85–13.0): fails < 5 % in 6 of 10 bins. Held-out PIT fails (KS above the 5 % critical) in bins 0–4 and 6; var z at 0.3–3 d 1.11–1.12 at 9.5–10.8 (fails), 1.2–1.5 at 10.8–12 (the excluded feature range: the day-scale part under-modelled), 0.91–1.05 at 12–13.5 (passes). Spread: τ_W 1.36 at 9.5–10.8 and 0.40–0.67 at 11.6–13.5, log L gain +0.06…+0.25 nats a star (fails); none at 10.8–11.6. **The noisier class is the unflagged variables**: of the CCD sample's quiet stars also in the fits, those in the noisier class (ω < 0.5) are periodic in 7 of 9 (v1) and 4 of 6 (v2 spread), against 14 % and 4 % of the others. |
| v5 per star, v3: periodic stars out, saturation as a column, r > 3 dropped | `dr4-noise-v5-star-v3` (study 124, `STUDY124_RUN=noise-v5-star-v3`; tasks `noise-v5-periods`, `noise-v5-star-fit --periods-run --saturation-column --max-ratio 3`; `star_inference.periodic_stars`, `noise_star_fit` v3; PLAN T1.35; Alexandre 2026-12-11: "we need the periodogram fit on the calibrator set", "Yes, plan v3") | **Done, fetched, read 2026-12-11** (bins 6, 9 from v3-r1; laptop, scratch `v3read/read.py`, not yet a study function): **a no-go on three of five, but much better than v2.** (0) the cut: the model's draws above F_cut 1.00–1.06 % in every bin (pass); periodic 2.5–4.9 % of the tested stars; but of the CCD sample's 19 periodic stars (white LS FAP < 10⁻³) that v3 tested, it flagged 2 (11 %; the 98 others none): the missed periods are ~17 d, inside the weeks term's ℓ_W (9–36 d, κ_W 0.26–0.69 ppt), which the test's covariance already allows; either the weeks term is partly the stars' own variability, or the CCD label (the white periodogram we showed over-flags model draws) over-counts (fail as written; the reference is itself in doubt). (1) injections: pass (13 parameters, mean pull −0.44…+0.38, sd 0.61–1.11 over 10 bins). (2) held-out PIT: KS above its 5 % critical value in bins 0, 1, 4, 6 (and 5, 9 at the margin); bins 0, 4, 6 humped (the predictive too wide); held-out log L above v2's start by +70 to +1 795 a bin and above the pair θ by +281 to +6 663. (3) var z: within 1 ± 0.1 in bins 0, 1, 5 and nearly 6–9 (0.88–0.90 at 0.2–0.3 d in 7–9, 0.90 at 1–3 d in 6); **bins 2–4 (G 11–12) 1.11–1.23 at 0.3–3 d** (v2 there 1.24–1.51: the saturation column took most, not all: the docstring's named failure, r₀ or f's form for G 11–12). (4) w 0–0.11 (over 5 % in bins 2, 3, 5–9; v2 0.09–0.18 at G ≥ 12), τ_W 0.01–0.26 (< 0.3, pass); the spread fit adds +33 to +93 nat held out at G ≥ 12. Was **submitted** (Alexandre, 2026-12-11 11:56, on 44de3b1; jobs 7663903 periods, 7663913 star-fit, 7663914 star-fit-spread, 7663915 star-inject; receipt a6e9501b). **Bin 6 (G 12.5–12.85) of star-fit and star-fit-spread failed** (exit 1, `LinAlgError: Matrix is not positive definite` in `_restricted`'s Cholesky, mid-optimisation). Cause, found on the laptop with the window-v1 epochs fetched: 6 of the bin's 8 000 stars have one fainter-window epoch that is also their one epoch with a rising saturation shape, so f ∝ g and XᵀS⁻¹X is singular (the laptop's numpy raised on it in `periods`; the cluster's inverse passed garbage on into the fit); bin 9 has one such star, its tasks finished on the same garbage; bins 0–5, 7, 8 have none. Fixed: a column that adds nothing to the star's columns is left out (`noise_star_fit.Chunk`; test), and the drift's constant taken out of each star's kernel (exact, log p unchanged to 1e-8; better conditioned). Rerun of bins 6 and 9: `dr4-noise-v5-star-v3-r1` (next row); the read takes bins 6 and 9 from there, the rest from here. Was **built, tested** (2026-12-11). On v2's stars, bins, cool-star cut and window column. (a) **The period cut, against the noise model**: the white Lomb–Scargle + Baluev FAP < 10⁻³ flags 14–19 % of light curves drawn from v2's fit alone at real stars' epochs (every G, every period 0.5–100 d), about as many as the real stars (17–32 %): unusable as a cut (it would drop the noisiest instrument draws). Instead each star's largest F for a sinusoid at 0.01–2 d⁻¹ (20 000 frequencies) under its own covariance (v2's fit, columns integrated flat), F_cut the 99th percentile of the same stars redrawn from the model. Laptop, 1 000 stars a bin: the draws' F* median ~10, 99th percentile 15–18 in every bin; 4–6 % of real stars above (periods ~2 d at G 11, ~27 d at G 13.3); 21–25 ms a star for the search, the same for the draws. (b) **Saturation**: each star's f = max(0, 1 − (1.465/r)²), r = (σ/(1+y))/median, a column with its own amplitude (X = [1, g, f]; tests: blind to its amplitude, equal to the dense restricted likelihood, gradient by differences). (c) **Epochs with r > 3 dropped** (r against the median before the cut). The held-out pairs' z take the window and saturation parts out by weighted least squares (was: medians of the two window classes). Stages: `periods` (writes `periods_<i>.npz`: source_id, f_star, period, periodic, f_cut, f_null, theta_json), then after it `star-fit` (start v2 star-fit), `star-fit-spread` (start v2 spread), `star-inject` (draws cut by the same F_cut). 4 genx jobs, 40 tasks of 1 core, 6 GB; periods 45 min, fits 1 h, spread 3 h 30; worst 60 core-h, expected ~15; ~10 min then ~1.2 h wall. Ceph: 10 npz (~0.5 MB) + 30 JSON (~1.5 MB). Needs on ceph: the window-v1 epochs, the labels, v2's `star-fit/` and `star-fit-spread/`. Fetch `periods/`, `star-fit/`, `star-fit-spread/`, `star-inject/`. **Go/no-go fixed before the data** (study docstring): (0) the model's draws above F_cut 1 ± 0.5 %, the periodic share and periods by G, ≥ 70 % of the CCD sample's periodic stars found; (1) injection pulls mean ~0, sd ~1 with the cut applied; (2) held-out PIT uniform; (3) var z within 1 ± 0.1 in every lag bin, the saturation feature included; (4) w < 5 % everywhere and τ_W < 0.3 or log L within 0.05 nats a star. Else: var z high at 0.3–3 d, G 10.8–12 → r₀/form wrong for the epoch errors; w or τ_W large → activity without a coherent period (a per-star term); injections biased → lower α. |
| v5 per star, v3 again on bins 6 and 9 | `dr4-noise-v5-star-v3-r1` (study 124, `STUDY124_RUN=noise-v5-star-v3-r1`; the v3 row's failure) | **Done, fetched, read with v3** (2026-12-11; see the v3 row). Was **submitted** (Alexandre, 2026-12-11 13:35, on e182515; jobs 7665037 periods, 7665039 star-fit, 7665040 star-fit-spread, 7665041 star-inject; receipt f1b7f967). v3's four stages with `--bins 6,9` (2 tasks each, the same resources; worst 12.5 core-h, expected ~3; ~1.5 h wall), on the code that leaves out a column adding nothing; `noise-v5-star-fit` now names its files and finds its start run's by G bin (`star_fit_0006.json`; the same as the index in a run over all bins; test). Ceph: 2 npz + 6 JSON. Fetch `periods/`, `star-fit/`, `star-fit-spread/`, `star-inject/`. Go/no-go: v3's (the study docstring), read over the ten bins together. |
| the giants' list with the AF window field | `dr4-clean-window-v0` (study 83, `DR4_CAMPAIGN_STEP=clean-window`; Alexandre 2026-12-10: "Add the window column to the giants' likelihood", "Yes, plan it"; register A10) | **Submitted** (2026-12-10 23:58:44, on 55d0fc0: `asl software update` 3761478 → 55d0fc0, plan's `code_id` 55d0fc0fe902… clean; job 7661050, receipt `5c8b8fb4`). The campaign's `clean-list` stage alone (the same batches `dr4-mirror-v0/extract/list`, sources, scan law, 6 batches a task, resources) on the reader that keeps `af_window`; `star-stage` now refuses DR4 files without it (`--allow-no-window` to override). 1 genx job, 43 tasks of 1 core, 8 GB, 1 h; worst 43 CPU-hours, expected ~15; ~1 h wall. Ceph: 512 files in `clean-list/` (~1.5 GB). **Go/no-go**: each of 4 fetched clean files carries `af_window` on every row (`refuse_no_window` passes; the clean summaries do not count it) and their summaries' stars match `dr4-npe-pilot-v0/clean-list`'s for the same batch; `common_windows` the current version; bit 4's share by G ~0 at 12.7 → ~0.9 at 13.1. Fetch `clean-list/clean_000{0..3}.h5` with their summaries. **Done and passed** (fetched 2026-12-11): 4 files, 36 051 stars, the same per batch as the campaign's clean-list (11 775 / 7 980 / 7 786 / 8 510); `af_window` on every row (−1 nowhere; fields 2, 3, 4), `refuse_no_window` passes; `common_windows` `dr4-w1` in header and summary; bit 4's share by G 0.2 % at 12.3–12.4, 0.9 / 2.6 / 9.4 / 37.3 % at 12.6–12.7 / 12.7–12.8 / 12.8–12.9 / 12.9–13.0 (the list stops at G 13; the quiet stars' 3 / 11 / 42 %). Then `dr4_inputs.CURRENT["clean"]` → `CLEAN["window-v0"]` (the runs on the old files frozen first); redrawing a pilot from it is the next per-star run's decision (`pilot-select`'s `gather_stars` dropped every extra row column until 2026-12-10, so a pilot drawn before then has no `af_window` even from new files; fixed, tested in `test_dr4_guards`). |
| the quiet stars with the AF window class | `dr4-quiet-window-v1` (study 124, `STUDY124_RUN=quiet-window`; Alexandre 2026-12-10: "Yes, keep the bit", then "Plan the run"; register A10; DR4 book `sec:drb_g13`) | **v0 submitted on the wrong code** (2026-12-10 14:44:00, jobs 7657499/7657500, receipt `bf14cbc8`): planned and submitted at 14:43–14:44, before the window-class commit 1f4baaf was pushed (14:44:33), so it ran c48a3b6, whose reader drops `af_window`; to cancel (`asl cancel`), and its outputs on ceph are not to be used (the clean stage skips a batch whose summary exists, so a rerun under v0's name would keep them). **v1** is the same run under a new name: plan only after `asl software update` shows 1f4baaf or later and the plan's `code_id` starts with it. `epochs-to-clean` on the 256 quiet raw batches (`dr4-mirror-quiet-v0/extract/quiet`, 6 a task, the campaign's split and resources), then `quiet-epochs` with `window`. 2 genx jobs, 44 tasks of 1 core: clean-quiet 43 × (8 GB, 1 h), quiet-epochs 1 × (16 GB, 30 min); worst 43.5 CPU-hours, expected ~15, ~1–1.5 h wall. No laptop timing (the raw batches are on ceph only): sized from the campaign's clean-quiet, done in r1 at these settings. Ceph: 512 files in `clean-quiet/` (~0.3 GB), one ~2.5 GB epochs file. The new clean files drop `dr4-w1`'s common windows (the campaign's kept them). **Go/no-go**: `quiet-epochs/summary.json` `with_window` = `stars` (~309 600), `common_windows_version` `dr4-w1`; bit 4's share by G ~0 at 12.7 → ~0.9 at 13.1 on a few clean files. Fetch `quiet-epochs/summary.json` and `clean-quiet/clean_000{0..3}.h5` with their summaries; the epochs file only when the noise refit with the window column runs on the laptop. **v1 submitted** (2026-12-10, on 1ecd940); clean files written by 14:48. **First check passed** (4 clean files fetched, 4 545 stars): every star has `af_window` (`with_window` = `stars`), `common_windows` `dr4-w1`; bit 4's share 0.3 % at G 12.3–12.6, 2.9 / 10.6 / 42.6 / 90.6 % at G 12.7–12.8 / 12.8–12.9 / 12.9–13.0 / 13.0–13.1, 99.5 % beyond: the transit-flags run's 3 / 11 / 42 / 91 %. Fields 2, 3, 4 only (bits 5 and 6 on everywhere seen). **Done and passed** (`quiet-epochs/summary.json` fetched): 256 files, all `dr4-w1`; 309 627 stars, `with_window` 309 627; 193 with under 30 G epochs (the campaign's quiet epochs: 309 638; the common windows now dropped cost 11); median 81 epochs a star. The epochs file stays on ceph (`dr4-quiet-window-v1/quiet-epochs/epochs.npz`) for the refit with the window column. |
| one drift, one white form | `dr4-instrument-giants-v2` (study 124, `STUDY124_RUN=instrument-v2`; Alexandre 2026-12-10: "Start (a) and (b)"; PLAN T1.35 (2) (a), (b); `instrument_fit` "One drift and one white form") | **dropped 2026-12-10** (Alexandre: "Can we just use one noise model, and fit all its component"; PLAN T1.35 (2)): a third white form, never `CURRENT`; `with_drift` stays. The stage now takes v5 itself (T1.35 (2) (e), built 2026-12-10: v5's correlated kernel and per-star λ mixture in all three likelihood paths, which agree to 1e-6 nats; `scale_nodes` now the bins' conditional means, mean 1, where the midpoints gave 0.86–0.96 at ν 4–9). **Was done, read 2026-12-10: fails its pull-width bar as written** (submitted on 8d64ca2; errors 1 046 s, 1.59 GB; instrument 0.2 s). The file is right: 25 curves, sky term on (⟨j_q²⟩ 0.34–0.59 ppt² by bin), the refit's 1-day drift, `drift_source` recorded. The curves' fold pulls: median width 0.915, 5–95 % 0.69–0.99 (errors-v0's line 0.84, 0.68–1.00); by bin 0.86–0.96, lower toward faint G; by σ cell 0.89–0.94 except the top cell, 0.71. Reading: the bulk's ~0.92 is what a robust (MAD) width gives on a mild per-epoch tail of ν ≈ 12 (√((ν−2)/ν)), the tail found 2026-12-07 (ν ≈ 10–25), so the curve's variance is about right there (to be confirmed on the pairs); the top cell over-predicts the variance ~2×, the pair's-mean-σ blur (the xfail in `test_short_lag_task`). Not `CURRENT`. Was **planned** 2026-12-10 (offline; needs the commit pushed first: `with_drift`, `--drift`, `--instrument` on `short-lag-errors` are new). `errors`: `dr4-short-lag-v0`'s 32 shards without the held-out sky, the noise curves v(σ) by G × colour, 8 sky folds, and ⟨j_q²⟩ per bin from bright-v0 (the sky term); `instrument`: giants-v1 with those curves and `dr4-quiet-refit-v2/unflagged`'s 1-day drift (0.17 ppt rms from bright-v0's 30-day drift the stage removes today). 2 genx jobs of 1 core: 4 GB 1 h, 4 GB 15 min; worst 1.25 CPU-hours (errors-v0's same stage: 530 s, 1.65 GB). Ceph: 4 small files. **Go/no-go**: the curves' fold pull widths median ~1, 5–95 % within ~0.9–1.1 (errors-v0's line: 0.84, 0.68–1.00); `instrument/done`: `curves` 25, `sky_term` true, `drift_source` the refit's. Then study 127 (giants-v1 against v2) and the floor check before `dr4_inputs.CURRENT` moves. Fetch `errors/` and `instrument/` (small). |
| the slow excess, with errors | `dr4-slow-excess-v1` (study 124, `STUDY124_RUN=slow-excess-v1`) | **done, read** 2026-12-09 (same stars and means as v0; jackknife errors 0.002–0.007 ppt² per lag bin in the full cells). Two-term fits weighted: κ_W 0.35 ± 0.01 ppt (G 9–10.8), 0.37–0.42 (12–12.75), 0.92 ± 0.05 at 12.9–13; ℓ_W 25–28 d, 13 at the step; drift 0.18–0.23 ppt² per 1000 d below 12.75, 0.30–0.33 above; χ² 2–170 on 2 dof (errors scaled by √(χ²/dof)). The quiet stars' drift from the refit's likelihood (0.53–0.65 at BP − RP < 1.3) is 2–3× the giants': open. Book 2.19 no longer preliminary. Then, `slow-excess-figures` reads it in place of v0 and weights sxg05's two-term fits by its errors (the giants' κ_W, ℓ_W, D): v0 again with the jackknife subsets fixed; 2 genx jobs, 33 tasks, worst 24 CPU-hours. Fetch `giants-merge/`. |
| the per-CCD sample | `~/ceph/gaia-seismo/data/dr4_ccd/sample` (study 124 `ccd-sample-fetch` with `GAIA_SEISMO_ROOT=~/ceph/gaia-seismo`, since its inputs are the mirror runs' merges there; without it, 2026-12-08: `FileNotFoundError` for `quiet_sources.npz` under the checkout; login node, tmux, as study 82's fetch; Alexandre 2026-12-09: "the sample we will download on a home node") | **ready to run** (after the commit is pulled; astroquery in the jobs' environment). ~4 000 stars drawn once (seed 2026) into `ids.npz`: quiet 2 000 at G 10.5–12, 500 at 9.5–10.5, 500 at 12–13.5 (`dr4-mirror-quiet-v0/merge/quiet_sources.npz`), 1 000 pre-cut giants at G 8–13. Both products, `EPOCH_PHOTOMETRY_CCD` into `ccd/batch_<k>.zip` and `EPOCH_PHOTOMETRY` into `fov/`, 500 stars a batch, 50 a call: ~80 calls a product; at the pilot's ~130 s a call, ~3 h a product, or about 3 h in all with `--parts 2`; resumable (a batch on disk is skipped). ~100 MB in all (the pilot: 370 kB for 12 stars, both products). Then rsync `~/ceph/gaia-seismo/data/dr4_ccd/sample/` to the laptop's `data/dr4_ccd/sample/` and read it there (the pilot's figures for a random sample). The fetcher's layout check now takes array cells (it would have refused DR4's real EPOCH_PHOTOMETRY too: `phot_ccd_proc_flags` is served as variable-length arrays). **First batch fetched and read 2026-12-09** (`ids.npz` and `ccd/batch_0000.zip`: 495 quiet stars at G 10.5–12, 43 678 transits; the CCD table alone suffices: it has `af_obs_time`, and G is the CCDs' weighted mean). Code: `observations.ccd_photometry` (reading, flags by the DR4 data model §25.12.2, transit flux and scatter error, exposure index, gate steps and state, saturation); study 124 `ccd-sample-figures` (ccs00 one star at the 11.13 gate, Alexandre: "I want to see an example of the ccd level data"; ccs01–04; numbers `ccs`); **Book**: "The gate and the saturation correction, read from the CCDs". (1) The gate is read off the CCDs (σ/√F steps at sm_mag 10.38, 11.13, 11.43, 12.03; integration 1.8× shorter at 11.13). (2) Flags: `phot_ccd_proc_flags` bit 0 (saturation correction) is **never set**, and `observations.gaia_epochs` maps DR4 saturation to it, so our saturation flag never fires on DR4 (**open**: a mapping that works needs the CCD table); `ccd_proc_flags` bit 8 (saturation removed) is on in 22–44 % of transits, a sawtooth with the gates, and the corrected CCDs read 1–3 ppt **above** their transit (the pilot's "loses light" withdrawn in the book); `ccd_acq_flags` bit 2 is a gate change within a window, not the gate; outlier CCDs (0.7 %) are −8 ppt and flat in G. (3) A transit with every CCD corrected is +3.8 ppt and 3.6× the median error; the saturated share lasts days (correlation 0.30 at 1–3 d, ~0 past 50 d): the likely cause of the G ≈ 11 feature. Gate setting does not last (0.01); gate-flip stars are 0.4 ppt brighter when gated (an earlier scratch read had the sign wrong). (4) **The error ratio as a stand-in** (Alexandre: "let's build that relation"; `observations.saturation_offset`, study 124 `saturation-relation-figures`, csr01, numbers `csr`, the fitted b(G, r) in `data/runs/ccd-sample-local/saturation_relation.json`) (**Book**: "Correcting saturation from the epoch table: the error-ratio relation", Alexandre: "write a section in the book describing it"): the mean offset given the error ratio removes 0.21 ± 0.08 ppt² of the day-scale covariance (0.3–3 d) at Sky Mapper 11–11.5 against the CCD flags' 0.41 ± 0.21, about half; 0.16 ± 0.07 against 0.19 ± 0.08 at 11.5–12; nothing at 10.5–11; the raw covariance (2.2 ± 1.1) too uncertain on one batch to say what share saturation explains. (5) **The form adopted** (Alexandre 2026-12-09: "Yes, adopt it"): b(r) = A·max(0, 1 − (r₀/r)²), A = 2.0 ppt, r₀ = 1.41, one pair for every magnitude (`saturation_offset.fit_form`/`apply_form`, csr02, Book: "A simple form, adopted"); χ² drop 2 476 against the table's 2 696 with 27 cells, and the same day-scale removal (0.19 ± 0.07 and 0.15 ± 0.05 ppt² at Sky Mapper 11–11.5 and 11.5–12; table 0.21 and 0.16). Apply it, not the table. **Second batch read** (2026-12-11; `batch_0001`, 500 more quiet stars at G 10.5–12; both figure sets rerun on 995 stars, 97 654 transits): the form holds (A 1.9 ppt, r₀ 1.45; χ² drop 4 473 against the table's 5 131); the day-scale removal at Sky Mapper 11–11.5 is 0.24 ± 0.05 ppt² by the relation against 0.40 ± 0.11 by the CCD flags (59 %), at 11.5–12 0.17 ± 0.04 against 0.23 ± 0.05; the raw covariance at 11–11.5 is now 1.57 ± 0.50 ppt², so **saturation explains about a quarter of the day-scale covariance at the feature's peak (26 %)**, and the rest has another cause; at 10.5–11 the raw is 0.47 ± 0.18. The saturated share's 1–3 d correlation 0.20 (was 0.30). The gate steps: 10.33, 11.13, 12.03 in both batches; the weak fall near 11.43 (12 % in batch 0, 9 % in batch 1) sits at the finder's 12 % cut, so one batch counted four steps; book text says so (`ccsStepList`). **Unflagged variables, and the instrument** (2026-12-11, batch 3 read too: 1 194 quiet stars; study 124 `rotation-figures`, rot01–05, numbers `rot`; DR4 book `sec:drb_rotators`, Alexandre: "what can this be", "document precisely how we found them"). **Correction first**: a CCD batch is a random draw from the whole sample (quiet stars of every magnitude, ~20 % giants), not `ids[500k:500k+500]`; the first readings took the giants at Sky Mapper 10.5–12 as quiet stars (the "no spectra labels" group was the giants); `ccd_sample_load` now keeps the groups apart (default quiet), and every `ccs`/`csr`/`satx`/`rot` number was regenerated on quiet stars. On quiet stars: the day-scale covariance is the star's own transits' (two stars on the same days 0.10 against 2.6 ppt²; one CCD's departure 0.12); 140 of 790 stars (18 %, flat in Sky Mapper) are **unflagged variables**: Lomb–Scargle on the transit fluxes with errors, 0.5–100 d, Baluev FAP < 10⁻³, ≥ 30 transits; the same amplitude and phase in both fields of view (median phase difference 10°), not on the sampling's peaks (6 % in its top 1 %) nor piled on 63 d / q (12 % against 7 %). They covary by 0.99 ± 0.28 ppt², the rest 0.47 ± 0.04 (the giants 3.4 ± 1.9). Removing them: Sky Mapper 10.5–11 0.33 → 0.10, 11.5–12 0.60 → 0.42, but 11–11.5 0.89 → 0.92 (instrumental there); the CCD flags' saturation correction then leaves 0.08 / 0.25 / 0.14. The per-star fit's noisier stars are these variables (the v2 row). The period test on the whole calibrator set is `dr4-noise-v5-star-v3`'s `periods` stage, against the noise model (the white test flags 14–19 % of the model's own draws). Batch 2 is on ceph since 2026-12-11 (Alexandre; fetch with the same `rsync -av rusty:ceph/gaia-seismo/data/dr4_ccd/sample/ccd/ data/dr4_ccd/sample/ccd/`, not yet read; batch 3 is smaller, 9.8 MB). **Next, once the sample is complete** (quiet stars and 1 000 giants): rerun `saturation-relation-figures` (it reads every batch) to decide between the relation and a per-CCD download for giants brighter than G ≈ 12.4; rebuild transits from the CCDs (all; corrected CCDs out) and run the held-out var u on both against the same stars' DR4 epochs. |
| white noise by luminosity and latitude | `dr4-short-lag-latitude-v0` (study 124, `STUDY124_RUN=latitude`; experiment 1b, Alexandre 2026-12-05) | **done, read** (2026-12-05; `latitude/` fetched; gwn06, numbers `gwb`, DR4 book §2.3): the trend survives at fixed latitude (median 0.37, 0.34, 0.39 in |b| 0–10°, 10–20°, >20°; whole sky 0.39) and j(0)'s level does not follow latitude (ratio 0.98): not crowding. Left: a stellar share white over hours, reddening at fixed observed colour, or an instrumental response to the star's variation. Submitted by Alexandre, 2026-12-05, cluster on 821ed88. Planned (2026-12-05): experiment 1 within |b| bins 0–10°, 10–20°, >20° (b from each star's source_id), from `dr4-short-lag-v0`'s shards without the held-out sky; 1 genx job, 1 CPU, 8 GB, up to 4 h (experiment 1: 35 min, 1.6 GB); writes `latitude/short_lag_luminosity_b.npz` and `summary.json` (two small files). A trend that survives at fixed latitude: the stars' share; one that vanishes: the sky's. Then `latitude_figure` (gwn06). Needs the commit with `galactic_latitude_of` pushed (and R1's `validation/held_out_sky.py`) before submitting. |
| the pairs with their epochs | `dr4-short-lag-v2` (study 124, `STUDY124_RUN=pairs-v1`; design `giants_noise_v2.md` step 2, Alexandre 2026-12-05: "Yes, plan it") | **`dr4-short-lag-v1` submitted by mistake on the old code** (2026-12-05, c1b25aa, before step 1 was pushed: its shards lack the per-epoch columns; cancel it, do not fetch it, delete it when convenient; the name moved to v2 so that its done markers cannot be skipped into the new run). **done, read** (2026-12-05, fetched; first results in `giants_noise_v2.md`: σ informative within stars with a slope 1.5–3.5 by bin; outliers symmetric in colour, lopsided in G; scan angle a ±5–16 % effect within stars). Was submitted (Alexandre, 2026-12-05 22:00, on f1c436b; v1's summary cancelled):  v0's pairs again, each now with its two epochs' own σ, time, scan angle, flag and transit id (`short_lag.star_pair_epochs`), for the within-star noise fit (step 3, local). Inputs frozen in `dr4_inputs.RUNS`: thermometer v5 (v0 used v4, so the band differs a little), clean `npe-pilot-v0`, base instrument `bright-v0` for `j_applied`. 2 genx jobs: short-lag 32 tasks × 1 CPU, 8 GB, 1.5 h; summary 1 task, 16 GB, 2 h (the table without the held-out sky: should match giants-v1's where the band agrees); worst 50 CPU-hours. Ceph ~2.6 GB in 32 shards (~80 MB) plus two small files. **Needs step 1's commit pushed first**: the task writes the new columns only from that commit. Then fetch `short-lag/` and `summary/`. |
| RV method | `dr4-rv-method-v0` (study 129, `STUDY129_RUN=method`; Alexandre 2026-12-06: RVs from the co-added spectrum, DR4's `rv_single_method_used = 2`, are not to be used) | **done, fetched** (2026-12-06 11:20): method 1 512 314, method 2 201 612, 0 74, 5 38. AllSourceRvs's RV method and validity (`rv_single_method_used`, `radial_velocity_single_is_valid`, `rv_invalid_reason`, `rvs_spec_sig_to_noise`, …) for v0's ids; 8 genx match tasks (1 CPU, 4 GB, 1 h; v0's rv tasks read 24 cells of three tables in 164 s) and a merge (4 GB, 15 min); worst 8.25 CPU-hours, a few MB on ceph. Fetch `merge/` (a few MB). The dusty star is method 2, its twin method 1 |
| quality flags | `dr4-quality-flags-v2` (study 129, `STUDY129_RUN=flags`; Alexandre 2026-12-06: "build the flags") | **v0 ran too early** (2026-12-06 10:27, while v0's `orbits-merge` was still running): done in seconds, without the resolved-pair bit, kept as `QUALITY["t1-v0"]`. The task now refuses an `--orbits` folder without `NssMultiplicity.npz`. **v1 done** (2026-12-06 10:5x, d065daa, 2 s; every table evaluated): 714 038 stars; no colour 11, σ(A₀) > 1 mag 26 (the 11 among them), RUWE > 1.4 15 723, two image peaks 6 121, resolved pair 126 049; out of the catalogue 26, out of the law 18 931 (2.7 %; resolved pairs recorded, not excluded). fetched; the book's counts. **v2 done** (2026-12-06 11:22, 65880d9, 2 s; five tables read): as v1, plus `rv_method_2` on 201 612 stars (28 %), excluded from RV-based labels only (`RV_EXCLUDE`); `CURRENT["quality"]`; fetch `flags/` (~11 MB). 112 stars carry RV method 0 or 5: the RV numbers (`bnl`) use method 1 only; the flag should too at its next change. **Built** (2026-12-06): one genx task, 4 GB, 20 min, from v0's ids and merged labels, the RVS/XP labels and thermometer v5; writes `flags/quality.npz` (~10 MB). Submit **after** v0's orbit merge (else the resolved-pair bit is not evaluated). Locally, without the pairs: 26 stars out of the catalogue, 18 931 (2.7 %) out of the law. Study 84's law runs now pass `--quality` (`dr4_inputs.CURRENT["quality"]`), so they need this file first |
| binary and RV labels | `dr4-binarity-labels-check`, then `-v0` (study 129; PLAN T1.29; design `binarity_and_modes.md`; Alexandre 2026-12-05: "plan the study for binarity") | **v0: `rv-merge` done, read** (2026-12-06; 714 038 stars, 386 MB; first labels in `binarity_and_modes.md`: 13.5 % `non_single_star`, 9.2 % with RV scatter > 3 × errors; 37 % of the dimming flag's clear stars look blended). **`orbits-merge` done** (2026-12-06 10:42, bc75ebf, 45 s): 65 917 orbits (60 154 stars), 53 694 masses, 13 846 accelerations, 14 856 non-linear RV, 22 561 RVS-only orbits, 142 093 LPVs, 390 743 RV-variability rows, 72 EB models; **`NssMultiplicity` holds 126 049 T1 stars (18 %)**, too many to all be blends: the law's resolved-pair exclusion waits on a look at the pairs (separation, magnitude difference). `related_sources` and `correlations` stored ragged. Earlier: **`orbits-merge` ran out of memory at 8 GB, then again at 32 GB** (2026-12-06 10:29, killed after ~90 s): the merge held every shard of every table at once, and text columns (the orbits' `correlations`, ~2 900 characters) take 4 bytes a character on every row. Rewritten to stream one table and one column at a time into the output file (a synthetic 0.8 GB column peaks at 2.6 GB). **Out of memory a third time at 32 GB** (10:35, on e196e1f): one column alone is too wide, since a fixed-width text column is as wide as its longest cell on every row (the match tasks found only ~4 000 orbits, ~7 600 multiplicity and ~8 000 LPV rows each). Text columns over 512 MB at fixed width are now stored ragged (`<col>__utf8`, `<col>__offsets`; `gaia_mirror.text_column` reads either form; the summary lists them): one 25 000-character cell a shard, 64 000 rows, peaks at 1.4 GB, against ~20 GB before. Rerun: push, `asl software update`, then a plain `submit` of the same run (only `orbits-merge` has no done marker). v0 submitted (Alexandre, 2026-12-05 23:47, on aec580c, before the check was read: match tasks 6 h each, unmeasured; worst 482 CPU-hours). **Check done, read** (2026-12-05): 714 038 T1 stars outside the held-out sky; two cells took 11 s (rv) and 16 s (orbits), 0.3–0.5 GB, so a full task of ~28 cells needs minutes: v0's 6 h and 8 GB are far above need (next time ~30 min, 2 GB). The two scan-angle dimming stars are close doubles (the "dusty star": DR4 resolved pair with 2032512596166409728, two image peaks in 76 % of transits, RUWE 3.9, no BP − RP in DR4; its twin RUWE 10.5, `blended`). Was submitted (Alexandre, 2026-12-05 23:45, on aec580c; a first submission on f1c436b failed at `ids`, no t1-ids there; its `named` ran): T1's stars outside the held-out sky (`t1-ids`, thermometer v5), their RV summaries and image-fit columns (`AllSourceRvs`, `AllSourceFlags`, `GaiaSourceWithRv`), DR4's orbits and LPV/RV tables, and the epoch RVs of the two scan-angle dimming stars. **The check first**: 6 genx jobs of 1 task, two cells each, worst 6.25 CPU-hours; its done markers' `seconds` size the full run (placeholder 64 + 16 match tasks, 162 CPU-hours). Then fetch `rv-merge/`, `orbits-merge/`, `named/` (a few MB for the check) |
| one network (v1) | `network-dr4-v1` (study 119, `NETWORK_DR4_RUN=v1`; Alexandre 2026-12-04: "train the conditional network with dropout, then we wouldn't need both networks") | **submitted** (Alexandre, 2026-12-04 23:36, on 65f6119; receipt e05fb251). Planned (2026-12-04): the conditioned network with 15 % null populations (widths 30 dex: the unconditioned posterior), so `star-stage --null-population` makes it the unguided network; 10⁶ steps as two chained stages (`one-a`, `one-b`), each 1 A100, 33 CPUs, 64 GB, 24 h; v0's library and validation (`--source-run network-dr4-v0`); its validation records each mode apart. 2 jobs, worst 48 A100-h, expected ~37. v0's validation was still falling at 5 × 10⁵ (its lowest noise levels flat). |
| the last network (v2) | `network-dr4-v2` (study 119, `NETWORK_DR4_RUN=v2`; PLAN T1.30 (e); Alexandre 2026-12-06: "at least one last retraining", the noise "something like a log normal") | **on hold** (Alexandre, 2026-12-07: "let's hold off on retraining until we have settled the noise model"; not submitted; on 2c55a7b, ready). Was **built, planned** (2026-12-07 00:24, on 607f424 + the uncommitted v4 code: commit and push first, then plan again or `submit` rebuilds it from the run file). v1's recipe (conditioned, 15 % null populations, 10⁶ steps as `one-a` then `one-b`) on the v4 stream (`calibrated_v4`): jitter log-normal, median 0.8 ppt, σ_ln 0.9; error curve × log-normal 0.30, σ_ln 0.35; both truncated to 0.1–30 ppt; white noise 0.41–6.6 ppt from the 1st to the 99th percentile (v3: 0.34–3.7). Its own `library` (v0's seed: the same positions and lunes) and `validation` (10 tasks, under v4). 4 jobs, 13 tasks: library and validation genx 1 CPU, 8 GB, 30 min; trainings 1 A100 80 GB, 33 CPUs, 64 GB, 24 h; worst 48 A100-hours and 1 590 CPU-hours, expected ~37 A100-hours (~2 days). On ceph ~3 GB. Run locally in tiny form (2026-12-07). Next: the injection with giants-v2's noise, then the pilot again (T1.30 (f)) |
| one-sided dimming | `dr4-dip-flags-v0` (study 125; PLAN T1.26; Alexandre 2026-12-04: "a flag for the clear outliers, so we can look at them later") | **v1 done, read** (2026-12-04, summary fetched): 714 038 stars (165 020 of the held-out sky dropped), 188 clear and 3 647 candidates against the mirror's 894 and 6 721; the clear ones dim deeper (median −54 ppt against −9) and lean blue (BP − RP 1.65 against 1.97); 18 near zero flux; list in `data/dip_flags/clear.csv` (v1). Submitted (Alexandre, 2026-12-04 14:43, on d6a089e; receipt 51728e5f). Planned (2026-12-04): v0 counted the held-out sky; `dr4-dip-flags-v1` (study 125, `STUDY125_RUN=v1`) drops it from v0's shards, 1 genx job, 20 min. v0: **done, read** (summary fetched): 879 058 stars, 234 clear and 4 646 candidates against the mirror's 1 142 and 8 614; the clear ones dim deeper (median −52 ppt against −9) and lean blue; 25 near zero flux (bad epochs); list in `data/dip_flags/clear.csv`. **GP eclipse test** (study 126, local, the grid pilot's 293 fitted stars): 119 dimmings, 129 rises against the stars' own models, no periodic eclipse (a first version passed four by counting epochs and shuffling them singly; visits now). Was submitted (Alexandre, 2026-12-04 11:59, on d0be2a0; receipt 30d9f845): dip-flags → summary. Local result (2026-12-04): each epoch against the neighbouring visits' median (240 d, its own visit out); clear at n₋ ≥ 5, n₋ > 2 n₊, third-deepest ≥ 4 × third-highest; the mirror (the light curve upside down) the chance level. Pilots' 1 199 giants: 1 clear, 5 candidates; the mirror 3 and 9: no excess of eclipses. The clear star 2032512600523519104 dims 20 % in 13 epochs. Commands in §D6 |
| grid pilot | `dr4-grid-pilot-v0` (study 83, `DR4_CAMPAIGN_STEP=grid-pilot`; Alexandre 2026-12-03: "run the grid on a set of pilot stars at high SNR") | **first look** (2026-12-04, 67 shards fetched mid-run, 236 of 300 stars; study 112 with `FIRST_LOOK_RUN`, sheets in `data/first_look_dr4-grid-pilot-v0/png/`): **232 hit their 30-min budget, 2 ok, 2 failed; none `settled`**; 2–3 refinement rounds on 1–2 references, 3 600–12 000 cells. The merged rows' ν_max quantiles are NaN for `time` stars (summaries not written when the budget hits): recompute from the cells (`star_stage.summaries`); the law reads the cells. Against the scaling relation (v4's L, T_eff, 1.2 M☉), 206 of 208 band stars: S/N 3–10 median −0.03 dex (scatter 0.41, half-width 0.25 dex), **S/N ≥ 10 +0.27 dex** (scatter 0.49, half-width 0.13): the bright stars' ν_max sits a factor ~1.9 high, to understand from the sheets before the law fit is read. Was **submitted** (Alexandre, 2026-12-04 00:06 UTC, on 9bbcb34; receipt c109b54e): pilot → 75 grid tasks (14 GPUs at once while `network-dr4-v0` trains, then 16) → merge. Built the same day, selected on thermometer v3, so it needs nothing still running: 300 stars at S/N 3–10 and ≥ 10 × the three sampling cells (50 a cell), in T1's band by v3 (those outside v4's set aside when read), outside the held-out sky, the network pilot's clean files; the grid under `t1-dr4` with a per-star budget (30 min; `star-stage --star-minutes`, new) and 64 GB. 3 jobs, 77 tasks, worst 225 A100-h (≤ 150 by the budget), ~10 h at 16 GPUs. Its posteriors are the benchmark for the retrained networks (study 119) on the same stars. Commands in §D2d |
| law on the grid pilot | `dr4-law-v1` (study 84, `DR4_LAW_RUN=v1`; Alexandre 2026-12-04: "it's ok if it comes out biased, it's a pilot") | **staged, planned offline** (2026-12-04): study 84's stages (fit, fit-nosel, fit-contam, fit-g1…g4) on `dr4-grid-pilot-v0/merge/stars.h5` with thermometer v4's measurements; no predictive stages (the pilot has no held-out stars). **Biased by design**: the pilot is selected on measured S/N (amplitude, so ν_max at fixed (ℓ, τ)); expect ν_max's normalization and the mass low, the exponents less affected. 7 jobs, 1 A100 1 h each, worst 7 A100-h. **Submit after both the grid pilot's merge and v4's summary exist**: `DR4_LAW_RUN=v1 gaia-seismo-jobs plan studies/84_dr4_law.py --machine rusty`, then `gaia-seismo-jobs submit dr4-law-v1 --context --resources` (after `asl software update`) |
| Kepler/TESS calibration | `kepler-tess-calibration-v1` (study 127; Alexandre 2026-12-04: "cross match our sample with Yu's catalog, and the other one, and run our fits to see if our pipeline is at least calibrated") | **done, read** (2026-12-05; `merge/` fetched; `--read`, `book_figure` kc02, numbers `kcb`, DR4 book): calibrated below 1 µHz (Kepler bias +0.02 dex, 70 % covered), −0.15 at 1–3; low above 3 µHz, −0.42 at 3–10 and −0.79 at 10–20 (Kepler), −0.24 and −0.83 (TESS), covered 30–53 %; 208 of 210 stars stopped at the time budget. Not trusted above ~3 µHz until the likelihood-profile check (needs `pilot/` fetched). Built (2026-12-04): Yu 2018, Yu 2020 and Hon 2021 matched to the pre-cut list within 2″ (6 631, 2 509 and 131 059 stars; median 0.16″); 210 chosen outside the held-out sky: Kepler 30 in each ν_max bin 0.1–1, 1–3, 3–5, 5–10, 10–20 µHz, TESS 30 at 5–10 and 30 at 10–20 (Hon's lowest ν_max is 5.5 µHz); the grid pilot's fit unchanged on them, with **the giants' instrument without the held-out sky** (`dr4-instrument-giants-v1`). v0 was submitted on 30e3a04, failed at its pilot (no `--source-ids` there) and ran nothing; its waiting tasks to cancel. Submit v1 after `dr4-instrument-giants-v1` has finished; plan on the laptop (the ids are local). Commands in §D7 |
| why we read ν_max low above 3 µHz | `numax-profile-v0` (study 132, `studies/132_numax_profile.py`; task `numax-profile`; `star_inference.numax_profile`; PLAN T1.35 (4); Alexandre 2026-12-11: "Profile above 3 µHz") | **Submitted** (Alexandre, 2026-12-11 14:03, on fc61081, the cluster updated e182515 → fc61081 at submit; job 7665264; receipt 65f37ad5). Was built and planned offline the same day. The calibration run's posteriors are where the grid stood at its budget (0 of 210 settled), so the likelihood itself along ν_max: the grid's cell likelihood on 120 ν_c from 0.05 to 40 µHz × 8 u, averaged over u, against the star without oscillation (Δ). 14 of the run's stars, G 9.5–12.6: 2 controls at 0.3–1 µHz, 4 each at 3–6, 6–10, 10–20 µHz (Kepler and TESS); five arms: giants-v1's noise (the run's), the same with the LSP at the run's φ̄, v5 (θ of the star's G bin from `dr4-noise-v5-star-v2/star-fit`, the drift of `dr4-quiet-refit-v2/unflagged`), v5 with φ̄, and a twin (the star's epochs drawn under v5 at its catalogue ν_max, the amplitude the star favours there). **Duplicated transits:** 9 % of the cleaned giants (`dr4-clean-window-v0` clean_0000: 275 of 3 000 stars, 0.3 % of G rows; 34 of the 210 calibration stars) carry one or two transits twice (the same time, two transit ids, adjacent raw rows, values within their errors, sd of the difference 0.75 of the combined error): v5's kernel refuses them, giants-v1 counts them twice. The profile keeps the smaller error. **Decided 2026-12-11** (Alexandre: "keep the one with the smaller error, since it means the CCD agreed"): the reader keeps one row per (star, band, time), the smaller error (`cleaning.same_time`, reason 6 `same_time`, in `hdf5_files.read_lightcurves` for both layouts), so the clean files need no rerun; clean_0000: 3 613 rows dropped, every (star, band, time) unique after. Twice as a share: 20–38 % of giants at G 8–12, 1 % at 12–13; 1.0–1.5 % of G rows before 2015-06-03, 0.1 % after; in every band; 5 % of the quiet stars (0.07 % of their epochs) in `dr4-quiet-window-v1`'s epochs file, which predates the rule (too few to have shaped v5's θ). Laptop (2026-12-11): ~2 s a cell on the CPU; one star (4.68 µHz, v5, no LSP) Δ +173 nat at the catalogue's value, +177 at 0.05 µHz, its twin peaking at the catalogue's (+185); another (4.03 µHz, 8 coarse points) flat within ~2 nat from 0.13 to 15 µHz in every arm. 1 GPU job, 2 tasks of 7 stars, A100, 1 CPU, 32 GB, 2 h; worst 4 GPU-h, expected ~1.5; ~45 min wall once started. Ceph: 2 npz (~3 MB). Needs on ceph: the calibration run's `pilot/pilot.h5` and `merge/stars.h5`, giants-v1's instrument, the unflagged drift, v2's `star-fit/`. Fetch `profile/`. **Go/no-go** (study docstring, fixed before the data): peak within 0.1 dex for ≥ 8 of 12 in an arm → that arm's likelihood right, the fit or budget at fault; maximum below half the truth by > 2 nat for ≥ 6 of 12 → the likelihood prefers low values (which arm removes it names the cause: noise, LSP, or the twins: sampling); Δ at the truth < 2 nat for ≥ 6 of 12 → undetectable, T1 below ~3 µHz; controls within 0.1 dex in every arm; twins within 0.1 dex for ≥ 10 of 12. |
| grid star tasks, sized | the memory profile (2026-12-03, laptop, current `main`, v0's task 0 stars, 4-min budget): **one DR4 star peaks at ~28 GB of host memory**, within its first star (4.4 GB before the LSP stage): not a leak, the grid's own size on DR4's light curves with A1's cells. v0's 32 GB tasks died at the second big star. Grid tasks need ~64 GB, stars one at a time, and a per-star (not per-reference) time budget; to plan with the grid's v1 stars | |
| catalogue match | `dr4-catalogue-match-v0` (study 111; 0a33cdf, the pyia reader's first run) | **done** (`-r2`, fetched 2026-12-03): rows in 8 of 20 tables (none in VariClassifierResult, VariEclipsingBinary or the other Vari* but VariSummary). Of the 8 775 not-quiet stars DR4 calls 14 % `POSSIBLE` variable (VariSummary's 1 234), the rest `NON_VARIABLE`; `non_single_star` set for 28 % (bit 8, read as a resolved pair, 1 679; astrometric 715; spectroscopic 204; eclipsing 0); `sea_env_flag` 16 %. Study 110's 375 eclipse candidates: 11 % possible variable, no eclipsing flag, 26 % non-single, 3.5 % crowded: **DR4 has not classified them**. Study 108's "variable" kind: 66 % non-single and 64 % crowded (neighbours); "two-state": 91 % and 51 % (a neighbour in the window, as read); "glitch": 13 % and 0.5 % (the instrument). Was: **running** as `-r2` on 7d0a76f (16:50 UTC: match 7601953, 16 tasks; merge 7601954). Before: **cancelled** (Alexandre, 2026-12-03 ~16:55 UTC) after `-r1`'s first tasks failed on `Science_Alerts/ScienceAlerts`: a flat table whose files are under `data/`, which the flat lister did not look in (fixed, uncommitted: `_flat_parquet` reads `data/` and one level of sub-folders; none found, the table reported, not the task stopped). Was: **resubmitted** 16:31 UTC on a5357b5 (`-r1`: match 7601793, merge 7601794; queued behind genx's 50 jobs). First try **failed** (all 16 at the stacking: DR4's list-valued columns could not become text; the reader itself worked; fixed, uncommitted: `_as_text`) — was running (2026-12-03, 15:09 UTC: match 7601000, 16 genx tasks → merge 7601001): the 8 775 not-quiet stars in 20 of DR4's variability, non-single-star, alert and AllSourceFlags tables; fetch `merge/`, then `--read` |
| older GPU runs | `reference-floor-v0` | 40 tasks **held**: release after `dr4-bright-grid-v0` (7589171–7589173) |

**Today's findings** (2026-12-02; the numbers behind the book's dr11–dr28):

1. **The pre-cut and DR3** (studies 102, 105). 4 833 007 stars after the query cuts, **2 784 066** after the pre-cut
   (DR3's list holds 2.71 × 10⁶ in the same G range: the "~10⁶" estimate was wrong, the cut is the same). Every star
   has DR3-system G, BP, RP: 2 645 470 from the December list, 131 584 read from DR3's mirror, 7 012 bridged from DR4.
   DR3 − DR4 offsets: G −22, BP −10, RP −5 mmag, scatter 2–5 mmag. Of the 7 012 without ESA's probable match, 7 010
   have a DR3 source within 2″ (median 0.32 mas: the same stars, their mean G changed by ~0.4 mag, large-amplitude
   variables); **2 are new**.
2. **The late step** (study 102). The astrophysical parameters for ~99.5 % of the pre-cut. The DR3 identity:
   `dr3_match` probable 2 777 054, by position 7 005, none 7; `g_change_dr3` > 0.3 mag for 5 110 stars. The scan
   law: 288 632 samples. `astrometric_params` takes 0, 3, 95 (no 31): never DR3's per-star zero point.
3. **The HR diagram from Gaia's parameters** (dr27): 2 766 650 stars with GSP-Phot, 699 486 in T1's box (log L
   2.5–3.7, T_eff 3300–5200 K). GSP-Phot's T_eff is striped below 4 000 K; its [M/H] piles at its grid's edge, +0.8
   (~6 × 10⁴ stars). **Decided (option 1)**: GSP-Phot [M/H] ≥ 0.75 is no measurement (`GSPPHOT_MH_EDGE`, 55dbe4e);
   r1's thermometer runs on the old rule, rerun with the fix before the law. dr28 (our thermometer beside dr27)
   waits for `dr4-thermometer-slim-v0`.
4. **The clean files** (r1). Every star kept, none emptied: G rows 2.578 × 10⁸ (92.6 a star), BP 2.381 × 10⁸, RP
   2.325 × 10⁸; 4 882 rows dropped, **2 046 outside the scan law** (the fix that made clean pass costs nothing); the
   quiet stars 309 820, 220 rows outside. **Open**: ΣN_obs / G rows = 7.15 CCDs a row where a transit has 8–9 AF
   CCDs, so ~20 % of the epoch rows are not in `phot_g_n_obs`'s count: either rows the mean photometry rejected kept
   in the epoch table (DR3 kept them, flagged; the cleaning should then drop them) or bright stars' gated CCDs. One
   clean file's row flags settle it, before the pilot's results are read.
5. **The thermometer's NaN stars** (r1's logs: 46 at the first look, 1–2 a task, `ValueError('cannot convert float
   NaN to integer')`, status 4 `failed`): the most luminous giants (median M_G −4.05 against −0.72; BP − RP ~3.7),
   mostly above T1's box. Their fit reaches log g −0.5, where MARCS has few models (none at [Fe/H] −1, 8 % at −0.5):
   an empty posterior, NaN. The pilot keeps status 0 only: no effect. Fixed for the rerun: `stars.thermometer.OffGrid`,
   status 5 `off_grid` (counted in the summary, dr14's bars).
7. **r1's thermometer timed out** (16:27 UTC: every task cancelled at its 2 h limit, none done). The model's table
   cache (64 tables of ~9 MB, ~0.4 s each to build) was cleared whole when full, and real stars spread over ~15 log g
   × ~70 [Fe/H] nodes: nearly every fit rebuilt its tables, 1.4 s a star (laptop, realistic mix), ~11 h a task. The
   first timing (0.03 s) had used one log g. **Fixed**: the least recently used table dropped past `TABLE_CACHE` (160,
   ~1.4 GB) and each task's stars taken in order of [Fe/H]: 0.11 s a star on 2 000, ~20 min a task of 27 800 on the
   laptop (~1 000 tables built once, then 0.033 s a star), 30–40 min expected on a genx core against 2 h. The rerun
   takes the [M/H] fix and `off_grid` with it: **no separate thermometer rerun before the law** (option 1's hold and
   rerun are void). Rusty cancels thermo-summary → pilot → … → merge1; quiet → instrument run on.
6. **The campaign's failures, fixed** (14:30 UTC, `dr4-campaign-v0`): clean failed on 5 + 5 batches (transits outside
   the scan law's samples: dropped and counted as `outside_scan_law`, 03909fc); the thermometer on MARCS's tables
   missing from ceph (copied to `data/bc_marcs`). Rusty cancels the jobs downstream of a failed one by itself (no
   `scancel`); `resubmit` made `gs-dr4-campaign-v0-r1`. Pass the bundle's full name to `asl status` (the number means
   the newest bundle).

8. **The selection box mixes evolutionary stages: T1 is now a band along the giant branch** (**adopted 2026-12-02**; the book's dr29). By MIST (constant star
   formation to 12.6 Gyr, [Fe/H] ~ N(−0.2, 0.3), Kroupa IMF), T1's box (log L 2.5–3.7, 3300–5200 K) holds 57 % RGB,
   17 % core-helium burners (intermediate-mass, hot), 19 % early AGB and 7 % thermally pulsing AGB (above the tip).
   **The band** (`amortized.domain.T1`): 2.0 ≤ log L ≤ 3.2, T_eff ≥ 3300 K, log₁₀ T_eff ≤ 3.6802 − 0.0816 (ℓ − 2.0)
   (4789 K at the bottom to 3822 K at the top: 300 K above MIST's branch ridge, within 30 K): 69 % RGB, 2 % core-helium, 27 % early AGB, 1 % TP-AGB, 89 % of the RGB between
   its luminosity edges kept; 787 170 DR4 stars by GSP-Phot and FLAME (699 486 in the box). **The top raised to 3.4 on
   2026-12-03** (§2: S/N reaches 1 at log L ≈ 3.3; 868 485 stars). The hot edge removes the
   core-helium burners, the top edge the thermal pulses, the bottom edge the red clump (log L 1.6–1.9). The early AGB
   (100–150 K hotter than the branch at the same ℓ, inside its metallicity spread) cannot be cut: a mixture term in the
   law. The band reaches Kepler's luminous giants (log L 2.0–2.5, νmax 4.6–18 µHz, below Gaia's 46 µHz spin alias).
   **Cost**: no data step reruns (the pre-cut holds every star down to log L ~1.5, the thermometer fits them all); the
   box (`amortized.domain.T1`, `plot_style.T1_BOX`) and the pilot change; study 62's head is retrained for νmax up to
   ~18 µHz (it learned 0.17–4.6 µHz; up to ~47 A100-h), the likelihood's frequency range checked above 4.6 µHz; the
   population fit's luminosity bins (2.2–4.0) widened. Refinements: the hot edge by each star's [Fe/H] (a fixed edge
   cuts metal-poor RGB stars, which are hotter); the edges on our thermometer's scale, not GSP-Phot's.
   **Done in code** (2026-12-02): `Domain.hot`, `inside`, `hot_edge`, `selection_box`; the box before kept as
   `DOMAINS["t1-box"]` (`T1_BOX`); the pilot (`pilot-select --thermometer`) and the law (study 84, `--domain t1`)
   take the band; the population fit's selection has the sloped hot edge (`Survey.box`'s fifth column, checked against
   a Monte Carlo of the cut); the book's dr14, dr16, dr27–dr29 draw it. The earlier studies (34, 36, 39, 55, 58, 62,
   66, 71, 86, 95) keep the box (`t1-box`), so their results stand. **Still to do before the band's pilot means what it
   says**: (a) ~~study 62's head retrained on the band~~ **not needed** (2026-12-02: on the amplitude relation a star
   reaches S/N 1 only at log L ≳ 3.0, inside the head's training; the Kepler regime, log L 2.0–2.5, sits at S/N 0.06–0.2,
   collective only; it learned ℓ 2.5–3.7, νmax 0.17–4.6 µHz; the band's stars below
   ℓ 2.5 reach ~18 µHz); (b) the simulated list's table (`t1_list_table`, ℓ 2.2–4.0 from DR3's list) regenerated
   from DR4's pre-cut down to ℓ ~1.8, then the rehearsal's survey on the band (it keeps `T1_BOX` until then); (c) the
   hot edge by each star's [Fe/H]. Until (a), the pilot's stars below ℓ 2.5 run on a head outside its training: k̂
   flags them to rung 1's 16 384 draws.

9. **The thermometer's metallicity read no GSP-Spec** (2026-12-03, `dr4-thermometer-v1`'s summary: `feh_source`
   gspspec 0, every star at the prior −0.2 ± 0.3). DR4's `flags_gspspec` is a digit string; the mirror's reader
   (`gaia_mirror._plain`) turned text columns that parse as numbers into float64, so the pre-cut holds 2.1 × 10⁴³ and
   the like, leading zeros and digits past the 16th lost, and no star passed "first 13 flags zero". The campaign's
   metallicity validation used the same test (its `mh_gspspec_clean` is empty). The values reach 59 digits (the largest
   all nines): **DR4's string is 59 characters** (DR3's 41). **Fixed** (not yet committed): the reader keeps text as
   text; `clean_gspspec` reads the numbers by value, clean ⇔ flags < 10^(59 − 13), exact whatever the lost digits, and
   raises on a value past 59 digits (register C6). 1.79 × 10⁶ of 2.77 × 10⁶ pass. Open: DR4's data model was not
   published when checked, so that its first 13 characters are DR3's 13 parameter flags is an assumption; v2's
   metallicity validation (clean against all GSP-Spec, each against APOGEE) is the check. v1's (ℓ, τ) are usable but
   wider and, for stars far from −0.2 dex, shifted by tens of K: not for the pilot or the law.

**Decisions of the day** (the lab notebook's Chapter A69 tells them; the decisions log, Appendix D):
1. **The blend prior "fixed"** for the stage; the physical prior as its own A/B run later (F6, study 101).
2. **T1's domain is a band along the red giant branch** (finding 8; dr29): ℓ 2.0–3.2, T_eff ≥ 3300 K, below the hot
   edge; the box kept as `t1-box`.
3. **GSP-Phot leaves the thermometer's metallicity**: clean GSP-Spec, else the population's −0.2 ± 0.3; no cut on
   GSP-Spec (GSP-Phot reads +0.24 dex against GSP-Spec on the band, 0.26 dex spread).
4. **The first look is the grid on a pilot at S/N ≥ 1** (D2): S/N ≥ 3 at first, the 1–3 band added after sbc-v0
   (calibrated where the data inform); ≤ 900 stars, the band.
5. **The quiet stars at `QUIET_SHARE` 0.09** (309 820), and the pilot cut to T1's domain by our thermometer.

**How the thermometer got here** (after 7): r1 timed out (the cache); r2 ran the old code (the fix not yet pushed);
r3 ran 0–48 on the fix, r4 49–99 (`resubmit` had missed indices cancelled before they started: fixed in 5a537ce); r3's
two finished tasks took 54 and 57 min; then GSP-Phot was dropped and r3, r4 cancelled for `dr4-thermometer-v1`.
`dr4-thermometer-v1` went in with a 2 h limit (the 3 h re-plan came seconds late): a few time-outs are possible, and
`resubmit` reruns them. **Lesson:** with a run's thermometer in a separate bundle, nothing makes a later run wait for it;
submit the reader only once the writer's summary exists.

**The held-out lune and the cross-validation folds** (the book's dr31; the rule is D2's, Alexandre 2026-12-02/03; the
folds redrawn 2026-12-06, study 130; counts on T1's band by GSP-Phot and FLAME). **The folds are balanced patches, not
sectors** (Alexandre, 2026-12-06: "the sectors should be somewhat homogeneous so that cross validation and the held out
set only probe how effective the statistical model [is], and not physical effects"): the sky outside the held-out sky
cut into level-3 HEALPix patches (54 deg²; the 55 holding more than 4 000 band giants cut into their four level-4
pixels), each given a stratum (inner Galaxy or a band of |b|; a tercile of |β|; dense or not), dealt to the folds
stratum by stratum (`held_out_sky.fold_strata`, `deal_folds`; the table frozen in `validation/fold_patches.npz`). The
old sectors held 5–28 % of the stars each and six of eight none of the inner Galaxy. Runs planned before 2026-12-06
(`dr4-short-lag-v0`–`v2`, study 106's first plan) used the sectors.

| fold | scored (test) | stars scored | fitted on (training) | never used |
|---|---|---|---|---|
| 1 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 89 733 (10.3 %), inner Galaxy 19 %, dense sky 43 % | the other 7 folds: 618 555 | the held-out sky |
| 2 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 88 186 (10.2 %), inner Galaxy 15 %, dense sky 39 % | the other 7 folds: 620 102 | the held-out sky |
| 3 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 87 491 (10.1 %), inner Galaxy 18 %, dense sky 38 % | the other 7 folds: 620 797 | the held-out sky |
| 4 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 88 456 (10.2 %), inner Galaxy 18 %, dense sky 40 % | the other 7 folds: 619 832 | the held-out sky |
| 5 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 88 887 (10.2 %), inner Galaxy 15 %, dense sky 42 % | the other 7 folds: 619 401 | the held-out sky |
| 6 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 88 904 (10.2 %), inner Galaxy 17 %, dense sky 41 % | the other 7 folds: 619 384 | the held-out sky |
| 7 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 90 367 (10.4 %), inner Galaxy 17 %, dense sky 42 % | the other 7 folds: 617 921 | the held-out sky |
| 8 | its patches (~100 of 54 deg², or 13 deg² where crowded) | 86 264 (9.9 %), inner Galaxy 18 %, dense sky 43 % | the other 7 folds: 622 024 | the held-out sky |
| final | **held out: the lune, 96–168° (86 541, 10.0 %), and the bulge wedge, 262.3–271.3° (73 656, 8.5 %)** | 160 197 (18.4 %) | all 8 folds: 708 288 | — |

**Kept, and folded back in** (Alexandre, 2026-12-06, after asking whether a held-out set suits a paper that is not
about machine learning): the cross-validation calibrates the model; the held-out sky guards against tuning to what we
have looked at. When it is unveiled, each part (the lune, the wedge, and by environment) is compared with the
cross-validation's score on the same environment, so a harder sky is not mistaken for a worse model. Once scored, its
stars join every final fit (the law, the noise model): no science is lost to it.

The bulge wedge (Alexandre, 2026-12-03; `rehearsal.bulge_wedge`): 9° of ecliptic longitude centred on the Galactic
centre's 266.84°, pole to pole, so that the held-out stars are not all on the anticentre side.
`held_out_by_sky(sid, "test")` is the lune or the wedge ("lune", "bulge" each alone); `pilot-select --hold-out-sky
test` drops both from the bright pilot.

Every star outside H is scored once in the cross-validation, by a law that did not see its sector; H is scored once,
after the model is frozen, by the law fitted on all 8 sectors (study 84's `predictive`). Sectors are 36° of ecliptic
longitude pole to pole from H's eastern edge (`fold_by_sky(sid, 8)`), so they are unequal: sectors 3 and 4, towards
the Galactic centre, hold 45 % of the band, and fold 3 fits without most of the inner disc. The cross-validation
mean should weight folds by their stars, and folds 3–4 read apart from the rest.

**DR4's instrument fit** (`dr4-campaign-v0/instrument`, r1, fetched 2026-12-03; the book's dr32, dr33,
`dr4_book_checks.instrument_figures`; the model: A46, `instrument_fit`). 309 638 quiet stars (dwarfs and subgiants,
G 7.5–13.5), 3 072 sky pixels (level 4), 67 drift bins.

![The jitter and the outlier rate by G and colour](figures/dr32_instrument_jitter.png)

- **The jitter j₀ is ~1 ppt** (median 0.97 ppt over the bins with ≥ 20 stars), as study 63 assumed (1.2 ppt).
- **It is not negligible against the reported errors: it dominates them.** The quiet stars' median reported error per
  epoch is 0.43–0.64 ppt (G 8.5–13.5); j₀ is 1.2–2.2× that (outside the G ≈ 11 feature), so the real per-epoch noise
  is √(σ² + j₀²) ≈ 1.6–2.4× the reported error. The robust scatter measured on the quiet stars says the same: 1.07,
  1.17, 0.78, 1.19 ppt at G 10, 11, 12, 13 against reported 0.56, 0.55, 0.43, 0.61 ppt.
- **And DR4's noise is about half what our simulator assumed.** The simulator's per-epoch error at G 11 is 1.89 ppt
  (`photometric_noise.per_transit_error`, from DR3), 2.24 ppt with the jitter: the noise in §2's S/N table. DR4's
  quiet stars scatter by ~1.1 ppt per epoch at G 9–13. **So on DR4 the S/N is about twice §2's table: the column "at
  twice the relation" is what the data give at the relation** (S/N 1 at log L ≈ 3.0, 0.6 at ≈ 2.75). To confirm on the
  pilot's measured S/N (from the data, not the simulator). The simulator's noise (and so the networks' training and
  study 103's calibration) are conservative by ~2×; register row to add.
- **The outlier rate ε is 1–6 %.** The reddest stars brighter than G 10.5 (BP − RP > 1.3; 239 stars, 40 and 194 in
  the two bins) read 17–18 %, but their raw epochs have **1.4 % beyond 5 MAD, as every other colour**, and half of
  those brighter, half fainter (no flares). In bins this small the fit trades j₀ for ε: low j₀ (0.7–0.8 ppt) and a
  wide outlier share describe the same tails. Not a feature of the stars; the split bins and the star-excess model
  refit it.

**The G ≈ 11 feature (kept visible; dr32, the middle-colour spike).** What it is, measured on the quiet stars' epochs
(2026-12-03):
- **Where**: G 10.8–11.6, peaking at 11.0–11.5, in every colour. Below 10.7 and above 11.8 nothing.
- **What**: extra **outlier epochs**, not extra Gaussian noise. Epochs more than 5 MAD from a star's median are 1–2 %
  of a star's epochs elsewhere and **4.6–5.2 % at G 11.0–11.5** (red 3.4–3.8 %). Their size is ~1 % in flux (median
  |ΔF/F| 10–12 ppt against 8 ppt elsewhere). Half brighter, half fainter. Spread evenly over the five years.
  The robust scatter per star rises only from 0.8 to 1.4 ppt; the standard deviation over the robust scatter from 1.3
  to 2.3. The reported errors bump up too (0.49 → 0.61 ppt at G 11.2–11.3): DR4's own processing sees something there.
- **Why (the likely cause, to confirm)**: Gaia reads bright stars with **TDI gates** (to avoid saturation) and with
  window classes chosen **on board, from the star's magnitude measured by the Sky Mapper at each transit**. Several
  gate and window thresholds sit between G ≈ 11 and 12. The on-board magnitude scatters by ~0.1–0.2 mag, so a star
  within a few tenths of a threshold is read with one configuration on some transits and another on others. Each
  configuration has its own calibration; where they differ by ~1 %, the star's flux steps by ~1 % between transits:
  both signs, at random times, in every colour, only near the thresholds. Every symptom above fits. **To confirm**: the
  per-CCD flags of DR4's epoch table (`phot_ccd_proc_flags`, kept in the clean files) or the gate recorded per transit,
  against the outlier epochs; and DR4's documentation of the gate and window thresholds.
- **What it does to the fit**: in the r1 fit's single G bin 10.5–11.5 the mixture absorbed it two ways: as outliers in
  the blue and red bins (ε 4.6 and 5.1 %, j₀ 1.2 and 1.9 ppt) and as Gaussian jitter in the middle bin (ε 0.9 %, j₀
  4.3 ppt, its error-scale check s = 24 against 1–2 elsewhere): the wrong solution there.
- **What we do**: the refit (`dr4-instrument-v1`) splits the G bins at 10.8 and 11.6, so the feature has a bin of its
  own with its own ε and j₀, and the giants at G 10.8–11.6 get the outlier share their epochs have. **Giants in that
  range are read with care**: their outlier share is ~3× the others'; a likelihood without the outlier component would
  take those ~1 % steps for signal.

![The jitter's sky factor and the calibration drift](figures/dr33_instrument_sky_drift.png)

- **The sky factor e^η**: mostly 0.7–1.3, a little higher along the plane (crowding), rms of η 0.40. **176 pixels sit
  above 2× (up to 5.2×), isolated and scattered with no pattern**, ~90 stars each, small errors.
- **Checked: each hot pixel is one star that is not quiet.** In a hot pixel the star with the largest excess holds a
  median 86 % of the pixel's summed excess² (48 % in other pixels), and its scatter is a median 212× its reported error
  (36× elsewhere); every hot pixel has a star above 20×. The other stars in hot pixels are like everyone else's (median
  scatter over error 2.9 against 2.8). The fit had no way to set them apart: **its star-excess model
  (`instrument-fit --star-excess`) was off** (`star_excess=False` by default; the summary's `variable` is None). Each
  such star dragged its pixel's η to the grid's edge (η ≈ 1.6). Effect on the giants: their jitter too high in 6 % of
  the sky, their S/N under-estimated there: conservative, not biased.
- **The drift d(t) in G is ≤ 0.1 ppt** after 2015.5 (rms 0.063 ppt; the first year scatters to 0.28 ppt), against
  ~1.1 ppt of noise per epoch: 6 % in amplitude, 0.3 % in variance. **Negligible.**

**Is the sky factor the instrument or the stars? (Alexandre's question, 2026-12-03.)** Leaving out the 176 single-star
pixels, η against the sky (2 853 pixels with ≥ 30 quiet stars; density: the pre-cut's stars per deg²; epochs: the
quiet stars' median, which follows the scanning law):

| | e^η (median) | density [deg⁻²] | epochs |
|---|---|---|---|
| \|b\| 0–5° | 1.01 | 195 | 95 |
| \|b\| 5–10° | 0.95 | 174 | 89 |
| \|b\| 10–20° | 0.86 | 85 | 84 |
| \|b\| 20–40° | 0.84 | 26 | 77 |
| \|b\| 40–90° | 0.90 | 8 | 78 |
| \|b\| < 10°, inner Galaxy (ℓ < 30° or > 330°) | 1.06 | 336 | — |
| \|b\| < 10°, anticentre (ℓ 150–210°) | 0.99 | 111 | — |

**In the refit (2026-12-03, star excess on) this changes: η's rank correlation with the epochs is −0.32, −0.27 to
−0.55 at fixed density** (the DR4 book's dr34, §"Crowding, blends and the jitter"); **mostly the fit's** (study 114: every star cut to 50
epochs, the refit's model gives −0.13, −0.11 to −0.25 by density; star excess off −0.07): with many epochs the
star-excess term takes small excesses out of the pixel. Conservative for the giants (jitter up to ~10 % high where
epochs are few); a fit on a common number of epochs would remove it. The first fit's: Rank correlations of η: with the number of epochs −0.06 (and −0.07 to −0.11 at fixed density): **the scanning law
does not set it**; with density 0.09 overall, but **0.32 in the densest third of the sky**. So the jitter's floor, j₀
≈ 1 ppt, is the instrument's: it is there at high latitude, where neighbours are few. The sky factor's diffuse part,
**~20 % more jitter in the plane and ~25 % towards the inner Galaxy than at mid latitudes**, follows crowding: light of
neighbours entering a star's window, which changes with the scan direction from transit to transit (the "two-state"
stars are its extreme). Crowding is a property of each star and its neighbours, not of the pixel: a faint star beside a
bright one is hit more than its pixel's average says. **To build**: a per-star crowding term, from DR4's
`Source_environment` tables (on the mirror) or the source's `ipd_gof_harmonic_amplitude` (scan-angle-dependent image
asymmetry, already in our extraction), tested on the quiet stars first; until then the pixel's factor carries it on
average. The bulge's giants (and the held-out wedge) sit where it matters most.

**Open, the model (Alexandre, 2026-12-03): the jitter and the blend columns may count the same thing twice.** A
giant's likelihood carries both a white jitter, v = σ² + (j₀ e^η)² (fitted on the quiet stars), and its own nuisance
columns: the band and field-of-view offsets and the blend harmonics in 2ψ, K = 3 per field of view and band, prior
scale τ = max(0.03, 0.3 A_IPD) (the model book's B3, "Blends"). The quiet stars' fit has **none of those columns**
(`instrument_fit`: a mean, the drift, white noise and outliers). Whatever a quiet star's flux owes to a neighbour
that comes and goes with the scan direction, or to a field-of-view offset, is therefore read as jitter, and the sky
factor's crowding part (the table above) is likely that. The giant then pays for it twice: once in its inflated
jitter, once in its blend columns, which can absorb the same signal. The direction is **conservative** (errors too
large in crowded fields, by ~10–20 % in the plane; the S/N under-estimated, posteriors too wide), not a bias in νmax:
tonight's bright run is not held for it. **The principle**: the instrument must be fitted with the same nuisance terms
the giants carry, so that j₀ e^η is what remains after them. **The test** (laptop, the quiet stars' epochs): fit a
subsample with the giants' columns (needs each epoch's field of view and scan angle ψ: the scan law's samples,
`dr4-mirror-late-v0`'s scan-law stage, to fetch, and `attach_scan_angles`), and compare j₀ and e^η with and without
them, by density. If the plane's excess goes into the columns, the instrument fit gets the columns (and the blend
prior's scale is set on the quiet stars, where no oscillation competes); if it stays, it is white crowding noise and
the jitter is the right place for it. The higher ψ harmonics (K > 3) and several neighbours fall between the two.

**The double count, tested (study 109, 2026-12-03, on 48 580 quiet stars of 50 clean files; per star, G only, the
5-MAD outliers left out).** Each star's evidence with and without the giants' field-of-view offset and blend harmonics,
on a grid of jitter and of the harmonics' scale τ (0, 0.3, 1, 3, 10, 30 ppt), by density tercile of its pixel
(median 340, 1 290, 3 287 pre-cut stars) and G:

| density | G | stars' median j, without → with harmonics | rms j (what a bin's fit sees), without → with | stars preferring the harmonics |
|---|---|---|---|---|
| sparse | 7.5–10.5 | 0.87 → 0.87 ppt | 1.29 → 1.24 | 4.3 % |
| sparse | 10.5–11.6 | 0.98 → 0.98 | 1.43 → 1.36 | 6.5 % |
| sparse | 11.6–13.5 | 0.87 → 0.78 | 1.15 → 1.04 | 12.3 % |
| middle | 7.5–10.5 | 0.87 → 0.87 | 1.33 → 1.27 | 4.1 % |
| middle | 10.5–11.6 | 0.98 → 0.98 | 1.48 → 1.42 | 4.8 % |
| middle | 11.6–13.5 | 0.87 → 0.87 | 1.21 → 1.12 | 8.7 % |
| dense | 7.5–10.5 | 0.87 → 0.87 | 1.53 → 1.47 | 4.2 % |
| dense | 10.5–11.6 | 0.98 → 0.98 | 1.54 → 1.48 | 6.7 % |
| dense | 11.6–13.5 | 0.87 → 0.87 | 1.25 → 1.16 | 10.5 % |

What it says. (1) **The typical quiet star has no scan-angle signal**: its own best jitter is the same with the
harmonics (0.87–0.98 ppt). (2) **The harmonics take ~5–9 % of the jitter's rms, everywhere**, not more in dense fields:
the double count is real but small, and uniform. (3) **The crowding excess is not in the harmonics**: dense fields'
rms jitter stays ~15–20 % above sparse ones' with the harmonics in (1.47 against 1.24 ppt at G < 10.5). It is white,
or in harmonics above 2k = 6, or from several neighbours: the jitter is the right place for it (and a per-star crowding
term the better one). The FoV offset changes nothing (no star's best jitter moves with it). (4) **4–12 % of quiet stars
want the harmonics**, more among faint stars (8.7–12.3 % at G > 11.6) and **not more in dense fields** (12.3 % sparse,
10.5 % dense): a scan-angle signal that does not follow crowding, of ~0.3–1 ppt. The fitted scale mixtures put 64–85 %
on no harmonics, 8–28 % at τ = 0.3 ppt, 5–7 % at 1 ppt, under 2 % above. **For the blend prior**: the current physical
prior (bound companions, chance alignments from a latitude-only star count) gives harmonics above 1 ppt in 0.1–1.4 %
of giants; the quiet stars show ~5–7 % at 1 ppt, independent of density, so a part of the scan-angle signal is not
blends at all: an instrumental term with ψ (the image's calibration with the scan direction), at the ~0.3–1 ppt level.
A prior that works for the quiet stars needs that floor as a component of its own, beside the companions.
**Decision pending (Alexandre)**: keep the instrument fit as it is (the double count ~5 %, conservative), and build
the blend prior as (instrumental ψ floor fitted on the quiet stars) + (companions and chance alignments, with DR4's own
source density in place of the latitude model).

**Times when the instrument makes stars dim (found 2026-12-03, studies 108 and 110; not flagged by DR4).** The first
eclipse list had 882 of its 1 412 candidates dimmed in the same ten days. On 60 000 quiet stars in 2-day bins, the
share of epochs more than 5 MAD below the star's median is ~1 % across the mission but much higher in five windows
(BJD − 2 450 000; `study_support.DR4_COMMON_DIMMING_WINDOWS`):

| window | dimmed epochs | note |
|---|---|---|
| 6874–6880 | 5–7 % | the first weeks of the nominal mission |
| 6898–6902 | 5 % | |
| 6912–6924 | 4–16 % | |
| 7124–7126 | 4 % | |
| **7150–7156** | **21–46 %** | **depth grows with G: 7 ppt at G < 10.5, 12 ppt at 10.5–12, 45 ppt at 12–13.5** |

![The instrument's common dimming](figures/qo02_common_dimming.png)

(qo02, study 108's `common_dimming`.) Top: over the mission, the share of the quiet stars' epochs more than 5 MAD below
(blue) and above (grey) their star's median, in 2-day bins, ~1 % in the median bin; the five windows shaded. Bottom: the
largest window's days, 400 of the stars observed then, the dimmed epochs in red: **a whole population sinks steadily
from −10 to −200 ppt over BJD 7151–7154, then is back at 7155**, a progressive loss that the calibration did not follow,
not single bad transits. Also visible: **a brightening at BJD 8001–8011**, the sixth window (below).

![BJD 2456874–6880](figures/qo03_1_sky_6874_6880.png)

![BJD 2456898–6902](figures/qo03_2_sky_6898_6902.png)

![BJD 2456912–6924](figures/qo03_3_sky_6912_6924.png)

![BJD 2457124–7126](figures/qo03_4_sky_7124_7126.png)

![BJD 2457150–7156](figures/qo03_5_sky_7150_7156.png)

![BJD 2458001–8011, the bright-scatter window](figures/qo03_6_sky_8001_8011.png)


(qo03_1 to qo03_6, study 108's `common_dimming_sky`, one figure per window.) Galactic Mollweide: the quiet stars observed in it (grey), those
dimmed (red), and Gaia's scan circle once a day from DR4's commanded scan law (`dr4-mirror-late-v0/scan-law`, coloured
by days into the window; the circles fall on the observed stars, a check of the scan law and the positions together).
**The dimming follows the scanning, not the sky**: each window's stars are those on the circles Gaia swept in those days, and
the dimmed ones lie along particular days' circles, whatever their Galactic position (no plane, no bulge). 6874–6880:
one great circle through the ecliptic poles (the first weeks' ecliptic-pole scanning), nearly every star on it dimmed.
6912–6924: stripes, some days' circles red and the next ones grey. 7150–7156: the circles of days ~1–4 red, as the
light curves' steady sinking says. So **a time mask is the right cure**, not a sky mask.

**Units.** "5 MAD" in these figures is 5 robust standard deviations of the star's own epochs: σ_rob = 1.4826 × MAD,
the median absolute deviation from the star's median (for Gaussian noise σ_rob = σ; unlike σ it ignores the outliers
it is meant to find). For the median quiet star σ_rob = 1.10 ppt in flux per epoch, **1.19 mmag**, so "fainter by more
than 5 σ_rob" is a drop of more than ~6 mmag for a typical star (more for a noisier one). The dimming in the largest window
are 7 mmag (G < 10.5) to 45 mmag (G 12–13.5) in the median, up to ~0.2 mag. (1 ppt = 1.086 mmag.)

**A sixth window, the other way: BJD 2 458 001–8 011 (September 2017; Alexandre's eye on qo02).** Up to 4–9 % of the
quiet stars' epochs are **brighter** than 5 σ_rob, and 2–4 % fainter, against ~0.7 % each: a scatter skewed bright, by
~10–13 mmag in the median (7 mmag at G < 10.5, 13 mmag at G 12–13.5), in two stretches (8001–8005 and 8008–8011; few
epochs between). 45 698 quiet stars were observed in 8002–8010, 2 115 (5 %) with an epoch that much brighter.
(`study_support.DR4_COMMON_BRIGHT_WINDOWS`; shaded orange in qo02; its map is qo03_6.) It too follows the day's scan.

**How many stars.** Of the 309 638 quiet stars, **136 881 (44 %) have an epoch in at least one window, and 25 177 (8 %)
dim in at least one** (an epoch more than 5 MAD below; ~3 % of stars would by chance in a window's few epochs):

| window (BJD − 2 450 000) | quiet stars observed | dimming there |
|---|---|---|
| 6874–6880 | 8 223 | 2 673 (33 %) |
| 6898–6902 | 19 763 | 1 546 (8 %) |
| 6912–6924 | 76 245 | 10 790 (14 %) |
| 7124–7126 | 20 109 | 1 500 (7 %) |
| 7150–7156 | 29 287 | 9 155 (31 %) |

The giants share the sky and the scanning law, so about the same share of the 2.78 million pre-cut stars has epochs in
a window (~44 %, ~1.2 million); how many dim by more than their own noise depends on their G (the depth grows with it)
and their MAD (larger for giants, which oscillate): to count on the clean files when the windows become a flag.

Both fields of view dim together, every colour, and DR4's per-transit flags do not mark the epochs (no flag bit is
more frequent among them than elsewhere). Likely the instrument's throughput or calibration at those times (in the
first year Gaia's mirrors gathered water ice and were decontaminated; to check against DR4's documentation of its
photometric calibration). **What it does**: for the giants these are a few epochs a star dimmed by 1–5 %, far above
their 1–3 ppt oscillations; the likelihood's outlier component takes single epochs, but they come in passes and would
look like signal if not. **Tested on one simulated star (the audit session, 2026-12-03)**: a 45 ppt dimming planted on 16 of 58 epochs within six days, run through the real stage at small settings: ν_max unchanged, log Z down only 2.4 nat (the model's slow terms absorbed the dimming), and no posterior predictive check flagged it in either reading. One star on a coarse grid, not a measurement; but **the checks will not find the dimmings**: dropping them is the fix. **Built (2026-12-03)**: `epochs-to-clean` drops them for DR4 and counts them
(`in_common_windows`; `--keep-common-windows` to keep them), with the bright-scatter window 8001–8011, for every later run; **the bright run (submitted before) keeps them**: its
stars with epochs in 7150–7156 are to be read with that in mind, and the pilot's results checked with and without
them. Masked, study 108 finds **4 930** quiet stars not quiet (8 775 unmasked: ~3 800 had nothing but the common
dimmings) and study 110 **380** eclipse candidates (1 412 unmasked), 19 with dimmings confirmed by their partner transit.

**The catalogue of "quiet" stars that are not quiet** (study 108, `data/dr4_quiet_outliers.{npz,csv}`; to be kept
out of the instrument's quiet sample and studied on their own). A star is in it if its scatter is more than 20× its
reported error (or it is a hot pixel's top star): **8 775 of 309 638 (2.8 %)** with every epoch; **4 930 (1.6 %)** once the instrument's common-dimming windows (above) are left out: the numbers below are the unmasked first version. A first
guess at their kind, from their epochs alone:

| kind | stars | what it looks like |
|---|---|---|
| variable | 2 516 | the bulk of the epochs scatters (robust scatter ≥ 3× the error): pulsators, rotators, the flags missed them |
| glitch | 2 858 | at most 2 epochs off, the rest quiet: bad transits the cleaning kept |
| excursions | 1 932 | a few epochs off both ways, the rest quiet |
| dimmings | 1 412 | the off epochs mostly fainter, the rest quiet: **eclipsing-binary candidates** |
| two-state | 57 | 20–80 % of the epochs above 1.5× the flux: a neighbour in the window on some scan directions, or a pair |

![Example light curves from the catalogue](figures/qo01_quiet_outlier_examples.png)

Examples (study 108's qo01; the lab notebook's A71): one typical star of each kind, the largest excursion, a single
brightening and a hot pixel's top star, the epochs beyond 5 MAD in red. The dimmings example drops 5–10 % in a cluster of
transits within a few days: an eclipse. The two-state star sits at twice its flux in a fifth of its epochs, over five
years: a neighbour in the window. The largest excursion (×18) is one transit; its partner 106 minutes later is normal.
The kinds are a first guess from the epochs alone (the "variable" example also has one bad epoch).
**On the mirror** (listed 2026-12-03): `Variability`, `Non-single_stars`, `Science_Alerts`, `Source_environment`,
`Crowded_fields`: the catalogue's classification, binaries, alerts and neighbours, to match.

- **No eclipsing-binary column yet.** Our extraction reads only `phot_variable_flag` from DR4's source table (already
  used to choose the quiet stars); DR4's variability tables (classifications, eclipsing binaries) are not in it. Whether
  the mirror holds them is to ask (`ssh rusty "ls /mnt/home/gaia/ceph/dr4"`); if so, the catalogue is matched to them.
- **The ×18 epochs are not microlensing.** 269 stars have an epoch above twice their flux, ten above 6×. The largest
  (ΔF/F +17 to +19, i.e. ×18–20) are **single transits whose partner in the same pass, 106 minutes later in the other
  field of view, is normal** (ΔF/F ≈ 0.00): no astrophysical brightening lasts less than two hours at ×18, and a
  microlensing event lasts days to months. They are bad transits (another source in the window, a cosmic ray, a wrong
  cross-match). Microlensing of nearby dwarfs (these are within ~1 kpc, ϖ/σ > 10) is also too rare to expect one among
  309 638 over five years. **48 stars show a single episode instead** (≥ 2 epochs above 1.5× within 150 days: column
  `episode`): microlensing, outburst or flare candidates, ×2–2.5 at peak, for the separate study.

- **Verdict: the instrument and the calibration behave as expected**, at the level the likelihood needs: the jitter
  ~1 ppt (as assumed, and dominant over the reported errors), the drift negligible, the sky's structure mild. Three
  departures, all understood: the G ≈ 11 outlier feature (instrumental), a few hundred non-quiet stars the star-excess
  model, left off, could not absorb, and **DR4's noise half the simulator's** (good news: S/N twice §2's table).
  **Fix**: `dr4-instrument-v1` (planned below), before the bright run reads the instrument.

**Does each run respect the held-out lune?** (checked 2026-12-03; Alexandre: run anything per star on its stars, fit
no parameter on them until it is unveiled)

| run | touches the lune's stars? | fits anything shared on them? | status |
|---|---|---|---|
| `dr4-thermometer-v2` thermometer | yes, every pre-cut star | no: each star's (ℓ, τ, A₀) alone | fine |
| `dr4-thermometer-v2` metallicity | yes, GSP-Spec against APOGEE | two error inflations from all overlaps, a catalogue calibration, not the law | accepted, noted |
| `dr4-campaign-v0` instrument (done) | its quiet stars over the whole sky | the jitter and drift: the data model, needed in the lune too | accepted, noted |
| `dr4-bright-grid-v0` pilot and grid | **no** (Alexandre, 2026-12-03): `pilot-select --hold-out-sky test` skips the lune's stars before anything is measured on them (counted `held_out`; tested) | — | fine. **At the unveil** the lune's stars need their own pilot and grid run (the same strata, `hold_out_sky` inverted: to build) before study 84's `predictive` can score them |
| study 84 fits (`dr4-law-v0`) | no: `hold_out_sky: "test"` on all seven fits | — | fine |
| study 84 `predictive`, `pred-contam` | **they score the lune** | — | **now only with `DR4_LAW_UNVEIL=1`**: a run of its own, after the model is frozen |
| study 106 cross-validation | no: `fold_by_sky` gives the lune −1, in no fit and no score | — | fine |
| the DR4 book (study 85) | it read every stage star | — | **now hides the lune's stars** (`dr4_book_checks.read_stage`) unless `DR4_BOOK_UNVEIL=1` |

What no code enforces: a posterior opened by hand in `stars.h5`. Any notebook or figure made outside study 85 reads
stages through `dr4_book_checks.read_stage`, or drops `held_out_by_sky(source_id)` itself.

**Next, in order:**
1. ~~`sbc-v0` read~~ (bw01, bw02; A66): **the inference is calibrated** in every S/N third; the faint third (S/N < 1.2)
   carries no information on ν_c (posteriors as wide as the prior), the middle third is the real test and passes; a
   hint of slightly narrow posteriors in the bright third (37 % of ranks in the central half), to watch on the grid pilot.
   Study 93's faint failure was its test's priors. **Decided:** the pilot takes S/N 1–3 as well (≤ 900 stars, re-planned).
   Every likelihood test in one place: the lab notebook's A70. bw03: a star locks on to its ν_c between S/N 0.6 and 1.5
   (posterior 0.52 → 0.11 dex wide): S/N = 1 is the per-star cut; below it the faint stars are for the law's predictions
   (open question: the amplitude must be reweighted in the population fit first).
2. Tonight, in order (Alexandre, 2026-12-03): the posterior samples on the data (`dr4-bright-grid-v0`, its pilot cut
   by v1's thermometer; its figures on the stars outside the test lune only, `held_out_by_sky`, on the sky in the book's dr31); the audit session's
   held-out rule and cross-validation (D2); then submit `dr4-thermometer-v2` (~2.5 h: metallicity 30 min, the thermometer ~2 h
   at 3 h a task). Then fetch its `slim/` → dr14, dr28 drawn, the book rebuilt; read v2's metallicity summary (clean
   against all GSP-Spec: the flags' meaning, finding 9) and `feh_source`.
3. Release reference-floor-v0's held tasks after `dr4-bright-grid-v0`.
4. The law (D2b, study 84, reading `dr4-bright-grid-v0/merge/stars.h5` and `dr4-thermometer-v2`: a check, not the
   result), with an AGB component (§2, the populations along the branch), then the result book.
5. Open: one clean file fetched for its row flags (finding 4, the 92.6 against 74 epochs); the band's to-dos (finding 8:
   the simulated table regenerated, the hot edge by [Fe/H]; no retraining: the per-star stars are inside the head's range).

**Fetching** is by `rsync` until autoslurm's fetch exists (G1): `rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/<run>/<stage>
data/runs/<run>/`. Small summaries can also be read from a task's log (`asl inspect <run> --job <stage> --log`).
`gaia-seismo-jobs fetch` still fails (2026-12-03, study 120's run: Alexandre fetched with `rsync`, as above).

**§D-fetch, the EM pilot's round-1 refit (2026-12-08)**, two files for the laptop fit (`python studies/115_em_conditioned.py reflag`, then `refit`, then `pilot-figures`). Both fetched 2026-12-08:

```
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-thermometer-v5/thermo-summary data/runs/dr4-thermometer-v5/
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-quality-flags-v2/flags data/runs/dr4-quality-flags-v2/
```

**§D-plan-1208, three plans of 2026-12-08** (after the commit is pushed; each planned on the laptop offline first, resources in the rows above). The EM pilot again and rungs 1–2 of the ladder can go now; the noise refit only once `dr4-quiet-refit-v2` has finished (§D-plan-1208b); rung 3 only after `ladder-sim-v0` is fetched and read.

```bash
asl software update --machine rusty --project gaia-asteroseismology
```
```bash
cd ~/Projects/gaia-asteroseismology && EM_RUN=dr4-v2 gaia-seismo-jobs plan studies/115_em_conditioned.py --machine rusty
```
```bash
cd ~/Projects/gaia-asteroseismology && gaia-seismo-jobs submit em-dr4-v2 --context --resources
```
```bash
cd ~/Projects/gaia-asteroseismology && LADDER_STEP=sim gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty
```
```bash
cd ~/Projects/gaia-asteroseismology && gaia-seismo-jobs submit ladder-sim-v0 --context --resources
```
**§D-plan-1208b, the daily drift first** (2026-12-08), then the noise refit below once it has finished:
```bash
asl software update --machine rusty --project gaia-asteroseismology
```
```bash
cd ~/Projects/gaia-asteroseismology && STUDY124_RUN=quiet-refit-v2 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
cd ~/Projects/gaia-asteroseismology && gaia-seismo-jobs submit dr4-quiet-refit-v2 --context --resources
```
```bash
cd ~/Projects/gaia-asteroseismology && STUDY124_RUN=noise-refit gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
cd ~/Projects/gaia-asteroseismology && gaia-seismo-jobs submit dr4-noise-refit-v1 --context --resources
```
**Gaia DR4's non-single-star tables on the mirror** (`Non-single_stars/NssTwoBodyOrbit`, `NssMultiplicity`) are
readable through `mirror-match` (the audit session, study 120, 2026-12-03); `AllSourceFlags.has_epoch_rv` marks the
stars with epoch RVs.

Paths: on a login node `export GAIA_SEISMO_ROOT=~/ceph/gaia-seismo`; on the laptop every command starts with
`cd /Users/aadam/Projects/gaia-asteroseismology &&`; fetched results go to `data/runs/<run>/<stage>/`. From home the
gateway asks for a verification code: run commands in a terminal where it can be typed.

### D0. Ingest from rusty's Gaia mirror (genx Slurm jobs, no download; changed 2026-12-01)

**The whole DR4 dataset is mirrored on rusty** (Alexandre's access from December 2): nothing is downloaded. Study 102
(`dr4-mirror-v0`, `tasks/dr4_mirror.py`) reads the mirror's bulk files as Slurm jobs, selects in DR4 itself and writes
the sample on ceph; studies 81 and 82 (archive queries, DataLink fetch) are the fallback if the mirror is unusable.

**What the mirror turned out to be (2026-12-02).** Root `/mnt/home/gaia/ceph/dr4`, ESA's DR4 bulk layout: VOParquet
files in `<Table>/data/region=<cell>/sector_<k>/`, the same 1 788 cells in every table (`gaia_mirror.partitioned`,
`read_region`). Readable to us: `All-source/AllSource{Astrometry,Photometry,Flags}` (GaiaSource's columns, joined,
`in_gaia_source` kept; DR4's `random_index_as`, `astrometric_params`), `Photometry/EpochPhotometry`,
`Cross_match/Dr3Neighbourhood`. **Not readable** (folders `drwxr-xr--`, group `gaia`): `GaiaSource`, the
`Astrophysical_parameters/Ap*` tables, `Auxiliary/CommandedScanLaw`; asked of the mirror's owner. Until then the
extraction runs with `GAIA_DR4_MIRROR_WITHOUT=astrophysical_parameters,scan_law` (the parameters' columns NaN, no
scan-law stage); both are added once readable, before the thermometer and `epochs-to-clean`.
rusty's pyarrow has no zstd (the mirror's codec): the reader uses polars (`gaia_mirror.parquet_reader`; polars and
polars-runtime-32 installed in the jobs' environment, 2026-12-02). **The check passed (7591063, 14 s)**; DR4's
`astrometric_params` codes differ from DR3's `astrometric_params_solved` (first cell: 0, 3, 95; no 31): never feed it
to DR3's per-star zero point (`zero_points_dr3`); the pre-cut uses the stated constant (register C2). A table survey script:
`data/dr4_mirror/mirror_survey.py` (read-only, footers only).

1. **Alexandre sends Claude** the mirror's root path; an `ls` of its top level and of the directories of `gaia_source`,
   `astrophysical_parameters`, `dr3_neighbourhood`, `epoch_photometry` and `commanded_scan_law` (file count and a few
   names: the reader expects each file named by its HEALPix range, as DR3's bulk download); the first lines of one file
   of each (`zcat … | head -3`). Claude adapts the defaults or the reader if needed and pushes.
2. **The check** (one genx task, minutes): the first file of each table read, every column the extraction needs checked.
```bash
export GAIA_DR4_MIRROR=/path/to/the/dr4/mirror     # and GAIA_DR4_MIRROR_<TABLE>=… where a table lives elsewhere
asl software update --machine rusty --project gaia-asteroseismology
GAIA_DR4_MIRROR_STEP=check gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty
gaia-seismo-jobs submit dr4-mirror-check-v0 --context --resources
```
   Claude reads `dr4-mirror-check-v0/check/check.json` (after `fetch`): its problems list must be empty; the file
   sizes and row counts size the extraction (time and memory per task).
3. **The extraction** (3 jobs: `extract`, 256 genx tasks of one core, at most 50 at once; `merge`; `scan-law`):
```bash
gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty
gaia-seismo-jobs submit dr4-mirror-v0 --context --resources
```
   It writes `dr4-mirror-v0/merge/precut.npz` (the campaign's sources), `…/merge/quiet_sources.npz`,
   `…/scan-law/scan_law.npz`, and the raw batches `…/extract/list/batch_<i>.npz`, `…/extract/quiet/batch_<i>.npz`.
   **The selection** (decided 2026-12-01): study 50's query cuts and the pre-cut applied to DR4's own columns (no DR3
   list in between, so no identity losses), SFD's A₀ at each star, zero point 0 (register C2); the quiet stars thinned
   to 6 % of the candidates by `random_index`; each star's DR3 counterpart (`dr3_neighbourhood`'s probable match) kept
   for the thermometer's DR3 photometry.

**D0 went (2026-12-02):** the check's problems empty; the pre-cut 2 784 066 (the "~10⁶" below was a pre-release
estimate: DR3's list holds 2.71 × 10⁶ in the same G range, so DR4's count is the same cut, +2.8 %); 206 601 quiet
(the share kept; rerun at `QUIET_SHARE` 0.09 if the instrument fit is too noisy); `precut_no_dr3` 7 012 (0.25 %);
`no_epochs_list` 0; every extract summary present.

**Go/no-go D0:** the check's problems empty; `merge/summary.json` read: the pre-cut count near 10⁶, the quiet stars near
3 × 10⁵ (else rerun the extract with another `QUIET_SHARE`), `precut_no_dr3` (stars without a DR3 match, which the
thermometer cannot serve with DR3's photometry) a few per cent at most, `no_epochs_list` small; every extract summary
present. Then study 83 reads the mirror's outputs (its paths set to `dr4-mirror-v0/…`, the batch count 256). Checklist
§1–§3 ticked.

**Reading the mirror by source_id (pyia, built 2026-12-03):** `gaia_mirror.ids_by_region` puts each
source in its DR4 cell from its id (pyia's table of the 1 788 cells, no listing), and `files_with_ids` bisects a
cell's files on their footers' source_id ranges, so `read_region` with ids, `read_ids` and `mirror-match` open only the
files that hold the stars. rusty's pyarrow 19.0.1 has **no zstd** (checked 2026-12-03), so pyia's own reader cannot
read the mirror there: we use pyia for where (footers are not compressed) and `parquet_reader`'s choice for what.
GaiaSource is on the mirror (`/mnt/home/gaia/ceph/dr4/GaiaSource`, seen 2026-12-03) and is zstd too (every column of
`region=000/sector_001/GaiaSource_000_001_001.parquet`), so the same split applies to it. A pyarrow with zstd in the
cluster's environment (PyPI's wheels have it; Alexandre's call) would let pyia read everything itself.
Gains: large for tables with many files a cell (the epochs); for study 111 small (its 8 775 stars fall in 1 273 of the
1 788 cells, ~one file a cell). Not affected: the thermometer and the clean-up (they read our own files, not the
mirror). **Assumed, to check on the mirror:** within a cell the files are sorted by source_id and do not overlap
(DR4's data model, pyia's premise); if not, the bisection misses rows silently. A one-cell check (every file's footer
range, in name order) is the test, to plan as a small task before the next extract.

### D1. The data's statistics and the instrument (genx, CPU, minutes to hours)

The campaign, planned **after** the mirror's extraction (D0; its arrays are sized from the extracted ids and batches):
```bash
asl software update --machine rusty --project gaia-asteroseismology
gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty
gaia-seismo-jobs submit dr4-campaign-v0 --context --resources
```
12 jobs, 393 tasks at DR4's 2.78 × 10⁶ stars (the dust prior and the 2MASS match moved to `dr4-early-v0`, run ahead);
the CPU stages under two hours once running (clean, quiet, instrument, metallicity, thermometer). It reads the late
step's `ap-merge/precut.npz` and scan law, the early run's dust and match, and study 105's photometry: plan it only once
all three are on ceph. **Go/no-go D1:** the instrument's jitter j(G) and outlier rate against the
simulator's (register F1–F3; study 63's range 10⁻⁴–3 × 10⁻³); the number of G epochs per star against study 79's
prediction; the metallicity validation's offsets and pulls (T1.17); the thermometer's failures counted. A jitter far
above the head's training σ is §5's case I2.

### D2. The pilot on the grid (≤ 900 stars at S/N ≥ 1, A100s; changed 2026-12-02)

**Decided 2026-12-02 by Alexandre:** the first look runs the grid on the bright stars only (S/N ≥ 3), while the faint
stars' coverage failure is unexplained (A66: background and Laplace ruled out, the template control fails too) and
sbc-v0 has not run. The campaign's NPE pilot, stars, rung1 and merge1 were cancelled before they started (r4); the
stage is its own run, `dr4-bright-grid-v0` (study 83, `DR4_CAMPAIGN_STEP=bright`): `pilot` (S/N ≥ 1 in study 55's
two top bands, 1–3 and ≥ 3, at most 150 in each of the six epoch × S/N cells, inside T1's band by the thermometer:
≤ 900 stars; the 1–3 band added after sbc-v0's reading, the same day), `stars` (the grid, the fixed blend prior, 90
A100 tasks of 10 stars, 4 h), `merge`. Worst case 360 A100-h, expected ~75, ~5–6 h of wall time at 16 GPUs. Planned again for `dr4-thermometer-v2`'s summary (re-plan for the band to 3.4 first); submit once the campaign's `instrument` and that run are done:
```bash
gaia-seismo-jobs submit dr4-bright-grid-v0 --context --resources
```
**The thermometer without GSP-Phot** (decided 2026-12-02 by Alexandre): on DR4's band stars GSP-Phot reads 0.24 dex
above GSP-Spec (0.26 dex scatter) and piles at +0.8; 787 079 of the band's 787 170 stars (top at 3.2) have a GSP-Spec [M/H], the
share with clean flags read from the new summary's `feh_source`. The ladder keeps clean GSP-Spec; every other star is
fitted at the population's −0.2 ± 0.3. The campaign's thermometer (r3, r4; GSP-Phot in) is cancelled and replaced by
its own run, `dr4-thermometer-v1`, now `-v2` (study 83, `DR4_CAMPAIGN_STEP=thermometer`: v2 adds its own metallicity validation first; thermometer, thermo-summary, slim;
~1.5 h). The bright pilot and the law read `dr4-thermometer-v2/thermo-summary/thermometer.npz` (v1's found no clean GSP-Spec star, finding 9); the book its `slim/`.
The bright run was re-planned for that path (its first submission, held, cancelled). Not a selection on GSP-Spec: its
flags depend on T_eff, log g and S/N, and a cut would enter the population fit's selection; the prior keeps the stars.

**Release sbc-v0 before it** (its 10 held tasks, job 7589545; ~2.5 A100-h; it answers the faint-star question):
`scontrol release 7589545` on rusty, Alexandre's step. reference-floor-v0's held jobs (7589171–7589173) after it. Not
decided: NPE-IS on the same stars beside the grid (~1 A100-h, the network's first real-data check against the grid).
**Go/no-go D2:** the grid's outputs: each star's posterior on the grid's cells converged within `max_minutes` (the
stars stopped by the 15-minute cap counted, by cell); the failed stars; the posterior predictive
checks' failure rate; the capture flag's rate against A61's; a list of surprises written in a notebook chapter before
anything larger is planned.

**The held-out sky stays unread (Alexandre, 2026-12-02 and 03).** The held-out stars are two regions of the sky, pole to
pole, not a random share (`held_out_sky.held_out_by_sky`, from each star's source_id):
- **the lune**, ecliptic longitude 96°–168°: the network's test lune (132°–168°, which it never trained on) grown west
  to 72°, because alone it held only 3.7 % of T1's band; at 72° it holds 10.0 %, all on the anticentre side;
- **the bulge wedge**, 9° on the Galactic centre, 262.3°–271.3° (8.5 % of the band, 73 656 stars; the two patches 18.4 %): a sealed test where most of
  the stars are and where crowding and blends, extinction, sparse sampling near the ecliptic and a metal-rich, old
  population would show a failure the outer disc cannot.

A share spread over the sky would share with its neighbours in the fit everything that varies across it (the
scanning law, the jitter's map, crowding, blends). The bright run's pilot leaves the held-out stars out altogether
(`pilot-select --hold-out-sky test`): they are neither measured nor fitted until the unveil, which needs a pilot and
grid run of their own before D2b's predictive can score them (nothing in the stage learns from other stars, so running
them later changes nothing). What can leak is our own reading: a model change made after looking at them (a
tempering, the blend prior, a cut, a new term). So
**every look at the pilot and every decision taken from it uses the stars outside the held-out sky only**: the D2
surprises, the PPC rates, the figures, the notebook chapter. The held-out stars are scored once, by D2b's
`population-predictive --hold-out-sky test` on their own run (each patch also reported apart, `patches` and
`calibration.lune`, `calibration.bulge`), after the model is frozen, and the score is reported whatever it says. A decision taken after
the held-out score has been seen is written as such in the notebook, and the next campaign's score is the clean one.
Cross-validation outside the held-out sky (study 106: eight folds of balanced patches, study 130; until 2026-12-06
eight sectors of 36°) is free to be looked at: it never touches the held-out
stars. NPE's held-out score is clean only on the network's own 36° lune (`--hold-out-sky network-test`): the rest
was in its training sky. A held-out pilot drawn like the bright one (at most 150 stars a cell) holds a few dozen
stars a patch: the sealed scores are thin until D4.

**The grid after the bright pilot (audit A1, A2, built 2026-12-03).** Grid runs planned after the next `asl software
update` store each cell's amplitude estimate and s profile and each draw's amplitude (so the population fit can add the
amplitude relation, a selection on the amplitude or a prior on s without rerunning), and the settled rule no longer
stops a seed's cell short of its resolution. `dr4-bright-grid-v0` was submitted before them and ran without: its
cells read NaN there, and narrow seeded peaks on its bright stars may be up to ~0.5 nat short. v0 was stopped at 142
stars (2026-12-03, 14:35 UTC), and the hold on software updates is lifted; `dr4-bright-grid-v1` is the first grid run
with A1/A2. Its cells carry ~41 bytes stored against ~22 (Â, σ_Â and a 9-node s profile), so its memory and storage
are sized on the current `main`, not on v0's code.

**The checks after the bright run's `merge`** (built 2026-12-02; Alexandre submits, plan on rusty):
```bash
gaia-seismo-jobs plan studies/107_dr4_star_checks.py --machine rusty
gaia-seismo-jobs submit dr4-star-checks-v0 --context --resources
```
Study 107 fills the stage's PPC columns from what it stored, without rerunning it (`star-checks`, T1.15 (f)): per star
four posterior draws; the model's covariance of its rows at each; the outlier rows set aside, the rest whitened, the
blend and offset columns fitted out; then χ², periodogram power beyond and inside 50 d, and the outlier count, each a
posterior predictive p-value. 30 genx tasks + a merge, ~10 CPU-h expected, 60 worst. Its `merge/summary.json` gives
the share below p = 0.01 and 0.05 over the stars outside the held-out sky (expected 1 % and 5 %): the "PPC failure rate" above.
Each rate twice: on all epochs, and outside DR4's common windows (`_clean`, `observations.common_dimming.in_common_windows`;
the bright pilot kept those epochs). Read the `_clean` rate as the model's; the difference is the instrument's. It is
not a dimming detector: a planted 45 ppt dimming on a simulated star was absorbed by the model's slow terms (log Z −2.4 nat,
ν_max unchanged) and neither reading flagged it.
Not yet calibrated by injected misspecification (A44), so a clean rate means less than it will.

Then, with D2b's inputs (the bright run's `merge` and the thermometer study 84 reads):
```bash
gaia-seismo-jobs plan studies/106_dr4_cross_validation.py --machine rusty
gaia-seismo-jobs submit dr4-cv-v0 --context --resources
```
Study 106: cross-validation of the law by eight sectors of the sky outside the held-out sky (`population-fit --fold
k/8`, `population-predictive --fold k/8`, `population-cv`), for the baseline and the contamination model: 32 A100 tasks
of minutes and 2 genx tasks, 34 jobs (submit it alone, under the 50-job limit), ~2–4 A100-h expected, 64 worst. Read `cv/cv.json` and
`cv-contam/cv.json`: the summed log scores rank the two models, and `calibration.informative`, the coverage of each
star's measured ν_max against the law's prediction from its (ℓ̂, τ̂, φ̂), widened by the measurement (r < 1 only:
the prediction is about 0.12 dex wide, so this sees errors at that level).

**The per-star stage's route (P2, 2026-12-01):** study 83's `stars` stage runs production's route as the rehearsal v1
does (study 62's network, NPE-IS at 4 096 draws, the thermometer's (ℓ, τ) as the network's context, k̂ flagging), then
`rung1` (16 384 draws on the flagged and failed) and `merge1`: 405 tasks, ~15 A100-h expected, 200 at worst (1-hour
tasks). **Blend prior:** the audit's F6 adds `star-stage --blend-prior` ("physical" costs 1.9–3.5× a likelihood call,
"fixed" is the likelihood the rehearsal and the gold sample validated). Until Alexandre decides, the campaign must state
it explicitly; check study 83's stage options before planning.

### D2b. The law from the pilot, and the result book (after `merge1`)
```bash
gaia-seismo-jobs plan studies/84_dr4_law.py --machine rusty
gaia-seismo-jobs submit dr4-law-v0 --context --resources
```
Nine GPU tasks (the fit, no selection term, contamination, four G bins, two held-out checks; the held-out stars those
in the network's test lune, `hold_out_sky: "test"`): worst case 36 A100-h, expected a few. Fetch `dr4-campaign-v0` (`pilot/`, `instrument/`, `merge1/`,
`thermo-summary/`) and `dr4-law-v0`, then on the laptop:
```bash
python studies/85_dr4_book.py
cd notes/dr4_book && latexmk -pdf dr4_book.tex
```
The book (figures dr01–dr07, numbers `drb`) was built on the rehearsal's pilot r2 the night before (`--dry`, after
study 84's dry run `run(dry=True)`, local): the same code, the same figures. **Go/no-go D2b:** the fit converged; no G bin
more than 2 of its error from the brightest (else the faint bins are left out of the law, A49); the held-out scores of the
two models. `predictive.json` also carries `calibration` (the same reading as study 106's): read it once, after the model
is frozen, and report it whatever it says.

### D1b. Thermometer v4: T_eff and [M/H] from the spectra (study 83; T1.23; built 2026-12-03)

The RVS/XP labels (Andy Casey's χ² fits; `dr4-rvsxp-labels-v0`) are T1's temperature and metallicity. Each usable star's
T_eff (σ 30 K) is taken from them alone; the photometry gives A₀ and L at each T_eff (no feedback from Gaia's colours,
which the labels already used); [M/H] from them (σ 1.2 × reported, ≥ 0.03 dex). Stars without usable labels (~0.4 %)
keep v3's fit (`teff_source` 0). The error model: study 121 (`python studies/121_rvsxp_error_model.py`, local copies).
The scale: register H3.

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
DR4_CAMPAIGN_STEP=thermometer-v4 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-thermometer-v4 --context --resources
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| thermometer | 4 | gen, rome (whole node) | 128 CPUs (128 workers), 500 GB, 1.5 h | — | 4 shards (~200 MB) |
| thermo-summary | 1 | genx | 1 CPU, 8 GB, 20 min | thermometer | thermometer.npz, summary.json |
| slim | 1 | genx | 1 CPU, 8 GB, 20 min | thermo-summary | the slim copy (~150 MB, to fetch) |

Worst 769 core-hours; expected ~600 (v3: 69 min a node; v4's fits cost the same). gen's per-user cap runs two rome nodes
at a time, so ~2.5 h of wall time. **Go/no-go:** `summary.json`'s `teff_source` (≈ 99.6 % spectra among the fitted),
the median σ_τ (~0.0032 dex, 30 K at 4 000 K), and the HR diagram (the DR4 book's dr38) against v3's. Then every reader
moves to v4: T1's band and domain (the candidate list, the next pilot), the blend prior's inputs, the EM loop's
population centres, the population fit's covariances (`exponent_fit.measurements_from_thermometer`).

### D1c. Thermometer v5: L from K_s given the spectra (study 83; T1.24; built 2026-12-04)

T_eff, log g, [M/H] and the extinction from the RVS/XP labels (A₀ = 3.1 E(B − V), σ_A = max(3.1 σ_E,rep, 0.05 A₀),
study 123), ℓ from K_s and the parallax through MARCS's BC_K and A_K (the model book's "From the spectra's labels"); no
fit, G, BP, RP not used (the labels used them). MARCS's holes at low log g: the nearest log g's tables, flagged `filled`.
Stars without usable labels: status 7, out of T1. Needs the code on rusty (commit, then the update).

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
DR4_CAMPAIGN_STEP=thermometer-v5 gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-thermometer-v5 --context --resources
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-thermometer-v5/slim data/runs/dr4-thermometer-v5/
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| thermometer | 1 | genx | 1 CPU, 16 GB, 30 min | — | 1 shard (~250 MB) |
| thermo-summary | 1 | genx | 1 CPU, 8 GB, 20 min | thermometer | thermometer.npz, summary.json |
| slim | 1 | genx | 1 CPU, 8 GB, 20 min | thermo-summary | the slim copy (~170 MB, to fetch) |

Worst 1.2 core-hours; the work itself ~1 min (21 µs a star on the laptop). **Go/no-go:** `summary.json`: fitted ≈ v4's
spectra stars (~2.6 × 10⁶), `no_labels` ≈ 2.5 × 10⁴, `failed` ~0; `filled` a few per cent, almost none in T1's band;
the HR diagram on v5's own (T_eff, ℓ) as clean as the spectra's T_eff on v4's L; the clump (study 123 rerun on v5's own ℓ)
as predicted. Then every reader moves to v5. **Open** (study 123): the clump's peak rises as the parallax falls (1.76
above 1 mas, 1.93 at 0.2–0.3 mas, at A₀ < 0.5): the zero point (register C2) or the magnitude limit, for every version.

### D5. The giants' own white noise (study 124; T1.25; built 2026-12-04)

Every T1 candidate in the network pilot's clean files (`dr4-npe-pilot-v0/clean-list`, the widened windows), in T1's
band by thermometer v4: its pairs 106.5 and 253.5 minutes apart (`short-lag`, 32 genx tasks of 8 files), then the
white noise beyond the reported σ by G × colour at both lags and at zero lag, beside the jitter applied
(`short-lag-summary`). Needs the code on rusty (commit, then the update).

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-short-lag-v0 --context --resources
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-short-lag-v0/summary data/runs/dr4-short-lag-v0/
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| short-lag | 32 | genx | 1 CPU, 8 GB, 1 h | — | 32 shards of pairs (~10–20 MB each) |
| summary | 1 | genx | 1 CPU, 16 GB, 2 h | short-lag | short_lag.npz (the table), summary.json (to fetch, < 1 MB) |

Worst 34 core-hours; expected a few (8 clean files a task, ~10⁵ stars). **Go/no-go:** the pairs' outlier share ~1 %
in every bin; j(0) per bin against the applied jitter; then `figures(summary_dir)` (gwn02) and a jitter recalibration
proposed where they differ.

**The pairs v1** (`dr4-short-lag-v2`, design `giants_noise_v2.md` step 2): the same pairs, each with its two epochs'
own σ, time, scan angle, flag and transit id. Needs step 1's commit pushed (the task writes the new columns only from
it); plan on the submitting machine.

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && STUDY124_RUN=pairs-v1 gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && gaia-seismo-jobs submit dr4-short-lag-v2 --context --resources
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-short-lag-v2/short-lag rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-short-lag-v2/summary data/runs/dr4-short-lag-v2/
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| short-lag | 32 | genx | 1 CPU, 8 GB, 1.5 h | — | 32 shards (~80 MB each, ~2.6 GB in all) |
| summary | 1 | genx | 1 CPU, 16 GB, 2 h | short-lag | short_lag.npz, summary.json (< 1 MB) |

Worst 50 core-hours; all 32 tasks run at once on genx (well under its 50 jobs and 256 cores), so about an hour of wall
time. **Go/no-go:** every shard has the `short_sigma1` … columns; the summary's table matches giants-v1's where T1's band
agrees (v5 here, v4 in v0); then step 3's checks locally.

**The floor** (2026-12-04, after the table): the bright run's instrument with the giants' white noise as a floor.

```bash
STUDY124_RUN=instrument gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-instrument-giants-v0 --context --resources
```

**v1, the held-out sky kept out** (v0, above, retired: its table included the held-out sky): the same command now
plans `dr4-instrument-giants-v1`, a summary from v0's shards without the held-out stars and refitted by sky fold (16 GB,
up to 6 h: 1 + 8 fits of ~26 min), then the instrument file (4 GB, 15 min).

```bash
gaia-seismo-jobs submit dr4-instrument-giants-v1 --context --resources
```

The next star stage (grid or NPE-IS) takes `--instrument dr4-instrument-giants-v1/instrument/instrument.npz`. Go/no-go:
`summary.json`'s `held_out_dropped` (~18 % of the stars) and the folds' relative departure from the full table (small
in the bins that matter: the red ones).

**The calibrated error table** (T1.25 (e), built 2026-12-04): from the same shards without the held-out sky, each
(G, colour) bin's per-epoch variance in five cells of reported σ at zero lag, and per bin the line s σ² + j² through
them (`short-lag-errors`); cross-validated over the 8 sky sectors then in use (the left-out sector's short-lag pulls, unit width
where the model is right); then the instrument file with it (`instrument-errors`: every star's noise s σ² + (j e^η)²).

```bash
STUDY124_RUN=errors gaia-seismo-jobs plan studies/124_giants_white_noise.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-instrument-errors-v0 --context --resources
```

**Submitted** (Alexandre, 2026-12-04 16:01, on 589601e; receipt 66b19b43). 2 genx jobs (16 GB, 3 h; then 4 GB,
15 min), worst 3.25 core-hours. **Go/no-go:** `summary.json`'s pull widths over
the folds (median ~1, 5–95 % within ~0.9–1.1) and the scales by colour (blue < 1, red > 1). Then the Kepler/TESS
calibration once with floor v1 and once with this file: how much the error model moves ν_max.

**The AF window class per epoch** (2026-12-10; DR4 book `sec:drb_g13`, register A10): DR4 reads stars near G ≈ 13 in two window classes, and the fainter class (`transit_acq_flags` bit 4) reads 1.0–1.7 ppt fainter: the G ≈ 13 group of noisy calibration stars left after the hot cut. The reader now keeps the 3-bit field as the row column `af_window` (int8, `(transit_acq_flags >> 4) & 7`, the same on a transit's G, BP and RP rows); the clean-up and the clean files keep it, and `quiet-epochs` writes it as `window` (−1 for padding) beside `fov`. **Files cleaned before 2026-12-10 lack it**: for the noise model to use it as a regressor, `epochs-to-clean` must be rerun on the quiet sample and `quiet-epochs` rebuilt: the run `dr4-quiet-window-v1` (study 124, `STUDY124_RUN=quiet-window`; planned 2026-12-10, status table). Go/no-go once rebuilt: `quiet-epochs`' counts' `with_window` equals `stars`, and bit 4's share by G rises from ~0 at 12.7 to ~0.9 at 13.1.

### D6. One-sided dimming (study 125; T1.26; built 2026-12-04)

Every T1 candidate in the network pilot's clean files, in T1's band by thermometer v5: the one-sided-dimming statistic and
flag (`dip-flags`, 32 genx tasks of 8 files), then `dips.npz` and the counts beside the mirror's (`dip-flags-summary`).
Needs the code on rusty (commit, then the update).

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
gaia-seismo-jobs plan studies/125_one_sided_dimming.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-dip-flags-v0 --context --resources
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/dr4-dip-flags-v0/summary data/runs/dr4-dip-flags-v0/
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| dip-flags | 32 | genx | 1 CPU, 8 GB, 1 h | — | 32 shards, one row a star (~1 MB each) |
| summary | 1 | genx | 1 CPU, 8 GB, 20 min | dip-flags | dips.npz (~30 MB), summary.json (to fetch) |

Worst 32 core-hours; expected a few. **Go/no-go:** the clear and candidate counts against the mirror's; the clear
stars' light curves looked at.

### D7. Calibration against Kepler and TESS (study 127; built 2026-12-04)

The giants Kepler and TESS measured (Yu et al. 2018, 2020; Hon et al. 2021), matched to DR4's pre-cut list by position
within 2″, up to 30 Kepler and 30 TESS stars per ν_max bin (0.1–1, 1–3, 3–5, 5–10, 10–20 µHz; Yu 2020's value where both
give one), never in the held-out sky; then the grid pilot's per-star fit unchanged (§D2d) on them, with the giants'
instrument (study 124: on the bright run's file the red giants' missing white noise would be measured, not the
calibration). `pilot-select --source-ids` takes the named stars. The comparison: δ = log₁₀(ours / theirs) per star, and
per bin the median bias, the scatter, and the share inside our 68 % interval widened by their error (68 % if
calibrated); figure kc01.

The fetch (Alexandre, once; only KIC and TIC numbers go to VizieR and MAST), then the match on the laptop:
```bash
python studies/127_kepler_tess_calibration.py --fetch
```
```bash
python studies/127_kepler_tess_calibration.py --match
```
Once `dr4-instrument-giants-v1` (the floor without the held-out sky) has finished, on the laptop after the push (the ids are
local files):
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
gaia-seismo-jobs plan studies/127_kepler_tess_calibration.py --machine rusty
```
```bash
gaia-seismo-jobs submit kepler-tess-calibration-v1 --context --resources
```
```bash
cd /Users/aadam/Projects/gaia-asteroseismology && rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/kepler-tess-calibration-v1/merge data/runs/kepler-tess-calibration-v1/
```
```bash
python studies/127_kepler_tess_calibration.py --read
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| pilot | 1 | genx | 1 CPU, 16 GB, 3 h | — | pilot.h5 (~2 MB) |
| stars | 53 | gpu, a100-80gb | 1 GPU, 1 CPU, 64 GB, 3 h (stops at 165 min) | pilot | 53 shards |
| merge | 1 | genx | 1 CPU, 16 GB, 30 min | stars | stars.h5 (~70 MB, to fetch) |

Worst 159 A100-hours, ≤ 105 by the star budget (210 × 30 min); 16 GPUs at once, ~9 h of wall time; ~60 files on ceph.
**Go/no-go:** the bias and coverage per bin, Kepler and TESS apart; most stars stop at their budget, so ν_max is read
from the cells (`star_stage.summaries`).

### D2d. The grid pilot: DR4's informative stars by the grid (study 83; built 2026-12-03)

On DR4 S/N ≥ 3 is not high (the candidates' median is 3.7); the pilot takes S/N 3–10 and ≥ 10 in the three sampling
cells, 50 a cell, 300 stars in T1's band by thermometer v3, and runs the grid on each under `t1-dr4` (the retrained
networks' prior: these posteriors are the benchmark their NPE-IS is scored against, star by star). A star's budget is
30 min in all (`--star-minutes`; v0's 15 min a reference grid let stars run 54 min), 64 GB (one DR4 star peaks at ~28 GB).
**The band by thermometer v3** (done; 2026-12-04, Alexandre: no task holds a core waiting for another run): the S/N and the sampling cells do not depend on the thermometer, and the few stars v4 puts outside T1's band are set aside when the run is read.

```bash
DR4_CAMPAIGN_STEP=grid-pilot gaia-seismo-jobs plan studies/83_dr4_campaign.py --machine rusty
```
```bash
gaia-seismo-jobs submit dr4-grid-pilot-v0 --context --resources
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| pilot | 1 | genx | 1 CPU, 16 GB, 3 h | — | pilot.h5 (~2 MB), candidates.npz |
| stars | 75 | gpu, a100-80gb | 1 GPU, 1 CPU, 64 GB, 3 h (stops at 165 min) | pilot | 75 shards |
| merge | 1 | genx | 1 CPU, 16 GB, 30 min | stars | stars.h5 (~100 MB, to fetch) |

Worst 225 A100-hours (75 × 3 h), ≤ 150 by the star budget, expected ~100; 16 GPUs at once, ~10 h of wall time.
**Go/no-go:** the stars settled or at their budget (`settled`, `hit_time`), the cells' count, ν_max against the scaling
relation with v4's (ℓ, τ); then the same stars through NPE-IS with study 119's networks (`star-stage --prior t1-dr4`).

### D2c. The networks retrained for DR4 (study 119; T1.22; built 2026-12-03)

What defines the two networks (inputs, prior, training stream, architecture, training) is enshrined in one place: the
model book's Section "T1's two networks: the configuration" (Table B6.1), and in code study 119's `NETWORK`, `TRAIN` and
the preset `calibrated_v3`. Any change is a new run name and the table updated in the same commit. **The prior** has its
own single definition, `stars/seismic_prior.py` (the model book's Section "The prior, in one place", B7.3): versions
`t1-v1` (every run before 2026-12-03, still every task's default) and `t1-dr4` (these networks). The training
(`train-posterior`/`training-set --prior`) and the per-star stage (`star-stage --prior`: the grid's ranges, its LSP
integral, NPE-IS's box) read the same version; a run that mixes them is wrong.

Why (the network's pilot, study 118): 94 % of DR4's bright stars flagged; the network read L and T_eff (no information
on θ in training, off its range on DR4), trained on errors ~2.3 ppt against DR4's ~0.9 ppt (0.5 reported, 0.7 jitter),
and without the scan-angle floor DR4's quiet stars show (study 109). What changed: the star token reads log n alone;
the band flags out; the periodogram's 8 peaks in; the v3 stream (errors × 0.15–1.2; every star's instrumental ψ
harmonics, τ = 0 / 0.3 / 1 / 3 / 10 ppt at 0.703 / 0.229 / 0.061 / 0.005 / 0.002, beside its physical blend); **the
frequency range** (T1's domain reaches log L 2.0 since 2026-12-02: DR4's candidates' scaling ν_max to ~16 µHz at the 99th
percentile, 24–38 % above the old 5.8 µHz core edge, with measured excess S/N 1.4–2.2 there, 74–96 % above 1): ν_c's core
from periods of 0.5 d (2 d⁻¹, 23 µHz, the stage's `X_RANGE` top) and the periodogram to 2.4 d⁻¹ in 8192 points, the same
step; its cost (~0.6 ms a star a worker, ~18 % of a worker's stars) taken by 32 loaders instead of 24; **the LSP's edge**
(A61's decision): under OGLE's sequence-D scaling 38 % of the candidates have LSPs below the old 300 d edge, where the
oscillation term takes them 5–7× more often; `t1-dr4`'s LSP runs from 30 d with P_L ≥ clip(10/ν_c, 30, 1000 d), the
stage's prior normalized at each ν_c (the grid's log K now per cell, `LSPMarginal.log_k_at`). Kept:
study 95 v1's recipe (focused noise draw, σ₀ 10⁻⁵, 5 × 10⁵ steps, study 62's architecture), the LSP prior's ranges.

```bash
cd /Users/aadam/Projects/gaia-asteroseismology && asl software update --machine rusty --project gaia-asteroseismology
```
```bash
gaia-seismo-jobs plan studies/119_network_dr4.py --machine rusty
```
```bash
gaia-seismo-jobs submit network-dr4-v0 --context --resources
```

| job | tasks | where | per task | after | writes |
|---|---|---|---|---|---|
| library | 1 | genx | 1 CPU, 8 GB, 30 min | — | library/ (~100 MB) |
| validation | 10 | genx | 1 CPU, 8 GB, 30 min | library | validation/shard_<i> (~40 MB each) |
| unguided | 1 | gpu, a100-80gb | 1 GPU, 33 CPUs (32 loaders), 64 GB, 24 h | library, validation | unguided/model_00 (~1.3 GB, ~50 files) and model_00.eqx |
| conditioned | 1 | gpu, a100-80gb | 1 GPU, 33 CPUs, 64 GB, 24 h | library, validation | conditioned/model_00 (~1.3 GB) and model_00.eqx |

Worst case 48 A100-h and 1 590 CPU-h; expected ~6 h a training, both at once (~12 A100-h, ~400 CPU-h); ~3 GB, ~120
files on ceph. Each stops itself at 23 h with a checkpoint (`--partial-ok`); `resubmit` continues one that did not end.
**Go/no-go:** each checkpoint's `validation.json` (loss by noise level) and the wait share in `done/0.json` (above ~20 %:
more loaders next time). Then T1.22 (e): a rehearsal of bright stars, then the network's pilot again on the new networks.

### D3–D5

D3 the Δν anchors on the rich-epoch, low-ν_max stars; D4 a population pilot (~10⁴ stars: needs the vectorized
population fit, the final selection as a run, a population sample); D5 scale, sized from D2–D4, with a written budget
and Alexandre's go. Design §4.

**The law by G bins, brightest first (proposed 2026-12-01, A49 decisions; to be settled by the rehearsal).** Every
population fit is repeated on equal-count bins in G (`population-fit --g-bin k/n`, 1 the brightest; cut on G, never on
S/N, which would select on ν_max). Start the law from the bright bins, with the most reliable per-star method there;
add a fainter bin only where the rehearsal showed it calibrated and where its law agrees with the bright bins' (each
budget parameter's difference within 2 of its error). A trend with G means the faint stars pull the law; one bin away
from the rest, outliers. Why: the faint stars carry most of the information (A54) and the template is biased there
(A66, study 93 v1), and a per-star bias adds over stars while the error falls as 1/√N.

## 5. Contingencies

Each row: what we see, the first check, what to do, who decides. "Stop" means: nothing new submitted until it is
understood and written here.

### Data and archive (D0)

| # | symptom | first check | action | decides |
|---|---|---|---|---|
| A1 | `--check` fails: a table or column not found | DR4's final data model against the draft (register A6, D1, D2) | rename in `observations/gaia_archive.py` / study 81, commit, push, update, `--check` again; nothing fetched before it passes | Claude fixes, Alexandre runs |
| A2 | the archive slow, timing out or refusing (release-day load) | the archive's status page; the slice that failed | every fetch resumes where it stopped: wait and rerun; fewer `--parts`; quiet stars first (they need only study 81); `--pixel-counts` if the sky-wide count times out | Alexandre |
| A3 | the reader raises on a flag column (A1/A2 guards) | the final model's flag columns and widths | update `RELEASES`, `DR4_FLAG_COLUMNS`, `FLAG_MAP` (`observations/gaia_epochs.py`); a reassigned bit does **not** raise: compare bit meanings by hand | Claude |
| A4 | many DR3 stars unmatched or ambiguous in `dr3_neighbourhood` | the identity summary's counts by G and sky | ambiguous ones stay out (never guessed, register D1); if a large share, look at `probable_match` against separation and ΔG before relaxing anything | Alexandre |
| A5 | DR4's photometric zero points or passbands not available | DR4's documentation | conversions raise (B1, B2) by design; the thermometer uses DR3's G, BP, RP from the list (B6), so it runs on day one | — |
| A6 | the pre-cut count far from 10⁶ | `precut.npz` counts against study 50's | the zero point stated (`ZERO_POINT`, register C2) and DR4's parallax errors; resize the epoch fetch and the campaign's arrays (they are sized from the ids) | Alexandre |
| A7 | the epoch fetch would take days | the measured seconds a DataLink call (anonymous: 50 sources a call, register A7) | log in to the archive (5000 a call); fetch the pilot's cells first (`pilot-select` needs only their clean files) | Alexandre |
| A8 | the mirror check fails: a column missing, or file names without a HEALPix range | `check.json`: each table's columns and first and last names | rename in `tasks/dr4_mirror.py` (`SOURCE_COLUMNS`, …) or adapt `observations/gaia_mirror.py` (`healpix_range`, `read_table`), commit, push, update, check again; the archive path (studies 81, 82) as the fallback | Claude fixes, Alexandre runs |
| A9 | extract tasks hit their time or memory limit | a task's log and summary; the check's file sizes | resubmit (a task whose summary exists is skipped) with larger limits, or more tasks (`GAIA_DR4_MIRROR_TASKS`, then the merge's `from_count` follows) | Alexandre |

### Instrument and data statistics (D1)

| # | symptom | first check | action | decides |
|---|---|---|---|---|
| I1 | `instrument-fit` fails or its fit is poor | the quiet stars' count (≥ 30 G epochs each) and its residuals by G | more quiet stars (raise `QUIET_TARGET`); the fit's G bins; never fall back to the neutral model (guarded, F1) | Claude |
| I2 | jitter or outlier rate far above the simulator's | j(G) against study 63; T1.19 (a)'s perturbed-input results (P3) | if k̂ and ν_c held under the perturbation in P3: proceed; if not: the v2 stream's fine-tune (`train-posterior --init-from`, T1.19 (b)) is days, so run D2 with the ladder and record the flag rates | Alexandre |
| I3 | the number of G epochs differs from study 79's prediction | the epoch distribution by sky | the pilot's epoch strata (`PILOT_EPOCH_STRATA`) and T1's ≥ 30 rows (register G1) re-derived; replan the campaign | Claude proposes |
| I4 | the metallicity validation fails (large offsets, pulls ≫ 1) | `metallicity/summary.json` by T_eff | T1.17's ladder: DR3's GSP-Spec, XP, the population's prior; errors inflated by the pull | Alexandre |

### The per-star stage (D2)

| # | symptom | first check | action | decides |
|---|---|---|---|---|
| S1 | many stars flagged (k̂ above threshold) | flag rate by cell against study 89's; the tokens the head sees (`stage_tokens`: σ with the jitter folded in) | rung 1 on the flagged (`--fallback-from`); if most cells flag, **stop**: the head is out of distribution (I2) | Alexandre |
| S2 | tasks hit their time limit | the done markers and the log's seconds a star | resubmit the run (only unfinished indices run; finished ones are skipped by their markers); if the per-star time is above study 87's, **plan again** before resubmitting (`resubmit` rebuilds from the run file on the submitting machine) | Alexandre |
| S3 | GPU out of memory | the log; the batch sizes | smaller `chunk` / draws per batch; the 80 GB constraint kept | Claude |
| S4 | NaN or failed stars | the merge's failed list | rung 1 then nested sampling on them; a pattern (one cell, one G range) is a bug, not noise | Claude |
| S5 | the capture flag far above A61's rate | flagged stars' LSP periods against the 300-day edge | expected for fast LSPs (A61); the contamination term covers the law; note it for the edge's retraining | — |
| S6 | posterior predictive checks fail often | by cell and by S/N | compare with the rehearsal's rate; a model misfit is a notebook chapter before D3 | Alexandre |

### Cluster operations (any stage)

| # | symptom | first check | action |
|---|---|---|---|
| C1 | `submit` or `rsync` seems to hang | the terminal | the gateway's verification code (from home); type it where the command runs |
| C2 | `asl status` shows a run UNSUBMITTED right after submitting | the submit's receipt in the terminal (`state: submitted`) | status lags; do **not** submit again (2026-11-29: a run submitted twice) |
| C3 | a run submitted twice | `asl status` lists two | cancel the newer; finished indices are skipped by their markers either way |
| C4 | a resubmit ran old options | the run file's commit | plan again on the submitting machine, or submit under a new name (2026-11-23) |
| C5 | `QOSMaxCpuPerUserLimit`, the array pending | the partition | a CPU task outside `genx` holds a whole node (2026-11-28: 192 cores for two tasks); fix the partition, replan |
| C6 | over 500 tasks or 50 jobs | the plan's counts | split into runs submitted in turn; merge stages into arrays |
| C7 | a bug found in code a queued run uses | which commits the run's tasks need | fix, push, update between tasks; never edit the installed checkout by hand |
| C8 | JAX compiles for minutes on a CPU node | the task | numpy draws on CPU nodes (2026-11-27: 4–12 min a compilation) |
| C9 | ceph slow or a directory huge | file counts by directory | stop the run creating files; aggregate per task (HDF5, npz) |
| C10 | `submit` stops: "the pull failed at install … Could not restore '…/bin/gaia-seismo'" (2026-12-08, ladder-sim-v0, nothing submitted) | two `submit`s run at once (em-dr4-v2 and ladder-sim-v0, a minute apart): each runs `asl software update`, and the two `pip install -e` in the one environment collided; the package may be left uninstalled, and every job runs `python -m gaia_asteroseismology.tasks` | run `asl software update --machine rusty --project gaia-asteroseismology` alone until it says installed, then submit again; **one `submit` at a time**, each after the previous has printed its receipt; check the other run's jobs with `asl status` (a job started while the package was missing fails at import: replan and resubmit it) |

**Stop rules.** Stop and write before submitting more when: a go/no-go above fails; a run fails in a way not in this
table; a stage's cost is twice its estimate; a number moves a decision of §2.

## 6. Lessons already paid for

- 2026-11-23: a resubmit on rusty ran the previous day's options: plan where you submit.
- 2026-12-03: planning a submitted run again (to raise a time limit) rewrote its `record.json` with no submissions, so `resubmit` found nothing to rerun (`"resubmitted": {}`); the entry was restored from autoslurm's receipt. Until `plan` keeps a record's submissions, copy them back after replanning a submitted run, and check `status` before `resubmit`.
- 2026-11-27: JAX compilation on CPU nodes took 4–12 minutes a call: numpy on CPU nodes.
- 2026-11-28: two 1-core tasks in a whole-node partition held 192 cores: small CPU tasks in `genx`.
- 2026-11-29: four array tasks wrote one shared file (study 92 v0): one output file per task index.
- 2026-11-29: a run submitted twice after `asl status` lagged: trust the submit's receipt.
- 2026-11-29: the gateway's code prompt from home: run cluster commands in a terminal that takes input.

## 7. The drill (before December 2)

Goal: Alexandre and Claude go through the release once with this file alone, and fix it where it fails.

**Part A, a dry run of the chain (Claude, laptop, ~1 h).** The campaign on simulated DR4 files
(`tests/test_dr4_campaign.py`'s fixture: the same entry points, `run(local=True)`), followed step by step from §4,
timing each step and noting every place §4 is wrong or silent. Then the same with faults injected one at a time: a
renamed flag column (A3), a missing scan-law table (guard 8), a neutral instrument (I1), a star with NaN rows (S4).
Each must fail loudly, at the step §5 says, with a message that names the cause.

**Part B, a tabletop (both, ~30 min).** Claude poses scenarios, Alexandre answers from this file alone, the answer is
checked against §5, and every hesitation becomes an edit:
1. 10:30 on December 2, `--check` fails on `gaiadr4.dr3_neighbourhood.probable_match`.
2. The quiet stars' fetch has been running for three hours and is a fifth done.
3. The instrument's jitter at G = 12 is 4 × 10⁻³, above study 63's range.
4. D2's flag rate is 40 % in the sparse cells, 5 % elsewhere.
5. Half of D2's `stars` tasks time out at 4 h.
6. A bug in `star-merge` is found while D2's `stars` tasks are queued.
7. A Claude session asks you to run a command on the cluster you do not recognize.

**Part C, a cluster smoke test (Alexandre, minutes).** `dr4-list-v0` and the campaign planned on the submitting machine
against the estimates (`ESTIMATES`), their resource views read, not submitted; the prerequisites of P5 listed.
