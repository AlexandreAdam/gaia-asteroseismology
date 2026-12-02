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

**The per-star method (production route, not yet validated):** study 62's head (`template-head-lsp-gband-v0`, G only,
7 parameters with the LSP) proposes; importance sampling against the exact likelihood (NPE-IS); k̂ flags bad proposals;
the fallback ladder takes flagged stars (rung 1: 16 384 draws; rung 2 not built; nested sampling last). The grid is a
fallback and a check only: its bias leans the same way on every star (A44, A51). Study 89 (running) scores NPE-IS, S1
and T against 130 nested-sampling references and sets K and the k̂ threshold.

**Key numbers:**

| quantity | value | source |
|---|---|---|
| December list (DR3) | 3.9 × 10⁶ candidates; 2.71 × 10⁶ of them in T1's G range (8–13) | study 50, A34 |
| **DR4's pre-cut (measured 2026-12-02)** | **2 784 066** stars (query cuts 4 833 007); 206 601 quiet; 2.58 × 10⁸ transits (93 a star); median 70 G transits by `phot_g_n_obs`/9 | study 102 |
| T1 after all cuts | ~1.6 × 10⁵ stars (DR3's count) | study 37 |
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

### Where we are (2026-12-02, 13:40 UTC)

| step | run | state |
|---|---|---|
| D0 check | `dr4-mirror-check-v0` | **passed** (7591063) after three fixes: DR4's own layout, polars for zstd, the locked tables left out |
| D0 extraction | `dr4-mirror-v0` | **done**: 256 tasks of ~4 min, merge 1 min. Go D0 (below), with the pre-cut at 2.78 × 10⁶ |
| D0 figures | `dr4-mirror-slim-v0` | done; dr11–dr13, dr25 (the colour–magnitude diagram), dr26 (the new sources' sky) drawn locally |
| new sources | `dr4-new-sources-v0` (study 105) | **done**: every pre-cut star has DR3-system G, BP, RP (2 645 470 from the list, 131 584 read from DR3, 7 012 bridged; DR3 − DR4 offsets −22, −10, −5 mmag in G, BP, RP, scatter 2–5 mmag). Of the 7 012 without ESA's probable match, 7 010 have a DR3 source within 2″ (median 0.32 mas: the same stars, their mean G changed by ~0.4 mag, large-amplitude variables); 2 are new |
| early campaign | `dr4-early-v0` (study 83, `DR4_CAMPAIGN_STEP=early`) | **done**: the dust prior (16 tasks) and the 2MASS match (one task, 63 s for 2.78 × 10⁶ stars; its match rate read from the thermometer's "no K_s" count) |
| locked tables | `Astrophysical_parameters/Ap*`, `Auxiliary/CommandedScanLaw` | **readable** (the owner fixed the permissions, 13:30 UTC) |
| late step | `dr4-mirror-late-v0` (study 102, `GAIA_DR4_MIRROR_STEP=late`, 32e22bb) | **submitted** 13:35 UTC: `ap` 256 tasks, `ap-merge`, `scan-law` |
| older GPU runs | `reference-floor-v0`, `sbc-v0` | 50 pending tasks **held** (`scontrol hold`); release after `merge1` |

**The campaign (14:30 UTC):** `dr4-campaign-v0` submitted; its clean stage failed on 5 + 5 batches (transits outside
the scan law's samples: fixed in 03909fc, dropped and counted as `outside_scan_law`) and its thermometer on MARCS's
tables missing from ceph (copied). Rusty cancels the jobs downstream of a failed one by itself (no `scancel` needed).
Resubmitted as `gs-dr4-campaign-v0-r1`: the clean reruns passed. **The thermometer runs on the old [M/H] rule**
(decided 2026-12-02, option 1): GSP-Phot's [M/H] at its grid's edge (+0.8, ~6 × 10⁴ stars, dr27) still counts as a
measurement in this run. **Do not run `asl software update` until its 100 tasks have finished** (the waiting ones would
take the new rule and mix the shards). Before the law (D2b): rerun the thermometer and its summary with the fix
(`GSPPHOT_MH_EDGE`), and have the law read that one. The pilot's box cut and the stage's (ℓ, τ) context keep the old
values (a few stars at the box's edges at most).

**Next, in order** (steps 1–2 done or running):
1. ~~Check the tables are readable~~ (done).
2. **The late step** (submitted) (study 102, ~30 min): the astrophysical parameters of the pre-cut stars, the scan law, and in
   `ap-merge` the DR3 identity completed by position (`dr3_match` 2, within 1″) and each star's change of mean G between
   the releases (`g_change_dr3`, the bridge's offset removed):
   ```bash
   GAIA_DR4_MIRROR=/mnt/home/gaia/ceph/dr4 GAIA_DR4_MIRROR_STEP=late gaia-seismo-jobs plan studies/102_dr4_mirror.py --machine rusty
   gaia-seismo-jobs submit dr4-mirror-late-v0 --context --resources
   ```
   Go: `ap/ap_summary_*.json`'s `missing_columns` empty (else DR4 renamed an Ap column: map it in `DR4_ALIASES`),
   `ap-merge/summary.json`'s counts per column, the scan law's sample count (~2.9 × 10⁵).
3. **The campaign** (D1, D2): needs the late step's `ap-merge/precut.npz` and `scan-law/scan_law.npz`, the early run's
   dust and match, study 105's photometry. Sized for 2.78 × 10⁶ stars (2026-12-02): 12 jobs, 393 tasks; clean 8 GB
   and 1 h a task, the thermometer 100 tasks. Decisions before planning it: the blend prior (proposed "fixed"), the
   pilot's cut to T1's box, rung 1 above S/N 1, the quiet stars (206 601 kept, or the extract rerun at
   `QUIET_SHARE` 0.09 for ~3 × 10⁵).
4. **Release the held GPU tasks** after the campaign's `merge1`; then **the law** (D2b) and the result book.

**Fetching** is by `rsync` until autoslurm's fetch exists (G1): `rsync -a rusty:/mnt/home/aadam/ceph/gaia-seismo/<run>/<stage>
data/runs/<run>/`. Small summaries can also be read from a task's log (`asl inspect <run> --job <stage> --log`).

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

### D2. The stratified pilot (2 000 stars, A100s)

In the same campaign: `pilot` (2 000 stars in 15 cells of G epochs × S/N), `stars`, `merge`. With the NPE route (P2)
expected ~10 A100-h; with the grid ~170. **Go/no-go D2:** the k̂ flag rate by cell against study 89's; the failed and
flagged stars through the ladder (`star-stage --fallback-from`, `star-merge --over-stage`); the posterior predictive
checks' failure rate; the capture flag's rate against A61's; a list of surprises written in a notebook chapter before
anything larger is planned.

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
Nine GPU tasks (the fit, no selection term, contamination, four G bins, two held-out checks; a tenth of the stars held out
by source_id): worst case 36 A100-h, expected a few. Fetch `dr4-campaign-v0` (`pilot/`, `instrument/`, `merge1/`,
`thermo-summary/`) and `dr4-law-v0`, then on the laptop:
```bash
python studies/85_dr4_book.py
cd notes/dr4_book && latexmk -pdf dr4_book.tex
```
The book (figures dr01–dr07, numbers `drb`) was built on the rehearsal's pilot r2 the night before (`--dry`, after
study 84's dry run `run(dry=True)`, local): the same code, the same figures. **Go/no-go D2b:** the fit converged; no G bin
more than 2 of its error from the brightest (else the faint bins are left out of the law, A49); the held-out scores of the
two models.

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

**Stop rules.** Stop and write before submitting more when: a go/no-go above fails; a run fails in a way not in this
table; a stage's cost is twice its estimate; a number moves a decision of §2.

## 6. Lessons already paid for

- 2026-11-23: a resubmit on rusty ran the previous day's options: plan where you submit.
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
