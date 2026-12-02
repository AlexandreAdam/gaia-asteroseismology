# The runs around DR4's release (written 2026-12-01, the night before)

The order of runs for December 2 and the tests with known truth planned beside them. The runbook
(`design/dr4_runbook.md`) holds the steps' go/no-go and contingencies; this page is the queue. Alexandre plans and
submits every run; Claude prepares and reads.

## Tonight (2026-12-01)

| run | study | what | resources | needs |
|---|---|---|---|---|
| `sbc-v0` | 103 | simulation-based calibration of the per-star posterior: 300 template light curves with every parameter drawn from the grid's own priors, at T1's noise on DR4's epochs, the grid's posterior and the truth's rank in ν_max and Δν (A66's proposal) | 10 A100 tasks × 2 h + 1 genx; worst 20 A100-h, expected ~2.5; ~3 MB on ceph | its code pushed, then `asl software update` (see below) |

**The software update and the queued runs.** `gold-flows-v1` (244 tasks waiting), `reference-floor-v0` (60) and
`network-variants-v2` (4) were queued at the last check (03:06 UTC). The update brings 42429fb (the audit's F6, the
blend prior inside the likelihood) under them. The slow regression suite against the frozen golden numbers says whether
the likelihood with the "fixed" prior is unchanged; if it passes, the update is safe for them.

## Tomorrow (2026-12-02), in order

**GPUs first.** A user holds at most 16 GPUs at once, and the queue already holds `gold-flows-v1` (244 tasks waiting),
`reference-floor-v0` (60) and `sbc-v0` (10), submitted before DR4's stages: Slurm will run them first, and the
campaign's 200 GPU tasks would wait behind them for many hours. Alexandre's call before step 3: hold the older runs'
pending tasks (`scontrol hold`, released after `merge1`), or let them run.

0. **P9**: Alexandre sends the mirror's root path, an `ls` of the five tables' directories and the first lines of one
   file of each; Claude adapts study 102's defaults or reader if needed and pushes. Then one `asl software update`,
   the commit noted (P8); no update while the day's runs are queued.
1. **`dr4-mirror-check-v0`** (study 102, `GAIA_DR4_MIRROR_STEP=check`): 1 genx task, minutes. Go: `check.json`'s
   problems empty; its sizes set the extraction's time and memory.
2. **`dr4-mirror-v0`** (study 102): 3 jobs, 256 one-core genx extract tasks (≤ 50 at once), merge, scan law. Go D0:
   ~10⁶ pre-cut, ~3 × 10⁵ quiet, few stars without a DR3 match (`merge/summary.json`). Book: dr11–dr13.
3. **`dr4-campaign-v0`** (study 83, now reading `dr4-mirror-v0`): 15 jobs, 361 tasks: 43 + 43 clean tasks (6 batches
   each), the instrument, dust, metallicity, infrared, 50 thermometer tasks, the pilot, 100 + 100 one-hour A100 tasks
   (stage and rung 1, blend prior "fixed" stated). Worst 200 A100-h, expected ~15; CPU stages under two hours. Go D1
   (book dr02, dr08–dr10, dr14–dr16, dr24, the HR diagrams) and D2 (dr03, dr04, dr17–dr21, dr23).
4. **`dr4-law-v0`** (study 84) after `merge1`: 9 A100 tasks, worst 36 A100-h. Go D2b: dr22 (converged), dr05–dr07;
   then `python studies/85_dr4_book.py` and the book.

Decisions before step 3 is planned (each changes study 83): the blend prior (proposed: "fixed" in the campaign, the
physical prior as its own A/B run on the pilot's stars after `merge`, or ~500 of them across the cells, at ~3× the
cost: per star Δ log Z, the ν_max posterior, the mass near the scanning law's frequencies, the k̂-flag and capture
rates, then the law from each arm, the high-A_IPD stars apart; study 101 on 300 simulated v2 stars saw no clear gain,
+31 nat of Occam a star, 3.1× the cost, so real data decide; add the count of stars with a false one-point mode under each prior, a spike of weight on
an isolated ν_c far above its neighbours: study 101 saw the no-blend node's outlier EM step by 29 nat over 0.001 dex
on one star in 74, open questions "Steps in the likelihood from the outlier EM"); the pilot cut to T1's (ℓ̂, τ̂) box first
(saves ~2/5 of the GPU, adds a wait on the thermometer); rung 1 for every star above S/N 1 (A54's decision; today only
the flagged).

## Tests with known truth

### The rehearsal at the law's size (`rehearsal-v1-law`, study 66): planned, to submit after DR4's first day

The rehearsal v1 at `SIZE = "law"`: 3 000 simulated giants (about 2 000 kept) and 30 000 quiet stars, the survey →
clean files → instrument → pilot-select → the NPE stage, rung 1 → the law's seven fits and two held-out checks; the fit's
iteration limit raised to 10 000 (A49: pilot r2 stopped at 3 000), the blend prior stated "fixed". 19 jobs, 59 tasks,
worst 110 A100-h (expected ~10 for the stage). No code needed. **What it does not exercise** (each would need code):
the mirror's D0 (it writes the archive's layout), the real thermometer (a stand-in with Gaussian errors), the
stratified pilot (one cell), physical blends (simulated blends are v1's 5 %), v2's per-star error curves and outlier
rates. It answers A49's question at the law's size: is the law recovered, and do the G bins agree, on data whose truth
we know.

### Simulation-based calibration (`sbc-v0`, study 103): tonight

See above. The reading is fixed before the data (study 103's docstring; figure bw01): flat ranks, the inference is
calibrated and study 93's faint failure was the test's priors; ∪-shaped, overconfident; ∩-shaped, conservative; sloped,
biased. A second arm, the production route (NPE-IS under the training prior, the truths drawn from it), is the natural
follow-up once the grid's answer is in.

### The out-of-distribution gold sample (study 104, built 2026-12-01): Kepler giants as Gaia sees them

**Built** (`studies/104_kepler_gold.py`, `simulation/donor_signals.py`, `selection_pool(donors=…, donor_kind=…)`
threaded through `gold-reference` and `production-is`): two runs, `kepler-gold-k-v0` and `kepler-gold-n-v0`, each 3 jobs
and 261 tasks (130 references of ≤ 8 A100-h, 130 arms of ≤ 2 h, a summary): worst 1 300 A100-h each, expected ~150.
The pool at 8 000 draws fills every cell for both kinds (`--cells`); a local run of two stars went through the
references, the summary and the arms for both kinds. **Before submitting**: `data/kepler_gold/donors.npz` (18 MB)
copied by Alexandre to `kepler-gold-input/donors.npz` under the project folder on ceph; and not while DR4's pilot needs
the GPUs (16 a user: these 260 GPU tasks would hold them for a day). The truth of the kepler kind is Yu's ν_max for now.

**Why.** The gold sample (studies 70, 88, 89, 99) draws its stars from the template and the training prior: every
method, the network included, is scored on data like its training data. This sample scores them on real red-giant
variability the template does not describe, with the same cells and arms, so that what changes is only the data.

**The stars.** Two kinds, 130 stars each, in the gold sample's cells (G epochs 0–55–95–∞ × S/N 0–0.1–0.3–1–3–∞, 8 a
cell, 10 for the rich):
- **K**: the 199 luminous Kepler giants' light curves (`data/kepler_luminous`, KEPSEISMIC, ν_max 0.25–9.4 µHz) read at
  DR4's epochs of a sky position (the nearest Kepler point; epochs beyond Kepler's 4 years masked, so a position's 183
  epochs become ≤ 142: the rich cells are filled from the high-cadence positions); truth Yu et al.'s ν_max and Δν.
- **N**: draws of each giant's richer model N (study 72: five radial modes on a comb, two Harvey terms and a slow term,
  fitted to its Kepler spectrum), simulated at every DR4 epoch, no masking; truth model N's ν_c and comb spacing.

Both seen through Gaia's own noise (the self-challenge's `draw_star_data`: per-transit errors from G, the jitter, the
outliers), each star's G chosen so that its S/N lands in its cell (S/N = A/σ(G)); a donor may serve several cells.

**What runs.** The gold sample's references (`gold-reference`, two nested-sampling runs a star on the 27 densities)
and arms (`production-is` at 4 096 and 16 384 draws, the learnt guidance, the flows at 128 steps and their mixture, the
grid), all reading the same stars through one selection (`select_stratified` with the new kind). Scored as study 88
(each method against the reference, by cell) and, new, the reference against the truth (does the likelihood itself
hold out of distribution: the coverage of study 93 and study 103 on the gold cells).

**What must be written.** A signal for each kind with `draw(t, band, rng)` and `truth()` (as
`simulation/richer_truths.py`'s), a `kind` option in `grid_refinement.selection_pool` so that every task rebuilds the
same stars, the option passed through `gold-reference` and `production-is`, and study 104's run and reading. Sized as
gold v3 per kind.

**Open choices** (for Alexandre): the truth of K (Yu's ν_max, or the template's ν_c fitted to the Kepler spectrum,
A60's offset between the two); whether the rich cells may reuse donors heavily; whether N is run at all, or K alone.
