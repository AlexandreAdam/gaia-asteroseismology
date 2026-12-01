# T1: a rehearsal close to production, the head's calibration, and a staged first look at DR4

Drafted 2026-11-28 (template session), for Alexandre's review; nothing here is submitted or decided. Companion to
`design/T1_model_simplification.md` (the decisions and work packages) and lab notebook A63, A64 (what is known, how the
runs in flight are read).

## 0. Three facts that shape the plan

1. **gold-v2 does not test production's per-star method.** Its stars are drawn without an LSP (`TemplatePrior()`), its
   nested-sampling references integrate the template without one, and its arms use study 59's export of
   `template-head-v0` (no LSP, trained on G, BP and RP). Production is the one model (template + LSP in every star, G
   only) with study 62's head (`template-head-lsp-gband-v0`: c and s free, the LSP's three parameters, G only). gold-v2
   was designed as v1 before the one-model decision (2026-11-24) and kept its design when re-stratified by epochs.
2. **Study 62's head has never been calibrated.** Its docstring: "the head is judged where it is used (the arms, the
   rehearsal)", and it has been used in neither. The full rehearsal v0 used the grid, not the head.
3. **Per-star cost decides what can be run on DR4.** Study 59 measured, one star at a time on an A100: NPE-IS with
   16 384 draws ≈ 150 s a star, tilted NPE-IS ≈ 70 s, the hybrid 200–300 s; the likelihood itself ≈ 0.5 ms a call
   (A53). The per-user limit is 16 GPUs: ≈ 380 GPU-hours a day. At 150 s a star that is ≈ 9 000 stars a day; T1's
   domain after DR4's cuts is 10⁵–10⁶ stars (3.9 M candidates). **Production needs ≲ 1 A100-second a star** (batched:
   ≈ 1.4 M stars a day on 16 GPUs) before a full run is even possible, and the first look at DR4 must be a sample.

## 1. gold-v2 as submitted: what to keep

State (2026-11-28 17:40 UTC): references 68/130 done (mostly the 76 copied from v1), 16 running, 46 waiting; the arms
(130 A100 tasks, ≤ 4 h each) and both summaries not started.

| option | GPU-hours left | what it gives |
|---|---|---|
| (a) let it all run | references ≤ ~430 (expected ~100–150); arms ≤ 520 (expected ~110) | the no-LSP model's methods, with an old head, by epoch stratum |
| (b) **references run; cancel arms and summary before they start** (`scancel 7562569 7562571`) | references only | the nested-sampling machinery on the rich and sparse strata, a no-LSP standard; ~110–520 GPU-hours saved for the head's calibration (§2) |
| (c) cancel everything left | none | stops ~200–900 GPU-hours on the wrong model; loses the 54 new references |

**Decided (c), 2026-11-28 (Alexandre):** all of gold-v2 cancelled (7562568–7562571): its references have no LSP either,
and H3's 2-star pilot measures the 7-D cost directly. 84 references are kept on ceph (76 copied from v1, 8 new), with any
finished run of the cancelled tasks; a resubmission picks up from there if the no-LSP standard is ever needed. **Proposed: (b).** The references cost little more and tell whether nested sampling copes with the rich strata, which
§2's gold-LSP will need anyway; the arms would score a head production does not use. Your call; the arms can be
resubmitted later with any head (they wait only on the references).

## 1b. The gold sample completed before any arms (Alexandre, 2026-11-28)

No method's arms run until the gold sample is complete: v2's no-LSP stars finished, and stars with an LSP in every cell.

- **Code (built 2026-11-28, uncommitted):** `gold-reference --lsp` draws the star from the training prior with an LSP
  (`selection_pool(lsp=True)`; every cell holds ≥ 30 such stars in T1's domain) and integrates the LSP's three
  parameters jointly with the template's by nested sampling (`nested_terms(lsp_box=LSPPrior().box())`: seven dimensions
  instead of four). Tested against a stand-in with a known answer and end to end on one real LSP star on the laptop.
  **The LSPs are physical, with a few adversarial (2026-11-28, decided).** The training prior's LSPs are far stronger
  than real giants' (σ_L/A median 3.7, half above 3; OGLE's 300 LMC giants: median 0.37, 5 % above 1): a gold sample
  drawn from it would score the pipeline mostly on stars whose LSP swamps the oscillation and mislead us. So each cell's
  stars are picked (`grid_refinement.lsp_order`): five in six follow OGLE's distribution of σ_L/σ_osc (its quantiles in
  a nested order), one in six is adversarial (σ_L/A > 3). The two kinds are scored separately. Only the ratio is matched;
  periods and Q_L are the prior's. Lab notebook A54, "v3".
- **Pilot (study 84, `gold-lsp-pilot`, planned):** four stars, physical in cells 0, 7 and 14 (ratios ≈ 0.4) and the
  adversarial star of cell 14 (5.3×), two runs each at gold-v2's settings; ≤ 32 A100-hours, 4 tasks at once, ≤ 8 h wall
  time. It measures minutes per run in seven dimensions, convergence and the runs' agreement.
- **gold-v3 (a), planned (study 85, `gold-v3-no-lsp`):** only gold-v2's 46 unfinished stars (`--indices`; 44 rich),
  reusing gold-v2's runs then gold-v1's by identity (13 of the 46 were v1 stars v2 never reached). 46 A100 tasks × 8 h:
  368 A100-hours worst case, ≈ 80–120 expected, three waves of 16. Independent of the pilot.
- **gold-v3 (b), to plan from the pilot:** the LSP cells, 15 × n stars, n and the time limit from the pilot; at, say, 6
  stars a cell and 3 h a run ≈ 540 A100-hours: the pilot decides n.
- **Production's IS route, built (task `production-is`, `tasks/production_arms.py`):** the gold star's G rows to the one
  model's G-band head (study 62, `template-lsp-head-v0`), 7-D draws, importance sampling with the LSP in the likelihood
  over the gold references' densities (`Box.of(..., lsp_box)`); tested with a stand-in head. Needs the exported head;
  its first use is H3a's 2-star pilot.
- **Then** the arms, with production's head (study 62) on both halves: the no-LSP half scores what modelling the LSP does
  to LSP-free stars, the LSP half what production does with real LSPs.

### 1c. The method arms once gold-v3 is complete (Alexandre, 2026-11-28: planned)

The gold sample: ≈ 130 stars without an LSP (gold-v2's 84 + study 85's 46) and 15 × n with one (gold-v3 (b); n from
study 84's pilot), every star with two nested-sampling runs. Production's head is study 62's
`template-head-lsp-gband-v0/train/model_00.eqx` (the training completed, a portable file: no export needed).

**Code first** (none of the arms below runs without it):
1. `production-is` stores each star's draws with log L, log q and log π (§2b: reusable for any population model).
   **Built 2026-11-28**: the largest arm's draws; a test recomputes the evidence from them to 10⁻⁶.
2. The corrector T and the guided flow on the one model's head (7 parameters; today they take study 59's 4-parameter
   head). **Built 2026-11-28**: `guided_flow.to_z(lsp=True)` carries the head's draws and density to the seven z
   coordinates (tested against the parameter space's map and a normalized density); `production-is --flow-draws`,
   `--temper-particles`; a tiny study-62 head runs NPE-IS, the guided flow (S1) and T end to end.
3. Production's nested sampling: `gold-reference` under the interim prior (the box alone, not the population
   densities' mixture), at cheaper settings (one run, fewer live points): reusable dead points, its cost measured.
   **Needs no new code** (2026-11-28): `--alpha 1` is the interim prior; a test checks its terms and rebuilds a
   density's term from the stored dead points (to 5 × 10⁻⁴). Its terms' error at 300 live points is ≈ 0.2 nat, the
   evidence's noise, common to every density (it cancels in the centred scoring).
4. The gold-v3 scoring (a study of its own): references from gold-v2, study 85 and gold-v3 (b); every arm scored by cell
   (15 cells × with/without an LSP; physical and adversarial apart); T1's corrected S/N mix (study 71) to weight cells.
   **Built 2026-11-28**: study 88 (`--score RUN/STAGE:ARM`), tested on fake files.

Job 1's pilot is study 87 (`production-is-pilot`: gold-v2's stars 0 and 74, ≤ 1 A100-hour), planned.

**The jobs**, each with a pilot read before its full run; costs are estimates until the pilots measure them:

| # | job | stars | resources | cost |
|---|---|---|---|---|
| 1 | **NPE-IS** (the head's unguided draws as importance-sampling kernels, `is<K>`) and **S1** (A53: the Tweedie-guided flow with its exact density, `tmpd<K>`), along K = 1 024 / 4 096 / 16 384, and **T** (A53's corrector, both defensive shares) on every star (`production-is`) | a 2-star pilot, then every gold star | A100, 1 CPU, 30 min | ≈ 10–20 A100-h |
| 2 | **Control**: study 59's head without the LSP, importance sampling with the template alone | every gold star | A100, 1 CPU | ≈ 10 A100-h |
| 3 | **Grid route** with the LSP (`grid-refine --lsp-branch`) | the rich and bright cells, a sample of the others | A100, 1 CPU, 1–2 h | ≈ 60–100 A100-h |
| 4 | **Production nested sampling** (interim prior, cheap settings) | the rich and bright cells | A100, 1 CPU | to measure (full settings: 38–118 min a run) |
| 5 | **T** at scale (beyond the gold stars) | stars where S1's k̂ > 0.7, and a random sample of the others (A53: the audit against the blind case) | A100, 1 CPU | by how many are flagged |
| 6 | summaries and the scoring | — | genx, 1 CPU | minutes |

**Order.** The pilot (study 87: NPE-IS only, the head on the cluster) → NPE-IS, S1 and T on every star and the control,
together (study 89) → read by cell: where NPE-IS and S1 match the references, and where they fail → jobs 3–5 sized on the failing cells → the routing thresholds (number of epochs, S/N, k̂) from every
route's score and cost (§2b). Jobs 1–3 ≈ 100–150 A100-hours over a few days, at most 16 GPUs at once.

**Accuracy against cost: every route as a curve (Alexandre, 2026-11-28).** The routing is a trade between accuracy and
compute, so each route is measured along its own cost knob, on the same stars, and the curves are drawn together:

| curve | knob | stars | jobs | cost |
|---|---|---|---|---|
| **NPE-IS and S1 along training**, unguided and guided each a curve (PLAN T1.15 (c′.4), decided 2026-11-25 for study 59's head, carried to production's) | the head's checkpoint: 5 × 10⁵, 10⁶, 2 × 10⁶, 3 × 10⁶, 4 × 10⁶ steps; along each, K = 1 024, 4 096, 16 384 draws | a stratified subset: 2 stars a cell, with and without an LSP (≈ 60) | `export-head` (genx, minutes: each checkpoint a portable file; only the final weights are one today), then `production-is` per checkpoint | ≈ 10–20 A100-h |
| **the grid along its budget** | the cell cap: 1 000, 2 000, 5 000, 20 000 (with the LSP: `--lsp-branch`, whose LSP grid takes the same budget) | 1 star a cell, with and without an LSP (≈ 30) | `grid-refine`, one stage per cap | ≈ 30 A100-h (the full grid took 23–45 A100-min a star) |
| **production nested sampling along its live points** | n_live = 100, 250, 500, one run each, `--alpha 1` | the same ≈ 30 | `gold-reference`, one stage per n_live | ≈ 25 A100-h (a run at 1 000 live points: 38–118 min) |
| **the reference itself** | — | every gold star | — (the references' own times, in their files) | — |

**The figures** (study 88): **the v0 method arms' figures** (study 59, A51: bb01 and bb05), redrawn on gold-v3, so the
two read side by side:
- **the Pareto plot** (as bb01): y the bias in the worst exponent at 10⁶ stars, |Δb|/σ_b, in two panels, the random
  part (does not grow with N) and the upper bound on the systematic bias (grows as √N), the budget (0.1 σ_b) as the
  green band; x the A100-hours for 10⁶ stars (compiled timings). Each route a curve along its knob, each point labelled
  by it: NPE-IS and S1 along K, one curve each per checkpoint (guiding against not; does the head still improve at
  4 × 10⁶?); the grid along its cell cap;
  production nested sampling along n_live; the guided flow and T as points; the control (study 59's head without the
  LSP) as a point; and **the reference's cost** as a vertical line (two runs at 1 000 live points for 10⁶ stars): the
  price of being right by brute force, against which every route's saving is read. T1-weighted over the cells by the
  corrected S/N mix; the stars with and without an LSP in separate panels or figures (the adversarial ones apart).
- **by stratum** (as bb05): the same two quantities per cell (columns: S/N strata, each cell's share of T1 in its title;
  rows of panels for the epoch strata), against the A100-seconds a star, the knob growing with the marker: where each
  route is within budget, which is what sets the routing thresholds.

The quantities are study 70's (`score`: each star's centred deltas propagated to the exponents through the population
budget, studies 55 and 59's definitions), so study 88's scoring is built on it, not on a separate per-star spread.

## 2. Calibrating production's head

What production does per star: study 62's head proposes (A, ν_c, Γ, s, c, σ_L, ν_L, Q_L); importance sampling against the
exact one-model likelihood (G only, LSP included) turns the proposals into the star's terms for the population
densities; k̂ flags a poor proposal; the corrector T takes those stars. The calibration asks, in order:

| # | question | test | stars | cost |
|---|---|---|---|---|
| H1 | Is the head's posterior calibrated on its own world? | SBC / coverage of the 8 parameters, head alone and after IS, on the validation-lsp shards already on ceph (10⁵ stars of the validation lune, the template with its LSP) | 2 000, stratified by epochs × S/N | head alone: minutes; IS at 16 384 draws: ≈ 2 000 × 150 s ≈ 85 A100-h unbatched; **a pilot of 100 stars first (≈ 4 h)** |
| H2 | Does it stay honest on stars richer than the template? | the same on studies 77 and 78's mocks (Kepler light curves, models N and P, OGLE light curves, injected LSPs), ν_c against the truth | ~1 000 | ≈ 40 A100-h unbatched |
| H3a | Its star terms on LSP-free stars | production's route on gold-v2's 84 kept references (no LSP: the LSP model's per-star constant cancels in the centred scoring); needs the LSP-head IS arm (as H1) | 84 (39 sparse, 39 typical, 6 rich) | ≈ 84 × 2–3 A100-min ≈ 4 A100-h; a 2-star pilot first |
| H3 | Are its star terms right? | a **gold-LSP** set: nested-sampling references with the LSP in the likelihood (7 dimensions instead of 4), ~60 stars across the epoch × S/N cells, and production's route scored against them | 60 | references: to measure (a 4-D run took 38–118 min in v2's medians; 7-D perhaps 2–3×, so a bright star's two runs may exceed 8 h); **a 2-star pilot first** |
| H4 | What does a star cost, batched? | the route on batches of 256–4 096 stars on one A100 | — | an hour; sets every number below |

H4 comes first: it is cheap and every other budget depends on it. H1 and H2 reuse what exists (the validation shards,
the injection mocks); H3 is the only new reference set. If H1 fails (miscalibrated head), the importance sampling still
corrects the terms as long as k̂ stays good, so the decisive check is the terms after IS (H1's second half, H3).

## 2b. Routing by regime, and what each route stores (Alexandre, 2026-11-28)

**The principle (accepted).** The per-star stage holds the likelihood (the template, the LSP, the instrument and
jitter) and must be right once: changing it reruns every star. The population stage (the law, its priors) should stay
nimble, with several population models ready for DR4 and tried on the same per-star output. Two things decide whether
that holds: which route each star takes, and whether that route's output can be reused for a population model it was
not run for.

**The routes, by regime (proposed; thresholds from gold-v3).**

| regime | route | why | cost |
|---|---|---|---|
| rich epochs and high S/N | **revised 2026-11-30 (A54, 978593b; the routing proposed, your call)**: the grid or the network-placed grid (A51's NPE-seeded grid, `production-is` hybrid) on the bright stars, where every network proposal is too wide for the likelihood's peak; NPE-IS with the fallback ladder where they are not run (rung 1 more draws, K = 16 384; rung 2 an alias-seeded proposal weighted against the exact likelihood: the network-placed grid, kernels at the scan law's aliases, T untilted, or the grid; nested sampling under the interim prior as the last resort). Replaces 2026-11-29's "the ladder, not the grid" | the posterior is sharp and multimodal (the alias forest), and the population needs it whole (A62). On gold-v3 the grid has the smallest measured bias (15 stars) and is at least as precise per star as a two-run nested-sampling reference, below the references' resolution, so ranked first but not certified; no method can be certified on the gold sample. The part of any method's error that leans the same way on every star is measured end to end by the rehearsal v1 against the science's budget, V ≈ 10 (decided 2026-11-30), and carried into the error bars. Above S/N 1 every network method fails on 40–60 % of the stars | grid 5–50 A100-min a star; rung 1 ≈ 10 A100-s (study 87); network-placed grid ≈ 1–3 A100-min (A51); nested sampling 3–5 A100-h; the rich are 8 % of the pool |
| the low-information bulk | the flow head (study 62) proposing, importance sampling against the exact likelihood: NPE-IS (unguided, reusable for any population model) or S1 (A53's choice: guided by the population, more accurate where the head misses, rerun per population model); gold-v3 decides between them (`production-is`). A54 proposes (2026-11-30): the guided network on the faint stars, once its density is converged; for the D2 pilot the network's draws with their exact density + IS at K = 16 384 on every star | brings the bulk's information into the law at a reasonable cost (target ≲ 1 A100-s a star) | cheap |
| bulk stars where it fails (high k̂) | the same ladder (`star-stage --fallback-from`, `star-merge --over-stage`: rung 1 built 2026-11-29); T from S1's draws where the bulk runs S1 ; every star above S/N 1 goes to the ladder whatever its k̂ (A54, proposed: k̂ is a partial flag) | IS weights too heavy-tailed to trust, or a mode missed | moderate, on a subset |
| every route: the audit | T with both defensive shares on a random sample of unflagged stars | no diagnostic from draws that never visit a mode can flag it (A53's blind case; study 87's faint star, 12.5 combined errors off at k̂ 0.12) | a small sample |

**What each route stores, and whether it serves any population model.**

| route | stored | reusable for a new population model? |
|---|---|---|
| grid | cells covering the interim posterior | **yes**: the population fit integrates any density over the cells (`exponent_fit`'s exact cells) |
| nested sampling | dead points and posterior weights | **yes**, if run under a broad interim prior, not a population-tied one (gold-reference's prior mixes the population densities: fine for the gold sample, not for production) |
| NPE-IS: unguided head + IS | draws, log L, log q, π under the interim prior | **yes**, by reweighting, while the effective draws under the new density suffice (ESS_Λ; Essick & Farr 2022); else rerun IS with a population-tilted proposal, cheap with the amortized head |
| guided flow, T | draws shaped by one population | **no**: rerun for each population model |

So a new population model costs its fit plus a rerun of the flagged bulk subset only, provided the population-specific
routes stay confined to the stars that need them.

**Deciding the thresholds.** gold-v3's fifteen cells (G epochs × S/N, with and without an LSP) are scored for every route
against the nested-sampling references: where NPE-IS matches them, where S1 (guided) or T is needed, and where only the
grid or nested sampling is right. The routing thresholds (number of epochs, S/N, k̂) come from that scoring, together
with each route's measured cost (H4). Until then, the regimes above are the expectation, not a decision.

**What this requires.**
- **The population fit takes mixed inputs**: cells (grid stars), weighted draws (NPE-IS and nested-sampling stars) and
  population-specific terms (the flagged subset). `exponent_fit` takes cells and Gaussian mixtures today, not weighted
  draws: either a Monte Carlo sum over each star's draws, or the draws compressed to a Gaussian mixture
  (`importance_terms.fit_gaussian_mixture`).
- **Each route stores its reusable form**: `production-is` stores the draws and their log L, log q and π, not only the
  terms on fixed densities; production's nested sampling runs under the interim prior.
- **The population fit fast enough for a menu of models** on 10⁴–10⁵ stars (the contamination fit took 7.8 laptop hours
  for 398 stars, A63): the vectorized fit (§5).
- **Several population models ready and tested** on the rehearsal's stored likelihoods: the baseline law; with the
  contamination component, its share fitted; with and without the mass prior; the Δν relation out of the law (option A);
  a metallicity variant.

## 3. The rehearsal v1: as close to production as we can make it

The v0 rehearsal (study 66, A49, A59) tested the hand-off from stars to the law with the grid, template-drawn light
curves, the instrument given and 400 stars uniform in log L. v1 changes everything that differs from production:

| aspect | v0 | v1 (proposed) |
|---|---|---|
| per-star method | grid | **production's route**: study 62's head, IS, k̂, T where flagged |
| star truths | the template itself | **richer than the fitted model**: model N's spectra (study 72's fits, re-centred on each star's ν_max from the law), a share with P's ℓ = 0, 1, 2 comb |
| LSPs | the model's prior | **a mixture**: OGLE's ratios (study 78's donors) for most, the prior's strong tail for some, so the captures are both realistic and present |
| sampling | DR4's epochs, uniform in log L | **DR4's sky**: the epoch distribution over the sky (study 79), stratified sparse/typical/rich, rich oversampled, weighted back |
| S/N mix | one setting | **DR3's measured mix** (study 71) |
| instrument | given | **fitted** from quiet stars (the audit's D6 path), so its errors propagate |
| files | simulated arrays | **DR4-like files** through the D2 path (the audit's study 81 tables) |
| population fit | exact cells | exact cells **with the contamination component** (test (c)) |
| flags | none | the LSP-capture flag in the per-star rows (threshold from study 78) |

What it answers: **does the law come back** (the four exponents within their errors, the mass population not inflated)
when every simplification of v0 is removed; **which pitfalls** show up (captures, aliases, the head's failures, the
instrument's errors) and whether the diagnostics catch them.

**Size and cost.** v0 had 400 stars. v1 needs enough rich-epoch stars to see the Δν anchors and enough LSP captures to
test the contamination term: ~1 000 stars. At study 59's unbatched cost (≈ 150 A100-s a star) that is ≈ 40 A100-hours;
at a batched ≲ 1 s, minutes. **Staged:** (1) a 50-star pilot through the whole chain (≈ 2 A100-h), checked by hand; (2)
the 1 000 stars only once the pilot's outputs are read. The population fit: ≈ 8 laptop-hours for 400 stars with the
contamination term today (A63), so 1 000 stars needs the vectorized fit or an overnight CPU job.

**Order.** H4 (cost) → the pilot of H1 → rehearsal pilot → H1, H2 in full → rehearsal v1 → H3 in parallel. The model
decisions it needs: G3 (study 77, tonight), G4 (study 78's flag threshold, tomorrow), G5 (settled).

## 4. When DR4 is in: learn from it before running the pipeline at it

Principle: **no run on DR4 bigger than the last one we understood, each stage sized from the previous stage's measured
cost, and a written go/no-go before the next.** Nothing below needs the full per-star stage.

| stage | what | compute | go / no-go |
|---|---|---|---|
| D0. Ingest and validate | the epoch photometry for the 3.9 M candidates: formats, the assumptions register (`design/dr4_assumptions.md`), counts, epochs per star, flags | CPU, no GPU; I/O bound | every register row checked; the epoch distribution against study 79's prediction |
| D1. The data's own statistics | per star: the variance excess over the stated errors, the number of epochs, a Lomb–Scargle peak; by magnitude and sky: the noise model against the simulator's (`instrument_fit` on DR4's quiet stars) | CPU, ~minutes a 10⁵ stars | the instrument fitted; the S/N mix against DR3's; the share of large-amplitude stars |
| D2. A stratified pilot of 2 000 stars | the per-star route on 2 000 T1 stars in cells of G epochs (< 55, 55–94, ≥ 95) × study 55's five S/N strata, 125 a cell and 150 for the rich (study 83's `pilot-select`, `--epoch-strata`/`--cell-counts`, `tasks/dr4_campaign.py`; 301921f); posterior predictive checks on each | ≈ 2 000 × the batched cost (H4); ≈ 85 A100-h unbatched, so H4 first | the checks' failure rate against the rehearsal's; k̂ and flag rates against the simulations; a list of surprises |
| D3. The anchors | the rich-epoch, low-ν_max stars (the 45° ridge): their Δν read star by star | ~10⁴ stars | whether Gaia's Δν anchors exist in the data as A62 predicts |
| D4. A population pilot | the law from ~10⁴ stars (D2's route), with the contamination term | the population fit at 10⁴ stars: needs the vectorized fit | the law's exponents against Kepler's; the residuals by stratum |
| D5. Scale | only once D2–D4 are understood, sized from their measured costs | from H4 | a written budget, Alexandre's go |

D0 and D1 can start on day one with no GPU at all and say most of what can go wrong with the data. D2 is the first GPU
use, 2 000 stars. Each stage writes a notebook chapter before the next is planned.

## 5. The design and computation tasks this adds

| task | kind | blocks | proposed owner |
|---|---|---|---|
| gold-v2's arms: cancel or keep (§1) | decision | GPU budget | Alexandre |
| H4: the route's batched cost per star | compute (≈ 1 A100-h) | every budget | template session builds, Alexandre submits |
| H1, H2: the head's calibration (pilot, then full) | code + compute | rehearsal v1, D2 | template session |
| H3: gold-LSP references (pilot of 2, then ~60) | code (the LSP in gold_reference) + compute | trust in production's terms | template session |
| The rehearsal v1's truths: N/P spectra re-centred on the law, LSP mixture | design + code | rehearsal v1 | template session |
| The rehearsal v1's chain: head route, fitted instrument, DR4-like files, contamination, flag | code | rehearsal v1 | audit session (WP8) |
| The population fit vectorized / on GPU | design + code | rehearsal v1 at 1 000 stars, D4 | to agree |
| Routing thresholds by regime (§2b): every route scored on gold-v3's cells | analysis | the production route | template session |
| The population fit on weighted draws, and mixed inputs (§2b) | code (`exponent_fit`) | NPE-IS stars in the law | to agree |
| `production-is` storing draws, log L, log q, π (§2b) | code | reusing NPE-IS for new population models | template session |
| The accuracy–cost curves (§1c): checkpoint exports, the grid's caps, production NS's live points; study 88's figure | studies + compute (≈ 65 A100-h) | the routing, the paper's method figure | template session |
| The population models for DR4, each tested on the rehearsal's likelihoods (§2b; contamination: WP6, WP13) | code + laptop fits | D4, the paper | to agree (WP6, WP13: audit builds) |
| The production route below 1 A100-s a star (batching; draws per star; S1 vs NPE-IS) | design + code | D5 | to agree |
| D0–D1 scripts: ingest checks, the data's statistics, the instrument on DR4's quiet stars | code (CPU) | the first day | audit session (D2, D6 paths) |

## 6. Resource rules for this period

- Every GPU run starts with a pilot (a few stars, ≤ a few A100-hours) whose outputs are read before the full run is
  planned; the full run is sized from the pilot's measured cost, not from estimates.
- No run is submitted whose question production does not need (§1).
- Small CPU stages in `genx`; GPU tasks with 1 CPU (CLAUDE.md).
- A running total of GPU-hours per day against the 16-GPU limit (≈ 380 a day), kept in PLAN's Status.
