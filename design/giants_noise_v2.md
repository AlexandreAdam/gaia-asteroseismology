# The giants' noise from the giants: instrument and astrophysics apart (giants-v2)

Status: **proposed** 2026-12-05 (Alexandre, in discussion: "start with step 1 and write up the design note"). Step 1
is built, not yet run on the cluster. Related: PLAN T1.25 (the giants' white noise, study 124), T1.28 R3 and R5 (the
noise model and the bad-time windows, `single_source_of_truth.md`), the DR4 book's chapters on the instrument and on
dimmings and flares.

## Why

A T1 giant's likelihood needs each epoch's noise: v_j = s σ_j² + j², or the giants' noise curve v(σ_j) + j²
(`InstrumentModel.noise_variance`), with an outlier mixture on top. Today:

- The base instrument (`bright-v0`) is fitted on **quiet stars**: dwarfs and subgiants, mostly bluer than the giants.
  It gives the error scale, a jitter sky map j(Ω, G), the shared drift and the outlier rate ε.
- The giants' floor (`giants-v1`, study 124) raises each giant's jitter to its bin's measured white noise, from the
  giants' own **short-lag pairs** (the two fields of view, 106.5 min apart; the next pass, 253.5 min).

What we learned, 2026-12-04/05:

1. **The quiet stars' sky map does not predict the giants' white noise** (slope −0.09 ± 0.15; audit R3), and
   experiment 1b found no latitude trend in the giants'.
2. **The drift depends on colour**: on the full quiet-star sample, rms 0.09, 0.06, 0.09 and 0.15 ppt in the four colour
   groups (errors 0.01 ppt), the reddest group's drift correlating at −0.37 with the bluest's (study 128, DR4 book
   lo04). The giants get a drift fitted on bluer stars.
3. **The outlier rates agree, but neither is clean.** The quiet stars' full refit (star-excess model on, the
   likelihood's Cauchy; study 128, lo02) gives 0.1–0.9 % per epoch over the grid, about 0.2–0.5 % at BP−RP > 1.3. The
   giants' pairs give 0.2–0.9 %. (An earlier 0.7–2.4 % for red quiet stars came from fits with the star-excess model
   off.) What stands: the pairs give only a lower bound (an outlier shared by both fields cancels in d), and the quiet
   stars' rate may carry flares and eclipses that are not the instrument's.
4. **The giants' white noise grows with luminosity** at fixed G and colour (j(0) ∝ L^0.16, experiment 1), so part of
   it is the stars', not the instrument's.
5. **No star is a clean null.** Quiet stars granulate too, just faster and weaker; and if picked for low scatter, their
   noise is biased low by the choice.
6. **Deep dimmings go to the outlier term** (the dusty star, DR4 book): the mixture took 12 of 14 dimmings of 100–190 ppt.
   The outlier rate then stands for the instrument *and* for astrophysical events, and shallow events are where the
   rate matters.

We have learned a lot from the quiet stars. But the instrument and the astrophysics are still not separated, and the
reported error σ has never been tested epoch by epoch: the pairs keep only σ₁² + σ₂², while a pair's two epochs differ
by a factor ~1.7 in σ on DR4 (the expected failure in `test_short_lag_task.py`).

## Decisions (proposed)

1. **The quiet stars leave the giants' noise model.** Drift, white noise, the noise's dependence on σ and the outlier
   rate come from the giants. The quiet stars stay as what we learned from (the DR4 book's instrument chapter), not as
   an input.
2. **The bad-time windows stay as they are**: defined once from the ~300 000 stars of the first selection, described in
   their own paper (Alexandre, 2026-12-05). Not re-estimated here.
3. **The instrument is found by what a star cannot do**, not from a clean star:
   - *shared timing*: what many stars do at the same moment (the drift; the windows, already fixed);
   - *the instrument's own variables*: scan angle ψ, field of view, the CCD row and gating (from the transit id), the
     epoch's flags. A star does not know how Gaia scanned it; across many stars with different scanning histories,
     what follows these is the instrument;
   - *the lag*: the instrument's white noise is the pair-difference variance at zero lag; the star's signal is how it
     grows with the lag.
4. **The reported error is tested within each star** (below): it is kept as a per-epoch weight only if it carries
   information epoch by epoch.
5. **The outliers are split by cause** (later; the DR4 book's "A likelihood that knows about dimmings"): a symmetric,
   single-transit instrument term whose rate depends on the observing conditions, a one-sided bright term (flares:
   minutes to an hour, one transit) and a one-sided faint, visit-level term (obscuration, eclipses), the last two with
   rates that belong to the star or its class. First measure whether the outliers are asymmetric at all (step 3).
   Any split is defined **once**, in R3's home (`instrument_model`: `likelihood_instrument`, `log_outlier`, the
   `OUTLIER_*` constants), and used by both the instrument fit and the likelihood, so that ε keeps one meaning.

## The model of a pair

For pair k of star i, epochs 1 (FoV 1) and 2 (FoV 2) at lag λ_k:

    d_k = y₁ − y₂ ~ (1 − ε) N(o_i, V_k) + ε Cauchy(o_i, V_k + w_k²),
    V_k = v(σ₁, c₁) + v(σ₂, c₂) + S_i(λ_k),
    v(σ, c) = s(σ) σ² + j²(c),          c = (ψ, FoV, CCD row, gating, flags; G and colour by bin),

with o_i the star's field offset, S_i(λ) what the star's own signal adds over the lag (0 at λ = 0, growing with λ;
per star, or per (G, colour, ℓ) with a star-level scatter), and the outlier term the likelihood's (`log_outlier`).

**Why this separates the two.** Within one star, S_i is the same function of λ for every pair, and the star's
granulation, oscillations or long secondary period do not know which epoch got the larger σ, or the scan angle. So:

- **s(σ) from the within-star variation of σ.** Regress d_k² on σ₁² + σ₂² inside each star (the star's own intercept
  absorbs S_i and j²). A slope near one: σ is a good per-epoch weight and s σ² + j² stands. Near zero: σ carries no
  per-epoch information, and each star gets one variance, σ only labelling its brightness. In between, or curved: a
  noise curve fitted within stars, which replaces giants-v1's curve across stars.
- **j²(c) from the within-star variation of c**: the same, with ψ, the field, the CCD row and the flags.
- **S_i from the lag**: the short and next lags now, more lags if needed (pairs across the spin and the visit).
- **The stellar share of j** from the across-star part: the star-level intercepts at fixed G and colour against ℓ
  (experiment 1's trend should sit there, not in s or j(c)).

**Caveats.**

- A dimming makes the fractional photon error slightly larger (σ/F ∝ F^{−1/2}): negligible at T1's few-per-cent
  amplitudes, but not zero.
- For one star, ψ follows the scanning law, so it correlates with time. The ψ-dependence is identified only across
  many stars.
- At ν_max ≈ 20–30 µHz (periods ~10 h) part of the oscillation survives a 2 h difference, and granulation leaks into
  the pairs at any ν_max. Step 4 measures how much; it may matter for the Kepler/TESS stars that read low above
  3 µHz (DR4 book).

## Steps

| | Step | Where | Status |
|---|---|---|---|
| 1 | The short-lag task keeps each pair's two epochs' own σ, time, scan angle ψ, flag and transit id (`short_lag.star_pair_epochs`, `instrument_fit.short_lag_pair_epochs`, read by `short_lag.read_pair_rows`; σ and ψ in float32) | code | **built** 2026-12-05, tests pass; old shards refused by the reader |
| 2 | Rerun the pairs: `dr4-short-lag-v2` (study 124, `STUDY124_RUN=pairs-v1`), v0's clean files, batches and 32 tasks on the inputs frozen for it in `dr4_inputs` (thermometer v5, clean `npe-pilot-v0`, base instrument for `j_applied`), and the table without the held-out sky as a check against giants-v1's | rusty, genx, Alexandre submits | **planned** 2026-12-05 as v2 (v1 went out on the old code by mistake and is cancelled) (to plan on rusty after the commit): 2 jobs, 33 tasks, 1 CPU each; worst 50 CPU-hours. Needs step 1's commit pushed first |
| 3 | The within-star fit (the model above), first as two quick checks: (a) the slope of d² on σ₁² + σ₂² within stars, by (G, colour) bin; (b) the outlier asymmetry by bin: which epoch of an outlier pair departs (from its neighbours in time), and which
way. It needs its own conversion from pairs to epochs: `instrument_fit.epoch_outlier_rate` assumes symmetric,
independent epoch outliers, and an outlier shared by both fields cancels in d. Then the full fit | local | after 2 |
| 4 | Injection: simulated giants with granulation and oscillations across ν_max and ℓ, a known s(σ), j(c) and outlier mix, through the same pairs and fit; checks that s and j(c) are recovered and the leak lands in S_i | local or genx | can start before 2 |
| 5 | The instrument file giants-v2: drift by colour from the giants, j(c), s(σ) or the curve, ε by bin; an `InstrumentFit` version (R3's pattern) whose file records its version and inputs, and a new `INSTRUMENTS` entry in `dr4_inputs` (R2's) | code + one run | after 3, 4 |

**First results (2026-12-05, `dr4-short-lag-v2` fetched; scratch scripts, not yet a study).** The run is good: all 32
shards carry the per-epoch columns (879 048 stars, 26.4 M short-lag pairs, 3.0 GB); its table agrees with v0's
(j(0) ratio 0.998, 0.94–1.02) with the held-out sky dropped.

- **The reported error is informative within a star, and understated.** Each star's pairs (≥ 12, 6σ clipped) split at
  its median σ₁² + σ₂²; the slope ΣΔV / ΣΔS over stars, by (G, colour) bin. σ² varies 2.3–4 × within a star (13–19 ×
  in the gate bin G 10.8–11.6). The slope is 1.5–3.5 in the bins measured well (errors 0.01–0.2), rising with colour
  (~1.5 at BP − RP < 2, 2–2.6 at 2.5–3.2, 3–3.5 beyond); the next lag gives the same (so not the star's signal). The
  bright bins (G < 9.5) are noisy. So σ is a real per-epoch weight, but its epoch-to-epoch variation must be scaled up:
  v = s σ² + j² with s ≈ 1.5–3.5 by bin, measured within stars.
- **Single-epoch outliers are symmetric in colour and lopsided in G.** An epoch shared by a short and a next pair (by
  transit id) is an outlier if both pairs are beyond 5 robust σ with the sign it implies: 64 128 of 12.6 M epochs.
  The faint share is 0.47–0.52 in every colour bin, so there is no red excess of dimmings or flares. By G it is 0.14 at
  8–9.5 and 0.27 at 9.5–10.8 (bright outliers dominate), 0.56–0.60 at 10.8–12.5. The rate is 2.4–7 per 1 000 epochs,
  falling with colour, and 11 per 1 000 in the gate bin. Outlier epochs carry 8 × (bright) to 19 × (faint) the star's
  median reported σ: Gaia's error already marks most of them.
- **The scan angle matters, modestly within a star.** Against all epochs, outliers of both signs are up to 1.9 × as
  common near ψ ≈ 75°. Against each star's own scan angles, mostly the sky's doing, it shrinks to ±5–16 % (p 10⁻⁷ faint,
  10⁻²² bright). Real, but a second-order term, except for stars like the two scan-angle dimming stars.

What this means for decision 5: the outliers' asymmetry is the instrument's (it follows G and the field, not colour),
so a one-sided instrument term by G, not an astrophysical one, comes first. Next: the full within-star fit (s(σ) per
bin, j by field and scan angle, the outlier term by G), and the injection run.

**Ceph (step 2).** The v0 run kept 903 546 stars. Each pair now carries 56 more bytes (two σ and two ψ in float32,
two times in float64, two flags in int32, two transit ids in int64) beside its 16 (d, s²). The grid pilot's 300 giants
have 27 pairs at the short lag and 14 at the next, 40 a star: ~2.6 GB over the run, in 32 shards of ~80 MB (one per
task, as v0) plus the summary's two small files. Memory per task is
unchanged in kind (one shard's stars at a time); the fit in step 3 reads the short lag only, and can subsample stars.

## The fits and checks with the scale s (planned 2026-12-06)

Alexandre, 2026-12-06: "plan the fits and the checks for the noise model with the scale s added and fitted". This
turns steps 3–5 into a plan of what is fitted, on which data, how each check can fail, and what it must show before
giants-v2 is accepted. It runs on the cluster as one campaign (next section, which also records what changed from
this plan when the injections were run); the fitted v(σ) goes to the instrument as a noise curve
(`InstrumentFit.with_noise_curves`), not a second noise model.

**The model fitted.** Per epoch, v = s_b(σ) σ² + j_b²(FoV, ψ), b the (G, colour) bin, with the pair likelihood above
(the star's offset o_i and lag terms S_i(short), S_i(next), the outlier term one-sided by G, decision 5). Four nested
forms, each fitted per bin and compared on the held-out half (check C1):

| form | s | j | what it tests |
|---|---|---|---|
| M0 | 1 | j_b | today's form (giants-v1's floor in place of j) |
| M1 | s_b, one per bin | j_b | the scale alone |
| M2 | log s = a_b + c_b log(σ / σ_b,med) | j_b | whether s depends on σ within a bin (curved) |
| M3 | M1 or M2 | j_b by FoV + ψ harmonics (2 terms) | the instrument's own variables (decision 3) |

The star terms: per star, fitted jointly with the bin's parameters (JAX, ≤ 3 000 stars a bin subsampled, ≥ 12 pairs a
star), or with a log-normal population over S_i if the per-star fit is unstable for stars with few pairs. Errors from
the curvature and from a bootstrap over stars (stars, not pairs, are the independent units).

**The fits.**

- **F1, the per-bin fit**: M0–M3 on the training half of each star's pairs (split by visit, so a shared epoch never
  falls in both halves). Output: s_b (or a_b, c_b), j_b, ε_b with errors; the table of held-out log likelihood
  per form.
- **F2, the stellar share**: the star-level terms at fixed bin against ℓ and ν_max^pred. Experiment 1's L^0.16 trend
  should sit here, not in s or j. If it sits in j_b, the instrument and the star are not separated and F1 needs ℓ
  inside the bins.
- **F3, smoothing**: s_b and j_b as smooth functions of (G, colour) (a low-order surface), so that the instrument file
  has no step at bin edges; the residuals from the surface stay within their errors.

**The checks** (each with what passes; any failure stops giants-v2):

| | check | data | passes if |
|---|---|---|---|
| C1 | **Held-out calibration**: z = (d − o_i)/√V on the other half, by G, colour, **within-star σ quantile**, ψ, FoV, sky fold, lag | the held-out half | var(z) = 1 within 3 % in every cell, and **flat across within-star σ quantiles** (the direct test of s); the chosen form beats M0 in held-out log likelihood |
| C2 | **Single-epoch test of s**: for an epoch a in both a short pair (a, b) and a next pair (a, c), E[d_ab d_ac] = v_a; regress the product on σ_a² within stars | epochs shared by both lags (12.6 M) | the slope agrees with F1's s_b within errors in every bin; this needs no star model, so it checks F1's lag terms too |
| C3 | **Tails**: the rate of \|z\| > 3 and > 5 against the mixture's prediction, by G and sign | the held-out half | within 1.5 × in every bin, bright and faint apart |
| C4 | **Next lag as a signal check**: var(z_next) − var(z_short) against S_i(next) − S_i(short) | both lags | the excess is explained by the star term; none left that grows with ν_max^pred (the oscillation leak at 20–30 µHz) |
| C5 | **Injection** (step 4): simulated giants (granulation and oscillations across ν_max and ℓ; known s(σ), j, ε) through the same pairs and fit | synthetic, 10⁴ stars | s and j recovered, pulls with mean < 0.2 and width 0.8–1.2; the injected signal lands in S_i, not in s or j |
| C6 | **The star fits' predictive check**: the 300 grid-pilot giants with NPE-IS under giants-v2 (network-dr4-v1 as proposal: exact weights, only fewer effective draws), the posterior-predictive χ² and the PIT of residuals by σ quantile (dr21) | cluster, ~10 A100-h | the PIT flat by σ quantile, χ²/dof ~1, better than giants-v1's run on the same stars (`dr4-npe-pilot-v1`) |
| C7 | **Kepler/TESS** (study 127): the amplitudes above 3 µHz that read low | the calibration stars | the low reading shrinks or is explained; it must not grow |

**Order.** F1 and C1–C3 first (a day, local); C5 in parallel (local or genx); then F2, F3, C4. Only if all pass:
giants-v2 written (step 5), C6 on the cluster (one run Alexandre submits), C7. Then the network is retrained on
giants-v2's noise (PLAN T1.30 (e)); until then every pilot, including em-dr4-v1, runs on giants-v1.

## The campaign: `dr4-noise-scale-v0` (built 2026-12-06)

Alexandre, 2026-12-06: "plan the jobs for the noise fits, all to be done on the cluster in a single campaign". So the
plan above runs as one study-124 run (`STUDY124_RUN=noise-scale`), not locally. The model and checks are in
`star_inference/pair_noise.py`, the tasks in `tasks/noise_scale.py` (`noise-scale-fit`, `noise-scale-summary`,
`noise-scale-verdict`), tests in `tests/test_pair_noise.py`.

| stage | task | what it does | resources |
|---|---|---|---|
| fit | noise-scale-fit | per (G, colour) bin (25): M0–M5, C1 (with ecliptic-latitude bands), C3, C2, C4, the FoV check (M5's f); M2, M4 and M5 bootstrapped | 25 genx, 1 core, 8 GB, 3 h |
| inject | noise-scale-fit `--inject` | C5: the same pairs redrawn under a known truth, 2 per bin | 50 genx, 1 core, 8 GB, 2 h |
| summary | noise-scale-summary | the table, F2, F3, C1–C5's verdict, `noise_table.npz` | 1 genx, 4 GB, 30 min |
| instrument | instrument-errors | the candidate giants-v2: bright-v0 with each bin's v(σ) as its noise curve, the sky term kept on it | 1 genx, 15 min |
| stars, merge | star-stage, star-merge | C6: `dr4-npe-pilot-v1`'s stage again (v0 unguided head, t1-dr4, thermometer v5, the grid pilot's 300 stars), only the instrument new | 20 A100 × 1 h, 1 core; 1 genx |
| checks-new, checks-old (+ merges) | star-checks | C6: posterior predictive checks under the new and the old noise | 2 × 10 genx, 8 GB, 2 h |
| verdict | noise-scale-verdict | C6 against the old noise; C1–C6 into `verdict.json` | 1 genx |

11 jobs, 121 tasks; worst case 20 A100-hours and 237 CPU-hours. Reads `dr4-short-lag-v2`'s 32 shards (the held-out sky
dropped in every fit), thermometer v5, bright-v0, `dr4-npe-pilot-v1/merge1`. The instrument it writes is a
candidate; `dr4_inputs` gains giants-v2 only if the verdict accepts.

**What changed from the plan above, found by injecting on the real pairs before submitting (2026-12-06).** Injections
use the real pairs' epochs (σ, t, ψ, transit id), so epochs shared between a short and a next pair are kept, with
known s(σ), j and outliers and a star signal behind them (granulation at Kallinger et al. 2014's amplitudes, and
oscillations, ν_max 1–30 µHz).

1. **One j per bin does not fit; one j_i per star, fitted, is biased.** A likelihood fit with one j per bin drove j to
   zero on the real data (G 11.6–12.5, BP − RP 1.6–2.0). Giving each star its own j_i and b_i as free parameters
   biased s low: on pure noise (s = 2, c = 0) it returned s 1.56, c 0.13. One variance parameter per star from ~45
   pairs is the incidental-parameter problem. Within-star moment regressions were unbiased without outliers but
   fragile with them. **Adopted:** j_i and b_i integrated over log-normal populations (8 × 8 Gauss–Hermite nodes per
   star), whose means and widths are fitted with s. The bin's j is the population's median, σ_j the stars' spread,
   and M4's γ the luminosity trend (F2).
2. **A fitted offset biases v.** With o_i fitted per star, v came out 8 % low even on clean noise. **Adopted:**
   cross-fitting. Each star's offset comes from the other half of its pairs, weighted by each pair's inlier
   probability. Its variance, including the covariance of pairs that share an epoch, is added to V. The offsets
   are then fixed while the globals are fitted.
3. **s and j trade within a bin.** A bin's σ spans a factor 2–4, so s σ² and a constant j² are partly degenerate:
   j alone was recovered poorly, but v(σ) was not. **C5 therefore tests ln v at the bin's 10th, 50th and 90th σ
   percentiles, and c**, the quantities the instrument uses.

Recovery after these changes, on 3 000 real stars a bin: clean noise to 0.5–1.3 %; with outliers or the star signal,
v(σ) within 3–7 % (slightly low), and c within 0.06.

**Two checks added for the scanning law (Alexandre, 2026-12-06: "are we biasing wrt the scanning law").** The pairs
cover most epochs (a median 64 % of a star's G epochs are in a pair; 623 pilot stars) and every sky cell (level 5:
median 571 short pairs a cell, the poorest tenth ~100), but not evenly or neutrally:

- **The sky weighting follows the scanning law.** Short pairs per star: 21 at |β| 0–15°, 46 at 40–50°, 22 at 75–90°
  (next pairs 11, 28, 4; 714k giants). The pair-weighted fit leans on the 45° band. **C1 gains ecliptic-latitude bands**
  (|β| 0, 15, 30, 40, 50, 60, 90°; `noise_scale.ECLIPTIC_BANDS`), judged flat like the other cells (`c1_ecliptic`).
- **Paired and unpaired epochs differ a little in geometry**, not in σ (within-star ratio 0.998) or mission time: scan
  angle (medians 92° and 77°, mod 180°) and field (unpaired 61 % FoV 1, paired 50 %). The scan angle is M3's and C1's
  sextants'. The field is not measurable from pairs directly (each has one epoch of each field), so **M5** fits a scale
  per field, s₁ = s(σ₁) e^{−f/2}, s₂ = s(σ₂) e^{+f/2}, bootstrapped; **the FoV check** passes if |f| ≤ 0.05 or within
  2 errors (`fov`). M5 is a check, not an instrument form.

First look on three real bins (3 000 stars each, BP − RP 2.0–2.5, 2026-12-06): f = −0.12 ± 0.04 (G 9.5–10.8),
+0.15 ± 0.03 (10.8–11.6), +0.04 ± 0.03 (11.6–12.5); M5's held-out gain over M2 +14.6, −2.8, −1.0. The ecliptic bands
are flat to 3–6 % except G 10.8–11.6, where |β| 50–60° and 60–90° sit at 0.83 and 0.78 of the bin's var(z). Both checks
would fail in some bins as built: the campaign will say how many. M5 costs ~8 s a fit and ~5 s a refit beside M2's
1–3 min, so the fit stage's 3 h stands.

**The sky term stays on the curves (Alexandre, 2026-12-06: "it ought to stay, at least until we rule it out … right now
it is useful to tell us if physics is leaking out into our instrument").** Since giants-v1 (2026-12-04) a noise curve
replaced the whole white noise and the quiet stars' sky factor η was dropped (`instrument_for`: `jitter_map=None`).
Now a star's variance is v(σ) + j_q² − ⟨j_q²⟩: j_q = j₀ e^{η_p} the base instrument's jitter at its place, ⟨j_q²⟩ its
mean over the curve bin's giants, weighted by their pairs (the curve's own weighting), so each bin's mean stays what
the pairs measured (`InstrumentFit.curve_sky_j2`, `InstrumentModel.curve_shift`; floored at a tenth of v). Additive,
not a factor on v: the quiet stars' η scales their excess jitter, not the reported errors, and a factor e^{2η} on v
would claim the error scale changes over the sky as well. `noise-scale-fit --instrument` measures ⟨j_q²⟩ per bin and
judges M0–M2 again on the held-out half with each pair's variance shifted by 2 (j_q² − ⟨j_q²⟩); the summary reports
the gain per bin (`sky_term`), not a pass. A loss where η is large says the giants do not share the quiet stars' sky
pattern: physics read as instrument, or the quiet stars' fit (the double count with the blend columns, the
epoch-number effect). Files without `curve_sky_j2` (giants-v1) are unchanged.

First look (three bins, BP − RP 2.0–2.5, 3 000 stars each, ~20 000 held-out pairs, base bright-v0): **the sky term
loses held-out likelihood in all three**, M2 −56, −65, −88 (G 9.5–10.8, 10.8–11.6, 11.6–12.5; M0 and M1 alike), about
3 per 1 000 pairs; ⟨j_q²⟩^{1/2} 0.63–0.75 ppt against σ_ref 0.47–0.63 ppt. Its pattern is the scanning law's: with it,
var(z) rises in |β| 40–50° (1.00–1.08 → 1.05–1.11) and falls on the ecliptic, so the base's η is low where the epochs are
many. That is the refit's known epoch-number effect (η's rank correlation with the epochs −0.32, mostly the fit's,
study 114), not crowding and not the giants' physics. Kept as decided; the campaign's 25 bins say whether it is ruled
out, and a quiet-star fit on a common number of epochs is what would remove the pattern.

The giants' own sky map, measured the same day (714k giants of `dr4-short-lag-v2`, the held-out sky out). A first
measure (each star's variance about its median pair difference, medians across stars) is biased low by an amount that
depends on the star's number of pairs, and the pairs per star follow the scanning law; so each star's variance comes
from differences of consecutive short pairs (no offset to remove) and cells average with pair weights. At fixed G and
colour, against |b| > 20°: the inner plane (|b| < 10°, |ℓ| < 30°) **+5.0 %, +3.3 % without the flagged stars** (RUWE >
1.4, multi-peak > 10 %, `non_single_star`, resolved pairs: 41 % of the inner plane's giants, 17 % at high latitude);
the rest of the plane +1.7 % (0.0 % unflagged), the anticentre −3 %. Level-4 pixels: **~4 % rms beyond noise** (χ² 5.5
per pixel); rank correlation with pairs per star +0.09, with |β| 0.00, with the giants' mean ℓ 0.04 (removing the
luminosity trend leaves it unchanged), **with the quiet stars' η 0.00**. Ecliptic-latitude bands at fixed pair count:
0.983–1.015, a small scan-geometry term. The quiet stars' sky term would put +12 % on the inner plane's giants
(pair-weighted, as the giants' +5.0 %; DR4 book gwn07, numbers `gwq`).
**So the quiet stars' η does not describe the giants' sky** (Alexandre: "if we include again a sky term fitted on quiet
star we inherit their bias"). Proposed, not built: a sky term fitted on the giants' own pairs (a factor per pixel on
each bin's curve, shrunk to 1 where pairs are few, checked by the cross-validation folds), the quiet stars' η kept as a comparison
map. The code still applies the quiet stars' term on the curves, and the campaign reports its held-out gain. **The
quiet stars' flags** (`dr4-quiet-flags-check`, then `-v0`, study 124, planned 2026-12-06) let their jitter and η be
refitted without binaries and blends, as the giants' were. Blend columns on the quiet stars would not do it: study
109 found they take 5–9 % of the jitter evenly over the sky and leave the dense fields' 15–20 % excess.

## The refit v3: a weeks term and a drift, the G ≈ 11 term, evolved stars and faint giants (proposed 2026-12-09, revised the same day)

What changed since `dr4-noise-refit-v1` (DR4 book, "Where the slow term comes from" and "The transit flags over every
star"; Alexandre, 2026-12-09: "plan the refit, with all the added things we mentioned"):

1. **The slow part has two owners.** Subgiants' κ is flat in colour (0.52–0.58 ppt below G 12.75, 0.78–0.88 above);
   dwarfs' grows with colour (0.45 → 1.04, 0.84 → 1.24). The colour term v1 found is dwarf activity, which the giants
   do not share.
2. **The instrument's slow part is two terms.** A creep over hundreds of days at every G (subgiants' half-rise lag
   200–280 d) and a term of three to four weeks that switches on with the 1D windows (half-rise 20–37 d at G ≥ 12.9 in
   every colour and class; κ steps from 0.55 to 0.87 ppt across G 12.75–13.1). One exponential fits nowhere.
3. **The scan angle carries a tenth to a fifth** of the slow term: a refinement, not in v3.
4. **The G ≈ 11 feature** (large-error transits peaking at G 11–11.5, unflagged, unbiased, weakly in runs) is neither
   slow nor white: its own term.

### What the giants changed (`dr4-slow-excess-v0`, read 2026-12-09; DR4 book "The slow term in the giants", sxg05)

Fitted on the excess curves of giants below 120 L☉ and BP − RP 1.0–1.6 from 3–10 d on (after their own granulation),
the slow part is **a weeks term plus a drift**, at every G:

* **a weeks term at every G**, not only from 12.9: κ_W ≈ 0.35–0.41 ppt, ℓ_W ≈ 25–28 d from G 9 to 12.75 (the bins
  next to the G ≈ 11 bump less clean); at 12.9–13 κ_W ≈ 0.92 ppt, ℓ_W ≈ 13 d. The 1D windows enlarge and shorten it.
* **a drift that never levels off**: the excess grows ∝ τ up to the longest pairs, 0.18–0.24 ppt² per 1000 d below
  12.75, 0.32–0.34 above. An exponential's ℓ_L runs to its bound (3000 d, or 10⁵ d when freed). So it is a random
  walk over the mission, 2Dτ, one parameter.
* The two together leave residuals of 0.002–0.006 ppt² (one exponential: 0.03–0.1). The quiet stars' "creep over
  hundreds of days" (half-rise 200–280 d) is this sum; v1's degenerate second term was trying to be the weeks term
  next to an exponential that could not be the drift.

Not yet checked: that the evolved quiet stars give the same weeks term below G 12.75 (the refit tests it), and errors
(v0's jackknife is void; `dr4-slow-excess-v1` gives them).

### The model of a pair (v3)

    Var(y_j − y_i) = s(σ_i² + σ_j²) + 2j² + 2τ_o² p_×                                   white, fields
                   + 2κ_W²(1 − e^{−τ/ℓ_W}) + 2Dτ                                        instrument: weeks term, drift
                   + g_i² + g_j² − 2 g_i g_j ρ_r(τ) [F(i) = F(j)]                         the G ≈ 11 term

* **κ_W, ℓ_W** at every G, ℓ_W in 3–100 d. **D ≥ 0** [ppt² d⁻¹], the drift's rate. No exponential of hundreds of
  days: nothing for the two terms to trade.
* **g_i = κ_r [σ_i > 2 median σ of the star]**, ρ_r(τ) = e^{−τ/ℓ_r}, ℓ_r in 0.3–30 d, within one field of view: a
  correlated part carried by the large-error epochs only (the day-scale section's "c_i = g(σ_i) h(t_i)", per field).
  Fitted in the bins G 10.8–11.0, 11.0–11.25, 11.25–11.6 and tested (κ_r → 0) elsewhere. Needs each pair's two σ (the
  pair table keeps only σ_i² + σ_j² now) and the two fields (``fields``).
* **For a giant's pairs** only lags ≥ 3 d enter the slow fit: its own signal has decorrelated, adds a constant
  2σ_star² that j absorbs, and leaves κ_W, ℓ_W, D to the instrument.
* **MW's free form in σ** stays for the white part on the giants' side (1.8 h pairs); on the quiet side s and j as before.
* **For the giants' spectra**: the weeks term is red noise below ~1/(2πℓ_W) ≈ 0.07 µHz (G < 12.75) or 0.14 µHz (12.9–13),
  the drift a 1/f² rise below that; both under the low-frequency end of the giants' spectrum.

### What is fitted on what

| part | stars | why |
|---|---|---|
| white, MW in σ | giants' 1.8 h pairs (as v1) | the giants' own colours and G; their signal cancels at 1.8 h |
| fields' offset τ_o | both, compared | v1 found them consistent |
| κ_W, ℓ_W, D | **evolved quiet stars** (> 1 mag above a rough main sequence, ϖ/σ_ϖ > 5): 130 137 stars, half of every G bin | no activity; flat in colour |
| G ≈ 11 term | evolved quiet stars at G 10.8–11.6 | the feature is the instrument's |
| κ_W, ℓ_W, D, and a colour term beyond BP − RP 1.6 | **giants below 120 L☉**, from the **excess curves** of `dr4-slow-excess-v1` (``slow_two_terms``, weighted by its jackknife errors), not the pair likelihood | the excess estimator cancels each giant's own variance star by star; the likelihood cannot (decided 2026-12-09, see below) |
| dwarf activity | not fitted | reported in the book only |

**G bins** (no bin straddles 13 or the feature): 9.5–10.8, 10.8–11.0, 11.0–11.25, 11.25–11.6, 11.6–12.0, 12.0–12.5,
12.5–12.9, 12.9–13.0, 13.0–13.25, 13.25–13.5. No colour split on the slow terms; a colour check (three bins, as v1)
judges it.

### The giants' likelihood fit fails (2026-12-09, `dr4-noise-refit-v2`, partial)

Every giant cell put s at its bound (e²) with ν ≈ 2.5, and κ_W ≈ 1.0 ppt, D ≈ 2 ppt² per 1000 d at BP − RP 1.0–1.6:
twice the quiet stars'. A giant's own variance past a few days is several ppt² and differs star by star; one j per
cell cannot take it, and the spread reads as heavy tails that inflate every variance term. A per-star correction (each
star's excess at 3–10 d, beyond the cell's median, as a known term) was tried on a test with own signals of 0–3 ppt:
κ_W still 50 % high, since 40 pairs set a star's variance only to a few ppt² against terms of 0.2–0.4. The excess
estimator measures each pair against its own star's level and cancels it. **Decision**: the giants' κ_W, ℓ_W, D come
from `dr4-slow-excess-v1`'s curves (``slow_two_terms``, weighted); the `giants` stage of `dr4-noise-refit-v2` is not
read for them (it stays as the record of the failure). The latitude split, which the slow-excess cells lack, waits.

### Checks (the go)

1. Held-out z by lag, 11 lag bins, within 0.9–1.1 in every G bin, for the full model; v1's one exponential as the
   comparison.
2. ℓ_W stable across G 9–12.75 within two bootstrap errors, and again across 12.9–13.5; D smooth in G.
3. κ_r is consistent with 0 outside G 10.8–11.6, and the G 11–11.25 bin is determined (v1's was not).
4. Evolved quiet stars and giants below 120 L☉ give the same κ_W, ℓ_W, D at the same G and BP − RP 1.0–1.6.
5. The colour term: κ_W, D of the giants by colour (1.0–1.6, 1.6–2.0, 2.0–2.5, 2.5–3.0), and at fixed colour split by
   extinction (A_G from the giants' fit, or |b|): crowding and chromatic calibration predict different splits.
6. Injections: two per bin from a known v3 truth, recovered within two errors.

### Code (built 2026-12-09)

* `star_inference.noise_parts`: the v3 parts (κ_W, ℓ_W in 3–100 d, D, a large-error epoch's own white excess a, the
  shared part κ_r, ℓ_r) beside v1's; ``star_pairs_v3`` (b_i, b_j, ``min_lag``), ``pair_variance``, ``fit_v3`` (bounded
  L-BFGS-B: Nelder–Mead lost κ_W and ran ν off to 10¹⁵), ``bootstrap_v3``, ``z_by_lag_v3``, ``simulate_v3``. The white
  excess a was added after a laptop bin (G 13.25–13.5) put κ_r at 2.3 ppt where nothing is shared.
* `tasks.noise_v3` (new; v1's `quiet_noise` untouched): ``noise-v3-quiet`` (evolved stars, ``--inject``),
  ``noise-v3-giant-pairs``, ``noise-v3-giants`` (16 cells: G × colour × |b|, the latitude standing in for extinction).
* Study 124: ``noise_refit_v3_run`` (``dr4-noise-refit-v2``), stages giants-white (v1's, unchanged), giants-slow,
  quiet (10 G bins), quiet-colour (3), inject; genx, 1 core; sized from a laptop timing of one bin.
* `dr4-slow-excess-v1` (the subset fix) first or alongside: its errors are the check on the fits' bootstraps.

### The known field of view (built 2026-12-09, `dr4-noise-refit-fov-v0`)

Alexandre, 2026-12-09: "with the scanning law we know exactly which camera looked at the star so we can actually know
and perhaps correct for the offset". The quiet epochs' file (`quiet-epochs`, `QuietStars.arrays`) kept times, fluxes
and errors but dropped each transit's field, which DR4 encodes in the transit_id (`gaia_epochs.fov_of`, already in the
clean files). The pairs guessed it from 106.5 min partners: a third of the epochs have none, so **half the pairs were at
p_× = ½** (52 % on 300 stars). Where it guessed, the guess agreed with DR4's field in every epoch (500 stars): no bias,
only half the pairs saying nothing about τ_o and each given the average variance.

* `QuietStars` keeps `fov`; `noise_parts.epoch_fields` takes DR4's field and guesses only where it is missing;
  `star_pairs_v3` and `simulate_v3` take `fov` (the injections place each star's offsets in its real fields).
* **Is a star's offset fixed?** The star model fits it out as fixed (`object_nuisance.fov_offsets`, prior 2 ppt).
  `noise_parts.field_offset_years`: per star and mission year, Δ_k = field 2 − field 1 mean; across stars the
  covariance of Δ_k, Δ_k' (k ≠ k') carries no white noise, and is 2τ_o² at every separation if the offset is fixed.
  Reported per bin under `fields.offset_years`.
* **Laptop, G 12.5–12.9** (50 of the 256 clean files, 1 639 stars fitted, 3 378 in the offset test; 72 s): every
  epoch has its field, no pair at ½. τ_o 0.23 ppt, so 2τ_o² ≈ 0.11 ppt²; the offsets' covariance across years 0.049 ±
  0.005 ppt² at one year, 0.038 ± 0.007 at two, 0.025–0.040 (± 0.011–0.013) at three to five. **Only about 40 % of
  the field offset's variance holds from year to year**; the rest changes within a year. If it holds in the run, the
  part that wanders is the two telescopes' calibrations moving apart, it sits in the same-field pairs' slow rise (the
  weeks term and the drift take it), and the star model's fixed `fov_offsets` removes only the lasting part. The
  telescopes' common offset (the year's mean Δ over stars) moves by about 0.1 ppt over the mission.
* Run: `dr4-noise-refit-fov-v0` (study 124, `STUDY124_RUN=noise-refit-fov`): `quiet-epochs` rebuilt from
  `dr4-campaign-v0/clean-quiet`, then the refit v3's quiet stages on it; no giant stages. 6 genx jobs, 37 tasks, worst
  52.5 CPU-hours.
* Next if the offset wanders: the cross-field against same-field slow rise in the pairs (a wandering offset lifts
  only the same-field pairs), and an offset per star per year or per season in the star model.

## The noise by mission period (planned 2026-12-09)

The instrument-events note (`notes/dr4_book/instrument_events.pdf`) found that the noise falls with mission time: the
common drift's daily rms is 0.58 / 0.28 / 0.08 / 0.07 ppt across the periods split at the decontaminations, and the per-star
excess at G 12.5–12.9 falls by 2–3× from the first period to the third. A noise that falls with time looks like a drift to a
stationary model. Alexandre: "Yes, plan it".

Decision: refit the quiet stars' v3 model separately in each period (`dr4-noise-refit-periods-v0`), with
`noise_v3.period_mask(t, t_range, settle)` (decontaminations at days 1726, 1979, 2425 since 2010.0; 3 settling days dropped)
and `min_epochs` 8 (median epochs per star: 9, 21, 55). The excess estimator runs on the same stars, so the drift
discrepancy (likelihood 0.52 against excess 0.21 at G 12.0–12.5) is tested within each period.

First look (laptop, G 12.5–12.9): the drift within p3 is 0.70 ppt² per 1000 d, about the full mission's, so the
non-stationarity does not explain the drift away; within p1 it is 13, the year's own decline. If p3's parts hold, the star
likelihood takes the p3 noise with a per-period scale for p1 and p2 (the simplest of the note's three treatments).

## Open questions

- **ψ in DR4's epoch photometry**: which convention (position angle of the scan direction, ICRS, east of north?).
  Needs a row in `dr4_assumptions.md` before step 3 relies on it.
- **The transit id's bit layout** beyond the field (`fov_of`: bits 15–16, register A5): the CCD row and the gating are
  in it if DR4 follows DR3's layout. Confirm before decoding.
- **The flags' meanings** (values 4, 16, 32, 128 and their sums seen on DR4).
- **Do the quiet stars keep any role?** A null test for per-star correlated instrument noise was their last job; the ψ
  and field dependence on the giants replaces it (decision 3). If step 3 finds a j(c) that only quiet stars could
  confirm, revisit.
- **Other classes.** The same principle applies to every class we fit noise for (dwarfs, binaries): the instrument
  part from what all share, the astrophysical tails per class. Not in scope here.

## Who

**R5 and this note agree.** R5 records the windows' version in cleaned files and re-cleans the quiet stars before an
instrument refit; it never re-estimates the windows (decision 2). Once the quiet stars leave the giants' model, R5's
quiet-star refit serves only `bright-v0` (the stage's base until giants-v2 exists) and the book; whether R5 keeps that
refit or only the windows' recording is for Alexandre once giants-v2 is accepted (the audit session will ask).

The audit session owns R3 (the noise model's home) and R5 (the windows). This note proposes a new instrument version
inside R3's home (`InstrumentModel`, `InstrumentFit`), not a second noise model; the code for steps 3 and 5 goes there.
