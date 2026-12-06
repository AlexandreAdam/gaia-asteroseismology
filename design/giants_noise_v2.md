# The giants' noise from the giants: instrument and astrophysics apart (giants-v2)

Status: **proposed** 2026-12-05 (Alexandre, in discussion: "start with step 1 and write up the design note"). Step 1
is built, not yet run on the cluster. Related: PLAN T1.25 (the giants' white noise, study 124), T1.28 R3 and R5 (the
noise model and the bad-time windows, `single_source_of_truth.md`), the DR4 book's chapters on the instrument and on
dips and flares.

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
6. **Deep dips go to the outlier term** (the dusty star, DR4 book): the mixture took 12 of 14 dips of 100–190 ppt.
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
5. **The outliers are split by cause** (later; the DR4 book's "A likelihood that knows about dips"): a symmetric,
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

- A dip makes the fractional photon error slightly larger (σ/F ∝ F^{−1/2}): negligible at T1's few-per-cent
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
  The faint share is 0.47–0.52 in every colour bin, so there is no red excess of dips or flares. By G it is 0.14 at
  8–9.5 and 0.27 at 9.5–10.8 (bright outliers dominate), 0.56–0.60 at 10.8–12.5. The rate is 2.4–7 per 1 000 epochs,
  falling with colour, and 11 per 1 000 in the gate bin. Outlier epochs carry 8 × (bright) to 19 × (faint) the star's
  median reported σ: Gaia's error already marks most of them.
- **The scan angle matters, modestly within a star.** Against all epochs, outliers of both signs are up to 1.9 × as
  common near ψ ≈ 75°. Against each star's own scan angles, mostly the sky's doing, it shrinks to ±5–16 % (p 10⁻⁷ faint,
  10⁻²² bright). Real, but a second-order term, except for stars like the two scan-angle dippers.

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
giants-v2 is accepted. Everything runs locally on the fetched `dr4-short-lag-v2` pairs (the held-out sky out), as
study 124b; the fitted model lives in R3's home (`InstrumentFit`, `InstrumentModel.noise_variance`), not a script.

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
