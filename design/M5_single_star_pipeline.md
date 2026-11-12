# M5 Single-star pipeline

## Status
**Accepted** (2026-11-09, M5.0). Opened after M4 closed (tag `m4`) and the misspecification note
(`notes/archive/misspecification.tex`) turned its findings into decision points DP1–DP14 (PLAN.md,
"Decision points carried into M5 and later"). D1–D9 accepted with your answers to Q1–Q6: Q3 deferred
(constant jitter for now), Q4 answered after study 10 (every star), Q5 moved to M5b.

M5 turns a `LightCurveSet` into an estimates file with a likelihood that survives the
misspecifications of study 07: a fitted error scale and jitter, a mixture outlier model, blends
marginalised per star, Q marginalised, the three bands used together, and per-star evidences for
every variability class. It ends when study 07, re-run with the new pipeline, shows each remedied
row back at the baseline, and the class probabilities are calibrated on self-challenge sets.

## What is already decided (not reopened here)
From the Decisions log and the misspecification note:
- DP1 form: σ² → s_b²σ² + j_b(Ω,G)², s_b and j_b population-level, free signal amplitude.
- DP2: mixture outlier likelihood with a population-level rate ε, EM with the GP; Student-t fallback.
- DP3 form: scan-angle harmonics K = 3 per FoV, marginalised by Woodbury, prior from DR3 IPD
  diagnostics.
- DP4: Q marginalised on a log grid with a population prior.
- DP5: rank-1 multiband GP; G, BP, RP share transit times.
- DP7 direction: per-star evidences, mixture of populations, no detection threshold.
- DP9: every class carries the same nuisance model.
- DP11: the error scale is fitted (or calibrated) before class weights are interpreted.

## Problems

| # | problem | decision |
|---|---|---|
| P1 | M5 holds both the single-star likelihood and the population mixture; together they are two milestones of work | D1 |
| P2 | The likelihood now has many parts (signal class, nuisance, noise, bands); written as one function it cannot be tested part by part or ported to JAX | D2 |
| P3 | celerite2 has no multiband kernel; tinygp is not installed and would pull JAX forward | D3 |
| P4 | Marginalising amplitude, Q, Δν and the blend terms on full grids multiplies the cost by ~10³ | D4 |
| P5 | The mixture outlier model and the jitter are not Gaussian / not linear: no exact celerite likelihood | D5 |
| P6 | Evidences per class need priors on class parameters before the population fit exists | D6 |
| P7 | M2 D1 (`LikelihoodGrid` / `Posterior`) is still open, and the hierarchical model needs per-star likelihoods stored | D7 |
| P8 | The estimates file of M3 has no class probabilities, no Q, no flags | D8 |
| P9 | "Each remedy returns to the baseline" needs a re-run of study 07 with the new pipeline | D9 |

## Decisions
D1–D9 **accepted** 2026-11-09 (M5.0), with the amendments to D2 and D5 below.

- **D1 · Split the milestone: M5 is the single star, M5b the population mixture.**
  - M5: per-star likelihood with DP1–DP6, per-star evidences for every class (DP7, per star), the
    pipeline `LightCurveSet` → estimates + likelihood files, and validation (study 08).
  - M5b (new, before M7): the population side, i.e. learning π and Ψ_k by EM over per-star
    evidences (DP7), flexible families (DP8), several starts and a Dirichlet prior (DP10), the
    error scale and jitter map as population nodes (DP1 refinement), hyperprior sensitivity (DP14).
  - Until M5b, the class priors and the error scale are fixed inputs (D6, D5). The blind challenge
    (M7) needs both milestones.

- **D2 · A likelihood is a composition of small parts.** In `star_inference/`:
  - `signal_models.py`: per class, the kernel (or deterministic basis) as a function of class
    parameters: solar-like template, one SHO, sinusoids (linear basis), red noise, constant
    (a catch-all class is an M5b question, Q5).
  - two levels of nuisance, one module each (after your review of M5.3):
    `instrument_model.py` (terms shared by every star: error scale, outlier process, calibration
    drift, shared bad epochs; inputs to a star's likelihood, fitted in M5b) and
    `object_nuisance.py` (terms of one star: band offsets, residual FoV offsets, blend harmonics with
    their Gaussian prior Λ; marginalised columns X);
  - `noise_models.py`: the star's own jitter (DP1) and the mixture outlier model's EM (DP2), taking
    the instrument's error scale and outlier process as inputs.
  - `multiband.py`: the rank-1 reduction of D3.
  - `marginal_likelihood.py`: log N(y; 0, C + XΛXᵀ) for a celerite C by Woodbury, the one routine
    every class uses.
  - `class_evidence.py`: grids over each class's parameters, marginalisation (amplitude, Q, Δν),
    log Z per class.
  Each part is a pure function of arrays (M9: portable to JAX one module at a time).

- **D3 · Multiband by exact reduction to one band, in celerite2.** With the stellar signal rank-1
  across bands, y_bj = r_b s(t_j) + e_bj, and independent band noise σ_bj, the three rows of a
  transit are sufficient for s(t_j) through
  ŷ_j = Σ_b r_b y_bj/σ_bj² / Σ_b r_b²/σ_bj²,  τ_j² = 1 / Σ_b r_b²/σ_bj²,
  and the multiband likelihood factorises exactly into a single-band GP on (t_j, ŷ_j, τ_j) times a
  term that depends on r_b and the data but not on the kernel. So the rank-1 multiband GP costs one
  celerite evaluation, with no new backend. Per-band nuisance columns (blends with their own colour,
  per-band FoV offsets and drift) enter through the Woodbury step of D2 on the full multiband
  covariance R K Rᵀ + D, whose inverse needs only celerite solves of the reduced problem.
  tinygp's quasiseparable kernels stay the M9 route. *Check:* the reduction equals a dense
  multiband likelihood to machine precision on small cases (M5.1).

- **D4 · Two-stage evaluation per star: screen, then refine.** *Retired by D11 (2026-11-10).*
  - Screen: the cheap likelihood (one band-combined series, fixed mixture weights, no blend
    columns, Q at its prior median, amplitude profiled) over the full frequency grid, for every
    class with a frequency.
  - Refine: around the top few candidates of each class (and always around the population
    prior's νmax range), the full likelihood: blend columns, Q marginalised on 5–8 values, amplitude
    by Laplace (profile log A, then its curvature), Δν marginalised on the template classes.
  - Evidence: refined cells summed exactly, the rest of the grid from the screen, corrected by the
    mean refine/screen ratio. The approximation is checked against full grids on a subset (DP13).
  - Budget target: ≤ 2 s per star on one core (≈ 6×10⁴ core-hours for 10⁸ stars); M5.1 measures it.
  - *Measured (M5.1, study 08):* the first-guess refine (5 × 21 × 6 Q × 9 Δν × 5 amplitude
    evaluations) costs 2.6–7.9 s per star; the **lean refine** (3 candidates × 11 frequencies × 6 Q ×
    5 Δν × 3 amplitude evaluations) 0.9 s without nuisance columns and 1.5 s with all 42. The lean
    size is adopted; its resolution is checked against the full grid in M5.4.

- **D5 · Noise: error scale fixed per run, jitter and outliers per star.**
  - The error scale s_b and the jitter j(Ω, G) are **instrument** terms, inputs until M5b (defaults
    1 and 0): `InstrumentModel(error_scale, jitter, jitter_map)`, the map a callable of the star's
    direction and magnitude (answer to Q3: constant for now; calibrating a sky and magnitude map,
    e.g. on DR3 quiet stars, is deferred). A per-star **excess** noise is provisional and off by
    default (`StarNoise`); whether it is needed is decided by a miscalibration study (DP15).
  - Mixture outliers (ε fixed at the population value until M5b): EM weights computed on the
    screen's best model of each class, held fixed through the refine; the evidence uses the EM
    bound.
  - The simulator gets a sky-dependent jitter j(Ω) (`simulation/systematics.ErrorModel`), so the
    inference is tested against it (PLAN M5 item).

- **D6 · Class priors before M5b: the generative model's own.** Each class's parameter prior is the
  distribution `population_inference/population_model.py` draws from (νmax from the scaling
  relations given Gaia L and Teff, periods, Q ranges, amplitude relation), and π the realistic
  default. These are the "hand-set priors" of the prior-volume note: every one is listed in the
  estimates file's header and varied in study 08 (DP9). M5b replaces them by fitted ones.

- **D7 · `LikelihoodGrid` and per-star outputs (closes M2 D1).** Per star and class: the axes, the
  log-likelihood on the refined grid with amplitude, Q and nuisance marginalised, the screen grid,
  and log Z. Stored in a tier-3 HDF5 file (one row per star, ragged grids with `start`/`count`, as
  the light curves). The solar-like grid is also compressed to Gaussian components for the
  hierarchical model, as today. No `Posterior` protocol yet: posteriors are grids times priors; the
  protocol waits for a sampler (M9) or SBI (M10).

- **D8 · Estimates file v1 extended, not changed.** Extra columns (schema v1 allows them):
  `log_z_<class>` and `p_<class>` for every class, `Q`, `Q_lo`, `Q_hi` (solar-like),
  `prior_dominated` (DP12: the class decision moves less than a set amount when the data are
  dropped), `jitter`, `n_outlier_rows`. `detected` becomes `p_solar_like > 0.5`, kept for the M3
  contract. The prior settings of D6 go into the header.

- **D9 · Validation in a study that re-runs study 07** (study 08 became the cost benchmark; the
  validation study takes the next free number). Reporting reads bias directly (PLAN.md, M5.6). Same sets and doses, new pipeline, plus
  calibration of the class probabilities (reliability diagrams per class) and the prior sensitivity
  runs of D6. The misspecification note gets a "Remedies tested" section; a remedy is accepted only
  if its rows return to the baseline.

- **D10 · The space of models (2026-11-09, `notes/archive/evidence.tex`).** A mode is parametrised by its
  frequency ν, linewidth Γ (lifetime 1/πΓ) and rms σ: the poles of the SHO, celerite's (and tinygp's)
  native form, with Q = √((ν/Γ)² + ¼). The two degenerate limits of (ν₀, Q) become edges at finite
  values: coherent signals on Γ = 0 (unresolved below Γ ≈ 1/πT), red noise on ν = 0 (no spectral peak
  below ν = Γ/2). Coherent, stochastic and red-noise behaviour are posterior labels of one mode, not
  classes; the overdamped oscillator (Q < ½) is left out. The classes are **constant**, **one mode**
  (ν, Γ, σ) and **solar-like** (modes tied by the scaling relations). Several coherent sinusoids, and
  red noise with a long secondary period, leave the generative model; the simulator keeps them for
  misspecification tests, and they will be modelled if they turn out to matter. Priors (revised
  2026-11-10): the simulator's own for both classes (D6). For the one-mode class, the generator's
  (ν, Γ) distribution (`ModePopulation`), the same for every star, with cell masses computed in its own
  coordinates (exact on the edges, a 1-D integral per cell for resolved modes); amplitude 0.3 dex about
  the relation. The Jeffreys prior (√det F, per star) was the first choice and is kept as an option for
  sensitivity runs and Jeffreys calibration sets: its normalisation, the number of distinguishable models,
  grows with each star's baseline and signal-to-noise, so as a prior it makes the volume term depend on
  how the star was observed, and it is not a population distribution (evidence note, "From per-star
  evidences to the population"). On the grids the per-star (ν, Γ) prior cancels out of the population
  fit, which reweights the stored per-cell likelihoods; the amplitude's per-star prior sits inside each
  cell's likelihood and is divided out explicitly. Open: the simulator's new classes (M5.4b), and the integration scheme and
  backend (M5.4d).

- **D11 · The likelihood is JAX; full grids on GPU; D4 retired (2026-11-10, M5.4d).** The compute
  will run on GPU, so the likelihood is written once in JAX and runs on CPU here and on GPU on the
  cluster: tinygp's quasiseparable kernels replace celerite2 in the likelihood (celerite2's JAX interface
  is CPU-only and cannot be batched), and `marginal_likelihood`, `multiband`, `noise_models` and
  `signal_models` are `jax.numpy`, so they compile, batch with `vmap` and differentiate. Per-star constants
  (times, transit index, nuisance columns, outlier rates) stay numpy and enter as constants. Every class is
  evaluated on its full grid, so the screen and refine of D4 is retired; its M5.1 cost numbers are kept as
  history. The simulator keeps celerite2 for its draws. No CPU benchmark (your call): the throughput that
  matters is measured on the cluster.
- **D12 · Evidences by importance sampling: scan, optimise, sample (accepted 2026-11-11; DP16, M5c).**
  Correctness first: the evidences are computed once per star, in parallel on many GPUs, and every later
  analysis (the M5b EM, sensitivity runs, other population models) reads the stored output. So each star
  may cost more than a grid, provided the cost is known (budget below). Per star and class:
  1. **Scan** (find every peak): the class's likelihood on a coarse grid whose frequency step is ≤ 1/2T,
     so every alias is seen (the present `one_mode_cells` / `solar_like_cells`, coarser in linewidth);
     candidate peaks = local maxima whose grid mass is within a set number of nats (default 25) of the
     best. The amplitude by Laplace, as now: the scan only has to find peaks, not integrate them.
  2. **Optimise** (locate each peak): from each candidate, maximise the log posterior in unconstrained
     coordinates (ln ν, ln Γ, ln σ; solar-like ln νmax, log c, ln Γ/νmax, ln σ), with `jax.grad`; the
     covariance from `jax.hessian`. The one-mode class's edges (Γ = 0, ν = 0) are separate
     lower-dimensional problems with their own candidates.
  3. **Propose**: a mixture of multivariate Student-t components (ν_t = 4), one per optimised peak, its
     covariance the inverse Hessian inflated by 2, its weight the peak's Laplace evidence; the edges as
     their own components; plus a defensive component, the class's broad prior p₀ (weight ε = 0.1), so that
     every weight is bounded and nothing in the prior's support has zero proposal density.
  4. **Sample**: draw in batches (1024) until N_eff ≥ 1000 or a cap (2¹⁴ per class); the amplitude σ is
     sampled with the rest (no Laplace in the estimate). Optionally one adaptation round (refit the
     mixture to the weighted points); the estimate then uses all rounds with the deterministic-mixture
     (balance-heuristic) weights, which keeps it unbiased.
  5. **Store**, per point: θ_i (with σ), log L_i = log p(y | θ_i, σ_i), log q_i; per class: log Z,
     its Monte Carlo error, N_eff, the scan's peak list. Any prior then gives
     Z(Λ) = (1/N) Σ L_i p(θ_i | Λ) / q_i, with a reweighted N_eff; in M5b the EM redraws for stars whose
     reweighted N_eff drops below a threshold (Monte Carlo EM).
  The outlier mixture stays the EM bound of D5 per point (checked against brute-force sums in M5.2): the
  one approximation left inside L. The grid code stays as the scan. Later (M10 shares it) the proposal is
  a normalising flow q_φ(θ | y) trained on the simulator under the broad prior p₀; the weights keep the
  answer exact and a star with low N_eff falls back to the scan. Not a network that outputs class
  probabilities. Downsides and remedies: `notes/archive/evidence.tex`, Sec. "The downsides of importance sampling".
  **Budget (rough, to be measured in M5c.5):** per star, scan ≈ 2–5 × 10⁴ likelihood evaluations,
  optimisation ≈ 10² per peak, sampling ≈ 4–16 × 10³ per class: ≈ 5–10 × 10⁴ evaluations. At study 08's
  208 µs per CPU evaluation that is 10–20 s per star on one core; for 10⁸ stars ≈ 3–6 × 10⁵ core-hours,
  or ≈ 10³–10⁴ GPU-hours if a GPU evaluates 10²× faster (unmeasured). Storage at 3 classes × 4 × 10³
  points × 6 numbers in float32: ≈ 0.3 MB per star, 30 TB for 10⁸ stars; to be cut by storing a
  resampled set for the population fit and the full set only for a subset.
  **What is stored, and how the population reads it (2026-11-11, `notes/archive/compression.tex`, study 15).** A
  compression error reaches the population only if it is systematic and changes with Λ; it then biases Λ by
  an amount that does not shrink with N, so b/σ grows as √N. In a toy with exact evidences, at 10⁸ stars:
  100 resampled points bias the population width by ≈ 70σ, 1000 by ≈ 6σ (the log of a noisy average);
  1000 points with the first-order correction (+Var(r)/2M r̄²) show none (< 2σ, the toy's precision);
  Gaussian summaries ≲ 3σ but assume Gaussian peaks; grids at steps ≪ the population's width ≈ 0 (their
  error is a constant factor per star; class probabilities do see it). So per star and class we store:
  log Z₀ at the interim prior with its Monte Carlo error; 1000 posterior points under the interim prior
  (θ, log L, log q), read with the correction; a Gaussian per peak with moments from the full weighted
  set (cross-check and control variate). The population is fitted with the corrected points, and each star's
  points are redrawn once under the fitted population (second pass). ≈ 72 kB per star, 7 TB for 10⁸. Also stored: the νmax marginal on its fine 1-D grid (from the scan). Storage against bias (study 15, Pareto figure c03): in one dimension a fine grid is the best trade, but a grid fine enough along the ≈ 3 parameters the population acts on per class is ≈ 10⁷ cells per star, and the present grid supports a population fit of νmax only (Δν factor, linewidth and the one-mode Γ are 8–25× too coarse). Points scale linearly with dimension but lose efficiency (multiplied across dimensions, ≈ 0.03–0.1 for stars with little signal), so the second pass is needed once ≳ 10⁶ stars share a hyperparameter.
## Open questions (for you)
- **Q1 · Milestone split (D1).** *Answered:* yes, M5 (single star) and M5b (population mixture),
  both before M7.
- **Q2 · Compute budget (D4).** *Answered:* ≤ 2 s per star on one core before JAX.
- **Q3 · Error-scale and jitter calibration on DR3 quiet stars.** *Answered:* later, with the
  systematics fit after M5. M5 uses a constant jitter; the model accepts a map j(Ω, G) (D5).
- **Q4 · Blend terms for every star or only IPD-flagged ones (DP3 cost)?** *Answered (2026-11-09,
  after study 10):* every star. Scan-angle columns (K = 3 per FoV and band) in every class, a broad
  prior by default, widened for stars the IPD statistics flag; the default scale and its dependence on
  the diagnostics are population hyperparameters (M5b). Context and evidence below ("Q4 context").

- **Q5 · The catch-all class.** *Moved to M5b.* Whether a broad free GP protects the other classes
  or competes with `sho` and `long_period` depends on the fixed points of the EM over class
  weights; M5b first builds intuition on those fixed points under the different modelling choices.
  M5 computes evidences for the five classes of the simulator only.
  *Superseded by D10:* the one-mode class is the catch-all for single-periodicity signals; the
  solar-like class is the only constrained one.
- **Q6 · Drift in M5 (DP6).** *Answered:* a long-timescale term per star in every class now; the
  population node d_b(t) in M5b.

## Q4 context: blend terms for every star, or only IPD-flagged ones?

**What the IPD diagnostics measure** (Gaia (E)DR3 `gaia_source`, per source, over all transits):
- `ipd_gof_harmonic_amplitude`: amplitude of the variation of the image-fit goodness of fit (log of
  the reduced χ²) with the scan position angle; `ipd_gof_harmonic_phase` its phase, i.e. the
  position angle of a pair modulo 180°. A large amplitude means the image is not one point source in
  some scan directions: the signature of a partially resolved pair, the mechanism of S2. Literature
  cuts around 0.1 separate single stars from candidate doubles (e.g. Gaia Catalogue of Nearby Stars
  work), with the caveat that a hard cut also removes some real binaries.
- `ipd_frac_multi_peak`: percentage of windows where the image fit found a second peak (a resolved
  double); `ipd_frac_odd_win`: percentage of windows disturbed by another source.
- `ruwe`: the astrometric fit's renormalised unit weight error; > 1.4 flags a poor single-star fit.
  For luminous giants it is also inflated by photocentre motion of large, variable, convective
  surfaces, so it is not a clean blend flag for our targets.
- Holl et al. (2023) attribute DR3's spurious periods mostly to fixed-orientation pairs closer than
  0.5″ and give dedicated statistics (`gaia_dr3.vari_spurious_signals`).

**How often they fire on our targets.** DR3 query, 2026-11-09: G < 13, BP − RP > 1.4, ϖ/σ_ϖ > 5,
M_G < −1 (via ϖ < 10^((9 − G)/5)), `random_index` < 6×10⁷ (a ~3 % random subsample): 11 516 stars.

| statistic | fraction |
|---|---|
| harmonic amplitude > 0.05 / > 0.1 / > 0.2 | 13.1 % / 2.9 % / 0.5 % (median 0.017, 99th percentile 0.15) |
| multi-peak fraction > 0 / > 10 % | 31.4 % / 2.3 % |
| odd-window fraction > 0 | 0.2 % |
| RUWE > 1.4 | 4.6 % |
| any of (amplitude > 0.1, multi-peak > 10 %, RUWE > 1.4) | 9.3 % |

Weak trends: multi-peak flags rise near the Galactic plane (|b| < 5°: 4.1 %), RUWE rises at high
latitude (nearer, brighter giants: 8 % at |b| > 30°), and all flags rise for the brightest stars
(G < 9: 12.8 % any).

**What each option costs or risks.**
- *Every star* (blend columns in the refine for all stars, prior scale from the IPD statistics):
  +0.6 s per star (study 08: 0.9 → 1.5 s, within the 2 s budget). Risk: 36 harmonic columns have
  power at the scanning-law frequencies (0.13–0.4 µHz for the 31.5-day revisit and its sidebands),
  inside our νmax range; marginalised with a proper prior they cost an Occam factor where unused and
  could absorb part of a real mode at those frequencies (lost sensitivity, not false detections).
- *IPD-flagged only* (~9 % of stars by the cuts above): 0.06 s per star on average. Risk: missed
  blends. Study 07 found that even a companion at 2 % of the flux produces false detections in 55 %
  of constant stars; whether the IPD statistics flag a 2 % companion at 0.1–0.5″ is not established
  (the harmonic amplitude scales with the companion's flux, and faint companions likely sit in the
  unflagged bulk). A missed blend is a false detection at the scanning-law frequencies, which feeds
  the population prior.

**A third option: one model, the prior does the selection.** Blend columns for every star, with a
prior scale that is a function of the IPD statistics and a floor, τ_n = max(τ_floor, c ·
amplitude_n): broad for flagged stars, narrow but non-zero for the rest. The marginal likelihood then
decides per star (Occam), there is no hard cut to miss faint blends, and τ_floor and c become
population hyperparameters (the blend fraction and amplitude distribution of DP3) learned in M5b.
The cost is the same as "every star".

**What would settle it** (a short M5.3 experiment, ~1 h, before the decision is final): study 07's
blend dose sets and the baseline with (a) no blend columns, (b) columns for every star with the
IPD-based prior, (c) columns only where a simulated IPD flag fires. False detections on the blend
doses measure (c)'s miss rate; recovery on the baseline measures the sensitivity (b) loses. The
simulator would need an IPD amplitude per blended star (a function of ρ and q from the window
model), which is the missing link between Gaia's flags and our blend parameters.

**Result of the experiment (study 10, 2026-11-09).** Study 07's blend doses (every star blended,
companion flux ratio q) and its baseline, three bands, relative jitter, per-band offsets marginalised;
false detections / true detections / νmax recovered at Λ > 3, 300 stars per set:

| set | no blend columns | columns, τ = 0.003 | columns, τ = 0.03 |
|---|---|---|---|
| baseline (no blends) | 0 / 88 / 64 % | 0 / 86 / 61 % | 0 / 86 / 58 % |
| q = 0.02 | 49 / 91 / 48 % | 2 / 81 / 56 % | 0 / 80 / 59 % |
| q = 0.05 | 55 / 95 / 38 % | 40 / 89 / 46 % | 0 / 83 / 57 % |
| q = 0.1 | 79 / 95 / 32 % | 53 / 91 / 35 % | 0 / 83 / 54 % |
| q = 0.3 | 74 / 96 / 25 % | 71 / 93 / 29 % | 12 / 86 / 47 % |

Mean false detections over the four blend sets, by option and by the (unknown) flux ratio q_det
above which the IPD statistics flag a companion:

| option | q_det = 0.02 | 0.05 | 0.1 | 0.3 |
|---|---|---|---|---|
| never | 64 % | 64 % | 64 % | 64 % |
| flag-only (no columns where unflagged) | 3 % | 15 % | 29 % | 49 % |
| every star, IPD prior (τ = 0.003 where unflagged) | 3 % | 4 % | 14 % | 27 % |
| every star, broad prior | 3 % | 3 % | 3 % | 3 % |

Reading: the broad prior on every star removes blend false detections whatever the IPD
sensitivity, and also restores recovery on blended stars (25–48 % → 47–59 %); its price is on clean
stars, νmax recovery 64 → 58 % (about two standard errors) and detection 88 → 86 %, plus 0.6 s per
star. The narrow floor only absorbs the faintest companions, so "IPD prior" is only as good as the
diagnostics' sensitivity. At q = 0.3 even τ = 0.03 is too narrow (12 % false detections): strong
blends need a larger prior scale, which is what a flag-dependent prior can supply.

## Proposed tasks (once D1–D9 are accepted)
- M5.0 Review and accept D1–D9; answer Q1–Q6. *Done (Q4 open until M5.3).*
- M5.1 Spike: `marginal_likelihood.py` (Woodbury on celerite) and `multiband.py` (D3, checked against
  dense matrices); cost benchmark of screen and refine on self-challenge stars (D4 budget).
- M5.2 `noise_models.py`: error scale, per-star jitter, mixture outlier EM; sky-dependent jitter in the
  simulator. *Done when:* error-scale and outlier doses of study 07, run on single stars, are back
  near baseline.
- M5.3 `object_nuisance.py` (was `nuisance_models.py`) and `instrument_model.py`: FoV offsets, scan-angle harmonics per FoV and band with an IPD-based prior,
  drift basis. *Done when:* blend doses back near baseline.
- M5.4 `signal_models.py` and `class_evidence.py`: every class, amplitude by Laplace, Q and Δν
  marginalised, screen and refine (D4); `LikelihoodGrid` (D7). *Done when:* evidences match brute-force
  grids (and nested sampling on a subset, DP13).
- M5.5 Pipeline: `LightCurveSet` → estimates file (D8) + likelihood file (D7), on self-challenge
  sets and the DR3 epoch fixture (was M3.6).
- M5.6 Validation study: study 07 re-run, class-probability calibration, prior sensitivity (D9);
  "Remedies tested" in the misspecification note. Reporting to read bias directly (your request):
  estimates vs truth with median residual and scatter, interval coverage, confusion matrix and
  reliability diagrams, rates named with their denominators (PLAN.md, M5.6).

## Forward constraints
- **M5b (population mixture):** per-star log Z_nk as functions of the class hyperparameters, or grids
  rich enough to re-weight them (D7); the error scale as an input that can be refit.
- **M7 (blind challenge):** the estimates file of D8, with class probabilities.
- **M9 (JAX):** every part of D2 a pure array function; the multiband reduction (D3) and Woodbury
  carry over unchanged.
- **M10 (SBI):** the same generative model; the likelihood-based evidences become the baseline SBI
  is compared against.

## Log
- 2026-11-09: document opened; P1–P9, decisions D1–D9 proposed, questions Q1–Q6.
- 2026-11-09: M5.0 done. D1–D9 accepted; Q1, Q2, Q6 answered; Q3 deferred (constant jitter, map-ready code); Q4 open until M5.3; Q5 moved to M5b with a study of EM fixed points.
- 2026-11-09: M5.1 done. `marginal_likelihood.py` (Woodbury on any solver) and `multiband.py` (exact
  rank-1 reduction: three bands cost one celerite GP, 60 µs vs 40 µs for G alone) match dense
  matrices to 1e-10. Lean refine adopted (D4). `notes/archive/likelihood.tex` opened.
- 2026-11-09: M5.2 done. `noise_models.py`: error scale per band, jitter (additive or relative)
  marginalised on a grid, outlier mixture by EM with leave-one-out residuals (the posterior-mean
  residual missed spikes a flexible GP absorbs), checked against brute-force 2⁹ sums (10⁻⁴ nats).
  `SkyJitter` in the simulator. Study 09: with relative jitter and the mixture, false detections at
  Λ > 3 are 0–5 % and νmax recovery within a few points of the baseline at every error-scale and
  outlier dose. Lessons (in the likelihood note): nuisance grids must be fine at the refine; band
  centring must be robust, so per-band offsets become marginalised columns in every class (M5.3);
  detection is judged on evidence, not on a percentile of the null.
- 2026-11-09: Q4 answered after study 10: blend columns on every star, broad default prior, widened
  by the IPD statistics; scale and slope to M5b.
- 2026-11-09: M5.3 done. `nuisance_models.py`: band offsets, FoV offsets, blend harmonics with
  τ = max(τ₀, κ A_IPD), drift basis (cosine series, M = 8 per band), `standard_nuisance` (66 columns).
  Study 10 (blends) decided Q4; study 11 (drift): the per-star basis removes drifts up to ~5×10⁻⁴ at no
  cost on clean stars, but not faster/larger ones, which a single star cannot tell from red noise; the
  population node d_b(t) of M5b is required, as planned (DP6).
- 2026-11-09: after your review, nuisance terms are split by level. Object level (band offsets, blend
  harmonics, residual FoV offset): per-star columns, 42 in all. Instrument level (drift d_b(t), shared
  bad epochs, error scale): population nodes (M5b), inputs to each star's likelihood
  (`InstrumentModel` subtracts the drift). The per-star drift basis is a diagnostic, off by default.
- 2026-11-09: the two levels are now separate objects and modules: `instrument_model.InstrumentModel`
  (error scale, outlier rate and width, drift, shared bad epochs that raise the outlier prior) and
  `object_nuisance` (renamed from `nuisance_models`); `noise_models.StarNoise` keeps only the star's
  jitter, and `fit_noise` takes both. Studies 09–11 reproduce their caches exactly (|ΔΛ| < 1e-12).
- 2026-11-09: after your review, the jitter moved to the instrument (`InstrumentModel.jitter`,
  `jitter_map`); the per-star excess (`StarNoise`) is provisional and off by default; DP15 added (a
  miscalibration study, in M5b). Studies 10–11 and 09's outlier sets reproduce exactly; 09's baseline
  and error-scale sets were found to predate the median centring and are rerun.
- 2026-11-09: study 09's baseline and error-scale sets rerun with median centring (their cache predated
  it): numbers moved by 1–3 points; with the excess and mixture, false detections are now 0–5 % (5 % =
  3 of ~63 constant stars at errors ×1.5). Conclusions unchanged.
- 2026-11-09: M5.4 started with a note before code: `notes/archive/evidence.tex` writes out the evidence of
  each simulator class (model, likelihood, D6 prior, integral, cost). Two class-model choices are
  open there (sinusoids: one or greedy up to three; long-period: red noise alone or with the long
  secondary period), and a third about integration: brute-force grids cost ~10⁵ evaluations
  (~30 s on one CPU core) per star, which a batched GPU evaluation may afford without the screen and
  refine of D4. So whether the likelihood moves to JAX before M5.5 is decided before the
  integration scheme is built and validated against nested sampling (DP13).
- 2026-11-10: M5.4a done: the one-mode class's (ν, Γ) prior is Jeffreys' (closed-form Gaussian Fisher
  matrix, per star); study 12 shows it for a typical star (73 % of the mass in the coherent strip, almost
  none on red noise, nearly uniform per unit ν). Solar-like priors stay physical.
- 2026-11-10: M5.4b done: `waveforms.CLASSES` = solar_like, mode, constant; `ModeSignal` (σ, ν, Γ), exact at
  both edges (Γ = 0 drawn as Gaussian cos/sin coefficients, ν = 0 critically damped); `SHOMode.from_pole`;
  `ModePopulation` (coherent / red noise / resolved, 12.5 / 75 / 12.5 %, periods and knees 5–1000 d,
  Q 1.5–100, amplitude 0.3 dex about the relation); `MISSPECIFIED_CLASS_WEIGHTS` keeps sinusoids and long
  secondary periods for study 07's "classes" and "all" sets. Truth files gain `linewidth` (µHz). Study 07's
  cached sets predate it: their one-SHO stars are relabelled `mode` (an SHO is a mode); the numbers are
  unchanged and the sets are redrawn in M5.6. Draws from each star's Jeffreys prior come with M5.4e.
- 2026-11-10: M5.4c done. `signal_models.py`: `mode_kernel(σ, ν, Γ)` (celerite `ComplexTerm` with c = 0 on
  the coherent edge, matching a dense likelihood to 1e-12; `SHOTerm` at Q = ½ on the red-noise edge, with
  celerite's critical-damping eps lowered from 1e-5 to 1e-9 in `SHOMode.term`, kernel error 5e-6 → 5e-10
  σ²), `Constant`, `OneMode`, `SolarLike` (the simulator's template, parametrised by the central mode's
  linewidth Γ = νmax/Q with a shared Q), `MODELS`, `solver_factory`. Each class's kernel equals the
  simulator's for the same parameters; every multiband likelihood equals a dense one.
- 2026-11-10: M5.4d done (D11). The likelihood core is JAX on tinygp: `GPSolver` (replacing
  `CeleriteSolver`), `MultibandSolver` with segment sums, Woodbury in `jax.numpy`, the outlier EM as a
  `lax.while_loop` with the same stopping rule, the jitter grid as a `vmap`, `Marginal` and `NoiseFit` as
  NamedTuples; `signal_models` builds tinygp SHO terms (coherent edge at Γ = 1e-12 d⁻¹, one code path),
  the solar-like terms from `stars.solar_like.template_modes`, shared with the simulator's celerite kernel.
  Tests against dense matrices unchanged; a class likelihood compiles, batches and has the gradient of
  finite differences. Studies 09–11 reproduce their cached Λ: 48 comparisons (3 stars × baseline and one dose
  × every variant, the outlier EM included), max |ΔΛ| = 2.8e-11, median 3e-13. Study 08 runs on the new
  API (not rerun).
- 2026-11-10: M5.4e done. Priors as inputs (`star_inference/class_priors.py`) built by
  `population_inference/evidence_priors.py` from the population and Gaia L, Teff (D6; residuals of log
  νmax, log c, log σ are N(0, 1) on population draws). Evidences (`class_evidence.py`): Laplace in ln σ per
  cell (6 Newton steps, forward-mode derivatives through the EM; within 0.05 nats of a dense quadrature),
  EM γ fixed per cell (D5), cells mapped in batches; one-mode masses from the star's Jeffreys prior (dense
  Fisher by `jax.jacfwd`, matches the numpy computation to 1e-6); `LikelihoodGrid` (D7). A coherent star
  goes to the one-mode class with P > 0.99 and the right cell; a quiet star is undecided (evidences within
  1 nat), the honest answer at an amplitude prior a third of the noise. ~5 s per star on one CPU with
  coarse solar-like cells. To watch in M5.4f: coherent peaks are narrower than the 1/2T frequency step at
  high signal-to-noise; the νmax prior's outlier tail is truncated at ±4 core widths.
- 2026-11-10: one-mode prior revised (D10). After reviewing the volume effect and misspecification at the
  population level (evidence note, Sec. "From per-star evidences to the population"), the default per-star
  (ν, Γ) prior is the simulator's generator, the same for every star; Jeffreys is an option
  (`evidences(..., mode_mass="jeffreys")`, `ChallengeConfig(mode_prior="jeffreys")`). The generator's cell
  masses (`class_priors.one_mode_log_mass`) are exact on the edges and integrated per cell in ln ν for
  resolved modes (256 nodes, 7e-5 relative, ~0.05 s per grid), and match draws from `ModePopulation`. The
  default self-challenge sets are now drawn from the inference's own prior.


- 2026-11-11: M5.4f, first nested-sampling check (one strong coherent star): the solar-like grid's log Z was 20 nats below nested sampling's, because the νmax prior's outlier tail was truncated at ±4 core widths and a non-solar-like star's best solar-like fit lies there. `solar_like_cells` now continues ln νmax to ±4 sd of the outlier component in steps of 0.01 (`numax_axis`): 883.72 against 883.50 ± 0.16 (883.23 at steps of 0.005; 0.02 and 0.05 miss by +0.9 and −4: the tail likelihood is spiky). About 3×10⁴ solar-like cells, 2.3× before. Nested sampling cost 70 min for one class on one star. Diagnosed in notes/archive/evidence.tex Sec. "The νmax tail" (figure e02): the tail peak is ≈0.01 wide in ln νmax, the narrowest solar-like linewidth (Γ/νmax = 0.01), so the 0.01 tail step breaks the half-linewidth rule; open: keep 0.01, 0.005 everywhere, or per-linewidth steps.
- 2026-11-11: after the tail check, the integration method reviewed (evidence note Sec. "Where the bias comes from, and what else we could do"): which grid errors the population feels (class fractions robust on decisive stars; hyperparameters not), nested sampling as the reference, importance sampling as the replacement, a normalising-flow proposal later (D12 proposed; PLAN DP16, M5c).
- 2026-11-11: D12 accepted (your call: correctness first; the evidences are computed once, in parallel on GPUs, and reused by every later analysis). M5c pulled ahead of M5.5: scan on a coarse alias-complete grid, optimise each peak, importance-sample from a Student-t mixture with a defensive prior component, store log L and log q per point. M5.4f closed with its first result (the νmax tail); its nested-sampling comparisons move to M5c.5, against the new scheme.
- 2026-11-11: study 15 (compression bias, `notes/archive/compression.tex`): what the per-star step stores and how the population reads it, added to D12; M5c.4 and M5c.5 extended with the correction, the control variate, the second pass, and the tests the toy does not cover (several dimensions, non-Gaussian peaks, far aliases, class fractions).
- 2026-11-11: study 16 (realistic stars, `notes/archive/compression.tex` Sec. "Realistic stars"): per-peak mixtures fitted to an independent importance-sampled set follow the one-mode posterior well for stars with a signal (median weight efficiency 0.94) and badly for stars with no signal (0.3–0.4: a flat prior with alias spikes); Student-t (ν = 4) tails are too heavy. The control variate (exact identity) did not beat the summary alone at M = 100–300: narrow, distant populations weight the posterior's tails, where the summary is worst. Next: a prior component in the summary, Gaussians or fitted ν, a regression control variate, a population-level realistic test. Until then D12's compromise stands (corrected points + second pass; summaries as a cross-check). The study needed a peak zoom: a strong coherent mode is 30× narrower than the scan's 1/4T step (M5c.2).
- 2026-11-11: study 16, second round: a prior component in the summary (kept if it earns 2 nats), ν chosen per region, and the regression control variate (β = Cov(wr, r)/Var r). With the better-fitting family the 300-point control variate is within 0.001–0.06 nats for stars with a clear signal (about 1000 points' accuracy at a third of the storage); it still fails for the no-signal star (efficiency 0.2–0.4) and the summary alone is unsafe in the tails (13 nats once). D12's compromise stands; next candidates: a flat-plus-spikes summary for weak stars, or points for weak stars and summaries for strong ones, chosen by the efficiency.
- 2026-11-11: study 16, round 3 (reproducible): seeds were drawn from Python's per-process string hash (studies 13 and 16), so earlier runs each drew a different reference (up to 0.3 nats of test noise); now crc32. Added the adaptive histogram (a 1-D/2-D piecewise-constant flow, exact E_q̂[r]) and an adaptive choice by efficiency; prior stratum ≥ 5 %. At typical population priors every estimator is within a few hundredths of a nat (test resolution); all fail for narrow priors far from a star's posterior, where the per-star set has no points: richer families do not fix that, the second pass does. Deciding test: population-level on realistic stars.
- 2026-11-11: M5.5a done. `star_inference/evidence_pipeline.py`: `prepare` (rows centred per band, the 42 object columns when FoV and scan angle are present, the instrument model, the priors from a callable of the `Source`, D6) builds a picklable `StarJob` in the calling process; `run` computes the three class grids, in worker processes if asked; failures become a per-star status. `PopulationPriors` (population_inference.evidence_priors) supplies the priors; the runner cannot import the population layer.
- 2026-11-11: M5.5b done. `star_inference/pipeline_files.py`: the estimates file (M3 columns plus D8's log_z_k, p_k, detected = p_SL > ½, log Bayes factor SL vs the weighted others, νmax/Δν/Q quantiles from the solar-like posterior over cells, the one-mode best (ν, Γ) and regime masses, status; class weights and settings in the header) and the likelihood file (D7: per class, ragged cell tables with θ, log w, log L, σ̂, its width; `read_likelihoods` rebuilds each `LikelihoodGrid`). Not yet in the estimates: Q for one-mode, jitter, n_outlier_rows, prior_dominated (DP12 open).
- 2026-11-11: M5.5c (self-challenge part) done, study 17: 40 stars file to files (`run_pipeline`); 32/40 classes right (all constant and solar-like; 7 weak one-mode stars, amplitude ≤ 0.5 × noise, called constant with p 0.4–0.9); νmax median error 0.004 dex, 16–84 % coverage 0.79; 228 s per star per worker (~400 core-s): GPU batching (M8) is required at scale. The DR3 epoch fixture moves to M8.0: it needs a DR3/DR4 epoch-photometry reader and the stars' L and Teff, the same work as the DR4 reader.
