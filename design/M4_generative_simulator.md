# M4 Generative simulator

## Status
**Done** (tag `m4`, 2026-11-09). Accepted 2026-11-08 (M4.0); Q6 answered in M4.4. Opened after M3 closed (tag `m3`). First review the same day:
Q1–Q3, Q5, Q7 answered and D3–D5, D8 revised accordingly; D5 rewritten around one graphical model.
Q4 answered (population node); Q6 (amplitudes) still open, needed by M4.4. No tasks are ticked until M4.0 accepts D1–D8.

M4 builds the generative model of Gaia light curves: who the stars are, what signal each one
makes, what the instrument does to it, and what goes wrong with individual rows. It writes
challenge files through the M3 writer, with a hidden truth file. Its second job, and the reason
this document is long, is **model misspecification**: the simulator must be able to produce
things our inference does not model, so we can measure what breaks before DR4 and before the
colleague's files do it for us.

## What we already know (from the studies and notes)
- **Sampling is the limit, and aliases sit on the physics.** Gaia's window has strong spacings at
  1/yr, 1/63 d (precession) and 2/63 d (31.5-day revisits); for some νmax the alias spacing equals
  Δν, so a mode and its alias look like two radial orders (`notes/archive/seismology.tex`, Sec. 3).
- **The template GP works where periodograms fail**, because a window alias rarely has the Δν
  spacing the template expects. That protection is weakest exactly at the alias–Δν crossings.
- **Systematics are already sketched** (`notes/archive/seismology.tex`, "Systematics"): per-FoV offsets
  and cos 2ψ, sin 2ψ, marginalised as regressors (`star_inference/nuisance_regressors.py`), fix a
  toy case with spurious peaks at 23–77 d. Nothing else is simulated, and the inference is only
  ever run on data drawn from the same model it assumes.
- **Outliers so far are star-level and in Gaia luminosity, not in light curves.** On the 172 stars
  with bad Gaia luminosities (`notes/archive/hierarchical.tex`), νmax recovery is 85 % with no prior, 81 %
  with the hierarchical prior and its outlier component, 70 % with a fixed naive prior. The
  hierarchical model beats the naive prior but still loses to the data alone: a broad outlier
  component is not free. **Light-curve outliers (bad rows) have never been simulated.**
- **The star models are all GPs of SHO terms** (`stars/star_model.py`): `SolarLikeStar`,
  `MultiModeStar`. Q is drawn when simulating but only profiled over {8, 40} when inferring, and
  never reported.

## What the literature adds
- **Scan-angle-dependent signals produce spurious periods** (Holl et al. 2023, A&A 674, A25,
  "Gaia DR3: Gaia scan-angle-dependent signals and spurious periods"). Sources with structure,
  mainly optical pairs closer than about 0.5″ with a fixed orientation, and galaxy cores, bias the
  image parameters. The bias is a function of the scan direction relative to the pair, so the
  scanning law turns it into periodic photometric (and astrometric) signals. Simulations reproduce
  the observed pattern of spurious periods on the sky. DR3 removed the worst cases from the
  variability tables but not from `gaia_source`, and the paper gives statistics to flag affected
  sources.
- **Low-level calibration systematics remain in DR3 epoch photometry** (Eyer et al. 2023, the
  DR3 variability summary, which refers to Evans et al. 2023 for their impact). A G-band signal
  depending on scan angle and correlated with the IPD goodness-of-fit harmonics has also been
  reported, with its cause still open. Calibration also changes around decontamination events.
- **Rejected transits** are flagged per transit (`rejected_by_photometry`,
  `rejected_by_variability`), and NaN or non-positive fluxes are dropped before the variability
  analysis. Our M3 clean-up mirrors this.

## Problems

| # | problem | decision |
|---|---|---|
| P1 | The simulator only makes what the inference assumes, so it cannot measure misspecification | D1 |
| P2 | Systematics are added as regressors in frequency-agnostic form, but nothing generates the ones Gaia actually has (higher scan-angle harmonics, per-FoV structure, drifts shared by all stars) | D3 |
| P3 | Every simulated star is solar-like. The colleague, and DR4, will include sinusoids, single SHOs, coherent pulsators, long-period and constant stars | D2 |
| P4 | No row-level outliers or non-Gaussian noise exist anywhere | D4 |
| P5 | The simulated population and the hierarchical prior are written separately, so they can drift apart | D5 |
| P6 | Q (mode damping) is simulated but never inferred or reported, yet it is a natural discriminant between real stochastic modes (Q ~ 5–100) and coherent instrumental or alias signals (Q → ∞) | D6 |
| P7 | Truth has no schema beyond νmax and Δν; SBI (M10) and scoring need every parameter | D7 |

## Decisions
D1–D8 **accepted** 2026-11-08 (M4.0).

- **D1 · One generative model, with every component switchable; misspecification is a
  first-class output.**
  - The simulator is a chain of independent components:

    ```
    population → star class z → signal (per band) → instrument (sampling, systematics)
               → noise (per row) → row outliers → exchange file + truth
    ```

  - Each component has an "off" setting and a "matches the inference" setting, plus richer
    settings the inference does not model.
  - **Misspecification matrix:** for each richer component, simulate with it on and run the
    current inference unchanged. Record how νmax and Δν recovery degrade and where false
    detections appear (by νmax, ecliptic latitude, G). This is M4's main study, `studies/07`.
  - **Principle: M4 measures, M5 models.** M5 adds to the likelihood only the components whose
    matrix entries show real damage. This keeps the inference model as small as the data allow.

- **D2 · A waveform library behind one protocol, not only GPs.**
  - `Signal` protocol: `draw(t, band, rng) -> y` (relative flux) and `truth() -> dict`.
    GP signals implement it through their `StarModel` kernel (exact draw). Deterministic signals
    evaluate a function.
  - Classes in v1:

    | class | model | why |
    |---|---|---|
    | `solar_like` | current template: modes at νmax + kΔν, granulation | the physics |
    | `sho` | one SHO term, any Q (including unphysical) | the colleague's "SHO"; tests whether the template is fooled by a single damped mode |
    | `sinusoid` | sum of K coherent sinusoids | the colleague's "simple sinusoid"; coherent pulsators; mimics Q → ∞ |
    | `long_period` | red noise (low-Q SHO or power law) plus an optional slow sinusoid | Miras and SRs among luminous giants; shares the 50–500 d range |
    | `constant` | nothing | false-positive rate |

  - **Band dependence:** each class has an amplitude ratio BP/G and RP/G; pulsation ratios
    depend on Teff. Instrumental signals get their own ratios (D3), which is what makes the
    colour channels a discriminant.
  - The colleague's waveforms will not be identical to ours. Nothing in the inference may assume
    a class exists only because our simulator makes it.

- **D3 · Systematics are functions of the instrument state, never of frequency.**
  - Each systematic is written as a function of what Gaia knows at each transit: FoV f, scan
    angle ψ, time t, magnitude G, and for blends the pair geometry. The scanning law then
    produces the right spurious periods (6 h spin, 63 d precession, 1 yr, and their
    combinations) by itself. We never inject "a signal at 63 d"; we inject what causes it.
  - Components in v1:

    | id | systematic | generative form | inference today |
    |---|---|---|---|
    | S1 | FoV offset | constant per FoV and band | modelled (regressor) |
    | S2 | scan-angle signal (blend or extended source) | Σ_k a_k,f cos(2k(ψ − θ)) for k = 1…K, per FoV f, θ the pair orientation, amplitude set by pair separation and flux ratio | only k = 1 modelled; K > 1 and per-FoV amplitudes are misspecification |
    | S3 | slow calibration drift, shared by all stars | one long-timescale GP in t (hundreds of days) plus steps at decontamination epochs, the same for every star of a band and magnitude range | not modelled |
    | S4 | underestimated errors | σ_true = s·σ_reported, plus jitter | not modelled |

  - S2 follows the mechanism of Holl et al. (2023), not their measured statistics. A fraction of
    stars is "blended" (their own class flag in the truth), with separation and flux ratio drawn
    from a simple distribution.
  - S2's harmonic form is a mechanism-level model. Fitting its amplitudes and harmonic content to
    DR3 epoch photometry of known blends, and preparing the same for DR4, is planned later (PLAN.md,
    "Later milestones"; answer to Q1).
  - S3 is *population-level*: the same drift d_b(t, G) appears in every star of band b and
    magnitude range at the same epochs. It is the node φ_sys of the hierarchical graph (held fixed
    until now). M4 simulates it as a shared node; learning it from the population is a later
    milestone (Q4).
  - Magnitude-dependent effects (gating, window-class changes at G ≈ 11–13, right in our range)
    are parked: no generative form we trust yet.

- **D4 · Two kinds of outliers, kept apart.**
  - **Row outliers** (per transit): a mixture per row. With probability ε the row is replaced by
    one of: a spike (flux × or + a heavy-tailed draw), a scaled flux, or a value from the wrong
    FoV. Clusters of outliers at one epoch across many stars are possible (shared bad
    calibration). Heavy-tailed noise (Student-t with ν dof) is a separate switch. Truth records
    every outlier row (`/truth_rows`).
  - **Star outliers** are the star class z of D2 (a non-solar-like star, a blend) plus the Gaia
    luminosity outliers that already exist. A categorical z ~ Cat(π), with π a population
    hyperparameter, chooses the "physics branch" or another branch. This is the categorical you
    described, and it is the same structure as the outlier flag of the hierarchical model,
    extended from two states to one per class.
  - π is learned from data, not fixed (answer to Q2). The simulator takes π as an input, with a
    realistic default for bright luminous giants; inference may start from that guess or from a
    high-entropy one. Learning π in the hierarchical model comes later (answer to Q3); M5 starts
    with per-star model comparison.
  - The clean-up (M3) never touches these rows: outliers are part of the test. Only unusable
    rows (NaN, σ ≤ 0, flagged) are dropped.

- **D5 · One graphical model; the simulator samples it, the inference evaluates it.**
  - The hierarchical model and the simulator are the same joint distribution
    p(ψ, θ, D) = p(ψ) Π_n p(θ_n | ψ) p(D_n | θ_n, φ_sys), seen from two sides: the simulator draws
    from it, the inference conditions on D. Misspecification is then explicit: it is the set of
    nodes the simulator runs in a richer setting than the inference.
  - The graph splits in two halves along the layering, each half both samples and evaluates:
    - **population half**, in `population_inference/` (answer to Q5: physical relations stay
      there): p(θ_n | ψ), i.e. (M, L, Teff) → (νmax, Δν), class z ~ Cat(π), amplitudes, Gaia
      luminosity outliers. Its model object gets `sample(ψ, n, rng)` next to its existing
      log-density.
    - **star half**, in `simulation/` (and `stars/`): p(D_n | θ_n, φ_sys), i.e. signal by class,
      sampling, systematics, noise, row outliers. Its inference counterpart is the likelihood in
      `star_inference/`.
  - The full joint draw composes the two halves, so it lives where both may be imported:
    `validation/self_challenge.py` (rank 6). SBI (M10) uses the same composition.
  - Every node is a small object with explicit parameters, a `sample` and, where tractable, a
    `log_prob`, so nodes can be swapped or made richer later without touching the others
    (answer to Q7: modular now, extended when the colleague's files arrive).
  - Amplitudes are a node of the population half (Q6, open).

- **D6 · Q and amplitude are truth parameters, and candidates for estimates.**
  - Truth records Q, the mode amplitude, the granulation parameters, the class and the
    systematics parameters of every star.
  - The misspecification study (D1) reports, for false detections, the posterior or profiled Q.
    The hypothesis to test is the one you raised: aliases and instrumental signals are fitted best
    with an unphysically high Q, and real stochastic modes are not. If it holds, M5 infers Q (and
    the amplitude), and Q joins the estimates file as an extra column (schema v1 allows it).

- **D7 · Truth schema by class.** `/truth` keeps the M3 columns (`source_id`,
  `variability_class`, `numax`, `dnu`) and adds `amplitude`, `Q`, `blended`, `pair_separation`,
  `pair_flux_ratio`, `pair_angle`, `error_scale`, plus the class-specific parameters as extra
  columns (NaN where they do not apply), each with a `units` attribute. A `/truth_systematics`
  table holds the shared drift S3 (time grid and values per band). One parameter schema serves
  the truth file, SBI training labels (M10) and scoring.

- **D8 · Placement** (all in `simulation/`, which may import `observations/` and `stars/`):
  - `waveforms.py`: the `Signal` protocol and the classes of D2;
  - `systematics.py`: S1–S4;
  - `outliers.py`: row outliers and heavy-tailed noise;
  - `star_populations.py`: extended (D5), with the class mixture;
  - `star_data.py`: the star half of D5, (θ_n, epochs, φ_sys, rng) → rows of all bands;
  - the joint draw and the challenge files (exchange + truth through `observations/hdf5_files.py`)
    go in `validation/self_challenge.py`, which may import both halves (D5);
  - `light_curves.py` keeps the exact GP draw.
  Every function takes an explicit `rng`, and vectorises over stars where it can (SBI, M10).

## Open questions (for you)
- **Q1 · Which systematics in v1?** *Answered:* S1–S4, with S2 as a harmonic series per FoV.
  Fitting S2 to DR3 blends, and preparing it for DR4, is a later task (PLAN.md note).
- **Q2 · Which star classes, and in what proportions?** *Answered:* the five of D2, with a realistic
  mixture by default; π is learned from data (start from a realistic or a high-entropy guess).
- **Q3 · How far into the inference does the categorical go in M5?** *Answered:* per-star model
  comparison first; the class mixture in the hierarchical model later.
- **Q4 · Shared systematics (S3) in the inference.** *Answered:* a population-level node d_b(t)
  (per band and magnitude range), shared by all stars and learned from many stars together, like
  Kepler's cotrending basis vectors; it fills φ_sys in the hierarchical graph. M4 simulates it as
  one shared curve; learning it is a later milestone (it needs many stars at once).
- **Q5 · Where do the physical relations live?** *Answered:* in `population_inference/`. D5 now
  composes the two halves of the graph in `validation/` instead of moving relations down.
- **Q6 · Realistic amplitudes and noise.** *Answered:* a learned amplitude relation,
  log A = log A₀ + b log(νmax/µHz) + c log(Teff/5934 K) + N(0, σ²), whose coefficients are
  population hyperparameters. Starting point: the Kepler red-giant fit of Mosser et al. (2012,
  Table 3, all giants), A_bol = 860 ppm (νmax/µHz)^−0.71, with the band factor (Teff/5934 K)^0.8 of
  Ballot et al. (2011) (c = −0.8) and 0.1 dex scatter (Huber et al. 2011). That fit covers
  νmax ≈ 3–200 µHz; our range (≈ 0.03–5 µHz) is an extrapolation, and Yu et al. (2020) find the
  scaling relations themselves drift below νmax ≈ 3 µHz. A calibration on OGLE small-amplitude red
  giants (amplitude ∝ L^≈0.9, Soszyński et al.) is the planned alternative starting guess; it
  needs a normalisation we do not have yet (PLAN.md note).
- **Q7 · What will the colleague simulate?** *Answered:* not needed now. Build modular nodes;
  extend them when his files arrive.

## Proposed tasks (once D1–D8 are accepted)
- M4.0 Review and accept D1–D8 (Q4 and Q6 may stay open: Q4 is for a later milestone, Q6 is
  needed by M4.4).
- M4.1 `simulation/waveforms.py`: the `Signal` protocol and the five classes, per band. *Done
  when:* each class draws at any epochs, its PSD (GP classes) or amplitude (deterministic) matches
  its truth, and band ratios hold.
- M4.2 `simulation/systematics.py` and `simulation/star_data.py`: S1–S4 as functions of (f, ψ, t, G, pair geometry). *Done
  when:* a test shows S2's periodogram peaks at the scanning-law combination frequencies
  predicted from ψ(t), with no frequency put in by hand.
- M4.3 `simulation/outliers.py`: row outliers, heavy tails, error scaling; every outlier row in
  the truth.
- M4.4 Population half (D5): `sample(ψ, n, rng)` in `population_inference/` for (M, L, Teff) →
  (νmax, Δν), class z ~ Cat(π), amplitudes (Q6), Gaia outliers; a test that samples and the
  existing log-density agree.
- M4.5 `validation/self_challenge.py`: the joint draw and a self-challenge set (exchange + truth
  files) that validates, cleans and reads through M3 exactly like the colleague's files.
- M4.6 `studies/07_misspecification.py` and a section in the notes: the misspecification matrix
  of D1 with the current inference (sinusoid least squares, template GP with and without
  regressors), alias maps by νmax and sky position, and the Q diagnostic of D6.

## Forward constraints (what later milestones need from M4)
- **M5 (single-star pipeline):** the misspecification matrix decides which systematics, outlier
  models and alternative classes the likelihood gets; the self-challenge files are its test set.
- **M7 (blind challenge):** the same scoring code runs on our self-challenge and on the colleague's
  files.
- **M9 (JAX):** generators are pure functions of (parameters, epochs, rng), vectorised over stars.
- **M10 (SBI):** the generator is the simulator SBI trains on; truth schema = training labels;
  every component samplable from a prior; misspecification components double as robustness
  tests for the learned posteriors.

## Log
- 2026-11-08: document opened; P1–P7, decisions D1–D8 proposed, questions Q1–Q7. Draws on the
  seismology and hierarchical notes, Holl et al. (2023) on scan-angle signals, and Eyer et al.
  (2023) on residual DR3 systematics.
- 2026-11-08: first review. Q1 (harmonic S2 now, DR3/DR4 fit later), Q2 (realistic mixture, π
  learned), Q3 (class mixture later), Q5 (relations stay in `population_inference/`), Q7 (modular,
  extend later) answered. D5 rewritten: one graphical model, two halves, composed in
  `validation/`. Q4, Q6 open.
- 2026-11-08: Q4 answered: the shared drift is a population-level node (φ_sys), learned later.
- 2026-11-08: M4.0 done; D1–D8 accepted. Q6 (amplitude relation) open until M4.4.
- 2026-11-08: M4.2 done. S2 is a harmonic series in 2(ψ − θ) per band and FoV, with coefficients
  from a window mechanism (Gaussian image in a 12 × 12-pixel G window). With no frequency put in,
  its periodogram peaks at the precession frequency ± n/yr (n ≤ 2) at ecliptic latitudes 0–85°
  (≈ 54–97 d periods): exactly the long-period range. S3 steps at the ends of DR3 gaps longer
  than 2 d. The star half (`star_data.py`) keeps per-row parts (signal, each systematic, noise).
- 2026-11-08: M4.3 done. Row outliers: spike (heavy-tailed, mostly positive), scaled, foreign
  (another source's flux; stands in for the "wrong FoV" case), per row or per transit; bad epochs
  shared by all stars (`EpochClusters`, population level); Student-t noise in the error model.
  The star half records every outlier row and its type.
- 2026-11-08: M4.4 done. `population_inference/population_model.py` samples the population half
  (luminosity, giant-branch Teff, mass, scaling relations with f and s, Gaia L/T with outliers,
  anchors, class z ~ Cat(π), amplitudes) and builds each star's signal. With the exact (νmax, Δν),
  the existing EM E-step gives calibrated mass posteriors (z-scores mean < 0.05, std 1 ± 0.05) and
  outlier probabilities for the sampled stars: simulator and inference are one model. Default
  population: νmax ≈ 0.04–3.6 µHz (5–95 %), amplitudes ≈ 0.4–14 mmag, Teff ≈ 3400–4200 K.
- 2026-11-08: M4.5 done. `validation/self_challenge.py` composes the two halves: population sample,
  shared drift and bad epochs (drawn once), then per star DR4 epochs at a uniform sky position,
  S1, S2 for blends, S4, row outliers; relative flux → Gaia flux from the star's mean magnitudes;
  a few unusable rows; shuffled rows. Every component has a switch (`ChallengeConfig`;
  `matching_inference()` turns off everything today's inference does not model). The truth file
  carries star parameters (frequencies in µHz with `units`), outlier rows in file order, the
  shared drift and bad epochs, and ψ as header attributes. 200 stars take < 1 s; the files pass
  validation, clean-up (exactly the 6 unusable rows dropped) and reading. The validator caught a
  float `source_id` in our own truth writer during development.
- 2026-11-09: M4.6 done; M4 closed (tag `m4`). Study 07 (`notes/archive/seismology.tex`, "Misspecification"):
  9 sets × 300 stars, current methods unchanged. Damage in order: underestimated, heavy-tailed
  errors (template GP 56 → 12 % recovered, 100 % constant stars detected; least squares keeps 40 %),
  row outliers (2 % of rows: 30 %, 68 % false), blends (28 %, 80 % false; profiling cos/sin 2ψ
  barely helps; false peaks near the 31.5-d revisit), shared drift (100 % false at the lowest
  frequencies, real modes barely affected). FoV offsets and shared bad epochs are mild. The template
  "detects" 99 % of long-period variables. Q of a one-SHO fit flags coherent signals (48 % at
  Q ≥ 300 vs 14 % for real modes) but not instrumental ones (low Q, like real modes fitted by one
  SHO). Verdict for M5 (D1, "M5 models"): Student-t / outlier noise with a fitted error scale, a
  fitted amplitude, scan-angle harmonics per FoV, a long-timescale or population drift term, and
  per-star model comparison against non-solar classes; Q inferred inside the template only.
- 2026-11-09: study 07 moved to its own living document, `notes/archive/misspecification.tex`, with the
  graphical model, the equations of every component, dose-response (5 components × 4 levels), the
  noise split (error scale vs variance-matched tails: the scale does the damage, tails at equal
  variance do not), priors under misspecification, recovery by νmax and latitude, and the Q
  diagnostic. Ranking for M5 unchanged except that "heavy tails" is replaced by "error scale".
