# M4 Generative simulator

## Status
**Proposed** (2026-11-08). Opened after M3 closed (tag `m3`). Decisions D1–D8 and questions
Q1–Q7 wait for review; no tasks are ticked until M4.0 accepts them.

M4 builds the generative model of Gaia light curves: who the stars are, what signal each one
makes, what the instrument does to it, and what goes wrong with individual rows. It writes
challenge files through the M3 writer, with a hidden truth file. Its second job, and the reason
this document is long, is **model misspecification**: the simulator must be able to produce
things our inference does not model, so we can measure what breaks before DR4 and before the
colleague's files do it for us.

## What we already know (from the studies and notes)
- **Sampling is the limit, and aliases sit on the physics.** Gaia's window has strong spacings at
  1/yr, 1/63 d (precession) and 2/63 d (31.5-day revisits); for some νmax the alias spacing equals
  Δν, so a mode and its alias look like two radial orders (`notes/seismology.tex`, Sec. 3).
- **The template GP works where periodograms fail**, because a window alias rarely has the Δν
  spacing the template expects. That protection is weakest exactly at the alias–Δν crossings.
- **Systematics are already sketched** (`notes/seismology.tex`, "Systematics"): per-FoV offsets
  and cos 2ψ, sin 2ψ, marginalised as regressors (`star_inference/nuisance_regressors.py`), fix a
  toy case with spurious peaks at 23–77 d. Nothing else is simulated, and the inference is only
  ever run on data drawn from the same model it assumes.
- **Outliers so far are star-level and in Gaia luminosity, not in light curves.** On the 172 stars
  with bad Gaia luminosities (`notes/hierarchical.tex`), νmax recovery is 85 % with no prior, 81 %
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

## Decisions (proposed)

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
  - S3 is *population-level*: the same drift appears in every star at the same epochs. That makes
    it estimable from many stars together, and it is the node φ_sys of the hierarchical graph
    (held fixed until now). M4 simulates it; whether the inference learns it is Q4.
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
  - The clean-up (M3) never touches these rows: outliers are part of the test. Only unusable
    rows (NaN, σ ≤ 0, flagged) are dropped.

- **D5 · The population is drawn from the hierarchical model itself.**
  - `simulation/star_populations.py` draws (M, L, Teff) → (νmax, Δν) through
    `population_inference/scaling_relations.py`, with the same scatters, offsets and outlier
    fraction as the hierarchical prior. So the simulator and the prior cannot drift apart, and a
    hyperparameter set ψ fully specifies a simulated population.
  - *Layering:* `simulation/` is before `population_inference/`, so it may not import it. The
    scaling relations and solar references used by both move down to `stars/` (or a new
    `stars/scaling_relations.py`), and `population_inference/` imports them. This partly reverses
    M2b D2; see Q5.
  - Amplitudes follow a scaling relation (A ∝ νmax^−α, Teff-dependent) instead of a fixed `amp`,
    so S/N is realistic across νmax.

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
  - `challenge.py`: assemble everything into an exchange file and a truth file through
    `observations/hdf5_files.py`;
  - `light_curves.py` keeps the exact GP draw.
  Every function takes an explicit `rng`, and vectorises over stars where it can (SBI, M10).

## Open questions (for you)
- **Q1 · Which systematics in v1?** The proposal is S1–S4. Is S2 with harmonics up to K = 3 and
  per-FoV amplitudes the right level of realism, or should we first fit its form to DR3 epoch
  photometry of known blends (which needs the DR3 fixture, now in M5)?
- **Q2 · Which star classes, and in what proportions?** The proposal is the five of D2. Proportions
  matter for false-positive rates. Should round 1 of the self-challenge use "realistic" mixture
  weights (most stars at G < 13 among luminous giants are LPVs or solar-like) or equal weights to
  test each branch?
- **Q3 · How far into the inference does the categorical go in M5?** Options: (a) per-star model
  comparison (solar-like vs `sho` vs `sinusoid` vs `long_period` vs `constant`), reported as
  `log_bayes_factor`; (b) the class mixture inside the hierarchical model, with π learned.
  (a) first, (b) later, seems natural.
- **Q4 · Shared systematics (S3) in the inference.** Simulating a drift common to all stars is
  easy. Learning it is a population-level problem: one more hierarchical node, fitted from many
  stars at once. Do we want that as a goal (it fits the 10⁸-star picture), or treat S3 per star
  as a long-timescale GP term?
- **Q5 · Moving the scaling relations below `simulation/`.** D5 needs the generator and the prior
  to share the relations. That means `stars/scaling_relations.py` (solar references, the M, L, T
  relations) imported by both, undoing part of M2b D2. Alternatively the generator takes the
  relation matrix as plain numbers passed in by the caller. Preference?
- **Q6 · Realistic amplitudes and noise.** Today `amp` is a free number. Which amplitude relation
  should we adopt (A(νmax, Teff) from Kepler giants, extrapolated to luminous giants)? This sets
  the S/N of every star and hence every recovery fraction.
- **Q7 · What will the colleague simulate?** Waveforms (sinusoid, SHO, …), outlier types, his own
  systematics or none. The kit asks him; his answer may reorder M4's priorities.

## Proposed tasks (once D1–D8 are accepted)
- M4.0 Review and accept D1–D8; answer Q1–Q6.
- M4.1 `simulation/waveforms.py`: the `Signal` protocol and the five classes, per band. *Done
  when:* each class draws at any epochs, its PSD (GP classes) or amplitude (deterministic) matches
  its truth, and band ratios hold.
- M4.2 `simulation/systematics.py`: S1–S4 as functions of (f, ψ, t, G, pair geometry). *Done
  when:* a test shows S2's periodogram peaks at the scanning-law combination frequencies
  predicted from ψ(t), with no frequency put in by hand.
- M4.3 `simulation/outliers.py`: row outliers, heavy tails, error scaling; every outlier row in
  the truth.
- M4.4 Population and class mixture (D5): draws from the hierarchical model's relations;
  amplitudes from Q6.
- M4.5 `simulation/challenge.py`: a self-challenge set (exchange + truth files) that validates,
  cleans and reads through M3 exactly like the colleague's files.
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
