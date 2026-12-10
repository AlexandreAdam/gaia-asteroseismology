# The noise pipeline: what is fitted, on which stars, and how we tell the instrument from the stars

Living design document (started 2026-12-09, Alexandre: "I want visibility on this pipeline"). It maps the noise
fitting as it runs today, says which stars and colours each part is calibrated on, lists the tests that separate the
instrument from the stars, and proposes the fit a noise paper would defend (PLAN T1.34). Results live in the DR4 book
("The refit v5", "What the noise fits have taught us", "v5 as each star's likelihood"); runs in `dr4_runbook.md`.

## 1. The model now (v5)

One star's G-band epochs, relative flux y_i at times t_i with reported errors σ_i, have the covariance
(`star_inference.instrument_kernel`; pair form `noise_parts.pair_variance`):

| term | covariance | what it is | fitted on |
|---|---|---|---|
| white | δ_ij (s σ_i² + j²) | Gaia's errors rescaled, plus a jitter | quiet stars; j's floor from the giants |
| large-error epochs | δ_ij a² b_i, and κ_r² b_i b_j e^{−τ/ℓ_r} within a field | the CCDs' saturation correction (G ≈ 11) | quiet stars, G 10.8–11.6 |
| field offset | 2τ_o² between the two telescopes | the fields' calibration | quiet stars |
| weeks | κ_W² e^{−τ/ℓ_W} | scan-law and calibration drifts over weeks | quiet stars |
| drift | random walk, 2Dτ in pairs | a slow instrumental wander | quiet stars |
| early epochs | a_{p(i)} a_{p(j)} e^{−τ/ℓ_E}, a = κ_E1 before 2014-09-23, κ_E2 to 2015-06-03 | the mission's first year | quiet stars |

Each star's likelihood is a Gaussian with its own scale λ (the stars' spread of noise levels) and an outlier class
for the stars that are not quiet; integrated over λ and the star's mean, a multivariate Student-t
(`star_inference.noise_star_fit`).

## 2. The pipeline as it runs

```
DR4 epochs ──► quiet sample (instrument_fit.quiet_sample) ──► quiet-epochs file (fov kept)
                 M_G > 2, ϖ/σ > 10, RUWE < 1.4,                    │
                 not variable, G 7.5–13.5, ≥ 30 epochs              │
                                                                    ▼
                          evolved cut (tasks.noise_v3.evolved): ≥ 1 mag above a rough main sequence,
                          BP − RP < 1.8, flagged binaries and the held-out sky out, common windows out,
                          the drift of instrument I removed; 10 G bins; two halves by source_id hash
                                                │
             ┌──────────────────────────────────┼─────────────────────────────────────┐
             ▼                                  ▼                                     ▼
   pair fit (noise-v3-quiet --model v5)   calibration (noise-v5-calibrate)   per-star fit (noise-v5-star-fit)
   Student-t on pairs, per G bin;         each held-out star's Gaussian      each star's multivariate t: θ, ν, w;
   held-out z by lag; bootstrap           under the pair θ                   sandwich errors; held-out PIT, z by lag
   dr4-noise-refit-v5-v0 (passes)         dr4-noise-v5-calibrate-v0 (no-go)  dr4-noise-v5-star-v0 (planned)

giants (separate): short-lag pairs (106.5, 253.5 min) of 903k T1 candidates ──► white noise j(0) by G × colour
                   (dr4-short-lag-v0, dr4-instrument-giants-v1: the floor every star's jitter takes)
                   pairs ≥ 3 d of giants < 120 L☉ in 16 G × colour × |b| cells ──► v3 only (dr4-noise-refit-v2)
```

## 3. Coverage: which stars calibrate which term

| term | stars it is fitted on | colour range | carried to the giants by |
|---|---|---|---|
| white (j) | the giants themselves, zero-lag extrapolation | BP − RP to > 3.2 | G and observed colour (measured) |
| s, a, κ_r | evolved quiet stars (subgiants) | < 1.8 | G alone |
| τ_o, weeks, drift, early | evolved quiet stars | < 1.8 | G alone |
| any v5 term on giants | — (v3 only, lags ≥ 3 d, where white terms are a constant) | 1.0–3.0 | — |

So: **subgiants** are covered by every fit. **Low-luminosity giants** (M_G < 2) fail the quiet cut and enter only the
giants' v3 cells. **Red, active stars** are calibrated for the white noise (by observed colour) but not for the slow
terms, which are extrapolated from BP − RP < 1.8. What we know of colour: the weeks term is flat in colour; the drift
grows with it; the subgiants' slow term does not depend on colour while the dwarfs' does (activity: stt04).

## 4. The claim: these are the instrument's, not the stars'

Each test is one where the instrument and the stars predict different things.

| test | instrument predicts | stars predict | status |
|---|---|---|---|
| observed vs intrinsic colour, by extinction | follows the observed colour | follows the intrinsic colour | done for the white noise (gwn10); not for the slow terms |
| star type at fixed G, colour | the same in dwarfs, subgiants, giants | changes with type | subgiants vs dwarfs (stt04); experiment 1: the white noise rises gently with luminosity, to explain |
| the mission's calendar | steps at the decontaminations, the early epochs, the two fields | none | done (eep, npd, v4, v5) |
| brightness steps | steps at G 13 (windows), G ≈ 11 (gating, saturation) | smooth in G | done |
| common mode across stars | the same excursion in every star at the same time | independent | the drift is fitted as common; no explicit cross-star test |
| held-out calibration, injections | — | — | pairs: done (v5); per star: `dr4-noise-v5-star-v0` |

Open for a paper: the slow terms by colour and star type in the giants under v5, and a cross-star correlation test.

## 5. The per-star fit (built 2026-12-09)

`noise_star_fit`: star k's epochs are N(μ_k 1, λ_k S_k(θ)), μ_k flat, λ_k from c Inv-Gamma(ν/2, ν/2) (c = (ν − 2)/ν,
mean 1) or an outlier class (ν_o = 3, scale c_o, share w). Integrated, a multivariate t in n_k − 1 dimensions, exact,
one Cholesky per star; analytic gradient in θ; the stars independent given θ, so the errors are the sandwich H⁻¹JH⁻¹.

Decisions:
- **The mean is integrated with a flat prior (a restricted likelihood), not given a wide prior scaled by λ** (accepted
  2026-12-09): scaling it with λ adds λ^{−1/2} per star with no datum to balance it, which drove ν to 2 and every
  amplitude up by 2.2 on simulated stars. The drift's constant part drops out with the mean.
- **E[λ] = 1 in the core class**, so θ is the population's mean covariance, as the pair fit's V is (a variance,
  not a Student-t scale: `noise_parts._student_nll`). The calibration run used the scale convention by mistake.
- **An outlier class** for the ~1 % of quiet stars that are not quiet (q > 20 in the calibration), so they neither
  inflate θ nor dominate the checks; its members (`star_r` ≥ ½) are listed for inspection.
- **Dense numpy, batched** (no JAX compilation on CPU nodes): 4 000 stars of ~82 epochs fit in ~1.5 min on the laptop.

## 6. Proposed: the joint fit across G and colour (PLAN T1.34)

The per-star fit is per G bin. The paper's fit makes it one model:

1. **Coefficients smooth in (G, observed colour).** Each of ln s, ln j, ln κ_W, ln ℓ_W, ln D, ln κ_E1, ln κ_E2, ln ℓ_E,
   ln τ_o, ln ν, logit w a low-order spline (or a GP) over G and BP − RP, with the known steps as explicit breaks
   (G 13 windows; the G ≈ 11 terms switched by the error ratio). Sparse cells (bright, red) borrow from neighbours;
   every coefficient gets a posterior band, not a per-bin bootstrap.
2. **Stars that are not quiet, modelled: the instrument fitted jointly with the giants' signals** (accepted as the
   plan 2026-12-10, Alexandre: "that means we fit the instrument jointly with the signal right?"). Each star gets a
   signal kernel K_signal (granulation, oscillation, the LSP) with hyperparameters from a population prior in
   luminosity and T_eff: subgiants' near zero, giants' large; the signal is marginalised (or profiled) per star and
   the instrument terms are shared. This is what lets the giants inform the instrument where no quiet star reaches
   (ncs02: 22 % of T1's targets in G × colour cells of ≥ 20 calibration stars; 93 % redder than the sample's 95th
   percentile), and what tests the slow terms by star type. See §6a for how the instrument is told from the stars.
3. **The cross-star common mode.** A per-epoch-time shared term (stars observed in the same scan) as an explicit
   alternative: its absence beside the per-star terms is the cleanest "instrument, not stars" evidence for the drift.
4. **Fitting.** Maximum likelihood (and Laplace errors) for the shared coefficients; per-star signal hyperparameters
   marginalised or profiled; JAX on one GPU (quasiseparable kernels, O(n) per star; 10⁴–10⁵ stars) once the CPU
   version settles the model. The pair fit stays as a fast start and a cross-check.
5. **Checks**: the held-out PIT and var z by lag per (G, colour) cell, injections, and the claims table (§4) as a
   figure each.

### 6a. Calibrate-then-plug-in first, the joint fit after (2026-12-10)

**Two fits, in order.**
- **Now (PLAN T1.35 (2)): calibrate, then plug in.** θ is fitted on the quiet stars and held fixed in each giant's
  likelihood; the giant's template and LSP are fitted on top with a per-star noise level marginalised. The giants
  condition on the instrument but do not inform it. Colour is carried by G alone, an assumption flagged as such.
- **Then (PLAN T1.34 (3)): the joint fit.** θ shared across all stars, smooth in G and observed colour, fitted with
  every giant's signal marginalised.

**The risk: identifiability.** The instrument's slow terms (weeks, months) overlap the giants' own signals in time
scale: granulation at ν_max ≈ 1 µHz has τ ≈ 11 d, LSPs run to hundreds of days. And in giants G and colour correlate
with luminosity, so an instrument term free in colour can absorb the population's mean stellar signal exactly where no
quiet star anchors it.

**What separates them.**

| handle | the instrument | the star |
|---|---|---|
| the calendar | the drift is one excursion at the same time in every star (a cross-star common mode, §6 (3)); the early epochs and field offsets follow the mission's dates and the two telescopes | independent star to star |
| the dust split | follows the observed colour | follows the intrinsic colour: giants of one intrinsic colour behind different extinction separate the two (as gwn10 did for the white noise) |
| the quiet stars' anchor | θ's prior is the quiet-star fit; only what the giants must supply is freed, mainly the colour slopes | — |
| injections and the ladder | a known instrument and known stellar signals planted, both recovered, in the red as well as the blue | — |

**The read.** If the joint fit's colour slopes come out consistent with zero, calibrate-then-plug-in's extrapolation
in colour was right; if not, the joint fit says where and by how much, and its θ replaces the plug-in's.

Order: the per-star fit read (`dr4-noise-v5-star-v0`); then (1) on the quiet stars; then (2) with the low-luminosity
giants; then (3). T1.31's ablation runs on the per-star v5 meanwhile; the paper's noise model is (1)–(3).

## 7. Open

- The multiband reduction: the production likelihood reduces G, BP, RP to one GP on the transits with diagonal noise;
  v5 is G-band correlated noise (T1.31 (0)).
- The saturation feature (T1.33, deferred): no term removes it; the checks exclude G 10.8–12 at 0.3–3 d.
- Experiment 1's gentle rise of the white noise with luminosity at fixed G and colour.
- The giants' slow term reads low with the model-free estimator (DR4 book, "Why the excess estimator reads low").
