# M10 Simulation-based inference: amortizing the per-star step

Status: **proposed 2026-11-14**, from the discussion that followed study 18 (lab notebook A17). Not started; nothing
here is accepted until reviewed. Related: the M10 entry of `PLAN.md` (loader, layout), the forward constraints of
[M1_core_objects.md](M1_core_objects.md) and [M3_data_contract.md](M3_data_contract.md), the open question in the lab
notebook (A18, "Amortizing the per-star step with a neural network").

## Problem
The per-star step computes each class's evidence on a grid: about 47 thousand cells per star at study 17's
resolution, each a Laplace step in the amplitude with the full likelihood (42 nuisance columns). Study 18 measured it:

- **per evaluation:** about 0.16 ms on a GPU (A100 80 GB, H100 PCIe), 11 ms on a genoa core;
- **per star:** 6–8 s of GPU computing at ~200 rows (more for longer light curves), ~530 s on a genoa core;
- **for 10⁹ stars:** 2.3 million A100-hours, or 72 days of every node we use (272 GPUs and 1288 CPU nodes, about
  137 thousand processes at once), or 2 years at a tenth of them; and 1.1 PB of grids (1.1 MB per star).

Fixes in sight (stars of similar length per call, fixed shapes, one CPU process per core, a cheaper evidence method)
might gain a factor of a few to ten. That leaves the full catalogue a dedicated campaign that cannot be repeated for
each change of the model. **Amortization is required for the full catalogue** (your call, 2026-11-14): a network
trained once on simulations, so a star costs a forward pass, with the exact likelihood kept for validation and for
the stars the network flags.

## The analogy: DINGO (gravitational waves)
DINGO (Dax, Green et al.) faces the same structure: many events, an expensive likelihood, a known simulator.

| DINGO | here |
|---|---|
| neural posterior estimation (NPE), a normalizing flow conditioned on the strain (Dax et al. 2021, PRL) | a network conditioned on a star's epoch photometry |
| the noise PSD of each event as a conditioning input | each star's sampling (Gaia's scanning law), errors, sky position, G |
| importance sampling with the exact likelihood (DINGO-IS, Dax et al. 2023, PRL): unbiased posteriors, an evidence, and a sample efficiency that flags failures | importance sampling with our exact likelihood: unbiased class evidences, and a per-star alarm |
| population inference from per-event samples under a known prior (DINGO-pop) | the population fit (M5b) from per-star samples and weights |

The fit is close at both levels. Where we differ: irregular, sky-dependent sampling instead of a regular frequency
grid; several model classes per star; 10⁸–10⁹ objects instead of hundreds; Gaia's systematics (scan-angle blends,
drift, outliers). We know DINGO-pop's author and can ask (questions at the end).

## Decisions (proposed)

### S1. Input: epochs as tokens, time by random Fourier features
Each epoch is a token: time encoded by random Fourier features, `[sin(2π f_j t), cos(2π f_j t)]` for a fixed set of
frequencies f_j, concatenated with the epoch's values. Stars have different numbers of epochs, so tokens are padded
and masked (attention mask), and a transformer (or set attention) reads them.

- **Why:** no resampling. The network sees the real window function, gaps and aliases included, rather than our
  summary of it, and Gaia's per-star sampling enters exactly.
- **Token contents:** flux in relative units (divided by the band's reference flux, the interpolated weighted median,
  continuous since 2026-11-13), its error, band (one-hot), field of view, scan angle ψ (as sin/cos harmonics: the blend
  terms depend on it), flags.
- **Star-level context:** G, colour, L and T_eff (their uncertainties too), sky position; anything the priors or the
  noise model depend on.
- **Frequency scale:** f_j log-uniform from about 1/T (T ≈ 2000 d, so ~5×10⁻⁴ d⁻¹) to beyond the sampling's structure
  (transit pairs 106 min apart, the 6 h spin: up to ~10 d⁻¹), not Gaussian as in the usual recipe; signals sit at
  0.003–0.3 d⁻¹. A few hundred features; fixed, or learnable from that initialization.
- **Absolute time:** keep absolute time (TCB days since 2010.0) in the features: oscillation phases do not care where
  time starts, but the instrument does (drift, bad epochs).
- **Padding:** study 18's lesson holds for training and inference too: bucket stars by number of epochs so a batch is
  not padded to its longest star (the M10 loader already plans length buckets and a packed loader for varlen
  attention). Attention costs grow as the square of the epoch count: fine at a few hundred, to check at DR4's lengths.
- **Optional helper input:** a periodogram on a fixed frequency grid (FINUFFT, which we have) beside the tokens, so the
  network need not learn spectral analysis from scratch. A cheap ablation decides whether it stays.

### S2. One model for the observations, with the classes as regions of its parameters
The classes are annoying to amortize: one ratio network per class learns p(x | θ, k) / p_k(x), a different
denominator per class, so their evidences are not comparable without extra machinery. Two classes are necessary
(solar-like and one mode); constant folds into one mode at zero amplitude. A plain sum of the two models
(one mode + solar-like + noise) contains every class but is full of degeneracies: an oscillator and solar-like's
central mode at the same frequency trade amplitude freely.

**The nested template.** The code already builds both classes from the same pieces (`signal_models.py`): one mode is
an SHO term SHO(ν, Γ) of rms σ; solar-like is a central SHO term at νmax of rms σ, plus side modes at
νmax ± c Δν_SR(νmax) of rms 0.7σ, plus granulation (Q = 1/√2, rms 0.5σ). Share the central mode, and let the extra terms
grow with one shape parameter:

    θ = (A, ν_c, Γ, s, c),   side modes rms 0.7 s σ,   granulation rms 0.5 s σ,   s ∈ [0, 1],

with A the **total** rms of the signal (all terms), σ derived from A and s.

| region | is exactly |
|---|---|
| A = 0 | constant |
| s = 0 | one mode at ν_c, linewidth Γ (today's one-mode kernel) |
| s = 1 | today's solar-like template, νmax = ν_c |
| 0 < s < 1 | a mode with weaker sidelobes and granulation: the continuum between them |

**Degeneracies removed by construction** (they come from the parametrization, not the data):
1. no duplicate central mode, so no amplitude swapping between components;
2. the total rms A separates "how much signal" from "what shape" (with the central σ, a lower σ and a higher s give
   nearly the same power);
3. Δν (through c) matters only when s > 0: at s = 0 the likelihood does not depend on it and it follows its prior,
   which ties it to νmax by the scaling relation (c ≈ 1); Δν is read only from stars with s clearly above zero;
4. the classes are exact slices, so the grid pipeline's class evidences check the network's slice evidences star by
   star.

**Degeneracies the data impose, kept** (the posterior should show them): aliases of Gaia's sampling (ν against its
alias frequencies); low signal-to-noise (A against Γ near the noise, constant against a faint mode as A → 0); a coherent
single mode against solar-like at low νmax with few modes resolved, where s itself is uncertain (study 17's confusion,
now an uncertain s rather than split classes). A ratio estimator evaluates pointwise and need not represent these
shapes; they matter when integrating, where the proposal must cover each mode (as M5c planned).

**Shrinking the space with physics:** priors from the scaling relations (Δν–νmax, Q against νmax, amplitude against
νmax, from Kepler) concentrate stars on a low-dimensional surface; the population fit learns departures from it. For
luminous giants s may itself follow νmax: semiregular variables are where solar-like oscillations turn into fewer, more
coherent modes. This also answers DP18 (classes confused in the signal model): classes become regions of one space.

**The target: a ratio estimator, so priors stay free.** Learn r(x, θ) = p(x | θ) / p(x) (neural ratio estimation, NRE)
over the nested template, rather than the posterior under a fixed prior (NPE):
- the posterior under any prior is p(θ | x) ∝ r(x, θ) π(θ), within the support covered by training;
- a class's evidence is the ratio integrated over its slice, e.g. Z(solar-like) / p(x) = ∫ r(x, θ)|_{s=1} π(θ) dθ:
  the Savage–Dickey idea for nested models, read from the network, with one denominator for all;
- the population prior may put mass exactly at A = 0 or s = 0 (a spike plus a continuous part); the fraction there is a
  population parameter, changeable without retraining;
- **zero must be reachable:** the training prior puts simulations at exactly A = 0 and s ∈ {0, 1} (spike-and-slab
  draws), and well below the noise, so slice evaluations are not extrapolations.
- **marginal ratios:** if downstream needs only a few parameters (A, s, νmax, Δν), truncated marginal ratio estimation
  (the swyft line of work, Miller et al. 2021) learns only those, and is easier to train well;
- **nuisance parameters are fixed at training:** the ratio averages over the noise model, offsets, blends and drift as
  simulated; their priors cannot change later without retraining, so their ranges are broad and cover the data (M5's
  instrument terms, DP15).

**Fallbacks**, if the nested template does not train well: (a) one network over discrete classes and their
parameters, (k, θ_k), against one marginal p(x); (b) a classifier for the class, whose training class weights are known
and can be divided out (Bayes factors), plus a ratio network per class. And the alternative target, NPE with importance
sampling (DINGO's choice): posteriors directly, evidences from the weights; their reasons are the first question for them.

### S3. Evidences: integrate the ratio, cheaply
Slice evidences (constant, one mode, solar-like) and posteriors need ∫ r π dθ per star: the grid or importance sampling
again, but each evaluation is a forward pass (microseconds on a GPU, batched over θ) instead of 0.16 ms. A few thousand θ
per star is well under a second. (With fallback (b), class probabilities need no integral at all.)

### S4. The exact likelihood stays, as the check and the fallback
- **Validation:** on held-out simulations and self-challenge sets, against the grid (or M5c's importance sampling):
  class probabilities, νmax and Δν, interval coverage, and the population fit end to end (M5b.0). The grid costs about
  230 A100-hours per 10⁵ stars: affordable as a reference set.
- **Correction:** importance sampling with the exact likelihood (DINGO-IS) on a subset, or on every star at a modest
  N, turns approximate posteriors into unbiased ones and gives the effective sample size as a per-star alarm.
- **Fallback (triage):** stars the network flags (low efficiency, near a class boundary, outside the training range)
  go to the exact pipeline. If the flagged fraction is a few per cent, the exact cost is a few per cent of today's.
- **Proposal:** a posterior network can also serve as the proposal of M5c's importance sampling (D12), keeping exact
  evidences at a fraction of the cost.

### S5. Calibration and misspecification
Ratio estimators can be overconfident: coverage tests on held-out simulations are part of every training run, and a
balanced or conservative variant is the fallback. Real data differ from simulations (lab notebook A6, study 07): the
training set spans the sky-dependent sampling, the noise and blend terms and their ranges, and the misspecification
doses of study 07; the exact-likelihood checks of S4 run on real DR3/DR4 stars too. Calibration is judged end to end:
recovered population parameters against the truth, in units of their statistical error.

### S6. The population step: what the fit needs, and what gives it best
The population fit (M5b) needs, for population parameters Λ (fractions at A = 0 and s = 0, the distributions of νmax,
s, A and Q, their scaling relations, all possibly depending on L, T_eff and the sky),

    log p({x_i} | Λ) = Σ_i log I_i(Λ) − N log α(Λ),     I_i(Λ) = ∫ p(x_i | θ) π(θ | Λ) dθ,

with α(Λ) the selection term (the fraction of stars that enter the sample). At N = 10⁸–10⁹ stars, one systematic
error that every star shares, however small, is multiplied by N while the statistical error shrinks as 1/√N: the
population step must be **unbiased to about one part in √N of a star's information**, not only fast (the same lesson
as study 15's compressions, lab notebook A13–A14).

**Options.**
1. **Per-star ratios, integrated for each Λ.** I_i(Λ) / p(x_i) = ∫ r(x_i, θ) π(θ | Λ) dθ by Monte Carlo, each star its
   own proposal. Flexible (any population family), interpretable, and the same network gives the catalogue. But each
   evaluation of Λ costs N × M forward passes (or stored samples, M × d numbers per star: ~24 kB per star at M = 1000,
   d = 6, so ~24 TB for 10⁹), and the logarithm of a Monte Carlo average is biased by about −1/(2 N_eff) per star, a
   bias that does not average away over 10⁹ stars.
2. **NPE with importance sampling (DINGO), then reweighting.** Unbiased per-star posteriors and evidences with the
   exact likelihood; at the population level it is option 1's reweighting from stored samples, with the same N_eff
   collapse for precise stars.
3. **A population-level ratio, g(x, Λ) ≈ log I(Λ) − log p(x).** Trained directly on the hierarchy: draw Λ from a
   hyperprior, θ from π(θ | Λ), x from the simulator, and contrast. Then log p({x_i} | Λ) = Σ_i g(x_i, Λ) + const: no
   per-star integral, no Monte Carlo noise, differentiable in Λ (gradient-based fitting, HMC on Λ). With a star encoder
   z_i = E(x_i) computed once and a small head h(z_i, Λ), a full sum over 10⁹ stars is ~10⁹ µs evaluations, about a
   GPU-hour; minibatches over stars give stochastic gradients. The population family is fixed at training (a new family
   retrains the head, not the encoder). Selection α(Λ) is simulated in the same pipeline.
4. **A set-level network over the whole sample** (summaries of all stars to Λ, NPE on population summaries). Selection
   comes free by simulating the survey, but it discards per-star information and is hard to check star by star.

**Is the NRE the best?** At the per-star level, for this design, it is the right choice (free priors, nested slices,
pointwise evaluation through the degeneracies). At the population level, **option 1 alone is not**: its Monte Carlo cost
and bias grow with N. Proposed instead:

- **One star encoder, two heads.** z_i = E(x_i, context), trained once. A θ-level ratio head r(z, θ) for the catalogue
  (per-star posteriors, slice evidences: A, s, νmax, Δν). A Λ-level ratio head g(z, Λ) for the population fit
  (option 3).
- **Debiasing with the exact likelihood.** On a random subsample of n stars, compute log I_i(Λ) exactly (the grid or
  M5c's importance sampling) and correct the network's sum,

      Σ_i g(x_i, Λ) + (N / n) Σ_{i ∈ subsample} [log I_i^exact(Λ) − g(x_i, Λ)],

  an unbiased estimate whatever the network's error, with a variance set by how good the network is and by n
  (the idea of prediction-powered inference, Angelopoulos et al. 2023). n of 10⁴–10⁵ costs about 23–230 A100-hours by
  grid, once: a star's stored grid gives log I_i(Λ) for any Λ by reweighting its cells (1.1 MB per star, ~110 GB for
  10⁵), so the correction costs nothing per Λ. This turns "trust the network" into a measured, corrected error.
- **Agreement checks.** On simulated surveys with known Λ: option 3 against option 1 (and against the grid on small
  sets); recovered Λ against the truth in units of its statistical error.

What DINGO-pop does, and whether it scales to 10⁸ objects, is the second question for its author.

## Cost, roughly
- **Inference:** about 1 ms per star (an assumption, to be measured): ~280 GPU-hours for 10⁹ stars, against millions.
- **Training set:** simulations are cheap next to the likelihood (the simulator draws light curves directly);
  10⁷–10⁸ simulated stars is plausible. To be measured on the cluster's CPU nodes.
- **Training:** a few GPU-days to weeks for a transformer of this size; paid once per model change.
- **Validation:** ~230 A100-hours per 10⁵ stars with the grid.
- **Storage:** a ratio network replaces 1.1 MB of grid per star by a few hundred bytes of features (or nothing at all,
  if ratios are recomputed on demand).

## Experiments, in order
1. **S1/S2 on one class:** a ratio network for the one-mode class (θ = ν, Γ, σ) on self-challenge sets; coverage, and
   against the grid on held-out stars. Decides the input design (Fourier tokens, with and without the periodogram).
2. **Classes:** the joint ratio (S2a) against the classifier route (S2b) on the three classes; confusion matrices and
   calibration of class probabilities against the grid.
3. **Exact correction:** importance sampling with the exact likelihood on the network's proposals: efficiency per
   star, the fraction flagged, the cost.
4. **End to end:** the population fit of M5b.0 three ways: from the per-star ratios (S6 option 1), from the
   population-level head (option 3) with and without the exact-likelihood debiasing, and from the grid; against the
   truth in units of the statistical error.
5. **Scale:** inference throughput on a GPU and a CPU node; training cost; the cost model (M5d.5) in forward passes.

## Questions for the DINGO / DINGO-pop author
1. **Irregular sampling:** have they tried epoch tokens with Fourier-feature time encodings and masked attention,
   against a spectral input? What worked for conditioning on per-event noise (their PSD input) that would carry over to
   Gaia's per-star window function?
2. **NPE + IS versus NRE:** why NPE with importance sampling rather than ratios? How does that choice interact with
   changing priors and with the population step?
3. **Model comparison:** several classes per object, with evidences between them: one network per class, or joint?
4. **Scale:** importance sampling at 10⁸–10⁹ objects: when to skip it for the bulk, and how to triage.
5. **Misspecification:** how they keep calibration when data differ from simulations.
6. **DINGO-pop:** what it needs from each object; does it scale to 10⁸; how it handles selection effects; have they
   amortized the population likelihood directly (a Λ-level estimator) or reweighted per-event samples?
7. **Nested models:** our classes as slices of one encompassing template (S2); have they used slice evidences from a
   ratio estimator (Savage–Dickey style) for model comparison?

## Forward constraints already in place
- The simulator (`simulation/`) is importable without the inference code (M2b), with explicit randomness (M1 D2).
- Light-curve files are framework-free (plain columns plus `start`/`count`); the M10 loader plan (PLAN) covers
  batches, length buckets and a packed loader for varlen attention.
- The reference flux is continuous in the data (2026-11-13): small input changes give small output changes, which a
  network trained on simulations needs.
- `LikelihoodGrid` and the planned weighted points (M5c) are the reference outputs the network is checked against.

## Log
- 2026-11-14: proposed, after study 18 (10⁹ stars by grid: 2.3 million A100-hours, 72 days of all our nodes, 1.1 PB)
  and your decision that amortization is required; DINGO as the template (NPE, importance sampling, population); input
  as Fourier-feature epoch tokens with padding and masks (your proposal); a ratio estimator so priors stay free (your
  proposal), with the class-normalization trap and its two remedies.
- 2026-11-14: S2 revised (your proposal): one nested template for the observations, θ = (A, ν_c, Γ, s, c), with the
  classes as exact slices (A = 0 constant, s = 0 one mode, s = 1 solar-like) and the parametrization's degeneracies
  removed by construction (shared central mode, total rms, Δν conditional on s); the two-class routes become
  fallbacks. S6 rewritten: at 10⁸–10⁹ stars the population step must be unbiased to ~1/√N of a star; proposed one star
  encoder with a θ-level head (catalogue) and a Λ-level head (population fit), debiased by the exact likelihood on a
  random subsample.
