# M10 Simulation-based inference: amortizing the per-star step

Status: **proposed 2026-11-14**, from the discussion that followed study 18 (lab notebook A17). Not started; nothing
here is accepted until reviewed. Related: the M10 entry of `PLAN.md` (loader, layout), the forward constraints of
[M1_core_objects.md](M1_core_objects.md) and [M3_data_contract.md](M3_data_contract.md), the lab notebook's open
questions (A18: "Amortizing the per-star step with a neural network", and DP18 on the classes).

## 1. Why
The per-star step today computes each class's evidence on a grid: about 47 thousand cells per star at study 17's
resolution, each a Laplace step in the amplitude with the full likelihood (42 nuisance columns). Study 18 measured it:
about 0.16 ms per likelihood evaluation on a GPU and 11 ms on a genoa core; 6–8 s per star on a GPU at ~200 rows. For
**10⁹ stars** that is 2.3 million A100-hours, or 72 days of every node we use (272 GPUs, 1288 CPU nodes, about 137
thousand processes at once), or 2 years at a tenth of them, and 1.1 PB of grids. The fixes in sight gain a factor of a
few to ten. **Amortization is required for the full catalogue** (your call, 2026-11-14): networks trained once on
simulations do the bulk, and the exact likelihood checks and backs them up.

## 2. What is inferred: one model, classes as regions
The science goal is broad: separate the thermally pulsing AGB stars (TP-AGB) from the other luminous giants, and
measure the oscillations of all of them. The classes this project used so far (constant, one mode, solar-like) were a
working device; the boundaries between kinds of star are not fixed in advance and may change. So:

- **One continuous model of each light curve,** the *nested template*. The code already builds both oscillating
  classes from the same pieces (`signal_models.py`): one mode is an SHO term SHO(ν, Γ) of rms σ; solar-like is a central
  SHO term at νmax of rms σ, plus side modes at νmax ± c Δν_SR(νmax) of rms 0.7σ, plus granulation (Q = 1/√2, rms
  0.5σ). Share the central mode and let the extra terms grow with one shape parameter:

      θ = (A, ν_c, Γ, s, c),   side modes rms 0.7 s σ,   granulation rms 0.5 s σ,   s ∈ [0, 1],

  with A the **total** rms of the signal and σ derived from A and s. s = 0 is exactly today's one-mode kernel, s = 1
  exactly today's solar-like template (νmax = ν_c), and 0 < s < 1 the continuum between them. The amplitude prior
  extends far below the noise (no point mass at A = 0).
- **Degeneracies removed by construction** (they come from a parametrization, not from the data): no duplicate central
  mode (an oscillator and solar-like's central mode cannot trade amplitude); the total rms A separates "how much signal"
  from "what shape"; Δν (through c) matters only when s > 0, and its prior ties it to νmax by the scaling relation
  (c ≈ 1). A plain sum of the two models (one mode + solar-like) would keep all of these.
- **Degeneracies the data impose are kept,** and the posterior shows them: aliases of Gaia's sampling (ν against its
  alias frequencies); low signal-to-noise (A against Γ near the noise); a coherent single mode against solar-like with
  few modes resolved (s uncertain: study 17's confusion, now an uncertain parameter rather than split classes).
- **A "class" is a region of θ,** with a probability P(θ ∈ R | x) read from posterior samples. "Constant" is the region
  where variability cannot be detected (A below what this star's noise and sampling reveal), not A = 0. Boundaries are
  drawn afterwards and can move without retraining: count the samples again.
- **TP-AGB against the rest is a question for the population** (section 6), not for the per-star model.
- **The prior** is the population-synthesis prior π_train(θ), broad enough to cover every population we may fit later;
  physics (Δν–νmax, Q against νmax, amplitude against νmax, s possibly following νmax: semiregular variables are where
  solar-like oscillations turn into fewer, more coherent modes) concentrates it near a low-dimensional surface.

## 3. The pipeline at a glance

    light curve x_i ──► (4) star encoder z_i = E(x_i, context)          once per star
                          │
                          ├─► (5) flow-matching posterior q(θ | z_i)    samples θ under π_train
                          │        └─► catalogue: posteriors, region probabilities (section 2)
                          │
                          ├─► (6) population head g(z_i, Λ)              population fit over Λ
                          │
                          └─► (7) exact likelihood, on a subset only     validation, correction, debiasing

Each star's light curve is read once by the encoder. Two small heads share it: one draws the star's posterior, the
other gives the star's contribution to the population likelihood. The exact likelihood runs only where it is needed.

## 4. The star encoder: epochs as tokens
Each epoch is a token; a transformer (or set attention) reads them, padded and masked.

- **Time** by random Fourier features, `[sin(2π f_j t), cos(2π f_j t)]`, with f_j log-uniform from about 1/T
  (T ≈ 2000 d, ~5×10⁻⁴ d⁻¹) to beyond the sampling's structure (transit pairs 106 min apart, the 6 h spin: up to
  ~10 d⁻¹); signals sit at 0.003–0.3 d⁻¹. A few hundred features, fixed or learnable from that initialization.
  Absolute time (TCB days since 2010.0) is kept: oscillation phases do not care where time starts, but the instrument
  does (drift, bad epochs).
- **Token values:** flux in relative units (divided by the band's reference flux, the interpolated weighted median,
  continuous since 2026-11-13), its error, band (one-hot), field of view, scan angle ψ (sin/cos harmonics: the blend
  terms depend on it), flags.
- **Star-level context:** G, colour, L and T_eff with their uncertainties, sky position.
- **Why:** no resampling; the network sees the real window function, gaps and aliases included, and Gaia's per-star
  sampling enters exactly (as DINGO conditions on each event's noise spectrum).
- **Padding:** bucket stars by number of epochs so a batch is not padded to its longest star (study 18's lesson; the M10
  loader plans length buckets and a packed loader for varlen attention). Attention grows as the square of the epoch
  count: fine at a few hundred, to check at DR4's lengths.
- **Optional helper input:** a periodogram on a fixed frequency grid (FINUFFT) beside the tokens, so the network need
  not learn spectral analysis from scratch; an ablation decides.

## 5. Per star: a flow-matching posterior
A flow-matching model (a continuous normalizing flow trained by regression on its vector field) conditioned on z_i
**draws samples from the star's posterior**, q(θ | x_i) ≈ p(θ | x_i) ∝ p(x_i | θ) π_train(θ). It does not model the
likelihood. Preferred over a discrete normalizing flow (your preference): expressive on multimodal and ridge-shaped
posteriors (the aliases, the s ambiguity), and stable to train.

- **Catalogue products** come from these samples directly: posteriors of A, ν_c (νmax), Γ (Q), s, Δν; region
  probabilities by counting (M = 1000 samples gives a probability to about ±1.5 %; small regions need more).
- **Another prior, no likelihood needed:** weighting samples by π_new(θ) / π_train(θ) gives the posterior under
  π_new (valid while the weights' effective sample size stays large).
- **Its density, when needed:** log q(θ | x) = log p₀(θ₀) − ∫ ∇·v_t dt along the ODE, an ODE solve per point. With
  θ of dimension d ≈ 6 the divergence is computed exactly (d vector-Jacobian products), and at the flow's own samples
  log q comes out of the same ODE (an augmented solve) for about d times the cost of sampling. Only section 7 needs it.

## 6. The population: a mixture of components, fitted with a population head
The population model π(θ | Λ) is a mixture of components over θ together with L, T_eff and sky position: for
example a TP-AGB component and an RGB/early-AGB component, each with its distribution of period (νmax), amplitude,
coherence and luminosity, including the period–luminosity sequences. A star's membership comes out of the fit,
P(TP-AGB | x_i, Λ) ∝ w_TP ∫ p(x_i | θ) π_TP(θ | Λ) dθ, informed by all other stars. The fit maximizes (or samples)

    log p({x_i} | Λ) = Σ_i log I_i(Λ) − N log α(Λ),     I_i(Λ) = ∫ p(x_i | θ) π(θ | Λ) dθ,

with α(Λ) the selection term. At N = 10⁸–10⁹ any error shared by every star is multiplied by N while the statistical
error shrinks as 1/√N: the population step must be unbiased to about one part in √N of a star's information (the
lesson of studies 15–16, lab notebook A13–A14).

- **The population head** g(z, Λ) ≈ log I(Λ) − log p(x), a small network trained directly on the hierarchy (draw Λ
  from a hyperprior, θ from π(θ | Λ), x from the simulator; contrast pairs, as a ratio estimator does). Then
  log p({x_i} | Λ) = Σ_i g(z_i, Λ) + const: no per-star integral, no Monte Carlo noise, differentiable in Λ. A full sum
  over 10⁹ stars is about a minute of GPU. The population family is fixed at training; a new family retrains the head,
  not the encoder. Selection α(Λ) is simulated in the same pipeline.
- **Why not reweight per-star samples** (I_i(Λ) / p_train(x_i) ≈ mean of π(θ | Λ) / π_train(θ) over the star's
  samples, the usual gravitational-wave population route): the logarithm of a Monte Carlo average is biased by about
  −1/(2 N_eff) per star, which does not average away, and 10⁹ × 1000 samples × 6 numbers is ~24 TB to read at every
  step of the fit. It stays as a cross-check on small sets.
- **Debiasing with the exact likelihood** (section 7): on a random subsample of n stars,

      Σ_i g(z_i, Λ) + (N / n) Σ_{i ∈ subsample} [log I_i^exact(Λ) − g(z_i, Λ)]

  is unbiased whatever the network's error, with a variance set by how good the network is and by n (the idea of
  prediction-powered inference, Angelopoulos et al. 2023). "Trust the network" becomes a measured, corrected error.

## 7. The exact likelihood: validation, correction, debiasing
Our likelihood (the per-star model of M5, GPU-batched, study 18) stays, used on subsets only:

- **Correction by importance sampling** (DINGO-IS): draw θ from the flow, weight by w = p(x | θ) π_train(θ) / q(θ | x)
  with log q from section 5. The weighted samples are exact posterior samples; the effective sample size is a per-star
  alarm. Run on the validation sets, the debiasing subsample, and stars flagged as uncertain (low efficiency, near a
  region boundary, outside the training range): a triage of a few per cent.
- **Exact I_i(Λ) for the debiasing subsample:** the same importance-sampled points give log I_i(Λ) for any Λ by
  reweighting (store them for the n stars only).
- **Validation:** the slices s = 0 and s = 1 reproduce today's one-mode and solar-like kernels exactly, so the grid
  pipeline checks the networks star by star on self-challenge sets: posteriors, region probabilities, coverage.

## 8. Cost, roughly
Assumptions, all to be measured: encoder ~2 GFLOP per star (6 layers, width 256, ~300 tokens); a head evaluation ~0.5
MFLOP; ~10 TFLOP/s effective on an A100; d ≈ 6, M = 1000 samples, K ≈ 30 ODE steps; exact likelihood 0.16 ms per
evaluation, 10³ evaluations per importance-sampled star. A100-hours for 10⁹ stars (the grid: 2.3 million):

| step | A100-hours |
|---|---|
| encoder, once per star | ~60 |
| flow samples (M × K head calls per star) | ~400 |
| log q for every star (only if every star were importance-sampled) | ~3000 |
| population fit with the head (~1000 steps over Λ) | ~15 |
| exact importance sampling: 10⁵ debiasing stars / 1 % triage / every star | ~4 / ~400 / ~44 000 |
| once per model: training | ~10³ (to measure) |
| once per model: simulating 10⁸ training stars | ~3000 CPU core-hours |

A catalogue is then about **500 GPU-hours plus training**: hours on all our GPUs, days on twenty. What moves these
numbers: the encoder's size (attention grows with the square of the epoch count), the ODE steps (distilled or one-step
flows divide the sampling cost), how many samples small regions such as TP-AGB need.

## 9. Experiments, in order
1. **One star, one shape:** the flow on the one-mode slice (s = 0) on self-challenge sets; coverage, and against the
   grid on held-out stars. Decides the encoder's input (Fourier tokens, with and without the periodogram).
2. **The nested template:** the flow over (A, ν_c, Γ, s, c); region probabilities and the slices against the grid's
   class evidences; the "undetectable" region against today's constant class.
3. **Correction:** importance sampling with the exact likelihood on the flow's samples: efficiency per star, the
   fraction flagged, the cost.
4. **Population:** the population head on simulated surveys with known Λ (a TP-AGB component among them), with and
   without debiasing, against per-star sample reweighting and the grid on small sets; recovered Λ against the truth in
   units of its statistical error.
5. **Scale:** throughput of encoder, flow and head on a GPU and a CPU node; training cost; the cost model (M5d.5) in
   forward passes.

## 10. Alternatives considered
- **Discrete classes, one network each:** each network's evidence has its own denominator p_k(x), so classes are not
  comparable without a shared marginal or a classifier whose training class weights are divided out. Dropped with the
  classes themselves (section 2).
- **A ratio estimator (NRE) for the per-star step:** priors stay free (posterior ∝ r π_new), evaluation is one call per
  θ, and point masses are easy; but region probabilities need ∫ r π dθ, cheap only with a proposal (the flow), hopeless
  from the prior for well-constrained stars (prior/posterior volume 10³–10⁶). With no point masses in the model, its
  advantage over the flow shrinks; a ratio is kept where values are needed: the population head is one.
- **Score or diffusion models:** expressive, stable training, and a population composes by summing per-star scores
  (compositional score modelling, Geffner et al. 2023; the Simformer's flexible conditioning, Gloeckler et al. 2024).
  But they give gradients, not values: log densities need the probability-flow ODE (the same cost as the flow's), prior
  swaps are exact only at zero noise, and the debiasing of section 6 needs values. Flow matching (Wildberger et al. 2023,
  from DINGO's group) is the variant we use.
- **A discrete normalizing flow:** log q in one pass, but less expressive on multimodal posteriors and harder to train;
  with d ≈ 6, the flow-matching density is affordable where needed.
- **A network over the whole sample** (summaries of all stars to Λ): selection comes free, but per-star information is
  lost and nothing can be checked star by star.

## 11. Open questions
- **TP-AGB light curves inside the model.** If TP-AGB stars are the target, their light curves must be within the
  simulator's prior, not only in the misspecification sets (long-period variables and sinusoids are kept there today):
  large amplitudes, several periods, semiregular behaviour, perhaps long secondary periods. A modelling decision (yours)
  for the model book's signal chapter, before training.
- **Calibration under misspecification:** coverage on held-out simulations is part of every training run; the
  training set spans Gaia's sky-dependent sampling, the noise and blend terms, and study 07's misspecification doses;
  the exact-likelihood checks run on real DR3/DR4 stars too.
- **Nuisance terms are fixed at training:** the networks average over the noise model, offsets, blends and drift as
  simulated; their ranges must be broad and cover the data (M5's instrument terms, DP15).
- **Selection:** α(Λ) for Gaia's sample of luminous giants, simulated with the population.

## 12. Questions for the DINGO / DINGO-pop author
1. **Irregular sampling:** have they tried epoch tokens with Fourier-feature time encodings and masked attention,
   against a spectral input? What from conditioning on each event's noise spectrum carries over to Gaia's per-star
   window function?
2. **Flow matching and importance sampling:** what they gained moving from a normalizing flow to flow matching; how
   they keep log q accurate enough for the weights (ODE steps, exact divergence).
3. **Scale:** importance sampling at 10⁸–10⁹ objects; how to triage.
4. **DINGO-pop:** do they amortize the population likelihood directly (a Λ-level estimator) or reweight per-event
   samples? Does it scale to 10⁸ objects? How do they handle selection?
5. **Mixtures in the population:** sub-populations (our TP-AGB against the rest) as components, and memberships.
6. **Misspecification:** how they keep calibration when data differ from simulations.

## 13. Forward constraints already in place
- The simulator (`simulation/`) is importable without the inference code (M2b), with explicit randomness (M1 D2).
- Light-curve files are framework-free (plain columns plus `start`/`count`); the M10 loader plan covers batches, length
  buckets and a packed loader for varlen attention.
- The reference flux is continuous in the data (2026-11-13): small input changes give small output changes.
- `LikelihoodGrid` and the batched exact likelihood (M5d.3) are the references the networks are checked against.

References are from memory and to be checked before this note is shared: Dax et al. 2021 (PRL) and 2023 (PRL) for
DINGO and DINGO-IS; Wildberger et al. 2023 (flow matching for SBI); Miller et al. 2021 (truncated marginal ratio
estimation); Geffner et al. 2023 (compositional score modelling); Gloeckler et al. 2024 (Simformer); Angelopoulos et al.
2023 (prediction-powered inference).

## Log
- 2026-11-14: proposed, after study 18 (10⁹ stars by grid: 2.3 million A100-hours, 72 days of all our nodes, 1.1 PB)
  and your decision that amortization is required; DINGO as the template (NPE, importance sampling, population); input
  as Fourier-feature epoch tokens with padding and masks (your proposal); a ratio estimator so priors stay free (your
  proposal), with the class-normalization trap and its two remedies.
- 2026-11-14: S2 revised (your proposal): one nested template for the observations, θ = (A, ν_c, Γ, s, c), with the
  classes as exact slices and the parametrization's degeneracies removed by construction; S6: the population step must
  be unbiased to ~1/√N of a star; one star encoder with a θ-level head and a Λ-level head, debiased by the exact
  likelihood on a random subsample.
- 2026-11-14: rewritten as one linear design (your request). Classes become regions of θ with movable boundaries
  ("constant" is the undetectable region, no point masses), and TP-AGB against the rest a population mixture (your
  framing); the per-star step is a flow-matching posterior (your preference) rather than a ratio estimator, whose
  advantage came from point masses; the two reweightings separated (another prior: free; the network's correction:
  exact likelihood, subsets only); costs estimated per step; score models, NRE and discrete flows under alternatives.
