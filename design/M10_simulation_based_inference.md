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

### S2. Target: a ratio estimator, so priors stay free
Learn the likelihood-to-evidence ratio r(x, θ) = p(x | θ) / p(x) (neural ratio estimation, NRE) rather than the
posterior under a fixed prior (NPE).

- **Why:** the posterior under any prior is p(θ | x) ∝ r(x, θ) π(θ), within the support covered by training; and the
  population fit is a reweighting, ∫ r(x, θ) π(θ | Λ) dθ = p(x | Λ) / p(x), without retraining when Λ or the priors
  change. That is what M5b needs.
- **Classes, the trap:** one ratio network per class learns p(x | θ, k) / p_k(x), a different denominator per class, so
  their evidences are not comparable. Either:
  - **(a) one network over classes and parameters:** θ includes the class, (k, θ_k), trained contrastively against one
    marginal p(x); then Z_k / p(x) = ∫ r(x, k, θ) π_k(θ) dθ compares across classes; or
  - **(b) a classifier for the class**, giving p(k | x) under the training class weights, which are known and can be
    divided out: Bayes factors, hence any class weights; plus a ratio network per class for θ.
  Proposed: (a), with (b) as the comparison.
- **Marginal ratios:** if downstream needs only a few parameters (the class, νmax, Δν), truncated marginal ratio
  estimation (the swyft line of work, Miller et al. 2021) learns only those, and is easier to train well.
- **Nuisance parameters are fixed at training:** the ratio averages over the noise model, offsets, blends and drift as
  simulated. Their priors cannot change later without retraining; only θ's can. Their ranges must therefore be broad
  and cover the data (M5's instrument terms, DP15).
- **The alternative, NPE with importance sampling** (DINGO's choice): posteriors directly, evidence from the weights.
  Their reasons for preferring it are the first question for them.

### S3. Evidences: integrate the ratio, cheaply
Class evidences need ∫ r π dθ per star and class: the grid or importance sampling again, but each evaluation is a
forward pass (microseconds on a GPU, batched over θ) instead of 0.16 ms. A few thousand θ per star and class is well
under a second. With S2(b), the class probabilities need no integral at all.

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

### S6. The population step
Per-star ratios (or samples with known proposal densities) feed the population fit (M5b) by reweighting. DINGO-pop
amortizes this step too; whether its approach scales to 10⁸ objects, and what it needs per object, is the second
question for its author.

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
4. **End to end:** the population fit of M5b.0 from the network's ratios against the same fit from the grid.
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
6. **DINGO-pop:** what it needs from each object; does it scale to 10⁸; how it handles selection effects.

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
