# M10 Simulation-based inference: amortizing the per-star step

Status: **proposed 2026-11-14.** The design is written in the lab notebook, **Chapter A18, "Amortized inference: the
design"** (`notes/lab_notebook/chapters/a18_amortized_inference.tex`), moved there at your request so it sits next to
study 18 (A17), which motivates it. This file keeps the milestone's pointer and log; the tasks (M10.1–M10.7) are in `PLAN.md`. Related: the M10 entry of `PLAN.md` (loader, layout); the forward constraints of
[M1_core_objects.md](M1_core_objects.md) and [M3_data_contract.md](M3_data_contract.md); the lab notebook's open
questions (A19).

In brief: one continuous model of each light curve (a nested template whose slices are today's classes), classes as
regions of its parameters with movable boundaries; a star encoder reading epochs as tokens with Fourier-feature times; a
diffusion (energy-based score) posterior per star (flow matching until 2026-11-14, see the log); TP-AGB against the other giants as a mixture in the population (proposed 2026-11-15, A22: fitted through the
energy head and the known prior ratio r_Λ rather than a population head, debiased by the exact likelihood on a random
subsample; the narrow posteriors, coherent modes at high S/N, shaped by the exact likelihood with the head locating them); the exact likelihood on subsets only; about 500
GPU-hours plus training for 10⁹ stars, against 2.3 million by grid.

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
- 2026-11-14: moved into the lab notebook as Chapter A18 (your request); this file keeps the pointer and the log.
- 2026-11-14: A18 gains the requirement that decides the design (a bias below the statistical error at N stars needs
  per-star errors below ~1/√N of a star's information, so the population fit must admit an exact, unbiased correction;
  no EM over approximate posteriors; population quantities only from the population fit), the subsample size from
  measured residuals (N s²/n F̄), the flow conditioned on Λ (LoRA once at Λ̂ as fallback), the exact subsample's own
  accuracy, selection's precision, and what is guaranteed and what is not (misspecification).
- 2026-11-14: time split in two (your proposal): the start time t₀ as star-level context, epoch times relative to it in
  the Fourier features (shift invariance by construction, generalises to longer baselines; arguments in float64);
  bad epochs as a per-token flag.
- 2026-11-14: the first paper's plan (A18, your call): amortized, applied to DR4 on December 2, with the classical
  pipeline as reference and fallback; the critical path (the simulator's prior, training simulations, the exact
  reference, the DR4 reader) and the timeline; tasks M10.1–M10.7 in `PLAN.md`.
- 2026-11-14: the prior as three distributions from a population-synthesis simulator (Galaxy, evolution through the
  TP-AGB phase, the map to the template, Gaia's observing, selection); selection as a step of the simulator, with the
  check that it does not depend on the light curve; M10.1 split into a, b, c (PLAN).
- 2026-11-14: M10.1a done: the nested template in `stars.solar_like`, its JAX kernel, the simulator's signal and the
  training prior; its s = 0 and s = 1 slices equal today's one-mode and solar-like kernels to 1e-12 (tests). The central
  mode is parametrised by its natural frequency ν_c (= νmax at s = 1); the one-mode slice is at ν = √(ν_c² − Γ²/4).
- 2026-11-14: M10.1b (the population-synthesis prior and the hyperprior) deferred (your call: needs more thought, with
  your collaborator); the parts that do not depend on it first. M10.3 v0: the `training-set` task and
  `studies/m10_training_v0.py` (2 × 10⁶ stars: the one-mode slice and the whole template, star context from the
  self-challenge's generative model, signals from `TemplatePrior`).
- 2026-11-14: the training stars are drawn in the loop, not stored (your call: the CPU route, drawing on the GPU node's
  CPUs while the network trains). The scanning law is cached in an epoch library; the held-out convention: stored,
  versioned validation and test sets, each one contiguous lune of the sky (36° of ecliptic longitude, pole to pole, 180°
  apart; your call: contiguous held-out regions), streams seeded by split, progress in stars seen. The v0 study becomes
  `studies/m10_heldout_v0.py` (the library and four held-out sets).
- 2026-11-14: M10.4 starts with the encoder (JAX, equinox, optax; your call). The core is a standard pre-norm transformer
  with size handles (width, depth, heads, MLP ratio); only the inputs are specific: relative time by fixed random
  Fourier features, absolute information (t₀, star properties, sky) as one star token read out as the summary. Input
  size fixed in advance at 1024 rows (DR4's nominal sampling gives at most ~950, study 19).
- 2026-11-14: the flow-matching head: straight-path conditional flow matching in prior-standardized coordinates
  (the linewidth as log Q), FiLM residual MLP on [z, t], zero-initialized; trained end to end with the encoder. Λ joins
  the condition when the hyperprior exists. optax (and its absl-py, toolz, chex) waits for the training loop.
- 2026-11-14: the head becomes a diffusion model (your call): the hierarchy is a change of prior, which is additive in
  scores (∇log p_Λ(φ|x) = s_q − ∇log π_train + ∇log p_Λ, exact at zero noise). Energy parameterization (as
  `score_models.EnergyModel`): E = ‖x‖²/2s_t² + h(x/s_t, c)/σ_t, score −∇E, conservative, log q_t up to a constant.
  Written from scratch in JAX (not the PyTorch `score_models`), with the SDE pluggable: VE, VP, cosine, straight, TSVE.
  The SDE, the step spacing and the loss weighting are open, to be chosen by a study of the probability-flow ODE's
  accuracy per step; VP is a placeholder default.
- 2026-11-15: design revised (lab notebook A22, study 22; proposed). A hybrid per star: below a triage threshold
  (10⁻²·⁵–10⁻² in the head's coordinate) the head only locates modes (the 1/T basin) and the exact likelihood shapes
  them; on E3's bright set at most 21% of stars, ~1–3k A100-h at 10⁸. The hierarchy through one Λ-free energy head and
  the known ratio r_Λ = π(θ|Λ)/π_train (Fisher-identity gradients, annealed importance sampling, or mixture summaries),
  A18's debiasing kept: the network's error enters only through the per-star posterior, and the cheap estimate improves
  with compute. The population head and the Λ-conditioned network become the fallback. The energy's value is density
  values in one pass (MH correctors, an exact correction to −E + log r, annealing), not a more stable ODE.
- 2026-11-15: a target for the narrowest posterior the head represents (A22 §6, proposed): w_min is a design input
  (σ̃_min = w_min/10, steps ∝ log 1/w_min, network Lipschitz ≈ s/2w_min, exact tier below it); everything parametrized
  by λ, the head conditioned on λ rather than t (the clock's singularity at t = 0 for VP, cosine, straight); the
  Lipschitz bound set by architecture (spectral normalization), trained with Muon, measured with Tweedie's
  ∇²E ⪯ I/σ² check; the second-order Tweedie trace loss for the density. First target 10⁻³, aim 10⁻⁴.
- 2026-11-15: correction to study 20: drawing λ uniformly in training is what narrow posteriors need (at 10⁻³ the
  efficiency rises from ~0.1 to ~0.5 for VP, cosine, straight; VE unchanged, its natural draw being uniform in log σ,
  which is why VE looked best at narrow widths). The head's diffusion, proposed: λ drawn uniformly, cosine (VP equivalent).
- 2026-11-15: the head's sharpness, simplified (A22 §6): no Lipschitz constant; σ_min = w_min/10 sets the resolution, the
  constraint is Tweedie's ∇²E ⪯ I/σ_t² (hinge), plus the second-order Tweedie loss (one weight). Adam with EMA
  everywhere. Compute against w_min at 10⁸ stars: total flat (~1.7k A100-h) below 10⁻³·⁵, head samples dominating.
- 2026-11-15: the route of each star (A22 §7, proposed): importance sampling on the head with N = N_eff/ε, ε ≈ e^{−s²}
  (log-normal weights, valid below ~0.5 nat of density error), guarded by PSIS's k̂ (< 0.7); the exact tier beyond
  s* ≈ 1 nat (where its ~3000 evaluations are cheaper). s and k̂ calibrated against the head's width on validation stars,
  checked per star by a 64-evaluation pilot.
- 2026-11-15: study 23 (A23): the solver is not what limits narrow posteriors (converged integration leaves the error
  almost unchanged; the network's error dominates); adaptive steps, best the stiffness rule Δλ = c/ρ with the energy's
  exact Jacobian, save ~2× at a given accuracy, proposed as a sampler option.
- 2026-11-15: the design reasoned from necessity (A25): the population needs the exact likelihood on a random subsample,
  an amortized sampler with a normalized density resolved to ~10⁻³, and selection; the debiasing removes any bias of the
  cheap estimate, so the head's quality sets the compute only. The energy and the second-order loss are kept only if
  study 24's benchmark (score network against energy, 8 runs) shows a better density per unit of compute.
- 2026-11-16: the training infrastructure is ported from `score_models` (`dev`, PyTorch) to JAX as M10.4a–e:
  checkpoints, trainer, solvers, EDM's preconditioning and loss, post-hoc EMA; composition parked. No code is shared
  (the framework differs); the layout and names follow `score_models` so the two read alike. Post-hoc EMA failed there
  on large networks, probably because the snapshot weights come from `np.linalg.solve` on a near-singular Gram matrix
  (large alternating weights, cancelled in float32) and the synthesis reloads and rebuilds the model per snapshot;
  here: least squares, a condition check, float64 accumulation, tests first.
- 2026-11-16 (accepted): the default training configuration is EDM's with a standard architecture, fixed once and not
  tuned per run except the second-order weight α: EDM's preconditioning (exact, c_out = σ_d) and loss weighting; the
  noise drawn uniform in λ rather than EDM's log-normal (which never reaches our low-noise end); Adam 10⁻³, 10⁴
  warm-up steps then a constant rate (the average does the decay; runs can stop or extend at any step); clip 1 as a
  guard, its norm logged; the power-law average σ_rel = 0.05, with post-hoc averages (0.05, 0.10) once M10.4e exists;
  at least 2 × 10⁵ steps; no dropout (the data never repeats); float32. Not adopted: EDM2's magnitude-preserving
  layers, learned uncertainty weighting and inverse-square-root schedule (tied to that architecture).
- 2026-11-16 (accepted; lab notebook A26): the training stream draws sky positions as the sky gives them. Flattening
  the scanning law in log transits was considered and rejected: it takes training from the common light curves (the
  bulk of the catalogue and of the debiasing's cost), makes each step dearer (attention ×2.4), concentrates the sky
  around |β| ≈ 45°, and adds little diversity. Where the network is weaker (long, high-signal light curves expected), the
  per-star pilot with the exact likelihood (A22: ε, k̂) sends stars to more importance samples or the exact tier.
  Coverage in information is defined without the population model (every decade of posterior width). Metrics are
  reported by sampling regime. `max_rows` stays 1024.
- 2026-11-16 (accepted; lab notebook A24): the head is a score network on the cosine SDE (σ(ε) = 10⁻⁵), without the
  second-order term or the hinge; study 24 measured it best and cheapest at the population's resolution (IS efficiency
  0.91 at width 10⁻³ against 0.44 for the energy). The energy stays in the code, unused. These are the code's defaults.
- 2026-11-16 (accepted; lab notebook A24, study 27): the second-order term stays off. With the density from RK4 at 128
  steps it lowers the error at 10⁻³ (0.43 → 0.34 nat) and raises it at 3 × 10⁻³–10⁻²: equal averaged over widths, a
  worse population error, 1.8× the step. Heun at 32 steps flatters a first-order head by ~0.1 nat at 10⁻³: head
  comparisons now use RK4 at 128 steps. One first-order run went NaN near step 1.4 × 10⁵; the trainer skips
  non-finite steps (`Result.skipped`).
- 2026-11-16 (accepted; lab notebook A27, model book B10 "The instrument, learned from the data"): instrument terms
  correct the network's input, so it is never retrained when they are re-estimated: the drift subtracted, the error scale
  and jitter folded into each row's error (exact for Gaussian noise), rows of known bad epochs removed. The stream trains
  with a residual drift (rms σ_res) and the encoder drops t₀ from its context (the signal is stationary; nothing tied to
  absolute time is left in the input). On DR4 the drift is learned by EM over the instrument on a random subsample: a
  robust common-mode start, then the stars' posteriors from the network weighted by the exact likelihood, and the drift as
  one Gaussian linear solve given them, jointly with Λ. Blends, outliers and unusable rows stay in the stream (default
  preset) and in the exact likelihood. Open (Appendix Q): the outlier rate and width, which the input cannot carry; a drift
  depending on G, colour or scan position.
- 2026-11-16 (A27, "How many stars, and which"): against the giants' own slow variability the loop needs 10⁵–10⁶
  stars (~1 A100-h an iteration with the network and importance sampling at 10⁵, ~200 with the exact pipeline, which
  checks the loop once at 10⁴); the drift preferably from quiet stars of the giants' G and colour (no θ, one exact solve,
  ~10⁻⁵ from 10⁵ stars), selected without a network: by what they are (CMD, parallax, Gaia's variability flags), by the
  drift-free difference of the two fields of view, by the exact constant model inside the loop; the giants' loop checks.
  Needs DR4 epoch photometry for those stars.
- 2026-11-16 (accepted; A27 "The band ratios", model book B4, designed): the band ratios become each star's parameters
  with a prior from its measured T_eff, ln r_b ~ N(ln r_b^law(T_eff), 0.15²): the law a black body's temperature
  derivative at the pivot wavelengths (r_BP ≈ 1.21, r_RP ≈ 0.80, flat in T_eff; `stars.band_ratios`), the scatter broad
  on purpose (it covers our old constant 1.4 and stars off the law). The simulator draws them; the head infers
  (ln r_BP, ln r_RP) beside θ, so importance sampling stays exact with no integral over r in the likelihood; the exact
  likelihood takes them as arguments; the law's offset and scatter are population-level, calibrated later from the
  pooled ratio posteriors. The M5 grid pipeline keeps the constant for now (quadrature over ln r to follow).
- 2026-11-16 (planned; Appendix Q): the ablation "why not amortize everything": study 30 compares the heads' families on
  Λ-free benchmarks (score network, straight-path flow matching, a normalizing flow); E6 runs A18's Λ-conditioned design
  (conditioned posterior head + population head) against ours on the same simulated surveys, same encoder and budget.
- 2026-11-16 (open; Appendix Q): the sample's purity (long secondary periods, binaries, Miras in a luminous-giant selection),
  the template's flexibility (long-secondary-period term, dipole modes, free granulation, coherent component), and a
  ratio scatter depending on T_eff, to settle on Gaia DR3's long-period variables and a misspecification study.
- 2026-11-17 (accepted; lab notebook A28, study 29; model book B7): the training prior of (A, ν_c, Q) becomes a
  super-Gaussian e^{−|φ|⁴} in the head's coordinates instead of a box: the box's walls are the head's one failure
  (efficiency 0.34, k̂ 0.88 for narrow posteriors at a wall); p = 4 keeps k̂ below 0.5 everywhere. Physical limits are
  never crossed, and the coordinates stay affine in the logarithm except near one: Q's becomes log₁₀(Q − ½) (Q = ½ at
  φ = −∞, core from Q = 1; built). The amplitude's upper edge is the flux model's limit of validity, not a physical
  one, and waits on the scoping below.
- 2026-11-17 (open; Appendix Q "Misspecification and scope"): a Gaussian process in relative flux fails at large amplitude
  (negative fluxes, no skew), while one in log flux breaks the likelihood's structure (non-Gaussian noise for faint
  stars, blends no longer linear); the template is still a toy (no non-radial, mixed or gravity modes, no long secondary
  period). Either a selection where the model is valid (a modelled selection function) or a mixture of models each valid
  in its regime; chosen by the target science, to settle first, with a misspecification budget (a bias matters past
  s/√N). Amortization hides misspecification: the importance weights check the head against the model, not the model
  against the data.
- 2026-11-17 (accepted; Appendix Q, dependency graph): the first paper is T1, the seismic scaling relations at high
  luminosity, on small-amplitude giants selected on observables (measured rms, DR3's classes): the domain where the flux
  Gaussian process is valid, its selection simulated. M10's training prior and the amplitude's upper edge follow T1's
  domain. The later goals (T2′, T3, T4, T2, T5) are climbed in the graph's order, each reusing the pipeline below it.
- 2026-11-17 (accepted; PLAN "The path to T1"): M10's tasks are linearized on T1: T1.1 the domain, T1.2 the training
  data, T1.3 the exact likelihood, T1.4 E4, T1.5 E5, T1.6 misspecification in the domain, T1.7 luminosities, T1.8 E6,
  T1.9 the DR4 reader, T1.10–11 E7 and DR4. Study 30, the amortize-everything ablation, M10.1b and the ratios' scatter
  come after T1. The pipeline is to be ready on December 2; the measurement follows on the real data.
- 2026-11-17 (proposed; lab notebook A29): the encoder's rows enter as a Z score through a per-star, per-band
  marginal outlier mixture (Φ⁻¹ of its CDF) with their outlier responsibility, the mixture's centre and scale entering
  the star's context (invertible: nothing lost); the head is conditioned on [E(x), g(context)]. Options, decided by
  study 32 (the ablation) before E4.
- 2026-11-17 (accepted; lab notebook A30): T1's domain (log L 2.5–3.7, T_eff 3300–5200 K, G 8–13, ≥ 30 G rows,
  robust G scale ≤ 0.1), applied to simulated stars as to real ones. Δν leaves the training prior: the orders between
  modes n = ν_c/Δν are drawn broadly (log₁₀(n − 1) super-Gaussian, core [1.2, 15], n > 1 at −∞); every Δν law is the
  population's, applied by guidance (a conditioned network would move the breadth into a hyperprior fixed at training).
- 2026-11-18 (proposed; lab notebook A31): T1.8's population fit designed for free laws: the relations' exponents and a
  metallicity term free (the model book's B6 fixes the exponents), [Fe/H] latent with its error, the mass from MIST
  isochrones conditioned on (L, T_eff, [Fe/H]) with nuisances (at fixed L and T_eff the giants' mass moves 0.36 dex per
  dex of [Fe/H]: an independent mass would turn that into a fake metallicity term), anchors for the zero point; E6's
  surveys with non-textbook truths. Four decisions left open (A31's last section).
- 2026-11-18 (accepted; A31): the relations are fitted in their premises' variables, log ν_max against log g and
  log Δν against log ρ̄, with free exponents: mass and luminosity tied through gravity and density, rather than a free
  mass exponent (measurable only by the few anchors, Kepler's masses being circular) or a fixed one (assuming the
  scaling with g under test). The luminosity range measures the exponents; the anchors fix the zero points and test the
  tie; E6 measures what a broken tie would bias.
- 2026-11-18 (A31): Kepler's giants join the fit through their catalogue ν_max and Δν; the relation is broken at the edge
  of Kepler's regime and continuous there, so Kepler fixes the value at the break (the calibration) and its own slope,
  and Gaia alone the slope, curvature and temperature and metallicity terms below (your point: one power law across
  both would let Kepler set the slope). A catalogue offset, measured on the stars both missions observed, keeps a
  difference of ν_max estimators from passing for a jump at the break.
- 2026-11-23 (accepted, your call): December 2 stays "pipeline ready to run on DR4". T1.6 is revised: first a Fisher
  misspecification study (T1.6a) of the nested template against a flexible model (the full comb near ν_max, rotational
  splitting, magnetic effects, LSPs) on Gaia's sampling, the bias on ν_max and Δν per star and on the relations'
  coefficients against the budget, and Gaia's sensitivity to each feature, before the DR4 run; then simulations (T1.6b),
  the paper's validation. New T1.13: long secondary periods as a nuisance in the generative model, the likelihood, the
  simulator and the grid (amending the 2026-11-09 decision that kept them in the simulator only); their science in the
  first paper only if clear. Study 45's profiling run (about 1 A100-hour a star as built) puts the grid's cost back on
  the critical path (study 47).
- 2026-11-23 (accepted, your call): T1.14, the T1 pipeline as one source of truth. The audit found the package's pipeline
  entry to be M5.5's class-evidence pipeline while T1.12's grid runs only in study tasks, the archive client and the list's
  selection in studies, T1.8 unbuilt and no end-to-end test. Plan: those pieces into the package (T1.14a), a `star-grid`
  task replacing the old pipeline as the main path with B7 rewritten (b), a `thermometer` task (c), one run chaining them on
  simulated DR4 files with its own end-to-end test and golden numbers, E7's rehearsal (d), T1.8 on its output (e).
- 2026-11-23 (your call): the per-star method is still open: the nested template on T1.12's adaptive grid is the
  candidate, to be settled by T1.6's Fisher study and the grid's cost (perhaps a hybrid with the network); T1.14b defines
  the per-star stage's interface first. T1.13 becomes the LSP mixture (each star with or without an LSP component, the
  fraction a population parameter) and joins the critical path.
- 2026-11-25 (your call): the per-star methods named for a reader of simulation-based inference: NPE (neural posterior
  estimation: the network, "the head" in the code), NPE-IS (its draws as the importance-sampling proposal), tilted NPE-IS
  (the proposal tilted by a pilot population density), guided NPE-IS (the population as guidance in NPE's sampler, not
  built), NPE-seeded grid IS (a small grid placed by NPE, its cells the proposal). Study 59 (lab notebook A51): no
  NPE-IS method yet within the budget, the 10⁶-step NPE off on the bright stars; the grid stays the stage's method.
- 2026-12-03 (your call, PLAN T1.22): the network retrained for DR4. On DR4's bright pilot study 62's network flagged 94 % of 855 stars, its proposals 1–2 dex from the likelihood in σ_L and Q (the rehearsal's tenths), and DR4's bright stars' posteriors, three times narrower in ν_max than the rehearsal's faint ones, poorly covered by the broad proposal. Decided: L and T_eff leave the context (the training prior draws θ without regard to the star and has no scaling relation, so they carry no information there, and they lie off training's range on DR4), with BP−RP and the G-only band flags; the sky position and the number of rows stay, G open. The rows' relative times stay, as Fourier features of Δt from the star's first epoch (the absolute start time out since A27). The periodogram's 8 peaks by default. The training stream to cover DR4 in its errors (to ~0.3 ppt), its LSP prior and its blend prior (`design/blend_prior_v2.md`'s instrumental floor). First a test of the current network on DR4 stars (errors raised, L and T_eff moved into range) to say which matters.
- 2026-12-03 (T1.22 built, study 119): the encoder's star token reads the row count alone (`context="rows"`; G, colour, L, T_eff and the sky position out), the band flags out of G-only tokens; the v3 stream (`calibrated_v3`: the error curve × 0.15–1.2; the instrument's scan-angle floor from study 109, `ScanFloor`); both networks retrained on study 95 v1's recipe with the periodogram's 8 peaks. The configuration lives in one place, the model book's Table B6.1; older networks load unchanged (the new fields kept out of `hyperparameters.json` at their defaults).
- 2026-12-03 (T1.22, the frequency range): T1's domain reaches log L 2.0, so the training prior's ν_c core now runs from periods of 0.5 d (`train-posterior`/`training-set --period-min`; to 2 d⁻¹, the per-star stage's box) and the periodogram is the encoder's setting (`periodogram_max` 2.4 d⁻¹, `periodogram_n` 8192, the same step; study 95's networks keep 0.6 and 2048); the loaders carry the grid to the workers (`TrainingLoader(periodogram_grid=)`).
- 2026-12-03 (T1.22, the prior in one place): `stars/seismic_prior.py` defines T1's prior once, as versions (`t1-v1`, every earlier run and every default; `t1-dr4`, the DR4 networks'); `TemplatePrior.from_seismic` and `LSPPrior.from_seismic` derive the training prior and the stage's LSP prior, `star_stage.X_RANGE`/`U_RANGE` are `t1-v1`'s. `t1-dr4` ties the LSP's period to ν_c (P_L ≥ clip(10/ν_c, 30, 1000 d), A61's T1.6L (f)): training redraws ν_L; the stage normalizes the LSP's prior at each x, the grid's log K per cell from points over the whole box (`LSPMarginal.log_k_at`, checked against a direct integral), NPE-IS's `Box(lsp_edge=)`. `exact.log_prior` refuses the edge (not built). The gold references stay `t1-v1`.
