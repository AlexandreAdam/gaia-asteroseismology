# PLAN

Living roadmap for turning the asteroseismology study into a modular package, ready for Gaia DR4
and for a blind light-curve challenge with a colleague. **This file is the source of truth for
what we are doing and why.** See [How we work](#how-we-work) for the update and commit rules.

## Status

- **Current milestone:** M10 as the path to T1, the first paper (Science goal below; M10's "The path to T1", steps
  T1.1–T1.11): the pipeline ready to run on DR4 on December 2, the measurement after. M5's open items and M3.7 are after T1.
- **Next task:** the main track is the MVP without the network (decided 2026-11-20; **revised 2026-11-26: the NPE is critical**, items 5–7 below). **December 2 is still
  "pipeline ready to run on DR4"** (confirmed 2026-11-23), the measurement after. **Revised 2026-11-23:** two
  structural questions join the critical path, because the DR4 run would have to be repeated if either changed after
  it: **T1.6's Fisher misspecification study** (is the nested template's structure right, given what Gaia can see of
  the full comb, rotation and magnetic effects?) and **T1.13, the long secondary period as a nuisance** in the
  generative model, the likelihood, the simulator and the grid. The critical path, in order:
  0. **T1.6L (raised 2026-11-26, critical): is the template right for T1's large-amplitude giants?** At least 37 % of
     T1 are DR3 long-period variables at S/N ~10 (**corrected 2026-11-28**, A52: 37 % is DR3's variables'; of
     all T1, LPVs are 8 % and 8–21 % have S/N > 3); a template change would mean retraining the network, so this is
     settled first (PLAN T1.6L; notebook Q). **Settled for DR4 2026-11-27 (your call; A57):** the template is kept as
     a measuring stick, not a model of the star; ν_c and c equal ν_max and Δν at Gaia's resolution (A58: no calibration term); the
     paper-scale validation (T1.6V) after December 2. Left: (f), the LSP prior against ν_max. **2026-11-27 (A59):**
     the template keeps its three modes with c = 1 and s = 1 fixed (three free parameters; the single mode biases ν_c
     high); the single mode against the template decided on injections, study 77 (`template-injection-v0`, planned, to
     submit); the Δν relation out of T1's law proposed (no star carries information on Δν). The LSP's effect on ν_max
     and a flag for the stars it captures: study 78 (`lsp-injection-v0`, planned, to submit).
     **The model simplified, and how it propagates** (2026-11-27): `design/T1_model_simplification.md`: the accepted
     decisions (measuring stick; no calibration; one mode rejected; B1; NPE production), the proposed ones (A: the Δν
     relation out of the law; B: a contamination term; C: the LSP-capture flag), the gates (G1, G2: your calls on A and
     on the NPE head), and thirteen work packages with proposed owners and order. **Revised by A62 (study 79):** Gaia's
     light curves carry weak information on Δν that the population sums (the rehearsal's exact fit: a_ρ ± 0.07 from 388
     stars; the box test: none of it from the grid's bounds), so c stays free and the Δν relation is kept (proposed);
     validation stratified by number of epochs (WP12); the LSP's captures handled in the population (WP13).
  1. in parallel: **T1.6 (Fisher)** on the laptop; **T1.13, the LSP in the model** (one model since 2026-11-24; design, then in the likelihood, the
     simulator and the per-star step: on the critical path, 2026-11-23); the evaluator benchmark (study 47, done
     2026-11-23: 44 ms a cell on an A100 at a 16 384-row batch, 1.2 s on a genoa core; 5 × 5 nodes rejected as is);
  2. **The per-star computation, still open** (2026-11-23): no method yet is both affordable and shown to drive the
     systematic error below a budget; the adaptive grid (T1.12) is one candidate among several (stopping rules, the
     network with importance weights, a hybrid). **T1.15** chooses it quantitatively, on a simulated population, by
     the bias it leaves in the population parameters against their statistical error, and its cost. The grid's own
     work continues inside T1.15 as one arm: **T1.12, the grid pipeline**, its cost brought within reach: the profiling run of study 45 measured 160–250 ms a
     cell on an A100 and 25–30 thousand evaluations a star (about 1 GPU-hour a star; log Z settled after a fifth of
     them), far above the forecast below; the levers are the batch (study 47), the stopping rule (study 45's reference
     comparison) and the node counts; then the LSP in the evaluator and V1–V2 on simulated stars;
  3. **T1.17, metallicity** (added 2026-11-23, critical: source, errors, propagation into the thermometer and the
     population fit), and **T1.7's thermometer**, minimal (the joint fit built 2026-11-22; the per-star A₀ prior by region built 2026-11-23,
     the maps on rusty's ceph; the prior's first run on the DR3 rehearsal sample (study 49) planned; the December 2 star list refined
     on rusty 2026-11-23, 3.91 M of DR3's 4.82 M candidates kept (A34, study 50); the prior's run on it built as study 57, `dust-prior-list-v0`, to submit);
  4. **E7** with the grid (throughput, failures).

  **Revised 2026-11-26 (the audit, `notes/audit/audit.pdf`; your calls):** the NPE becomes critical (the grid's 23–45
  A100-minutes a star put T1's list out of its reach), and one more head is all the time allows, so its training must
  match the pipeline now. Three tasks join the critical path, in order:
  5. **T1.19, study 62's head checked against DR4's inputs** at its 10⁶-step export (errors with jitter, bad epochs
     kept, ε per star; ψ joined from DR4's `commanded_scan_law` by the reader), with the v2 stream built and tested on the laptop meanwhile, so that a fine-tune or a
     retrain goes in as soon as the check says so;
  6. **T1.20, the gold sample v1** (study 70 v1): the per-star methods scored on the stage as it runs (the LSP in, the
     stage's range, T1's S/N mix, the population fit's own densities), NPE-IS, tilted and guided NPE-IS among the arms;
  7. **T1.21, the rehearsal v1** (study 66 v1): end to end through simulated DR4 files, DR4's conditions (ψ through the
     reader's join, bad epochs kept, the instrument fitted), T1's population (luminosity function, S/N mix, the cut on observables,
     per-star errors), with the NPE route as an arm beside the grid.
  The audit's storage and chain fixes (A1–A4, B1, D1–D3) come before T1.20 and T1.21, which measure the code they fix.

  **Revised 2026-12-03 (the network's pilot on DR4, study 118; your call):** study 62's network fails on DR4's bright
  stars (94 % flagged, proposals 1–2 dex from the likelihood), so
  8. **T1.22, the network retrained for DR4**: L and T_eff out of its context, the periodogram's peaks in, the training
     stream's errors, LSP prior and blend prior made to cover DR4. **Built and planned 2026-12-03** (study 119,
     `network-dr4-v0`, both networks; the laptop test skipped, your call); the configuration enshrined in the model book's
     "T1's two networks" (Table B6.1); the prior in one place (`stars/seismic_prior.py`, `t1-dr4`). **Submitted
     2026-12-03 23:25 UTC** on 8a58a6b.
  9. **T1.23, thermometer v4** (2026-12-03): T_eff and [M/H] from the RVS/XP spectra's labels (σ 30 K), A₀ and L from
     the photometry given them; **submitted** 2026-12-03 23:48 UTC (runbook §D1b).
  9b. **T1.24, thermometer v5** (2026-12-04, your call: "let's get the extinction from the XP spectra"): no fit; T_eff,
     log g, [M/H] and A₀ from the labels, ℓ from K_s and the parallax (`thermometer-labels`); study 123 measured A₀'s
     error and chose it on the red clump. **Built and planned** (3 genx tasks, worst 1.2 core-hours; runbook §D1c); v4 is
     read and superseded: every reader moves to v5.
  10. **The grid pilot** (2026-12-03, your call): 300 stars at S/N 3–10 and ≥ 10 in T1's band by v3, the grid under
     `t1-dr4` with a per-star budget (`dr4-grid-pilot-v0`, runbook §D2d); the benchmark for the retrained networks.
     Built and planned; selected on v3's band (no task waits for v4), those outside v4's set aside when read.
  **Revised 2026-11-27 (your call):** the grid is demoted to a fallback (the stars the NPE serves badly) and an
  independent check; the NPE route is the production path. The grid's hand-off is built correctly all the same (B1 and
  its storage, T1.14e), but the grid-only items (A1, A2, D5, the scoring of C1) wait unless the fallback needs them.
  **T1.18, the DR4 campaign** (added 2026-11-24): every DR4 step a prepared run, chained into one campaign submitted on
  December 2; the list is in T1.18, built before the release.
  The frame for all of it, added 2026-11-23: **T1.14, the T1 pipeline as one source of truth** (every stage a package
  module with a task, one run chaining them, tested end to end; built: the per-star stage (`star-stage`, `star-merge`,
  2026-11-24) and the population fit's first form (`population-fit`, `exponent_fit`, 2026-11-24), chained on simulated
  surveys (study 66); missing (audit D2, B2): the DR4 path into the stage (the archive client and the list's selection
  still in studies, no task from DR4's epoch files to clean shards), the thermometer's task, the population fit's DR4
  input with per-star covariances). Its
  per-star stage takes whichever method T1.15 chooses, with the LSP in, and the posterior predictive checks
  (T1.15f) as part of its output.

  After December 2: T1.6's simulations (study-07 style, for what the Fisher study flags), the paper's validation;
  the LSP science (separating the hypotheses at the population level; in the first paper if the signal is clear);
  T1.7's full checks and the simulator's error model; T1.8 (NUTS on the grids' likelihoods). Two clusters from now
  on (rusty and popeye, design/cluster_resources.md; autoslurm's MULTI.1 proposed for using both, and for working
  from home). Study 39 v2 done 2026-11-22 (A32); the head's role decided 2026-11-26: critical (T1.19–T1.21), study 62
  (`template-head-lsp-gband-v0`) training. The drift's decision taken 2026-11-24: fitted on DR4's quiet stars (T1.16 (j)). Waiting on the cluster
  (Alexandre): fetch `drift-information-v0` (study 28); submit study 47; submit study 65 v1 (`lsp-reference-v1`); study 66
  (`full-rehearsal-v0`) submitted, its stars tasks resized to 4 h (2026-11-26, c4d936c); study 70 (`gold-v0`, the gold sample: blackjax 1.7.1 to install
  in the cluster environment first).
- **Last updated:** 2026-11-26

## Science goal

**The first paper (T1, decided 2026-11-17; lab notebook Appendix Q, "The goals as a dependency graph"):** the seismic
scaling relations of luminous red giants above the reach of *Kepler* and TESS: how ν_max (and Δν where Gaia resolves
it) scale with luminosity and T_eff, from log L ≈ 2.5 up to and past the RGB tip, the continuation of solar-like
oscillations into the OSARGs, from Gaia DR4's epoch photometry.

- **Domain:** small-amplitude giants, where the flux Gaussian process is valid, selected on observables (the measured
  rms, Gaia DR3's variability classes; luminosity, colour and magnitude), so that Miras and large semiregulars are cut
  by a selection that is simulated, not modelled by the likelihood.
- **Population quantities:** the relations' coefficients and intrinsic scatter (Λ), with the instrument (the drift)
  learned beside them; a per-star bias matters past s/√N, so the misspecification budget is set on these.
- **Anchors:** *Kepler* and TESS giants where they overlap, for the zero point.
- **Gaia's sensitivity and the model's validity (2026-11-23):** the paper establishes what Gaia's sampling can see of
  a giant's oscillations (the full comb of radial orders and degrees, rotational splitting, magnetic effects) and that
  the nested template's structure leaves no bias at the population's precision, by a Fisher analysis against a more
  flexible model, then simulations (T1.6): the method's validation, before the measurement is trusted.
- **Long secondary periods (2026-11-23):** observed in many luminous giants; modelled in every star's
  likelihood (the template plus an LSP whose amplitude may be negligible, the fraction a shape of the population's LSP
  model; one model since 2026-11-24; T1.13, on the critical path), whatever the
  science yield. The population may separate the LSPs' explanations; that result is
  in the first paper if it is clear, later otherwise.
- **A comparison to keep in mind (2026-12-10): Hon et al. 2026, arXiv 2612.14928.** They calibrate DR4's GSP-Spec
  log g to a seismic scale for 4.07 million giants: a normalizing flow in (T_eff, [Fe/H], L, log g_Spec) trained on
  288 198 stars whose ν_max is published from *Kepler* (Yu et al. 2018, 2020), K2 (Zinn et al. 2022) and TESS (Hon et
  al. 2021, Hatt et al. 2023), via ν_max ∝ g/√T_eff (the training set is Palicio et al. 2026, arXiv 2612.03724,
  Sect. 3.3). They measure no ν_max themselves. Above *Kepler*'s and TESS's reach their ν_max is an extrapolation of
  the scaling relation through a smooth flow, and its edge (the flow's log-probability cut at −2.61) needs reading for
  our luminosity range. Part of the paper's motivation may become that comparison: Gaia's own ν_max for luminous giants
  against the ν_max their calibrated log g implies, star by star and as a relation.
- **The closest prior work (2026-12-11, your words: "it looks like the paper we are about to write"): Auge et al.
  2020, AJ 160, 18, arXiv 2003.05459**, "Beyond Gaia: Asteroseismic Distances of M Giants Using Ground-based Transient
  Surveys" (Auge, Huber, Heinze, Shappee and others). ν_max of luminous giants from ground-based survey light curves,
  ASAS-SN (V, then g) and ATLAS (c, o): 217 *Kepler* M giants with ν_max 0.2–5 µHz, plus 276 APOGEE stars for a
  log g test; Lomb–Scargle periodograms smoothed by σ = 0.05 µHz, Monte Carlo errors, detections at FAP < 10⁻¹⁰ and
  S/N > 25; against *Kepler* a mean fractional difference of 3 ± 2 % and an 18 % scatter, ~15 % distances; they
  forecast asteroseismic distances for ~2 × 10⁶ Galactic M giants. **No detection above ν_max ≈ 1 µHz** (per-epoch
  floor ~0.02 mag). What the T1 paper adds against it: Gaia's own photometry for every star with its parallax-based
  L and spectroscopic T_eff, ν_max over 0.3–5 µHz by a likelihood with the instrument modelled rather than a
  periodogram peak, and the scaling relations as a population fit, past the RGB tip. Its introduction and comparison
  cite it; where both measure a star below 1 µHz, its ν_max is a check on ours. (Read from the arXiv abstract and
  HTML; the paper itself still to read in full.)
- **What it is not:** variability along the whole branch (T2), the RGB/AGB separation (T3), mode lifetimes and Miras
  (T4), TP-AGB lifetimes (T5, the ultimate goal). They are the later rungs, climbed in the order of Appendix Q's graph, each
  reusing the pipeline below it.

## Goals

1. **Organised by use, modular by mathematical role.** The top level follows the workflow
   (observations → star models → simulation → star inference → population inference →
   validation); inside, each module is one mathematical topic, named in whole words (see Naming rules). Each module's docstring states what
   it computes, with equations, and cites its section in the LaTeX reference.
2. **Real objects instead of dicts.** `LightCurve`, `Epochs`, `StarModel`, `LikelihoodGrid` and
   `Truth`/`Estimates` tables, so that DR4 epoch photometry and foreign simulations can flow
   through the same code.
3. **A file contract for the blind test.** The colleague generates light curves with his own code
   (his Gaia sampling, waveforms and outliers), writes them as HDF5 following our schema, and
   keeps the truth to himself. We run the pipeline and he scores it.
4. **Documentation:** a LaTeX math reference (one section per subpackage) plus an MkDocs site
   (tutorials, data format, API generated from docstrings).
5. **Reproducibility:** the study figures and numbers in `notes/` keep regenerating identically.
   A golden-number regression test guards every commit.

## Target structure

### Naming rules
Names are the first layer of documentation: the MkDocs navigation and the LaTeX reference
sections are generated from them.
1. **Modules and subpackages use whole words** that say what the code computes: `scaling_relations.py`,
   not `scaling.py`; `hierarchical_model.py`, not `hier.py`. No abbreviations in file names.
2. **Subpackages are nouns for a topic** (`sampling`, `simulation`, `likelihoods`), and each one maps
   to one section of the LaTeX reference and one page of the docs.
3. **Classes are spelled-out nouns** (`Hyperparameters`, not `Psi`; `SolarLikeStar`, not `SeismicStar`).
4. **Functions are verbs or the quantity they return**: `sinusoid_loglike_grid()`, `e_step()`,
   `large_separation()`.
5. **Variables may use the paper's symbols** (`numax`, `dnu`, `Q`, `psd`, `T`), because they map
   one-to-one onto the LaTeX notation. Each module docstring lists the symbols it uses.
6. **Study scripts are named after the question they answer**, with a number for run order.

```
src/gaia_asteroseismology/
  conventions.py            units (d⁻¹ ↔ µHz), time system (TCB days since 2010.0), PSD normalisation
  coordinates.py            ICRS / ecliptic / galactic conversions
  observations/             what Gaia gives us
    source.py               Source: position, photometry, astrometry of one star
    lightcurve.py           LightCurve (one star, all bands)
    lightcurve_set.py       LightCurveSet (ragged storage), Batch (padded, masked)
    epochs.py               Epochs, Sampler protocol
    photometric_systems.py  bands, zero points (Vega, AB) per data release
    unit_conversions.py     Gaia flux ↔ Vega/AB mag ↔ Jy ↔ relative flux, with errors
    (M3)                    HDF5 schema v1, read / write shards, VDS master, validator + CLI
  stars/                    models of a star, shared by simulation and inference
    star_model.py           StarModel protocol, SHOMode (backend-neutral kernel parameters)
    oscillators.py          stochastically driven damped oscillators (SHO terms), MultiModeStar
    solar_like.py           SolarLikeStar: modes spaced by Δν(νmax) + granulation b₁(νmax)
  simulation/               synthetic Gaia light curves
    gaia_dr4.py             GaiaDR4Sampler: scanning law + gaps + transit loss → Epochs
    nominal_scanning_law.py analytic Gaia scanning law, FoV transits
    commanded_scanning_law.py   ESA commanded law (via gaiaunlimited)
    data_gaps.py            DR3 gap list, mission dates
    photometric_noise.py    per-transit σ(G)
    star_populations.py     OscillatorPopulation, toy luminous-giant draws
    light_curves.py         StarModel + Epochs + noise → light curve (Truth in M4)
    systematics.py, outliers.py   (M4)
  star_inference/           everything that measures one star
    frequency_grid.py       trial frequency grids (resolution ~1/T)
    periodograms.py, window_function.py
    bandpowers.py           bandpower templates, Fisher matrix
    sinusoid_likelihood.py  sinusoid least squares (generalised Lomb–Scargle)
    gaussian_process_likelihood.py  SHO and solar-like GP likelihoods, Δν scan, 2D grid
    nuisance_regressors.py  design matrix of linear systematics (FoV offsets, scan angle)
    priors.py               νmax priors (log-normal, log-uniform; from L and Teff in M5)
    grid_posterior.py       posterior and MAP on a frequency grid
    (M5)                    LikelihoodGrid / Posterior (M2 D1), LightCurveSet → estimates table
  population_inference/     many stars at once
    scaling_relations.py    solar references, νmax and Δν from M, L, T (A, b₀)
    hierarchical_model.py   Hyperparameters, population model
    likelihood_compression.py   Gaussian-mixture compression of per-star grids
    expectation_maximization.py EM, PX-EM, SQUAREM, online EM
    gradient_optimization.py    L-BFGS on the marginal likelihood
  validation/
    recovery_metrics.py     νmax recovery criterion (on-mode criterion: parking lot)
    monte_carlo.py          parallel recovery experiments
    blind_challenge.py      score estimates against a truth file (M7)
studies/                    the six steps, study_support.py (paths, save_numbers, plot style),
                            reference sky positions
tests/                      unit tests + golden-number regression
docs/                       MkDocs site
notes/reference/            LaTeX math reference;   notes/studies/   the three existing notes
```

Where existing code goes (moved in M2, not rewritten). Old names are deleted in the same commit
(design M2, D3); this table and the renames below are the record.

| now | goes to |
|---|---|
| `gaia_nsl.py` | `sampling/nominal_scanning_law.py`, `commanded_scanning_law.py`, `data_gaps.py`; coordinate conversions → `coordinates.py`; `obmt2tcb` → `conventions.obmt_to_tcb` |
| `population.py` | `stars/oscillators.py`, `stars/populations.py` |
| `spectral.py` | `spectral/` (`freq_grid` from `seismo.py` → `spectral/frequency_grid.py`) |
| `seismo.py` | `physics/scaling_relations.py`, `photometry/noise_model.py`, `stars/solar_like.py`, `stars/populations.py` (`draw_star`, `simulate`), `likelihoods/{sinusoid,gaussian_process,nuisance_regressors}.py`, `inference/priors.py`, `inference/grid_posterior.py` (`map_freq`, `posterior`) |
| `seismo_mc.py` | `validation/monte_carlo.py`, `validation/recovery_metrics.py` |
| `hier.py` | `population_inference/`; solar reference values → `physics/scaling_relations.py` |
| `common.py` | `paths.py` (ROOT, FIG, DATA, NOTES, `save_numbers`), `plotting.py` (`style`, `COLORS`), `sampling/gaia_dr4.py` (`Sampler`, `P_DROP`), `validation/monte_carlo.py` (`n_procs`), `scripts/reference_positions.py` (`POSITIONS`); `YEAR` → `conventions.DAYS_PER_JULIAN_YEAR` |

M2b moves (design [M2b_restructure.md](design/M2b_restructure.md); same rules: old paths deleted
in the move commit):

| now (after M2) | goes to (M2b) |
|---|---|
| `physics/scaling_relations.py` | `large_separation`, `granulation_frequency` → `stars/solar_like.py`; solar references → `population_inference/scaling_relations.py` (with `A`, `B0` from `hierarchical_model.py`) |
| `spectral/*.py` | `star_inference/` (same file names) |
| `likelihoods/sinusoid.py`, `gaussian_process.py`, `nuisance_regressors.py` | `star_inference/sinusoid_likelihood.py`, `gaussian_process_likelihood.py`, `nuisance_regressors.py` |
| `inference/priors.py`, `grid_posterior.py` | `star_inference/` |
| `source.py`, `lightcurve.py`, `lightcurve_set.py`, `sampling/epochs.py` | `observations/` |
| `photometry/photometric_systems.py`, `unit_conversions.py` | `observations/` |
| `photometry/noise_model.py` | `simulation/photometric_noise.py` |
| `sampling/gaia_dr4.py`, `nominal_scanning_law.py`, `commanded_scanning_law.py`, `data_gaps.py` | `simulation/` |
| `stars/populations.py` | `simulation/star_populations.py` (`OscillatorPopulation`, `draw_solar_like_star`), `simulation/light_curves.py` (`draw_light_curve`) |
| `paths.py`, `plotting.py` | `studies/study_support.py`; matplotlib → `studies` extra |

Renames (applied in the M2 task that moves the code):

| now | becomes |
|---|---|
| `Psi` | `Hyperparameters` |
| `SeismicStar`, `seismic_kernel` | `SolarLikeStar`, `solar_like_kernel` |
| `population.Star` | `MultiModeStar` |
| `seismo.draw_star` | `draw_solar_like_star` |
| `population.simulate`, `seismo.simulate` | `draw_light_curve` (one function; `jitter` 1e-10 / 1e-12 kept as before) |
| `ls_grid`, `gp_grid`, `gp_grid2d` | `sinusoid_loglike_grid`, `gp_loglike_grid`, `gp_loglike_grid_2d` |
| `dnu_scan` | `large_separation_loglike_scan` |
| `map_freq`, `posterior` | `map_frequency`, `grid_posterior` |
| `dnu_of_numax`, `gran_of_numax` | `large_separation`, `granulation_frequency` |
| `sigma_G` | `per_transit_error` |
| `freq_grid` | `spectral.frequency_grid` |
| `estep`, `mstep`, `em_map`, `batches` | `e_step`, `m_step`, `em_update`, `batch_slices` |
| `NAMES`, `prior_psi`, `log_posterior_psi`, `log_marginal`, `grad_theta` | `HYPERPARAMETER_LABELS`, `reference_hyperparameters`, `log_posterior`, `log_marginal_likelihood`, `log_posterior_gradient` |
| `DEGEN`, `shift` | `DEGENERATE_DIRECTION`, `shift_along_degeneracy` |
| `common.Sampler`, `P_DROP` | `GaiaDR4Sampler`, its field `transit_loss` |
| `n_procs` | `worker_count` |
| `FIG`, `style` | `FIGURES`, `apply_style` |
| `seismo_mc.success`, `_init`, `_one` | `numax_recovered`, `init_worker`, `recovery_trial` |
| `obmt2tcb`, `radec_to_ecliptic_xyz`, `lonlat_to_xyz` | `obmt_to_tcb`, `coordinates.radec_to_ecliptic_unit_vector`, `coordinates.ecliptic_to_unit_vector` |

## Milestones

Each task has a **done when** criterion. Tick it in the same commit that finishes it.

### M0 Hygiene
- [x] M0.1 Baseline commit and tag `v0.0-scripts`, private GitHub repo. *Done when:* `main` and the tag are on GitHub.
- [x] M0.2 Write PLAN.md and a repo CLAUDE.md describing the workflow.
- [x] M0.3 Dev dependencies, pytest and ruff config in `pyproject.toml`.
- [x] M0.4 Tests: fast import smoke test, plus a slow golden-number regression for steps 01–03. *Done when:* both pass in a fresh venv.

### M1 Conventions and core objects (done; tag `m1`)
Design document: [design/M1_core_objects.md](design/M1_core_objects.md). Closed 2026-11-07. All decisions accepted; D8 moved to the M2 design document.
New objects go straight to their final location (see the tree above); old code does not move yet.
Every task's *done when* includes a module docstring with the equations and a Symbols table (D9).
- [x] M1.0 Settle the remaining decisions (D3, D4, D7, D9) in the design document. *Done when:* each is accepted or amended and summarised in the Decisions log. D8 may stay open.
- [x] M1.1 `conventions.py`: `PER_DAY_PER_MICROHERTZ = 0.0864`, `microhertz_to_per_day` / `per_day_to_microhertz`, one `PSD_NORM` with its derivation, the time system (D7). Replace `UHZ` and the duplicate `PSD_NORM`s. *Done when:* a test checks that the PSD integrates to the kernel variance, and the golden test passes.
- [x] M1.2 `sampling/epochs.py`: `Epochs` (`t, fov, psi`) and the `Sampler` protocol with explicit `rng` (D2). *Done when:* the golden test passes, and `seismo_mc` and `01_gaia_window` no longer touch `.rng`.
- [x] M1.3 `source.py`: `Source` dataclass (D5). *Done when:* unit tests cover required and optional fields.
- [x] M1.4 `photometry/`: `PhotometricSystem` with the Gaia DR3 zero points (checked against the Gaia documentation), `Unit`, conversion functions (D3). *Done when:* round-trip tests pass for every pair of units, the astropy cross-check passes, and the DR3 archive fixture reproduces the archive magnitudes to < 1e-4 mag.
  - [x] M1.4a Bands, the DR3 system (zero points checked against the Gaia DR3 docs, Table 5.4), `Unit`, conversions, round-trip and astropy tests.
  - [x] M1.4b Validate against the Gaia archive: DR3 `gaia_source` mean flux → magnitude matches to < 1e-4 mag in G, BP, RP (one TAP query; fixture `tests/data/dr3_mean_photometry_sample.ecsv`). The epoch-photometry fixture moved to M3.6.
- [x] M1.5 `lightcurve.py`: `LightCurve` = `Epochs` + `value, error, unit, system, F_ref, band, transit_id, flag`, with `.to(unit)` and `.in_band()` (D3, D4). *Done when:* unit tests cover validation, unit conversion and band views.
- [x] M1.6 `LightCurveSet`: ragged CSR storage (`start`/`count`), `LightCurve` views, sort-by-length with the original order kept, `.batches(B)` padding each batch to a multiple of 32 with a mask (D6). *Done when:* batches → unpadded round trip preserves every `(source_id, transit_id, band)` and value, and a test shows that the mask makes padding invisible.
- [x] M1.7 `stars/star_model.py`: `StarModel` protocol exposing kernel *parameters* as well as `.kernel()` and `.psd(f)`; `population.Star` and `seismo.SeismicStar` conform. *Done when:* a test checks `psd` against the kernel for both.
- **M1.8 deferred to M2.5:** `LikelihoodGrid` and possibly the `Posterior` protocol are built where the likelihood code moves, once D8 is decided.

### M2 Reorganize into subpackages (done; tag `m2`)
Design document: [design/M2_reorganization.md](design/M2_reorganization.md).

**Every M2 task** moves one topic into its subpackage, leaving the flat layout behind (D2, D3).
*Done when*, in addition to the task's own criterion:
- the moved code, its callers (modules, scripts, tests) and its new names land in one commit, and
  the old code and names are gone (grep);
- the moved modules have D9 docstrings (equations, Symbols, Reference) and are listed in
  `tests/test_docstrings.py`;
- `ruff check` is clean on the moved code;
- `pytest -q` passes, including the slow regression tests (golden, Monte Carlo, cached steps 04
  and 06) and the layering and script-import tests.

- [x] M2.0 Accept the decisions (revised: no shims or aliases, plain caches, top-level
  `coordinates.py`). Regression net: Monte Carlo regeneration test, frozen numbers of steps 04 and
  06 from the caches, script-import test, layering test. Script 06 caches `Psi` as plain vectors;
  the two caches converted. *Done when:* the decisions are accepted and all tests pass.
- [x] M2.1 `coordinates.py` (from `gaia_nsl` and `source`, astropy cross-check) and `sampling/`:
  split `gaia_nsl.py` into `nominal_scanning_law.py`, `commanded_scanning_law.py`, `data_gaps.py`;
  `common.Sampler` → `sampling/gaia_dr4.py: GaiaDR4Sampler(transit_loss=0.2)`; `obmt2tcb` →
  `conventions.obmt_to_tcb`. Delete `gaia_nsl.py`. *Done when:* the sampler tests pass against the
  new module and the coordinates agree with astropy to 1e-6 rad (actual 2×10⁻⁷ rad: IAU 1976
  vs 2006 obliquity, a 0.04″ difference).
- [x] M2.2 `physics/scaling_relations.py` (`large_separation`, `granulation_frequency`, the solar
  reference values from `hier.py`) and `photometry/noise_model.py` (`per_transit_error`). *Done when:*
  the solar values reproduce νmax,☉ and Δν,☉ in a unit test.
- [x] M2.3 `stars/`: `oscillators.py` (`MultiModeStar`), `solar_like.py` (`SolarLikeStar`,
  `solar_like_kernel`), `populations.py` (`OscillatorPopulation`, `draw_star`, `simulate`). Delete
  `population.py`. *Done when:* the StarModel tests pass against the new names.
- [x] M2.4 `spectral/`: `frequency_grid.py`, `window_function.py`, `periodograms.py`,
  `bandpowers.py`. Delete `spectral.py`. *Done when:* a unit test checks the window function
  against a direct sum.
- [x] M2.5 `likelihoods/` (`sinusoid.py`, `gaussian_process.py`, `nuisance_regressors.py`) with
  renamed grid functions; `inference/priors.py` and `inference/grid_posterior.py` (`map_frequency`,
  `grid_posterior`). Decide D1: **deferred to M5** (grids stay arrays). Delete `seismo.py`.
  *Done when:* D1 is decided and the grids match direct least-squares and celerite evaluations.
- [x] M2.6 `population_inference/` (split `hier.py` into `hierarchical_model.py`,
  `likelihood_compression.py`, `expectation_maximization.py`, `gradient_optimization.py`;
  `Hyperparameters`, `e_step`, `m_step`). Delete `hier.py`. *Done when:* the cached steps 04 and
  06 reproduce their numbers.
- [x] M2.7 `validation/` (`recovery_metrics.py`, `monte_carlo.py` with `worker_count`), `paths.py`,
  `plotting.py`; `POSITIONS` to the scripts. Delete `seismo_mc.py` and `common.py`, the last flat
  modules; drop `FLAT_MODULES` from the layering test. *Done when:* `ruff check src tests` is clean
  and every module is in the docstring test.
- [x] M2.8 `scripts/` → `studies/`, renamed by question: `01_gaia_sampling.py`,
  `02_population_spectrum_forecast.py`, `03_single_star_methods.py`, `04_single_star_recovery.py`,
  `05_hierarchical_likelihood_grids.py`, `06_hierarchical_inference.py`. Update README, CLAUDE.md and
  the notes. *Done when:* `ruff check studies` is clean, all regression tests pass, and the README
  layout matches the tree. Tag `m2`.

### M2b Restructure the package by use (done; tag `m2b`)
Design document: [design/M2b_restructure.md](design/M2b_restructure.md).

**Every M2b task** follows the M2 rules: a mechanical move commit, every caller updated, old paths
deleted (grep), D9 docstrings, `ruff check src tests studies` clean, and `pytest -q` green
including the slow regression tests (golden, Monte Carlo, cached steps 04 and 06). The layering
test is updated in each task to the D6 order for the parts that exist so far.

- [x] M2b.0 Propose the layout and accept decisions D1–D6. *Done when:* the design document and
  this task list are committed.
- [x] M2b.1 Dissolve `physics/`: Δν(νmax), b₁(νmax) → `stars/solar_like.py`; solar references,
  `A`, `B0` → `population_inference/scaling_relations.py` (D2). *Done when:* `physics/` is gone
  and no module in `stars/` imports `population_inference/`.
- [x] M2b.2 `star_inference/` from `spectral/`, `likelihoods/` and `inference/` (D3). *Done when:*
  the three subpackages are gone.
- [x] M2b.3 `observations/`: `source`, `lightcurve`, `lightcurve_set`, `epochs`,
  `photometric_systems`, `unit_conversions` (D4). *Done when:* nothing in `observations/` imports
  `stars/` or anything after it.
- [x] M2b.4 `simulation/`: the scanning laws, gaps and `GaiaDR4Sampler`, `photometric_noise`,
  `star_populations`, `light_curves` (D4). *Done when:* `sampling/`, `photometry/` and
  `stars/populations.py` are gone and the layering test checks the full D6 order.
- [x] M2b.5 `studies/study_support.py` from `paths.py` and `plotting.py`; matplotlib to a
  `studies` extra; README, CLAUDE.md, the notes' code tables and this file's renames updated (D5).
  *Done when:* a test checks that importing every package module loads no matplotlib; tag `m2b`.

### M3 Data contract (done; tag `m3`; M3.7 open)
Design document: [design/M3_data_contract.md](design/M3_data_contract.md). Decisions D1–D8
accepted 2026-11-08.

**Every M3 task** adds tests for what it builds, keeps the new modules D9-documented and inside
the layering rules (`observations/` imports only the foundations), and keeps the regression tests
green.

- [x] M3.0 Open the design document, re-plan M3, and accept the decisions. *Done when:* the decisions are
  accepted (or amended) and summarised in the Decisions log.
- [x] M3.1 `observations/file_schema.py`: schema v1 as data for the light-curve (exchange and
  clean layouts), truth and estimates files (D3, D5, D6), standard library only (D7). *Done
  when:* a test renders the schema tables, every required column of D3/D5 is present, and the
  band codes, units and time origin match `Band`, `Unit` and `conventions`.
- [x] M3.2 `observations/cleaning.py`: the clean-up of D8 on plain arrays (numpy only): drop rows
  with one reason each, group by star and sort by time, assign `transit_id`, drop empty stars,
  report. *Done when:* each rule drops exactly its rows, a shuffled table cleans to the same
  result as a sorted one, and every kept row maps back to its raw row.
- [x] M3.3 `observations/file_validation.py` and the CLI `gaia-seismo validate FILE`: every
  structural rule of D3–D6 and D8, each failure one clear line (what, where, how to fix); counts
  of rows the clean-up will drop as warnings. *Done when:* a gallery of broken files (one defect
  each) produces exactly the expected messages, and valid files pass.
- [x] M3.4 `observations/hdf5_files.py`: read an exchange or clean file (validate → clean →
  time to TCB 2010.0 → `LightCurveSet`, `Source`s, report; a slice of stars from a clean file);
  write a clean file; read and write truth and estimates tables (µHz on disk). *Done when:* round
  trips preserve every `(source_id, transit_id, band)`, value, unit and `f_ref`; an interleaved
  exchange file reads the same as a sorted one; TDB and `time_reference_jd = 0` files read to the
  same TCB times (checked against astropy).
- [x] M3.5 Hand-off kit: `docs/data_format.md` (prose by hand, tables generated from the schema,
  D7), a standalone writer `examples/write_lightcurve_file.py` (numpy + h5py only), standalone
  copies of the schema, clean-up and validator, and an example light-curve + truth pair from our
  simulator (about 20 stars, G/BP/RP, a few outliers and a few bad rows). *Done when:* the example
  files and the standalone writer's output validate with the standalone validator, and the docs
  test passes.
- [ ] M3.7 (after T1, 2026-11-17) Send the hand-off kit to the colleague and agree on round-1 scope (Q2, Q3): number of
  stars, waveform classes, outlier types, magnitude range, bands, what is scored. *You send it;*
  done when the scope is recorded in the design document.

Moved to M5 (decided 2026-11-08): the DR3 epoch-photometry fixture (was M3.6), run when the
pipeline is validated module by module and end to end. M3.7 (hand-off) stays open and blocks nothing.

Moved to M8 (design M3 D2): tier 2 files, the VDS master over shards, `lineage(source_id)`,
`load_full(source_id)`, and M1's open questions Q5–Q7.

### M4 Generative simulator (done; tag `m4`)
Design document: [design/M4_generative_simulator.md](design/M4_generative_simulator.md). Decisions
D1–D8 accepted 2026-11-08; Q6 (amplitude relation) answered in M4.4.

**Every M4 task** adds tests, keeps modules D9-documented and inside the layering rules
(`simulation/` imports only `observations/`, `stars/` and the foundations), takes randomness as an
explicit `rng`, and keeps the regression tests green.

- [x] M4.0 Review the design document and accept D1–D8. *Done when:* accepted and logged.
- [x] M4.1 `simulation/waveforms.py`: the `Signal` protocol (`draw(t, band, rng)`, `truth()`) and the
  classes `solar_like`, `sho`, `sinusoid`, `long_period`, `constant`, with per-band amplitude
  ratios. *Done when:* every class draws at any epochs; GP classes match their kernel's variance
  and covariance, deterministic ones their formula; rows of one transit scale by the band ratios.
- [x] M4.2 `simulation/systematics.py` (S1 FoV offsets, S2 scan-angle harmonics per FoV for blends,
  S3 shared drift d_b(t), S4 error scaling) and `simulation/star_data.py` (the star half: θ_n,
  epochs, φ_sys → rows of all bands). *Done when:* S2's periodogram peaks at the scanning-law
  frequencies predicted from ψ(t), with no frequency put in by hand.
- [x] M4.3 `simulation/outliers.py`: row outliers (spikes, scaled fluxes, wrong-FoV values, clusters
  at one epoch), heavy-tailed noise; every outlier row recorded.
- [x] M4.4 Population half in `population_inference/`: `sample(ψ, n, rng)` for (M, L, Teff) →
  (νmax, Δν), class z ~ Cat(π), amplitudes (Q6), Gaia outliers. *Done when:* samples agree with
  the existing log-density.
- [x] M4.5 `validation/self_challenge.py`: the joint draw and a self-challenge set (exchange + truth)
  that validates, cleans and reads through M3 like the colleague's files.
- [x] M4.6 `studies/07_misspecification.py` and its document `notes/archive/misspecification.tex` (was a notes section): the misspecification matrix with
  the current inference, alias maps by νmax and sky position, and the Q diagnostic (D6).

### M5 Single-star pipeline
Design document: [design/M5_single_star_pipeline.md](design/M5_single_star_pipeline.md). Decisions
D1–D9 accepted 2026-11-09; Q4 answered after study 10: blend columns on every star.
The population side is M5b.

*After T1 (2026-11-17):* the open items below (M5.5, M5d.0, M5d.5–6, M5b.0, M5c, M5.6) are off T1's path. E3
(M10.2) is the classical reference; M5c's importance sampling is superseded by the head with the exact likelihood (A22);
M5b.0's population fit becomes E6 (T1.8). They stay here as written, for after T1.

**Every M5 task** updates the living note `notes/archive/likelihood.tex` in the same commit as the code: the
mathematical structure of what changed (model, derivation, what the code computes) and the physical
motivation of each choice, with pointers to the module and its tests.

- [x] M5.0 Review and accept D1–D9; answer Q1–Q6 (Q4 open until M5.3, Q5 moved to M5b).
- [x] M5.1 Spike: Woodbury marginal likelihood on celerite and the exact multiband reduction (checked
  against dense matrices); cost of screen and refine (budget ≤ 2 s per star); `notes/archive/likelihood.tex`
  opened.
- [x] M5.2 Noise: error scale, per-star jitter (constant prior; code accepts a map j(Ω, G)), mixture
  outlier EM (DP1, DP2); sky-dependent jitter in the simulator for later tests. Study 09: every
  error-scale and outlier dose back to the baseline at Λ > 3.
- [x] M5.3 Nuisance: FoV offsets, scan-angle harmonics per FoV and band with an IPD-based prior,
  instrument-level drift as an input (DP3, DP6). Blend columns on every star (Q4). Study 10: blend
  doses back to baseline. Study 11: a per-star drift basis removes only small drifts, so the drift is
  an instrument term, learned once from all stars (M5b) and subtracted as an input.
- [x] M5.4 Signal models and per-class evidences (DP4, DP7 per star, DP9, DP13; closes M2 D1), on the
  space of models of D10 (`notes/archive/evidence.tex`). Split, in this order (agreed 2026-11-10):
  - [x] M5.4a Decide the one-mode prior: Jeffreys on (ν, Γ) (closed-form Gaussian Fisher matrix, per
    star, reference amplitude), physical amplitude prior; solar-like priors stay physical (evidence
    note, M5 D10). *Revised 2026-11-10:* the default is the simulator's one-mode generator, the same for
    every star; Jeffreys is an option for sensitivity runs (see the Decisions log).
  - [x] M5.4b Simulator classes: constant, one mode drawn in (ν, Γ, σ) (`ModeSignal`, a broad
    `ModePopulation` generator), solar-like; sinusoids and long-period variables kept only as
    misspecification sets (`MISSPECIFIED_CLASS_WEIGHTS`, study 07's "classes" and "all" sets); truth
    reports every main mode's frequency, linewidth and Q.
  - [x] M5.4c Signal models: `signal_models.py` (`mode_kernel` exact on both edges, `Constant`,
    `OneMode`, `SolarLike` parametrised by the central mode's linewidth, `solver_factory` for
    `fit_noise`); each class's kernel equals the simulator's; likelihood note "Signal models".
  - [x] M5.4d Backend: the likelihood in JAX on tinygp (one code path for CPU and GPU; `jit`, `vmap`,
    `grad`), full grids on GPU, the screen/refine of D4 retired (M5 D11); no CPU benchmark.
  - [x] M5.4e Evidences in JAX: `class_priors.py` (priors as inputs, the cells), `evidence_priors.py`
    (priors from the population and Gaia L, Teff; D6), `class_evidence.py` (Laplace in σ per cell, the
    one-mode Jeffreys prior per star), `LikelihoodGrid` storing the likelihood per cell (D7, closes M2
    D1); self-challenge `mode_prior="jeffreys"` for calibration sets.
  - [x] M5.4f DP13 check: dense brute-force grids, and nested sampling (dynesty) on a subset, on the
    scheme kept in M5.4d. *Closed 2026-11-11 with its first result:* nested sampling on a strong coherent
    star found the νmax prior's outlier tail missing from the solar-like grid (20 nats; now covered,
    study 13 figure e02); the review of grid errors that followed led to D12 (importance sampling), and the
    remaining comparisons move to M5c.5, against the new scheme.
- [ ] M5.5 Pipeline, end to end on the grid evidences (moved ahead of M5c, 2026-11-11): `LightCurveSet` →
  per-star class evidences → estimates file + likelihood file. Split:
  - [x] M5.5a Per-star runner: one star's three class grids (`class_evidence.evidences`) from its light
    curves, Gaia L and Teff; batched over a set, in worker processes (GPU later).
  - [x] M5.5b Outputs: the estimates file (schema v1, extended per D8: class probabilities at the default
    class weights, νmax and Δν summaries from the solar-like grid, ν and Γ from the one-mode grid) and a
    likelihood file (per star and class, the `LikelihoodGrid`: values, log mass, log likelihood) that the
    population fit reads; reader and writer with round-trip tests.
  - [x] M5.5c Runs: a self-challenge set (study 17: 40 stars, 32/40 classes right, νmax 0.004 dex, ~400 core-s per star); seconds per star. *The DR3 epoch fixture moved to M8.0 (2026-11-11): it needs the epoch-photometry reader and the stars' L and Teff, the same work as the DR4 reader.*
- [ ] M5d Compute: the layer that runs on the cluster (design doc [design/M5d_compute.md](design/M5d_compute.md),
  proposed 2026-11-11; before any heavy end-to-end run: a 40-star run took 22 min here, 1000 stars would take 6+ h):
  run specs and shards with one shard function for local and Slurm runners; a batched per-star step for GPUs;
  profiling, a cost model, trade-offs. Tasks in the design doc:
  - [ ] M5d.0 Design reviewed; Q1–Q5 answered (Slurm arrays, H200s, one GPU and short jobs while developing:
    answered 2026-11-11; still open: account, storage, environment, autoslurm installation, inputs, GPU-hour cap).
    Experiments E0–E5 in the design doc; capacity in `design/cluster_resources.md`.
  - [x] M5d.1 The work layer: tasks (no autoslurm), `gaia-seismo-task`, runs as data, provenance.
  - [x] M5d.2 (built and tested locally 2026-11-12; E0 and E1 passed on rusty 2026-11-13) The jobs layer on autoslurm's API only (no ssh/rsync of its own, offline plan with a resource view; jobs run the installed checkout at a checked commit; revised 2026-11-12): `gaia-seismo-jobs plan / submit /
    status / resubmit / fetch / figures`, run records.
  - [x] M5d.3 (built and tested on CPU 2026-11-12; on an A100 in E0, 2026-11-13) The batched per-star step (StarData as a padded pytree, vmap over cells and stars).
  - [x] M5d.4 (done 2026-11-14: study 18, lab notebook A17) Profiling study, CPU and GPU (lab notebook): on A100s first (test and development jobs), then on H200s before any production run (2026-11-12, your call).
  - [ ] M5d.5 The cost model and `gaia-seismo-cost`; heavy studies state their cost first.
  - [ ] M5d.6 Trade-off study: accuracy against cost, choosing M5b.0's configuration (lab notebook).
- [ ] M5b.0 Minimal population fit, end to end (pulled ahead of the rest of M5b, 2026-11-11): EM over the
  likelihood file for the class fractions π and one or two population parameters (the νmax scaling offset
  and scatter), on a self-challenge set with known truth; recovered vs true, in units of the statistical
  error. This is the end-to-end test that ranks the evidence compressions (grid, points, summaries, with
  and without the second pass; `notes/archive/compression.tex`).
- [ ] M5c Evidences by importance sampling (D12, DP16; accepted 2026-11-11; after M5.5 and M5b.0, as a
  drop-in replacement judged by M5b.0): scan, optimise, sample; computed once per star and reused by every
  later analysis.
  - [ ] M5c.1 Scan and peak list: the class's likelihood on a coarse alias-complete grid (frequency step
    ≤ 1/2T); candidate peaks (local maxima within 25 nats of the best, the one-mode edges separately).
    Done when, on the targeted stars of study 13, every local maximum of a fine grid within 25 nats is in
    the list.
  - [ ] M5c.2 Optimise each peak: log posterior in unconstrained coordinates, `jax.grad` and
    `jax.hessian`, edges as lower-dimensional problems. Done when the optimised peaks match fine-grid
    maxima and the Hessians match finite differences.
  - [ ] M5c.3 Proposal and sampler: Student-t mixture (one component per peak, edges separate) plus a
    defensive prior component; batches until N_eff ≥ 1000 or the cap; σ sampled; optional adaptation with
    balance-heuristic weights. Store θ_i, log L_i, log q_i (the `LikelihoodGrid` container generalised to
    weighted points). Done when, on toy likelihoods with known Z (Gaussian, multimodal, on an edge), the
    estimates are unbiased within their stated errors.
  - [ ] M5c.4 Storage and reweighting (study 15, `notes/archive/compression.tex`): per star and class, log Z₀ with
    its Monte Carlo error, 1000 posterior points (θ, log L, log q), a Gaussian per peak and the νmax marginal from the scan; Z(Λ) from the
    points with the first-order log correction, the Gaussian summary as a control variate; the reweighted
    N_eff; a hook to redraw each star's points under the fitted population (second pass). Done when
    reweighting to a shifted prior matches a fresh run within errors.
  - [ ] M5c.5 Validation and budget (DP13): importance-sampled evidences against nested sampling on the
    targeted stars and a signal-to-noise sweep (study 13 extended), N_eff as an alarm, class
    probabilities on a self-challenge set; measured evaluations and seconds per star (CPU here, GPU on the
    cluster), and the storage per star. Population bias of the stored compression on the real likelihood,
    in the cases study 15's toy does not cover: several dimensions, non-Gaussian peaks (the one-mode edges),
    aliases far apart, and class fractions; bias/σ extrapolated to 10⁸ stars.
  - [ ] M5c.6 Default switch: `evidences()` uses the scheme; the grid stays as the scan; notes
    (`evidence.tex`, `likelihood.tex`) and README updated.
- [ ] M5.6 Validation study: study 07 re-run with the M5 pipeline, class-probability calibration,
  prior sensitivity; "Remedies tested" in the misspecification note. **Reporting (your request):**
  the standard set in place since 2026-11-09 (`studies/study_support.py`: `oscillation_report`,
  `report_table`, `report_figure`; used by studies 07, 09–11 and both notes) is kept and extended:
  - *the four numbers per set*, with counts and denominators ("3/63 (5%)"): **false alarms**
    (non-oscillating stars claimed to oscillate ÷ non-oscillating), **missed** (oscillating not
    claimed ÷ oscillating), **νmax right** (|ν̂−ν| < max(1.5Δν, 2/T) ÷ oscillating), **νmax bias**
    (median log10(ν̂max/νmax) over oscillating stars, with the 16–84% range); one 2 × 2 figure per
    experiment ("Does it invent oscillations? / miss real ones? / Is νmax right? / biased?");
  - *estimates against truth*: ν̂max vs νmax (log–log scatter with the 1:1 line) per set, the bias
    also against νmax, sky position and G; the same for Δν;
  - *interval coverage*: the fraction of stars whose 68 % (and 95 %) interval contains the truth, by
    set, so over- or under-confidence shows as a single number per set;
  - *classification*: a confusion matrix (true class × assigned class) with counts, and reliability
    diagrams (stated class probability vs observed frequency); once classes have probabilities,
    "claimed to oscillate" is the assigned class instead of a threshold;
  - each figure captioned with the one sentence it supports.

### Decision points carried into M5 and later
From `notes/archive/misspecification.tex` ("Remedies proposed for M5" and "The prior volume, and where it can
still bias us"). **Decided** points are in the Decisions log; **open** ones are settled in the M5
design document. Every remedy counts only if its rows of study 07 return to the baseline.

**Likelihood remedies**

| # | problem (study 07) | solution | status | check |
|---|---|---|---|---|
| DP1 | Underestimated errors: 10 % too small → 19 % false detections | σ² → s_b²σ² + j_b(Ω,G)²; s_b, j_b population-level; free signal amplitude (no plug-in excess variance) | decided (form); open: calibration route | quiet-star calibration on DR3 gives s_b to a few %; study 07 error-scale doses back to 5 % |
| DP2 | Row outliers: 0.5 % → 34 % false detections | mixture likelihood, outlier rate ε population-level, EM with the GP; Student-t fallback | decided | outlier doses back to baseline; per-row γ_j calibrated |
| DP3 | Blends: 2 % companion → 55 % false, at the scan-law frequencies | per-star harmonics K = 3 per FoV and band, marginalised (Woodbury), on every star; broad default prior widened by the DR3 IPD diagnostics; scale and slope population-level | decided (study 10) | blend doses back to baseline |
| DP4 | Q fixed or maximised biases νmax / overfits | marginalise Q on a log grid; prior p(Q | νmax, Teff) a population node | decided | study 07 Q diagnostic; no νmax bias vs Q |
| DP5 | Colour unused | rank-1 multiband GP (G, BP, RP share transit times), band ratios r_b(Teff) | decided | instrumental vs stellar separation in study 07 |
| DP6 | Shared drift fakes low-νmax detections | an instrument-level term: one curve d_b(t) learned from all stars (M5b), an input subtracted in every star's likelihood; no per-star drift columns (a per-star basis is kept only as a diagnostic) | decided (study 11 and your review) | drift doses back to baseline |

**Class mixture and the prior volume**

| # | where bias can survive | guard | status | check |
|---|---|---|---|---|
| DP7 | Detection threshold lets false detections into the prior | per-star evidences Z_nk for constant, one mode (ν, Γ, σ) and solar-like (D10, `notes/archive/evidence.tex`); mixture of populations Π_n Σ_k π_k Z_nk fitted by EM; no threshold | decided (direction) | γ_nk calibrated on self-challenge sets |
| DP8 | Population family too narrow (e.g. one log-normal for LPV sequences) | flexible families (mixtures, splines) per class | open | posterior predictive checks of each class's parameters |
| DP9 | Hand-set nuisance priors act as arbitrary Occam factors | **every class carries the same nuisance model** (jitter, blend terms, drift); fixed priors (Q range, Λ, band ratios, grid limits) listed and varied | decided (shared nuisance); open: list of fixed priors | sensitivity runs: π, γ shift when each fixed prior changes |
| DP10 | Rare classes stuck at rich-get-richer EM fixed points | several starts incl. high-entropy π; Dirichlet prior keeping every class alive | open (Dirichlet concentration) | fitted π stable across starts |
| DP11 | Error scale enters every evidence (constant class collapses) | fit s_b jointly, before class weights are interpreted | decided (follows DP1) | constant-class γ calibrated under error-scale doses |
| DP12 | Classes the data cannot separate (low νmax: solar-like vs red noise vs drift) | report γ as prior-dominated where the likelihoods agree (a flag in the estimates file) | open (flag definition) | flagged fraction vs νmax |
| DP13 | Approximate evidences of unequal quality (grid limits, Q grid, compression, EM bounds) | brute-force evidences (nested sampling) on a subset; grids extended to cover each class's prior support | open | approximate vs brute-force evidences agree per class |
| DP14 | Hyperpriors on Ψ_k matter for small classes | weakly informative hyperpriors, reported; small classes flagged | open | sensitivity of small-class π to hyperpriors |
| DP15 | Instrument noise terms (error scale s_b, jitter map j(Ω, G)) will be miscalibrated in real data; is a per-star excess noise also needed? | the jitter is an instrument term; a per-star excess x is provisional, off by default; a **miscalibration study**: data with a known s_b and sky jitter map, analysed with the instrument terms right, too small, too large or with the wrong map, with and without the per-star excess | open (study planned, M5b) | false detections, recovery and absorbed signal vs the size of the miscalibration; whether the excess repairs it or hurts |
| DP16 | Grid quadrature of the evidences: boxes that miss the integrand (coverage) or sample a peak narrower than a box (resolution); errors grow with signal-to-noise and favour the classes with broad peaks; they bias the hyperparameters through reweighting even where class fractions are safe (`notes/archive/evidence.tex`, Sec. "Where the bias comes from") | importance sampling per star and class: a proposal built from a coarse alias-complete scan, heavy-tailed and defensive; store θ_i, log L_i, log q_i so any prior reweights (Monte Carlo EM, proposals refreshed where the reweighted N_eff drops); later a normalising-flow proposal q_φ(θ | y) trained on the simulator, with the importance weights keeping the answer exact | decided (2026-11-11, D12; M5c) | IS evidences agree with nested sampling at every signal-to-noise; N_eff flags the failures; class fractions and Λ recovered on self-challenge sets |
| DP17 | Outliers: the two-component mixture per row, or a Student-t noise whose variance is an inverse gamma with ν fitted over the population (lab notebook A19) | keep both options; the leave-one-out EM carries over (the E-step weight changes); ν an instrument node | open (2026-11-11, your review) | same self-challenge doses (spikes, foreign fluxes, scaled values, t noise) with both: false alarms, misses, νmax bias, fitted ν or ε against the truth |
| DP18 | Classes confused in the signal model: one mode vs constant at low amplitude (study 17: 7 of 19), solar-like vs one mode at low Q, lowest νmax vs the coherent strip (lab notebook A19) | rethink where the classes are cut: nested classes and amplitude posteriors, population-set class weights, classes as regions of one parameter space | proposed answer (2026-11-14): one continuous model of the light curve, classes as regions of its parameters with movable boundaries (lab notebook A18) | confusion matrices and population fractions inside and outside the model, against signal-to-noise, before and after the population fit |

### Later milestones (broken into tasks when we reach them)
- **HPC for studies (pulled ahead of M8; after you configure autoslurm):** run the studies on a Slurm cluster through `autoslurm` (`~/Projects/autoslurm`). Its refactor happens separately; the gaps this project needs closed are in `autoslurm/REFACTORING_DOCS/requirements-gaia-asteroseismology.md` (G1–G6). This project builds against the interface below and assumes it works:
  - *Map:* an installed entry point `gaia-seismo-shard --study S --set NAME --shard ${SLURM_ARRAY_TASK_ID} --n_shards N --output_dir REL` scheduled as an array job (`--array 0-{N-1}`, `output_dir` a declared path argument resolved under `results_root`). A shard regenerates its self-challenge set from the set's seed (under a second), analyses stars `shard::n_shards`, and writes `REL/partial/<set>_<shard>.pkl` (plain types) with the git hash and a dirty flag.
  - *Reduce:* `gaia-seismo-merge --study S --output_dir REL`, scheduled with a dependency on the map arrays; writes `REL/merged/<study>.pkl`, the same cache the study script reads today, so figures come from the existing `figures()` code.
  - *Environment:* per-job variables `OMP_NUM_THREADS=1` and `GAIA_SEISMO_PROCS=$SLURM_CPUS_PER_TASK`; `validation.monte_carlo.worker_count` reads `SLURM_CPUS_PER_TASK` when set.
  - *Provenance:* the bundle and every result record the package commit.
  - *Operations:* per-task status of arrays; resubmit failed shards only; pull `REL/merged/` and figures back with a filtered sync.
  - *Here:* a study is HPC-ready when its per-star work is a function of (set, star index) and its summaries read only the merged cache; studies 07 and 09 already have that shape (`run_set` / `analyse`, then `figures()` from a cache).
- **M5b Population mixture (M5 design D1; after T1, its T1 part is E6):** the miscalibration study of the instrument noise terms and the per-star excess (DP15); a study of the fixed points of the EM over class weights under different modelling choices (initial π, Dirichlet prior, catch-all class or not, family flexibility), then: class weights π and per-class populations Ψ_k learned by EM over per-star evidences (DP7); the catch-all class decision (M5 Q5); flexible families (DP8); several starts and a Dirichlet prior (DP10); error scale and jitter as population nodes, drift node d_b(t) (DP1, DP6); hyperprior sensitivity (DP14). Before M7.
- **M6 Documentation (now, design doc [design/M6_documentation.md](design/M6_documentation.md), accepted 2026-11-11; M6.0–M6.1 done):** the notes become two linear books: **Track A, the lab notebook** (`notes/lab_notebook/`) (one chapter per study, in order: why at the time, what we did, results, discussion, consequences; design decisions live here, with an appendix of every decision) and **Track B, the model and the code** (`notes/model/`) (hierarchical, following the code: overview, data, signals, noise and systematics, likelihood, evidence, population, pipeline and cost; explanation only, each chapter ending with its code and a review of it). Content moves first, edits second; nothing is lost; the old notes are in `notes/archive/` (kept, buildable; moved 2026-11-11, before their content had all moved, so the books read from there). Tasks M6.0–M6.5 in the design doc. The MkDocs API site comes after.
- **M7 Blind challenge round 1 (after T1):** ingest, run, score with `validation/blind_challenge.py`, write up.
- **Amplitude relation from luminous giants (after T1; with the systematics fit below):** calibrate the starting guess of the amplitude relation on OGLE small-amplitude red giants and semiregulars (amplitude–luminosity–period), and compare with the Kepler extrapolation (M4 design Q6); the relation stays learned in the hierarchical model.
- **Instrument systematics from real data (after T1; for T1 the drift is learned from DR4 itself, A27, T1.8):** fit the scan-angle signal (harmonics in ψ per FoV, M4 design S2) and the shared calibration drift (S3) to DR3 epoch photometry of known blends and calibrators (Holl et al. 2023 statistics to select them); prepare the same fit for DR4 epoch photometry as soon as it is released; learn the shared drift as a population-level node φ_sys (M4 design Q4), so the simulator's systematics are data-driven before the DR4 science runs.
- **M8.0 Minimal DR4 reader, before DR4 (December 2026):** DR4 epoch photometry onto schema v1 (bands, flags, flux or magnitude), enough to run the pipeline on day one; the rest of M8 follows. First on DR3 epoch photometry (the same archive format): the fixture of `tests/data/fetch_dr3_epoch_sample.py` (was M3.6, then M5.5c), with each star's L and Teff from the DR3 astrophysical parameters, run through the pipeline.
- **M8 DR4 readiness:** DR4 epoch-photometry reader (mag/flux, flags, bands) onto schema v1; tier 2 files, VDS master over shards, `lineage` / `load_full` (from M3, design M3 D2); throughput at 10⁸ stars. Tier 2 doubles as the fast-read tier for training (M10): sorted by length, uncompressed or a fast codec (lzf/blosc, not gzip), chunks aligned with batches so a batch is one contiguous read; benchmark read + pad + host→GPU transfer.
- **M9 JAX backend:** JAX versions of the likelihood modules (`celerite2.jax` or `tinygp`), batched with `vmap` over padded light curves; gradient-based sampling (NumPyro / BlackJAX) of per-star and hierarchical posteriors.
- **M10 Simulation-based inference** (the design: lab notebook, Chapter A18 "Amortized inference: the design", proposed 2026-11-14; pointer and log in [design/M10_simulation_based_inference.md](design/M10_simulation_based_inference.md); amortization is required for the full catalogue, your call): vectorised simulator, samplable priors, light-curve embeddings, neural posterior estimation; SBI posteriors compared with grid and GP posteriors on the blind-challenge data. Training loader: `Batch` → plain dict of float32/int32/bool arrays (time referenced per batch in float64 before the cast; `psi` added to `Batch`), handed to `jax.device_put` or `torch.from_numpy(...).to(device)`, so the package never imports torch or JAX; shuffle within length buckets, then the batch order; whole set in host RAM up to ~10⁶ stars, streamed from tier 2 beyond; one HDF5 handle per worker; prefetch thread. Packed (unpadded) loader from `start`/`count` for varlen attention / segment ids.
  The first paper's plan (lab notebook A18, "The first paper: the plan"; decided 2026-11-14; reordered 2026-11-17 as the
  linear path to T1, the science goal above, lab notebook Appendix Q): the pipeline ready to run on DR4 on December 2, 2026;
  the measurement itself (steps T1.6–T1.8 on the real data, T1.11) after. One step at a time, in order.

  **Foundations** (built or running; their open parts are steps below or after T1):
  - [ ] M10.1 **The simulator** (the gate; lab notebook A18, "The prior" and "Selection"), in three parts:
    - [x] M10.1a (done 2026-11-14) **The nested-template sampler** in `simulation/`: θ = (A, ν_c, Γ, s, c) given the star, s continuous in
      [0, 1], A reaching far below the noise, Δν tied to νmax (c ≈ 1); its s = 0 and s = 1 slices equal today's one-mode
      and solar-like kernels (test).
    - [ ] M10.1b (deferred 2026-11-14, your call: the hyperprior needs more thought, with your collaborator; the parts that do not depend on it go first) **The population-synthesis prior** π_train (the critical path, most of the physics judgement): a Galaxy
      model (positions, distances, extinction, magnitudes), stellar evolution through the TP-AGB phase (L, T_eff, phase),
      the map to the template (scaling relations; TP-AGB periods and modes); broad enough to contain reality. A simplified
      version (empirical relations over a smooth Galaxy) may serve the first paper. Decide whether TP-AGB-like light curves
      (large amplitude, several periods, semiregular) enter it.
    - [ ] M10.1c **The selection**: Gaia's processing of each transit (outlier rejection, saturation) and our cuts on
      quantities robust to variability (no scatter-based quality flags), including noisy L and T_eff; the check that the
      probability of selection is flat against amplitude, s and period; confirm DR4's publication policy for epoch
      photometry.
  - [ ] M10.2 (E3 done 2026-11-14: `studies/e3_mixture_10k.py`, run `e3-mixture-10k`, report and lab notebook A20; against the periodogram, study 21; next: the validation and debiasing sets) **The exact reference**, in parallel: the classical pipeline on 10⁴–10⁵ held-out self-challenge stars on
    the cluster (a run through `gaia-seismo-jobs`; ~23–230 A100-hours); the validation set and later the debiasing
    subsample.
  - [ ] M10.3 (v0 prepared 2026-11-14: `studies/m10_heldout_v0.py`, tasks `epoch-library` and `training-set`; the stream and the loader in `amortized/`) **Training simulations**: drawn in the loop by CPU workers while the network trains (not stored), from an epoch library; stored, versioned held-out sets from two contiguous sky lunes (validation, test).
  - [ ] M10.4 (encoder and score head built 2026-11-14: `amortized/encoder.py`, `amortized/parameters.py`, `amortized/sde.py`, `amortized/score.py`, `amortized/posterior.py`; study 20 run 2026-11-15, lab notebook A21: the straight path with log-SNR steps proposed; next: the training loop) **The training pipeline** (about a week): the star encoder (start time as context, relative epoch times
    by random Fourier features, padded and masked, bucketed by length) and the score head (energy-based diffusion) conditioned on Λ;
    first on the one-mode slice, then the nested template.
    The training infrastructure, ported from `score_models` (its `dev` branch, PyTorch) to JAX, one sub-task at a time
    (design M10, 2026-11-16):
    - [x] M10.4a (done 2026-11-16) **Checkpoints** (`amortized/checkpoints.py`), `score_models`' layout: `hyperparameters.json` (the whole
      `HeadConfig`, the SDE included), `script_params.json`, `checkpoint_step{step:07d}_{n:03d}.eqx`,
      `optimizer_{n:03d}.eqx`, `loss.txt`; `load_model(path, checkpoint=None)` rebuilds through `build_head`; every weight checkpoint kept by
      default (`keep` prunes), the latest optimizer state only; `export_model` writes one chosen model as a portable
      single file (JSON header + weights), `load_portable` reads it.
    - [x] M10.4b (done 2026-11-16) **The trainer**: one loop for the benchmarks and the stream; warm-up then cosine or inverse square root,
      clipping, the moving average with warm-up or Karras's power law (the 0.9999 average without warm-up keeps 37% of
      the starting network at 10⁴ steps), checkpoints every N steps or minutes, resuming, a time budget that saves
      before the Slurm limit. Our own Adam unless optax becomes worth its dependency.
    - [x] M10.4c (done 2026-11-16) **Solvers** by name: Euler, Heun, RK4 for the probability-flow ODE, Euler–Maruyama for the reverse
      SDE; the λ grid and the stiffness grid as step choices; the density alongside.
    - [x] M10.4d (done 2026-11-16; scope revised: no log-normal draw, no learned uncertainty weighting) **EDM's
      preconditioning and loss**, and the default training configuration (model book Table B9): c_out = σ_d made exact
      in both heads, EDM's loss weighting w = 1 + σ̃²/σ_d², λ drawn uniformly by default, Adam 10⁻³ constant after 10⁴
      warm-up steps, clip 1 with the gradient norm logged, power-law average σ_rel = 0.05, 2 × 10⁵ steps; only the
      second-order weight is tuned.
    - [x] M10.4e (done 2026-11-16) **Post-hoc EMA** (Karras et al. 2024), with care: two power-law averages saved at every checkpoint,
      snapshot weights by least squares with a condition check, accumulation in float64 reading each snapshot once, no
      pruning; tested to reproduce a tracked average and a third one tracked directly before any use.
    - [x] M10.4f (built 2026-11-16; the smoke run e4-loader-smoke to submit) **The stream into the trainer** (lab notebook A26; model book Appendix BA): padding to powers of two, checkpoints of the
      whole posterior model, a `train-posterior` task (the loader into `fit`, a time budget under the Slurm limit, a
      validation loss at each checkpoint), a laptop test, a smoke run sizing CPUs per GPU.
    - [x] M10.4g (dropped 2026-11-16, A26 decision): the training library stays as the sky gives it; the stars the
      network serves poorly go to the exact likelihood by the per-star pilot (A22), not by flattening.
  - [x] M10.4i (done 2026-11-16; held-out run `m10-heldout-v1` to submit) **The instrument at the input** (A27, before E4): the stream subtracts its drawn drift and adds a
    residual drift (rms σ_res, an option), removes rows inside the drawn bad epochs, keeps the default preset's blends,
    outliers and unusable rows; t₀ removed from the encoder's context; each held-out shard saves its draw's instrument
    (drift curves, residual, bad epochs, outlier rate and width); each star's band ratios drawn from the law in T_eff
    with a 15 % scatter (`stars.band_ratios`, A27) instead of the constant, and stored with θ; the head's parameter
    space gains (ln r_BP, ln r_RP); a new held-out run `m10-heldout-v1` (one-mode validation and test sets).
  - [x] **Study 29, the training prior's edges** (lab notebook A28, built 2026-11-16, run `prior-shape-v0` 2026-11-17; the box fails for narrow posteriors at its walls, both shoulders hold; decided: p = 4, Q's coordinate log₁₀(Q − ½)):
    a box against super-Gaussian shoulders exp(−|φ|^p), p = 8 and 4, on a family whose bounded coordinate is a Gaussian
    likelihood times the prior (`amortized.prior_shapes`, exact targets); 6 A100 tasks ≤ 1 h; density error,
    efficiency, k̂ (RK4 128) and the box's mass past its walls. Decides the training prior's shape before E4.

  **The path to T1** (linear):

  **Two tracks (decided 2026-11-20).** The **main track is an MVP without the network**: per-star posteriors from the
  exact likelihood on a grid (the evidence pipeline: more costly, exact, and already built), then NUTS at the population
  level (A35). The forecast costs the grid on T1's selection (~10⁶ stars) at ~5 100 A100-hours, about 5 days on 40 GPUs,
  or ~1.5 × 10⁵ core-hours on the CPU nodes: within reach after December 2 with GPUs and CPUs together. Main track, in
  order: T1.3 (the exact likelihood finished) → **T1.12 the grid pipeline at DR4's scale**, with **T1.6's Fisher
  study and T1.13 (the LSP nuisance) beside it (revised 2026-11-23: both decide the pipeline's structure)** → T1.7 →
  T1.8 (NUTS on the grids' likelihoods) → T1.9 (the reader) → T1.10–11 (E7 and DR4, with the grid). The forecast
  below predates study 45's profiling run (2026-11-23: about 1 A100-hour a star as built), which study 47 and the
  stopping rule are to bring down. The **network is the parallel
  track** (**revised 2026-11-26: critical**, T1.19–T1.21; the grid's measured cost puts T1's list out of its reach) (T1.2, T1.3b–f, T1.4 E4, T1.5 E5, study 40): built alongside, and swapped in once E4 and E5 pass, its samples
  replacing a star's grid posterior with nothing above the per-star term changing.
  - [ ] **T1.12 The grid pipeline at DR4's scale** (main track; **G band only for the first run, decided 2026-11-20** (`star_data(..., bands=("G",))`; the three-band run separate, later, possibly a second paper; A36); **designed 2026-11-20, lab notebook A36, proposed**: Δν broad, cells storing the likelihood's integral, an adaptive grid seeded by the periodogram (coarse 0.02 dex, refined where log L changes > ½ nat, a quadtree where Δν is resolved), 1-D / coarse 2-D / fine 2-D per star by a flatness test, ~10³ evaluations a star; acceptance checks V1–V5 for E7; **the nested template's shape s a nuisance in each cell, its nodes stored apart, not two classes: decided 2026-11-21**, A36; **after the first run on eight stars (A40: the outlier EM at the prior's amplitude, Gauss–Legendre missing s = 0, three Q nodes, over-refinement), option 1 decided 2026-11-22, fix the grid**: 7 Gauss–Lobatto nodes in s, the outlier EM re-run at Â, 9 nodes in log Q (done 2026-11-22, A40 "Option 1: the fixes"; a cell about 7× dearer); the refinement's reach and tolerance by share of the evidence changed little, so **the refinement was rebuilt 2026-11-22 (A41, study 45)**: columns decided one by one carrying their profile along u, convergence cell by cell by the kind of error, balance across edges, anisotropic cells, seeds stopped at 1/T, the cap spent on the heaviest cells, the population density integrated over each cell (`adaptive_grid.integrate`), accuracy judged on the Λ-dependent part of each star's term; toys pass (Λ-dependent error ≤ 1.5 × 10⁻³); then the cluster run (`grid-refinement-profile`, then `grid-refinement-v0`, 64 stars against a strict reference) and V1): every star of T1's selection through the
    exact likelihood on its grid (the nested template's ν_max and Δν, s, Γ and A integrated in each cell), batched on GPUs
    (`batched_evidence`) and run on CPU nodes at the same time (the mixed CPU+GPU wall-time plan, all hardware busy);
    each star's likelihood over (log ν_max, log Δν) stored compactly (the cells within e^{−10} of its peak); throughput
    measured on simulated DR4 files (`simulation.dr4_files`), so that E7 times the whole chain.
  - [x] **T1.1 T1's domain** (done 2026-11-17, study 34, lab notebook A30: `amortized.domain.T1`, log L 2.5–3.7, T_eff 3300–5200 K, G 8–13, ≥ 30 G rows, ŝ_G ≤ 0.1; p(S | A) crosses ½ at A ≈ 0.11 at every magnitude; the Δν prior must widen with the extrapolation): the selection on observables (C1, lab notebook Appendix Q): the measured rms, Gaia DR3's
    variability classes, the ranges of luminosity (log L ≈ 2.5–3.5 to start), colour and magnitude; defined so that it
    can be simulated in the stream (M10.1c's cuts belong here); the training prior must cover it with a margin, which
    sets the amplitude's upper edge (A28). The scoping it comes from:
    - [ ] **Scope against misspecification** (lab notebook Appendix Q, raised 2026-11-17; before E4's training data is final; target decided 2026-11-17: T1 first, then the ladder T2′ → T3 → T4 → T2 → T5 of Appendix Q's dependency graph): T1's domain (C1: a selection on the measured rms and DR3's variability classes, simulated), its luminosities (C2), and the misspecification study inside it (C3: dipole modes, long secondary periods); originally: settle the target science and the population quantities it needs; the domain where the model must be valid, as a selection that can be simulated, or a mixture of models each valid in its regime (flux against log flux at large amplitude; long secondary periods; binaries); the misspecification budget (a per-star bias matters past s/√N, 10⁻³ s at 10⁶ stars); then the misspecification study of the template's missing terms inside the domain.
  - [ ] **T1.2 The training data for the domain** (built 2026-11-17 but for the band ratios' check; colour from T_eff built 2026-11-17, provisional below 3900 K, A30: the super-Gaussian prior for A, ν_c, Q and n, `TemplatePrior.coordinates` shared with the head, the exact prior as e^{−|φ|⁴} × Jacobian, the loader's `domain` filter and `train-posterior --domain t1`; then `m10-heldout-v1` to submit; with study 34's decisions, A30): the amplitude's core to 0.3,
    its shoulder cut at 0.5; Δν already in orders (done 2026-11-17, A30: n = ν_c/Δν broad, no law in the prior, n > 1
    at −∞; every Δν law the population's, applied by guidance); the band ratios' law checked the same way; colour drawn from T_eff; the training stream filtered
    to the domain (the loader's workers apply `domain.select`):
    - [x] **The super-Gaussian training prior** (A28, decided 2026-11-17; built 2026-11-17, 64fd1eb, `TemplatePrior(edges="soft")` the default): the simulator draws φ of (A, ν_c, Q) from e^{−|φ|⁴} (Q's coordinate log₁₀(Q − ½) built, core from Q = 1), A's upper edge set by the scoping below (the flux model's validity, not a physical limit); `exact.log_prior` and the model book's B7 follow; then `m10-heldout-v1` is drawn from it.
  - [ ] **T1.3 The exact likelihood finished** (study 31's outlier EM, robust start and the outlier-width floor: **done 2026-11-20**, study 31 v2, lab notebook A37: with the Cauchy component the EM is within hundredths of a nat of the exact mixture (now computed for the Student-t too); the robust start changes nothing (kept as an option), the floor 0.1 kept; the drift's M-step, or the MVP's choice of DR4's photometry as calibrated, to decide):
    - [x] **T1.3e A heavy-tailed outlier component** (done 2026-11-18, A29, study 35's failing star: a BP transit 58
      times the star's flux, which a Gaussian outlier component made the likelihood bend the signal over; 12 % of the
      simulator's foreign outliers are beyond 10 in relative flux): the outlier component a Student-t
      (`InstrumentModel.outlier_dof`, the EM's extra weight κ per row, the fixed-γ path holding κ too), a Cauchy in the
      reference likelihood (`amortized.exact.OUTLIER_DOF`; the tasks `detected-weights` and `posterior-check`), the
      Gaussian the default elsewhere (golden numbers unchanged). That star: Δ from 5 × 10⁴ to 1.9.
    - [ ] M10.4h **The exact likelihood for importance sampling** (after M10.4i, before E4): the one-mode slice's exact
      likelihood at arbitrary θ = (A, ν_c, Γ) and band ratios (r_BP, r_RP) on the corrected rows, with every nuisance of the default preset (band,
      FoV and blend columns; the outlier mixture; the residual drift), the nested template at s = 0, batched over stars
      and samples on a GPU (`batched_evidence`'s packing; σ = A, no Laplace step); the prior's density in the head's
      coordinates; the reference for importance sampling on the validation set and the per-star pilot (A22: ε, k̂); a
      control of the outlier EM's accuracy; and the drift's M-step (A27) as a function of it.
  - [x] **T1.3b The encoder's inputs and the head's skip** (lab notebook A29, designed and built 2026-11-17, the options `inputs` and `skip`; study 32 run 2026-11-17: no gain at 5 × 10⁴ steps, the skip neutral, the Z score slower; E4 keeps the defaults; but every arm's detected stars keep almost none of their samples, see T1.3d): rows as their
    Z score through a per-star, per-band marginal outlier mixture (centre μ_b, scale s_b by a few EM iterations from a
    robust start; ε = 0.01, o = max(10σ, 0.1)) and their outlier responsibility γ, the band's log s_b and μ_b into the
    star's context; the head conditioned on [E(x), g(context)], g a small MLP. Built as options, then **study 32, the
    ablation**: the present inputs or the Z score × with or without the skip × 2 seeds, 5 × 10⁴ steps on the stream (8 A100
    tasks); validation loss, calibration, ε and k̂ against the exact likelihood for stars with and without outliers.
    E4 uses what it decides.
  - [x] **T1.3c Study 33, the straight path at scale** (lab notebook A24, run 2026-11-17: matched to cosine's range the
    straight path equals cosine, efficiency 0.83 against 0.80 at 10⁻³; at its own range it is behind; the range, not the
    path, matters; adopted 2026-11-17: the head's default SDE, `sde.straight_matched`): the score network on the straight path in study 24's harness, at its own range and with its end
    matched to cosine's λ(T), × 2 seeds, density by RK4 at 128 steps (4 A100 tasks ≤ 2 h, 1 CPU); against cosine
    (second-order-v0) and VE (scaling-v1). If it matches cosine it may become the default; E4 uses what it decides.
  - [ ] **T1.3f Study 39, how the head improves along a long training** (lab notebook A32, built 2026-11-18; run
    `training-curve-v1` to submit; it doubles as E4's first training). Heads train to 5 × 10⁵ steps however flat the loss
    (decided 2026-11-18: the low noise levels, which detected stars need, are learned last and barely move the averaged
    loss; study 32's validation loss was flat from 3 × 10⁴ steps while a star's density error kept falling; E4's length
    2 → 5 × 10⁵, `train-posterior`'s default, model book Table B11). E4's configuration (soft prior, colour from T_eff,
    straight path, T1's domain) to 5 × 10⁵ steps, the validation loss also at six fixed noise levels; at 0.25, 0.5, 1, 2,
    3.5 and 5 × 10⁵ steps, 24 detected stars drawn as it is trained against their exact posteriors (Cauchy outliers,
    1000 steps, thinned to the autocorrelation time) under three solvers (RK4 512 the reference, RK4 128, Heun 32; same
    noise): study 35's measures plus PQMass and MIRA (`validation.distribution_tests`; task `checkpoint-weights`). v0, study
    32's five checkpoints (1–5 × 10⁴), run on the laptop. Beside it, the **encoder's capacity**: the same with the encoder twice as
    wide (256: 3.3 M parameters against 0.84 M; the head 4.9 M), since a lossy summary makes the head broad but centred,
    which training cannot fix (~21 h of training). Then **study 40, the capacity sweep**, sized by v1's curve (three
    sizes around it, each to 5 × 10⁵ steps; the head dominates inference: 15 GFLOP a draw at RK4 128 for the default
    against 0.5 GFLOP a star for the encoder), efficiency, PQMass and MIRA against capacity, GFLOP and training step,
    always against the reference solver.
    v1 read 2026-11-19 (A32): from 2.5 × 10⁴ to 5 × 10⁵ steps the density error 148 → 14 nats, efficiency 0.016 →
    0.14, still improving at the end; the loss blind at low noise (its floor); MIRA at 2/3 throughout, lopsided (sharp
    against overconfidence, blind to ×1.2 breadth); the wide encoder no detectable gain (encoder stays 128); RK4 128 =
    the reference, Heun 32 within ~1 nat; 16 stars a factor-two median. **v2 built 2026-11-19**
    (`39_training_curve_v2.py`, run `training-curve-v2`; `tasks.head_probe`): 2 × 10⁶ steps; 200 probe stars with A/σ̃ ≥ 3
    drawn as trained, log-uniform in A/σ̃, the first 50 with exact chains once on CPU nodes; the 50 measured at every
    checkpoint inside the training (`train-posterior --probe-run`); the 200 at 0.25, 0.5, 1, 2 × 10⁶ steps under RK4 512 and
    Heun 32 (the tail's share to ±3 %); the post-hoc averaging width swept σ_rel 0.01–0.2 on the 200 at 2 × 10⁶ steps, and
    at once on v1's snapshots. The probe also records PSIS's k̂ and the coverage of the main mode (draws within 10 nats of the exact peak), and sorts stars into good, covered but costly, and not covered (the exact tier): what importance sampling needs, not how closely the head matches (figure ah04: an over-weighted alias IS absorbs, a missed narrow line it cannot). Figures ai04 (efficiency and density error against step and averaging width) and ai05 (four stars' head draws against the exact posterior).
  - [x] **T1.3d Why detected stars' importance weights collapse** (study 35, run 2026-11-17 on the cluster, A29: the
    head, not the likelihood. The exact likelihood passes its own test for 23 of 24 detected stars (one, A/σ̃ ≈ 60,
    fails badly: to examine); a quarter of detected stars have a ν_c posterior narrower than the head resolves (to the
    exact tier: its planned share for detected stars about a quarter); on the rest the head is centred but too broad
    (×1.6) with a density off by tens of nats, to be re-measured on E4's fully trained head) (study 32's finding, A29; before E4): on the laptop,
    for ~20 detected stars of the validation split, the exact posterior by MCMC on the exact likelihood against one of
    study 32's heads (a model_<i>.eqx fetched from ceph) and against the truth: if the exact posterior covers the truth
    and the head's draws miss it, the head (narrow posteriors, short training); if the exact posterior misses the truth,
    the exact likelihood is misspecified relative to the simulator (the residual drift, the outliers' form).
  - [ ] **T1.4 E4**, the one-mode slice:
    - [ ] **E4, the amortized posterior on the one-mode slice** (after M10.4f, M10.4h and study 24's choice of head and
      SDE): encoder and head trained end to end on the stream (the sky's mix, A26; the default preset's blends, outliers
      and unusable rows, the drift subtracted with a residual, no t₀: A27) in the default configuration (B9), with 12
      loader workers on 13 CPUs, 24 GB, a 6 h limit (A26, the smoke run's sizing);
      on the validation lune, calibration of every star and, on ~10³ stars, the exact posterior by importance sampling
      (ε, k̂, density error) against S/N, posterior width and number of transits; the share of stars the pilot flags by
      regime (the exact side's cost); a lab notebook chapter.
  - [ ] **T1.5 E5**, the nested template (ν_max and Δν, T1's parameters):
    - [ ] M10.5 **Validation** against M10.2, as **E5, the nested template against E3**: the same pipeline on the whole
      template, star by star against E3's 10⁴ stars: posteriors, region probabilities (classes), coverage; importance
      sampling with the exact likelihood on flagged stars (efficiency, fraction flagged).
  - [ ] **T1.6 Misspecification inside the domain and Gaia's sensitivity** (C3; **revised 2026-11-23**, the paper's
    validation of the method; its Fisher part before December 2, since it decides the template's structure):
    - [ ] **T1.6L The large-amplitude giants: is the template right for them?** (**raised 2026-11-26, critical**, your
      call; lab notebook Q "The large-amplitude giants"): DR3 says at least 37 % of T1's stars (**corrected 2026-11-28**: of DR3's variables; 8 % of all T1) are catalogued long-period
      variables (semi-regulars and OGLE small-amplitude red giants, G amplitudes ~0.08 mag, S/N ~10), not the
      amplitude relation's 0.002 % above S/N 3; they carry most of T1's information on the exponents. The literature
      reads their variability as the luminous end of the same convection-driven oscillations (low radial orders),
      which is T1's question; but if the nested template misfits low-order, partly coherent, multi-periodic modes, or
      part of the group pulsates differently, the exponents are biased, and a template change means retraining the
      network. To settle before the network is retrained: posterior predictive checks of the template on real light
      curves of such stars, the evidence of the template against a coherent alternative, and a split fit (the
      exponents from the low- and the large-amplitude stars apart). Data: study 41's DR3 epochs if fetched before the
      archive closed; else Kepler's luminous giants (Yu et al. 2020) at Gaia's sampling; DR4 on 2 December.
      **Settled for DR4, 2026-11-27 (your call; lab notebook A57, studies 72–74):** the template fails a binned χ² on
      Kepler for most stars (near ν_max acceptable for 13 %, against 49 % for a richer model N: a radial comb with the
      background untied), and its ν_c fitted to Kepler sits 0.05 dex below Yu's ν_max; but fitted at DR4's epochs to a
      truth that fits Kepler (N), it lands on that truth's ν_c (≤ 0.01 dex) and Δν wherever Gaia measures them (below
      ~1 µHz); with strong ℓ = 1 modes in the truth it takes Δν/2. OGLE: N+L no better than T+L. The template is kept
      as a **measuring stick** (a spherical cow), its parameters calibrated, its bias measured. Follow-ups:
      - [x] **(c) The calibration** (done 2026-11-27, study 75, lab notebook A58; your call): at Gaia's resolution both
        relations are the identity, so the population model takes ν_max = ν_c and Δν = c Δν_SR(ν_c) with **no calibration
        term**: ν_max's offset ≤ 0.001 dex and scatter 0.004 dex at T1's errors on all three sky positions (a fifth of the
        per-star error); Δν's +0.01 ± 0.01 dex near Kepler's field. Off it, the template's spacing sits on a scan-law alias
        for 13–58 % of the stars (ratios 0.02–4.4, rarely 2), the two spacings 0.02 nats apart at the median: an
        ambiguity the per-star posterior already holds and the population prior resolves, not a bias.
      - [x] **(d) Δν/2 as an alias in the prior: dropped** (2026-11-27, A58; your call): no special alias term; the scan
        law's Δν aliases are left to the posterior and the prior. Studies judge Δν on the posterior (its modes counted),
        never on a Fisher error. (e) how often luminous giants' ℓ = 1 modes are strong (a fit with the ℓ = 1 visibility
        free on Kepler) moves into T1.6V's truths.
      - [ ] **(f) The LSP prior against ν_max** (T1.13): on OGLE, P_LSP / P_puls by period and amplitude; whether the
        300–2000 d prior should scale with the pulsation period (Kepler's higher-ν_max giants show power at 15–60 d).
    - [ ] **T1.6V The template's validation at the paper's scale** (**added 2026-11-27**, your call; after December 2;
      `design/T1_paper_plan.md` "The template as a measuring stick"): A57 repeated with enough stars for PP plots,
      so the paper can show that the measuring stick's bias is under control. Every Kepler giant of T1's range (1 049)
      and a large OGLE LMC sample for the long periods (OGLE-III's LPV catalogue; a download to ask for); the truths
      the richer models' Kepler and OGLE fits (N, N+L, and P with the ℓ = 1 visibility free); mocks of two kinds,
      Kepler's light curves at DR4's epochs and the truths' Gaussian-process draws at DR4's full epochs over several sky
      positions, both at T1's S/N mix; the production per-star stage (T1.15's method, the LSP in) and the population
      prior; the calibration (c) fitted on half the stars and tested on the other; PP plots of the calibrated ν_max and
      Δν per star and with the prior, by ν_max and S/N; bias against ν_max, the Δν/2 and mode-jump rates and the
      predictive checks' flags. A pilot of ~200 stars first. Cost at the grid's present ~25 A100-min a star: ~900
      A100-h for Kepler's two mock kinds, ~800 for 2000 OGLE stars; far less on the NPE route.
    - [ ] **T1.6a The Fisher study** (laptop; first; its engine built 2026-11-23, `validation.misspecification`): the light curve is Gaussian, y ~ N(0, K(θ)), so misspecification
      has an exact answer without the grid. A **flexible model** K_true: the full comb near ν_max (ℓ = 0, 1, 2, perhaps 3,
      over several radial orders n, with ε, δν₀₂, δν₀₁ and the envelope), **rotational splitting** in m with
      inclination-dependent visibilities, **magnetic effects** (suppressed dipole modes, shifted frequencies), the
      **LSP** term (T1.13). Against it, the nested template K(θ) on Gaia's sampling (the epoch library's DR4-like epochs): the pseudo-true θ*
      minimising KL(N(0, K_true) ‖ N(0, K(θ))), the bias θ* − θ_true on ν_max and Δν against the per-star Fisher error,
      then averaged over a simulated T1 population for the relations' coefficients against s/√N (the budget). **Gaia's
      sensitivity**: the flexible model's own Fisher matrix, which of its features Gaia can detect, by S/N and
      luminosity. Decides: the template kept, or extended by the features whose bias exceeds the budget (before the DR4
      run). Components and priors to settle with you first (from your 2026-11-23 discussions).
    - [ ] **T1.6b The simulations** (after December 2 unless T1.6a flags a feature): study-07-style injection and recovery
      with the real pipeline, for the features T1.6a flags, at the rates of the purity check: the bias on ν_max, Δν and
      the relations against the budget, confirming the linear prediction where it matters. Into the paper.
    - [ ] **The sample and the signal model on real variability** (lab notebook Appendix Q, raised 2026-11-16; before DR4):
      (a) the purity of a preselected luminous-giant sample from Gaia DR3's long-period variables and epoch photometry
      (needs M8.0's reader): the share of long secondary periods, binaries, Miras and semiregulars by luminosity and colour;
      (b) the template's flexibility by a study-07-style misspecification study: long-secondary-period component, dipole
      modes, free granulation amplitude, a coherent component, each kept if it removes a bias larger than the population's
      statistical error; (c) the band ratios' scatter against T_eff and colour (TiO below ~3800 K; the law's effective
      wavelengths shifted by colour), from DR3's pulsators and the pooled ratio posteriors.
  - [ ] **T1.13 The long secondary period in the model** (**added 2026-11-23; on the critical path**, your call; **one
    model since 2026-11-24**, your call: the template plus an LSP in every star, its prior on σ_L reaching far below the
    noise so that no LSP is its corner σ_L → 0; the LSP fraction a shape of the population's LSP model, which reweights
    each star's stored LSP posterior, `lsp_marginal.population_factor`; one grid per star, no per-star evidence ratio;
    the two-branch design below is kept for the record) (the
    per-star step must carry it before the DR4 run): LSPs (periods ~400–1500 d, often larger than the pulsation,
    observed in a large share of luminous giants) leave the "simulator only" class of the 2026-11-09 decision and enter
    the generative model, the exact likelihood, the simulator and the per-star step as a **mixture of two branches:
    the nested template alone, and the nested template plus an LSP component** (never an LSP alone: LSP stars pulsate
    too, so the oscillation must be measured in both branches; your point, 2026-11-23), the LSP's own nuisances an
    amplitude and a timescale DR4's ~2000-day baseline barely resolves, the LSP fraction (and its dependence on L,
    T_eff) a population parameter, so that each star's term carries both branches; quantified first with the
    misspecification engine (`validation.misspecification`): the bias on ν_max and Δν when an LSP is present but not
    modelled, and the information lost on them when it is (Gaia's window can leak the LSP's low-frequency power into
    the oscillation's band); their prior from DR3's long-period variables (T1.6's purity part). Steps: the design (lab
    notebook: the component's form, the mixture's place in the per-star term and the population fit, what it costs the
    evaluator); the model book in the same commit as the code; T1.6a's bias with and without it.
    Built 2026-11-23: the branch in the code (`lsp_marginal`, `grid-refine --lsp-branch`). Next, **study 56**
    (`lsp-branch-v0`, built 2026-11-23, to submit): study 55's first 15 stars (3 per S/N stratum) under four injected
    conditions (none; 0.5 ×, 800 d; 2 ×, 400 d; 8 ×, 1500 d), both branches per star: B's ν_max and Δν bias against A's,
    the evidence ratio on stars without an LSP, the separability error and the quadrature's ESS, the recovered LSP;
    60 A100 tasks of ≤ 1 h. A tiny local run: strong LSP, A off by 63 σ, B by 0.3 σ, ln Z_B/Z_A = 108; no LSP, B as A and
    losing by 0.8.
    **Study 56's result (2026-11-24, A45 "The model on simulated stars"):** without an LSP the model costs nothing
    (σ ratio 1.00, every star's evidence against an LSP); of 12 stars biased > 3 σ by a strong LSP, 6 fixed (< 2 σ) and 6
    missed: the LSP is integrated at the template's best cell, where the template has already bent to the LSP (low ν_max),
    so it finds none. The one model stands; the shortcut's reference cell does not (open: A16 "Finding the LSP before the
    template bends to it"; the several-cells reference proposed). Also: its separability check over 0.1 nat in 33 of 60
    runs, the quadrature 4.5 minutes not 10 s, 56 of 60 grids time-capped.
    - [ ] (f) the LSP found from a reference the template cannot have bent (A16), rerun on study 56's stars. **Built
      2026-11-24** (`star_stage.lsp_references`, `lsp_grid`; `grid-refine --lsp-bands --lsp-tie --x-range stage`): the
      likelihood at the truth of study 56's missed stars showed three failures, each with its remedy: a truth beyond the
      grid's edge (star 25; the stage's range widened to the prior's shoulders, 2.5 × 10⁻⁴–2 d⁻¹), a truth better by a
      few nats but not searched (star 36; candidate references in 8 bands of ν_c, screened by a 96-point LSP integral),
      and a degeneracy, slow oscillation and LSP equally likely (star 37; every candidate within 5 nats kept, a grid per
      reference, each cell with its nearest reference's log K). Locally, reduced budgets: star 25 −17σ → −1.3σ; stars 36,
      37 from confident and wrong to broad posteriors holding the truth (±1 dex). The stored cells now keep the column
      cells' profiles. Study 65 (`lsp-reference-v0`, 45 A100 tasks ≤ 1 h) measures it at full settings.
      **Measured 2026-11-25 (study 65, A50):** the large LSPs found (10 of 11 biased stars within 2σ, against 6 with one
      reference; the last one's LSP 3× the prior's ceiling), medium ones all within 2σ, stars without an LSP unchanged.
      The eight bands are the stage's default. **Open, before study 66 runs:** the 5-nat tie keeps three references
      (three grids) in 37 of 45 fits, mostly where no LSP is detected, so 35 A100-minutes a star instead of ~5; to
      merge references whose LSPs are indistinguishable, or count only detected ones toward the tie. **Merge built
      2026-11-25** (`lsp_references(merge=1)`, `--lsp-merge`, the stage's default: a near-tied candidate whose φ̄ moves
      the likelihood by < 1 nat at the kept reference's cell and vice versa is dropped; faint test stars 3 → 1 and
      2 → 1 references, the LSP still found). To confirm: study 65 v1 (`lsp-reference-v1`, 45 A100 tasks ≤ 1 h)
      before study 66 is submitted.
    **The LSP science** (after the nuisance; in the first paper if the signal is clear): whether the population's LSP
    amplitudes and timescales against L, T_eff and ν_max separate the hypotheses (binarity with a dusty companion,
    spots, oscillatory convective or non-radial modes), though single stars' periods stay unresolved.
  - [ ] **T1.14 The T1 pipeline as one source of truth** (**added 2026-11-23**, your call; the frame the other steps plug
    into). The audit of 2026-11-23 found the pieces mostly in the package but the chain not: the package's pipeline entry
    (`pipeline-shard` → `evidence_pipeline`, the model book's B7) is M5.5's class-evidence pipeline (three classes on fixed
    cells), while T1.12's method (nested template, s a nuisance, `grid_evaluator`, `adaptive_grid`) is driven only by study
    tasks on simulated stars; the archive client (`studies/gaia_archive.py`), the December list's selection (study 50) and
    the Kepler anchors' match (study 41) live in studies; no task runs the thermometer over a list; T1.8's fit is not built;
    nothing tests the chain end to end. Goal: every stage a package module with a task, studies only calling them, one run
    chaining them, tested end to end. In order:
    - [ ] **T1.14a Study-side pieces into the package**: the archive client (sliced, counted, resumable queries; DataLink
      epochs with DR4's per-transit layout as well as DR3's) as `observations/gaia_archive`, and the star list's selection
      (superset query, zero point, refinement; the final cut on DR4 values with `amortized.domain.T1`) as a module and a
      task; studies 37, 38, 41, 50 call them. A move first, then the rewrite (Naming and moving rules); the slow tests green.
      **The archive client moved 2026-11-27** (audit D2, first piece; studies 41, 50, 51, 60, 64 and the tests call it).
      Decided 2026-11-27: DR4's epochs are fetched once, and every band kept (BP and RP for downstream questions).
      **Its DR4 path built 2026-11-27**: `fetch_raw_epochs` keeps each DataLink call's zip as served (every column, the
      three bands, the rejected rows) in one file a batch with a manifest; `read_epoch_batch` gives the reader's input.
      **Raw batches to clean files built 2026-11-27**: task `epochs-to-clean` (one array task per batch;
      `gaia_epochs.clean_file_from_batch`): the listed stars, all three bands, ψ, cleaned, with the batch's provenance;
      no cut (T1's ŝ_G needs the fitted instrument: the cut is applied where the tokens are built).
      **`star-stage` over the set of clean files built 2026-11-27** (`--splits S`: task i takes split i mod S of
      `clean_<⌊i/S⌋>.h5`; a batch without a clean file gives empty tasks; `star-merge` skips their shards). Audit D2's
      chain is complete from the archive to the stage on simulated DR4; what remains of T1.14a is the star list's
      selection on DR4 values (D6) and the studies calling the package.
    - [ ] **T1.14b The per-star stage** (`star-grid` or its successor): a task from a DR4 exchange file (a shard of stars)
      through the instrument model (fitted, never neutral on real data: the guard of F1) to each star's stored likelihood
      for the population fit, with the per-round log, the time budget and a checkpoint per star. **The computation inside
      is open** (2026-11-23): T1.15 chooses it (the adaptive grid is one candidate); the task's interface (inputs, the
      stored likelihood's format, fixed with T1.8's memory design, and the posterior predictive statistics of T1.15f) is
      defined first and the method plugs in. It carries the LSP
      mixture (T1.13). It replaces `evidence_pipeline` as the main path once the method is decided (kept as a reference),
      the model book's B7 rewritten to it in the same commit.
      **Built 2026-11-24** (`star_inference.star_stage`, tasks `star-stage`, `star-merge`; B7 "The per-star stage"): a
      shard of a light-curve file through each star's fitted instrument (`instrument_for`, T1.16 (g); refuses real epochs
      without one, F1) to each star's stored likelihood: a row (status, log Z, log K, cells, rounds, time, the LSP check,
      jitter and ε, ν_max and Δν quantiles, reserved PPC columns), its cells and LSP points as ragged tables, appended
      star by star so a resubmit continues; the method a plug-in (`"grid"`: the settled rule and the LSP integral, whose
      reference cell T1.13 (f) replaces). The grid's ranges moved here from `tasks.grid_refinement`. Tested on a small
      simulated shard through the real files (resume, time-out and continue, merge, the F1 guard).
    - [x] **T1.14c `thermometer`**: a task from the star list, its photometry (Gaia's mean magnitudes, the 2MASS match),
      its dust priors and a stated zero point to (ℓ, τ) and their covariance per star (`stars.thermometer`). **Built
      2026-11-28** (audit B2): tasks `thermometer`, `thermometer-summary` (DR3's G, BP, RP, decided 2026-11-28; 2MASS
      through `infrared-match` on the pre-cut stars; DR4's dust priors and parallaxes; [Fe/H] by T1.17's ladder, its error
      inflated by the validation's pull, else the population's mean and width; (ℓ, τ, φ) and the 3 × 3 covariance); the
      population fit takes each star's covariance (`Survey.R_obs`, `measurements_from_thermometer`), `population-fit
      --measurements`; study 83's `infrared`, `thermometer`, `thermo-summary` stages.
    - [ ] **T1.14d One run, tested end to end**: a study chaining T1.14a–c (later T1.8) on simulated DR4 files
      (`simulation/dr4_files`, through the real reader), with an end-to-end test and golden numbers of its own; it is E7's
      rehearsal (throughput, failures), and on December 2 the same run on DR4 (`design/dr4_checklist.md`).
    - [ ] **T1.14e T1.8's population fit on the grids' output**, its memory designed with T1.14b's format. **The cells' term exact, 2026-11-27** (audit B1: every stored cell, the population density integrated over it, normal CDFs in u and two nodes in x, `exponent_fit.pieces_from_cells`, `cells_log_term`; the 400-component cap and the cut 20 nats below a star's peak, which biased Λ by 0.5–8.5 nats a star, removed); the shard's cells in format 2 (float32, compressed, profiles only for column cells, about ten times smaller; a shard keeps the format it was begun in). **First form built
      2026-11-24** (`population_inference.exponent_fit`; lab notebook A49, "The full rehearsal"): the relations in T1.8's
      variables with the four exponents free, the latents' population fitted (luminosity, and temperature along the branch:
      without it Gaia's luminosity errors dilute the slopes, a_g 0.86 for a true 1), each star's stored cells as a
      Gaussian mixture, the marginal closed form, L-BFGS on JAX's gradient. On synthetic surveys the textbook exponents come
      back unbiased (8 surveys of 4000 stars); the curvature errors are conservative (open: a flexible latent density).
    - [ ] **T1.14f The full rehearsal** (study 66; A49): a survey of 400 giants of the textbook law through the per-star
      stage (the cluster, ~70 A100-hours) to the population fit, against the truth and against the fit on the true
      (ν_max, Δν). The survey and fit tasks built (2026-11-25: `rehearsal-survey`, `population-fit`; the chain run on four stars on the laptop; the bundle: 100 A100 shards of 2 h, 200 GPU-hours worst case; 4 h tasks since 2026-11-26, 400 GPU-hours worst case, ~250 expected: stars of 23–45 A100-minutes). **Metallicity and LSPs in from the first round** (your calls,
      2026-11-25): [Fe/H] a latent with γ terms and the mass's slope k (recovered on synthetic surveys; a catalogue offset
      harmless; ignoring it bends the exponents); an LSP in 40 % of the survey's stars, the stage with the LSP in every
      star (~170 A100-hours for 400 stars). Then a law of other exponents and the instrument's own fit. Open: the LSP prior's
      periods (300–2000 d) against LSPs at ~10× the pulsation period for T1's fainter giants (A49).
  - [ ] **T1.15 Choosing the per-star computation by the systematic error it leaves** (**added 2026-11-23**, your call;
    the plan and its maths: lab notebook A44). No method is yet both affordable at T1's scale and shown within a budget;
    the choice becomes a measurement. The budget: the computation may move each population parameter by at most ε of its
    statistical error (ε ~ 0.1); with N stars this asks each star's Λ-dependent error to lean the same way by less than
    ε √(F̄/N), a thousand times stricter at N = 10⁶ than its random part may be. Steps:
    - [x] (a) **The budget** (done 2026-11-23, study 54, A44 "The budget, measured"): 0.1 σ on the four exponents only
      (your call), N = 10⁶ until study 50's refined count, a stand-in population model; σ(b_L) ≈ 7.6 × 10⁻⁴ and σ(c_T) ≈
      1.1 × 10⁻² at N = 10⁶; per-star tolerances on a shared gradient 1.3 × 10⁻⁴ and 8.7 × 10⁻⁶ nat per unit; stars of
      S/N ≥ 1 (43 %) carry 63 % of the luminosity exponent's information.
    - [x] (b) **The test population and its reference** (done 2026-11-23, A44 "The grid's arms against the budget"; the
      reference time-limited on 59 of 60 stars) (study 55, `method-reference-v0`, built 2026-11-23: 60 stars, 12 in
      each of five S/N strata, three grid arms and the reference per star; T1's shares of the strata 37, 12, 14, 14, 23 %; no
      LSP branch until the evaluator has its term): simulated T1 stars on DR4's sampling through the real reader,
      across L, T_eff and both LSP branches, and **with T1's realistic S/N distribution** (your point, 2026-11-23: S/N
      sets both each star's information F_i and its error δ_i, so the population's errors depend on the mix; the median
      S/N in T1's domain is about 0.3, most stars carrying little information and a few most of it): the reference set
      stratified in S/N, so that every stratum is measured, and each stratum weighted by its share of T1's population
      when the errors are propagated (the sums over i in ΔΛ and H run over the realistic mix, not the test set's); each
      reference star's I_i(Λ) integrated to convergence (study 45's strict grid, cross-checked by nested sampling on a
      few) on a Λ grid around the truth.
    - [ ] (c) **The arms**: the adaptive grid at several stopping rules (T1.12's work continues here); the network with
      importance weights against the exact likelihood (unbiased in expectation, its error measured star by star); a
      hybrid (the network telling the grid where to refine); each with its cost on GPUs and cores.
      **The grid's three arms measured 2026-11-23 (study 55, A44):** none chosen. 6–9 A100-minutes a star (~10⁵
      A100-hours for 10⁶ stars), mostly time-limited; their random part at 10⁶ stars ~0.1 σ on ν_max's exponents, up to
      0.5 σ on Δν's; the systematic bias consistent with zero but bounded only to 100–1600 × the budget, each star's gradient
      spreading over 10³–10⁴ × the tolerance on it: a deterministic error cannot be bounded by averaging. Next: the
      network with importance weights on the same 60 stars (random by construction, judged by its random part), and a
      grid randomised star by star as the alternative.
      **Names (2026-11-25, your call):** NPE (the head), NPE-IS (`is<K>`), tilted NPE-IS (`pop<K>`), NPE-seeded grid IS
      (`hybrid<C>`), NPE (EMA σ) (`w<σ>`), guided NPE-IS (c′); the arm keys stay in the code and the runs' files.
      **The random arms built 2026-11-24** (`amortized.importance_terms`, `grid-refine --head`): each star's term by
      importance sampling of the grid's own pointwise likelihood (the amplitude by Laplace, as you asked: the network
      proposes only ν_c, Δν, Q and s), one set of draws for all 27 densities, its standard error, ESS and k̂ per star;
      arms `is<K>` (the head's kernels in a defensive mixture with the prior box) and `hybrid<C>` (a C-cell grid seeded
      by the head, its cells the proposal in (ν_c, Δν), the head's kernels half-and-half with the box in (Q, s)). A
      third arm, the head in (ν_c, Δν) only with Q and s on nodes, was built and dropped (your call: compute for little
      chance). The head over the whole template is **study 58** (`template-head-v0`, 4 × 10⁶ steps, your call 2026-11-24, ~76
      A100-hours in two 48 h jobs; snapshots every 2.5 × 10⁴ steps so the averaging width can be swept at 10⁶: the
      one-mode head proposes neither Δν nor s; your call, train it first); study 59 runs on its 10⁶-step checkpoint
      (`export-head`: the learning rate is constant, so a checkpoint is what a run stopped there would export) with the
      averaging width swept (σ_rel 0.02–0.15, your request), and a later version on the final head; the arms on study 55's stars and references,
      each along its knob (K = 256–16 384; C = 300–3000), are **study 59** (`method-arms-v0`, after study 58; 60 A100
      tasks ≤ 1 h): calibration of δ/se, the random part at 10⁶ stars, the −½ se² bias, the cost, the Pareto curves.
      **Tilted NPE-IS (`pop<K>`, added 2026-11-24, your request after Essick & Farr 2022):** the head's
      kernels tilted by a pilot population density (exact Gaussian products; `importance_terms.population_proposal`),
      the same K as `is<K>`: what sampling near the population, rather than the interim prior, buys in the random part
      (A44, "Sampling near the population").
      **Measured 2026-11-25 (study 59, A51):** no arm meets the budget (best random part 3.8 σ, `pop16384`; every
      shared bound ≥ 15 σ); stated errors 2.3–7× too small; the failures on the bright stars (ESS 16 of 16 384 in the
      top stratum, k̂ > 0.7 in 10 of 12), where the 10⁶-step NPE's ν_c is pulled toward the prior's middle by
      0.1–0.2 dex, up to 19 of its own widths. Tilted NPE-IS and NPE-seeded grid IS help; the averaging width does not.
      Compiled cost: 16 384 draws ≈ 3 × 10³ A100-hours for 10⁶ stars. Next: the later snapshots and the G-only LSP
      head; a direct calibration test of the head (the truth's rank among its draws, by S/N).
    - [ ] **(c′) Guided NPE-IS: the population's drift in the NPE's sampler** (**added 2026-11-24, your call: important, to try**). The
      head samples each star's posterior under the wide interim prior, so most of its draws fall where a population model
      puts little mass and the importance weights waste them. Add ∇ log r_Λ̂(θ), r = p_Λ̂/π, to the sampler's drift: the
      draws then follow the population wherever it goes (a narrow relation, a multimodal or curved posterior), which
      neither the grid nor the tilted kernels of `pop<K>` can; the flow's density stays computable, so the weights stay
      exact and a wrong pilot Λ̂ costs efficiency, not bias; at intermediate noise the term taken at the denoised estimate
      (the approximation the weights correct); iterated with the population fit (fit Λ̂, redraw, refit). Study 59 first
      measures what the tilted kernels alone buy; then a guided arm on the same stars, efficiency and random part against
      `is` and `pop`.
      **The v1 head, study 62 (`template-head-lsp-gband-v0`, built 2026-11-24, to submit):** study 58's head has no LSP (its
      training stars carry none; designed before the one-model decision) and reads G, BP and RP while the likelihood is G
      only (your calls 2026-11-24: build v1; G only). v1 trains on the template plus an LSP in every star, G rows only,
      inferring (A, ν_c, Γ, s, c, σ_L, ν_L, Q_L) (`TemplatePrior(lsp=True)`, `train-posterior --template --lsp
      --g-only`, `parameters.TEMPLATE_G_LSP`; the exact likelihood and prior with the LSP); θ now has 10 columns, stored
      sets without them read as no LSP, and v0's path is unchanged. 4 × 10⁶ steps in two chained 48 h A100 jobs (96
      GPU-hours worst case). v0 runs on until its 10⁶ export for study 59 (whose stars have no LSP).
    - [ ] **The path from study 59 (2026-11-25, your calls; lab notebook A52, the plan):** study 59 found the draws'
      placement, not their number, limiting (population-weighted ESS: 36 of 16 384 for NPE-IS on the faintest stars,
      5396 for tilted NPE-IS; the bright stratum k̂ > 0.7 for most stars, the NPE off by up to 19 widths); the averaging
      width changed nothing (not swept again). In order:
      - [ ] (c′.0) **The estimators study** (your calls 2026-11-25; lab notebook A53, written to stand alone for Ganchao
        Wei, who works on SMC): sampling the network's posterior tilted by the population, compared directly on study
        55's 60 reference stars against their exact terms (no toy benchmark: the literature has those; the Gaussian toy
        stays a unit test). Estimators: guidance approximations (none; the tilt convolved with the perturbation kernel,
        your linear-inverse-problem approach, applied to the ratio; matched; DPS; Tweedie moment projection), samplers
        exact by weights along the path (twisted SMC, SMCDiff, Feynman–Kac correctors and steering, MCGdiff), and the
        final IS step exact in the likelihood (kernels; the discretized flow's own density; the SMC estimate corrected).
        Metrics by stratum: ESS_Λ per likelihood call, the error of log Z and of its gradient across Λ, the stated
        error's honesty, cost. Each star offered to a sampler as one object (the network's score and Hessian, the tilt,
        the counted likelihood), a sampler any function of it, run as an arm of `grid-refine`. Open: the citation of the
        convolution approach; ΠGDM's and Dou & Song's references (OpenReview).
      - [ ] (c′.1) **Guided NPE-IS built and checked locally**: the population added to the probability-flow ODE's score
        (`PosteriorModel.sample(extra_score=)`, per star: its own population centre), three forms at t > 0 (at the noisy
        point, at the denoised estimate, the Gaussian population noised), the weights exact through kernels on the guided
        draws (then, if it pays, the discretized flow's own density, a Jacobian a step); a toy with a known answer (ESS_Λ
        against tilted NPE-IS at equal draws), then a few of study 55's stars. Expected (your intuition): the best arm by
        far under ESS_Λ.
      - [x] (c′.2) **T1's S/N mix** (computed 2026-11-26, study 71, A52 "Computed"; `data/snr_mix/shares.json`, read
        by study 70's analysis; redone on the December list's luminosities and magnitudes the same day): 12, 57, 29, 2.1
        and 0.002 % from the faintest stratum to the brightest, against the training prior's 37, 12, 14, 14 and 23 %
        (13 % of the list's query in T1, its numbers falling 14× from log L 2.5 to 3.7); the brightest share 0.3 % and
        5 % with amplitudes ×2 and ×4: the amplitude relation at low ν_max decides it (open question, A16 "The amplitude relation at low ν_max").
        Formerly: the strata stay equal in size (12 reference stars each, study 55's 60, reused: no
        new references); the mix only weights them after the fact, when accuracy and cost are scaled to Gaia. Today's
        shares come from the training prior (amplitudes log-uniform, independent of ν_max and magnitude), not T1's sky:
        replace them with the population model's stars (relations, amplitude relation, metallicity, LSPs) at DR3's T1
        magnitudes (study 41), epoch errors from the error model (a laptop calculation). Caveats kept: within a stratum
        the 12 stars are the training prior's mix of ν_max and amplitude; and 12 is thin in the bright stratum, where 12
        more stars would cost 12 A100-hours if its numbers decide.
      - [ ] (c′.3) **NPE's accuracy against training steps** (**2026-11-26, your call:** `template-head-v0` is not
        continued, its train-more not resubmitted: the older architecture, kept only to test the method arms, its
        snapshots ending where `train` stopped; the sweep moves to the current head, the G-only LSP head of study 62): `template-head-v0`'s snapshots, 2.5 × 10⁵ to 4 × 10⁶ steps:
        SBC ranks of the truth by S/N stratum on thousands of simulated stars (NPE only, cheap); on the reference stars
        the NPE's ν_c offset from the reference posterior in its own widths; ESS_Λ of tilted and guided NPE-IS at one K.
        Decides the snapshot for (c′.4), and whether the bright stars' miss shrinks with training.
      - [ ] (c′.4) **The arms again** (study 59 v1) on (c′.2)'s strata, at several checkpoints (your decision 2026-11-25:
        5 × 10⁵, 10⁶, 1.5 × 10⁶, … 4 × 10⁶ steps, unguided and guided, each a curve on the Pareto plot; cost from study
        59's compiled timings: ≈ 10 A100-minutes a star for 8 checkpoints × 3 IS families along K = 1024–16 384, so
        ≈ 10 A100-hours on study 55's 60 reference stars, reused; more stars a stratum at ≈ 1 A100-hour of reference
        each plus ≈ 10 A100-minutes of arms), with the estimators (c′.0) ranks best: NPE-IS, tilted and guided
        NPE-IS along K, NPE-seeded grid IS at one size; ESS_Λ recorded (`ess_population`), the random part also predicted
        from the draws alone (a bootstrap); every compiled shape warmed up before timing; the new Pareto plot
        (⟨Δln L⟩ = 2R² and the systematic bound at 10⁶ stars against A100-hours, measured and self-reported, both
        thresholds drawn).
      - [ ] (c′.5) **The threshold from the science target** (your call 2026-11-25; A16 "How accurate must the per-star
        computation be?"): the precision on the exponents that a science conclusion needs, then a test: replicated
        simulated surveys (study 66's chain) with the computation's error injected at the size it would have at 10⁶
        stars, the hyperposterior's coverage of the true exponents against ⟨Δln L⟩ and the systematic bias.
    - [ ] (b′) **The gold sample** (**added 2026-11-26, your call**; lab notebook A54, study 70, `gold-v0`): study 55's
      references were the grid refined further, 59 of 60 time-limited, and integrate (q, s) by nodes where the random
      arms integrate them exactly; the new standard: 128 stars (20, 20, 24, 32, 32 by S/N, bright-weighted; the first 12
      of each stratum are the old 60), each star's terms by nested sampling (blackjax's nested slice sampling, the same
      pointwise likelihood, the 27 population densities' mixture as prior, two runs a star), kept apart and grown by
      new runs, never recomputed. The reference is its own job; the arms after it: study 55's grid arms, study 59's
      random arms, the guided sampler (S1) and its corrector (T). Then every number of studies 55 and 59 again against
      it, on their 60 stars and on all 128, and the Pareto plot rebuilt.
    - [ ] (d) **The propagated bias**: δ_i(Λ) and its gradient per star and arm, ΔΛ/σ_Λ at N = 10⁶ (systematic and random
      parts); a worst-case bound across the reference stars rather than an average.
    - [ ] (e) **End to end**: T1.8's fit on whole simulated surveys per arm: the bias and coverage of Λ directly.
    - [ ] (f) **Posterior predictive checks**: replicated light curves from each star's posterior, statistics aimed at
      what the model may miss (residual χ², power at and off the model's frequencies, long-lag autocorrelation for LSPs,
      the outlier rate), p-values uniform over the population or not, the extremes as outliers; their power calibrated
      by injecting T1.6's and T1.13's misspecifications; part of the per-star stage's output (T1.14b) and the paper's
      evidence that the model fits.
      **Built 2026-12-02** (your request, for DR4's first look): `star_inference.predictive_checks`, tasks `star-checks`
      and `star-checks-merge`, study 107 (`dr4-star-checks-v0`): after the stage, from what it stored, four posterior
      draws a star, the rows whitened under the model's dense covariance with the outliers set aside and the linear
      columns fitted out; χ², periodogram power beyond and inside 50 d, the outlier count, each a posterior predictive
      p-value; fills `ppc_chi2` and `ppc_p`. On the rehearsal's 56 stars: χ²/dof median 1.01, none below p = 0.01 (the
      richer light curves not caught: low power). **Left**: the power calibrated by injection.
    - [ ] (g) **The decision, on a Pareto plot** (your request, 2026-11-23): error against compute for every method, each
      a curve traced by its own knob (the grid's stopping tolerance, the number of importance samples, the hybrid's
      reach), error the propagated |ΔΛ|/σ_Λ at N = 10⁶ (worst component; the budget ε a horizontal line), compute the cost
      of 10⁶ stars in **node-hours on our fleet**, which folds memory in: a node runs min(cores, RAM / memory per process)
      processes on CPU, or min(GPUs, GPU memory / memory per star batch) on GPU, so a memory-hungry method pays in
      throughput; memory also shown as the markers' size. The chosen point: the cheapest within the budget with honest
      coverage. Beside it: the per-star error against S/N for each method (where each fails), the coverage of Λ, and the
      posterior predictive p-values' histogram. T1.14b built around the choice.
    - [ ] (h) **The exit route: annealing** (your idea, 2026-11-23). If no configuration reaches the budget at a
      reasonable compute, the likelihood is deliberately broadened by an **annealing** variance (called so to keep it
      apart from the instrument's jitter, which is calibrated, T1.16): a white variance a² added to every epoch (or, as
      a variant, the likelihood tempered, L^β), which washes out the structure the model or the computation cannot
      follow, at the price of precision. It is a third knob on the Pareto plot: for each method and compute, the
      smallest annealing that brings the exponents' bias under ε of their (annealed, so larger) statistical error, and
      the precision that costs; the chosen point is a (method, compute, annealing) triple, its σ inflation reported.
      Annealing helps against errors of small amplitude spread over many stars; a coherent structured error (an
      unmodelled LSP) is reduced, not removed: measured with the engine (bias against a²) before it is relied on.
  - [ ] **T1.16 The instrument's noise fitted on DR4's quiet stars** (**added 2026-11-23**, your call; **not to build
    until T1.15 has chosen the per-star computation**). The error scale s and the jitter j (per epoch: y_i ~
    N(signal, s² σ_i² + j²)) are instrument terms shared by all stars (decisions of 2026-11-09, DP15), today a fixed
    input (`InstrumentModel`, neutral by default, refused on real data by the F1 guard). The planned route, population
    nodes fitted with the population (M5b), would add dimensions to every star's grid; instead, calibrate them on stars
    whose variability is negligible at Gaia's precision: DR4's dwarfs and subgiants at G 8–13 (main-sequence colours
    and absolute magnitudes, not flagged variable, low RUWE), binned in G, colour and sky region (study 51, 2026-11-24,
    A46: DR3's per-CCD scatter varies across the sky by as much as with G, along the scanning pattern, not crowding;
    the sky term kept unless DR4's quiet stars show it negligible), s and j fitted per bin by maximum likelihood over all the bin's stars with the outlier mixture, then
    fixed for the giants as j(G) or j(Ω, G). Checks: the giants' posterior predictive χ² flat (T1.15f); the precision
    needed set by study 53 (how wrong j may be before ν_max and Δν notice). A December 2 checklist step (§5).
    **No error scale (2026-11-24, your call; A46, "No error scale"):** the likelihood takes the reported errors as they
    are, v = σ² + j(Ω, G)²; `InstrumentModel` lost `error_scale`, the model book's B3/B4/B12 follow. s is fitted only as a
    check on the quiet stars. **Built 2026-11-24** (`star_inference.instrument_fit`, task `instrument-fit`):
    - [x] (a) the quiet sample (`quiet_sample`: M_G > 2, G 7.5–13.5, not variable, RUWE < 1.4, ϖ/σ > 10, ≥ 30 epochs);
    - [x] (b) the per-star mixture likelihood, μ by EM and integrated by Laplace (the (n − 1)/n bias removed);
    - [x] (c) j₀ and ε per (G, colour) bin by maximum likelihood with curvature errors; the sky factor e^{η_p} per
      level-4 pixel shared across G and colour, by alternation, with a weak prior (τ = 0.5) so an empty pixel is 0;
    - [x] (d) `InstrumentFit` (file `instrument.npz`; `instrument_for` gives one star's `InstrumentModel`, its jitter a
      constant, its drift the fitted curve);
    - [x] (e) the s check (σ(log s) per bin: degenerate where the floor dominates, as the simulation shows);
    - [x] (f) a simulation test recovering a planted j₀(G), sky factors and outlier rate (`tests/test_instrument_fit.py`);
    - [x] (g) the giants' stage reads the map (`instrument_for` per star in the per-star task: T1.14b; built 2026-11-24, `star-stage --instrument`; a star the map cannot serve fails alone since 2026-11-26, audit D3);
    - [x] (h) DR4's quiet stars' epochs in the task's file format (T1.18 item 5). **The reader built 2026-11-28** (audit D6):
      the giants' path, `fetch_raw_epochs` and `epochs-to-clean`, then task `quiet-epochs` (`QuietStars.from_lightcurve_files`,
      the G rows in relative flux as the giants'); end-to-end test on simulated quiet stars (`tests/test_quiet_epochs_run.py`).
      The quiet sample's query: study 81 (2026-11-28), thinned to 3 × 10⁵ stars (some 6000 anonymous DataLink calls, 60
      logged in). Their fetch (study 82) and the fit (study 83's `quiet`, `instrument`) planned 2026-11-28;
    - [ ] (i) on DR4: the shared-sky-factor assumption checked (η per G bin in two halves), and the colour extrapolation
      to the giants (A46, open);
    - [x] (j) the drift d(t) in G, fitted on the same quiet stars as a step of the alternation (30-day bins; `TimeDrift`;
      A46, "The drift"); the test recovers a planted drift within its errors and shows the jitter inflated without it;
    - [x] (l) **rehearsed** (study 63, 2026-11-24, A46 "The fit rehearsed"): on 3 × 30 000 simulated quiet stars through the
      DR4 file and task, the drift (15 ppm of 800, honest errors), ε and the jitter where the quiet stars are (4 %) come
      back; the giants' colour is the largest error (−11 % to −29 % past the quiet stars' BP − RP 1.6); the sky-halves
      check sees a pattern changing with G by its correlation (0.55 → 0.14). Decided: DR4's quiet sample spans BP − RP up
      to 3, and the jitter's colour dependence is a smooth trend, never held flat past the sample (to build: (m)).
    - [x] (n) **contaminated quiet stars** (your question, 2026-11-24; study 63's fourth scenario): a share varying on
      their own biases the jitter up (+7 %, scatter 14 % at 30 000 stars, far worse with sparse pixels); the star-level
      mixture (`fit_instrument(star_excess=True)`, `--star-excess`: each star quiet or with an excess of its own, by EM)
      brings it to +4 % and 11 %, at no cost on clean stars; the DR4 fit runs with it.
    - [ ] (o) **built 2026-11-24**: the short-lag estimator (`instrument_fit.short_lag_pairs`, `short_lag_jitter`, the
      likelihood's outlier mixture with its Cauchy component; `zero_lag` from the 106.5 min and 4.2 h lags), a planted
      jitter recovered within 1–7 % on simulated giants; study 64 (`studies/64_dr3_short_lag.py`) on 2000 DR3 giants,
      fetch running. Then: the pairs as a third calibrator in the joint fit, and rehearsed. Originally:
      the giants as their own calibrators: half the difference of epochs 106 minutes apart (Gaia's two fields of
      view) is white noise alone for a T1 giant; the jitter at the bright, red corner no quiet star reaches (A46; to
      rehearse). And the quiet stars' colour distribution measured on DR3 (if the query is run before 2026-11-25 12:00 CET).
    - [ ] (m) the jitter's colour as a smooth trend in `fit_instrument` (in place of colour bins held flat), and the quiet
      sample's colour range to 3 in `quiet_sample`; the giants redder than the sample flagged.
    - [ ] (k) on DR4: whether one curve in time suffices (the residuals binned by field of view, CCD row, magnitude); BP
      and RP's drifts if their bands are used.
  - [ ] **T1.17 Metallicity: its source, its errors, and their propagation** (**added 2026-11-23, critical**, your call).
    [Fe/H] enters T1 twice (A31): through the mass (0.36 dex of mass per dex of [Fe/H] at fixed L, T_eff: ignored, it
    becomes a fake metallicity term or biases the exponents) and as a possible term of the relations; the population
    fit treats it as latent with each star's measured value and error. Today nothing is decided or built: the
    thermometer takes [Fe/H] as an input (default solar), no task assigns metallicities, the December list fetched none,
    and no metallicity error is propagated. Steps:
    - [ ] (a) **The source** (design for review 2026-11-24, lab notebook A47; **study 60**, `60_dr3_metallicities.py`,
      fetching DR3's GSP-Spec, GSP-Phot and FLAME for the list before the archive closes). **Decided 2026-11-24 (your
      call): DR4's own metallicities first**, DR3's GSP-Spec, an XP catalogue and the population's prior as the
      fallback ladder; the validation built and rehearsed on DR3's GSP-Spec now, run on DR4's on 2 December, the
      reference surveys (APOGEE, GALAH) on hand before. **Built 2026-11-24**: `stars.metallicity` (the comparison
      per T_eff bin: offset, robust scatter, outliers, pull; the surveys' readers and cuts), task
      `metallicity-validation`, **study 61** (`metallicity-validation-v0`, after study 60 and the surveys' download on
      rusty; one CPU task), the same task to run on DR4's on 2 December (T1.18 item 7). DR3's candidates: GSP-Spec (RVS; calibrated, G 8–13 in range, but its quality flags drop
      many cool giants), GSP-Phot (biased for cool giants), XP-based catalogues (e.g. Andrae et al. 2023, ~0.1 dex for
      giants; their quality below 4000 K is A34's open question); DR4's own on December 2. Validated against APOGEE on
      the overlap, by T_eff (below 4000 K above all) and [Fe/H].
    - [ ] (b) **The error model**: each star's error, inflated where the catalogue's are underestimated, and a
      catalogue-wide offset (from APOGEE) as a nuisance.
    - [x] (c) **Into the thermometer** (built 2026-11-24, `fit_star_metallicity`, A47: first-order propagation, three
      fits a star, checked against Gauss–Hermite integration; study 46 `--metallicity`, A48: the colours at fixed A₀
      hardly care, but through the (T_eff, A₀) degeneracy assuming solar costs ~200 K at 4500 K for [Fe/H] −1 under a
      flat extinction prior and ~20 K under a dust map's: the dust prior protects T_eff; the fit always uses the star's
      own prior): [Fe/H] and its error into the joint fit (it moves the colour–T_eff relations and
      MARCS's corrections: tens of K per dex), the output a 3 × 3 covariance of (ℓ, τ, [Fe/H]) instead of (ℓ, τ) with
      [Fe/H] taken as exact.
    - [ ] (d) **Into the population fit** (T1.8): [Fe/H] latent with that error and the offset nuisance; the mass from
      isochrones conditioned on it (A31).
    - [ ] (e) **DR4**: a row of the register (`design/dr4_assumptions.md`) and a checklist step: DR4's metallicities and
      their own validation.
  - [ ] **T1.18 The DR4 campaign** (**added 2026-11-24**, your call: to build before December 2). Everything that waits
    for DR4 becomes a prepared run (a study with `run()`, its resources and its context), tested end to end on simulated
    DR4 files, and the runs are chained into one campaign Alexandre submits on the release day (autoslurm's campaigns,
    MULTI.1, or one run of chained stages until they exist). `design/dr4_checklist.md` is the list of what must happen;
    this task tracks, item by item, the run that does it and whether it is ready. **Changed 2026-12-01 (your call): the
    whole DR4 dataset is mirrored on rusty, so items 1–3 and 5's inputs come from the mirror, as Slurm jobs, not the
    archive**: study 102 (`dr4-mirror-v0`; `observations.gaia_mirror`, `tasks.dr4_mirror`: `mirror-check`,
    `mirror-extract`, `mirror-merge`, `mirror-scan-law`; `epochs-to-clean` reads its `.npz` batches; selection in DR4
    itself, study 50's query cuts and the pre-cut on DR4's columns, the DR3 counterpart kept for the thermometer;
    `tests/test_dr4_mirror.py` on a synthetic mirror in both epoch layouts), its paths given at plan time
    (`GAIA_DR4_MIRROR`); the reader's defaults (directory names, HEALPix-range file names, CSV/ECSV/FITS/Parquet) to
    check against the mirror's listing on December 2 (runbook D0); studies 81 and 82 kept as the fallback. The list so
    far, in order:
    1. the DR3 → DR4 source_ids of the December list (`dr3_neighbourhood`, `observations.source_identity`);
    2. DR4's epoch photometry for the list (DataLink, the sliced and resumable fetch; archive limits re-measured);
    3. DR4's parameters for the list: parallaxes, photometry, ŝ_G, the row counts, and its metallicities (GSP-Spec,
       GSP-Phot; T1.17);
    4. the final selection on DR4's own values (T1's domain), DR4's parallax zero point;
    5. the instrument fitted on DR4's quiet stars: jitter j(Ω, G, colour), outliers, the drift d(t) (T1.16; task `instrument-fit`,
       one job; **risk**: 10⁵–10⁶ quiet stars' epochs at 50 sources a call are some 20 000 anonymous DataLink calls, about
       200 logged in, or DR4's bulk epoch files; the reader writing the task's `.npz` is built, `quiet-epochs`);
    6. the dust priors on DR4's parallaxes (study 57's task on the DR4 list);
    7. the metallicities validated against APOGEE and GALAH (T1.17; task `metallicity-validation`, rehearsed by study
       61 on DR3's: ready once DR4's fetch writes the same columns);
    8. the thermometer on DR4's photometry with the metallicities: (ℓ, τ, [M/H]) and their covariance (T1.7, T1.17);
    9. the per-star stage on every star, the method T1.15 chooses, the LSP in (T1.13, T1.14b), with the posterior
       predictive checks (T1.15f);
    10. the population fit (T1.8) and the paper's first figures.
    Each item ready when its run plans offline, its bundle's resources are known, and a test runs it on simulated DR4
    files.
    **Readiness (2026-11-28, audit D6).** Every DR4 step runs on the cluster: the archive downloads on a login node (study 81's
    tables and scan law, study 82's epochs), everything else as Slurm jobs (study 82's `dr4-list-v0`, study 83's
    `dr4-campaign-v0`: 10 jobs, 252 array tasks at 10⁶ pre-cut stars, worst case 400 GPU-hours and ~90 CPU-hours
    besides the GPU tasks' cores; planned offline). Tested end to end on simulated DR4 (`tests/test_dr4_campaign.py`).

    | # | the run | built | missing | ready |
    |---|---|---|---|---|
    | 1 | DR3 → DR4 ids | study 81 `--fetch-list` (the list's DR3 selection joined through `dr3_neighbourhood`, login node); study 82 `dr4-list` (`dr4_table_of`) | DR4's names confirmed on the day (`--check`) | yes |
    | 2 | epochs | study 82 `--fetch-epochs list|quiet --part i --parts n` (login node), after the **DR4 pre-cut** (`precut_dr4`, in `dr4-list`); study 83 `clean-list`, `clean-quiet` (`epochs-to-clean --per-task 10`) | the archive's limits re-measured; how many parts the archive tolerates (Alexandre) | yes |
    | 3 | parameters | study 81: DR4's gaia_source and astrophysical_parameters in the list's query; `precut.npz`, read by every later stage | as 1 | yes |
    | 4 | final selection | `amortized.domain.T1`; the pre-cut on DR4's G and parallaxes; L and T_eff from the thermometer (study 83) | the cut as a run: ŝ_G from the tokens, with the NPE route (T1.19 (d)) | no |
    | 5 | instrument | study 81 `--count-quiet`, `--fetch-quiet` (3 × 10⁵ stars); study 83 `quiet`, `instrument` | — | yes |
    | 6 | dust priors | study 83 `dust`, `dust-summary` on the pre-cut stars, keyed by DR4 id, `--zero-point 0.0` stated | not run in the test (needs the maps) | yes |
    | 7 | metallicities | study 83 `metallicity` (study 61's catalogues, DR4's columns) | not run in the test (needs the catalogues) | yes |
    | 8 | thermometer | study 83 `infrared`, `thermometer` (50 shards), `thermo-summary`: (ℓ, τ, [Fe/H]) and covariances | DR4's passbands for the relations (DR3's magnitudes meanwhile: register B6) | yes |
    | 9 | per-star stage | study 83 `pilot` (`pilot-select`: 2000 stars in cells of G epochs (< 55, 55–94, ≥ 95; A62, WP12) × study 55's five S/N strata, 125 a cell, 150 for the rich), `stars`, `merge`; `star-stage --method npe-is --head --thermometer` (T1.19 (d) part 1, audit F5); the fallback ladder, `star-stage --fallback-from`, `star-merge --over-stage` (part 2, rung 1) | the whole of T1 (~1.6 × 10⁵ stars, ~13 000 GPU-hours on the grid) on the NPE route: the head checked on DR4's inputs (T1.19 (a)), K and the k̂ threshold from gold-v3, the fallback ladder's rung 2 for the stars rung 1 leaves, or the grid or the network-placed grid on the bright stars (part 2: an alias-seeded proposal, T or the grid, chosen by gold-v3's rich and bright cells; routing proposed in A54, 2026-11-30), its batched cost measured (H4); ~26 GB of draws at K = 4096 | pilot only |
    | 10 | population fit | task `population-fit --measurements --domain t1` (each star's covariance, audit B2; T1's cut on the measured (l̂, τ̂) and its probability, audit B3a) | a population sample (the staged first look's D4; a stratified pilot is not one); the cut on ŝ_G, which depends on y through the amplitude: kept, its selection to be modelled with α₁ from T1's own stars (audit B3b, study 86); study 50's ϖ/σ_ϖ > 2 on DR3's parallaxes | no |
  - [ ] **T1.19 Study 62's head against DR4's inputs, and the v2 stream** (**added 2026-11-26**, your call: the NPE is
    critical and takes days to train; audit, chapter "The NPE's training"). Study 62 (`template-head-lsp-gband-v0`) is
    training; its prior, parameters, G-only band, LSP and budget match the plan, its inputs do not all match DR4's:
    - [ ] (a) **The check at the 10⁶-step export**: on the validation shards filtered to T1's domain (`domain.select`), SBC
      ranks and NPE-IS's ESS and k̂ (`exact.check`) by S/N stratum, then the same stars perturbed one way at a time:
      white noise j = 0.5, 1, 2 × 10⁻³ folded into σ with 25 % scatter row to row (training's σ is one value a star,
      1.7–2.1 × 10⁻³, no jitter: A27's "errors that span the corrected ones" not met); the bad epochs' rows kept (training
      removes them from the truth; nothing finds them on DR4); ε = 0.02 (training fixes 0.005). No v2 if ν_c and Δν move by
      much less than their own widths and the ESS holds. Laptop or one GPU.
    - [ ] (b) **The v2 stream, built and tested meanwhile** (**built 2026-11-26**, its blends from (f)'s prior: preset `calibrated_v2`, the fitted jitter folded into the tokens' σ (`stream.tokens`), `training-set --domain`, `train-posterior --init-from`; `tests/test_stream_v2.py`; ψ kept, the blends marginalized as before): per-star jitter drawn log-uniform (10⁻⁴–3 × 10⁻³, study 63's
      range) added to the noise and folded into the σ token, σ scattered row to row (~25 %, A46) and mis-scaled per star;
      ψ kept as in v1 (DR4 gives it, (e)); the token shape kept, so a fine-tune can start from v1; `drop_bad_epoch_rows=False` unless a DR4 detector is built; ε drawn per star (0.001–0.03); a T1-domain
      held-out set (`training-set --domain`) and `probe_run` on the gold chains; optionally T1's middle S/N strata
      oversampled, the wide support kept (A18); `--init-from` to start from a checkpoint with a fresh optimizer.
    - [ ] (c) **The arms can read the head**: `importance_terms` on the seven-dimensional z (the LSP's three columns, the
      `LSPPrior` box; `CellEvaluator.likelihoods` takes them), and `select_stratified` drawing the head's tokens G-only with
      the LSP (today three bands, no LSP: out of distribution for this head). Needed before (c′.3), (c′.4) and T1.20.
    - [ ] (d) **NPE as a method of the stage** (**part 1 built 2026-11-29**, audit F5: `star-stage --method npe-is`, unguided NPE-IS with every draw stored, z in 7-D with log L, log q, log π; `exponent_fit` reads the draws (`draws_from_stage`, `Survey.from_stars`: cells, draws and mixtures in one survey); `population-fit` reads either; **part 2's ladder and rung 1 built 2026-11-29** (`star-stage --fallback-from F`: the flagged and failed stars of a merged file, or k̂ re-thresholded, read from their recorded file and row, rung 1 NPE-IS at K = 16 384; `star-merge --over-stage`; your call 2026-11-29: a ladder, not the grid, whose bias leans the same way on every star, A44, A51; **revised 2026-11-30** after gold-v3's scoring (A54, `978593b`): the grid ranks first, at least as precise per star as a two-run nested reference, below the references' resolution, so not certified; the grid and the network-placed grid are candidates for the bright stars and for rung 2, the routing proposed in A54 (guided network on the faint stars, the grid or the network-placed grid on the bright ones, the rest measured by the rehearsal v1 against V ≈ 10) and yours to decide; model book B11, design §2b); **left**: part 2's rung 2 (an alias-seeded hybrid, the network-placed grid in 7-D with alias kernels, the corrector T untilted, or the grid, scored on gold-v3's rich and bright cells first), nested sampling as the last resort, and T on a random sample of unflagged stars as the audit against a missed alias; part 3, tilted and guided NPE-IS with a pilot Λ̂; K and the k̂ threshold from gold-v3) (T1.14b; `star_stage.METHODS` is `("grid",)`): tokens from the instrument-
      applied G rows, the jitter folded into σ, the head loaded once a task, the proposal in seven dimensions, a stored form
      of the weighted draws (or their mixture in y = (log ν_max, log Δν)) and `exponent_fit`'s reader for it; for tilted and
      guided NPE-IS, the loop with the population fit (a pilot Λ̂). Needed by T1.21.
    - [x] (e) **ψ from DR4's `commanded_scan_law`** (**built 2026-11-26**: `observations.scan_law`, `gaia_epochs.attach_scan_angles`, `dr4_files.commanded_scan_law_columns`, register row A9; corrected 2026-11-26: DR4 gives the scan angle; draft data model §5.2,
      p. 504, the commanded attitude every 10 s, `theta` per field of view, `bjd_fov1`, `bjd_fov2`; the epoch table has no ψ
      column, and our reader joins nothing, so the stage drops the blend columns on DR4, audit A3): the reader joins each
      transit's time and field of view to `theta` and writes `psi`; a register row in `design/dr4_assumptions.md`; the same
      table simulated for `simulation/dr4_files`. Then the blend columns and the head's ψ input hold on DR4 as in training.
    - [ ] (f) **A physical prior for the blends** (**the prior and the simulator built 2026-11-26**: `simulation.blend_prior.BlendPrior`, drawn by the v2 stream, `BlendPrior.scale_mixture` the likelihood's nodes, `tests/test_blend_prior.py`, register row F5; **the mixture in the likelihood built 2026-12-01** (audit F6, your go): every path through `star_likelihood.fit_arrays` (the grid's `grid_evaluator`, NPE-IS, `amortized/exact`) takes a star's `BlendMixture`, each node in closed form from shared solves (`marginal_likelihood.marginal_nodes`) and with its own outlier EM (one shared EM overshot, study 101, lab notebook A68); `star-stage --blend-prior physical` builds each star's mixture (`star_stage.blend_mixture`, vectorized `scale_mixture`, the mass from `MASS_PRIOR`), stores it in the row and each node's offset with every cell and draw (`blend_delta`, `blend_reweighted`), and A_IPD; `fixed`, the default until your call (the mixture costs 2–3.5× an evaluation, and the rehearsal and gold sample ran with the single scale; DR4's campaign is planned from main), keeps τ = max(0.03, 0.3 A_IPD); `tests/test_blend_mixture.py`; **study 101 read 2026-12-01 (A68)**: on simulated stars the mixture removes a ~30-nat Occam penalty per unblended star, charges strong blends, leaves ν_c unchanged on the bulk, costs 3×; one star in 74 shows a step of tens of nats from the outlier EM changing fixed point (open question "Steps in the likelihood from the outlier EM"); the real-data comparison on the DR4 pilot carries the decision; **left**: the calibration of the star counts on Gaia's source densities, a download for your go; added 2026-11-26, your call: the blend's flux ratio cannot be drawn alike for every star; for a giant at log L 2.5–3.7 a companion carrying even 1 % of the light is rare). Today the simulator gives 5 % of stars a companion of flux ratio q uniform on 5–50 %, and the likelihood's columns a prior τ = max(0.03, 0.3 A_IPD), i.e. q ≈ 30 % for every star (B3: harmonics ≈ 0.1 q). Proposed (to decide): each star's p(q, ρ) from two populations, bound companions (the binary fraction and separations at the star's distance, the mass ratio, the companion's G luminosity from isochrones against the giant's ℓ, τ) and chance alignments (the density of sources ΔG ≤ 5 brighter-than-1 % around the star, by G and sky position); the simulator draws blends from it, and the likelihood marginalizes over it as a scale mixture of the blend columns' prior (no blend, and a few τ nodes from p(q): N(y; 0, C + τ_m² X Xᵀ), Woodbury reusing C⁻¹X), each node's evidence stored apart so its hyperparameters can be refitted with Λ (audit A1); the IPD diagnostics and DR4's `phot_g_scanangle_*` as data on it. The v2 head trains on the simulator's blends, so this precedes its submission.
  - [ ] **T1.20 The gold sample v1: the methods scored on the stage as it runs** (**added 2026-11-26**, your call; study
    70 v1; audit C1). Study 70 scores the arms on study 55's stars without the LSP, on ν_c in 0.012–5.8 µHz, with its
    budget's F̄ from the training prior's S/N mix and scoring densities of 0.05 dex; the stage runs the LSP in every star,
    ν_c in 0.003–23 µHz, up to three references. v1: the gold references and every arm with the stage's own settings
    (`star_stage` defaults, the LSP and its references, `X_RANGE`), F̄ and the shared gradient both from T1's S/N mix
    (study 71), the budget's model `exponent_fit`'s parameters (not the stand-in b₁, c₁), the scoring densities
    `exponent_fit`'s y | o at the rehearsal's Λ; the arms: the grid at the settled rule fixed to wait for its seeds (audit
    A2), NPE-IS, tilted and guided NPE-IS on study 62's head (T1.19 (c)); the error of the pointwise likelihood itself
    (Laplace in A, the outlier EM) bounded on a few stars against an exact integral. Decides T1.15 (g)'s method.
  - [ ] **T1.21 The rehearsal v1: the T1 chain under DR4's conditions** (**added 2026-11-26**, your call; study 66 v1;
    audit B2, B3, A3, D2, D4). Study 66 is a self-consistency check (homoscedastic errors shared by simulator and fit,
    stars uniform in true ℓ, no cut on observables, ψ and the bad epochs as the simulator knows them, the instrument
    planted). v1: simulated DR4 files through the real reader and the clean step; ψ through the reader's join (a simulated
    `commanded_scan_law` table); bad epochs kept; the instrument
    fitted on simulated quiet stars (`instrument-fit`); the population drawn with T1's luminosity function and S/N mix
    (study 71), cut on the measured ℓ, τ, G and ŝ_G (`domain.T1`); per-star (ℓ, τ, ζ) errors and covariances from the
    thermometer's error model; the population fit with them, and with a selection term (**built 2026-11-29**, audit
    B3a, B3c: `rehearsal-survey --t1`, `population-fit --domain t1`); the per-star stage in two arms,
    the grid and the NPE route (T1.19 (d)), on the same stars; arms of the check: selection term on and off, a metallicity
    offset by T_eff bin, blends unmodelled. Measures Λ's bias and coverage per route, the number the paper needs; the
    first DR4-shaped run of T1.18's items 4–10.
    **Built 2026-11-30** (study 66 v1, `studies/66_rehearsal_v1.py`, lab notebook A49; `4b3e640`, `0ef7531`): the survey
    as raw DR4 batches through study 83's campaign tasks (the drill), light curves richer than the template (model N 60 %,
    model P 20 %, OGLE-drawn LSPs; `simulation.richer_truths`), the quiet stars' planted instrument on the giants and the
    instrument fitted, the NPE route with rung 1, the LSP-capture flag (WP7), the fits with and without the selection
    term and with the contamination component, and a held-out predictive check on the network's test lune
    (`population_inference.predictive`). Three sizes: pilot (~100 drawn), law (~3 000), calibration (~40 000). **The
    pilot ran 2026-11-30**: its CPU stages and the NPE stage on rusty (65 stars, 9 flagged, ~15 A100-s a star), the
    merge failed on a ceph file lock in the capture flag's re-read (fixed, `0ef7531`), the rest run on the laptop.
    Not ticked: the law and calibration sizes to run, the grid arm left out (its cost), the route R2 calibrates to choose
    after studies 95 and 96.
  - [ ] **T1.22 The network retrained for DR4** (**added 2026-12-03**, your call, after the network's pilot, study 118,
    the DR4 book's "The network's pilot"). On DR4's bright pilot study 62's network (`template-head-lsp-gband-v0`) flagged
    94 % of 855 stars at 4 096 draws (the rehearsal's pilot: 20 %), a median of 10 effective draws (90), k̂ 2.8 (0.35): its
    proposals miss the likelihood: posterior less proposal log σ_L −2.3 dex and log Q −1.0 (the rehearsal's −0.4,
    +0.2), and DR4's bright stars have posteriors three times narrower in ν_max (0.33 dex against the rehearsal's 1.07), which
    the broad proposal covers less (28 % of its draws within two widths, against 44 %); the rehearsal's pilot, mostly faint
    stars, never tested bright ones. The weights stay exact; the route does not work. Rung 1 cancelled. Decided:
    - [x] (a) **The context without L and T_eff** (built 2026-12-03: `EncoderConfig(context="rows")`, the star token
      reads log n alone; the sky position out too, your call: the rows' Δt and ψ carry the sampling pattern, and the sky
      would let the network learn the simulator's sky-dependent blends and crowding; G out, each row's σ carries it;
      `band_flags=False`). The training prior draws θ without regard to the star and holds no
      scaling relation (`simulation.template_prior`: "Draws do not depend on the star yet"), so L and T_eff carry no
      information on θ in training; they were there from the project's early design, and to test the scaling relation
      they make no sense. On DR4 they are off the training's range besides (the pilot's L 100–1 300 L☉, T_eff to 4 600 K;
      training's 290–26 000 L☉, 3 250–4 290 K). Also out: BP−RP (a colour, to a network that reads G only) and the band
      flags in G-only networks (constant). Kept: the sky position (the sampling pattern), the number of rows; G open (each
      row's σ reaches the network already). **Time stays**: each row's Δt from the star's own first epoch, as Fourier
      features (sin, cos 2π f_j Δt), the only timescale information there is; the absolute start time t₀ was removed in
      A27 (2026-11-16) and stays out. Also kept: each row's asinh(y/σ), asinh(y/y₀), log₁₀ σ, its field of view and ψ (the
      likelihood's field-of-view offset and blend harmonics need them).
    - [x] (b) **The periodogram's peaks by default** (in study 119's recipe and the model book's table; the task's own
      default stays 0 so that older trainings resume unchanged) (k = 8, `--periodogram 8`, as study 95's variants; study 62's network
      had none).
    - [x] (c) **The training distribution changed** (built 2026-12-03 as `calibrated_v3`: the error curve × 0.15–1.2, rows'
      errors median 1.3 ppt, 5th percentile 0.47 (v2: 2.3, 1.2; DR4's pilot giants ~0.9); every star's instrumental ψ
      harmonics, `ScanFloor`, the quiet stars' mixture τ = 0/0.3/1/3/10 ppt at 0.703/0.229/0.061/0.005/0.002, beside the
      physical blend prior (no blend measured on the giants themselves: both DR4 runs used the fixed prior); the LSP
      prior's ranges kept, the σ_L gap read as the S/N's. **And the frequency range** (your call, 2026-12-03): T1's domain
      reaches log L 2.0, DR4's candidates' scaling ν_max to ~16 µHz (24–38 % above the prior's old 5.8 µHz core edge,
      measured S/N 1.4–2.2 there): ν_c's core from 0.5 d (`--period-min`, to the stage's 2 d⁻¹), the periodogram to
      2.4 d⁻¹ in 8192 points (`EncoderConfig.periodogram_max`, `periodogram_n`), 32 loaders. **And the LSP's edge** (your
      call, 2026-12-03; A61's T1.6L (f) done): 38 % of DR4's candidates have LSPs below the old 300 d edge under OGLE's
      scaling; the LSP's core now from 30 d with P_L ≥ clip(10/ν_c, 30, 1000 d). **The prior in one place** (your call):
      `stars/seismic_prior.py`, versions `t1-v1` (every earlier run, every task's default, reproduced exactly) and
      `t1-dr4`; the training (`--prior`) and the per-star stage (`star-stage --prior`: the grid's ranges, its LSP integral
      with log K per cell, NPE-IS's box with the edge, all normalized at each ν_c) read it; the model book's B7.3.) Planned
      before: *S/N*: the rows' errors down to DR4's bright stars
      (~0.3–0.5 ppt; the stream's are near 3 ppt, its error curve scaled by 0.5–2; log₁₀ σ is an input of every token).
      *The LSP*: its prior revisited (the proposals' σ_L 2.3 dex above the posteriors on DR4; core σ_L 10⁻⁴–0.5, P_L
      300–2 000 d, Q_L 1–30; the period's lower edge with ν_max, A61). *Blends*: the prior of `design/blend_prior_v2.md`
      (proposed), with the instrumental floor the quiet stars show (study 109: 4–12 % of 48 580 quiet stars want ψ harmonics
      of 0.3–1 ppt, more among faint stars and not more in dense sky, so the instrument's, not blends; the physical prior
      the v2 stream draws puts harmonics above 1 ppt in 0.1–1.4 % of giants).
    - [ ] (d) **Skipped** (your call, 2026-12-03: retrain directly). **First, the current network tested** (laptop, a few dozen DR4 stars): its proposals with the errors raised
      to ~3 ppt, with L and T_eff moved into training's range, and both: which closes the gap sets what (c) must fix first.
    - [ ] (e) **Both networks retrained** (study 119 built and planned 2026-12-03: 4 jobs, worst 48 A100-h and 1 590
      CPU-h, expected ~12 A100-h;
      the runbook's §D2c), the unguided (study 62's recipe) and the population-conditioned (study 95's
      `pop-seven-d`), past the loss's plateau (≥ 5 × 10⁵ steps), checked on a rehearsal of bright stars before DR4; then
      the network's pilot again, then the guided arm and its EM loop (study 115).
  - [ ] **T1.23 T_eff and [M/H] from the spectra: thermometer v4** (**added 2026-12-03**, your call: "RVS/XP temperature
    becomes the standard for the pipeline"). The labels (Andy Casey's χ² fits of model spectra to each star's RVS and XP
    spectra, with Gaia's colours and parallax; `dr4-rvsxp-labels-v0`) scatter by ~30 K against APOGEE in T1's band,
    three times less than our colours. Decided and built:
    - [x] (a) **The error model** (study 121, lab notebook A73): the T_eff scatter is 24–35 K in every bin and does not
      follow the reported error (pulls 2.9 at < 15 K reported, 0.7 at > 40 K): σ_T = 30 K for every star; [M/H]
      σ_φ = max(1.2 σ_rep, 0.03 dex); spiked or contaminated labels not used (`stars/spectral_labels.py`).
    - [x] (b) **The thermometer takes the spectra's T_eff alone** (`fit_star(teff_obs=)`, `spectral_teff`): the labels
      already used Gaia's colours, so T_eff is not multiplied by our G/BP/RP likelihood; the photometry gives A₀ and L at
      each T_eff (a cut); [M/H] from the labels before GSP-Spec; stars without usable labels keep the photometric fit
      (`teff_source`). The model book's B12 "With the spectra's T_eff".
    - [x] (c) **The scale's offset** registered (H3): the labels' scale is their synthetic grid's, between APOGEE's and
      GALAH's at the cool end; to carry as a population-level T_eff offset, or show the law insensitive.
    - [ ] (d) **Run v4** (`DR4_CAMPAIGN_STEP=thermometer-v4`, `dr4-thermometer-v4`; planned: 3 jobs, worst 769
      core-hours, the runbook's §D1b), then every reader moved to it: T1's band and domain (the candidate list, the next
      pilot), the blend prior's inputs, the EM loop's population centres, the population fit's covariances, the DR4 book.
  - [ ] **T1.24 The luminosity from K_s given the spectra: thermometer v5** (**added 2026-12-04**, your call: "let's get
    the extinction from the XP spectra"; "think from first principles"). v4's HR diagram had stripes and a 3 300 K wall
    (54 926 stars whose written T_eff was not the spectra's: no usable labels, or MARCS's holes at low log g moving T_eff);
    the labels give E(B − V) from the whole XP spectrum, fitted with T_eff. Decided and built:
    - [x] (a) **A₀'s error** (study 123, lab notebook A74): three independent estimates (the labels, APOGEE's infrared
      A_K, our dust map) and the three-cornered hat: the labels' 0.05 mag up to A₀ ≈ 2 (as reported), ~0.1 above;
      σ_A = max(3.1 σ_E,rep, 0.05 A₀) (`spectral_labels.A0_FRACTION`). The extinction law registered (H4).
    - [x] (b) **ℓ from K_s and the parallax**, no fit (`stars/label_luminosity.py`, task `thermometer-labels`): T_eff,
      log g, [M/H] and A₀ from the labels; G, BP, RP not used (the labels used them); MARCS's holes from the nearest
      log g (+0.03 mag); the 3 × 3 covariance propagated (K_s's single-epoch variability now in σ_ℓ); stars without
      usable labels status 7, out of T1. The model book's B14 "From the spectra's labels".
    - [x] (c) **The red clump** (study 123): chosen on the spectra, its half-width stays 0.075–0.08 dex at every A₀ with
      the spectra's A₀ (v3's: 0.07 → 0.11); v5 is v4 within ~0.01 dex. Open: its peak rises as the parallax falls
      (1.76 → 1.93 from > 1 to 0.2–0.3 mas): the zero point (C2) or the magnitude limit.
    - [ ] (d) **Run v5** (`DR4_CAMPAIGN_STEP=thermometer-v5`, `dr4-thermometer-v5`; 3 jobs, worst 1.2 core-hours,
      runbook §D1c): **done and read 2026-12-04** (2 620 679 fitted, 0 failed, 879 058 in T1's band, the HR diagram
      clean, study 123's clump on its own ℓ as predicted); left: every reader moved to it (instead of v4's (d)).
  - [ ] **T1.25 The giants' own white noise** (**added 2026-12-04**, your question: is the jitter the stars' own
    variability washing out signal the Harvey part should take?). Study 124, lab notebook A75:
    - [x] (a) **The pilots' 1 200 giants** (local): the pairs 1.8 h and 4.2 h apart in Gaia's two fields of view, the
      white noise extrapolated to zero lag: 0.6–1.3 ppt beyond the reported σ, at or above the applied jitter
      (40–80 % above below G 11). The jitter is the instrument's; it stays (`tasks/short_lag.py`).
    - [x] (b) **Every T1 candidate** (`dr4-short-lag-v0`, done 2026-12-04): 903 512 giants; the red giants' white noise
      1.5–9 × the jitter applied (no quiet star so red); the grid pilot's ν_max excess follows colour.
    - [x] (c) **The recalibration built** (your call): j = max(j₀ e^η, j_g(G, colour)) (`InstrumentFit.with_giants`,
      task `instrument-giants`, run `dr4-instrument-giants-v0`; the model book's B3).
    - [ ] (d) **Run the floor and refit**: v0 ran, but its table included DR4's held-out sky (your call: kept even from
      the noise model): **v1** (`dr4-instrument-giants-v1`, the table from v0's shards without it, refitted by sky
      fold) is the floor; then the grid pilot's red high-ν_max stars again with it, and the Kepler/TESS calibration on
      it (the proof that the missing noise moved ν_max).
    - [x] (e) **The calibrated error table built** (your call): each bin's per-epoch variance in cells of reported σ at
      zero lag, the line s σ² + j² per bin, cross-validated over the sky folds (`short-lag-errors`,
      `InstrumentFit.with_error_model`, `InstrumentModel.error_scale`; run `dr4-instrument-errors-v0` planned). Tests
      caught two biases on the way (each pair's own s² in the cell fit, +8 %; a star's offset from its few pairs in a
      cell, and from a median): fixed, the synthetic bin recovered to ±5 % in variance.
      Run: the line s σ² + j² fails the cross-validation (pulls 0.68–1.00): the noise is near proportional to σ, steeper
      in the tail; the floor model in use is right on average but 0.78 (quietest epochs) to 1.70 (noisiest 20 %). The
      noise curve per bin is coded; its per-epoch version needs each epoch's error kept with the pairs.
    - [ ] (f) **Experiment 1, is it the instrument?** j(0) by luminosity at fixed G and colour
      (`short-lag-luminosity`, run `dr4-short-lag-luminosity-v0` planned): no trend, the instrument's.
  - [ ] **T1.26 One-sided dips flagged** (**added 2026-12-04**, your worry: eclipses read as signal; "a flag for the clear
    outliers, so we can look at them later"). Study 125, lab notebook A76:
    - [x] (a) **The statistic and flag** (`observations/dips.py`, tasks `dip-flags`, `dip-flags-summary`): each epoch
      against the neighbouring visits' median, clear at n₋ ≥ 5, n₋ > 2 n₊, ρ ≥ 4; the mirror as the chance level. Pilots:
      1 clear, 5 candidates against the mirror's 3 and 9: no excess of eclipses.
    - [x] (b) **Every T1 candidate** (`dr4-dip-flags-v1`, done 2026-12-04, the held-out sky dropped): 188 clear against
      the mirror's 894, deeper and bluer than the mirror's; listed. Left: the clear stars looked at.
    - [x] (c) **Against each star's own model** (study 126, `star_inference/eclipse_test.py`, notebook A77): visits
      predicted from the others by the star's GP, a periodic box with a veto counting visits, shuffles of whole visits.
      The grid pilot's 293 stars: no eclipse.
  - [ ] **T1.27 One network for both: the null-population dropout** (**added 2026-12-04**, your call). The conditioned
    network trained with 15 % null populations (widths 30 dex, flat over the prior: its target the unconditioned
    posterior), so one network is both the unguided and the conditioned (`EncoderConfig.population_null`,
    `posterior.draw_training_population`, `star-stage --null-population`; the validation records each mode apart).
    - [x] (a) Built and tested; study 119 v1 planned (`network-dr4-v1`: 10⁶ steps in two chained stages, v0's library
      and validation; v0's validation was still falling at 5 × 10⁵).
    - [ ] (b) Train; score its two modes against v0's two networks on the same validation stars; then the NPE pilot and
      the EM loop on it.
  - [ ] **T1.28 One source of truth per concept** (**added 2026-12-05**, your call: "centralize concepts in modules (like
    we did for the prior), so that there is a single version of the truth"; design `design/single_source_of_truth.md`).
    The coherence audit's remaining items as a refactor: each concept in one module, every reader through it, every
    file recording the version it used and readers of two files checking they match. Moves first (no result changes),
    rewrites in separate commits. Split: R2's studies are the other session's, the rest this session's.
    - [x] (a) R1, the held-out sky: `validation/held_out_sky.py`; the tasks that measure or fit DR4 stars leave it out
      by default; the instrument fit takes the whole sky (decision 4, your call 2026-12-05).
    - [x] (b) R2, the current inputs (`studies/dr4_inputs.py`) and the input records in stage files, checked when
      two files are combined (a7b86a6, the move; 333c230, the rewrite).
    - [x] (c) R3, the noise model: one row variance (`InstrumentModel.noise_variance`) and one outlier component
      (`instrument_model`), for the likelihood, the tokens, the sheets, pilot-select and the instrument fit (the
      network's input mixture and the simulator's outliers kept apart on purpose). The fit of the noise itself (the
      residuals' shoulder, the drift by colour, the giants' sky pattern, where ε comes from) moved to T1.30 (your
      call 2026-12-07: "most of the audit is done").
    - [x] (d) R4, the prior finished: no copies of its ranges, the fits' amplitude prior from `seismic_prior`; every run
      names its version (`--prior`, no default).
    - [ ] (e) R5, the bad-time windows recorded in cleaned files; the quiet stars re-cleaned and the instrument refitted
      (a cluster run, planned in another session). Decision 5 accepted 2026-12-07: once that instrument exists, the
      stage refuses an instrument whose windows differ from its light curves' unless the run names the difference.
    - [x] (f) R6, T1's selection in one module (`stars/selection.py`): the band and the box by name, the copies
      removed (the move), then the band as every fit's default, `"none"` explicit and an empty name refused, the
      simulated surveys checked to cover the cut (the rewrite). Added 2026-12-08 (your call: "Do we have a central
      implementation for this selection function? We should").
  - [ ] **T1.29 Binarity, long secondary periods and missing modes** (**added 2026-12-05**, proposed; your call:
    "plan the study for binarity, this will involve fetching RVs"; design `design/binarity_and_modes.md`, study 129).
    Giants in close binaries can lose their stochastic modes (tides, activity), and LSPs may be binaries with a dusty
    companion: a selection bias for an S/N-selected sample, and a measurement. Labels from DR4's mirror (RV summary,
    orbits, flags, LPV and EB tables, epoch RVs); a sample chosen by label with matched controls, not by S/N; the stage
    on it; the amplitude against matched controls by binary class, R/a and period; LSP against RV periods.
    - [x] (a) Labels for T1 outside the held-out sky (`mirror-match`), after a one-cell cost check: done 2026-12-06
      (`dr4-binarity-labels-v0`; the orbit merge streamed and its long text stored ragged after three OOMs); quality
      flags v2 (`dr4-quality-flags-v2`: no colour, σ(A₀), RUWE, two peaks, resolved pair, RV method 2) and DR4's RV
      method (`dr4-rv-method-v0`; RV labels on single-transit velocities, G_RVS^ext ≤ 11); the DR4 book's "Quality
      flags, binaries and blends". Left: the resolved pairs' neighbours (separation, ΔG) before any pair leaves the law;
      the flag's RV bit to cover methods 0 and 5; the 48 grid-pilot stars outside v5's T1 list.
    - [ ] (a2) Orbit sanity and tidal labels (added 2026-12-06; your call: "add the ellipsoidal check"). For every DR4
      orbit star: (i) R/a from R (L, Teff) and a (P, the DR4 mass or 1.3 M☉ assumed); R/a > 1 marks the orbit
      unphysical and keeps it out of the labels (pilot star 6714776820035269888: P = 1.57 d, R ≈ 100 R☉ inside
      a ≈ 6 R☉, an LPV's RV jitter read as an SB1); (ii) the ellipsoidal check: Gaia G/BP/RP power at 2/P_orb after the
      slow trend is removed, its percentile in the periodogram and its amplitude, with Gaia's window aliases of 2/P_orb
      listed; detected in all three bands → label "tidally distorted", the class where suppressed modes are expected.
      Prototype on pilot star 4513840379929705600 (P = 25.14 d, R/a ≈ 0.5, near Roche-lobe filling): 2/P_orb in the
      top 0.2 % in G, BP and RP, ≈ 13 ppt peak to peak; no power at 1/P_orb, so its pilot ν_max on the orbital
      frequency (0.46 µHz) was a coincidence of a fit that never converged, not the orbit fitted. Then the
      ellipsoidal amplitude against (R/a)³ as a check of the R and the masses.
    - [ ] (b) The sample and its controls; the epoch RVs (the table's path on the mirror from Alexandre).
    - [ ] (c) The NPE stage on the sample (`pilot-select --source-ids`), the grid on a share.
    - [ ] (d) The RV analysis and Q1–Q3; the DR4 book's chapter; Kepler calibration if a deficit is found.
  - [ ] **T1.30 The path to a full run we trust: the noise fitted, checked, then a rehearsal** (**added 2026-12-06**,
    your call: "have we updated the noise model to include a noise scale? We should be fitting this on the data and
    then checking whether the noise model is calibrated, and then do a rehearsal"). Today the instrument applies the
    giants' floor (giants-v1); the per-bin line s σ² + j² failed its cross-validation (T1.25 (e)), and the within-star
    measurement on `dr4-short-lag-v2` (s ≈ 1.5–3.5 by bin, rising with colour; design `giants_noise_v2.md`) is scratch
    work, in no instrument file. The EM pilot on network-dr4-v1 (2026-12-06) runs on the old noise: a pilot, not the run.
    - [ ] (a) **Fit the noise on the data** (study 124b, local, the fetched v2 pairs: 879 048 stars, 26.4 M pairs):
      s(σ) or the noise curve per (G, colour) bin within stars, j by bin, field of view and scan angle, the outlier
      rate by G (one-sided by G, design decision 5); in `InstrumentFit`'s home (R3), not a second noise model.
      Planned in detail 2026-12-06 (your call: "plan the fits and the checks for the noise model with the scale s
      added and fitted"; `giants_noise_v2.md`, "The fits and checks with the scale s"): four nested forms M0 (s = 1)
      to M3 (s(σ), j by field and ψ), fits F1 (per bin, on half of each star's pairs split by visit), F2 (the
      stellar share against ℓ), F3 (smooth in G and colour); checks C1–C7 with pass criteria, among them C1
      (held-out z flat across within-star σ quantiles) and C2 (the single-epoch test: E[d_ab d_ac] = v_a for an epoch
      in both lags, no star model needed). **Built as one cluster campaign** 2026-12-06 (your call: "plan the jobs for
      the noise fits, all to be done on the cluster in a single campaign"): study 124 `STUDY124_RUN=noise-scale`,
      `dr4-noise-scale-v0`, fits, C1–C5, the candidate giants-v2 and C6 in 11 jobs (121 tasks, worst 20 A100-h,
      237 CPU-h); planned, to submit. Injections on the real pairs before submitting changed the estimator: j_i and b_i
      integrated over their populations (a fitted j_i per star biased s), offsets cross-fitted (a fitted offset put v
      8 % low), C5 on v(σ) (s and j trade within a bin); recovery within 3–7 %. Design note, "The campaign".
    - [ ] (b) **Check it is calibrated, on data the fit did not see**: fit on half of each star's pairs (split by
      transit), standardise the other half and the next-lag pairs, d/√(v₁+v₂), and require N(0, 1) by G, colour, σ
      quantile, scan angle and sky fold; the outlier rate's coverage; the pilot fits' predictive check (dr21).
    - [ ] (c) **Injection** (giants_noise_v2 step 4): simulated giants with granulation, oscillations, a known s, j
      and outlier mix through the same pairs and fit; s and j recovered, the star's signal not absorbed.
    - [ ] (d) **giants-v2**: the instrument file with its version and inputs, a `dr4_inputs.INSTRUMENTS` entry.
    - [ ] (e) **One last retraining, the noise range widened** (Alexandre, 2026-12-06: "stars in the bulge will be
      redder and likely noisier whatever we do ... better safe than sorry"; earlier the same day: the network is
      trained on a range of noise so that it runs under any reasonable noise model). The network reads each epoch's
      noise as an input; network-dr4-v1's v3 stream drew the reported errors 0.28–2.2 ppt (the curve × 0.15–1.2) and
      the jitter 0.1–3 ppt, log-uniform per star: a white noise of 0.34–3.7 ppt (99th percentile 3.2). The giants'
      measured white noise (their short-lag pairs, 711 276 stars outside the held-out sky) has its 99th and 99.9th
      percentiles at 3.5 and 6.8 ppt, 1.3 % of them above the training's 99th percentile; the inner Galaxy (16 % of
      them, redder: 39 % with BP − RP > 2.5 against 16 %) at 4.4 and 8.5 ppt, 2.4 % above; the reddest (BP − RP > 3.2,
      5 %) at 6.9 and 11.6 ppt, 15 % above. **Drawn log-normal, not log-uniform** (Alexandre, 2026-12-06: the training
      draws should follow the noise, not spread evenly over its range): the giants' noise is log-normal in its core
      (total: median 0.90 ppt, σ_ln 0.36; reported σ 0.52 ppt, 0.17; jitter 0.74 ppt, 0.47) with heavier tails (99.9th
      percentile 6.8 ppt against the core's 2.7). Proposed: each star's jitter log-normal, median 0.8 ppt, σ_ln 0.9
      (twice the giants'), and its error curve × a log-normal factor, median 0.30, σ_ln 0.35, both truncated to
      0.1–30 ppt: a training noise of 0.39–6.5 ppt from the 1st to the 99th percentile (99.9th: 12.9), 7 % of the
      draws above 3 ppt, 0.01 % of the giants beyond the training's 99.9th percentile, and 2.4 times the draws a
      log-uniform on 0.1–10 ppt would put near the giants' median. Trained once giants-v2 is accepted,
      on its noise form (each epoch's variance as giants-v2 gives it), so that the full run uses a network that has
      seen every noise it will meet; checked by an injection with giants-v2's noise before the pilot again (f). **Built 2026-12-07** (Alexandre: "work on the
      log normal noise draws, I'll submit those jobs tomorrow"): the v4 stream (`ChallengeConfig.calibrated_v4`,
      `self_challenge.truncated_lognormal`; v3's draws unchanged, frozen in `tests/test_stream_v4.py`), drawing
      0.41–6.6 ppt from the 1st to the 99th percentile, 13 ppt at the 99.9th, 7.6 % above 3 ppt; study 119's
      `network-dr4-v2` (v1's recipe, its own v4 validation set), planned. The network reads each epoch's total σ, so
      the stream holds for any noise model that gives one; giants-v2's verdict decides the stage's noise, not this. **On hold
      (2026-12-07, Alexandre: "let's hold off on retraining until we have settled the noise model")**: network-dr4-v2 is
      not submitted. The noise-scale campaign was rejected (DR4 book, "The giants' noise with the error scale fitted"),
      and the v4 stream's jitter and error-factor draws were sized on today's noise model; retrain once the noise model
      is settled and the draws checked against it.
    - [ ] (f) **The pilot again** (grid and NPE, giants-v2 and the new network) against Kepler/TESS (study 127) and
      the grid; the binaries and LPVs among the pilots (19 orbits, 121 LPVs of the 252 labelled) checked apart.
    - [ ] (g) **A rehearsal**: the whole chain on simulated T1 with giants-v2's noise injected (selection, per-star
      stage, EM, the law, the held-out check), the law recovered within its errors.
    - [ ] (h) **The full run**, on the frozen inputs (`dr4_inputs`: thermometer, quality flags v2, giants-v2, the
      network, the prior).
    - [ ] (i) **A σ-tied term for the day scale at G ≈ 11** (**added 2026-12-08**, your call: "plan the σ-tied term for
      the G≈11 day scale"). The prototype (`dr4-noise-parts-proto-v0`, DR4 book "What the prototype found") left one
      miscalibration: at G 11–11.6, pairs 0.3–3 d apart have held-out Var u up to 1.26 under our three parts (2.48
      renormalised). What we know: it goes away without the epochs of σ > 1 ppt, which come in runs of days (2.4× chance,
      ren08); it is the same for blue and red stars; there the noise grows ∝ σ with no floor (s ≈ 4.8). The stationary
      second kernel failed (degenerate), as it must for a noise that switches on with σ. Likely cause (DR4 book's literature
      draft, `literature_calibration.tex` § G ≈ 11): gates and window classes switch between G 11 and 12, chosen per
      transit from the Sky Mapper's on-board magnitude, which scatters by tenths of a magnitude; each configuration is
      calibrated apart, per day. A star near a threshold is read in one configuration on some transits and another on
      the rest, its flux stepping between them. Why the steps last days is the open point: a visit's transits share a
      scan angle (so perhaps a bias in the on-board magnitude), and the calibration units are solved per day.
      - [ ] (i.1) **Diagnostics first** (**(a)–(d) done 2026-12-07**, `sigma-term-diagnostics`, numbers `rsig`, rsg01, DR4
        book § "Why the excess peaks at about a day": a shared step within runs of large-σ epochs, ~10 d, mostly per star,
        sign changing between runs, more in the following field; (e) open, a cluster task) (laptop, minutes; quiet stars at G 10.8–11.8 in 0.1 mag steps, held-out sky out;
        study 124): (a) **level or scatter**: the residuals' covariance E[r_a r_b] against lag for pairs of large-σ
        epochs, mixed pairs and small-σ pairs. A positive covariance between large-σ epochs within a run means a step in
        level shared over the run; none means more scatter only. (b) **Per star or common in time**: do large-σ epochs of
        different stars fall on the same dates (a calendar-time event, to model as time windows like the common dimming)
        or independently (a per-star term)? (c) **What sets a run**: run lengths against Gaia's visit structure, the scan
        angle and the field of view; does the step's sign repeat within a star (one fixed offset per configuration) or
        change from run to run? (d) **Where**: the excess against G in 0.1 mag steps, to compare with the gate and window
        thresholds (Gate09/10 at G ≈ 11, WC0A/0B at 11.5). (e) **A configuration flag**: DR4's per-CCD
        `phot_ccd_proc_flags` (all 12 CCDs, every bit), `g_n_obs` and the saturation bit against σ on the raw rows of
        the pilots' stars: if a bit marks the configuration, the term uses the flag, not σ.
      - [ ] (i.2) **The candidate terms**, chosen by (i.1), each a term of the pair variance and of the star's covariance:
        - T1, **a slow noise switched on by σ**: c_i = g(σ_i) h(t_i), h a unit Ornstein–Uhlenbeck process (ℓ_d ~ days),
          g(σ) = κ_σ (σ/σ_ref)^γ or κ_σ max(0, σ − σ₀); Cov = D K D with D = diag g(σ), still quasiseparable (cost linear
          in the epochs), and in pairs Var(d) gains g_i² + g_j² − 2 g_i g_j e^{−τ/ℓ_d}. If (a) finds a level step.
        - T2, **an offset per configuration**: like the field offsets, a nuisance column per star for the epochs in
          the other configuration (flag from (e), or σ above a cut by G), prior width τ_c. If (c) finds the sign repeats
          within a star.
        - T3, **time windows**: if (b) finds the runs common in calendar time, the dates inflated or masked (as the common
          dimming), not a per-star term.
        - T0, **nothing new**: s(σ) already takes the scatter; if (a) finds no shared step, the day-scale bump is a
          sampling effect of the large-σ runs and MW's σ dependence alone is the fix (check: MW in place of s σ² + j² in
          the quiet stars' white part).
        `star_pairs` must return each epoch's σ (today only σ_i² + σ_j²).
      - [ ] (i.3) **The fit and its checks**: a cluster run (study 124, genx, sized by one timed task), G 10.8–11.8 in fine
        bins plus one bin each side as controls; on half the stars the parts with and without the new term, on the
        other half held-out Var u by lag, σ quartile and colour, and held-out log-likelihood; an injection of the term
        on real times and σ, recovered. **Go**: Var u at 0.3–3 d within 1 ± 0.1 at G 11–11.6 with the term, nothing
        worse in the control bins, held-out log-likelihood up; else T0 and the excess recorded as a known limit.
      - [ ] (i.4) **The giants**: the term is the instrument's, so it carries over from the quiet stars, fixed by G (and the
        flag, if any); check on the giants' pairs at 1.8–6 h by σ (their signal is too slow to matter there) and in the
        pilot fits' predictive check at G ≈ 11. Then into the likelihood (one more quasiseparable term, or one nuisance
        column) and the simulator, before the retraining (e).
  - [ ] **T1.31 The noise model's ablation: which effects matter, and at what S/N** (**added 2026-12-07**, your call, to
    plan after `dr4-noise-parts-proto-v0` is read: "an ablation test where we run an inference on injected spectrum,
    and on real data, with the various likelihood we have, with certain effects turned on/off, to see which ones are
    important for this kind of science ... so that we know not only which noise model is calibrated, but also how much
    precision is in fact needed, at various level of SNR"). T1.30 asks whether a noise model is calibrated (held-out
    z); this asks whether its calibration changes the science (ν_max, Δν, the amplitude, the detection), and where.
    **Expectation to test** (yours): at high S/N the calibration matters little; toward low S/N it matters more and more.
    **Refocused 2026-12-09** (your words: "now with the work that we've done I need us to refocus on our goal ... was that
    work even necessary, is the giants signal affected by these effects?"): the quiet stars' noise model is v5 (DR4 book,
    "The refit v5"), the ablation is the next step, and it starts with (0).
    - [ ] (0) **v5 as a per-star likelihood** (before any ablation arm; your worry: "a noise model which we can't
      evaluate as a likelihood ... our likelihood is a Student-t, not a gaussian"). v5 defines a covariance for every
      pair of a star's epochs, not only the variance of their differences, and each term is a valid covariance: s σ² +
      j² and the large-error white excess on the diagonal; the field offsets as two nuisance columns (prior τ_o², as
      `object_nuisance.fov_offsets`); the weeks term and the large-error shared term (per field, D K D) as exponential
      kernels; the drift as a Wiener process (an exponential with ℓ ≫ the mission, κ² = D ℓ; the star's mean column takes
      the constant); the early term as D K D with D = diag(a_p(t)). All quasiseparable, so S = K_signal + K_noise + XΛXᵀ
      keeps the present solver's linear cost. **The Student-t**: the pair fit's t was an estimator of the terms, robust
      to stars that differ in noise level and to outlier epochs, not the per-star distribution (`tail-sources`,
      2026-12-07: per star the tail left is mild, ν ≈ 10–25). So per star: a Gaussian with the noise covariance times a
      per-star scale λ, marginalised over a few nodes (as the jitter and the blend mixtures are), prior from the pair
      fits' ν, and the existing outlier mixture. (Corrected 2026-12-09: the pair fit's V is the Student-t's variance, not
      its scale, so the per-star scale is c λ, c = (ν − 2)/ν, of mean 1.)
      **Steps**: (i) the kernel in the per-star likelihood, with the switches of (a); (ii) **calibration on held-out
      quiet stars with the full per-star likelihood**: whitened residuals N(0, 1) by lag and G, and held-out
      log-likelihood of three versions (the pair terms plugged in; with the per-star λ; the terms refitted by the
      per-star likelihood itself over many stars); go if the plugged-in or λ version is calibrated, else refit; (iii)
      the simulator draws from the same covariance. Then the ablation.
      **Status 2026-12-09**: (i) done (`star_inference.instrument_kernel`, 5e101bf). (ii) the plugged-in and λ versions
      run (`dr4-noise-v5-calibrate-v0`): **no-go** (runbook): the scale prior was too wide by ν/(ν − 2) (my convention
      error), the typical star is quieter than the pairs' variance (median q 0.69–0.97), the stars' spread of noise levels
      is narrower than the pairs' ν implies (ν 7–17 against 4–9), and 0.1–1.4 % of the quiet stars are not quiet (q > 20).
      So the third version: the terms refitted by each star's own likelihood (`star_inference.noise_star_fit`, a
      multivariate Student-t per star with the mean integrated out, ν and an outlier class fitted, sandwich errors), run
      `dr4-noise-v5-star-v0` (study 124 `STUDY124_RUN=noise-v5-star`, 20 genx tasks, planned offline; its go/no-go in
      the study). It is T1.34 (1)'s first step.
    - [ ] (0b) **A first answer, nulls first**: no oscillation, noise drawn from v5 at the pilots' giants' times and σ,
      fitted with the template under L1 (white only) and under the full v5: how often the template finds a signal, and at
      which ν_c. v5's slow terms have corner frequencies of 0.02–0.5 µHz (ℓ_W 8–36 d, ℓ_E 4–100 d) and rms of
      0.3–2 ppt, where luminous giants' granulation and ν_max sit; the low-S/N bias of A66 may be partly this. Cheap (a
      laptop-timed cluster run), and it says whether the rest of the ablation is worth its cost.
    - [ ] (a) **The likelihoods, a nested ladder**, each a switch in the per-star likelihood:
      - L0 the reported errors alone, Var = σ²; L0′ the renormalised errors alone, σ² + a(G)²
        (`observations.gaia_renormalisation`). The two references, with no other term.
      - L1 the white part (the present s σ² + j², then MW, the free form in σ: DR4 book, "The calibration run");
        L2 + the field-of-view offsets (`object_nuisance.fov_offsets`); L3 + the slow instrumental kernel (κ, ℓ by G);
        L4 + the drift; **L5 + v5's early term; L6 + the large-error term at G 10.8–11.6 (revised 2026-12-09: the
        ladder follows v5)**; then each of the outlier mixture, the blend columns and the sky term η on and off one at a time
        on the fullest model, and the noise term the template carries for its own model error (A66).
      - **The outlier distribution** (added 2026-12-07, Alexandre: "do all models use the student-t instead of Cauchy, if
        we found it was better"): the per-star likelihood's Gaussian + ε Cauchy (A37, the instrument fit's too) against a
        Student-t throughout with ν from the pair fits (3.8–7.0 by G). The pair fits found the pair differences heavy-tailed
        throughout, but the two have never been compared in one likelihood (DP17, open). `tail-sources` (2026-12-07): the pooled tails are mostly stars differing from one another and outlier epochs; per epoch what is left is ν ≈ 10–25, so the arm is a Student-t of ν ≈ 15 per epoch.
    - [ ] (b) **Injections** on real DR4 epoch times and errors (giants' cadences), signals from the simulator (granulation
      and oscillations, known ν_max, Δν, A) **plus the noise drawn from the fullest model** (and from the quiet stars'
      own residuals as a model-free check), on a grid of S/N from below the per-star limit (S/N < 1) to the bright end;
      **nulls** (no oscillation, the same noise) in every S/N cell. Each likelihood of (a) on every star.
    - [ ] (c) **Real data**: the same likelihoods on the pilots' giants (grid pilot, NPE pilot), against Kepler/TESS where
      we have them (study 127) and against each other.
    - [ ] (d) **What we score, by S/N cell**: bias and scatter of ν_max (and Δν, A) against the truth, posterior coverage
      (SBC ranks), the detection rate on injections and the **false-detection rate on nulls**, and the evidence's
      calibration. A term "matters" at an S/N where switching it off moves bias or coverage beyond the per-star
      errors, or raises the false-detection rate; the result is the precision the noise model needs, by S/N, and the
      simplest likelihood that meets it.
    - [ ] (e) **Low S/N, with care** (your words: "our template seems really biased and tends to read physics where there
      is none"): at low S/N the template reads low-frequency power as an oscillation at a low ν_c (lab notebook A66;
      studies 93, 98), and recovery falls to zero below a threshold we have already found. The ablation reports the
      nulls first, below and around that threshold, with every likelihood: how much of the false signal each noise term
      removes or adds, and whether the threshold moves with the noise model. No star below it enters the per-star
      sample on the strength of a better noise model alone.
    - [ ] (f) **Cost**: a cluster run (study and `gaia-seismo-jobs plan`, sized by one timed task), the grid or NPE-IS as
      the inference (the network trained on one noise model cannot judge the others: the grid, or NPE-IS with the
      likelihood swapped, scores each likelihood on its own terms). Design note to write before building: the S/N
      grid, the star count per cell for the false-detection rate to be measured, and the go/no-go.
  - [ ] **T1.32 The method ladder: the inference tested piece by piece on simulated stars** (**added 2026-12-08**, your
    words: "I think it's time we go back to testing the method", then "write the testing ladder into a cluster
    campaign"; study 131). The EM pilot on DR4 ran every piece at once and could not say which was right. Each rung adds
    one piece to rungs already passed, on stars whose truth is known:
    - [ ] (1) **the per-star stage** (`ladder-sim-v0`, planned 2026-12-08): study 66 v1's chain at its law size (~2 000
      simulated DR4-like stars kept) with network-dr4-v1 unguided under t1-dr4, NPE-IS and rung 1; each star's posterior
      against its truth, by G and spectrum kind; the flagged share.
    - [ ] (2) **the population fit** (the same run): the law from the true y (exact per-star posteriors: the fit's and
      the selection term's own bias) and from the stage's draws; the pulls within ±2.
    - [ ] (3) **the EM loop with the network** (`ladder-em-v0`, built; planned after (1)–(2) are read): rounds 1–3 on
      rung 1's stars, each round's pulls and drift.
    - [ ] (4) **the noise model's ablation** (T1.31): not built; the likelihood's switches and the full noise model in
      the per-star likelihood first.
    Go/no-go of each rung fixed in study 131's docstring before the data. Then DR4 again (em-dr4-v2 runs meanwhile on
    the grid pilot's stars with the fixed flag).
  - [ ] **T1.33 A model for saturation** (**added 2026-12-09, deferred**: your words, "we need to test a model for
    saturation, this is something I want to do but now ... I need us to refocus on our goal"; after T1.31's first
    answer). The G ≈ 11 feature (held-out var u 1.1–1.3 at 0.3–3 d, G 10.8–12) is the CCDs' saturation correction (DR4
    book, "The gate and the saturation correction, read from the CCDs"); no noise term has removed it (v3r, v4r, v5r all
    leave it). Candidates: (1) correct the data with the adopted error-ratio relation b(r) = A max(0, 1 − (r₀/r)²)
    (`observations.saturation_offset.apply_form`; it removes about half of the day-scale covariance on one batch);
    (2) a per-epoch noise term tied to the error ratio r (a σ-switched slow term, T1.30 (i.2) T1); (3) transits rebuilt
    from the CCDs with the corrected CCDs out, for the stars brighter than G ≈ 12.4 (the per-CCD sample, once complete).
    Judged as v5 was: held-out var u at 0.3–3 d within 1 ± 0.1 at G 10.8–12, the control bins unchanged, injections.
    Whether it matters for the science is T1.31's question at G ≈ 11.
  - [ ] **T1.34 The noise model as one fit: shared instrument terms, smooth in G and colour, stars modelled** (**added
    2026-12-09**, your call: "it would be good to nail down the noise fitting pipeline and have a way to pin down its
    coefficients, ideally with some uncertainties ... maybe we should build a hierarchical model, perhaps that would allow
    us to fit an actual GP to the instrument instead of using a Student-t likelihood to remove the star signal leaking
    in ... for a paper that discusses this noise model ... we would need a coherent strategy and a defensible way to claim
    we see instrument effects and can distinguish them from the stars"). Design: `design/noise_pipeline.md` (the
    pipeline as it runs, which stars calibrate which term, the instrument-vs-stars tests, the proposal). Likely its own
    paper, after T1's. Steps:
    - [ ] (1) **The per-star fit, per G bin** (built 2026-12-09: `star_inference.noise_star_fit`; run
      `dr4-noise-v5-star-v0`, = T1.31 (0) (ii)'s third version). Go/no-go in study 124's `noise_v5_star_run`.
      v0 read 2026-12-09: no-go with a diagnosis (the method passes its injections and beats the pair θ, but the stars
      differ in white noise: a second, noisier group in 5 bins). **v1 built 2026-12-09** (your word: "Yes, build v1"):
      each star its own white level, ln ω_k ~ N(−τ_W²/2, τ_W²) by 8 Gauss–Hermite nodes, λ_k and the outlier class on
      top, the PIT of the log density by Monte Carlo; `noise-v5-star-fit --white-spread --start-run`; run
      `dr4-noise-v5-star-v1` (study 124's `noise_v5_star_v1_run`, started at v0's fit), planned offline. Then: each
      star's ω̄_k against its distance from the G thresholds, M_G and the scan angle.
    - [ ] (2) **Coefficients smooth in (G, observed colour)**, one fit over all quiet stars, the known steps as breaks;
      posterior bands per coefficient.
    - [ ] (3) **Stars modelled, not removed: the instrument fitted jointly with the giants' signals** (the plan since
      2026-12-10, after T1.35 (2)'s calibrate-then-plug-in; `design/noise_pipeline.md` §6a: θ's prior from the quiet
      stars, the colour slopes freed by the giants, told from the stars by the calendar (the cross-star common mode)
      and the dust split (observed vs intrinsic colour), validated by injections): a signal kernel per star with a population prior in luminosity and colour;
      the low-luminosity giants and redder stars join the calibration; the slow terms tested by star type and colour.
    - [ ] (4) **A cross-star common mode** as an explicit alternative (stars in the same scan): the drift's cleanest
      instrument test.
    - [ ] (5) **The claims as figures**: observed vs intrinsic colour for every term, star type at fixed G and colour,
      the mission's calendar, the brightness steps, the common mode, held-out PIT and injections per cell.
    (2)–(4) move to JAX on one GPU once the CPU version settles the model; the pair fit stays as a start and a check.
    T1.31's ablation runs on (1)'s v5 meanwhile.
  - [ ] **T1.35 The next DR4 pilot, and the tests that gate it** (**added 2026-12-10**, your words: "we need to think
    about what the next pilot is going to look like, and what we still need to test before it", then "Yes, write it
    up"). Why: the grid pilot (`dr4-grid-pilot-v0`) shows no trend against the spectra's expected ν_max (Spearman 0.06,
    244 stars): about a fifth of its stars sit at t1-dr4's top edge (period 0.5 d, 23 µHz) or its bottom, it ran on the
    old noise (before floor v1), and 242 of 244 fits stopped at the time budget, none settled. The Kepler/TESS run
    (`kepler-tess-calibration-v1`) is calibrated below 1 µHz, 0.15 dex low at 1–3 µHz and confidently wrong above 3 µHz
    (−0.38 and −0.81 dex, 22–40 % covered), but where its posteriors are narrow (half-width < 0.1 dex, 17 stars) it
    tracks the catalogues to 0.07 dex (Spearman 0.81). T1's expected ν_max is 0.3–5 µHz (10th–90th percentile), so the
    top fifth of T1 is in the range we cannot yet trust. DR4 book § "Along the branch" (lgc02, lgc03).
    - **The pilot must show:** (i) calibration on Kepler/TESS across 0.1–5 µHz; (ii) a trend of measured against
      expected ν_max along the branch, with no pile-up at the prior's edges (and so the comparison with Hon et al.
      2026, Science goal); (iii) production behaviour: fits that finish within budget, under 20 % flagged.
    - **The pilot (proposed):** ~500 stars chosen for those questions, not by S/N: the 210 Kepler/TESS stars again plus
      Yu's below 3 µHz where available; the grid pilot's 300 stars (before/after); optionally 100–200 T1 stars spread
      evenly in the spectra's log g 0.3–2. **Two arms on the same stars** (your words, 2026-12-10: "we should also
      have the grid method in the pilot, that allows us to run it before we have a trained network"): the grid on
      every star, which needs no network and so can run as soon as (1)–(4) pass; network v2 with importance weights
      (the production route) added when it is trained, scored star by star against the grid; the settled noise, the giants' floor built as DR4's chain builds
      it, thermometer v5, the spectra's log g as the plots' reference (`study_support.spectra_expected_numax`).
    - **Go/no-go, fixed before the data:** Kepler/TESS bias within ±0.1 dex and 60–75 % covered in every ν_max bin up
      to 5 µHz; under 5 % of stars within 0.1 dex of a prior edge; on the grid pilot's stars a positive,
      significant trend of measured against expected ν_max. Grid arm: over 90 % of stars settled within the budget
      (5). Network arm: under 20 % flagged, and the kept stars' ν_max within 1σ of the grid's for over 68 %.
    - **Before it, in order:**
      - [ ] (1) **The noise without the hot stars** (now part of (2) (g), 2026-12-10): the per-star noise fit (T1.34 (1), `dr4-noise-v5-star-v1`) again on
        quiet stars below the hot-star cut (study 124 `hot_cut`: the spectra's T_eff < 6 200 K with labels; the giants
        are all below 5 500 K, so the instrument is calibrated on cool quiet stars). Read 2026-12-10 (`noise-v1-hot-stars`,
        vsh01–06, `vsh`): the cut removes 29 % of the fit sample but only half the group (share 6.9 → 5.0 %); the rest
        is cooler, among them active subgiants (5 100–5 400 K, log g 3.3–3.8, 15–19 % noisy, variability over days). So expect the group to
        shrink, not vanish; a log g bound for the subgiants is the next lever. Go: one white-level group left, PIT and
        var z pass; if not, the second white level stays as a class. **The rest is mostly G ≈ 13** (DR4 book
        § sec:drb_g13, vsr01–03): after the cut the group is 1 % at G 10.8–12.5 and 15 % at 12.95–13.0, and light curves
        just below 13 split into two levels (a minority ~9 % of epochs ~3 ppt fainter, 74 % of them in field 1): the
        readout step, per transit. **DR4 labels it**: `transit_acq_flags` bit 4 (the fainter AF window class) is on
        in 3 / 11 / 42 / 91 % of transits at G 12.7–12.8 / 12.8–12.9 / 12.9–13.0 / 13.0–13.1, and those transits read
        1.0–1.7 ppt fainter (`dr4-transit-flags-v0`). So: keep bit 4 per epoch in the cleaned files
        (`observations.gaia_epochs`; **done in the code 2026-12-10**: the row column `af_window` = bits 4–6, kept by
        the clean-up, `QuietStars.window`, the quiet epochs' `window`; register A10; files cleaned before lack it, so
        `epochs-to-clean` on the quiet sample and `quiet-epochs` must be rerun: `dr4-quiet-window-v1`, planned 2026-12-10) and put a column 1[fainter window] with offset δ(G, field) in
        the nuisance matrix X, in the quiet refit and in the giants' likelihood; until then, split the G bins at 12.85
        and 13.0. **Both built 2026-12-10**: the quiet refit's (`noise_star_fit` v2, flat) and the giants' (your words:
        "Add the window column to the giants' likelihood": `object_nuisance.window_offsets` per band, prior 10 ppt,
        from `Epochs.window`, which the reader fills from `af_window`; `star-stage` refuses DR4 files without it,
        `--allow-no-window` to override). **Still to do: the giants' light curves cleaned again with the window**
        (the pilots' files and the giants' clean batches predate it), a cluster run as `dr4-quiet-window-v1` was. Planned 2026-12-10 ("Yes, plan it"): `dr4-clean-window-v0` (study 83, `DR4_CAMPAIGN_STEP=clean-window`; the campaign's `clean-list` alone, 43 genx tasks, worst 43 CPU-h; `dr4_inputs.CLEAN["window-v0"]`, CURRENT once read); the pilot redrawn from it is the next per-star run's decision. 10 % of T1's targets are at G 12.85–13.0.
      - [ ] (2) **One noise model, everywhere** (rewritten 2026-12-10, your words: "Can we just use one noise model,
        and fit all its component", then "Yes, rewrite it and start with (e)"). **The audit (2026-12-10, the
        pipeline-audit session): no science target receives v5.** The stage (grid and NPE-IS), the stream, the ladder
        and the population fit run on `giants-v1`: white s σ² + j² with s = 1 and j = max(j₀e^η, j_g), bright-v0's
        30-day drift, Cauchy outliers; v5 was fitted on the quiet stars around another drift with its own s and j. The
        fix is not to reconcile the forms but to keep one: **v5's**, in every place the noise appears (the quiet fits,
        the stage's likelihood, the stream, the ladder), its θ from one fit, read from one table. The audit's (a) one
        drift and (b) one white form then hold by construction. `dr4-instrument-giants-v2` (the giants' white-noise
        curves with the 1-day drift; done 2026-12-10, fold pull widths 0.915, 0.69–0.99, the top σ cell 0.71) is
        **dropped**: a third white form, never `CURRENT`. Its `with_drift` stays (the one model needs v5's drift in
        the stage). Order: the plumbing on today's quiet-star v5 θ first, the fit last, so the fit writes the table the
        plumbing reads:
        - [ ] (e) **v5 in the stage's likelihood.** Each star's covariance λ (C_white + C_corr) + K_signal + XΛXᵀ:
          C_white = s σ² + j² + a² b on the diagonal, C_corr the weeks, drift, early and large-error terms
          (`instrument_kernel.noise_kernel`, quasiseparable, so the cost stays linear), the second field's offset a
          nuisance column of prior 2τ_o², the drift v5 was fitted around subtracted (`dr4-quiet-refit-v2/unflagged`'s),
          the outlier mixture's EM unchanged (it needs only S⁻¹, not a diagonal S). In `MultibandSolver`, which all three
          paths build (`StarData`, `batched_evidence` for the grid, `amortized.exact` for NPE-IS); G band only (v5 was
          fitted on G; T1's first run is G only; other bands raise). Then **a per-star noise level** λ, a scale mixture
          over `instrument_kernel.scale_nodes` (prior c Inv-Gamma(ν/2, ν/2), mean 1), so a giant noisier than its cell
          does not read its excess as signal. Checks: equal to `instrument_kernel.loglike` on a quiet star and to a
          dense covariance with a signal; the three paths agree on one star.
        - [x] (f) **The stream and the ladder plant v5**: the stream (v4) plants diagonal noise only, the ladder
          (`quiet_stars.py`) the stage's own form, so neither can show v5's bias; both draw from v5's covariance
          (`noise_parts.simulate_v3` takes v5 θ), and network v2 trains on that stream. **Done 2026-12-11** (your
          words: "Yes, start (f)"): `instrument_kernel.draw_noise` (the stage's own covariance, λ from its prior, the
          drift as its random walk); `ChallengeConfig.noise_table` plants it in `draw_challenge` (G only; no jitter,
          field offset or drift of the simulator's own), preset `calibrated_v5`, tokens' σ the white part at the bin;
          `rehearsal-survey --noise-table` (the giants; the quiet stars keep the instrument's), read back by
          `star-stage --noise-table D --noise-drift none`; `train-posterior --noise-table` (with `calibrated_v5`,
          `--g-only`). Network v2's validation stage must be drawn the same way (its plan). Not planted: saturation
          offsets (no generative model; v4's K_sat would give one).
        - [x] (c) **θ to a star**: a cell's θ to each giant, step-aware in G (θ is not smooth: ℓ_E ~100 d, 4 d at G
          12–12.9; κ_W doubles at G 13; ℓ_r at its 300 d bound), with the table's format fixed by (e). **Done
          2026-12-11** (your words: "Adopt v3, plan v4"): `star_inference.noise_table` (θ of the star's G bin from the
          per-star fit's stage directories, later runs replacing bins; the drift checked), `star-stage --noise-table
          --noise-drift` in the grid and NPE-IS paths, `numax-profile --noise-table` (its `theta_for` gone);
          `dr4_inputs.NOISE["star-v3"]` (v3 with r1's bins 6, 9) CURRENT.
        - [x] (e′) **v3's saturation column and r > 3 cut in the stage** (2026-12-11): `object_nuisance.saturation_rows`,
          `saturation_offsets` (prior 10 ppt), in `evidence_pipeline.star_data` with the one noise model, so in all
          three paths; the per-star white level ω and the stars' outlier class not adopted (+0.01 nat a star; the
          giants keep their per-epoch outliers). On 200 pilot giants the cut drops 10 % of rows at G 10.8–12 (the
          quiet stars' 9.5 %), 2–4 % elsewhere. NPE-IS not run on the laptop (no head here; its likelihood is
          tested equal to the others).
        - [ ] (g) **The fit, by each star's GP likelihood, on cool stars** (rewritten 2026-12-10, your words: "make sure
          we marginalize over the star signal when we fit the instrument", then "Yes, cool stars only"; takes in (1)).
          Not pair fits: the quiet stars fitted with the same Gaussian likelihood the stage uses ((e)), the per-star fit
          `noise_star_fit` (T1.34), since the pair θ is not a per-star likelihood's (`dr4-noise-v5-calibrate-v0`: the
          typical star quieter, the stars' scale spread ν 7–17 against the pairs' 4–9; `-star-v0`: the per-star fit
          beats the pair θ held out in every bin). On **cool quiet stars only** (`hot_cut`, the spectra's T_eff < 6 200
          K; the giants are all below 5 500 K), with the AF window class as a nuisance column (`dr4-quiet-window-v1`'s
          epochs) and the G bins split at 12.85 and 13.0. Each star's own freedom, marginalised, whatever survives the
          held-out PIT and var z: λ, a second white level as a class (v1's two groups), and the stars' own activity.
          **Granulation is not the excess** (laptop check 2026-12-10, runbook): σ_gran ~0.1 ppt at ~15–20 min, under
          6 % of the group's excess and uncorrelated with it; the activity left after the cut is the cool active
          subgiants' (5 100–5 400 K, log g 3.3–3.8, variability over days), so the activity term, if any, is a Harvey
          (SHO, Q = 1/√2) at days. Every v5 term fitted, around one drift file; writes the table (c) reads; adopted
          after the ladder (f) passes on it.
        Already consistent (no change): relative flux, TCB days since 2010.0 for `EARLY_EDGES`, DR4's field labels, the
        drift's constant part in the mean column, the kernel against `pair_variance`, c = (ν − 2)/ν and E[λ] = 1.
        Open (yours): a white early level for the few early cells under 3 d (1.16–1.34 at G 10.8–11.25 and 12.5–13.0).
      - [ ] (3) **The ladder with the floor** (T1.32): `ladder-sim-v3`, the giants' instrument built from the simulated
        giants (`instrument-giants --table`); go: under 20 % flagged, rung 1 still passing. Then rung 2 with the truth
        taken from the table (the stale-truth parameters), then rung 3 (`ladder-em-v0`).
      - [ ] (4) **Why we read low above 3 µHz** (alongside (1)–(3)): on a few Kepler/TESS stars with catalogue ν_max
        3–20 µHz, the likelihood profiled along ν_max with the current noise: does it peak at the truth (then the
        fit or its budget missed it) or prefer low values (a missing noise term, or Gaia's sampling)? With it, a few
        of the grid pilot's stars at the 23 µHz edge refitted on the current noise. Fallback if it is the
        likelihood: T1 restricted to expected ν_max below about 3 µHz for the first paper.
        **Built 2026-12-11** (your words: "Profile above 3 µHz"): study 132 (`numax-profile-v0`; `star_inference.numax_profile`,
        task `numax-profile`): 14 of the calibration run's stars, five arms (giants-v1, v5, each with the LSP at φ̄, and a twin
        at the catalogue's ν_max), the go/no-go in the study docstring; 1 GPU job, worst 4 GPU-h. Found on the way: 9 % of the
        cleaned giants carry a transit twice (runbook); **decided 2026-12-11**: the reader keeps the smaller error (rule 6).
        **Read 2026-12-11**: a plateau above 3 µHz for stars and twins alike; the twins unbiased (median 0.00 dex), the
        stars low (−0.71). **v1 planned 2026-12-11** (your words: "Yes, plan it"): `numax-profile-v1`, the same stars on
        v3's θ and on v5's colour arm (κ_W by BP − RP), to submit after v5's read; go if the stars' median moves to
        within 0.2 dex of the twins'.
      - [ ] (5) **The grid's budget**: 242 of 244 grid-pilot stars stopped at 30 min and none settled. On ~10 pilot
        stars with the current noise (one timed on the laptop first, then a small cluster check), the grid run to
        settling: the time it needs, and how far ν_max's posterior at 30 min is from the settled one. Sets the
        pilot's per-star budget and its cost (at 30 min a star, ~500 stars is ~250 A100-h worst).
      - [ ] (6) **The pilot's grid arm** built and planned after (1)–(5).
      - [ ] (7) **Network v2** (`network-dr4-v2`, on hold): trained on the noise of (1)–(2), validated on
        `ladder-sim-v3`'s survey; then the pilot's network arm on the same stars. Does not gate (6).
    - **Open decisions (yours):** the white early level, (a)'s drift and (b)'s white form (2); the log-g-spread stars in the pilot.
  - [ ] **T1.7g The thermometer's inputs tested** (**added 2026-11-25**, your call, after a collaborator's concern). 2MASS
    observed once (1998–2001) while Gaia's magnitudes are 2014–2020 means: every G − K_s colour mixes a mean with a
    snapshot at an unknown phase, and L comes from K_s; the thermometer carries it as a provisional variance (v_x r)², never
    checked. XP-based temperatures were set aside as untested among the coolest giants (GSP-Phot abstains on most of them;
    A34), not as shown wrong. A study: (1) configurations: six bands with 2MASS (today), Gaia alone (G, BP, RP, the dust
    prior), Gaia with saturation-corrected WISE (contemporaneous with Gaia), an XP catalogue's T_eff (Zhang, Green & Rix
    2023); (2) synthetic variable giants with a known T_eff and a planted single-epoch K_s, to test the variability term and
    what dropping 2MASS costs; (3) DR3's giants in T1's domain against APOGEE's T_eff (the file on rusty, study 61), split by
    amplitude: does the 2MASS-based T_eff degrade for the more variable stars, is the XP catalogue biased for cool giants.
    On DR4: the simultaneous BP and RP epochs and XP spectra, averaged over the seismic epochs, as further configurations.
    Downloads (the XP catalogue, WISE) need your go: study 67 fetches both by CDS XMatch (`--check` first: the VizieR
    table names unverified, CDS unreachable from the laptop on 2026-11-25); the analysis still to build.
  - [ ] **T1.7 Luminosities and temperatures** (C2; **designed 2026-11-20, revised 2026-11-21, lab notebook A34; background
    from first principles in A38**): L from the 2MASS K_s band, the parallax (zero point corrected) and a bolometric
    correction BC_K; T_eff and the extinction A₀ **fitted together** per star from G, BP, RP, J, H, K_s (colour–T_eff
    relations from the infrared-flux method, synthetic photometry below ~3900 K; per-band extinction from each star's
    spectrum) with a **3D dust map as the prior on A₀** (Bayestar19, Edenhofer 2024); each star's (ℓ, τ) with its 2 × 2
    covariance into the population fit. **RJCE is no longer the source** (2026-11-21): saturated W2 is biased (H − W2 up
    by 0.40 mag at W2 3–4.5, at fixed colour and luminosity; W2 saturated for 14 % of T1-like giants at log L 2.5–3,
    50 % at 3–3.5, 88 % above). **Decided 2026-11-21: the first version uses the map and the six bands only; W2 (usable
    for ~31 % of T1-like giants, mostly distant ones) validates the map** (fit's A_K against RJCE's by distance, latitude,
    map) and joins the fit only if the check shows the map biased. For K giants dust and cooling are nearly degenerate in
    the colours (A38), so the map carries the dust there. DR3's GSP-Phot and FLAME are cross-checks only. The simulator
    draws ℓ_obs, τ_obs from this per-star error model. **Study 42 done 2026-11-21**: the bright AllWISE catalogue (with
    2MASS) staged on ceph, 96 blocks (`infrared-catalogue-v0`, streamed by hand on a login node); the DR3 sample matched
    by a job (`42_infrared_match_dr3.py`, `infrared-match-dr3-v0`: 98.7 % matched, median 0.07″; 2MASS complete).
    Next, towards E7:
    - [ ] Stage the inputs (downloads, each with Alexandre's go): done 2026-11-22 for the colour–T_eff relations
      (Mucciarelli et al. 2021; GHB09's J − K_s), MARCS synthetic photometry and BCs (Casagrande & VandenBerg's grid,
      `data/bc_marcs`) and the parallax zero point (`gaiadr3_zeropoint`); still to come: the 3D dust maps (the southern
      sky beyond 1.25 kpc to choose) and APOGEE for the temperature check.
    - [x] Build the thermometer (per-star joint fit of T_eff, A₀ on a grid with the map prior → ℓ, τ, covariance): done
      2026-11-22 (`stars.thermometer`, `stars.synthetic_photometry`, `stars.colour_temperature`; A34 "The thermometer,
      built"; injection and recovery calibrated); floors, variability ratios and taper provisional.
    - [ ] A rough version with margins for T1's selection on December 2 (the star list for the grid run): study 50
      built 2026-11-23 (`50_december_list.py`); the fetch before the archive closes (2026-11-25 12:00 CET), then
      the refinement and the dust prior on it.
    - [ ] A34.7's checks on DR3's sample (high latitude; the map against RJCE where W2 is usable; T_eff against APOGEE and
      GSP-Phot; injection and recovery), as a study with a notebook chapter.
    - [ ] The simulator's per-star error model from the same code, for E7.
  - [ ] **T1.8 E6**, the population fit on simulated surveys, Λ = the relations ν_max(L, T_eff) (and Δν) with their
    scatter, the selection of T1.1, the drift learned beside Λ (study 28 first), the debiasing by the exact subsample.
    **Designed 2026-11-18 (lab notebook A31, proposed):** the relations in their premises' variables with free exponents
    and a metallicity term, log ν_max = c + a_g log g + b τ + γ [Fe/H] and log Δν = c + a_ρ log ρ̄ + b τ + γ [Fe/H]
    (+ curvature above the tip), g and ρ̄ from M, L and T_eff, priors broad about the textbook values (decided
    2026-11-18: mass and luminosity tied through g and ρ̄, not a free mass exponent, which only the few anchors could
    measure, nor a fixed one, which would assume the scaling with g under test);
    [Fe/H] a latent with its measurement; the mass from MIST isochrones, p(m | ℓ, τ, [Fe/H]) with nuisances for their
    errors (in the forecast's population log M moves 0.36 dex per dex of [Fe/H] at fixed L and T_eff: a mass model that
    ignores it fakes a metallicity term of that size); the anchors for the zero points and to test the tie; the amplitude relation in
    Λ (the selection depends on it); each star's term from its samples, the selection by injections, Λ by NUTS. E6's
    surveys from the forecast's Galaxy with non-textbook truths (and the tie broken), anchors and isochrone sets varied.
    **The fit by NUTS designed 2026-11-20 (lab notebook A35, proposed)**: NUTS on Λ alone (~40 parameters), every
    per-star latent integrated out first (closed form, and a 7-node Gauss–Hermite quadrature in the gravity, split at the
    break, for the broken law); a free population density for the latents; each star's selection probability by a
    quadrature over a table from injections; 4 chains × (1000 + 1000), ~2.5 × 10⁵ gradients at 10–30 ms each on one
    A100: ~1–2 GPU-hours a fit; E6's 100 surveys and the variants ~50–130 GPU-hours in all.
    Kepler's giants in the same fit through their catalogue ν_max and Δν (no light curves refitted; decided 2026-11-18),
    with a catalogue offset measured on the stars both missions observed. The relation is broken at the edge of
    Kepler's regime (ν_max ≈ 1–2 µHz) and continuous there: Kepler fixes its value at the break and its slope above;
    Gaia alone its slope, curvature, temperature and metallicity terms below (the result), so Kepler calibrates without
    setting the slope; Kepler's own giants below the break measure the offset and check Gaia's slope, not the law. Open: the law's form above the tip; the metallicity
    catalogue; the mass model's nuisances; the Kepler catalogue.
    - [ ] **T1.8a The Kepler overlap** (before E6): the Kepler giant catalogues (ν_max, Δν, errors; the luminous ones
      down to and below 1 µHz), cross-matched with Gaia: how many have ν_max ≲ 2 µHz, G ∈ [8, 13] and fall in the
      domain, and Gaia's L, T_eff and [Fe/H] for the whole Kepler sample.
    The ablation inside M10.6 ("why not amortize everything") is after T1:
    - [ ] **Study 28, how well the stars calibrate the drift** (lab notebook A27, planned 2026-11-16; built: run
      `drift-information-v0`, 30 CPU tasks of 200 stars, `tasks.calibration`, `validation.drift_calibration`; no network): each star's Fisher information on the drift, B_iᵀ(C_i + X_iΛ_iX_iᵀ)⁻¹B_i (mean and covariance
      parameters are orthogonal, so the true θ gives it), per drift period 10–2000 d, against a quiet twin at the same rows:
      with the signal model, with the law's band ratios while the star has its own (15 % scatter), as white noise, on G
      alone, and rejected; the ratio by ν_c, amplitude and colour; then, with DR4's source
      counts, the drift's attainable error by period and colour from quiet stars, giants and both. Prototypes M10.4h's
      M-step. `studies/28_drift_information.py`, figures i01–i02, numbers `dcal…`.
    - [ ] M10.6 **The population fit and its debiasing**, as **E6, population inference on simulated surveys**: on a
      toy population first (the debiasing does not depend on the family; M10.1b still open), many simulated surveys of
      10⁵–10⁶ stars with known Λ: the cheap term (reweighting, the reverse estimator) plus the exact likelihood on a random
      subsample; the bias of Λ against its error, its coverage over surveys, the per-star error s and the subsample size
      n it implies; selection by injections; a TP-AGB component among the populations once the family exists. The
      drift learned from the data beside Λ (A27): from the robust start, the EM over the instrument on a subsample of
      giants and the exact solve on simulated quiet stars (with A27's selection, its bias measured), d̂ against the truth
      and its effect on Λ; and the network's posteriors with the drift left uncorrected.
      **The ablation, "why not amortize everything"** (Appendix Q): on the same surveys, a second arm with the population
      amortized, A18's design (a posterior head conditioned on Λ, flow or normalizing flow by study 30, trained with Λ from
      a hyperprior, and a population head g(z, Λ) ≈ log I(Λ)), same encoder, simulations and budget; Λ's bias, coverage
      and cost under the right and a misspecified population family, and under selection.
    - [ ] **Revisit the mass model's assumption** (noted 2026-11-21): the mass is never measured (except where ν_max and
      Δν are both resolved), so p(m | ℓ, τ, [Fe/H]) from MIST isochrones with nuisances is the population model's
      strongest assumption. Before E6's results are read: how its nuisances' priors are argued (MIST against PARSEC,
      mass loss on the RGB, the anchors), how much freedom the data can take from it (the stars with both ν_max and Δν),
      and what a wrong mass model does to the exponents and γ (E6's surveys with isochrone sets varied).
  - [ ] **T1.9 The DR4 reader** (M8.0, under Later milestones; tested on DR3's epoch photometry) and the domain's
    purity on DR3 (part (a) of T1.6's item: the share of long secondary periods, binaries and large-amplitude variables
    left inside the selection).
    - [ ] **Study 41, DR3 before the archive closes** (built 2026-11-18; the archive is down from 2026-11-25 12:00 CET
      until DR4): T1's giants with DR3 epoch photometry as DR4's selection will see them (8 ≤ G ≤ 13, BP − RP > 1,
      ϖ/σ_ϖ > 5, M_G < 1, no RUWE cut; L, T_eff, [M/H], FLAME, variability class and LPV parameters; a random 10⁵ if
      more), their epoch photometry by DataLink in DATAMODEL_GAIA flattened to one row per transit, and the Kepler
      field's giants (9° cone, M_G < 3.5) for T1.8a. `studies/41_dr3_rehearsal.py --count/--check/--sample/--epochs/
      --kepler` (Alexandre runs: network); helpers `observations/gaia_archive.py` (moved from `studies/` 2026-11-27). Feeds the reader's tests, the dress
      rehearsal and T1.6 (a)'s purity.
    - [x] **The reader** (built 2026-11-20: `observations.gaia_epochs`, `simulation.dr4_files`; real DR3 fixture through it, DR4 flags bit by bit, simulated stars written as DR4 VOTables and read back exactly; model book B1; designed 2026-11-18 from the DR4 draft data model, June 2026, §11.1, `data/dr4/draft/`, not
      committed): DR4's `epoch_photometry` is one row per FoV transit (G, BP, RP side by side: `g_obs_time`, `g_flux`,
      `g_flux_error`, `g_n_obs`, `bp_obs_time`, `bp_flux`, …; time BJD(TCB) − 2455197.5, our convention), with new
      flags (`transit_acq_flags`, `transit_proc_flags`, `phot_ccd_proc_flags[12]`, `xp_ccd_info_flags[2]`) in place of
      DR3's rejections; DR4 zero points not yet published (fluxes kept in e⁻/s). One reader with a column-name table
      per release (DR3's names differ: `g_transit_time`, `g_transit_flux`), a flag map per release onto schema v1's
      bits, the FoV from `transit_id`, into exchange files; tested on DR3 (fixtures in both serialisations, the
      standard one carrying no source_id) and on fake DR4 files written by the simulator in DR4's layout.

  - [ ] **The writing plan** (started 2026-11-24, your call): `design/T1_paper_plan.md`, the paper's outline with, per
    section, what it must say and where the material lives; points added as the work produces them (the metallicity's
    in Methods and Discussion first).
  - [ ] **T1.10 E7 and T1.11 DR4**: the rehearsal at DR4's scale (with the grid pipeline: it must pass A36's checks V1–V5, per star, for the population's Λ, throughput and failures), then the run on December 2; then the relations
    measured (T1.6–T1.8 on the real data), compared with *Kepler* and TESS giants where they overlap, and the paper:
    - [ ] M10.7 **DR4**, after **E7, a DR4 rehearsal**: the whole chain at DR4's scale on simulated light curves in
      DR4's format (the reader M8.0, encoder throughput, sampling, the pilot and the exact subsample's cost), so that it
      fits the compute and the days; then applied on December 2, the classical pipeline on a quality cut independent of
      the signal as fallback and cross-check.

  **After T1** (deferred 2026-11-17, not on T1's path; the later rungs T2′–T5 of Appendix Q's graph come with their own plans):
  - [ ] **Study 30, the heads' families** (planned 2026-11-16; lab notebook Appendix Q, "Why not amortize everything?"): on the
    benchmark's Λ-free targets (study 24's harness, RK4 densities), the score network on the cosine SDE against flow
    matching on the straight path and a normalizing flow (neural spline; to build), at equal parameters and steps:
    density error, efficiency, k̂, cost. Picks the best architecture for each design, so that E6's comparison is of designs,
    not of architectures.
  - [ ] The ablation "why not amortize everything" (inside M10.6 above, Appendix Q): after T1, or beside it if there is time.
  - [ ] M10.1b, the population-synthesis prior (inside M10.1 above): T5's; T1's population model is the scaling relations.
  - [ ] The band ratios' scatter against T_eff (part (c) of T1.6's item): the conservative 15 % stays for T1.

The *Forward constraints* section of [design/M1_core_objects.md](design/M1_core_objects.md) lists what M9 and M10 require from the core objects.

## Decisions log

| date | decision | why |
|---|---|---|
| 2026-11-07 | Repo stays private until the first paper goes on arXiv | DR4 is imminent and the notes contain the method and results |
| 2026-11-07 | Colleague's blind test uses a file contract, not our simulator | Keeps the test blind and exercises our reader on foreign data |
| 2026-11-07 | Light-curve files are HDF5: columnar shards stitched by a virtual-dataset master file (D9; replaces Parquet) | Team experience with HDF5; VDS spans files on several disks, scaling to TB; slices go straight into NumPy batches |
| 2026-11-07 | Docs: LaTeX math reference + MkDocs site | Derivations in LaTeX, API and tutorials browsable |
| 2026-11-07 | Commit directly to `main`, small commits, tests green | Single developer for now; PLAN.md gives the trail |
| 2026-11-07 | Restructure by moving code first, rewriting later | The regression test can then prove nothing changed |
| 2026-11-07 | One living design document per milestone in `design/` | Keeps the reasoning and open questions next to the task list without bloating PLAN.md |
| 2026-11-07 | Core objects are designed for a later JAX backend and SBI (pure functions, explicit rng, padded batches, `Posterior` protocol) | Avoids rewriting the objects when performance and SBI arrive |
| 2026-11-07 | M1 build order: Epochs before LightCurve (design D1) | A light curve is epochs plus values |
| 2026-11-07 | Randomness is always passed explicitly; no object owns a generator (D2) | Removes the generator swapping in `seismo_mc`; matches JAX PRNG keys; golden numbers unchanged |
| 2026-11-07 | Star properties live in a `Source` dataclass (D5) | Typed fields for sampler and priors; maps onto `/sources` |
| 2026-11-07 | Light curves are stored ragged (CSR) on disk in every tier; padding happens only per batch in memory, to a multiple of 32 (D6) | No disk overhead; benchmark: ~11 ms to pad 4096 stars vs ~0.4 s/star compute; bounded shapes for JAX |
| 2026-11-07 | Physical units tracked everywhere: `photometry/` subpackage, Gaia flux stored, Vega/AB mag, Jy and relative flux convertible both ways, validated against DR3 (D3) | Data stay interpretable at every stage; the colleague declares his own units |
| 2026-11-07 | Star identity `source_id` and measurement identity `(source_id, transit_id, band)` kept through data tiers 0–3, with lineage links and provenance (D4) | Any result can be traced back to the raw rows |
| 2026-11-07 | `UHZ` becomes `PER_DAY_PER_MICROHERTZ = 0.0864` with conversion functions (D7) | Exact value, self-explaining name |
| 2026-11-07 | Every new module docstring has equations and a Symbols table, checked by a test (D9) | Docs stay in step with the code |
| 2026-11-07 | M1.8 (`LikelihoodGrid`/`Posterior`) deferred to M2.5; D8 decided there | The likelihood code moves in M2.5 anyway; the decision is better made next to it |
| 2026-11-08 | M2 leaves the flat layout behind: each move deletes the old code and names and updates every caller in one commit; no shims or aliases (M2 D2, D3) | We are not keeping the old structure; shims would only delay the breakage and hide stale callers |
| 2026-11-08 | New layout never imports a flat module; core objects never import downstream code or matplotlib, enforced by a test (M2 D4) | Keeps the new tree clean mid-migration and protects the M3/M4 constraints |
| 2026-11-08 | Regression references are plain data frozen before M2: golden numbers (01–03), Monte Carlo regeneration (04), cached numbers (04, 06) (M2 D5) | The checks must not depend on the code being moved |
| 2026-11-08 | Caches hold only plain types; `Psi` cached as its vector (M2 D6) | Moving or renaming a class can never break a cache; no remap script |
| 2026-11-08 | Sky coordinates in a top-level `coordinates.py` (M2 D8) | Used by `source`, `sampling` and later `io`; not a sampling concept |
| 2026-11-08 | D1 (`LikelihoodGrid` / `Posterior`) deferred to M5; through M2 grids stay arrays with small functions (M2 D1) | Not yet clear what the per-star output should be once a JAX sampler or SBI exists; M5 builds the single-star pipeline on `LightCurve` and is the natural place; an object now would force non-mechanical changes to scripts and caches |
| 2026-11-08 | Transit loss becomes `GaiaDR4Sampler.transit_loss` (M2 Q2) | Lets us mirror the colleague's sampling choices |
| 2026-11-07 | Whole-word names for modules and classes (Naming rules); `hier` → `population_inference/`, `models/` → `stars/`, `Psi` → `Hyperparameters` | Names drive the docs navigation and the LaTeX reference; abbreviations made the code hard to navigate |
| 2026-11-08 | Before M3, regroup the package by use (M2b): `observations/`, `stars/`, `simulation/`, `star_inference/`, `population_inference/`, `validation/`; `physics/` dissolved; study helpers leave the package (M2b D1–D6) | The M2 top level listed eleven topics and did not show how the parts connect; doing it before M3 means the file contract is written against the final paths |
| 2026-11-08 | Light-curve files have an exchange layout (long table, any row order, forgiving types, TCB or TDB) that any producer writes, and a clean layout (grouped, sorted, `start`/`count`) that we write; scale-out tiers move to M8 (M3 D2–D4) | The colleague, our simulator and a DR4 converter can all write the exchange file easily; strictness lives in our code, not in theirs |
| 2026-11-08 | A clean-up step (`observations/cleaning.py`) drops unusable rows (non-finite, error ≤ 0, flux ≤ 0, flagged unusable, duplicates) with a recorded reason; code after it assumes clean data. Amends M1 D4: outlier judgements stay flags (M3 D8) | Every downstream module would otherwise defend against the same bad rows; outliers stay visible to the robust likelihood and the blind test |
| 2026-11-08 | Truth and estimates files store νmax, Δν in µHz; the schema is stdlib-only code that the validator and docs are generated from; the colleague gets standalone copies, not repo access (M3 D5, D7) | Human-facing files in the field's unit; one source of truth for the spec; the repo stays private |
| 2026-11-08 | M3 closed without the DR3 epoch fixture: it moves to M5, where the pipeline is validated module by module and end to end; M3.7 (hand-off) stays open | The archive refused anonymous queries (HTTP 429), and the fixture tests the pipeline more than the file contract |
| 2026-11-08 | M4: the simulator and the hierarchical model are one graphical model, sampled one way and evaluated the other; population half in `population_inference/`, star half in `simulation/`, joint draw in `validation/` (M4 D1, D5) | Avoids two models drifting apart; makes misspecification explicit as the nodes simulated richer than inferred |
| 2026-11-08 | M4 measures, M5 models: every simulator component is switchable, and a misspecification study decides what the likelihood gets (M4 D1) | Keeps the inference model as small as the data allow |
| 2026-11-08 | Systematics are functions of the instrument state (FoV, ψ, t, G, blend geometry), never of frequency; scan-angle harmonics per FoV for blends; a shared calibration drift is a population-level node φ_sys (M4 D3, Q4) | The scanning law then produces Gaia's spurious periods itself (Holl et al. 2023); a drift common to all stars is best learned from all of them |
| 2026-11-08 | Star classes solar_like, sho, sinusoid, long_period, constant behind one `Signal` protocol; class weights π learned from data; class mixture in the hierarchical model after M5's per-star model comparison (M4 D2, D4, Q2, Q3) | The colleague and DR4 will contain non-seismic signals; their proportions are a population property |
| 2026-11-08 | Mode amplitudes follow a learned relation A(νmax, Teff) whose coefficients are population hyperparameters, started from the Kepler giant fit of Mosser et al. 2012 (860 ppm νmax^−0.71) with the Ballot et al. band factor; an OGLE-based start is planned (M4 Q6) | Amplitude sets every star's S/N; our νmax range is an extrapolation of Kepler, so the relation must be fitted, not fixed |
| 2026-11-09 | M5's likelihood gets, in order of the damage measured in study 07: Student-t / outlier noise with a fitted error scale, a fitted signal amplitude, scan-angle harmonics per FoV, a long-timescale (or population) drift term, and per-star model comparison against non-solar classes; Q is inferred inside the template, not from a one-mode fit (M4 D1, M4.6) | The template GP is best on clean data but most fragile on dirty data (amplitude set by excess variance); a one-SHO Q flags coherent signals only |
| 2026-11-09 | The error scale is a population-level node, the same for all stars to first order; a sky-dependent jitter j(sky) is to be investigated as a map of data quality | Error misestimation did the most damage in study 07; a shared scale is learned well from many stars, and Gaia data quality varies with the scanning law and crowding |
| 2026-11-09 | M5 likelihood plan (misspecification note, Remedies): jitter/error scale with a free amplitude; mixture outlier likelihood (Student-t fallback); blends as marginalised per-star scan-angle harmonics; Q marginalised, not fixed or maximised; rank-1 multiband GP for colour; class weights from per-star evidences in a mixture of populations | Blends and noise misspecification did the most damage; a fixed Q biases and a profiled Q overfits; colour separates stellar from instrumental signals; evidences replace an ad hoc detection threshold and keep false detections out of the population fit |
| 2026-11-09 | Accepted for M5: Q is marginalised; the outlier model is the mixture (Student-t only as fallback); colour through a rank-1 multiband GP, G/BP/RP sharing transit times in DR3 and DR4; every class carries the same nuisance model (jitter, blend terms, drift) | Your review of the misspecification note's remedies; the shared nuisance model keeps the class evidences comparable (prior-volume subsection) |
| 2026-11-09 | The problems and guards of the misspecification and prior-volume analysis are tracked as decision points DP1–DP14 (Milestones, "Decision points carried into M5 and later"); open ones are settled in the M5 design document | Keeps every known source of bias attached to a solution and a check before the pipeline is built |
| 2026-11-09 | M5 accepted (D1–D9): single star only, population mixture in a new M5b; ≤ 2 s per star before JAX; constant jitter for now (code accepts a sky/magnitude map; calibration deferred); drift as a per-star long-timescale term; blend terms for every star vs IPD-flagged only left open until M5.3; catch-all class and EM fixed points studied in M5b | Your review of the M5 design (Q1–Q6) |
| 2026-11-09 | Every M5 task keeps `notes/archive/likelihood.tex` up to date (math and physical motivation); the refine of the two-stage evaluation is the "lean" size (3 candidates × 11 frequencies × 6 Q × 5 Δν × 3 amplitude evaluations), within budget even with 42 nuisance columns (M5.1) | You asked for the likelihood's structure to be documented as the code changes; study 08 measured the full refine at 2.6–7.9 s per star and the lean one at 0.9–1.5 s |
| 2026-11-09 | The space of models (M5 D10): a mode is (ν, Γ, σ); coherent / stochastic / red noise are posterior labels of one mode; classes are constant, one mode and solar-like; several sinusoids and long secondary periods leave the generative model and stay in the simulator for misspecification tests; overdamped oscillators left out | The old classes overlapped: a sinusoid is an SHO at Q → ∞ and red noise one at Q → ½. In (ν, Γ) both limits are edges at finite values whose flat regions are one resolution element wide, so prior volume can be counted in models the data can tell apart |
| 2026-11-10 | One-mode prior revised: the simulator's generator (`ModePopulation`), the same for every star, is the default per-star (ν, Γ) prior; Jeffreys is an option (sensitivity runs, Jeffreys calibration sets) (M5 D10) | Jeffreys' normalisation grows with each star's baseline and signal-to-noise, so the volume term would track how stars were observed; it guarantees invariance, not unbiased population inference. The per-star prior cancels out of the population fit on our grids, so it matters only for provisional per-star outputs; D6 already says the simulator's priors until M5b |
| 2026-11-10 | `LikelihoodGrid` per star and class: per-cell likelihood (amplitude integrated by Laplace) and prior mass kept apart, so any prior on the same cells reweights without refitting (M5 D7; closes M2 D1) | The population prior of M5b replaces the provisional per-star priors; the per-cell likelihood is what the hierarchical model needs |
| 2026-11-10 | The likelihood is JAX on tinygp, full grids on GPU; D4 (screen and refine) retired (M5 D11) | The compute will run on GPU; one code path for CPU and GPU that compiles, batches and differentiates; celerite2's JAX interface is CPU-only and has no batching rule |
| 2026-11-10 | One-mode prior (M5.4a): Jeffreys on (ν, Γ), p ∝ √det F from the closed-form Gaussian Fisher matrix, per star at a reference amplitude, on 0 ≤ ν, Γ ≤ 0.2 d⁻¹; amplitude prior physical; solar-like priors stay physical | The one-mode class is the agnostic catch-all: every model the data can tell apart gets the same mass; log-uniform ranges were neither physical nor agnostic. A physical P–L prior for long-period variables can replace it in M5b by reweighting the stored cells |
| 2026-11-09 | HPC moves ahead of M8: studies run on a Slurm cluster through autoslurm once you have configured it; a JAX port of the likelihood is considered right after M5.4 (structure fixed), ahead of M9 | Studies already take ~1 h on 18 cores; DR4 is due in December 2026; porting the likelihood before its structure settles would mean porting it twice |
| 2026-11-09 | M5.2 noise model: relative jitter (a per-star error scale) marginalised on a fine grid at the refine; outlier mixture with EM on leave-one-out residuals, ε = 2 %, width max(10σ, 0.3); per-band offsets become marginalised nuisance columns in every class (no centring); detection judged on evidence (Λ > 3), not on a percentile of the null (study 09) | Study 09: these bring every error-scale and outlier dose of study 07 back to the baseline; a coarse jitter grid, a non-robust band centring and a percentile threshold each reintroduced false detections |
| 2026-11-09 | Blend columns on every star (M5 Q4): scan-angle harmonics in every class with a broad default prior, widened by the IPD statistics for flagged stars; scale and slope learned in M5b | Study 10: only this option removes blend false detections whatever Gaia's flag sensitivity (3 % vs 15–49 % for flag-only); cost about 6 points of νmax recovery on clean stars and 0.6 s per star |
| 2026-11-09 | The nuisance model of every star and class: band offsets (replacing any centring), FoV offsets per band, blend harmonics (K = 3 per FoV and band, τ = max(0.03, 0.3 A_IPD)), a per-star drift basis (cosine series, M = 8 per band); 66 columns (M5.3) | Studies 09–11; a per-star drift term cannot separate fast drifts from intrinsic red noise, so the drift's population node stays in M5b |
| 2026-11-09 | Nuisance terms split by level: object level (reference flux per band, blend harmonics, residual FoV offset) are per-star columns; instrument level (calibration drift d_b(t), shared bad epochs, error scale) are population nodes fitted from all stars (M5b) and inputs to each star's likelihood; the per-star drift basis is dropped from the default model (42 columns, not 66) | Your review: the drift is an instrument systematic shared by all stars, unlike a blend; study 11 showed a per-star term cannot separate fast drifts from red noise |
| 2026-11-09 | The two levels are explicit in the code: `star_inference/instrument_model.py` (`InstrumentModel`: error scale, outlier process, drift, shared bad epochs; inputs) and `star_inference/object_nuisance.py` (per-star columns); `noise_models.StarNoise` holds only the star's jitter; `notes/archive/likelihood.tex` has a section "Two levels: the instrument and the object" | You asked for the distinction to show in the object and module structure, not only in the docs; the split mirrors Φ (population) vs θ_n (per star) in the graph |
| 2026-11-09 | The jitter is an instrument term: `InstrumentModel` holds the error scale s_b and a jitter j(Ω, G) (a constant or a sky and magnitude map); a per-star excess noise stays documented but provisional and off by default (`StarNoise`), pending a miscalibration study (DP15) | Your review: the jitter tracks data quality, shared by stars at the same position and magnitude; one star measures its white-noise variance only to ~17 %; in studies 09–11 the per-star excess stood in for the error scale |
| 2026-11-09 | The M5 validation report reads bias directly: estimates vs truth with median residual and scatter, interval coverage, confusion matrix and reliability diagrams; rates named with their denominators (M5.6) | You found "constant stars detected / not detected" plots hard to interpret; the questions to answer are bias, calibration and classification |
| 2026-11-11 | Evidences by importance sampling (D12, M5c, ahead of M5.5): scan a coarse alias-complete grid, optimise each peak, sample a Student-t mixture with a defensive prior component; store log L and log q per point; σ sampled | Correctness first: a grid's coverage and resolution errors grow with signal-to-noise and bias the hyperparameters (evidence note Sec. 8); the evidences are computed once per star on many GPUs and reused by every later analysis |
| 2026-11-11 | Thin end-to-end slice first: M5.5 (pipeline on the grid evidences) and a minimal population fit (M5b.0) before M5c; M5c becomes a drop-in replacement judged end to end | Studies 13–16 mapped the evidence and compression errors per star but cannot rank the methods at the precision a 10⁸-star population needs; only an end-to-end fit against a known truth can. DR4 is three weeks away |
| 2026-11-11 | Documentation first (M6, two tracks), then compute infrastructure (M5d: jobs, profiling, a cost model, trade-offs), before M5b.0 runs at scale | Your review: the notes are organised by topic and mix explanation with history, hard to follow; a 1000-star end-to-end run would take 6+ hours here, so jobs, GPUs and a cost model come before heavy runs |
| 2026-11-12 | The jobs layer reaches the cluster only through autoslurm: no code snapshots shipped by us, no ssh/rsync of our own; jobs run the checkout installed under `software_root` and check its commit; `plan` is offline | Your call. Our stopgaps went around autoslurm, `plan` probed rusty over SSH through autoslurm's profile resolution, and with autoslurm's two roots (MVP7.0c) the snapshots would have landed on ceph |
| 2026-11-12 | One environment, always the latest commit: the planned code id is metadata, not a gate; done indices survive code changes; merges record mixed versions; `plan` warns about unpushed code | Your call: maintaining several code versions at once is not wanted, only the home directory has internet so the checkout is pulled before submitting, and there is a single environment |
| 2026-11-13 | Our compute: the A100 80 GB SXM4 (`-C a100-80gb`) and H100 80 GB PCIe (`-C h100-80gb`) GPU nodes, not the H200s; and the genoa, icelake and rome CPU nodes as a second pool | Your call: these suit the work; the CPU fleet (1288 nodes) is roughly ten times the GPU fleet in aggregate at today's speeds, so a deluge of stars is split between the pools by the cost model |
| 2026-11-14 | Amortization is required for the full catalogue: a network trained on simulations (M10, DINGO as the template), the per-star likelihood kept as the reference, the correction and the fallback | Study 18: by grid, 10⁹ stars cost ~2.3 million A100-hours (72 days of every node we use) and 1.1 PB; the fixes in sight gain a factor of a few to ten, not the thousand needed to iterate on the model |
| 2026-11-14 | The first paper is amortized (M10, lab notebook A18), applied to DR4 on December 2; the classical pipeline is its reference (validation, coverage, debiasing subsample) and its fallback on a quality cut independent of the signal | Your call: the classical pipeline is affordable on 10⁶–10⁷ stars, but beyond ~10⁶ stars per iteration of the model the networks win on compute; the training pipeline is about a week (the methods are known); the critical path is the simulator's prior, the training simulations, the exact reference and the DR4 reader |
| 2026-11-13 | The reference flux of a band is the interpolated error-weighted median (`reference_flux`), not the row that crosses half the weight | E1 found the evidences of 3 of 40 stars 0.016 nats apart between two copies of one set equal to rounding: the median picked a neighbouring row (a step function of the data). Interpolating keeps its robustness and makes it continuous; a mean would not be robust (lab notebook A16) |
| 2026-11-17 | The first paper is T1: the seismic scaling relations (ν_max, and Δν where resolved) against luminosity and T_eff above Kepler's reach, on small-amplitude giants selected on observables (measured rms, DR3's variability classes), Miras and large semiregulars cut by a simulated selection. Then the ladder of A29's dependency graph: T2′ (variability in T1's range), T3 (RGB and AGB below the tip), T4 (mode lifetimes, the large-amplitude likelihood), T2 (the whole branch), T5 (TP-AGB lifetimes, the ultimate goal) | Every goal needs the ones below it; T1 needs least that is new, keeps the model where it is valid (the flux Gaussian process at small amplitude) and has an external zero point; misspecification is measured inside one domain, not everywhere at once (lab notebook A29) |
| 2026-11-17 | The plan is linearized on T1: M10 becomes its foundations, the path to T1 (T1.1 domain, T1.2 training data, T1.3 exact likelihood, T1.4 E4, T1.5 E5, T1.6 misspecification in the domain, T1.7 luminosities, T1.8 E6, T1.9 DR4 reader, T1.10–11 E7 and DR4) and what comes after T1 (study 30, the amortize-everything ablation, M10.1b, the ratio scatter, M5's open items, M3.7, M7); the pipeline is to be ready on December 2, the measurement after | One goal, one path: each step is needed by T1 and done in order; everything else waits, recorded, so that scope is explicit |
| 2026-11-17 | T1's domain: log L 2.5–3.7, T_eff 3300–5200 K, G 8–13, ≥ 30 G rows, robust G scale ≤ 0.1, applied to simulated stars as to real ones; the population fit carries p(S | A) from injections and an amplitude relation as a nuisance. The training prior covers every population the fit may reach: each law anchored where measured, widening with its hyperprior's deviations, no clip, only physical limits hard | A selection on the data leaves the posteriors unchanged; a law outside the prior's support cannot be fitted (lab notebook A30, study 34) |
| 2026-11-17 | Δν leaves the training prior: the template's orders between modes n = ν_c/Δν are drawn broadly (log₁₀(n − 1) super-Gaussian over the core n ∈ [1.2, 15], n > 1 at −∞), no scaling relation in the prior; every Δν law, Kepler's included, is the population's, applied by guidance rather than by a network conditioned on Λ | A law kept in the prior must widen with its extrapolation and ends against a physical limit; guidance keeps a deliberately broad prior affordable without fixing the population's family before training (lab notebook A30) |
| 2026-11-17 | The head's SDE is the straight path with its end at cosine's λ(T) (σ(ε) = 10⁻⁵), not cosine | Study 33: equal to cosine at equal cost (0.83 against 0.80 at width 10⁻³), the plainer path; the λ range, not the SDE, matters (lab notebook A24) |
| 2026-11-23 | December 2 stays "pipeline ready to run on DR4". Two structural questions join its critical path: T1.6a, a Fisher misspecification study of the nested template against a flexible model (full comb, rotation, magnetic effects, LSPs), which also measures Gaia's sensitivity for the paper; and T1.13, the long secondary period as a nuisance in the model. T1.6's simulations, the LSP science, T1.7's full checks and T1.8 follow December 2 | Your call: the paper must establish Gaia's sensitivity and that the model's structure leaves no population-level bias before the analysis; a structure changed after the DR4 run would mean running it again. The Fisher study is exact for a Gaussian likelihood and costs no grid |
| 2026-11-24 | T1.13 is one model, not a mixture: the template plus an LSP in every star, its interim prior on σ_L reaching far below the noise; the LSP fraction is a shape of the population's LSP model, fitted by reweighting each star's stored LSP posterior | Your call: the LSP branch contains the template alone as its corner σ_L → 0, so a mixture duplicates it; one grid per star instead of two and no per-star evidence ratio, sensitive to the interim prior's Occam factor; the precision cost on stars without an LSP is measured by study 56 |
| 2026-11-24 | T1.17: DR4's own metallicities are T1's source, DR3's GSP-Spec, an XP catalogue and the population's prior the fallback; the validation against APOGEE and GALAH is built and rehearsed on DR3's GSP-Spec before 2 December | Your call: no DR3 source is reliable enough for the coolest giants; DR4's reliability is unknown, so it is measured on the release day by a validation ready beforehand |
| 2026-11-23 | Long secondary periods enter the generative model as a nuisance (amending 2026-11-09, which kept them in the simulator only); their science (separating the hypotheses at the population level) goes in the first paper only if the signal is clear | Your call: LSPs are observed in many luminous giants and must be accounted for whatever the science yield; at the population level Gaia may separate their explanations although single periods stay unresolved |
| 2026-11-23 | T1.14: the T1 pipeline becomes one source of truth in the package: the archive client and the star list's selection move out of studies; a `star-grid` task (T1.12's adaptive grid on DR4 files) replaces M5.5's class-evidence pipeline as the main path (kept as a reference; B7 rewritten); a `thermometer` task; one run chaining the stages on simulated DR4 files, tested end to end (E7's rehearsal); T1.8 on its output | Your call, after the audit of 2026-11-23: the pieces are mostly in the package but the chain is not, and the runnable pipeline is an earlier design; results must come from one tested, trusted pipeline, not from experiments scattered in studies |
| 2026-11-23 | The per-star computation stays open (the adaptive grid is one candidate; none is yet shown both affordable and within a systematic budget): T1.15 chooses it quantitatively; T1.14b defines the per-star stage's interface and the method plugs in. The LSP becomes a mixture (each star with or without an LSP component, the fraction a population parameter) and joins the critical path | Your call: neither the template nor the grid is settled, and the LSPs, common among luminous giants, must be in the per-star step before the DR4 run |
| 2026-11-23 | T1.15: the per-star computation is chosen by measurement: a budget on the population parameters (ε of their statistical error) turned into each star's tolerance (the part of its error common to all stars below ε √(F̄/N)); arms (the adaptive grid's stopping rules, the network with importance weights, a hybrid) measured against a converged reference on a simulated T1 population, propagated, and confirmed end to end; posterior predictive checks built into the per-star stage, calibrated on injected misspecification (lab notebook A44) | Your call: the method must drive the systematic error below a stated budget at an affordable cost, with misspecification modelled and diagnosed separately from the data |
| 2026-11-23 | T1.17: metallicity gets its own critical task: its source (GSP-Spec, GSP-Phot, XP, DR4's), validated against APOGEE below 4000 K; an error model with a catalogue offset; its error carried into the thermometer as a 3 × 3 covariance of (ℓ, τ, [Fe/H]) and into the population fit as a latent with the offset | Your call: [Fe/H] sets the mass at fixed L and T_eff and may enter the relations; taking it as exact, or from an unvalidated catalogue, would bias the exponents |
| 2026-11-24 | The error scale s leaves the likelihood: v = σ² + j(Ω, G)², the jitter absorbing what s carried; s is fitted on the quiet stars only as a check (T1.16) | Your call: at T1's G the floor dominates and a scale is nearly degenerate with a jitter free in G; DR4's epoch errors may be noisy themselves; a Student-t is either the outlier mixture's job (per epoch) or the relative excess's (per star) |
| 2026-11-24 | The calibration drift is fitted on DR4's quiet stars (G, 30-day bins), a step of T1.16's fit, not assumed zero (M10.4h's open choice) | Your call: nothing estimated it; the quiet stars' residuals give it directly, where a giant's red noise is degenerate with a slow drift; without it the jitter absorbs the drift |
| 2026-11-24 | T1's head is trained on the template plus an LSP in every star, on the G band alone (study 62); BP and RP join only when the whole chain (likelihood, jitter, drift, references) moves to three bands, if a Fisher measurement shows the gain | Your call: v0 had no LSP, and a head reading three bands is narrower than the G-only likelihood it proposes for, a poor importance-sampling proposal |
| 2026-11-26 | The NPE becomes critical to T1, no longer the parallel track; its training is checked against DR4's inputs now (T1.19), and the gold sample v1 (T1.20) and the rehearsal v1 with the NPE as an arm (T1.21) join the critical path | Your call, after the audit (`notes/audit/`): the grid's 23–45 A100-minutes a star put T1's list out of reach, a head takes days to train and there is time for one more, and study 66 and study 70 measure a configuration other than DR4's |
| 2026-11-27 | T1.6L settled for DR4: the nested template is kept as a measuring stick (a spherical cow), not a model of the star; ν_c and c are calibrated to ν_max and Δν in the population layer, Δν/2 treated as an alias by the prior, the LSP prior's scaling with ν_max tested on OGLE; the paper-scale validation (T1.6V) after December 2 | Your call (A57): the template fits Kepler poorly but recovers, at DR4's epochs, the ν_c and Δν of a truth that fits Kepler, wherever Gaia measures them; a richer background is invisible to Gaia and would add only prior-dominated parameters and a retraining |
| 2026-11-27 | T1.6L (c), (d): no calibration term (ν_max = ν_c, Δν = c Δν_SR(ν_c)); no special Δν alias term in the prior; Δν judged on the posterior in the studies | Your call (A58): both relations are the identity at Gaia's resolution within T1's errors; the scan law's Δν aliases are near-equal in likelihood (0.02 nats at the median), an ambiguity the posterior holds and the prior resolves, not a bias |
| 2026-11-27 | The template keeps its three modes, with c = 1 and s = 1 fixed: three free parameters (ν_c, Γ, A), for the grid and the NPE (study 62 retrained or c, s held); the single mode rejected as the measuring stick; the choice confirmed on injected Kepler light curves and richer models (study 77) before adoption. Proposed, not yet decided: the Δν relation out of T1's population law | Your call (A59): no star carries information on Δν or s; fixing c = 1, s = 1 moves no ν_c, while s = 0 shifts it high by 0.005–0.02 dex, one-signed, so it would tilt the law |
| 2026-11-27 | The grid is demoted to a fallback for the stars the NPE serves badly and an independent check; the NPE route is the production path. The grid's hand-off to the population fit is still built correctly (every cell integrated, a compact versioned format), so that the fallback is sound | Your call: at 23–45 A100-minutes a star the grid cannot cover T1's ~4 × 10⁶ stars even ten times faster, while the NPE amortizes; a fallback still needs a correct hand-off |
| 2026-11-28 | Every DR4 step runs on the cluster: the archive downloads on a login node (tmux, as study 50), everything else as Slurm jobs; the laptop only tests on simulated DR4 and plans | Your call: the data and the work stay where the runs are; nothing about DR4 passes through the laptop |
| 2026-11-28 | The list's epochs are fetched only for the stars that pass a DR4 pre-cut: T1's G range and study 50's luminosity bound with DR4's parallaxes (zero point stated, 0) | Your call: the 3.9 × 10⁶ listed stars are some 78 000 anonymous DataLink calls; the pre-cut keeps every star DR4 allows in T1 |
| 2026-11-28 | The DR4 campaign runs the grid stage on a pilot of 2000 stars, not on all of T1; drawn in cells of G epochs (sparse < 55, typical 55–94, rich ≥ 95, the rich oversampled: A62, WP12) × study 55's five S/N strata | Your call: at ~5 A100-minutes a star T1's ~1.6 × 10⁵ stars are ~13 000 GPU-hours, a month on 16 GPUs; the whole of T1 waits for the NPE method |
| 2026-11-28 | The thermometer takes DR3's mean G, BP, RP (in the December list) with DR4's parallaxes, dust priors and metallicities, until DR4's passbands have their own relations | Your call: the relations (Mucciarelli et al., MARCS's G3/BP3/RP3) are calibrated on DR3's passbands and refuse DR4's (register B6, B7); the thermometer then runs on day one |
| 2026-11-28 | The population fit divides each star's term by the chance that its measured (l̂, τ̂) pass T1's cut, the population's marginal convolved with the star's covariance (audit B3a); the cuts on G and on the number of rows need no term | Your call: on a T1-like survey (σ_l̂ 0.03 → 0.18 dex, luminosities falling 14× across the box) the cut on measured l̂ took a_g to 1.054 ± 0.021 and a_ρ to 0.528 ± 0.009 (truth 1, ½), the term recovers them; the cut on true l (the rehearsal's) does not bias. G is measured to mmag (a cut on the truth, absorbed by the fitted parent population); the rows are the scanning law's |
| 2026-11-28 | T1's cut on ŝ_G ≤ 0.1 stays; its selection is to be modelled (a share of large-amplitude stars rising with luminosity, times a lognormal whose mean follows ν_max, α₁ from T1's own stars, the DR4 pilot first), not dropped; until then a systematic of about T1's statistical error on a_g (audit B3b, study 86, A65) | Your call: the cut keeps the likelihood where the template is trusted (large-amplitude pulsators, narrow likelihoods); dropping it trades a measured bias for an unmeasured misspecification. It removes about 1.7 % of T1, up to ~9 % at log L 3.5–3.7; its bias rests on how the amplitude follows ν_max at fixed L, which OGLE's SRVs leave open |
| 2026-11-28 | Each star's (ℓ, τ, [Fe/H]) covariance replaces the population fit's global σ_L, σ_T (audit B2); a star's [Fe/H] error is its catalogue's inflated by the source's pull against APOGEE (else GALAH), at least 1; a star without one is fitted at the population's mean and width, its φ̂ recorded as missing | Your call: on a survey with σ_L from 0.03 to 0.18 dex the global σ took a_g to 0.79 and a_ρ to 0.37 (truth 1, ½); the covariances recover them |
| 2026-12-03 | The network retrained for DR4 (T1.22): L and T_eff out of its context (BP−RP and the G-only band flags too), the periodogram's peaks in by default, the training stream's errors, LSP prior and blend prior made to cover DR4; the rows' relative times stay (the absolute start time stays out, A27) | Your call, after the network's pilot (study 118): 94 % flagged, proposals 1–2 dex from the likelihood in σ_L and Q on DR4 (tenths on the rehearsal), bright stars' narrow posteriors poorly covered; L and T_eff carry no information on θ in training (no scaling relation in the prior) and lie off its range on DR4 |

## Done log

| date | task | commit |
|---|---|---|
| 2026-11-07 | Baseline (tag `v0.0-scripts`) | `0e97d17` |
| 2026-11-07 | M0.2–M0.4 plan, workflow, test harness | `79ee017` |
| 2026-11-07 | M1.0 M1 design accepted (D8 open) | `da0c1d3` |
| 2026-11-07 | M1.1 `conventions.py`; `UHZ` and duplicate `PSD_NORM` removed; golden and steps 04/06 numbers unchanged | `6a5b1da` |
| 2026-11-07 | M1.2 `Epochs`, `Sampler` protocol, sampler takes `rng`; golden numbers and Monte Carlo stars unchanged | `8454d1a` |
| 2026-11-07 | M1.3 `Source` dataclass; samplers accept a `Source` | `faf45f7` |
| 2026-11-07 | M1.4a photometry subpackage | `b1e913f` |
| 2026-11-07 | M1.4b archive validation with DR3 mean photometry | `fc07260` |
| 2026-11-07 | M1.5 `LightCurve` | `1fd6645` |
| 2026-11-07 | M1.6 `LightCurveSet` and padded `Batch` | `115b758` |
| 2026-11-07 | M1.7 `StarModel` protocol and `SHOMode` | `d184d94` |
| 2026-11-07 | **M1 closed** (tag `m1`); M1.8 deferred to M2.5; M2 planned | `9248c23` |
| 2026-11-08 | M2.0 decisions accepted; regression net (Monte Carlo, cached 04/06, script imports, layering); plain caches | see `git log --grep "^M2.0"` |
| 2026-11-08 | M2.1 `coordinates.py`, `sampling/` (`GaiaDR4Sampler`, scanning laws, gaps); `gaia_nsl.py` deleted; regression unchanged | see `git log --grep "^M2.1:"` |
| 2026-11-08 | M2.2 `physics/scaling_relations.py` (`large_separation`, `granulation_frequency`, solar values), `photometry/noise_model.py` (`per_transit_error`) | see `git log --grep "^M2.2:"` |
| 2026-11-08 | M2.3 `stars/oscillators.py` (`MultiModeStar`), `solar_like.py` (`SolarLikeStar`, `solar_like_kernel`), `populations.py` (`draw_solar_like_star`, `draw_light_curve`); `population.py` deleted | see `git log --grep "^M2.3:"` |
| 2026-11-08 | M2.4 `spectral/` (`frequency_grid`, `periodograms`, `window_function`, `bandpowers`); `spectral.py` deleted; periodograms checked against direct sums | see `git log --grep "^M2.4:"` |
| 2026-11-08 | M2.5 `likelihoods/` (sinusoid, Gaussian process, nuisance regressors), `inference/` (priors, grid posterior); D1 deferred to M5; `seismo.py` deleted | see `git log --grep "^M2.5:"` |
| 2026-11-08 | M2.6 `population_inference/` (hierarchical model, likelihood compression, EM, L-BFGS); `Psi` → `Hyperparameters`; `hier.py` deleted; steps 04 and 06 unchanged | see `git log --grep "^M2.6:"` |
| 2026-11-08 | M2.7 `validation/` (`numax_recovered`, Monte Carlo), `paths.py`, `plotting.py`; `common.py`, `seismo_mc.py` deleted (no flat modules left); `ruff check src tests` clean; every module in the docstring test | see `git log --grep "^M2.7:"` |
| 2026-11-08 | M2.8 `scripts/` → `studies/` renamed by question; studies lint-clean; README, CLAUDE.md, notes updated; **M2 closed** (tag `m2`) | see `git log --grep "^M2.8:"` |
| 2026-11-08 | M2b.0 Restructure by use proposed and accepted (design D1–D6); tasks M2b.1–M2b.5 planned | see `git log --grep "^M2b.0:"` |
| 2026-11-08 | M2b.1 `physics/` dissolved: Δν(νmax), b₁(νmax) → `stars/solar_like.py`; solar references, `A`, `B0` → `population_inference/scaling_relations.py`; layering test checks the D6 order | see `git log --grep "^M2b.1:"` |
| 2026-11-08 | M2b.2 `star_inference/` from `spectral/`, `likelihoods/`, `inference/`; `sinusoid` → `sinusoid_likelihood`, `gaussian_process` → `gaussian_process_likelihood` | see `git log --grep "^M2b.2:"` |
| 2026-11-08 | M2b.3 `observations/`: `source`, `epochs`, `lightcurve`, `lightcurve_set`, `photometric_systems`, `unit_conversions` | see `git log --grep "^M2b.3:"` |
| 2026-11-08 | M2b.4 `simulation/`: scanning laws, gaps, `GaiaDR4Sampler`, `photometric_noise`, `star_populations`, `light_curves`; `sampling/`, `photometry/` deleted | see `git log --grep "^M2b.4:"` |
| 2026-11-08 | M2b.5 `studies/study_support.py` from `paths.py`, `plotting.py`; matplotlib, SciencePlots, emcee, corner → `studies` extra; package imports no matplotlib (tested); docs updated; **M2b closed** (tag `m2b`) | see `git log --grep "^M2b.5:"` |
| 2026-11-08 | M3.0 M3 decisions reviewed, revised (exchange vs clean layout, clean-up step D8) and accepted | see `git log --grep "^M3.0:"` |
| 2026-11-08 | M3.1 schema v1 as stdlib-only data, rendered to Markdown | see `git log --grep "^M3.1:"` |
| 2026-11-08 | M3.2 clean-up on plain arrays (five rules, grouping, transit ids, report) | see `git log --grep "^M3.2:"` |
| 2026-11-08 | M3.3 validator (gallery of 23 single defects) and `gaia-seismo validate` | see `git log --grep "^M3.3:"` |
| 2026-11-08 | M3.4 reader/writer (exchange and clean layouts, TDB→TCB checked against astropy, truth/estimates in µHz) | see `git log --grep "^M3.4:"` |
| 2026-11-08 | M3.5 hand-off kit: docs/data_format.md (tables generated), standalone writer, standalone validator package, example files | see `git log --grep "^M3.5:"` |
| 2026-11-08 | M4.0 M4 decisions D1–D8 reviewed and accepted (Q6 open) | see `git log --grep "^M4.0:"` |
| 2026-11-08 | M4.1 waveform library: Signal protocol and five classes, per-band ratios | see `git log --grep "^M4.1:"` |
| 2026-11-08 | M4.2 systematics S1–S4 and the star half; scan-angle signal peaks at precession ± n/yr with no frequency put in | see `git log --grep "^M4.2:"` |
| 2026-11-08 | M4.3 row outliers, bad epochs shared by all stars, Student-t noise; every outlier row recorded | see `git log --grep "^M4.3:"` |
| 2026-11-08 | M4.4 population half (sample stars, classes, learned amplitude relation from Mosser 2012); E-step posteriors calibrated on its samples | see `git log --grep "^M4.4:"` |
| 2026-11-08 | M4.5 joint draw and self-challenge files (switchable components; through validation, clean-up and reading) | see `git log --grep "^M4.5:"` |
| 2026-11-08 | M4.6 misspecification study 07 and notes section; M4 closed | see `git log --grep "^M4.6:"` |
| 2026-11-09 | M5.0 M5 decisions D1–D9 accepted (Q4 open, Q5 to M5b) | see `git log --grep "^M5.0:"` |
| 2026-11-09 | M5.1 Woodbury marginal likelihood and exact multiband reduction (dense checks); cost study 08; likelihood note | see `git log --grep "^M5.1:"` |
| 2026-11-09 | M5.2 noise model (jitter, outlier mixture EM with LOO residuals), sky jitter in the simulator, study 09 | see `git log --grep "^M5.2:"` |
| 2026-11-09 | M5.3 nuisance model (band and FoV offsets, blend harmonics with IPD prior, drift basis), studies 10–11 | see `git log --grep "^M5.3:"` |
| 2026-11-10 | M5.4a one-mode prior: Jeffreys on (ν, Γ); study 12 | see `git log --grep "^M5.4a:"` |
| 2026-11-10 | M5.4b simulator classes: constant, one mode (ν, Γ, σ), solar-like; sinusoids and long-period variables as misspecification sets | see `git log --grep "^M5.4b:"` |
| 2026-11-10 | M5.4c signal models of the three classes in (ν, Γ, σ), exact on both edges | see `git log --grep "^M5.4c:"` |
| 2026-11-10 | M5.4d the likelihood in JAX on tinygp; D4 retired | see `git log --grep "^M5.4d:"` |
| 2026-11-10 | M5.4e evidences in JAX: class priors (D6), Laplace in σ, Jeffreys prior, `LikelihoodGrid`; Jeffreys draws in the self-challenge | see `git log --grep "^M5.4e:"` |
| 2026-11-11 | M5.4f closed with its first result (νmax tail); D12 accepted | (this commit) |
| 2026-11-11 | M5.4 closed (M5.4f done); plan reordered: M5.5, M5b.0, then M5c | (this commit) |
| 2026-11-11 | M5.5a per-star runner (`star_inference/evidence_pipeline.py`) | (this commit) |
| 2026-11-11 | M5.5b estimates and likelihood files (`star_inference/pipeline_files.py`) | (this commit) |
| 2026-11-11 | M5.5c first end-to-end run (study 17, `run_pipeline`); DR3 fixture moved to M8.0 | (this commit) |
| 2026-11-11 | M6.0 plan accepted (old notes archived, not deleted); M6.1 skeletons of both books | (this commit) |
| 2026-11-11 | M6.2 the model and the code, B0–B7 (move, edit, code review each); open items to notebook A16 | see `git log --grep "^M6.2"` |
| 2026-11-11 | M6.3 the lab notebook, A0–A16 and the decisions appendix; M6.4 pointers to the books | see `git log --grep "^M6.[34]"` |
| 2026-11-12 | M5d.1 the work layer: run files, task registry, provenance, `gaia-seismo-task`; pipeline tasks (set, shards, merge, summary); a sharded run equals one `run_pipeline` call | see `git log --grep "^M5d.1"` |
| 2026-11-12 | M5d.2 jobs layer built and tested locally (code snapshots, bundles, gaia-seismo-jobs plan/submit/status/resubmit/fetch/figures); run files are data, not committed | see `git log --grep "^M5d.2"` |
| 2026-11-12 | M5d.3 batched per-star step on CPU: star_likelihood (moved), masks, batched_evidence, analyse_set(batch=); equal to one star at a time to 1e-8 nats | see `git log --grep "^M5d.3"` |
| 2026-11-12 | M5d E0 runbook brought in line with the cluster rules: who runs what, the resource view, scicomp's modules (no pip over them), code in home and data on ceph | (this commit) |
| 2026-11-12 | M5d.2 jobs layer on autoslurm only: `machine.py` and `snapshot.py` removed; the run inline in the bundle, the installed checkout's commit checked by every job, offline `plan` with a resource view, status from Slurm, remote `fetch` waits for G1 | (this commit) |
| 2026-11-12 | M5d.2 `submit` pulls the cluster's checkout through autoslurm (`update_software`, MVP7.2e) before submitting; stops on failed/unknown pulls and changed dependencies; `--no-update` | (this commit) |
| 2026-11-12 | M5d.2 `show`, `submit`/`resubmit --context --resources [--yes]`: `context.md` from the study's docstring, resources read from the bundle file, a question before anything is sent | (this commit) |
| 2026-11-12 | M5d.2 `submit` also pulls and refreshes the checkout for a local profile whose `software_root` holds it (submitting from rusty); autoslurm's update now reinstalls the checkout editable (`--no-deps`); runbook: the on-cluster route | (this commit) |
| 2026-11-12 | M5d.1 (revised) tasks as typed functions; `gaia-seismo-task` a Typer app, one command per task; bundles pass every option by name (no base64 run); options checked at plan; done markers on a stage hash; typer added | (this commit) |
| 2026-11-13 | M5d.1 JAX unbounded in `pyproject.toml`: the cluster's environment sets the version; the env stage records it | (this commit) |
| 2026-11-13 | M5d.2 run records name the run's own files relative to its directory (`run.json`, `context.md`, `summary`), so the repository can move | (this commit) |
| 2026-11-13 | M5d.1 JAX and tinygp moved to the `jax` extra: pip never installs a jax/jaxlib over scicomp's module on the cluster (pip does not see its jaxlib); laptops install `.[dev,studies,jax]` | (this commit) |
| 2026-11-13 | M5d.3 done and E0 passed on rusty (Alexandre): every stage done on one A100 (`env` within its 1e-6-nat GPU–CPU check, 8 stars in 2 GPU shards, merge, summary); environment: scicomp's `jax/0.11.0`, a Python 3.13 venv; runbook updated with the fixes; numbers in the next line | (this commit) |
| 2026-11-13 | E0's numbers (summary fetched by hand): GPU–CPU agreement 1.6e-12 nats; 8 stars at 16.0 s per star on one A100, untuned (medium grid, compile included); the GPU memory figure is read too early (fix before E2) | (this commit) |
| 2026-11-13 | M5d.2 E1 prepared (`studies/e1_shard_round_trip.py`: study 17's 40 stars, 4 A100 shards of 10 at the default cells, merge, summary; worst case 2.0 GPU-hours; `figures` compares with study 17's estimates); shards and the env check record compile seconds (JAX's monitoring events) and the GPU memory peak after the work; the summary lists each shard | (this commit) |
| 2026-11-13 | M5d.2 E1 passed on rusty: 40/40 stars ok in 4 A100 shards (204–274 s each, 30 s of it compiling), merge and summary; against study 17: same stars and light curves (truth equal to 1e-14), same class 40/40, νmax within 6e-4 dex, class evidences within 0.016 nats (cause open); 24 s per star median at the default cells (47k), GPU peak 0.5 GiB; 0.27 GPU-hours used of 2.0 asked | (this commit) |
| 2026-11-13 | M5d lab notebook A16 "The first runs on the cluster (E0, E1)": why, what, results (numbers `\eZero…`, `\eOne…` written by the studies' `figures`), discussion, consequences; the 0.016-nat difference with study 17 opened in A17 (open questions, renumbered from A16; labels kept); the 2026-11-12 jobs-layer decisions added to the decisions appendix; contents tables of both books with room for section numbers (tocloft) | (this commit) |
| 2026-11-13 | E1's 0.016 nats explained: not the code (local rerun = study 17 to 1e-13), not the cluster (E1's file on the laptop = E1); the reference flux (error-weighted median) jumps on rounding-level differences, shifting every class alike; options in lab notebook A17 | (this commit) |
| 2026-11-13 | Reference flux interpolated (`reference_flux`: the error-weighted median interpolated at half the weight; why, beside the line): two copies of E1's set now agree to 3.5e-5 nats (from 1.6e-2), the rest continuous in the scan angles; tests for ties, outliers, equal weights; golden numbers unchanged (full suite green); model book B7, lab notebook A16 (decision), A17 question closed | (this commit) |
| 2026-11-13 | M5d.4 E2 prepared: `profile-evidences` and `profile-summary` tasks (per call: seconds, compile seconds, rows, columns, cells; per configuration: GPU and host memory peaks), `studies/18_profiling.py` (batch sweep B = 5–40 at C = 64, chunk sweep C = 32–256 at B = 10, a 16-core CPU baseline; worst case 7 GPU-hours) | (this commit) |
| 2026-11-13 | M5d.4 E2 widened (your review: E1's GPU peak was 0.5 GiB of ~60): chunk sweep C = 256–16384 at B = 10 (4×–256× E1's working set), a joint B = 40, C = 1024; out of memory is recorded (`"oom": true`), not a failure, so the summary still runs; worst case 9 GPU-hours | (this commit) |
| 2026-11-13 | M5d.2 concurrency policy (your call): arrays uncapped; at most 50 jobs (Slurm submissions) per bundle, enforced by `bundle` and `submit` (`MAX_JOBS`); CLAUDE.md, D10, `cluster_resources.md` | (this commit) |
| 2026-11-13 | M5d.4 E2 first run read: 9 GPU configurations done, CPU baseline timed out; `-C a100` mixed MIG slices (7 tasks) and 80 GB A100s (2), so speeds are confounded; memory ~0.7–1 MiB per cell in flight, every call compiles (25–34 s), rows drive cost; `-C a100-80gb` everywhere, `device_kind` recorded, profiles saved after every call | (this commit) |
| 2026-11-13 | M5d.4 E2 rewritten (`e2-profiling-80gb`): the GPU sweep on A100 80 GB and H100 80 GB, an H100 environment check, `profile-workers` (the CPU path on a whole node, one star per process) on genoa, icelake and rome; capacity of both pools in `design/cluster_resources.md` | (this commit) |
| 2026-11-14 | M5d.4 E2 done on both GPUs and three CPU node types: 6–8 s per star on A100 80 GB and H100 PCIe whatever B and C (saturated from ~2.5k cells in flight), padding and per-call compiling dominate; memory limit ~10–20k cells at ~500 rows; CPU nodes 251 (genoa), 138 (icelake), 131 (rome) stars per hour per node at half the cores; jobs' environment through the profile's `env_command` (modules + `XLA_FLAGS`) | (this commit) |
| 2026-11-14 | M5d.4 lab notebook A17 "The cost of a star on the cluster (study 18)": figure g01 (cost against padded rows and cells in flight, GPU memory, throughput per node), numbers `\eTwo…` from the study's `figures`; per-evaluation cost 0.16 ms (GPU) vs 11 ms (genoa core); open questions renumbered A18; what 10⁹ stars would cost (2.3 million A100-hours, 72 days of all our nodes, 1.1 PB) and amortization by a neural network as an open option (A18) | (this commit) |
| 2026-11-14 | M10 design proposed (`design/M10_simulation_based_inference.md`): Fourier-feature epoch tokens with padding and masks; a ratio estimator over classes and parameters (priors stay free); exact likelihood for validation, importance-sampling correction and triage; DINGO / DINGO-pop as the template, questions for its author | (this commit) |
| 2026-11-14 | M10 design revised: one nested template θ = (A, ν_c, Γ, s, c) with the classes as exact slices (answers DP18); the population step as one star encoder with per-star and population heads, debiased by the exact likelihood on a random subsample | (this commit) |
| 2026-11-14 | M10 design rewritten as one linear design: classes as regions with movable boundaries, TP-AGB vs the rest as a population mixture; flow-matching posterior per star, population head debiased by the exact likelihood, exact likelihood on subsets only; the two reweightings separated; costs per step (~500 GPU-hours plus training for 10⁹ stars); TP-AGB light curves in the simulator as an open modelling question | (this commit) |
| 2026-11-14 | M10 design moved into the lab notebook as Chapter A18 "Amortized inference: the design" (your request); open questions renumbered A19; `design/M10_…md` keeps a pointer and the log | (this commit) |
| 2026-11-14 | M10 (lab notebook A18): the requirement that decides the design (bias below the statistical error at 10⁸ stars), the debiased population fit with the subsample size set by measured residuals, Λ fitted without per-star posteriors, a flow conditioned on Λ (LoRA once as fallback), and what is guaranteed and what is not | (this commit) |
| 2026-11-14 | M10 (A18): time encoded as a start time (star context) plus relative epoch times (Fourier features); bad epochs as a per-token flag | (this commit) |
| 2026-11-14 | M10 the first paper's plan (lab notebook A18): amortized first paper, the classical pipeline as reference and fallback; the critical path and timeline to DR4; tasks M10.1–M10.7; M5d.4 ticked (study 18) | (this commit) |
| 2026-11-14 | M10 (A18): the prior as three distributions (training prior, population model, hyperprior) from a population-synthesis simulator; selection as a step of the simulator (the population head learns the selected likelihood; the debiasing still needs α(Λ) by simulation); when the selection depends on the light curve (TP-AGB: mean shifts, scatter-based flags) and the check; M10.1 split into a (template sampler), b (population-synthesis prior), c (selection) | (this commit) |
| 2026-11-14 | M10.1a the nested template: `stars.solar_like.nested_template_modes` (central mode ν_c, Γ; side modes and granulation grown by s; total rms A), the JAX kernel `signal_models.NestedTemplate` (beside `MODELS`, which stays the classes), the simulator's `waveforms.NestedTemplateSignal`, the training prior `simulation.template_prior.TemplatePrior` (A log-uniform 1e-5–0.3, 1/ν_c 2–1000 d, Q ½–1e4, s uniform, log c clipped at 3σ: every draw valid); s = 0 equals the one-mode kernel and s = 1 the solar-like kernel to 1e-12 in JAX and celerite (tests); model book B2 "One family: the nested template" | (this commit) |
| 2026-11-14 | M10.2 E3 prepared (`studies/e3_mixture_10k.py`): 10⁴ self-challenge stars (`matching_inference`, DR4 sampling) in 100 A100 shards, a `pipeline-calibration` task per shard (PIT of νmax and Δν under each star's solar-like posterior, so the ~11 GB of grids stay on the cluster), merge, and a summary with `calibration.json` and `sources.json`; the summary no longer loads the merged grids; the report: confusion matrix, νmax and Δν against the truth, PP plots, sky maps in ecliptic coordinates (figures v01, v02; numbers \eThree…) | (this commit) |
| 2026-11-14 | M10.3 v0: `ChallengeConfig.signal_prior` (a signal prior replacing the population's class draw; context, DR4 epochs, noise and systematics unchanged), task `training-set` (shards seeded by (seed, index), unique source ids, clean-layout light curves and `params.h5` with θ in d⁻¹ and context incl. n_rows and t₀; exchange file on node-local storage), `TemplatePrior.shape_range` and `--one-mode`; `studies/m10_training_v0.py`: 2 × 10⁶ stars, 4.7 kB a star (measured), ~4 ms a star; `MODELS` stays the classes, the template beside it | 6538198 |
| 2026-11-14 | M10.3 v0, generator in the loop: `simulation.epoch_library` (DR4 transits at fixed positions, transit loss per draw; splits as two contiguous lunes of ecliptic longitude, 36° pole to pole, 180° apart, optional guard), `amortized.stream` (tokens through the real cleaning and relative-flux code, length buckets, streams seeded by split), `amortized.loader` (spawned workers, held-out batches), tasks `epoch-library` and `training-set --split/--library-stage`; `studies/m10_training_v0.py` → `studies/m10_heldout_v0.py` (library + 4 × 10⁵ held-out stars). Measured: 0.47 ms a star, 2 ms a library position, 9000 stars/s with 4 workers | (this commit) |
| 2026-11-14 | M10.4, the encoder: `amortized.encoder` (equinox): a standard pre-norm transformer; epoch tokens = fixed log-uniform random Fourier features of Δt (phases in float64) + rescaled values; absolute information (t₀, G, colour, L, T_eff, sky, n) as one star token whose final state is the summary; no positional index (invariant to row order and padding, tested); handles width/depth/heads/MLP ratio/frequencies/summary in `EncoderConfig`; `max_rows` 1024 from DR4's nominal sampling (max 254 transits × 3 bands); default 0.84 M parameters, 0.47 GFLOP a star; `equinox` added to the `jax` extra | (this commit) |
| 2026-11-14 | M10.3/M10.4 documented: study 19 (`studies/19_training_data.py`: the library's splits on the sky, transits and rows, the training stars and prior, the encoder's size ladder) and lab notebook A19 (the training data, the held-out convention, the encoder and its handles); open questions renumbered A20; `max_rows` checked on 20 000 positions (max 318 transits, ≤ ~950 rows) | (this commit) |
| 2026-11-14 | M10.4, the flow-matching head: `amortized.flow` (`ParameterSpace`: log A, log ν_c, log Q, logit s, log c standardized from the training prior, triangular Jacobian; `FlowHead`: residual MLP with FiLM on [z, t], zero-initialized so a fresh head is N(0, I); straight-path flow-matching loss with K draws per star; Heun sampler; exact-divergence log density), `amortized.posterior` (`PosteriorModel`: encoder + head end to end, samples and log q(θ\|x) in physical units); `HeadConfig` handles; toy conditional Gaussian recovered (test); lab notebook A19 "The flow-matching head" | `5d2d225` |
| 2026-11-14 | M10.4, the score head replaces the flow head (the hierarchy is a sum of scores): `amortized.parameters` (`ParameterSpace`, moved, `02bfecb`), `amortized.sde` (linear SDEs defined by μ(t), σ(t), with f and g² by autodiff: VE, VP, cosine, straight path, TSVE), `amortized.score` (`EnergyHead`: energy ‖x‖²/2s_t² + h(x/s_t, c)/σ_t, zero-initialized so a fresh head is the SDE's reference Gaussian; ε-weighted denoising score matching; probability-flow Heun and reverse-SDE Euler–Maruyama samplers with an extra score; exact-divergence log density; steps uniform in log-SNR by default), `amortized.posterior` rewired; `amortized.flow` removed; lab notebook A19 "The score head" | `b4b9762` |
| 2026-11-14 | M10.4, study 20 prepared (not run): `studies/20_diffusion_choice.py`, the five SDEs × training t uniform in t or in log-SNR, each with σ(ε) = 10⁻⁴, one conditional head per pair on exact targets shaped like our posteriors (Gaussian with widths down to 10⁻³, aliases, prior edge, banana); sample, density and ESS errors against steps and width. Package: `SDE.time_at_log_snr` (bisection; the log-SNR grid is exact near the data), `HeadConfig.time_sampling`, the cosine schedule's σ without cancellation in float32 | `38cf4c0` |
| 2026-11-14 | M10.2, E3's report (`e3_mixture_10k.figures`, cost numbers added) and study 21 (`studies/21_naive_comparison.py`): E3's set regenerated on the laptop and checked against its truth; the generalised Lomb–Scargle periodogram on the same 10⁴ stars (detection at 1% FAP, νmax from the highest peak, Δν by scaling, formal errors). Lab notebook A20 "The classical pipeline on 10⁴ stars, and against the periodogram"; open questions renumbered A21 | `5971036`, `a3085ef` |
| 2026-11-14 | M10.2, A20 reframed (the hierarchical model, well-calibrated prior, against the periodogram): the self-challenge set summarized (no misspecification), the generalised Lomb–Scargle method written out, a bias table by signal-to-noise (`notes/tables/naive_bias.tex`: mean log error of νmax +0.001 dex for the hierarchical model, +0.332 for the periodogram); the method named the hierarchical model in study 21's figures and numbers | `ba8c0af` |
| 2026-11-15 | M10.4, study 20 run (10 models, ~3 min each on the laptop): every SDE learns the shapes; steps must be spaced in log-SNR (VP and cosine fail with uniform t at σ₀ = 1e-4); the straight path best (density error 0.33 nat, IS efficiency 91% at 32 steps), cosine close, VE needs ≥32 steps, TSVE worst; the density error floors at ~1/3 nat and the narrowest posteriors (10⁻³) are poor under every SDE, so the next lever is the head's training; training t in log-SNR does not help. Lab notebook A21 "Choosing the diffusion" (decision proposed); open questions renumbered A22; figures simplified, large type | `270b97c` |
| 2026-11-15 | M10.4, A21 extended: a table of the five SDEs (generated by study 20, with the share of training at low noise); the sampler (why the probability-flow ODE here, Heun on a log-SNR grid, the density); every linear SDE is VE in x/μ, so VE's rules for σ_min, σ_max and the training schedule carry over once training draws λ; the real problem's narrowest posteriors (~3e-5, coherent modes) and the steps they need; why an energy (MH/MCMC corrections, a known target at t≈0); added scores (exact term, plug-in, denoised mean, taper, exact correction at the end) against conditioning on Λ, decision proposed; A22 updated | `9029301` |
| 2026-11-15 | M10.4, design revised (lab notebook A22, study 22; open questions renumbered A23): a hybrid per star, the head locating and the exact likelihood shaping the narrow posteriors (coherent modes at high S/N: ≤21% of E3's bright stars below 10⁻², ~1–3k A100-h at 10⁸); the hierarchy through one Λ-free energy head and the known ratio r_Λ (Fisher-identity gradients, annealing, mixture summaries; A18's debiasing kept), against A18's population head and Λ-conditioned flow; what the energy buys (density values in one pass: MH correctors, exact correction to −E + log r, annealing) and does not (PF-ODE stiffness is the SDE's clock); decisions proposed | `61494a1` |
| 2026-11-15 | M10.4, A22 §6 "The narrowest posterior the head represents: a design target" (study 22 extended: `notes/tables/narrow_target.tex`): w_min as a design input setting σ̃_min, steps (∝ log 1/w_min), the network's Lipschitz (≈ s/2w_min, from EDM's preconditioning, which our energy is) and the exact tier; the t → 0 singularity (clock, score, arithmetic) ⇒ everything in λ, the head conditioned on λ; Tweedie's second order (Cov[ε|x] = I + σ²∇s: the bound ∇²E ⪯ I/σ² as a check and soft penalty; the second-order loss for the density); three routes to the Lipschitz bound (architecture certified, Muon, loss); decision proposed: first target 10⁻³, aim 10⁻⁴ | `6aec4b2` |
| 2026-11-15 | M10.4, the head is told the noise level: `HeadConfig.conditioning` (default "log_snr": Fourier features of λ's position in [λ_min, λ_max] and λ/8; "time" keeps study 20's Fourier(t/T) and λ/8), a test that the λ features resolve the last nats before the data. Study 20 extended with a head told λ per SDE (`notes/tables/diffusion_conditioning.tex`, figure k04): no measurable gain overall, slightly worse at 10⁻³ within one seed's noise (the t heads had λ/8 already); λ kept as the default for a design written in λ. A23: the zoom stack (a few tame models, each zooming on the last, with demodulation of the light curve), raised for later | `907eff8` |
| 2026-11-15 | M10.4, study 20 corrected: drawing λ uniformly in training is decisive at the narrow end (at 10⁻³ VP's efficiency 0.10 → 0.54, cosine 0.14 → 0.51, straight 0.18 → 0.40; VE unchanged, its t being log σ: why VE looked best at narrow widths), slightly worse over all widths, which is what the medians had shown; `notes/tables/diffusion_training.tex`, figure k05; A21's results, discussion, real-case section and decision revised (λ drawn uniformly; cosine proposed, VP equivalent), A22 and A23 follow | `e31e3dd` |
| 2026-11-15 | M10.4, A22 §6 simplified: no Lipschitz constant chosen (resolution set by σ_min = w_min/10; sharpness constraint Tweedie's ∇²E ⪯ I/σ_t² as a hinge; the second-order Tweedie term, one weight to tune); Adam with EMA for encoder and head (Muon/Polar Express only an optional encoder speed test). Study 22 extended with the catalogue's compute against w_min at 10⁸ stars (`notes/tables/narrow_compute.tex`, figure y02): ~3.8k A100-h at 10⁻², ~1.9k at 10⁻³, flat ~1.7k below 10⁻³·⁵, head samples dominating | `14bdd8f` |
| 2026-11-15 | M10.4, A22 §7 "Importance sampling or the exact tier": both routes exact, differing in the proposal; efficiency ε ≈ e^{−s²} from log-normal weights (study 20 extended, `notes/tables/diffusion_lognormal.tex`, figure k06: holds below ~0.5 nat, heavier tails beyond), the Pareto tail of a too-narrow head (k = 1 − σ_q²/σ_p²) and PSIS's k̂; the rule: importance sampling on the head with N = N_eff/ε below s* ≈ 1 nat (ε ≈ 0.33) and k̂ < 0.7, the exact tier beyond; calibration on validation stars and a 64-evaluation pilot (~280 A100-h at 10⁸, study 22); decision proposed | `3275a46` |
| 2026-11-15 | M10.4, study 23 (lab notebook A23; open questions renumbered A24): adaptive and stiffness-aware solvers for the probability-flow ODE on three λ-trained heads. The solver is not the limit at width 10⁻³: converged (512 steps) the total error is still 0.7–0.8 widths, efficiency ~0.4; integration error at 32 steps is a fifth to a quarter of the total. Adaptive steps save ~2× at a given integration accuracy, the stiffness rule Δλ = c/ρ (exact Jacobian of the energy) the most economical; coarse steps can flatter the total error; the reverse SDE beats any converged ODE at the narrow end. Decision proposed: the stiffness rule as a sampler option | `20c1862` |
| 2026-11-15 | M10.4, the stiffness grid in the package: `score.stiffness_flow`, `grid="stiffness"` (with `c`, default 0.25) in `sample_ode`, `log_prob` and `PosteriorModel.sample/log_prob` (ODE only); Δλ = c/max(ρ, ¼), ρ the drift Jacobian's norm in λ-time (forward-mode through the score, added score included); the floor keeps the density's divergence resolved where the flow is still; tests: the fresh head's reference Gaussian under every SDE, the posterior model | `1464e63` |
| 2026-11-15 | M10.4, the model book's Part II, "Amortized inference": B8 (the plan at a glance: pipeline diagram, what is built and designed, the guarantee, the compute against w_min), B9 (the training data), B10 (the star encoder), B11 (the score head: diffusions as VE in x/μ, everything in λ, the energy as EDM's preconditioning, the loss, Tweedie's bound, the samplers and the density), B12 (the route of each star, the energy's samplers, the population through r_Λ and the debiasing); designed elements tagged; Part I named "The model and the exact pipeline", B7 "The exact pipeline and its cost", B0 gains the two ways to run the model and the new modules; the amortized modules' docstrings point to B9–B11 | `5b21f23` |
| 2026-11-15 | M10.4, the scaling run planned (lab notebook A24, study 24; open questions renumbered A25): the head on study 20's targets extended to widths 10⁻⁴·⁵ (σ₀ = 10⁻⁵·⁵), cosine and VE × width 128/256/512 × first-order / second-order α = 0.3 / 1, to 4×10⁵ steps with checkpoints, 24 runs as one GPU array (~20–30 GPU-h expected, ≤ 72 worst case, < 0.5 GB on ceph); measured: total and integration error, density error, efficiency, Pareto k̂, Tweedie's bound, coverage; decides w_min, α, the SDE, size and training length, and the triage's calibration s(w), k̂(w). To build first: the second-order loss and hinge, PSIS k̂, the study and its task, a one-task smoke run | `c3e66e6` |
| 2026-11-15 | M10.4, the scaling run built (not run): `HeadConfig.second_order_weight`/`tweedie_weight` (the second-order Tweedie term and the hinge on ∇²E ⪯ I/σ², off by default), `amortized.importance` (efficiency, PSIS k̂, tested on Gaussian ratios), `amortized.benchmarks` (study 20's targets moved in `01324f1`, then a width-range parameter, `train_head` with checkpoints, `evaluate_head`), `score.integrate_ode`, the tasks `scaling-run`/`scaling-summary` (`tasks.scaling`, 24 configurations), studies `24_scaling_run.py` (24-task GPU array + summary, figures x01–x02, table) and `24_scaling_smoke.py` (the slowest configuration, 5000 steps); laptop CPU timing: 12 / 67 / 387 ms a step (W 128, W 512, W 512 with the second-order term); tests | `9fd77d5` |
| 2026-11-15 | M10.4, study 24's GPU tasks sized to their use: 1 CPU and 8 GB each (was 4 CPUs, 32 GB): the step runs on the device, and Slurm charges allocated cores × time; the array's worst case 96 CPU-h instead of 384. Earlier GPU runs (E0–E3) reserved 8 CPUs a task, most of the ~746 CPU-h used so far | `9cb4dd8` |
| 2026-11-15 | M10.4, the design reasoned from necessity (lab notebook A25; open questions renumbered A26): the critical path is the exact likelihood on a random subsample, an amortized sampler with a normalized density resolved to ~10⁻³, and selection; the debiasing removes any bias of the cheap estimate (the log-of-a-Monte-Carlo-average included), so the head's quality buys compute, not correctness; energy, second-order loss, exact tier, w_min = 10⁻⁴ become optimizations to measure. Study 24 reframed as a benchmark of the head (A24): score network (`ScoreHead`, `HeadConfig.parameterization`, `build_head`, density via `score_jacobian`) against energy × first/second-order loss × cosine/VE, width 512: 8 runs (≤ 32 GPU-h, 32 CPU-h); new metrics in `amortized.benchmarks`: the population error of three estimators against a closed-form ∂Λ log I, the tails' density error, score and divergence errors by noise level, learned against true paths. CPU timing: score 42 / 220 ms against energy 71 / 403 ms a step (first / second order, width 512) | (this commit) |
| 2026-11-16 | M10.4a checkpoints: `amortized.checkpoints`, `score_models`' layout in JAX (`hyperparameters.json` flat, the SDE's name and fields included; `script_params.json`; `checkpoint_step{s:07d}_{n:03d}.eqx`; `optimizer_{n:03d}.eqx`; `loss.txt`), written once and refused for a different model, nothing deleted; `load_model` rebuilds a head from its directory alone (both heads, round trip tested); the scaling task saves every checkpoint in `run_<i>/` (from the next run; `scaling-v0` writes the final weights only); M10.4b–e planned, composition parked | b8e66fd |
| 2026-11-16 | M10.4a, retention and the portable model: only the latest optimizer state kept (twice the weights; needed only to resume), `keep` prunes the oldest weights when no post-hoc average is wanted (a width-512 head is 17 MB a checkpoint); `export_model`/`load_portable`: one file per chosen model (a JSON line with the hyperparameters, source checkpoint and training settings, then the weights), what leaves the training directory | c86dff9 |
| 2026-11-16 | M10.4b the trainer: `amortized.trainer.fit` (moved there first, `19debb5`): data drawn on the device (a function of the key) or from an iterator (the stream); per-step keys fold_in(key, i), so a resumed training draws what the uninterrupted one would (tested: twelve one-step runs equal one run of twelve); warm-up then cosine, inverse square root (EDM2) or constant; clipping; the moving average as Karras's power law (σ_rel, default 0.05, ~0.9999 at 2 × 10⁵ steps) or a classical decay with warm-up; checkpoints at listed steps, every N steps or minutes, at the end and when `max_seconds` runs out (then it stops, to be rerun with the same path); `optimizer_{n}.eqx` holds the online weights and Adam's moments. `train_head` and the scaling task go through it (scaling-v0 ran the old loop: 0.9999 without warm-up) | 35efe26 |
| 2026-11-16 | M10.4c solvers: `amortized.solvers` (moved from `score` first, `27e327a`): explicit Runge–Kutta by name (Euler, Heun, RK4; one Butcher-tableau integrator shared by sampling and the density), Euler–Maruyama, `sample(…, method)`; EDM's ρ = 7 grid beside the λ and t grids (its λ steps grow towards the data); the posterior model takes the names. Tested on the reference Gaussian, whose flow and density are exact: orders 1, 2, 4; density error at 64 steps (VE, λ grid) 1.6 nat Euler, 0.05 Heun, 4 × 10⁻⁵ RK4 | 687225e |
| 2026-11-16 | M10.4d, the default training configuration (decision; model book Table B11, A24 points to it): EDM's (Karras et al. 2022) with a standard architecture. Code: c_out = σ_d in both heads (our energy was EDM's preconditioning up to that factor), `HeadConfig.loss_weighting` "edm" (w = 1 + σ̃²/σ_d², unit weight on the output) by default, `time_sampling` "log_snr" by default (not EDM's log-normal, which draws below σ̃ = 10⁻³ once in 10⁶); `Training` defaults Adam 10⁻³, 10⁴ warm-up then constant, clip 1 (gradient norm logged), power-law σ_rel = 0.05, 2 × 10⁵ steps. Only α is tuned. Post-hoc EMA (σ_rel 0.05, 0.10) is M10.4e | f5df4f0 |
| 2026-11-16 | M10.4e post-hoc EMA: the trainer tracks power-law averages (default σ_rel 0.05, 0.10; their state resumable) and saves snapshots every 5000 steps (`checkpoint_step…_emalength…_m.eqx`, never pruned); `amortized.posthoc.synthesize`: profile weights by least squares on the bordered system with Σx = 1 (unconstrained, a few snapshots rescale the network by a few percent), condition number, largest weight and profile error returned and checked, float64 accumulation one snapshot at a time; `export_posthoc` writes a portable file. Tested: a tracked average reproduced exactly; σ_rel 0.08 synthesized from 0.05 and 0.12 within 0.24% of the 0.05–0.08 spread (40 snapshot steps, profile error 0.3%). The scaling task tracks none (11 GB) | f1a38fd |
| 2026-11-16 | M10.4, study 24 v1 prepared: `scaling-v1`, the same eight runs in the default training configuration (the trainer, EDM's preconditioning and weighting, constant rate, power-law average), each run saving its head at every checkpoint (~1.0 GB, ~75 files on ceph; no post-hoc snapshots); v0 kept as the comparison; A24 §"The second run" | 2901cef |
| 2026-11-16 | M10.4, study 25 (`studies/25_training_stream.py`) and lab notebook A26 "The training stream" (open questions renumbered A27): the prior as a table (`notes/tables/stream_prior.tex`), six training light curves (r01), Gaia's sampling as a training distribution (r02: transits 59–205 from the 5th to the 99th percentile, 67 near the ecliptic against 146 at |β| ≈ 45°; rows median 222, 99th percentile 495); why the mix matters (the loss's attention goes to common light curves, the information to long ones), why choosing it is free (q(position) drops out of p(θ | x, position)), options (flatten in log transits, by information, hybrid with the exact sampler above a cap); reweighting the present library would use an effective 225 positions of 16 048, so the library itself must be built flattened; decision proposed; M10.4f–g added | d0b755a |
| 2026-11-16 | M10.4, decision (lab notebook A26, accepted): train on the sky's mix of light curves, no flattened library (M10.4g dropped); flattening costs measured by study 25 (mean transits 97 → 139, attention ×2.4, the |β| ≈ 45° band 12% → 36% of draws, the bulk 50% → 22%); the stars the network serves poorly go to the exact likelihood by A22's per-star pilot (ε, k̂), not by a cap on transits; every metric by sampling regime and by posterior width; E4 reports the flagged share by regime; coverage in information defined without the population (every decade of posterior width); `max_rows` stays 1024 (a guard, not an input size). Model book Appendix BA: how a transformer reads a light curve of any length (weights not sized by n, attention n², padding, batching by length); B10 points to it | e316e1a |
| 2026-11-16 | M10.2, study 26 prepared (`studies/26_prior_ablation.py`, run `e3-prior-ablation`): is E3's accuracy the model's or the prior's? E3's stored solar-like likelihood grids reweighted under three νmax priors (`validation.prior_ablation`: the stored population prior, flat in log νmax over the grid, a 0.3 dex log-normal at the population's centre; masses rebuilt from the cells, exact for the population prior), no likelihood recomputed; tasks `prior-ablation` (one per E3 shard, reading `../e3-mixture-10k`) and `prior-ablation-summary`; figures z01–z02 with the periodogram from study 21's cache; 100 one-CPU tasks of ≤ 20 min | 1f56218 |
| 2026-11-16 | M10 experiments planned: M10.4h (the exact likelihood batched for importance sampling), E4 (the amortized posterior on the one-mode slice), E5 = M10.5 (the nested template against E3), E6 = M10.6 (population inference with debiasing on simulated surveys, a toy population first), E7 before M10.7 (a DR4 rehearsal) | 4b426f9 |
| 2026-11-16 | M10.4f the stream into the trainer: batches padded to a ladder (`stream.PAD_LADDER`, 64–1024 rows, ≤ 5 compiled shapes); checkpoints of whole posterior models (`posterior_model`: encoder, head, space; export and reload tested); task `train-posterior` (the loader into `fit`, default configuration, one-mode slice or `--template`, validation loss at checkpoints, the loader's waiting share, a time budget that fails the task (`TrainingIncomplete`) so `resubmit` resumes it) and `train-summary`; fixes: the gradient clip's float64 norm (from the encoder's fixed frequencies) promoted every weight to float64, every update now keeps each leaf's dtype; a dead loader worker no longer hangs the GPU; `studies/e4_loader_smoke.py` (3 × 3000 steps on an A100 with 2, 4, 8 workers) sizes the CPUs per GPU; A26 updated | 9299fa0 |
| 2026-11-16 | M10.4, study 24 v1 results (lab notebook A24 "Results", decision accepted): the score network on the cosine SDE is best and cheapest (at width 10⁻³ IS efficiency 0.91, density error 0.32 nat, 2.7 ms a step; the energy 0.44 on cosine); the second-order term buys nothing at twice the cost; cosine beats VE (0.64); every head falls off below 10⁻³ (0.41 at 10⁻³·⁵). v0 never ran (activation). Code defaults: `HeadConfig` parameterization "score", SDE cosine with σ(ε) = 10⁻⁵ (`COSINE_EPSILON`); model book B11 updated (the head used, table rows) | (this commit) |
| 2026-11-16 | M10.2, study 26 results (lab notebook A20 "The model or the prior?"): on E3's 5012 solar-like stars, νmax right 21% periodogram, 54% GP + broad prior, 65% GP + correct prior: the model gives 33 points, the prior 11; above S/N 2 the prior is irrelevant (88 against 90%) and the periodogram loses 23% to a neighbouring radial mode; below 0.5 the broad prior is barely better than the periodogram (13 against 11%) and biased +0.27 dex; z01 redrawn at a glance (three methods and a PP plot, large type) | c78d261 |
| 2026-11-16 | M10.4, study 27 prepared (`studies/27_second_order_ablation.py`, run `second-order-v0`): the second-order term separated from the hinge, its weight varied and the seeds repeated on the chosen head ((α, η) ∈ {(0,0), (0,1), (0.1,0), (1,0), (1,1)} × 2 seeds), the density also by RK4 at 128 steps (samples and density from the same flow) beside Heun at 32: `scaling-run --grid second_order --accurate-steps N`, `benchmarks.evaluate_head(accurate=…)`; 10 A100 tasks ≤ 2 h | (this commit) |
| 2026-11-16 | M10.4, study 27 results (lab notebook A24 "The second-order term, ablated"; decision accepted): with the density by RK4 at 128 steps, α = 1 lowers the density error at width 10⁻³ (0.43 → 0.34 nat, efficiency 0.80 → 0.88) and raises it at 3 × 10⁻³–10⁻², equal over all widths (0.36–0.39), a worse population error (0.0011 → 0.0015), 4.8 against 2.7 ms; the hinge alone changes nothing; Heun at 32 steps flatters first-order heads by ~0.1 nat at 10⁻³ (why study 24 saw no gain). α = η = 0 stays. One first-order run went NaN near step 1.38 × 10⁵: the trainer now skips non-finite steps (weights, moments, averages kept; `Result.skipped`, reported by `train-posterior`; tested with NaN batches); the study leaves diverged runs out of its means | (this commit) |
| 2026-11-16 | M10.4, design (lab notebook A27 "The instrument under an amortized network", decision accepted; open questions renumbered A28; model book B12 "The instrument, learned from the data", designed): instrument terms correct the network's input (drift subtracted, error scale and jitter folded into σ, bad-epoch rows removed), never a retraining; training with a residual drift and no t₀ in the context; on DR4 the drift learned by EM over the instrument on a random subsample (robust common-mode start; network posteriors weighted by the exact likelihood; the drift as one Gaussian solve), jointly with Λ. M10.4i added (the stream and held-out sets), M10.4h and E6 extended | (this commit) |
| 2026-11-16 | M10.4, A27 "How many stars, and which": the loop's subsample sized (10⁴ against noise, 10⁵–10⁶ against the giants' slow variability), its cost per iteration (network + IS ~1 A100-h at 10⁵; the exact pipeline ~200, used once at 10⁴ as a check); the drift preferably from quiet stars by one exact solve, selected without a network (CMD and flags, the drift-free FoV difference, the exact constant model in the loop); A18's bad-epoch flag token superseded by removing those rows; E6 extended | (this commit) |
| 2026-11-16 | Study 28 planned (lab notebook A27): how much our signal model adds to the drift's calibration over quiet stars alone; each star's Fisher information on the drift against a quiet twin, with and without its signal model, by period, ν_c, amplitude and colour; then the attainable error with DR4's counts | (this commit) |
| 2026-11-16 | M10.4, decision (A27 "The band ratios", model book B4 designed): band ratios become each star's parameters with a prior from its measured T_eff (black-body law at the pivot wavelengths, r_BP ≈ 1.21, r_RP ≈ 0.80; log-normal scatter 0.15, conservative); simulator draws them, the head infers them beside θ, the exact likelihood takes them; `stars.band_ratios` (law and draws); M10.4i and M10.4h extended; the M5 grid pipeline keeps the constant for now | (this commit) |
| 2026-11-16 | Study 28 built (not run): `star_inference.drift_information` (a star's Fisher information on the drift, Woodbury over its own columns; tested against dense), `validation.drift_calibration` (four readings against a quiet twin: model, law ratios while the star scatters (the sandwich), white, G only), `stars.band_ratios` (the law and draws), `Challenge.signals` (each star's simulated signal kept), tasks `drift-information` and `drift-information-summary`; `studies/28_drift_information.py` (run `drift-information-v0`: 10 + 20 CPU tasks of 200 stars, ≤ 30 CPU-h, figures i01–i02, numbers `dcal…`). First finding while testing: with three bands the other two predict the signal in G, so a G drift stands out even under a loud signal; a loud star sparsely sampled loses drift information at every period, not only near its own | (this commit) |
| 2026-11-16 | M10.4f, `e4-loader-smoke` failed: out of GPU memory (44.7 GiB asked) in all three tasks. Every pool's longest stars filled one batch of 256 padded to 1024 rows, and attention keeps B·H·L² weights a layer for the gradient (~175 MB a star at 1024). Fix: batches under a memory budget, B(L) = B₀ min(1, (512/L)²) (`stream.cut_by_length`, used by `buckets` and `heldout_batches`): 256 stars up to 512 rows, 64 at 1024; tested; model book Appendix BA. Resubmit the smoke run | (this commit) |
| 2026-11-16 | M10.4f, `e4-loader-smoke` results (resubmitted after the batching fix; lab notebook A26): all three trainings ran 3000 steps, none skipped, validation loss 2.66 → 2.62; the step waited 64 % (2 workers), 44 % (4), 12 % (8) of the time; the step's own time 0.074 s, so the GPU asks ~3100 stars/s, a worker gives ~450 (less at 8, contention): ~7 workers just keep up; 2 × 10⁵ steps take 4.1 GPU-hours. Numbers `lsm…` | (this commit) |
| 2026-11-16 | M10.4f, decision (A26): a stream training runs 12 loader workers on 13 CPUs, 24 GB, 6 h for 2 × 10⁵ steps (~60 CPU-h, ≤ 78, against ~5 GPU-h); `train-posterior`'s default `n_workers` 4 → 12 | (this commit) |
| 2026-11-16 | M10.4i (1/4): t₀ removed from the star's context (`stream.CONTEXT`, 7 entries; `encoder.context_features`, 11 features); the network reads time only as intervals (A27); model book B9, B10 | (this commit) |
| 2026-11-16 | M10.4i (2/4): the `calibrated` preset (`ChallengeConfig.calibrated`, A27): the default systematics with the instrument applied to the input: the drift replaced by a residual of rms 10⁻⁴ (`drift_residual`, steps scaled alike), the rows inside the shared bad epochs removed (`drop_bad_epoch_rows`), each star's band ratios about the law with a 15 % scatter (`band_ratio_scatter`); blends, outliers and unusable rows kept. It is the stream's default (`stream.PRESETS`; loader, `training-set`, `train-posterior --preset`); tested | (this commit) |
| 2026-11-16 | M10.4i (3/4): the band ratios join θ (`stream.PARAMS`: A, ν_c, Γ, s, c, r_BP, r_RP, read from each star's truth) and the head's space (`ONE_MODE` = (A, ν_c, Γ) + the ratios, `TEMPLATE` all seven; log₁₀ r centred on the law at 4000 K, scaled by three scatters); `ONE_MODE_SIGNAL` keeps the benchmarks' 3-D heads; held-out sets without ratio columns (v0) read as the old constant (1.4, 0.8); model book B4, B9 | (this commit) |
| 2026-11-16 | M10.4i (4/4): each held-out shard also writes `instrument.h5` (the drift left in the data on its grid, the shared bad epochs, the preset's instrument settings: `stream.write_instrument`/`read_instrument`); `training-set` defaults to the calibrated preset; study `m10_heldout_v1.py` (the library and the one-mode validation and test sets, 10 shards of 10⁴ each, calibrated; 61 files, ~1 GB on ceph; CPU, ≤ 5.5 CPU-h). M10.4i done | (this commit) |
| 2026-11-16 | M10.4i, the ratios standardized by each star's own prior: φ_r = (ln r − ln r_law(T_eff)) / s_r, exactly the head's reference N(0, 1), so a fresh head is exact in the ratios and the network learns only what the data add (`ParameterSpace.forward/inverse(…, teff)`, `parameters.ln_ratio_law`, T_eff from the context in `PosteriorModel`; 4000 K when missing); model book B9 | (this commit) |
| 2026-11-16 | Study 29 built (not run): the training prior's edges, a box against super-Gaussian shoulders, rather than a probit or mirror map, which would bend log-Gaussian populations and the guidance term (A27); `amortized.prior_shapes` (exact targets: truncated normal, inverse CDF on a grid, normalization checked against quadrature), task `prior-shape-run` (summary by `scaling-summary`), `studies/29_prior_shape.py` (6 GPU tasks ≤ 1 h, figures a01–a02, numbers `psh…`) | (this commit) |
| 2026-11-16 | Planned: the ablation "why not amortize everything" (A28): study 30 (the heads' families on Λ-free benchmarks: score network, flow matching on the straight path, a normalizing flow) and a second arm of E6 (A18's Λ-conditioned design against ours, same encoder, simulations and budget). A27 records why the head infers the band ratios (no Woodbury, no conjugate prior; quadrature 10–25× the cost; prior draws wasteful on bright stars). A28's duplicated block (one section repeated, two multiply-defined labels since 2026-11-14) removed | (this commit) |
| 2026-11-16 | M10.4h (1/3): `amortized.exact`: the exact likelihood at the head's draws (θ, r), batched over stars (`vmap`) and draws (`lax.map` in chunks) on `batched_evidence`'s packing, the nested template's kernel with the star's own band ratios, every object nuisance integrated, the outlier mixture by EM (equal to `StarData.loglike` to 1e-6 nat, tested); the training prior's density in (θ, r) with each star's ratio prior (normalized, tested); `importance_log_weights`, `assemble`, and `check` (draws and density from the same flow, RK4 at 128 by default: weights, ε, k̂ per star). The residual drift (10⁻⁴) is not modelled. Next: the outlier EM's accuracy, the drift's M-step | (this commit) |
| 2026-11-16 | Recorded (A28, three open questions; plan item before DR4): how pure a preselected red-giant sample is (long secondary periods the largest contaminant; binaries, Miras, semiregulars; fractions to measure on Gaia DR3's long-period variables); how flexible the template must be (a long-secondary-period term, dipole modes, free granulation, a coherent component; by a misspecification study); how uncertain the band ratios are (extinction leaves relative amplitudes unchanged; TiO below ~3800 K; scatter by T_eff; the reference likelihood stays exact at each draw) | (this commit) |
| 2026-11-17 | Study 29 run (`prior-shape-v0`) and written up as its own chapter, A28 (open questions renumbered A29): in the median the box, p = 8 and p = 4 are alike (efficiency ≥ 0.99), but for narrow posteriors at the box's walls its efficiency falls to 0.34, k̂ to 0.88 and up to 14 % of samples land outside; both super-Gaussians stay ≥ 0.96 everywhere. Worst-case numbers added (`psh…Min/Max`). Decided: p = 4 (worst k̂ 0.35, below 0.5 everywhere); physical limits never crossed, the coordinates affine in the logarithm except near one (A28, "The reparametrization": the constraints, the maps, figures a03–a04 of the prior's regions): Q's coordinate becomes log₁₀(Q − ½), core from Q = 1 (`amortized.parameters`, test); A's becomes log₁₀(A/(1 − A/A_max)), A_max open (a cap in log A would be a wall at φ ≈ 1.2); model book B9 updated | (this commit) |
| 2026-11-17 | Recorded (A29, "Misspecification and scope"): the flux Gaussian process fails at large amplitude, a log-flux model breaks the likelihood's structure; selection or mixture, chosen by the science; the template still a toy; a per-star bias matters past s/√N; amortization hides misspecification. Five candidate targets (T1–T5) drafted from the science case, their dependency graph (figure A29.1) and ranking by new capabilities; decided T1 first. A28: the amplitude's cap is the flux model's validity, set by T1's domain | (this commit) |
| 2026-11-17 | PLAN revised on the science goal: a "Science goal" section (T1: the seismic scaling relations at high luminosity, its domain, population quantities, anchors, what it is not); M10 rewritten as the linear path T1.1–T1.11, every open item placed on it or under "After T1" (nothing removed); M5's open items, M3.7, M5b, M7 and the real-data systematics marked after T1; Status updated | (this commit) |
| 2026-11-17 | The model book scoped around T1: Part I the model (B1 data, B2 signals, B3 noise, B4 likelihood, B5 the population: the stellar relations), Part II amortized inference (B6–B10); the appendices keep what later goals need (BB the evidence per class, BC the exact pipeline, BD the classes and their mixture, moved from B2 and the population chapter, BE the energy's samplers, moved from the catalogue chapter); labels and files unchanged, every live textual chapter number renumbered (109, in code, notes, design and the plan's items; dated logs kept) | (this commit) |
| 2026-11-17 | Designed (lab notebook A29, a new chapter; open questions renumbered A30): the encoder's rows as a Z score through a per-star marginal outlier mixture with their responsibility, the scale kept in the context; a skip of the star's context into the head; study 32 (the ablation) planned; T1.3b added to the path | (this commit) |
| 2026-11-17 | T1.3b built: `amortized.input_mixture` (each band's marginal outlier mixture by EM from a robust start; rows as Φ⁻¹ of its CDF and their responsibility; strictly increasing, padding ignored), the encoder's options `inputs` ("raw", "mixture": the bands' presence, log s, s/σ̃ and μ/σ̃ in the context) and `skip` (the output [z, g(context)], the head sized by `output_size`; checkpoints round-trip), `train-posterior` options, tasks `posterior-check` (ε, k̂ and the truth's rank against the exact likelihood on fixed validation stars) and `check-summary`; study 32 (`studies/32_input_ablation.py`, 4 arms × 2 seeds, 8 training + 8 check A100 tasks, figures aa01–aa02, numbers `iab…`) | (this commit) |
| 2026-11-17 | Study 33 built (A24): the straight path at study 24's scale, its own λ range and cosine's (`--grid straight`, `tasks.scaling.straight_matched`), two seeds, RK4 densities; read against cosine (second-order-v0) and VE (scaling-v1); figure ab01, numbers `sp…`; T1.3c added | (this commit) |
| 2026-11-17 | T1.1 done (study 34, lab notebook A30): `amortized.domain` (the cuts, `observables` with the encoder's robust G scale, `in_domain`, `select`); 2 × 10⁴ stream stars: 57 % pass, ŝ_G/A = 0.92 ± 0.25, p(S | A) crosses ½ at A ≈ 0.11 at every magnitude and period; the Δν prior today holds 2 % of the worst corner population at the lowest frequency, the proposed width w(ν) all of it (efficiency ≥ 0.05). The open questions moved to Appendix Q. Model book B7: the domain and the coverage rule | (this commit) |
| 2026-11-17 | Δν in orders (A30): `TemplatePrior.orders_range` (1.2, 15) replaces the clipped log-normal factor; `simulation.template_prior.super_gaussian`, `orders_coordinate`; the head's coordinate log₁₀(n − 1) (`amortized.parameters`, triangular in ν_c) and the exact prior's density (`amortized.exact.log_prior`), tested (e^{−|φ|⁴} variance, n > 1, independence of ν_c, normalization in c); study 34's coverage redone against a broad hyperprior (0.15 dex): every population above n = 1.1 covered, efficiency ≥ 0.22 broad, ≥ 0.016 narrow; A30's section on guidance against conditioning; model book B2, B7 | (this commit) |
| 2026-11-17 | T1.2 (most): the training prior's soft edges built (A28, A30): `TemplatePrior(edges="soft")` draws the head's coordinates of A (cut at 0.5), ν_c, Q (log₁₀(Q − ½)) and n from e^{−|φ|⁴} (`super_gaussian`, `super_gaussian_upto`); `TemplatePrior.coordinates` is the one definition the head reads; `exact.log_prior` is e^{−|φ|⁴} × the Jacobian, the amplitude's truncation normalized (tested: each coordinate's variance, the cap, the density integrating to one in A, ν_c, Γ); `edges="box"` keeps the earlier prior; the loader's `domain` filter and `train-posterior --domain`; m10-heldout-v1 stores every star, the domain applied at evaluation | (this commit) |
| 2026-11-17 | Studies 32 and 33 read (A29, A24). 33: the straight path matched to cosine's λ range equals cosine (efficiency 0.83 against 0.80 at width 10⁻³, density error 0.40 against 0.43 nat), at its own range it is behind (0.68); the range, not the path, matters. 32: no gain from the Z-score inputs or the skip at 5 × 10⁴ steps (the skip neutral, the Z score slower); in every arm faint stars keep ~0.7 of their samples and detected stars ~0.01–0.02 (k̂ > 0.7 for ~90 %), though calibrated against the truth: T1.3d added to find out why. Study 33's loader leaves diverged runs out | (this commit) |
| 2026-11-17 | Colour from T_eff (A30, provisional): `stars.colours`, Mucciarelli, Bellazzini & Massari (2021) for giants (b₀…b₅ from their Table 1, 83 K over (BP − RP)₀ ∈ [0.33, 1.81]), inverted on its rising branch, extrapolated below 3900 K with a 150 K scatter, a reddening Exp(0.1 mag), the bands' mean magnitudes following the colour; `ChallengeConfig.colour` ("teff" in the calibrated preset, "fixed" by default); `stream.draw_stars(overrides=)`. Metallicity recorded in Appendix Q (held). The fast suite marked down to ~15 s in parallel (68 tests ≥ 2.5 s moved to the slow set) | (this commit) |
| 2026-11-17 | Study 35 read (A29, T1.3d): the exact likelihood is the simulator's for 23 of 24 detected stars (Δ median 2.3, as χ²₅/2), one bright star fails badly; 25 % of detected stars have ν_c narrower than the head resolves (offsets of hundreds of widths; to the exact tier); the rest centred but ×1.6 too broad, density off by ~30 nats, efficiency 0.04 (E4 re-measures). The drift study's numbers, deleted by study 37's first version (its prefix `dr` caught `drift`), restored. The forecast on MIST isochrones (d30124c) | (this commit) |
| 2026-11-18 | T1.3e: the exact likelihood's outlier component heavy-tailed (Student-t, a Cauchy in the reference likelihood), after study 35's failing star (a foreign BP transit at 58 × the flux; Δ 5 × 10⁴ → 1.9); study 35's `--outlier-star`, numbers `heavy…`; A29, model book B3 and B4 (B3's claim that a broad Gaussian bounds a row's pull logarithmically corrected) | (this commit) |
| 2026-11-18 | T1.3f built: study 39 (A32), the head along its training run, every checkpoint under three solvers against a fine reference, with PQMass and MIRA (`validation.distribution_tests`, tested on known cases; task `checkpoint-weights`, `detected_weights.diagnose` split into reusable pieces, study 35 unchanged); run `training-curve-v0` to submit. T1.2's super-Gaussian prior ticked (built 2026-11-17). Study 40 (capacity sweep) planned | 7fa1db4 |
| 2026-11-18 | T1.3f, study 39 v1 (decided: heads train to 5 × 10⁵ steps however flat the loss): E4's configuration trained to 5 × 10⁵ steps and diagnosed at six log-spaced checkpoints (the diagnostic's stars drawn as the head is trained: soft prior, colour from T_eff; checkpoints chosen by step); the validation loss also at six fixed noise levels (`score_matching_loss(..., log_snr)`, `validation.json`'s `validation_by_noise`, figure ah02); `train-posterior`'s default 5 × 10⁵ steps; model book Table B11. v0 (study 32's checkpoints) run on the laptop | 056a74f |
| 2026-11-18 | T1.3f: study 39 v1 gains the encoder's capacity arm (width 256, 3.3 M parameters against 0.84 M, the head unchanged; stages `*-wide`, 24 h training; figure ah03, numbers `tcWide…`, paired star by star) | ad00155 |
| 2026-11-18 | `m10-heldout-v2`: v1's held-out sets drawn again from the current code (v1 was planned on 2026-11-16, before the soft prior, 64fd1eb); study 39 trains and validates on v2 | (this commit) |
| 2026-11-18 | T1.9: the DR3 epoch fixtures fetched again (the flat INDIVIDUAL layout retired: DATAMODEL_STANDARD and DATAMODEL_GAIA, both kept); the flux→magnitude test runs on them (< 10⁻⁴ mag in G, BP, RP). Study 41 built (DR3 before the archive closes on 2026-11-25: T1's giants with epoch photometry, the Kepler field; `studies/gaia_archive.py`, offline tests). The reader's design from the DR4 draft data model | (this commit) |
| 2026-11-19 | T1.3f: study 39 v1 read (A32: training, not capacity; the loss blind at low noise; MIRA lopsided, calibrated on inflated exact draws; the encoder stays 128); figures' step axes readable; v2 built (`tasks.head_probe`: probe stars, `exact-chains` on CPU, the probe inside `train-posterior`, `probe-head` for the 200 stars and post-hoc averages, `probe-summary`; `39_training_curve_v2.py`) | (this commit) |
| 2026-11-20 | T1.9: the DR4 reader (`observations.gaia_epochs`: DR4's one-row-per-transit epoch photometry, and DR3's, to exchange files; field of view from transit_id; Gaia's flags onto bits 0–7) and fake DR4 files (`simulation.dr4_files`: simulated stars as DR4 VOTables and gaia_source); tests on the real DR3 fixture, DR4's flags, and an exact round trip. Study 41: DR3 DataLink capped at 50 sources a call and answering 503 (no epochs fetched); the Kepler catalogues (Yu 2018, 2020) fetched; sliced queries split below level 3 and retry a busy archive | (this commit) |
| 2026-11-20 | T1.9: lab notebook A33 (reading DR4): what DR4 serves (the draft data model), the reader and the fake DR4 files with their checks, what DR3 gave (the 120 593-star sample: 90 % classified LPV; GSP-Phot T_eff for 37 %, FLAME L for 26 %: T1.7's parallax route needed) and did not (no epochs: 50 sources a call, 50 000 rows a query, HTTP 503s, no anonymous uploads), the access risk on 2 December; study 41 `--numbers` (`rh…`) | (this commit) |
| 2026-11-20 | T1.7 designed (lab notebook A34, proposed): L from K_s with BC_K and the parallax, T_eff from (G − K_s)₀, extinction from RJCE checked by 3D maps, the per-star error budget (the parallax dominates), what changes in the simulator, the population fit and the data; five decisions proposed | (this commit) |
| 2026-11-20 | T1.7: study 42 built (the infrared catalogue staged on ceph: AllWISE with 2MASS, bright stars, by HEALPix block; the local cross-match with proper-motion propagation; offline tests with a fake catalogue); A34 points to it | (this commit) |
| 2026-11-20 | T1.8: the population fit by NUTS designed (lab notebook A35, proposed): what is sampled (Λ, ~40) and integrated out, the broken law's quadrature (A31's closed form corrected), the per-gradient cost (10–30 ms on an A100 at DR4's scale), NUTS's budget and diagnostics, the compute (~1–2 GPU-h a fit; ~50–130 in all with E6) | (this commit) |
| 2026-11-20 | Decided: T1's main track is an MVP without the network (per-star posteriors from the exact likelihood on a grid, then NUTS on Λ); the network becomes the parallel track, swapped in when E4 and E5 pass. T1.12 (the grid pipeline at DR4's scale) added; A35 adapted (the grid's per-star term, E6 on per-star likelihoods calibrated on real grids) | (this commit) |
| 2026-11-20 | T1.12 designed (lab notebook A36, proposed): what the grid must resolve (A13's step rule against the population's width, cells holding the integrated likelihood, DP16), the adaptive grid with periodogram seeds, the per-star representation, grid against importance sampling, cost and storage, and E7's acceptance checks V1–V5 | (this commit) |
| 2026-11-20 | Decided: T1's first run uses the G band alone (fewer moving parts: no band-ratio model; about a tenth of the three-band grid's cost); the three-band run separate and later. `star_data`/`prepare` take `bands=("G",)`, `LightCurve.in_bands`; tests; A36's decision box. The forecast's counts and the network (trained on three bands) to be redone for G | (this commit) |
| 2026-11-20 | T1.3: study 31 v2 (now lab notebook A37): the exact mixture for a Student-t outlier (`mixture_check`, `out_dof`, `kappa`; checked against the closed form); the EM's robust start (`fit_noise(..., start="robust")`, `robust_start`); with the Cauchy, offset ≤ 0.033 nat at the truth, spread ≤ 0.054 across draws, 35 of 40 checks converged; start and floor change nothing: zero start and floor 0.1 kept. Study 31 committed with its numbers | 206f544 |
| 2026-11-20 | Lab notebook: the outlier model, the EM, the Cauchy and study 31 moved out of A29 into their own chapter, A37 ("Outliers: the model, the EM, and study 31"), labels renamed (a duplicate equation label removed) | (this commit) |
| 2026-11-21 | Study 39 v2's training OOM-killed by the in-training probe: `PosteriorModel.sample`/`log_prob` ran their solver scans eagerly and re-traced every call (+0.26 GB a pass); now `eqx.filter_jit` wrappers (flat memory, ~8× faster). Resubmit `training-curve-v2` | ebe82fe |
| 2026-11-21 | T1.7: study 42's AllWISE stream complete (96 blocks on ceph); the DR3 sample's cross-match as a Slurm job (`42_infrared_match_dr3.py`, `infrared-match-dr3-v0`; the login node killed it for memory); `--match` reads the Parquet route's blocks | 9cae7db, 9115a6a |
| 2026-11-21 | T1.7: the match's results in A34 (98.7 % matched, median 0.07″; 2MASS complete; W2 saturated for half the giants, more the more luminous) and W2's saturation bias measured (H − W2 at fixed colour and luminosity up by 0.40 mag at W2 3–4.5; figure aj01); A34.7 designs the extinction fitted with T_eff from six bands with a 3D-map prior, (ℓ, τ) with a covariance. Lab notebook A38 (study 43): bands, giant spectra and their molecules, colours and BCs against T_eff, dust, temperature and dust together (nearly degenerate for K giants: A34.7 corrected), saturation. A39: where T1's information comes from | b981123 |
| 2026-11-21 | Lab notebook A38: why the luminous giants are the cool ones (up the red-giant branch) | 8b76569 |
| 2026-11-21 | Decided: T1.7's first version uses the 3D map and the six bands G, BP, RP, J, H, K_s; W2 (usable for ~31 % of T1-like giants, mostly distant) validates the map and joins the fit only if the check shows the map biased (A34). PLAN's Status and T1.7 updated with the path to E7 | (this commit) |
| 2026-11-22 | T1.12 step 2: the cell evaluator (`star_inference.grid_evaluator`). Study 44 and lab notebook A40, the grid from first principles: the integral, nats and the bias, the adaptive grid on a toy, Gauss–Legendre and Laplace, real likelihoods of a weak and a bright star, the first run's failures, what a trained proposal refined by EM would bring, three options | 01f4098 |
| 2026-11-22 | Decided: T1.12 takes A40's option 1 (fix the grid; the reference for every other option). A prior-fitted network from the catalogue straight to Λ recorded as an option (Open questions). Fixes in the evaluator: 7 Gauss–Lobatto nodes in s (≤ 0.02 nat), the outlier EM re-run at Â (the spikes gone; within 0.04 nat of the exact likelihood), 9 nodes in log Q; a cell about 7× dearer. Found and fixed: the outlier EM's two-state cycles, stopped at the cap, gave the exact likelihood spikes of hundreds of nats (`star_likelihood`: damped when stalled, the lower of the last two states when capped; A40 "The outlier EM's cycles: the fault and the fix", a self-contained section with study 44 `--em-cycle`: the cycle's anatomy, four damping rules compared, the guard; model book B4) | (this commit) |
| 2026-11-22 | T1.12: the refinement rebuilt (`adaptive_grid`): columns one by one with their profiles along u, re-examined when they come to matter; convergence cell by cell (a peak's own mass, a tail's share of Z, the population's resolution for small cells); balance; anisotropic cells; seeds stopped at 1/T; the cap spent on the heaviest cells; `integrate`, the population fit's contract. Study 45 and lab notebook A41: the planned fourth fix and why it failed, the proxy against the real evaluator on the coarse pass, the accuracy the fit needs (the Λ-dependent part), the rules one by one, the toys (three faults found and fixed); the cluster tasks `grid-refine`, `grid-summary` and the profiling run planned | (this commit) |
| 2026-11-22 | Study 39 v2 results (`training-curve-v2`, A32 "v2"): the probe along 2 × 10⁶ steps, the 200 stars at four checkpoints (efficiency 0.020 → 0.057, the tail 66 → 48 %, uncovered 4 %), Heun 32 equal to the reference, the averaging width (default kept). Decided: no further training until the grid's likelihoods can judge the head; hybrids with the grid recorded (Open questions) | (this commit) |
| 2026-11-22 | T1.7: the thermometer built: the IRFM relations for giants (`stars.colour_temperature`; the simulator's BP − RP reads them), MARCS synthetic photometry from Casagrande & VandenBerg's grid (`stars.synthetic_photometry`), the joint fit of T_eff and A₀ with the map's prior and (ℓ, τ) with its covariance (`stars.thermometer`); injection and recovery calibrated; A34 "The thermometer, built" | (this commit) |
| 2026-11-22 | T1.7: study 46 and lab notebook A42, the thermometer from first principles: temperature and colour, the IRFM relations and MARCS, the fit, the temperature–dust degeneracy (the map fixes K giants' T_eff), the luminosity, what injection and recovery verifies and not, and what the correlated (ℓ, τ) errors do to the population fit (the temperature exponent flattened by a fifth without the map if the errors were ignored); `thermometer.posterior_grid` | (this commit) |
| 2026-11-23 | T1.12: the first `grid-refinement-profile` hit its 1:30 limit and left nothing (no budget on the grid, nothing written before the end, no log). `adaptive_grid.refine` now keeps `max_seconds` by predicting each batch's cost (the heaviest cells that fit, then stop) and reports each round (`progress`); `grid-refine` logs every round (ms per evaluation), gives the grid a budget (`grid_minutes`: 40 in the profile, 60 in the full run) and writes each star's file after each run; profile re-planned | (this commit) |
| 2026-11-23 | T1.7: the prior on A₀ from the dust maps (`stars.dust_prior`, task `dust-prior`): Edenhofer within 1.25 kpc, Bayestar19 north of δ = −30° (Marshall beyond its reliable distance in the plane), Edenhofer at 1.25 kpc for the south off the plane, Marshall in the southern plane, between Edenhofer and SFD elsewhere; units through K_s (A_Ks/A₀ = 0.118 from MARCS) or 540 nm; distance by parallax quantiles; maps staged on rusty's ceph. A34 "The prior on A₀ from the dust maps, built": Bayestar19 sits ~0.09 mag in A₀ above SFD at low dust, for the DR3 checks | (this commit) |
| 2026-11-23 | T1.7: study 48 and lab notebook A43, the dust maps from first principles: what dust does along a line of sight, 2D (emission) and 3D (stars) maps, SFD, Bayestar19, Edenhofer and Marshall one by one, four sightlines (Bayestar flat past its reliable range in the inner plane, where Marshall takes over; Bayestar above SFD at low dust), and how the prior picks a map per star (figures au01–au04; Edenhofer not drawn, the laptop copy incomplete) | (this commit) |
| 2026-11-23 | T1.7: study 49 (`dust-prior-dr3-v0`) planned: the prior on A₀ for the 120 593 DR3 rehearsal giants on rusty (4 CPU tasks of 32 GB, 2 h; Lindegren's mean zero point until the per-star one is wired); `dust-prior` reads relative paths beside the runs and takes a `zero_point` | (this commit) |
| 2026-11-23 | T1.7: study 50, the December 2 star list (built; to fetch before the archive closes on 2026-11-25 12:00 CET): DR3 gaia_source with margins, G 7.5–13.5, BP − RP > 0.85 (~5400 K), ϖ/σ_ϖ > 2 (DR4's ~5), bright-end M_G < 2.7 without extinction; then per-star zero point and SFD's bound on A_G to M_G < 0.7 (T1's faintest +0.2 plus 0.5) | (this commit) |
| 2026-11-23 | The pre-DR4 assumptions register (`design/dr4_assumptions.md`): every constant, calibration and format the code takes from DR3/EDR3 or the pre-DR4 simulation (epoch flags, photometric system and passbands, parallax zero point, source_id, gaps and sampling, noise and outliers, the domain), each marked loud or silent on DR4 data, and seven guards proposed (none built). Study 50's parallax-precision factor corrected (T^−½, not T^−1.5) | (this commit) |
| 2026-11-23 | T1.12: study 47's results (`evaluator-benchmark-v0`, A41 "What a cell costs"): on an A100 a batch of 16 384 rows cuts a cell from 184 to 44 ms (flat past 4096, 4.8 GB); a genoa core 1.2 s, eight cores no faster (XLA does not spread one star; the CPU's unit is one single-threaded process per core); 5 × 5 nodes 2.5× cheaper but off by ~1 nat, rejected as is; per star 22 min at the cap, ~4 min if refinement stopped where log Z settles | (this commit) |
| 2026-11-23 | T1.9: the first DR4 guards (`design/dr4_assumptions.md`): the reader requires DR4's four flag columns at their widths and refuses masked flags (A1, A2); exchange files record `gaia_release`, DR4 files name "Gaia DR4", whose unknown zero points make magnitude and jansky conversions raise (B1, B2); schema's optional `gaia_release`, docs regenerated, model book B1. A41 "Where this leaves the grid": cost, memory, what the grid controls and not | (this commit) |
| 2026-11-23 | T1.9: the rest of the DR4 guards buildable before DR4: the thermometer refuses non-DR3 passbands and an unstated zero point; `dust-prior` needs `--zero-point`; the crossmatch reads `ref_epoch`; `pipeline-shard` refuses real Gaia epochs with the neutral instrument; `observations.source_identity` maps DR3 → DR4 through `dr3_neighbourhood` without guessing; `design/dr4_checklist.md` for December 2 (only the real-DR4 fixture waits for the data) | (this commit) |
| 2026-11-23 | T1.7: study 49's first run (`dust-prior-dr3-v0`): priors for 120 593 rehearsal giants, but the 19 668 southern stars off the plane NaN (dustmaps' Edenhofer reader returns NaN past its last bin's centre, just short of 1.25 kpc); fixed (reads clamped to the map's range; a NaN prior now raises), rerun as `dust-prior-dr3-v1`. Bayestar's median prior 0.70 ± 0.09 mag, Marshall's 1.15 ± 0.29, Edenhofer's 0.27 ± 0.13. Study 51 built: DR3's per-epoch excess scatter by sky pixel, G and colour, aggregated in the archive, for the jitter's form (to run before the archive closes) | (this commit) |
| 2026-11-23 | T1.6a / jitter: the shared misspecification engine (`validation.misspecification`): for a Gaussian light curve, the pseudo-true parameters of a wrong model (minimum KL to the truth's covariance) and the Fisher matrix, dense on a star's epochs, from the package's own kernels (the nested template; any sum of SHO terms as the truth: the comb, splitting, an LSP), with the error scale and jitter fittable; tested (zero KL and the truth recovered for a correct model, the KL Hessian equal to the Fisher matrix, a missing jitter absorbed when fitted) | (this commit) |
| 2026-11-23 | T1.7: study 49 rerun (`dust-prior-dr3-v1`): every one of the 120 593 rehearsal giants has a prior, none NaN; Edenhofer 5 694 stars (median A₀ 0.31, σ 0.15), Bayestar19 60 184 (0.70, 0.09), Edenhofer at 1.25 kpc 16 484 (0.26, 0.12; 0.05 below SFD's column at the median, as a nearer bound should be), Marshall 36 301 (1.15, 0.29), the bounded fallback 1 930 (1.02, 0.43). Edenhofer's widths are about half its means: its error summed along the line of sight as if fully correlated, an upper bound | (this commit) |
| 2026-11-23 | T1.13, T1.15: studies 52 (an LSP unmodelled or modelled) and 53 (a jitter wrong by a factor ρ) as cluster runs, exact with the misspecification engine (task `misspecification-grid`, 24 DR4-like samplings, one core each, about a minute a task); the engine's Fisher matrix compiled and its KL's value and gradient in one call (a fit 0.06 s instead of seconds). First look on one sampling: an unmodelled LSP biases ν_max by 1.8 σ at the median (up to ~100 σ), a modelled one costs 1.2× in σ(ν_max) (up to 3.5×); a wrong jitter barely moves ν_max at the median but the amplitude more | (this commit) |
| 2026-11-23 | T1.13: lab notebook A45, long secondary periods from first principles: sequence D, how common (a quarter to a half of luminous red giants, most of them OSARGs), how long (400–1500 d, ~10× the pulsation), how large (up to a magnitude in V), irregular; the explanations (oscillatory convective modes; a companion with a dusty cloud, now leading); the SHO spectrum, Gaia's window leaking the LSP's power into T1's band (figure av00); the mixture; study 52's design. Sources checked. T1.15 (h) annealing, the exit route (A44). A43: Edenhofer drawn (au05); at high latitude it sides with SFD (0.08 against 0.06 mag) against Bayestar19 (0.15) | (this commit) |
| 2026-11-23 | T1.15 (b): study 55 built (`method-reference-v0`): 60 simulated T1 stars stratified in S/N, each refined by three grid arms (defaults, a 5000-cell cap, the new settled rule: stop once log Z moved < 0.01 nat over two rounds) and the strict reference, terms on 27 population densities; `grid-refine` gains arms, the stratified selection, a batch option and a terms-only summary; the evaluator's default batch is 16 384 rows (study 47) | (this commit) |
| 2026-11-23 | Studies 52 and 53's results (A45, A44): an unmodelled LSP biases ν_max by ~0.1 σ when half the oscillation's rms but ~45 σ (median over T1's ν_max, S/N 3) when twice or eight times it, most at low ν_max; modelled, it costs ×1.08–1.47 in σ(ν_max) (at most ~2 for 400 d LSPs): the mixture is needed and cheap. A jitter wrong by a factor of two moves ν_max by ~0.02 σ at S/N 3 (the amplitude more); at S/N 0.3 the point estimate jumps between peaks, so the faint stars' jitter sensitivity is to be measured on integrated terms (T1.15 (b)) | (this commit) |
| 2026-11-23 | T1.7, T1.14a: study 50's refinement moved into the package (`stars.star_list`: the DR3 zero point, SFD's bound, the cut) with a cluster task (`star-list-refine`) and a run (`december-list-refine-v0`), so the 2 GB query is refined on rusty, where it is | (this commit) |
| 2026-11-23 | T1.15 (c)–(d): study 55's analysis ready (`validation.method_error`: each arm's error gradient in the density's centre, the exponents' shared gradient weighted by T1's S/N strata against study 54's tolerance, the worst star per stratum, the cost; the exact information against the Fisher estimate; figure ba01, the first Pareto points), tested on synthetic terms; the shared figure helper now imports SciencePlots itself | (this commit) |
| 2026-11-23 | T1.13: the LSP branch built: `NestedTemplateLSP` (the template plus an LSP's SHO term), the cell evaluator with an LSP held fixed and `at_lsp` (a cell at many LSPs), `lsp_marginal` (the LSP's parameters integrated once per star by a defensive mixture, ~256 points: log K, the posterior mean, the stored posterior; the separability checked at the top cells, weighted by likelihood), `grid-refine --lsp-branch` and `--inject-lsp`; model book B2 and A45. Holding the LSP's parameters fixed changes σ(ν_max) by < 0.6 % | (this commit) |
| 2026-11-24 | T1.16 (a)–(f): the error scale removed from `InstrumentModel` and the books (A46, "No error scale"); `star_inference.instrument_fit` (the quiet sample, the per-star mixture likelihood, j₀ and ε per (G, colour) bin, the sky factor per level-4 pixel by alternation, `InstrumentFit`, the s check) and the task `instrument-fit`; a simulation test recovers j₀ to 3 %, η to 0.04 and ε. T1.16 (j): the drift d(t) fitted in the same alternation (`TimeDrift`), recovered within its errors | (this commit) |
| 2026-11-24 | T1.13: study 56's results (`lsp-branch-v0`; A45): the one model costs nothing without an LSP; a strong LSP fixed in 6 of 12 stars, missed in 6 at the template-bent reference cell; open question A16; figures av03, av04, numbers lsb… | (this commit) |
| 2026-11-24 | T1.13, T1.15 (c): the v1 head built (study 62, `template-head-lsp-gband-v0`): the LSP in the simulator's template, its soft prior, θ's three LSP columns through the stream and stored sets, the head's coordinates, the exact likelihood and prior; a G-only stream; v0's path unchanged; tested end to end on a tiny run | (this commit) |
| 2026-11-24 | T1.15 (c): the population-informed arm in study 59 (`pop<K>`: the head's kernels tilted by the pilot population density, exact; A44); study 63, the instrument rehearsal (`simulation.quiet_stars`, `instrument-rehearsal`, `sky_halves`, the star-level excess mixture) run locally and written up in A46 (figures bc01–bc04, numbers irh…); study 55's analysis test given the rows' time and evidence | (this commit) |
| 2026-11-24 | T1.16 (o): the giants' short-lag pairs as a jitter calibrator (`short_lag_pairs`, `short_lag_jitter`, `zero_lag`), tested on simulated giants; study 64, 2000 DR3 giants selected, their epochs fetched before the archive closes | (this commit) |
| 2026-11-24 | T1.14b: the per-star stage (`star_inference.star_stage`, `star-stage`, `star-merge`): each star's instrument applied, its stored likelihood appended star by star, the method a plug-in (the grid with the LSP integral today); B7 "The per-star stage" | (this commit) |
| 2026-11-24 | T1.13 (f): the LSP's references among 8 bands of ν_c, near-equal ones kept as a mixture, the stage's wider range; the stored cells with the column cells' profiles (`star_stage.term`); study 65 to measure it on study 56's stars | (this commit) |
| 2026-11-24 | T1.14e, T1.14f: the population fit with free exponents and the latents' population (`exponent_fit`), checked on synthetic surveys; study 66 (`--check`), lab notebook A49 (the full rehearsal: the grid, the importance-sampling alternative, the fit, what is left out); PLAN T1.15 (c′), the population's drift in the head's sampler | (this commit) |
| 2026-11-25 | T1.14f, T1.7g: the full rehearsal's tasks (`rehearsal-survey`, `population-fit`), study 66's run (100 A100 shards), its chain tested on four stars; study 67, the thermometer's downloads by CDS XMatch | (this commit) |
| 2026-11-25 | T1.14b: the grid evaluator sums its Γ and s nodes on the device (`node_sums`); the LSP marginal evaluates no point outside its prior box (the mode's Gaussian reached Q_L of 10⁻²⁹–10⁴⁷, NaN likelihoods, a NaN separability check) | (this commit) |
| 2026-11-25 | T1.13 (f): study 65's results (A50, its own chapter): the eight-band reference finds the large LSPs; the tie rule's cost open | (this commit) |
| 2026-11-25 | T1.15 (c): study 59's results (A51): no random arm within the budget, the head off on the bright stars; the analysis's reference lookup fixed, costs without compilation, figure bb04 | (this commit) |
| 2026-11-25 | T1.13 (f): references with indistinguishable LSPs merged (`--lsp-merge`, default 1 nat; A50, B2); study 65 v1 to confirm; "shared part" renamed "systematic bias" (A44, A51, figures) | (this commit) |
| 2026-11-25 | T1.15 (c): the methods named for an SBI audience (NPE, NPE-IS, tilted NPE-IS, guided NPE-IS, NPE-seeded grid IS; A44, A49, A51, B0, B8, study 59's figures); the Pareto plot's points labelled by their knob; study 55's default grid arm marked as paying the compilation (A44) | (this commit) |
| 2026-11-25 | T1.15 (c): study 59 by S/N stratum and routes between methods (A51, figures bb05, bb06): NPE-IS best on the faintest stars, the bright stratum dominating; the grid's random part small everywhere, its systematic bound large everywhere; one of 24 S/N routes (tilted NPE-IS below S/N 3, NPE-seeded grid IS above) beats each method alone, none reaches the budget | (this commit) |
| 2026-11-25 | T1.15 (c): accuracy tracked as the Monte Carlo literature does (A51; Farr 2019, Essick & Farr 2022, Talbot & Golomb 2023): the population-weighted ESS (now recorded per density, `ess_population`), ⟨Δln L⟩ = 2R², the draws each stratum needs and the cost against N with T1's S/N mix (figure bb07): tilted NPE-IS below S/N 3 with the grid above, 3.3 × 10⁴ A100-hours at 10⁶ stars for ⟨Δln L⟩ < 1, 2.4 × 10⁵ for R < 0.1 | (this commit) |
| 2026-11-25 | T1.15 (c′): the path after study 59 (A52, the plan: guided NPE-IS, T1's S/N mix, NPE against training steps, the arms again with a new Pareto plot); the threshold an open question (A16) | (this commit) |
| 2026-11-25 | T1.15 (c′): guided NPE-IS's first build (`population_guidance`: matched, noised, noisy forms as pytrees; `guided_proposal`; `grid-refine --guided-draws`, warm-up before timing; toy tests); the estimators study planned for a collaborator (A53); checkpoint arms and the threshold test recorded | (this commit) |
| 2026-11-25 | T1.15 (c′.1): the guided sampler built (`amortized.guided_flow`: Tweedie moment projection, DPS, the convolved ratio, matched as a control; the flow's exact density from its steps' Jacobians; `to_z` with an auxiliary conditional; `estimate_from_draws`; `grid-refine --flow-draws`); toy tests: the density exact, Tweedie guidance on the population's mode of two and unbiased; A53 "Built" | (this commit) |
| 2026-11-25 | T1.15 (c′.1): study 68, the toys in full (A53 "The toys", figures ca01–ca02): Tweedie guidance right on both, DPS fails, the convolved ratio too narrow on the ODE but nearly right on Euler–Maruyama and predictor–corrector, the stochastic route's marginals right and its path weights noisy; the stochastic route built (`sample_sde_with_weights`, path-space weights, Langevin correctors); Tweedie's eigenvalue floor replaced by a differentiable guard (NaN on isotropic posteriors) | (this commit) |
| 2026-11-25 | T1.15 (c′.1): twisted SMC built without the likelihood (`guided_flow.smc`, TDS: each guidance's twist its potential, systematic resampling) and run on study 68's toys (A53 Table "Twisted SMC", figure ca03): unbiased, the right width; the Tweedie twist never resamples and matches the ODE route per draw; the convolved twist resamples and is noisier; SMC on the network's chain 10–40× more precise than the path-space weights. Next: the likelihood along the path, and how to mimic a wrong network in the toy | (this commit) |
| 2026-11-25 | T1.15 (c′.1): A53's S2–S4 in one `guided_flow.smc`: the path-space remainder (S2), the network's error at the denoised point in the twist (S3′; the first S3, prior-based potentials, was heavy-tailed and removed), Metropolis–Hastings moves at checkpoints (S4); study 68's wrong-network sweep (figure ca04): S1 best where the network has the mode and flagged by k̂ where it has not, S4 holding where S1 fails, S3′ and S4's own k̂ silent | (this commit) |
| 2026-11-25 | T1.15 (c′.1): cheaper correctors (study 68 `correct`, figure ca05): any explicit density keeps S4 exact (`fit_mixture`), a Jacobian-free guidance at high noise; T, tempering from S1's draws (`tempered_smc`), better than S4 everywhere at half its calls and no network calls; the blind case (a mode no draw visits, k̂ perfect) caught only with a prior share in the reference | (this commit) |
| 2026-11-25 | T1.15 (c′.1): seven dimensions, an alias pair (study 68 `seven`, figures ca06–ca07): T's reference fitted to tempered weights (degenerate weights fitted a point), independence moves between modes, prior and alias defensive shares: within two standard errors in every case at 90–270 likelihood calls a particle, the cost growing gently with the dimension; S1 and S4 fail as soon as the network misses | (this commit) |
| 2026-11-26 | T1.15 (c′): T on the stars (`importance_terms.tempered_terms` in z, `grid-refine --temper-particles`); Tweedie guidance's fallback covariance the prior's own instead of zero (it diverged on an untrained head); the arms smoke-tested on the real head | (this commit) |
| 2026-11-26 | T1.15 (b′): the gold sample (study 70, `gold-v0`; A54): 128 stars bright-weighted (`grid-refine --stratum-counts`, the old 60 inside), references by blackjax's nested slice sampling (`amortized.nested_reference`, `gold-reference`, `gold-summary`, the `gold` extra; checked against a closed form), then every arm of studies 55 and 59 and the guided sampler on them; the planned study 69 folded into it | (this commit) |
| 2026-11-26 | T1.15 (b′): study 70's analysis written and tested on fake files (the gold reference's checks, study 55's grid references against it, studies 55 and 59 rescored, every arm on 128 stars, S1's k̂ as a flag, the routed estimator; figures bd01–bd03, numbers gld…; A54 "The analysis, fixed before the data") | (this commit) |
| 2026-11-26 | T1.15 (c′.2): T1's S/N mix (study 71, figure be01, numbers snm…; A52): the population model at DR3's magnitudes and the simulator's errors puts T1 in the middle strata, the brightest almost empty; strongly sensitive to the amplitude relation's normalization (open, A16) | (this commit) |
| 2026-11-26 | T1.15 (c′.2): T1's S/N mix redone on the December list (study 71): each star's A₀ from the dust prior, T_eff from its dereddened colour, L from the parallax; T1's luminosities fall steeply, so its stars sit at S/N 0.1–0.3 (57 %), the brightest stratum empty | (this commit) |
| 2026-11-26 | T1.15 (c′.3): `template-head-v0` stopped at its first job (your call: the older architecture, kept to test the arms); its train-more had failed on `script_params.json` (`lsp` and `g_only` added after it began), so they are now recorded only when set (`posterior_training.script_parameters`, test) | (this commit) |
| 2026-11-26 | T1.14f: the rehearsal's stars took 23–45 A100-minutes each (most hit their grids' 15-minute caps; two LSP references ~45), not ~25, so four did not fit a 2 h task and tasks were killed mid-star; `star-stage` now starts a star only if the longest one done so far fits in the budget left (`stop_before`, test), and the rehearsal continues by resubmission (~250 A100-hours for 400 stars, not 170) | (this commit) |
| 2026-11-26 | T1.15 (c′.2): T1's S/N mix rebuilt on DR3's measured amplitudes (study 71, figure be02; A52 "Rebuilt"): 37 % of T1-like DR3 giants are catalogued long-period variables with amplitudes ~30× the amplitude relation's, so at least 37 % of T1 has S/N > 3 (the amplitude relation's mix had 0.002 %); study 70 now weights by this lower bound; implications for the arms (the bright stratum carries the result, T on a third of the stars) and the NPE's training set (weight high amplitudes; the template on LPVs; the relation to recalibrate, the rehearsal's stars too faint) | (this commit) |
| 2026-11-26 | T1.6L raised (critical): the large-amplitude giants, at least 37 % of T1 by DR3; whether the template describes them, how to test it (PLAN, notebook Q "The large-amplitude giants") | (this commit) |
| 2026-11-26 | T1.19 (e): ψ on DR4 from the `commanded_scan_law` table (draft §5.2): `observations.scan_law` rebuilds the spin axis ẑ = f̂ × d̂ from each field's centre and scan angle, kept every 10 min, and gives each transit ψ east of ecliptic north (the simulator's convention, so the blend columns and study 62's ψ input hold on DR4); `gaia_epochs.attach_scan_angles` joins it, and a DR4 exchange file without ψ is refused; guards: the two fields' axes agree, the axis 45° from the Sun, each star on the scan circle at its transits; `dr4_files.commanded_scan_law_columns` writes the table from the simulator's law; the round trip recovers the simulator's ψ to 10⁻⁶ rad and a G-only star's 12 blend columns (register row A9, model book B1) | `5eaae59` |
| 2026-11-26 | T1.6L: study 72, Kepler's luminous giants (Yu et al. 2020, 199 in T1's luminosities, KEPSEISMIC 80-day light curves) as the template's test: at Kepler's resolution the template lacks a background (a granulation-like term gains 20–320 in ln L; alone it stretches its mode to Q ≈ 0.5–2); at DR4's epochs (47 points) the per-star stage's ν_max holds Kepler's in 5 of 7 stars on the laptop, two 3× high; the exchange file and the cluster run (50 A100 tasks) built; figures bg01–bg04 | (this commit) |
| 2026-11-26 | T1.19 (b), (f): the v2 training stream (preset `calibrated_v2`: each star's jitter drawn and its fitted value folded into the tokens' σ as the stage will on DR4, each row's error scattered by 25 % and each star's error curve scaled, ε per star, the bad epochs' rows kept, ψ kept; `training-set --domain`, `train-posterior --init-from`) and a physical prior for the blends (`simulation.blend_prior`: bound companions fainter the more luminous the giant, chance alignments by G and galactic latitude, 0.25–1.2″; blends above 10⁻² in 0.02–0.15 % of T1's stars against the old 5 %), drawn by the v2 stream, with the likelihood's scale-mixture nodes (`scale_mixture`, not yet wired); v1's draws and study 62's resume settings checked unchanged against the pushed code (register row F5; model book B3, B9) | this commit |
| 2026-11-27 | T1.6L: lab notebook A57 (studies 72–74): the template's binned χ² on Kepler with its null check, ν_c against Yu's ν_max (pulls), a richer model N (radial comb, two free Harvey terms, a low-frequency term) and the ℓ = 0, 1, 2 comb P on Kepler, N+L on OGLE's 300; the pipeline's posterior on 40 Gaia mocks (Yu's ν_max inside 16–84 % for 36, the range a factor ~21); the template recovered at DR4's epochs against N and P (bi05–bi06): ν_c and Δν recovered for N, Δν/2 for P; decisions accepted, the measuring-stick box in B2, T1.6V planned | (this commit) |
| 2026-11-27 | T1.6L (c): study 75, the template's calibration at Gaia's resolution against Yu et al. on 199 Kepler giants, two truths (N; Npin, N with Yu's Δν), three sky positions × three epoch errors, held-out PP plots, a KL restart check of the Δν misses; lab notebook A58 (bj01–bj03); (c) closed with no calibration term, (d) dropped | (this commit) |
| 2026-11-27 | T1.21: study 76, the first full rehearsal (full-rehearsal-v0) star by star, lab notebook A59 (bk01–bk06): light curves, template against data, stored likelihoods (most broad; 10 LSP stars captured, 7 of the 43 sharp ones), the run's law 108 nats below the truth under the exact cells' term (B1); Δν carries no information (≤ 1.5 nats); study 75's fixed-shape test (bj04); A59's exact refits still running | (this commit) |
| 2026-11-27 | T1.6V: study 77, injection tests of the template (one mode, the template at c = 1, s = 1, and s, c free on real Kepler light curves at DR4's epochs, on N and P draws, and on the template itself as control; six sky positions, three epoch errors, five realizations); `TemplateFit.fit_light_curve`, task `template-injection`; run `template-injection-v0` planned (250 CPU tasks, ≤ 500 CPU-hours) | (this commit) |
| 2026-11-27 | T1.13, T1.6L (f): study 78, the LSP and ν_max by injection: Kepler light curves and N draws with LSPs from OGLE donors (sequence D's scaling of period and rms), and 300 real OGLE LMC light curves at DR4's LMC epochs (truth: the dense N+L fit), fitted with the template with and without the LSP, every start's optimum kept for the capture flags; task `lsp-injection`; run `lsp-injection-v0` planned (250 CPU tasks, ≤ 500 CPU-hours) | (this commit) |
| 2026-11-27 | T1.14e (audit B1): the population fit integrates the population density over every stored cell (`exponent_fit.pieces_from_cells`, `cells_log_term`: normal CDFs in u, exact; two Gauss–Legendre nodes in x, which agree with eight to 10⁻⁶ nat), replacing the 400-component mixture and its cut 20 nats below a star's peak (Λ-dependent errors of 0.5–8.5 nats a star near its peak on toys, ≤ 10⁻³ without them); 400 stars of 50 000 pieces cost 1.5 s a likelihood, 4.6 s a gradient on the laptop. The stage's shards in cells format 2 (float32, gzip, profiles only for column cells; a shard keeps its format; `merge` writes 2; `star_cells` reads both). The grid demoted to a fallback (Decisions) | this commit |
| 2026-11-27 | T1.14a (audit D2, first piece): the archive client moved from `studies/gaia_archive.py` to `observations/gaia_archive.py`, unchanged but for its docstring's Symbols and Reference and one `zip(strict=True)`; studies 41, 50, 51, 60, 64, the tests and register rows A6, A7, D3, D4 updated. Decided: every band kept, in the raw batches and the clean files | this commit |
| 2026-11-27 | T1.14a (audit D2): the archive client's DR4 path: `fetch_raw_epochs` saves each DataLink call's zip as served (every column, G, BP, RP, the rejected rows: `valid_data=False`) in `batch_<k>.zip` with a manifest (the calls' sources, the stars with no epochs), checked before writing (one row per transit, no unasked source) and written atomically; `read_epoch_batch` gives the reader's input; `load_raw_epochs` the single call; the DR3 fetch writes atomically too; offline tests on simulated DR4 stars (`tests/test_gaia_archive.py`); register A6, A7 | this commit |
| 2026-11-27 | T1.14a (audit D2): task `epochs-to-clean`, one raw batch to one clean file (`gaia_epochs.clean_file_from_batch`): the batch's stars in the list, G, BP and RP, ψ from the commanded scan law, an exchange file in the node's temporary directory, validated and cleaned, written atomically with the batch's name and sha256 (`write_clean(provenance=)`); a batch with no listed epochs gives its summary alone; done when its summary exists; no cut (ŝ_G needs the instrument). End-to-end test on simulated DR4 stars (`tests/test_epoch_files_run.py`) | this commit |
| 2026-11-27 | T1.14a (audit D2, last piece): `star-stage --splits S` reads `epochs-to-clean`'s directory, task i taking split i mod S of `clean_<⌊i/S⌋>.h5`; a batch whose summary records no clean file gives empty tasks, one not yet cleaned is refused; `star-merge` skips the shards of done tasks that had no star; the stage's docstring no longer says it reads exchange files; model book B7 | this commit |
| 2026-11-28 | T1.18 (audit D6): the readiness table, item by item (none ready); T1.16 (h): task `quiet-epochs`, the quiet stars' clean files (`epochs-to-clean`, the giants' path) into `instrument-fit`'s `.npz` (`QuietStars.from_lightcurve_files`: G rows in relative flux as the giants', ≥ 30 of them); `epoch_files.clean_file_of` shared with `star-stage`; end-to-end test from simulated quiet stars written as DR4 to the fit (`tests/test_quiet_epochs_run.py`); model book B3 | this commit |
| 2026-11-28 | T1.18 items 1, 3, 5 (audit D6): study 81, DR4's tables on the release day: the December list's DR3 selection repeated by the archive and joined through `dr3_neighbourhood` to DR4's gaia_source and astrophysical_parameters (sliced on the DR3 id; the list is too large to upload), then `source_identity.dr4_table_of` keeps each listed star's unambiguous DR4 row (`sources.npz`, keyed by DR4 id, read by `epochs-to-clean`, `dust-prior`, `metallicity-validation`; `identity.npz` and the counts); the quiet stars' query (`quiet_sample`'s cuts, now constants in `instrument_fit`, thinned by DR4's own `random_index` range to 3 × 10⁵); `probable_match` read strictly; `as_arrays` keeps every `*_source_id` as int64; tests on a fake archive (`tests/test_dr4_tables.py`); register D1–D3, model book B1 | this commit |
| 2026-11-28 | T1.18 item 2 (audit D6): `epochs-to-clean --per-task P --n-batches K`, index i taking batches iP … min((i + 1)P, K) − 1 in turn, each to its own clean file and summary (done per batch; the sources and scan law read once a task), so a stage of ⌈K/P⌉ tasks fits rusty's 500 submitted jobs (array tasks count one by one); the readers unchanged; tested against one batch a task (`tests/test_epoch_files_run.py`) | this commit |
| 2026-11-28 | T1.18 (audit D6): the DR4 campaign. Study 81 now downloads only (`--tables` became task `dr4-list`), and fetches the commanded scan law (one sample in 10 min, in slices; register A9). Study 82: run `dr4-list-v0` (task `dr4-list`: identities and the DR4 pre-cut, `stars.star_list.precut_dr4`) and the login-node epochs' fetch in parts (`fetch_raw_epochs(part=, parts=)`). Study 83: run `dr4-campaign-v0` (clean files, the quiet stars' input, the instrument, dust priors, metallicities, the stage's pilot by task `pilot-select` and `hdf5_files.gather_stars`, the stage, the merge), its arrays sized from the fetched ids; planned offline (10 jobs, 252 tasks). End to end on simulated DR4 (`tests/test_dr4_campaign.py`); readiness: items 1–3, 5–7 ready, 9 as a pilot | this commit |
| 2026-11-28 | T1.18 (audit D6), WP12: the campaign's pilot drawn in cells of G epochs (< 55, 55–94, ≥ 95) × S/N, epoch-major as study 70 v2, 125 a cell and 150 for the rich (`pilot-select --epoch-strata --cell-counts`, `pilot_cells`); its place in the proposed staged first look at DR4 is D2 | this commit |
| 2026-11-28 | T1.14c (audit B2): each star's measurement covariance in the population fit (`exponent_fit.Survey.R_obs`, `measurements_from_thermometer`: τ to the fit's solar reference, an unmeasured φ uninformative); tasks `thermometer` and `thermometer-summary` (DR3's magnitudes, 2MASS, DR4's dust priors and parallaxes, [Fe/H] by the ladder with the validation's inflation, every failure counted); `population-fit --measurements` (no truth needed; the stars left out counted by why); `infrared-match` keeps DR4's `ref_epoch`; study 81 fetches `ref_epoch` and G's mean flux and error; study 83's `infrared`, `thermometer`, `thermo-summary` stages (13 jobs, 304 tasks). Tests: the global σ's bias and its removal (`test_exponent_fit`), the task on synthetic giants and the fit on its output (`test_thermometer_task`); model book B6 | this commit |
| 2026-11-28 | Audit B3a: the selection on observables in the population fit (`exponent_fit.Survey.box`, per star or for all; `selection_log_prob`: the box probability of the population's (l, τ) marginal convolved with each star's covariance, outliers included, 32 Gauss–Legendre nodes in Φ(l̂), against scipy to 10⁻⁴ nat in both tails); a star outside its own box refused; `population-fit --domain t1` applies T1's cut on (l̂, τ̂) and counts the stars outside. Tests: the probability against scipy, an open box changes nothing, the bias of the cut on measured l̂ and its removal (`test_exponent_fit`), the task with the domain (`test_thermometer_task`); model book B6. Open: the cut on ŝ_G (B3b), the rehearsal's population and cut (B3c) | this commit |
| 2026-11-28 | Audit B3b, study 86 (A65): T1's selection measured. (1) The cut on measured ℓ̂ biases the exponents ~6 %, the selection term removes it; (2) the cut on ŝ_G removes ~1.7 % of T1 (DR3's variables, 7 % above 0.1, times the December list's variable fraction, 1.6 % → 77 % along the branch); (3) near the cut the LPVs' log rms is close to lognormal, but T1's amplitudes are a mixture; (4) OGLE's LMC giants: amplitude ∝ ν_max^−1.3 at fixed luminosity on the OSARGs' strongest ridge (the population model's −0.71), the SRVs 0 to −1.7 by ridge; (5) the cut's shift of a_g against that slope. Open question added (the rms cut's α₁) | this commit |
| 2026-11-29 | Audit B3c (T1.21's population side): the rehearsal's survey drawn as T1's, `rehearsal-survey --t1` (the population model's `t1_list`: the December list's luminosity function over 2.2–4.0, each star's G and parallax S/N from a list star of its luminosity, its own (ℓ̂, τ̂, φ̂) errors and covariance; `large_amplitudes`: T1's share of large-amplitude stars, amplitude ∝ ν_max^b_L; table `population_inference.t1_list_table` generated by study 86 `--part table`), T1's cut on the measured values (`t1_cut`, ŝ_G from the rows), `population-fit` reading each star's covariance from the truth. On 15 000 drawn stars (6452 kept) the fit on the true y recovers a_g 1.003 ± 0.019 with the term, 1.026 without (study 86 `--part survey`, A65). Tests `test_t1_population`; model book B6; a chained assertion in B2's test split | this commit |
| 2026-11-29 | T1.19 (d) part 1 (audit F5): NPE-IS as a method of the per-star stage, `star-stage --method npe-is --head H [--thermometer T]`: the head's tokens from the star's G rows as the likelihood sees them (`stage_tokens`; `stream.tokens(instrument=)`: the fitted drift removed, the jitter folded into σ; ψ required; L and T_eff from the thermometer, required on real epochs), the head sampled for a batch of stars in one call (`--batch`), `head_proposal` IS against the exact likelihood with the LSP, every draw stored (z in 7-D, log L, log q, log π, float32: `star_stage.StarResult.draws`, a ragged table like the cells), k̂ and the weights' ESS in the row, status `flagged` above `--k-hat-max`; a shard begun before the new columns takes new stars, an interrupted append's partial row is dropped, shards of both methods merge; `exponent_fit` reads draws (`draws_from_stage`: at most `MAX_DRAWS` = 1024 a star, resampled beyond; `draws_log_term`) and mixed surveys (`Survey.from_stars`, `KINDS`); `population-fit --max-draws` reads cells or draws per star and leaves the flagged out. Tests `test_npe_stage`, `test_exponent_fit_draws`; model book B6, B7 | `077ed1b` |
| 2026-11-29 | T1.19 (d) part 2, the fallback ladder's plumbing and rung 1 (audit F5; your call, after the lab notebook's methods: the grid's error leans the same way on every star, 10²–10³ times the budget at 10⁶ stars, A44, A51; study 87's bright star flagged at 4096 draws and right at 16 384): every stage row records its light curve's file and row and its rung (`lightcurve_file`, `lightcurve_row`, `rung`); `star-stage --fallback-from F` runs the stars a merged file leaves (`star_stage.fallback_work`: flagged, failed, or k̂ above a re-applied `--k-hat-max`), sorted and sliced over the stage, each read from its recorded row (a file, or a directory of clean files), its NPE-IS seeds folding in the rung; `star-merge --over-stage B` lays a rung over B's merged file (`star_stage.overlay`: the rung's row unless it failed); `population-fit` reports the rungs. Rung 2 waits for gold-v3. Tests in `test_npe_stage`; model book B7; design T1 §2b | `2c06373` |
| 2026-11-29 | Audit E1, the model book's population chapter (B6, numbered B5) rewritten as the fit T1 runs (`exponent_fit`): the relations with their exponents free (a_g, b_ν, a_ρ, b_Δ, γ, f, s), the latents' population (A35), the measurements with each star's covariance, outliers and anchors, a star's term in its three stored forms, T1's selection, the population models, the fit (L-BFGS-B on JAX's gradient, errors from the Hessian, the weak priors about the textbook law); the textbook-exponent fit and its EM moved to a new Appendix BF; the paper's notation left for after DR4 (your call) | `6d48736` |
| 2026-11-30 | Audit E1, the per-star stage as a main chapter: Part III, T1's pipeline, Chapter B11 "The per-star stage" (what a task does and its guards, NPE-IS, the fallback ladder, the adaptive grid as the check with its evaluator, refinement rules, settled rule and LSP references, what is stored), taken out of Appendix BC, which keeps M5.5's class-evidence pipeline; the `Reference:` lines of `star_stage` (both), `adaptive_grid`, `grid_evaluator`, `lsp_marginal` and `exponent_fit` point to the model book; no chapter renumbered | `1c37023` |
| 2026-11-30 | Audit E1, each star's L, T_eff and [Fe/H] in the model book: Chapter B12 "The star's luminosity, temperature and metallicity" (the chain of tasks; temperature and extinction fitted together from six bands with MARCS and MBM21's scale, the floors and the 2MASS variability term; the luminosity from K_s and the parallax; the [Fe/H] ladder and its Jacobian into the 3 × 3 covariance; the dust maps' prior by region; the metallicity validation; the tasks' inputs and outputs); the six modules' `Reference:` lines point to it | `6fbbc07` |
| 2026-11-30 | Audit E1 finished: the overview's routes (T1's: the per-star stage with NPE-IS and the exact likelihood, then the population fit; the amortized pipeline at the catalogue's scale, designed; the class-evidence pipeline), its map of the book and of the code with Part III and Appendix BF; the head's population section opens with T1's fit (B5, on the stage's stored draws or cells) before the catalogue-scale design; B2's "What the simulator draws" with T1's template-plus-LSP draw | `27a0b13` |
| 2026-11-30 | T1.19 (d), the grid's role revised after gold-v3's scoring (A54, `978593b`; your go): the grid ranks first on study 91's stars, at least as precise per star as a two-run nested-sampling reference and below the references' resolution, so not certified; the 2026-11-29 "ladder, not the grid" no longer stands: the grid and the network-placed grid are candidates for the bright stars and for rung 2, the routing as A54 proposes it (guided network on the faint stars, the grid or the network-placed grid on the bright ones, the rest measured by the rehearsal v1 against V ≈ 10) left to decide; model book B11 and the overview, design T1 §2b, readiness row 9; no code changed | `2ff106a` |
| 2026-11-30 | T1.21, T1.15, T1.19 (template session): the rehearsal v1 built and its pilot run (study 66 v1, A49; WP7's LSP-capture flag at merge; `population_inference.predictive`, the held-out check); study 90 read (A54, bp06: neither training nor a finer integration helps; the validation loss per noise level); the network variants (study 95: the periodogram's peaks by an NUFFT in the encoder, a focused noise schedule, 2-D and population-conditioned heads, on the v2 stream; submitted); studies 93 (coverage; v1 under the truths' prior and the wash-out sweep: faint stars biased low by the template's missing background, bright stars calibrated by β ≈ 0.7) and 94 (the hybrid beats plain IS on 3 of 4 stars; twisted SMC's overflow fixed) read; study 96 (the hybrid on the gold stars) submitted; studies 97 and 98, the template's model error (A66: half the power misplaced on the Kepler giants, structured, the centre's offset the background's; a free granulation and envelope background halves it) and its test on real Kepler and OGLE light curves with Harvey's and Karoff's profiles (submitted) | `4b3e640`, `6320397`, `eba5de2`, `4125195`, `4231c2d`, `3faafad`, `a2fcbf4`, `a2672bc`, `0ef7531`, this commit |
| 2026-12-01 | T1.19 (f) and T1.18 (your go): **each star's blend prior in the likelihood** (audit F6): `star_likelihood.fit_arrays` takes a `BlendMixture` on the blend columns, each node in closed form from shared solves (`marginal_likelihood.marginal_nodes`, exact where τ = 0) and with its own outlier EM (one shared EM overshot by hundreds of nats off the truth); the grid evaluator, NPE-IS and `amortized/exact` carry it; the stage stores each star's mixture and each node's offset with every cell and draw (`blend_delta`, `blend_reweighted`) and A_IPD; `BlendPrior.scale_mixture` vectorized (2 × 10⁵ draws, the mass from `MASS_PRIOR`); `star-stage --blend-prior fixed` by default until your call (the mixture costs 1.9–3.5× an evaluation; the rehearsal and the gold sample ran with the single scale); study 101 planned and running (A68); model book B3, B4, B11; register F4, F5. **DR4 from rusty's Gaia mirror** (your call: nothing downloaded): study 102 (`dr4-mirror-v0`, `dr4-mirror-check-v0`), `observations.gaia_mirror`, `tasks.dr4_mirror` (`mirror-check`, `mirror-extract`, `mirror-merge`, `mirror-scan-law`), the selection in DR4 itself (`star_list.query_mask`, `instrument_fit.quiet_query_mask`), `epochs-to-clean` reading its `.npz` batches; runbook D0, P9, A8–A9; register F6. `pilot-select` writes `candidates.npz` (every star whose ŝ was measured, the rejects, cells, drawn). Tests `test_blend_mixture`, `test_dr4_mirror`, `test_pilot_candidates` | this commit |
| 2026-12-01 | T1.19 (f): study 101 read (A68): the blend mixture on 295 unblended v2 stars and 120 strong blends: each node its own outlier EM (a shared fit errs by > 0.05 nat in a third of evaluations, up to 56 nat), Occam gain ~31 nat at the truth, ν_c unchanged on the bulk (the pulls grid-limited), 3× the cost; one star's false spike traced to a step in the no-blend node's outlier EM (part D, a fine line; new open question); `fixed` stays the default, the real-data comparison decides | (this commit) |
| 2026-12-02 | T1.15 (f), T1.21, the DR4 runbook (your requests): **the held-out set a region of the sky** (`rehearsal.held_out_by_sky`, from the source_id's level-12 pixel: ecliptic longitude 96°–168° pole to pole, the network's test lune grown west to 72°, 3.7 % → 10.0 % of T1's band; `population-fit`/`population-predictive --hold-out-sky test`); the runbook's D2 rule (every look and decision on the stars outside the lune, the lune scored once after the model is frozen); **cross-validation by sky sectors** (`--fold k/K`, `fold_by_sky`, `population-cv`; study 106, eight sectors of 36°, baseline and contamination, unconverged folds left out of the pool); **the law's calibration on real data** (`predictive.calibration_pit`: each star's measured νmax against the law's prediction widened by its measurement, coverage on informative stars; non-finite θ draws dropped and counted); **the per-star light-curve checks** (T1.15 (f) above; study 107). Tests `test_predictive_calibration`, `test_predictive_checks` | `e4673aa` |
| 2026-12-03 | T1.21, the DR4 runbook (your call): **a second held-out patch on the bulge**: 9° of ecliptic longitude on the Galactic centre, 262.3°–271.3° pole to pole (`rehearsal.bulge_wedge`), 8.5 % of T1's band beside the lune's 10.0 % (18.4 % held out); `held_out_by_sky` regions `test` (both), `lune`, `bulge`; the wedge cut out of its cross-validation sector; `population-predictive` reports each patch's score and calibration apart; runbook D2 (the held-out stars run only at the unveil, their own pilot and grid) | (this commit) |
| 2026-12-03 | Audit A1, A2; T1.15 (f) (your go): **the grid keeps the amplitude and the shape** (A1: each cell's `a_hat`, `a_sd` at its best node and its `s_profile`, π_j = log L_j − log Σ w_j L_j, nodes and weights in the header; each NPE-IS draw's Â, σ_Â; a prior p(s) or an amplitude relation can replace the interim ones without rerunning; 1.85× the cells' bytes; older shards read NaN); **the settled rule waits for a seeded peak** (A2: once log Z settles only the seeds' cells are split, a move of settle_tol restarts the refinement; a toy's narrow peak 0.5 nat short before, 0.012 nat now, 24.5k evaluations against 23.5k); **the light-curve checks read twice**, on all epochs and outside DR4's common windows (`observations.common_dips`: five dips and the bright-scatter window; `_clean` columns, both rates in the summary); a 45 ppt dip planted on a simulated star was absorbed by the slow terms and flagged by neither reading: the checks guard the rate, they do not find dips. Tests `test_stage_amplitude_shape`, `test_adaptive_grid`, `test_predictive_checks` | `85443da` |
| 2026-12-03 | DR4 eclipse candidates (your request): **what catalogues already know about study 110's 380 candidates** (`observations.known_variables`: Gaia DR3 by source_id, `gaia_source`, `vari_eclipsing_binary`, the classifier, `nss_two_body_orbit`, in chunks that raise if they keep failing; VSX and SIMBAD through CDS XMatch within 3″ of DR3's positions; `known_status`: known as a binary, and the period, the eclipse model's before the orbit's before VSX's); study 113 (`--fetch` the queries, run by hand; then `known.csv`, the shortlist's pages, at least two partner-confirmed events, 35 stars, 8 repeating, and each candidate with a known period folded on it). DR4's own tables are study 111's. Test `test_known_variables` | `3889765` |
| 2026-12-03 | DR4 eclipse candidates in the DR4 book (your request): **VSX and SIMBAD through Harvard's mirrors** (CDS's XMatch at Strasbourg did not answer from Flatiron, over HTTP or HTTPS: VizieR's multi-position cone search for VSX, a TAP upload joined to SIMBAD's `basic` for SIMBAD, Strasbourg as the fallback, a catalogue no server answers for raises; `--fetch` keeps the tables already fetched); **study 113 makes the book's section 2.3** (`notes/dr4_book/eclipse_candidates.tex`, one `\input` line in `dr4_book.tex`, agreed with the other session): the shortlist's pages (kv01, kv02), the dips candidates within 5° share (45 pairs against 2.9 by chance; three sat just outside the common windows, which were widened the same day), DR4's epoch flags (only bit 4, no more often on the dips), the catalogues' table, HS Cet's eclipse caught once (kv04), the folds (kv05); numbers `kv…`, table `kv_known_table.tex`. Tests `test_known_variables` (the server fallback, VizieR's `_q`, the SIMBAD upload) | `031db8b` |
| 2026-12-03 | DR4 book and notebook (your requests): **the eclipse section cut to its targets** (kv01 the detached candidates #15, #51, #4; kv02 the shallow, frequent dips #2, #6; kv04 HS Cet; kv03 the shared dips; every candidate's page and fold kept as PNG files in `data/eb_candidates/known/`); **DR4's own flags for the named targets** (study 111's `AllSourceFlags`: #15 a resolved pair in a crowded field, #2 an astrometric binary, HS Cet single and not variable; #51 and #4 not in the match, whose ids predate them); **the eclipsing binaries folded** (kv05, `kv_eb_table.tex`: 1 confirmed, 3 candidates, none a spectroscopic binary; a BLS period search with its aliases counted, which on HS Cet finds 5 697 periods fitting as well as VSX's; #15 best 8.137 d of 7, 4 of 8 dips in eclipse); the common windows' edges as first drawn kept for the record (`kvFirstEdge*`); **lab notebook A72** (study 113) and **Q.27** (its open questions); **the thermometer chapter rewritten** (why temperature and extinction together, the fit in seven steps, where it is weakest, how to read dr14, dr15, dr28). With the other session's section 2.3 (DR4's flags, dr35) and dr14's χ² at n − 3 in the same two shared files (`dr4_book.tex`, `numbers.tex`) | `cbd6b11` |
| 2026-12-03 | The model book's metallicity rule (your go): B12 (`b14_stellar_parameters.tex`) says clean GSP-Spec (first 13 flags zero; the text test, or the number below 10^46), its error times the clean values' pull against APOGEE, else the population's −0.2 ± 0.3; GSP-Phot not used (its offset and pull against APOGEE from the validation); the "ladder" wording gone. The DR4 book's thermometer chapter cites B12, not B14 | `dcd684a` |
| 2026-12-03 | DR4 eclipse candidates (your requests): **TESS for the shortlist** (`observations.tess`: the TIC within 5″, its Gaia id checked as an integer, light curves SPOC > TESS-SPOC > QLP, a box search per sector summed and refined; study 116): #51 an eclipsing binary in no catalogue, P = 9.2196 d, 38 ppt, all 4 Gaia dips in the eclipse; HS Cet's two equal eclipses; #15 flat in TESS, not an eclipsing binary of its own; tess01, tess02 (TESS over Gaia); **the variability surveys** (ATLAS, ASAS-SN, ZTF, Catalina, WISE by VizieR, K2 at MAST; ATLAS's array-valued columns dropped): only ASAS-SN's #362 (EA, 11.21 d) new; **what the stars are** (DR3's parallax, radial-velocity scatter, GSP-Phot, FLAME; `kv_eb_physics.tex`): #51 an F main-sequence star with an M-dwarf companion (~0.3 R☉, ±22 km/s expected), none of the binaries a giant, the candidates mostly dwarfs (17 of 372 with M_G < 2); the book's section and A72 updated; **study 120** (`dr4-eb-rv-v0`, planned, not submitted): DR4's velocities, orbits, flags and eclipsing binaries for the 36 stars on the mirror, `mirror-match --source-ids` (the ids in the bundle). Tests `test_tess`, `test_known_variables`, `test_dr4_mirror` | `35783fe` |
| 2026-12-04 | DR4 eclipse candidates (your requests): **DR4's orbits** (study 120 run on rusty, fetched by rsync): 6 of the 36 stars have a two-body orbit (`kv_eb_orbits.tex`); **#51 confirmed**, SB1 at TESS's period (9.2186 ± 0.0017 d), K₁ = 23.6 ± 1.6 km/s, M₂ = 0.32 M☉ from the mass function with FLAME's M₁ and sin i ≈ 1; **#362** (ASAS-SN's EA) SB1 at 11.2131 d, M₂ = 0.81 M☉, and its three Gaia dips fold on ASAS-SN's epoch and DR4's period with nothing fitted (chance 7×10⁻⁵; figure ebo01); **#66** edge-on (i = 89.5 ± 2.0°, 68.6 d), never seen by TESS, a target; DR4 flags none as eclipsing; numbers `ebo…`; the book's section and A72 (two decisions) | `b2b78bc` |
| 2026-12-04 | DR4 eclipse candidates (your requests): **figure ebo02**, #51 and #362 each drawn to scale on its orbit (symbols ∝ mass, masses, P, e), beside Gaia's and TESS's photometry and both folded on TESS's ephemeris; **#362 in TESS** (fetched by `--fetch`): 7 eclipses, P = 11.210175 ± 0.000007 d (DR4's within 1.3σ), both eclipses seen (417 and 375 ppt), the second 0.464 of a period on and 1.24× as long, as DR4's e and ω predict (0.44, 1.36); Gaia's three dips fall on TESS's shallower eclipse 86–93 cycles back, their depths matching TESS's eclipse shape; numbers `eboThreeSixtyTwoTess…`; book and A72 (one decision); next, a light-curve model of #362 | `c6ed2f9` |
| 2026-12-04 | T1.24 (a)–(c): **thermometer v5**, ℓ from K_s and the parallax given the RVS/XP labels' T_eff, log g, [M/H] and A₀ (`stars/label_luminosity.py`, task `thermometer-labels`, study 83's `thermometer-v5`); study 123: A₀'s error by the three-cornered hat (labels 0.05 mag, APOGEE's infrared 0.17–0.26, the dust map 0.09–0.54), the red clump's width flat in A₀ with the spectra's extinction; register H4; model book B14 "From the spectra's labels", notebook A74; study 112 reads any grid run (the grid pilot's first look) | (this commit) |
| 2026-12-04 | T1.25 (a): **the giants' own white noise** (study 124, `tasks/short_lag.py`: `short-lag`, `short-lag-summary`; notebook A75): at zero lag 0.6–1.3 ppt beyond Gaia's σ on the pilots' 1 200 giants, at or above the applied jitter; the cluster run planned. The DR4 book: thermometer v4 and v5, the giants' white noise, the grid pilot's first look (study 112's numbers `gpf`; study 123's rxa03) | (this commit) |
| 2026-12-04 | T1.26 (a): **one-sided dips flagged** (study 125, `observations/dips.py`, tasks `dip-flags`, `dip-flags-summary`; notebook A76; the DR4 book's grid pilot): pilots 1 clear, 5 candidates, the mirror 3 and 9; the cluster run planned. T1.25's run resubmitted on the pushed code | (this commit) |
| 2026-12-04 | T1.25 (b)–(c): the giants' white noise on every T1 candidate (903 512; the red giants' 1.5–9 × the jitter); **the jitter recalibrated** with the giants' floor (`InstrumentFit.with_giants`, task `instrument-giants`, run `dr4-instrument-giants-v0`); the grid pilot's ν_max excess by colour (study 112's `gpf`); the DR4 book (gwn02, the colour link), the model book's B3 | (this commit) |
| 2026-12-04 | T1.26 (b)–(c): the dip flag on every T1 candidate (234 clear, the mirror 1 142); **the GP eclipse test** (study 126, `star_inference/eclipse_test.py`; notebook A77): the grid pilot's 293 stars, no periodic eclipse | (this commit) |
| 2026-12-04 | The pipeline calibrated against Kepler and TESS (your request: "cross match our sample with Yu's catalog, and the other one, and run our fits"): **study 127** (`kepler-tess-calibration-v0`): Yu 2018, Yu 2020 and Hon 2021 matched to DR4's pre-cut list within 2″ (KIC→TIC positions and Hon's table by `--fetch`); 210 stars outside the held-out sky, Kepler 30 in each ν_max bin from 0.1 to 20 µHz, TESS 30 at 5–10 and 10–20 µHz (Hon's lowest is 5.5); the grid pilot's fit unchanged on them with the giants' instrument (`dr4-instrument-giants-v0`, the other session's request); the comparison's bias and coverage per bin, figure kc01 when read; **`pilot-select --source-ids`** (only the named stars, all kept); planned offline, 53 A100 tasks; runbook §D7 (with the other session's `dr4-instrument-giants-v0` submission in its status table). Tests `test_kepler_tess_calibration`, `test_dr4_campaign` | `80d8cd9` |
| 2026-12-04 | Study 127 on the floor without the held-out sky (the other session's request after your call that the held-out sky is kept even from the noise model): `INSTRUMENT` is `dr4-instrument-giants-v1`, the run renamed `kepler-tess-calibration-v1`; v0 failed at its pilot (submitted on 30e3a04, without `--source-ids`) and ran nothing; runbook §D7 and its status row | `752c1e1` |
| 2026-12-04 | T1.25 (d), T1.26: **the held-out sky kept from the noise model** (your call): the short-lag and dip summaries drop DR4's held-out sky (`--hold-out-sky test`), read another run's shards (`--from-dir`) and refit by sky fold (`--folds`); runs `dr4-instrument-giants-v1` (the floor; v0 retired) and `dr4-dip-flags-v1` planned | `d6a089e` |
| 2026-12-04 | T1.25 (e): **the calibrated error table** (`tasks.short_lag.error_table`, tasks `short-lag-errors`, `instrument-errors`; `InstrumentFit.with_error_model`; `InstrumentModel.error_scale`, the likelihood's noise s σ² + j²); run `dr4-instrument-errors-v0` planned; NPE pilot v1 on the grid pilot's stars planned (study 83, `npe-pilot-v1`); the DR4 book's contents list, section 6.3 (dips), gwn03 (where the noise is fitted) | `589601e` |
| 2026-12-04 | T1.25 (e)–(f): the error table read (the line fails its cross-validation; the floor model's pulls 0.78–1.70 along the reported error; gwn04, numbers `gwe`, `gwf`); the noise curve coded (`InstrumentModel.error_curve`, `InstrumentFit.with_noise_curves`; its per-epoch fit waits for each epoch's error); **experiment 1** (`short-lag-luminosity`, run planned); floor v1 done; NPE pilot v1 and the Kepler/TESS calibration v1 submitted | `67bef52` |
| 2026-12-04 | T1.27 (a): **the null-population dropout** (`EncoderConfig.population_null`, `posterior.null_population`, `draw_training_population`; validation by mode; `star-stage --null-population`); study 119 v1 planned (`network-dr4-v1`); the model book's B8 table; experiment 1 submitted | `65f6119` |
| 2026-12-04 | Audit, the pipeline's coherence (your request: "scan through it for flagrant problems in the way the various modules interact"): four readers over the hand-offs (DR4 → clean → instrument → stage; the stage and its readers; the thermometer → selection → law; the training stream against the likelihood); the list (A: comparisons that would mislead, B: latent, C: small) with the other session, which takes A1–A2, B1, B2, B5 to you. **Four guards** (your go): `population-fit --no-selection-term` (the band cut kept, only the term dropped: study 84's fit-nosel arm fitted other stars than `fit`); `population-predictive` raises on real data when the held-out sky or a fold holds no star (the pilots skip it, so the score was empty and passed); `load_head(path, prior)` refuses a head trained under another prior (its header's settings; none: `t1-v1`), and `merge`/`overlay` refuse files of different priors; study 127's comparison counts each Kepler star once (Yu 2020 first; 40 of 150 were in both). Tests `test_t1_population`, `test_star_stage`, `test_npe_stage`, `test_kepler_tess_calibration` | `0e0df26` |
| 2026-12-05 | T1.28 (a), R1 (1/2), the move: the held-out sky (the lune, the bulge wedge, the folds, the hashed share) from `tasks/rehearsal.py` into `validation/held_out_sky.py`, every caller updated (tasks, studies 84, 106, 127, `dr4_book_checks`, tests); no result changes. T1.28 added (your call: "centralize concepts in modules ... a single version of the truth"), design `design/single_source_of_truth.md`. `tasks/short_lag.py` and study 124 still import through `rehearsal` until the other session's commit | `e8317c3` |
| 2026-12-05 | T1.28 (a), R1 (2/2), the policy: `HELD_OUT = "test"` and `leave_out`; `pilot-select`, `dip-flags-summary`, `star-checks` and `population-fit` leave the held-out sky out by default, `"none"` takes it in and a blank raises (before, blank meant every star); `population-predictive` on real data skips held-out stars unless the region is named (the unveil); `instrument-fit --hold-out-sky`, default the whole sky (decision 4, your call: it calibrates the instrument, leaks nothing about the law, and the held-out pixels need their own calibration; study 124's giants floor keeps the held-out sky out). **Changes results** for runs that did not name the option: study 83's `run()` now leaves the held-out sky out; studies 66 and 66_full pass `"none"` and reproduce. Tests `test_predictive_calibration` (2 new), `test_instrument_fit`, and three expectations | `11654c0` |
| 2026-12-05 | T1.25–T1.27 reads: experiment 1 read (study 124 `luminosity_figure`, gwn05: d ln j(0)/dℓ > 0 in all 23 bins, median 0.39; `short_lag.luminosity_trends` unweighted, the run's weighted trends had zero-width intervals) and experiment 1b built (`galactic_latitude_of`, `fit_by_luminosity_and_latitude`, `--b-edges`, `dr4-short-lag-latitude-v0` planned); the dip flag in detail with its false-positive checks (study 125 `v1_numbers`); the dusty star's ν_max with and without its dips (study 126 `dusty_star`, gpe02) and flares; NPE pilot v1 against the grid (study 112 `npe_vs_grid`, gpn01: the red excess +0.73 → +0.16 dex); the Kepler/TESS calibration read (study 127 `book_figure`, kc02: low above 3 µHz, −0.8 dex at 10–20); DR4 book and runbook | `5be484c` |
| 2026-12-05 | T1.28 (a), R1 finished after the other session's commit: `short-lag-summary`, `short-lag-errors` and `short-lag-luminosity` leave the held-out sky out by default (`leave_out`; `none` takes every star) and import from `validation/held_out_sky`; study 124's v0 summary passes `none` (it reproduces v0), its current runs already named `test` (experiment 1b unchanged); `test_short_lag_task`'s import. Nothing reaches the held-out sky through `rehearsal` any more | `821ed88` |
| 2026-12-05 | T1.28 (c), R3 (1/2), the move: the likelihood's outlier component (a Cauchy of width max(10 σ, 0.1), A37) defined once in `star_inference/instrument_model.py` (`likelihood_instrument`, `OUTLIER_SCALE`, `OUTLIER_FLOOR`, `OUTLIER_DOF`) and every per-star likelihood built from it (`star_stage.base_instrument` and the `OUTLIER_*` copies in `star_stage` and `amortized.exact` removed; tasks `star-stage`, `star-checks`, `grid-refinement`, `detected-weights`, `head-probe`, `posterior-check`; studies 31, 35, 39, 44, 101; model book B4); `instrument_fit` uses the shared o² with its own values until decision 1. The home is `instrument_model`, not a module in `observations/`: it already held the formula and nothing before `star_inference` needs it. No result changes | `f95acb9` |
| 2026-12-05 | T1.28 (c), R3 (2/2), audit B1: the readers that computed σ² + j² themselves take the instrument's `noise_variance`: the network's tokens (`stream.tokens`, the stage's `stage_tokens`) and pilot-select's S/N (`excess_scale(y, variance)`, the star's `instrument_for`; the rehearsal's survey the same with its planted jitter). The same numbers for every instrument used so far (error scale 1, no noise curve); under a scale or a noise curve the network now sees the instrument's whole noise, as the likelihood does. Kept apart on purpose: the network's input mixture (frozen with the trained networks) and the simulator's outliers. Test `test_stream_v2` (the tokens under a scale and a curve) | `439154f` |
| 2026-12-05 | T1.25 (f), experiment 1b read (`dr4-short-lag-latitude-v0`; study 124 `latitude_figure`, gwn06, numbers `gwb`; DR4 book §2.3, runbook): the luminosity trend survives at fixed Galactic latitude (median 0.37, 0.34, 0.39 at latitudes 0–10°, 10–20°, above 20°; whole sky 0.39) and j(0)'s level does not follow latitude (high over plane 0.98): not crowding. Left: a stellar share white over hours, reddening at fixed observed colour, or an instrumental response to the star's variation | `740a1dd` |
| 2026-12-05 | T1.28 (b), R2 (1/2), the move: `studies/dr4_inputs.py` names every DR4 input once (thermometers v1–v5, the instruments, the networks, the clean list, the priors), says which are current (`CURRENT`) and freezes each planned or made run's set (`RUNS`, read with `inputs_of`); studies 83, 84, 115, 124 and 125 read their thermometer, instrument, head, clean list and prior from it (106 through 84); `check_same` refuses to compare stage files whose recorded inputs differ unless the difference is allowed. All 24 run variants of studies 83, 84, 106, 115, 124 and 125 plan identically before and after; no result changes. Test `test_dr4_inputs` | `a7b86a6` |
| 2026-12-05 | T1.28 (c), R3, the rewrite (decision 1 accepted, your call: "align the meaning of epsilon and centralize as much as possible the concepts"): the fits that measure ε use the likelihood's outlier component. `instrument_model.log_outlier` and `outlier_weight` (the numpy twin of the likelihood's, tested equal); `fit_instrument` defaults to the Cauchy (ν = 1, k = 10, floor 0.1; before, a Gaussian of 10 σ); `short_lag_jitter` returns `eps_epoch`, from `epoch_outlier_rate`, 1 − (1 − ε_pair)^½. Model book B3; the design note's R3 checks (the drift is chromatic; the giants' pair ε 0.2–0.9 % per epoch, a lower bound). Results change at R5's refit. Tests `test_instrument_fit` (the planted-Gaussian tests fit the Gaussian; planted Cauchy outliers recovered by the default), `test_instrument_model` | `63992ec` |
| 2026-12-05 | T1.28 (b), R2, the rewrite: study 84's planned law runs and study 115's `em-dr4-v0` read the current thermometer (v5; they had read v2 and v4, audit A2), their other inputs kept; study 112's network-against-grid comparison checks the two stage files' recorded inputs (`check_same`, the instrument and the network allowed and stated); the inspection sheets (studies 112, 118, 126, `star_plots`) take each row's noise from the instrument file the stage recorded (`star_plots.with_noise`: the error scale or the noise curve, and the jitter; also each row's outlier rate and variance) instead of the stored scalar jitter, which is 0 under a noise curve. The law runs' results change when run; the sheets' noise changes. Tests `test_dr4_campaign`, `test_dr4_inputs` | `333c230` |
| 2026-12-05 | T1.26: **the dusty star in detail** (study 126: `dusty_refit`, `dusty_detail`, `mixture_fit` the likelihood's outlier EM in numpy; the DR4 book): its grid run locally with and without its 14 dips. The pipeline's outlier mixture takes 12 of them and fits what the clean light curve fits (amplitude 15 ppt, against 45 under a plain Gaussian); ν_max 27.0 and 27.2 µHz, both piled at the prior's top (29 µHz). The dips cost a flat 71 (Gaussian) or 55 (mixture) in ln L from 15 to 29 µHz, so they cannot move ν_max; gpe02's peak at 26 µHz corrected (it held Q, s and the LSP at the dipped fit's best cell). The expected ν_max (24 µHz at 3 M☉) on gpe04–05. The book's "A likelihood that knows about dips": a one-sided visit-level mixture in closed form, to add only if the flagged stars show the present mixture missing obscured visits | `9890c84` |
| 2026-12-05 | T1.25: **the giants' noise from the giants, proposed** (design `giants_noise_v2.md`; your calls: the quiet stars leave the giants' noise model, the bad-time windows stay fixed, test whether the reported error is informative within stars, find the instrument by scan angle, field and lag). Step 1: the short-lag pairs keep each epoch's own σ, time, scan angle, flag and transit id (`instrument_fit.short_lag_pair_epochs`, `short_lag.star_pair_epochs`, `read_pair_rows`, which refuses older shards); run `dr4-short-lag-v2` planned (study 124, `STUDY124_RUN=pairs-v1`; 2 genx jobs, worst 50 CPU-hours, ~2.6 GB). `dr4-short-lag-v1` went out by mistake on the code before this commit: cancel it, do not fetch it. Test `test_short_lag_task` | `f1c436b` |
| 2026-12-05 | T1.29 proposed: **binarity, long secondary periods and missing modes** (design `binarity_and_modes.md`, your call: "plan the study for binarity, this will involve fetching RVs"); step 1 built: study 129 reads DR4's RV summaries, orbits, LPV and RV-variability tables for T1 outside the held-out sky (task `t1-ids`; `mirror-match --max-cells` for a cost check), and the epoch RVs of the two scan-angle dippers; check run `dr4-binarity-labels-check` planned. T1.25: `dr4-short-lag-v2` read (giants_noise_v2.md): the reported σ is informative within a star with a variance slope 1.5–3.5 by bin; single-epoch outliers symmetric in colour, lopsided in G; the scan angle a 5–16 % effect within stars. Tests `test_dr4_mirror` | `aec580c` |
| 2026-12-06 | T1.26, T1.29: **the "dusty star" is a blend** (study 126 `scan_angle_dips`, figure gpe06, numbers `gpb`; study 129 `first_labels`, numbers `bnl`; the DR4 book rewritten): its dips last one transit, follow the scan angle (p = 0.009), carry 7.8 × the reported error and DR4's colour-problem flag; DR4 pairs it with a neighbour, sees two image peaks in 76 % of transits and gives no BP − RP. A twin does the same. Over T1 (714 038 stars, v0's RV labels): 13.5 % `non_single_star`, 9.2 % with RV scatter over 3 × errors; 37 % of the dip flag's 188 clear stars look blended against a few per cent of T1: the flag needs a blend guard. v0's orbit merge ran out of memory (given 32 GB, to resubmit) | `1609673` |
| 2026-12-06 | T1.29: **quality flags** (`stars.quality_flags`, task `quality-flags`, run `dr4-quality-flags-v0` in study 129, `dr4_inputs.QUALITY`; your call: "build the flags"): no colour, σ(A₀) > 1 mag, RUWE > 1.4, two image peaks in > 10 % of transits, a DR4 resolved pair. The catalogue leaves out the first two (26 of 714 038), the law all five (18 931, 2.7 %, before the pairs): `population-fit` and `population-predictive --quality` (study 84's runs pass it), `dip-flags-summary --quality` keeps the flags and counts the unflagged. Model book B6, the selection. Tests `test_quality_flags`, `test_dr4_inputs` | (this commit) |
| 2026-12-05 | T1.28 (c), study 128 (your request: "I want to see these results in the dr4 book, your new epsilon as a function of G magnitude, color, and the sky map for the jitter"): the in-use instrument fit refitted locally under the likelihood's Cauchy (309 638 quiet stars, the whole sky, the star-excess model), a fit with eight colour bins, the drift per colour group and the giants' per-epoch ε from their pairs; DR4 book, "The instrument under the likelihood's outliers" (lo01–lo04, numbers `lon`): ε 0.10–0.93 % against 0.56–5.1 % in use, j₀ × 1.01–1.10, the sky map unchanged (correlation 0.97), the drift chromatic (rms 0.06–0.15 ppt by colour). The 41k check's larger j₀ and sky changes came from the star-excess model off (design note corrected). Test `test_likelihood_outliers_noise` | `c1b25aa` |
| 2026-12-05 | T1.28 (c), R3 follow-up: the slow test of the star-level mixture (`test_instrument_rehearsal`) failed under the Cauchy default (j₀ off by 10.2 % against a 10 % bound). The planted outliers are 10 σ wide with no floor, and the Cauchy's floor of 0.1 is 100 σ for a bright star, so they went into j₀. The test fits at the planted width (floor 0) to isolate the mixture; `simulation.quiet_stars`' docstring names the fit's component | `5913a54` |
| 2026-12-05 | T1.28 (d), R4 (1/3), the move: the prior's numbers typed once, in `stars/seismic_prior.py`. `TemplatePrior`, `LSPPrior`, `GridPriors.q_range`, the population model's LSP ranges and `lsp_injection`'s bounds take `T1_V1`'s fields as defaults; `grid_refinement.X_RANGE` removed, its readers (`production_arms`, `gold_reference`, `likelihood_profile`, `injection_coverage`, studies 44, 45, 88, 103) take `SeismicPrior.core_x` (new). No result changes. Decisions 2 and 3 accepted (your words: "Accept decisions 2 and 3"). Test `test_seismic_prior` | `94d2baa` |
| 2026-12-06 | T1.28 (d), R4 (2/3), decision 2: the grid's amplitude prior flat in ln A over the version's amplitude core (10⁻⁵–0.3; `GridPriors.amplitude_range`, `GridPriors.from_seismic`, the stage through it), integrated by a Laplace step truncated at the core's edges (`class_evidence.laplace_in_box`, within 0.01 nat of quadrature); before, a log-normal about 1 %, a decade either way. NPE-IS follows (the grid's likelihood); `sbc-coverage` draws A from the same prior; studies 44 and 93; model book B9, B13. **Results change** at the next grid or NPE-IS run, faint stars most; golden numbers unchanged. Tests `test_class_evidence`, `test_grid_evaluator`, `test_injection_coverage` | `2e9b308` |
| 2026-12-06 | T1.28 (d), R4 (3/3), decision 3: every run names its prior. `seismic_prior(name)` has no default and refuses an empty name; the 17 tasks that build the prior take `--prior` (required) and build from the version (`TemplatePrior.from_seismic`, `GridPriors.from_seismic`; the selection helpers take it keyword-only); `star-checks` reads the version its stage file recorded and refuses a `--prior` that disagrees; `head-probe` records it. The studies name the version each run used: `t1-v1` for every run that named none (including study 83's bright run and study 115's rehearsal, the other session's agreed lines), `t1-dr4` where recorded; study 115's em-dr4-v0 (a `t1-dr4` prior on a `t1-v1` head) marked superseded, the stage refuses it. Model book B9, B13; design note. No result changes. R4 done | 95f1307 |
| 2026-12-06 | T1.29: **DR4's orbit tables and the quality flags v1–v2** (orbit merge streamed, long text ragged; resolved pairs recorded, not cut; RV method from AllSourceRvs, method 2 = combined CCF for G_RVS^ext > 11, Sartoretti et al. 2026, left out of RV labels); the DR4 book's "Quality flags, binaries and blends" (numbers `bqf`, `bnl` on method 1). T1.30 added: the noise fitted, checked and injected, giants-v2, the network retrained, the pilot, a rehearsal, then the full run | (this commit) |
| 2026-12-06 | T1.30: **the EM pilot on network-dr4-v1 built** (study 115 `EM_RUN=dr4-v1`, `em-dr4-v1`: the grid pilot's 300 stars, round 0 the same network unguided with `--null-population`, 3 EM rounds, t1-dr4, giants-v1, thermometer v5, the fit with quality t1-v2; `dr4_inputs` HEADS `dr4-v1`; 15 jobs, worst 56 A100-h; to submit after one-b); T1.30 (a)–(c) planned in detail (`giants_noise_v2.md`: forms M0–M3, fits F1–F3, checks C1–C7). Test `test_network_dr4` | (this commit) |
| 2026-12-06 | T1.28 (e), R5, the move (your words: "change dips for dimming throughout"): the instrument's common dips are the common dimming. `observations.common_dips` → `observations.common_dimming`, `in_common_dips` → `in_common_dimming`, `DR4_COMMON_DIP_WINDOWS` → `DR4_COMMON_DIMMING_WINDOWS`, star-checks' `--skip-dip-reading` → `--skip-dimming-reading`, study 108's `common_dips`/`common_dip_sky` → `common_dimming`/`common_dimming_sky` (its sky maps' kind `dimming`), figure qo02 → `qo02_common_dimming` (redrawn: its legend read "Dip windows"); every caller (tasks, studies 83, 107, 108, 110, 112, 113, 116, 120, tests) and the prose (the DR4 book, notebook A72, the runbook, the register, the design notes). Kept: the stars' own dips (study 125's flag, eclipses) and stored names (`rows_in_dips` in star-checks' files, the `qoCd…Dipped` numbers). No result changes | 5ed1d65 |
| 2026-12-06 | T1.28 (e), R5 (1/2), the windows recorded: DR4's common windows in named versions (`observations.common_dimming.COMMON_WINDOWS`: `dr4-w0`, the first, dropped 2026-12-03 10:07–11:56; `dr4-w1`, widened, current; `kept`), a file from before read from its times (`windows_from_times`); clean files record the version dropped (`common_windows`), `quiet-epochs` refuses two versions and carries it, `instrument-fit` records it in the instrument file (`InstrumentFit.common_windows`) and summary, stage files record their light curves' and instrument's (`common_windows`, `instrument_windows`), `star-merge` refuses shards that differ, `dr4_inputs.RECORDED` compares both (the other session's agreed line); `study_support`'s stale re-export removed, studies 108 and 110 read `common_dimming` (108's figures had read names `study_support` no longer held, `TIME_TO_BJD` since 0a33cdf). Read from their times: the quiet input and so `bright-v0` and `giants-v1` kept the windows, the current clean list dropped `dr4-w1`. The refit planned (study 128's `run()`, `dr4-quiet-refit-v0`: the quiet stars re-cleaned with `dr4-w1` and refitted in `bright-v0`'s configuration; 3 jobs, 45 genx tasks, 48 CPU-hours at worst), not submitted. Model book B1; register C7; design note (decision 5 proposed). No result changes. Tests `test_common_windows` (new), `test_dr4_mirror`, `test_quiet_epochs_run`, `test_star_stage`, `test_npe_stage` | d5bf609 |
| 2026-12-06 | T1.28 (e), the move continued (your words: "dimming was to replace the general term dip", eclipses kept): every dip is now dimming. `observations.dips` → `observations.dimming`, `tasks.dips` → `tasks.dimming`, study 125 → `125_one_sided_dimming.py`, notebook A76 → "One-sided dimming" (`a76_one_sided_dimming.tex`), `tests/test_dips.py` → `test_dimming.py`; names in code (`K_DIMMING`, `dimming_shape`, `scan_angle_dimming`, `_dimmed_epochs`, the flag's task functions, the tests); figures kv03, gpe01, gpe06 renamed (`kv03_shared_dimming`, `gpe01_dimming_rises`, `gpe06_scan_angle_dimming`); the prose of studies 108, 110, 113, 116, 118, 120, 125, 126, 129, the DR4 book (§ "Dimming and eclipses in the giants"), notebook A71, A72, A76, A77, the runbook, the binarity and giants' noise notes. Kept, as stored: the task names `dip-flags`, `dip-flags-summary` (past runs' stage directories), `dips.npz`, `dips_<i>.npz`, `data/dip_flags/`, run names, data columns and keys (`f_dip`, `n_dip`, `rows_in_dips`, study 108's kind `dips`, study 126's table), the numbers' macros. PLAN's history not rewritten. No result changes | e36bf02 |
| 2026-12-06 | T1.30 (a)–(c): **the noise-scale campaign built** (`star_inference.pair_noise`, tasks `noise-scale-fit`, `noise-scale-summary`, `noise-scale-verdict`; study 124 `dr4-noise-scale-v0`: forms M0–M5 per bin (M5 a scale per field of view, a check; C1 with ecliptic-latitude bands; the quiet stars' sky term kept on the noise curves, mean zero per bin, and judged on held-out pairs) with each star's white noise and signal integrated over log-normal populations and offsets cross-fitted, C1–C5, the candidate giants-v2 by `instrument-errors`, C6 on the grid pilot's stars against `dr4-npe-pilot-v1`; 11 jobs, worst 20 A100-h). Injections on the real pairs found and fixed two biases before submitting. Tests `test_pair_noise` Then (Alexandre's questions, same day): C1 gains ecliptic-latitude bands and M5 a scale per field of view (the pairs over-weight |β| ≈ 45° and lean to FoV 2); the quiet stars' sky term goes back on the noise curves, mean zero per bin, judged on held-out pairs (it loses on three bins; the giants' own sky map, ~4 % rms beyond noise and the inner plane +5 %, does not follow the quiet stars' η: a giants' own sky term proposed); gwn03's sectors drawn one colour each; `dr4-quiet-flags-check`/`-v0` planned (the quiet stars' binary and blend flags). | (this commit) |
| 2026-12-06 | T1.30: **the cross-validation folds redrawn as balanced patches** (Alexandre: "the sectors should be somewhat homogeneous"; "let's keep the held out set"): `held_out_sky.fold_strata`, `deal_folds`, `fold_by_sky` on a frozen table (`validation/fold_patches.npz`, study 130): level-3 patches (the 55 most crowded cut in four) dealt to the folds within strata of inner Galaxy or |b| band, |β| tercile and dense sky; each fold 12.4–12.6 % of the noise fit's giants, 14–18 % inner Galaxy, 36–40 % dense (the sectors: 5–28 %, six with no inner Galaxy). The held-out sky kept, its stars to join the final fits once scored (runbook). The DR4 book's dr31 and gwn03 redrawn, and gwn07 added: the giants' own sky beside the quiet stars' sky term (rank correlation 0.00; inner plane +5.0 % against +12 %). `dr4-noise-scale-v0` re-planned on it |
| 2026-12-06 | T1.30: **the EM pilot's head from the training's latest checkpoint** (em-dr4-v1's first submission failed: no `network-dr4-v1/one-b/model_00.eqx`, one-b exporting in one-a's folder and the training short of 10⁶ steps): `export-head --step -1` takes the latest checkpoint; em-dr4-v1 gains a `head` stage; `dr4_inputs.HEADS["dr4-v1"]` at `one-a/`. (e) rewritten: one last retraining with the noise drawn log-normal and widened (jitter median 0.8 ppt, σ_ln 0.9; error factor 0.30, 0.35), from the giants' measured noise and the inner Galaxy's tail. dr4-quiet-flags-v0 sized from its check (32 × 45 min) |
| 2026-12-07 | T1.28 (c), R3 ticked: one row variance and one outlier component, every reader through them; the noise's fit (the shoulder, the drift by colour, the giants' sky pattern, ε's source) moved to T1.30 (your call: "most of the audit is done"). Decision 5 accepted (your words: "accept decision 5"): once the refit's instrument exists, the stage refuses an instrument whose recorded windows differ from its light curves' unless the run names the difference; until then it records them. Design note updated. No code changes | da6648a |
| 2026-12-07 | T1.30 (e): **the v4 training stream and network-dr4-v2** (your words: "the distribution shouldn't be uniform, over noise range, rather something like a log normal"; "work on the log normal noise draws, I'll submit those jobs tomorrow"): each star's jitter log-normal (median 0.8 ppt, σ_ln 0.9) and its error curve × a log-normal factor (0.30, 0.35), both truncated to 0.1–30 ppt by the inverse CDF (one uniform a draw); v3's random stream unchanged (frozen values). Study 119 v2: library (v0's seed), validation under v4, one-a and one-b as v1's; 4 jobs, 13 tasks, worst 48 A100-h and 1 590 CPU-h; run locally in tiny form. Also `star-checks` frees each star's compiled likelihood (607f424: the noise-scale campaign's `checks-old` was killed at 8 GB), and study 124's quiet stars' refit without the flagged ones (`quiet_flags`, `quiet_refit`, figure gwn08), the flags fetched the next morning (72 291 of 309 638 flagged) | (this commit) |
| 2026-12-07 | T1.30 (a)–(c): **the noise-scale campaign read, and rejected** (your words: "I want to see in the dr4 book the results for those fits first, and a precise explanation with equation of which noise model you fit, what went wrong in the injection and which degeneracies you've uncovered"): DR4 book §"The giants' noise with the error scale fitted" (figures nsc01, nsc02; numbers `nsc`, `nsp`). 2 of 13 checks pass; the scale is real (M1 +3 418 held-out log likelihood), the fit is not calibrated. Found: C1's z used exp⟨ln j⟩ (with ⟨j²⟩, var z 1.003 and 1.008 on bins 0 and 13, against 1.074 and 1.169); c–j and j–b ridges with L-BFGS stopping on them; the j population's 8-node quadrature collapsing at G 10.8–11.6 (σ_j 8–25); C5's bias −1.7 % at the median, the star signal's by one probe. Study 124's probes (`noise-probe`, `real-probe`). The quiet stars' refit planned on the cluster (your words: "let's plan the quiet star fit on the cluster"): `dr4-quiet-refit-v0`, `instrument-fit --leave-out-flagged` (new), the rule moved to `stars.quality_flags.binary_or_blend` | (this commit) |
| 2026-12-07 | T1.30 (e): **network-dr4-v2 on hold** until the noise model is settled (your words: "let's hold off on retraining until we have settled the noise model"); the v4 stream and the run stay built | (this commit) |
| 2026-12-07 | T1.30 (a)–(c): **the z formula and the stopping rule fixed, `dr4-noise-scale-v1` planned** (your words: "let's fix the z formula and the stopping rule", "let's run this on the cluster"): held-out z from each star's posterior mean of V (E[j_i²], E[b_i], and M3's scan-angle factor, which v0's z left out); L-BFGS stopped when the total nll falls by < 0.01 nats over 20 iterations. Bins 7 and 22 refitted locally: the same fits as v0, var z 1.13 → 1.008 and 1.013. v1 is v0's campaign on this code (the old noise's C6 checks reused). Also the DR4 book's labels tables and "How the forms differ" (nsc04, nsc05, numbers `nmc`), and the 6 h pairs (two epochs of one field one spin apart, the difference of two pairs sharing an epoch: `pair_noise.six_hour_pairs`, `six_hour_fit`; your words: "add their difference"), their run still to read | (this commit) |
| 2026-12-07 | T1.30 (a)–(c): **the 6 h pairs in v1's fit task** (your words: "include it in the campaign"; "let's just call it the 6h pair"): M5 on them per bin and per injection, the FoV check reading them; locally on all 25 bins f −0.24 to +0.30 (errors ~0.02), falling with colour | (this commit) |
| 2026-12-07 | T1.30 (a)–(c): **the 6 h pairs in the DR4 book** (your words: "write the 6h pairs into the book now"): §"The two fields of view: the 6 h pairs" (Eqs. for the pair and its variance, why not model-free or quadratic, nsc06, numbers `nsh`, f by colour, what it would mean), and v1's fixes; not yet established until v1's injections | (this commit) |
| 2026-12-07 | T1.30 (a)–(c): **v1 read, the quiet refit read, Gaia's renormalisation, experiment 2 built** (your words: "plot the results from the last round of experiments", "plot all the relevant quantities in the book", "run the extinction split", "that should be running on the cluster"): v1 rejected (2 of 13), held-out var z 1.00–1.03 in every bin, fits unchanged, C3's tails and C5's bias remain; the 6 h pairs' f unbiased on injections, colour-ordered on the data (the telescopes); the quiet stars' j₀ unchanged without binaries and blends. DR4 book: §"The second campaign, v1" (nsv01–nsv04, numbers `nsv`), the quiet refit (gwn08, gwn09, `gwj`, `gwr`), §"Gaia's own error renormalisation" (ren01, ren02, `ren`: DPAC's added error 1.8× our quiet j₀, colour-blind). Experiment 2: `short-lag-luminosity --split a0` (`short_lag.fit_by_extinction`, `extinction_colour_excess`), study 124 `dr4-short-lag-extinction-v0`, figure gwn10 after the fetch; a test. Runbook rows. |
| 2026-12-07 | T1.30 (i): **the common windows dropped by every quiet-star reader, the day-scale diagnostics, the noise model written out** (your words: "mask and redo", "put this explanation in the dr4 book", "describe again in detail the new model"): the quiet epochs file kept the windows (1.4 %); study 124's readers (`QuietEpochs`), `quiet-noise-parts --windows` and now `instrument-fit` (`--keep-common-windows` to keep; `windows_dropped`) drop them; laptop analyses redone (every number within 4 %); `dr4-noise-parts-quiet-v1` planned; `sigma-term-diagnostics` (numbers `rsig`, rsg01); DR4 book §§ "Why the excess peaks at about a day" and "The noise model in detail, and how z is computed" (Student-t in the pair fits, Gaussian + Cauchy in the likelihood, never compared: T1.31's new outlier arm); ren03–ren08 relabelled "extra scatter per epoch" | (this commit) |
| 2026-12-07 | T1.30 (i): **`dr4-quiet-refit-v1` planned** (your words: "Yes, plan it"): the quiet stars' instrument refitted with the common windows dropped (unflagged stars, bright-v0's settings), then the giants' floor on it, the candidate successor of giants-v1; 2 genx jobs, worst 4.25 CPU-hours; test `test_study_124_quiet_refit_v1_drops_the_windows_and_floors` | (this commit) |
| 2026-12-07 | T1.30 (i): **where the pairs' heavy tails come from** (your words: "if we use a student-t likelihood for the pairs, do we actually get to use a Gaussian likelihood for the real data?"): `tail-sources` in study 124 (numbers `rtail`, rtl01, DR4 book § "The noise model in detail"): tails against the core, four steps (pooled, σ deciles, each star's width, outlier epochs dropped) against a Gaussian null; the pooled ν 4–7 is stars differing and 0.15–0.37 % outlier epochs; per epoch ν ≈ 10–25 remains. A Gaussian per star with the Cauchy component kept; T1.31's arm set to ν ≈ 15 | (this commit) |
| 2026-12-07 | T1.15 (c′): **the EM pilot read** (your words: the results "ought to be" in the DR4 book): study 115 `pilot-figures` (numbers `emp`, emp01), DR4 book § "The EM pilot": round 0 keeps half the stars (k̂ 0.71), agrees with the grid where kept, its law off the textbook on a stratified half-flagged sample; round 1, conditioned, flags 298 of 300 (k̂ 1.49) and `fit-1` fails with no star; the loop never run to the end on simulations | (this commit) |
| 2026-12-08 | T1.15 (c′): **the conditioned stage's flag fixed** (your words: "fix the flag, correct the book, refit round 1"): a population-conditioned NPE-IS round is flagged on k̂ of w N(y; m, s), the target the head was given, not on k̂ of w = Lπ/q, heavy-tailed by design when the population is narrow (`importance_terms.population_density`, `weight_diagnostics`; w's own k̂ and ESS kept as `k_hat_star`, `is_ess_star`; tests). em-dr4-v1's round 1 re-flagged from its stored draws (study 115 `reflag`): 196 ok, 103 flagged, k̂ median 0.57 (1.49 of w), ESS 81 (8); DR4 book § "The EM pilot" corrected (emp01 shows both). Round 1 refitted on the laptop (study 115 `refit`; round 0's file reproduces fit-0 within 0.003): 159 stars, a_g +0.66 ± 0.09, a_ρ +0.42 ± 0.05, every exponent toward the textbook. `dr4-noise-parts-quiet-v1` read: the common windows out changed nothing that matters (κ ≤ 0.03 ppt, Var u ≤ 0.02, the G 11–11.6 day-scale excess unchanged); rnp01–02 redrawn | (this commit) |
| 2026-12-08 | T1.15 (c′), T1.32, T1.30 (i): **three plans** (your words: "replan the EM pilot, and also write the testing ladder into a cluster campaign, and plan a full refit of the noise model, which includes giants for what they can constrain"): `em-dr4-v2` (study 115: v1's rounds 1–3 with the fixed flag, v1's head, round 0 and fit-0 reused, fits on genx; 12 jobs, worst 15 A100-h); study 131, the method ladder (`ladder-sim-v0`: study 66 v1's chain at law size with network-dr4-v1 under t1-dr4, rungs 1–2, 19 jobs, worst 82 A100-h; `ladder-em-v0`: rung 3, after; rung 4 refused until T1.31's switches exist; studies 66 and 115 take overrides, their existing runs unchanged); `dr4-noise-refit-v1` (study 124: giants' white part in all 25 bins with injections, quiet parts by G on quiet-refit-v1's drift, a colour split via `quiet-noise-parts --min-colour`; 92 genx tasks, worst 259 CPU-h; after quiet-refit-v1). Runbook §D-plan-1208 | (this commit) |
| 2026-12-08 | T1.30 (i), T1.28 R5: **the instrument without the common windows read, and a daily drift planned** (your words: "plot all the relevant results, drift, sky term, epsilon and noise floor as a function of G and color … in a separate section so we keep a history", then "run this drift bin"). `dr4-quiet-refit-v1` against v0's `unflagged` (same 237 347 stars): j₀ −2.2 to +1.1 %, ε ×0.85 median, η unchanged (correlation 0.955), drift unchanged outside the 2014 windows' bin, which moved +0.96 ppt: a +2.1 ppt transient after the window, hidden before. The daily common mode shows the first year (to mid-2015) moving 0.3–0.8 ppt rms from day to day (a 12-day sawtooth), against ~0.06 after; a 30-day drift leaves it at 1–30 d lags, the size of the slow term. Study 124 `quiet-refit-v1-figures` (qrv01–04, numbers `qrv`), DR4 book § "The instrument without the common windows"; `dr4-quiet-refit-v2` (1-day drift bins) planned, and `dr4-noise-refit-v1` now reads it. |
| 2026-12-08 | T1.15 (c′), T1.30 (i): **em-dr4-v2 and the daily drift read, in the DR4 book** (your words: "put all of this in the book, with plots showing some of the posteriors at various rounds, showing the predicted vs expected and also showing the scaling law vs textbook"). em-dr4-v2: the fixed flag keeps 65 % (round 0 49 %), ESS 65–81; each star's posterior the same every round (0.03–0.04 of a width); the law swings (b_Δν −1.4 / +1.0 / +2.3, scatters collapsing in round 2), and the same draws refitted on one star set still move it: the population fit's Monte Carlo noise on ~160 stars is about its stated error. No more EM rounds on the pilot; the ladder's rung 2 decides. dr4-quiet-refit-v2: the daily drift leaves 0.18 / 0.13 ppt in the first year (v1 0.56 / 0.28), j₀ within ±4 %; go for the noise refit. Study 115 `v2-figures` (emv01–03, numbers `emv`), study 124 `quiet-refit-v2-figures` (qrw01, numbers `qrw`). |
| 2026-12-08 | T1.32: **the ladder's rungs 1–2 read; its survey recalibrated on DR4, ladder-sim-v1 planned** (your words: "Recalibrate the amplitude law on DR4 and plan ladder-sim-v1"). ladder-sim-v0: the truth fit passes (exponent pulls +0.1, +0.1, −0.3, +0.5), but every posterior is prior-wide (1.3 dex at every G) because the survey's giants followed the Kepler amplitude relation, 5–6× quieter than DR4's at fixed νmax (S/N median 0.52 against 3.7). Study 131 `calibrate`: DR4's ŝ fitted forward, A₀ 5.0 ppt at 1 µHz (was 0.86), b −0.69, σ 0.09, LSP share 0.1 (`population_model.AMPLITUDES["dr4"]`, survey `--amplitude dr4`); figure lad01, numbers `mla`; rung 0 (the survey against DR4) added to the reading. |
| 2026-12-08 | T1.28 (f), R6 (1/2), the move (your call: "Do we have a central implementation for this selection function? We should", then "Yes, build it"): T1's selection defined once in `stars/selection.py` (NumPy only: `Domain`, `T1` the band, `T1_BOX` the old box, `DOMAINS`, `domain(name)`, `require_covered`); `amortized/domain.py` keeps `observables`, `select`, `in_domain`. Copies removed: `star_list.G_T1`, `plot_style`'s `T1_BOX`/`T1_BAND` dicts (its `t1_hot_edge`, `t1_inside`, `t1_outline` read `T1`), `dr4_book_checks.T1_G`, the G 8–13 typed in studies 124 and 130, `pilot-select`'s `min_rows`/`max_scale` defaults; callers that imported the box as `T1` name it `T1_BOX` (tasks `detected_weights`, `grid_refinement`, `head_probe`; studies 34, 36, 55, 71, 86; `test_t1_population`). Every caller updated (tasks, studies, tests). No result changes |
| 2026-12-08 | T1.28 (f), R6 (2/2), the rewrite (your call: "Yes, build it", the band as every task's default): `population-fit`, `population-predictive` and `pilot-select` take `--domain` through `stars.selection.domain`: `t1` (the band) by default, `none` for no cut, an empty name refused; the fit records it (`fit.json`'s `domain`), pilot-select in its provenance. Study 66 v1's selection follows its survey's T1 table (`SELECTION`: the December list's → `t1-box`, DR4's → `t1`), refused at plan time if the table does not cover the cut (`selection_for`, `require_covered`); its `select` cuts on (ℓ̂, τ̂) with the survey's thermometer, as DR4's chain; `fit-nosel` and the local G bins name `none`; study 66_full names `none`. **Changes results**: ladder-sim-v2 (planned, not submitted) now leaves the stars outside the band out at `select` instead of at the fit, so it must be planned again; runs that named no domain now cut on the band. Tests `test_domain` (2 new), `test_rehearsal_v1` (1 new), `test_method_ladder`, `test_exponent_fit_draws` |
| 2026-12-09 | T1.30–T1.31 (0): **the noise model v5 read and written up; v5 as a per-star likelihood built; T1.33 (saturation, deferred) added** (your words: "Drift + correlated early", "I want to see the variance on the held out set for all G bins", "start (0)"). v5 (v3's drift and a correlated term for the epochs before 2015-06) passes in substance (DR4 book, "The refit v5", rvf01–04, numbers `rvf`; "What the noise fits have taught us"). `star_inference.instrument_kernel`: v5's covariance as quasiseparable kernels with switches, a per-star scale λ ~ Inv-Gamma(ν/2, ν/2) over 8 nodes, the dense calibration; `GPSolver` takes structured inputs; task `noise-v5-calibrate`, study 124 `noise-v5-calibrate` (`dr4-noise-v5-calibrate-v0`, 10 genx tasks, planned) | (this commit) |
| 2026-12-09 | T1.31 (0) (ii), T1.34 (1): **the calibration read (no-go), the per-star refit built, the noise pipeline written down** (your words: "Yes, that order", "Yes, write both"). `dr4-noise-v5-calibrate-v0`: the scale prior too wide by ν/(ν − 2) (fixed in `instrument_kernel`), the typical star quieter than the pairs' variance, ~1 % of quiet stars not quiet. `star_inference.noise_star_fit`: a multivariate Student-t per star (mean integrated flat, ν and an outlier class fitted, sandwich errors, held-out PIT); task `noise-v5-star-fit`; study 124 `noise-v5-star` (`dr4-noise-v5-star-v0`, 20 genx tasks, planned). `design/noise_pipeline.md`; T1.34 added | (this commit) |
| 2026-12-09 | T1.32: **ladder-sim-v2 reassessed, the giants' floor check planned** (your words: "Let's reassess the ladder, what happened, did we find what went wrong", then "Plan the check"). On v2's fetched files: the stage's failures sit at low ν_max (unflagged with a ν_max pull beyond 3: 35 / 20 / 9 / 3 / 3 % for 0–0.5 / 0.5–1 / 1–3 / 3–10 / 10–100 µHz; flagged 58 % to 22 %; flags rise with S/N, 13 % below 1 to 51 % above 8), confidently wrong (half-width 0.13 dex against 0.28, k̂ normal) and ~4.5× too high, more so the redder at fixed ν_max; large-amplitude stars (39) and LSPs do not drive it. Suspect: the giants' floor planted by the survey, absent from the stage's quiet-star instrument. Study 131 `floor_sample` (`studies/ladder_floor_sample.py`, 364 stars) and `LADDER_STEP=floor` (`ladder-floor-v0`: v2's stage twice, with and without the planted floor; go/no-go in the docstring); `instrument-giants --from-instrument`. Planned offline, not submitted; runbook row. Test `test_method_ladder` |
| 2026-12-09 | T1.32: **where ladder-sim-v2's stage fails, in the DR4 book** (your words: "update the book with your findings, that it's the lower nu max that are the problem, this is a clue that the noise model is very important"): study 131 `v2-diagnosis` (lad07, numbers `lvd`): the wrong-but-unflagged stars sit below 1 µHz and are the redder, their planted white noise above what the stage applied; the book's § ladder v2 gains "Where it fails", "What it says about the noise model" (your reading: the loud low-ν_max stars come out right once the noise level is right; higher ν_max and lower S/N need a calibrated likelihood) and the floor check, submitted (jobs 7654081–90; runbook) |
| 2026-12-09 | T1.34 (1): **the per-star fit's v0 read (no-go: the stars differ in white noise), and v1 built** (your words: "Yes, build v1"). `noise_star_fit` gains each star's own white level (ln ω_k normal, spread τ_W, 8 Gauss–Hermite nodes; analytic τ gradient; each star's ω̄_k; the log-density PIT by Monte Carlo); `noise-v5-star-fit --white-spread --start-run`; study 124 `noise-v5-star-v1` (`dr4-noise-v5-star-v1`, 20 genx tasks, planned); v0's figures vsf01–04 (the book section came with 2b31d09) | (this commit) |
| 2026-12-10 | T1.32, T1.34 (1): **the two overnight runs' reads written before their results** (your words: "Build both"). Study 131 `floor-read` (`floor_verdict`: ladder-floor-v0's tests (i)–(iii), the refutation, the verdict; lad08, `lfc`), tried on a stand-in; the fetched base arm reproduces v2's stage. Study 124 `noise-v5-star-v1-figures` (`noise_v5_star_v1_verdict` with numeric bars set before the data; `omega_reads`: ω̄ against the G steps, M_G and the scan's concentration; vso01–04, `vso`). `ScanLaw.visit_angles`: each star's scan directions from the law alone | (this commit) |
| 2026-12-10 | T1.35, T1.34: **the pilot's scatter diagnosed and the next pilot planned** (your words: "let's plan forward", "Yes, write it up", "Yes, keep the bit", "Plan the run"): T1.35 written (the hot cut, v5 downstream with the audit's fix order (a)–(f), the grid arm); the noisier calibration stars are stars hotter than 6 200 K (vsh, vsg) plus the G ≈ 13 AF window-class step that DR4's `transit_acq_flags` bit 4 labels (vsr01–03); the calibration sample's cuts, HR diagram and coverage of the targets (ncs01–02, 22 % of targets covered); the expected ν_max from the spectra's log g (lgc01–03); v1 per-star white level and scan-angle reads (vso, vsp, `object_nuisance.scan_dependence`); the joint fit named (design noise_pipeline §6a); the reader keeps `af_window` per epoch (register A10) and `dr4-quiet-window-v1` planned to re-clean the quiet stars with it. DR4 book sections drb_v1_star … drb_g13, drb_logg_numax. |
| 2026-12-10 | T1.35 (2) (a), (b): **one drift and one white form for the stage** (your "Start (a) and (b)"): `InstrumentFit.with_drift` and `instrument-errors --drift` hand the stage's file the 1-day drift v5 was fitted around (0.17 ppt rms from bright-v0's 30-day drift); the white noise is the giants' own noise curve v(σ) by G and colour with the sky term (`short-lag-errors --instrument` measures ⟨j_q²⟩; the shift uses j₀ e^η, never the floor), v5's s and j and j_g not added; `dr4-instrument-giants-v2` planned. `dr4-quiet-window-v1` read: all 309 627 quiet stars carry the AF window class, bit 4's share by G as DR4's labels. |
| 2026-12-10 | T1.35 (2) (e), (g): **one noise model in the stage, and the instrument from cool stars** (your words: "Can we just use one noise model, and fit all its component", "Yes, rewrite it and start with (e)", "Yes, cool stars only", "Yes, build v2"): T1.35 (2) rewritten as one noise model (v5's form everywhere; giants-v2 dropped). (e) built: v5's correlated terms beside the signal in `MultibandSolver` (G only), its white part in `InstrumentModel.noise_variance` (`v5_white`), the per-star scale λ mixed over its nodes in `fit_arrays`, in all three paths (`StarData`, `batched_evidence` via `shared_noise`/`noise_solver`, `amortized.exact`), which agree with each other and a dense Gaussian to 1e-6 nats (`tests/test_one_noise_model.py`); `instrument_kernel.scale_nodes` now the bins' conditional means (mean 1; the midpoints gave 0.86–0.96 at the fitted ν 4–9). Granulation checked on the laptop and ruled out as the quiet stars' excess (~0.1 ppt at 15–20 min, under 6 %; runbook). (g) rewritten as the per-star GP fit on cool stars (takes in (1)); `noise_star_fit` v2 integrates the fainter AF window's offset flat (X = [1, g]); `noise-v5-star-fit --labels --max-teff --window-column`; study 124 `noise_v5_star_v2_run` (`dr4-noise-v5-star-v2`: 3 genx jobs, 30 tasks, worst 55 core-h) planned offline. |
| 2026-12-10 | T1.35 (1): **the AF window offset in the giants' likelihood, and their re-clean planned** (your words: "Add the window column to the giants' likelihood", "Yes, plan it"): `object_nuisance.window_offsets` (a flat-ish column per band, prior 10 ppt, on the fainter class bit 4: `fainter_window`), from `Epochs.window`, which `read_lightcurves` fills from `af_window` and `LightCurve`/`LightCurveSet` carry; `evidence_pipeline` adds it; `star-stage` refuses DR4 files without `af_window` (`pipeline.refuse_no_window`, `--allow-no-window`; register A10); `gather_stars` (the pilot's copy) now keeps the rows' extra columns (it dropped them, `af_window` included). `dr4-clean-window-v0` (study 83, `DR4_CAMPAIGN_STEP=clean-window`: the campaign's `clean-list` alone, 1 genx job, 43 tasks, worst 43 CPU-h) planned offline; `dr4_inputs.CLEAN["window-v0"]`, CURRENT once read. Model book B3 paragraph. |
| 2026-12-11 | T1.35: **the per-star fit v3 built, and the quiet sample's unflagged variables documented** (your words: "we need the periodogram fit on the calibrator set, and document this step in our preprocessing", "Yes, plan v3"): CCD batches 1 and 3 read; the CCD readings had taken giants as quiet stars (`ccd_sample_load` now keeps the groups apart; every ccs/csr/satx/rot number regenerated); 18 % of the CCD sample's quiet stars are unflagged variables (rot01–05; DR4 book `sec:drb_rotators`), and v2's noisier class is mostly them (v2 read: no-go); the saturation correction compared (csr03: a per-star amplitude with r > 3 dropped nearly matches the CCD flags). v3: `star_inference.periodic_stars` (a sinusoid's F under each star's own noise covariance, the threshold from model draws: the white periodogram flags 14–19 % of the model's own draws), `noise_star_fit` v3 (a per-star saturation column f(r), the flat columns generalised), `noise-v5-periods`, `noise-v5-star-fit --periods-run --saturation-column --max-ratio`; study 124 `noise_v5_star_v3_run` (`dr4-noise-v5-star-v3`: 4 genx jobs, 40 tasks, worst 60 core-h). Model book B3 "The calibrators". |
| 2026-12-11 | T1.35: **v3's bin 6 failure fixed, bins 6 and 9 to rerun** (`dr4-noise-v5-star-v3` submitted on 44de3b1; star-fit and star-fit-spread failed at G 12.5–12.85): 6 stars there (1 at G 13.25–13.5) have one fainter-window epoch that is also their one saturated epoch, so f ∝ g and XᵀS⁻¹X is singular; `noise_star_fit.Chunk` leaves out a column that adds nothing, and takes the drift's constant out of each star's kernel (exact); `noise-v5-star-fit` names its files by G bin; confirmed on the laptop with the window-v1 epochs (periods 277 of 8 000 periodic, the fit converged); `dr4-noise-v5-star-v3-r1` (bins 6, 9; 8 tasks) built. Auge et al. 2020 recorded in the Science goal as the closest prior work. |
| 2026-12-11 | T1.35 (4): **the likelihood along ν_max built** (your words: "Profile above 3 µHz"): study 132 (`numax-profile-v0`; `star_inference.numax_profile`, task `numax-profile`): on 14 of `kepler-tess-calibration-v1`'s stars (2 controls below 1 µHz, 12 at 3–20 µHz) the grid's cell likelihood on 120 ν_c from 0.05 to 40 µHz, averaged over u, against no oscillation, in five arms (giants-v1, v5, each with the LSP at φ̄, and a twin drawn under v5 at the catalogue's ν_max); go/no-go in the docstring; 1 GPU job, 2 tasks, worst 4 GPU-h, planned offline. 9 % of the cleaned giants carry a transit twice (one transit read twice; v5 refuses them): the profile keeps the smaller error, the cleaning's rule open. `dr4-noise-v5-star-v3-r1` submitted (jobs 7665037–7665041). |
| 2026-12-11 | T1.35: **one row per transit in the reader** (your words: "keep the one with the smaller error, since it means the CCD agreed"): DR4 gives some transits two rows (the same star, band and time, two transit ids; 20–38 % of giants at G 8–12, mostly before 2015-06-03; values within their errors), which v5 refused and the old noise counted twice; `cleaning.same_time` (reason 6) in `hdf5_files.read_lightcurves` for both layouts, so no clean file is rerun; `numax_profile`'s own copy removed; model book B1, docs/data_format.md. `numax-profile-v0` submitted (job 7665264, on fc61081). |
| 2026-12-11 | T1.35 (2) (g): **the per-star fit v3 read** (`dr4-noise-v5-star-v3`, bins 6 and 9 from `-r1`; your words: "make a section in the book, detailing these improvements and what was responsible for them, compare with the previous version, and I want to see G vs lag, the held out variance"): DR4 book § sec:drb_v3_star (vtr01–02, table, numbers `vtr`; study 124 `noise-v5-star-v3-figures`, `noise_v3_attribution`). Better than v2 held out in every bin and right from 3 d on at every G; a no-go as written on (0)'s CCD check (2 of 19), the PIT (6 of 10 bins) and w (7 of 10); G 10.8–12 at 0.3–3 d still 1.06–1.21. Attribution at v2's θ: the periodic stars nothing there, the r > 3 cut half, the saturation column the rest and more (v2's terms had carried it); the refit brings back part of the day-scale excess: a covariance over a day the per-epoch f(r) cannot hold. |
| 2026-12-11 | T1.35 (2) (c), (e′): **v3 adopted as the one noise model in the stage** (your words: "Adopt v3, plan v4"): `star_inference.noise_table` (θ by G bin from the per-star fit's runs, the drift checked), `star-stage --noise-table --noise-drift`, `numax-profile` on the table; the saturation column and the r > 3 cut in `evidence_pipeline.star_data` (`object_nuisance`); `dr4_inputs.NOISE["star-v3"]` CURRENT; model book B3. v4 (`dr4-noise-v5-star-v4`, 6f8b4d0) submitted, jobs 7665977–81. |
| 2026-12-11 | T1.35 (2) (f): **the stream and the ladder plant the one noise model** (your words: "Yes, start (f)"): `instrument_kernel.draw_noise`, `ChallengeConfig.noise_table` and preset `calibrated_v5`, `rehearsal-survey --noise-table`, `train-posterior --noise-table`, `star-stage --noise-drift none`; model book B9. |
| 2026-12-11 | T1.35: **v4 and the νmax profile read; v5 of the per-star fit built** (your words: "Yes add a colour arm, and add two sections describing these results in details"): v4 a no-go (K_sat's memory at a bound, var z at 0.3–3 d unchanged), v3 stays; the weeks term measured from the pairs (wkt01) and by colour (wkt02: κ_W +13–45 % red over blue at G 11.25–13, flat above 13); study 132's read (nmp01–02: above 3 µHz the likelihood is flat below the truth, twins too); DR4 book sections; `noise_star_fit` v5 (visit, day, ψ, colour arms; ψ split held out), `noise-v5-star-fit --arms --scan-law --start-arm`, study 124 `noise-v5-star-v5` planned offline (2 genx jobs, 60 tasks). |
| 2026-12-11 | T1.35 (4): **the ν_max profile v1 planned** (your words: "Yes, plan it"): `numax-profile-v1` (study 132, `STUDY132_RUN=v1`), v0's 14 stars on v3's θ and on v5's colour arm, arms v5, v5 + LSP, twin; 2 GPU jobs, worst 4 GPU-h; to submit after v5's read. `NoiseTable` reads one arm (`DIR:ARM`), folds the colour slope into κ_W per star (`for_star(G, colour)`; stage, stream, challenge pass BP − RP) and refuses θ with terms the stage lacks; the profile task takes `--arms`. The v5 fit's submission recorded in the runbook. |
| 2026-12-11 | T1.35: **v5 per-star fit read** (no-go; v3 stays; colour slope γ 1.3–1.9 below G 13, ~1 above: the instrument; ψ split at G ≥ 12.85; no arm takes the 0.3–3 d excess); **a colour term shared across stars** found on the laptop (0.44 ppt/mag, ~2 d memory, one curve for every G, mostly field 0; runbook); **ν_max profile v1 failed** at the drift check (no `run.json` on ceph) and fixed: the study checks each table's drift at plan time and passes `--table-drift`; fit files now carry `instrument`. |
| 2026-12-12 | T1.35: **a colour term shared across stars, built as study 133** (your words: "Yes, build it"): `star_inference/shared_colour.py` (per day and field, the quiet stars' residuals regressed on colour; colour-free mean per G range; κ per colour class with a jackknife), tasks `shared-colour-table` and `shared-colour-giants`, `noise-v5-star-fit --shared-colour`; `shared-colour-v0` planned offline (4 genx jobs, 22 tasks, worst 21 CPU-h). Laptop: halves agree 0.90/0.97, G ranges 0.83–0.92, memory ~1.5 d; giants κ 0.83 ± 0.07 at BP − RP 1.4–1.8; the fields are 1 and 2 (runbook corrected). νmax profile v1 resubmitted on bc5e24a. |
| 2026-12-12 | T1.35 (4): **the grid's cells now carry v5's correlated noise; ν_max profile v1 void, rerun as v1-r1 with v5's terms ablated** (your words: "Fix it here", "Instead of old, let's have the ablation with the v5 model, where we test the effect of removing each term"): `grid_evaluator._cell` called `_loglike` without `shared`, so every adaptive-grid cell under v5 lacked its correlated terms while L₀ had them (v1: κ_W doubled, cells moved < 0.06 nat, L₀ up to 18); `CellEvaluator` now passes the star's `shared_noise` (test against `StarData.loglike`, fails on the old code). `numax-profile` arms `v5_white` and `v5_no_<term>`; study 132 `numax-profile-v1-r1`: 2 GPU jobs, 21 tasks, worst 59.5 GPU-h. |

## Parking lot
Ideas not yet scheduled:
- Host the large caches (`seismo_mc.pkl`, `hier_grids.pkl`) on Zenodo at publication.
- Add a license before going public.
- Joint (νmax, Δν) grid for single stars; ℓ = 1, 2 modes in the toy giants.
- BP/RP amplitude-ratio consistency as a systematics discriminant.
- The on-mode criterion (estimate within half a linewidth of a true mode) is written twice, in
  scripts 04 and 06; move it to `validation/recovery_metrics.py` with one signature (M5 or M7).
- A prior-fitted network (a set transformer) from the catalogue straight to Λ, skipping the per-star integral (raised
  2026-11-22; lab notebook, Open questions, "A prior-fitted network straight to the population"): validated against
  the grid and NUTS (T1.12, T1.8) on catalogues of 10³–10⁴ stars, hence the grid first.
- Composition of scores (after M10.4e): more general than `score_models`' `JointScoreModel` — sums of energies or
  scores, each term with its own noise conditioning, likelihood terms under A21's approximations, guidance.

## How we work

**Per task**
1. Take the first unchecked task of the current milestone. If it is bigger than about a day,
   split it here first.
2. Implement it, with tests for any new object or function.
3. Run `pytest -q -m "not slow"`. Also run `pytest -q -m slow` when the change touches anything
   the study scripts use.
4. In PLAN.md: tick the task, add a Done-log line, update **Status**, and record any decision in
   the Decisions log.
5. Commit **code and PLAN.md together**, with a message starting with the task ID
   (`M1.2: add LightCurve dataclass`). Push.

**Commits**
- Commit directly to `main`. Keep commits small; every commit passes the fast tests.
- Commits that are not part of a task use a short prefix: `fix:`, `docs:`, `chore:`.
- Never commit caches (`data/*.pkl`) or LaTeX build files; `.gitignore` covers them.

**Design documents** ([design/](design/README.md))
- Each milestone has a living design document, opened before its first task: problems, decisions
  (proposed → accepted), open questions, forward constraints, log.
- PLAN.md keeps the task list and a one-line summary of each accepted decision. The reasoning lives
  in the design document.
- When a task changes a decision or answers an open question, update the design document in the
  same commit.

**At a milestone boundary**
- Tag it (`m1`, `m2`, …) and push the tag.
- Close the milestone's design document (status *done*), open the next one, and split the next
  milestone into tasks with *done when* criteria. Log any roadmap change in the Decisions log.

**Golden numbers**
- `tests/golden_numbers.json` freezes the numbers quoted by steps 01–03. If a change is *meant*
  to alter them, regenerate with `python tests/update_golden.py` in the same commit, and say why
  in the commit message.
