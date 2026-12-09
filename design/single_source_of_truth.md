# One source of truth per concept (PLAN T1.28)

Status: **accepted** 2026-12-05 (Alexandre: "Go, R1 first"). Decisions 1–5 are **accepted** (2 and 3: "Accept
decisions 2 and 3", 2026-12-05; 5: "accept decision 5", 2026-12-07).

## Why

The coherence audit of 2026-12-04 (PLAN Done log, `0e0df26`) read the hand-offs between the pipeline's stages:
DR4 → clean light curves → instrument → per-star stage → law, and the training stream against the likelihood. Most
problems had one of three shapes:

- **A copy that drifted.** The noise σ² + j² was written by hand in nine places. The network's tokens dropped the error
  scale and the noise curve that the likelihood applies.
- **A default that disagreed.** `--prior` defaulted to `t1-v1` beside the networks' `t1-dr4`. Six tasks defaulted to no
  held-out sky. The fits' amplitude prior was not the one the prior module defines.
- **Two files combined unchecked.** The network-guided pilot was scored against a grid fitted with another instrument.
  The law read thermometer v4 while the first look read v5.

The prior was centralised before (`stars/seismic_prior.py`, model book B7.3). That pattern is applied here to the rest:

1. **One module defines the concept**, with named versions where it has versions.
2. **Every reader takes it from there**: no copies, no private defaults.
3. **Every output file records the version it used**, and readers that combine two files check that they match (as
   `attrs["prior"]` and `merge` now do).

## The concepts

| | Concept | Home | Copies today | Closes |
|---|---|---|---|---|
| R1 | The held-out sky: its regions, the folds, and the policy (left out unless unveiled) | `validation/held_out_sky.py` (new; it needs the simulator's lune geometry and the instrument's sky pixels, so it sits after both) | the regions in `tasks/rehearsal.py`; six tasks default to no hold-out; `instrument-fit` has no option | the defaults; audit B5 closed as intended (decision 4) |
| R2 | Which inputs are current: thermometer, instrument, clean list, network, prior | `studies/dr4_inputs.py` (new): `CURRENT` plus frozen named sets for runs already made, each input a run name plus a path | ~25 constants over studies 83, 84, 102, 106, 112, 115, 123–127 | A1, A2 |
| R3 | The noise model: a row's variance, the outlier shape | `star_inference/instrument_model.py` (`InstrumentModel.noise_variance`, `likelihood_instrument` and the outlier constants; it already held the formula, and nothing before `star_inference` needs the likelihood's noise: the simulator draws its own on purpose) | the tokens and pilot-select's S/N computed σ² + j² themselves, without the error scale or noise curve; the likelihood's outlier component rebuilt from literals in 9 places (`star_stage`, `amortized.exact`, 5 tasks, 3 studies); `instrument_fit` its own copy of o² | B1, B2 |
| R4 | The prior (finished) | `stars/seismic_prior.py` | the fits' amplitude prior (`GridPriors`); `X_RANGE` in 5 tasks; `LSPPrior()` defaults in `lsp_marginal`, `production_arms`, `gold_reference`, `likelihood_profile` | B4, B7 |
| R5 | The bad-time windows | `observations/common_dimming.py` (cleaned files record the windows' version) | the quiet stars cleaned with older windows, unchecked; `study_support` re-exports what it no longer has | B3, C5 |
| R6 | T1's selection: the band, the old box, G 8–13, n_G ≥ 30, ŝ_G ≤ 0.1 | `stars/selection.py` (new, NumPy only, so every layer and every study can import it): `Domain`, `T1` (`"t1"`, the band), `T1_BOX` (`"t1-box"`), `domain(name)`, `require_covered` | the cut in `amortized/domain.py` (JAX, so copies grew): `star_list.G_T1`, `plot_style`'s `T1_BOX`/`T1_BAND`, `dr4_book_checks.T1_G`, G 8–13 typed in studies 124 and 130, `pilot-select`'s own `min_rows`/`max_scale`; callers importing the box as `T1`; the fits defaulting to no cut (`domain: ""`), study 66 v1's fit in the box and its pilot-select without the thermometer (the simulation audit, 2026-12-08) | the audit's selection mismatch |

**Recording inputs.** Stage files record the instrument, the thermometer and the clean list beside the prior
(`attrs`). One helper refuses to score or join two files whose recorded inputs differ, naming the difference.

## Order and rules

The project's rules (CLAUDE.md) apply:

- Each concept is first **moved**, with every caller updated in the same commit and no shims or aliases; results do not
  change. It is **rewritten** in a separate commit.
- The regression tests stay green throughout.
- A step that changes results says so in its commit and in this note.

1. **R1.**
   - Move the held-out sky into `validation/held_out_sky.py` (callers in tasks, studies and tests).
   - Then the policy: the tasks that measure or fit DR4 stars leave the held-out sky out by default (`HELD_OUT`).
     Taking it in is explicit, for the unveil. Dry runs with a truth keep the truth's own `held_out`. The instrument
     fit takes the whole sky (decision 4).
2. **R2**, with the input records and the helper. It stops wrong comparisons before any result changes.
3. **R3.** First the move (one formula, every reader through it; no result changes), then the outlier shape (results
   change).
   - The move (2026-12-05): `likelihood_instrument` and `OUTLIER_SCALE`, `OUTLIER_FLOOR`, `OUTLIER_DOF` in
     `instrument_model`; every per-star likelihood built from them; `instrument_fit` uses the shared o² with its own
     values (10 σ, no floor, a Gaussian) until decision 1. The tokens and pilot-select's S/N take
     `noise_variance`: the same numbers for every instrument used so far (scale 1, no noise curve), the instrument's
     whole noise once one has a scale or a curve.
   - Kept apart on purpose: the network's input mixture (`amortized.input_mixture`, a Gaussian, floor 0.1), frozen
     with the trained networks; the simulator's outliers (`simulation`), the truth the likelihood is tested against.
   - Left for R2: the stage stores the scalar jitter, 0 under a noise curve, and the star sheets (studies 112, 118,
     126) rebuild the noise from it. They should rebuild the star's instrument from the recorded instrument file.
   - The rewrite (2026-12-05, decision 1 accepted): the fits that measure ε use the likelihood's outlier component
     (`instrument_model.log_outlier`, the numpy twin of `star_likelihood._log_outlier`, tested equal): the quiet-star
     fit (`fit_instrument`, default ν = 1, k = 10, o_min = 0.1; before, a Gaussian of 10 σ without a floor) and the
     giants' pair fit (`short_lag_jitter`, which already had the Cauchy). A pair fit's ε is a pair's; its per-epoch
     rate is `epoch_outlier_rate`, 1 − (1 − ε_pair)^½. Results change at the next `instrument-fit` (R5's run).
   - **The local checks (2026-12-05)** on the instrument fit's own input (`dr4-campaign-v0/quiet/epochs.npz`, 309 638
     quiet stars, cleaned before the common windows were dropped, audit B3) and the two pilots' 1 184 giants (none
     in the held-out sky):
     - *The shape* (41 113 quiet stars fitted both ways): under the Cauchy, ε falls from 2–14 % to 0.7–2 % and j₀
       rises by 25–40 % in most bins (the G 10.8–11.6 bin, the gate feature's, the other way: 2.1–3.6 ppt under the
       Gaussian, 1.2–1.5 under the Cauchy); the sky map's spread falls from 0.36 to 0.12 and the two maps correlate
       at 0.32; the drift does not move (correlation 0.997). The quiet stars' residuals have a shoulder of a few to
       tens of σ that neither component describes: the Gaussian of 10 σ takes it as outliers, the Cauchy of 0.1 (100 σ
       for a bright star) leaves it to the core. That check had the star-excess model off.
     - *The full refit* (study 128, the DR4 book's section on the likelihood's outliers; all 309 638 stars, the in-use
       configuration with the star-excess model, under the Cauchy): ε 0.10–0.93 % against 0.56–5.1 % in use; j₀ up by
       a factor 1.01–1.10 only; the sky map unchanged (correlation 0.97 with the map in use, η's rms 0.10 in both). The
       shoulder goes into the stars' own excess (33–74 % of the stars carry some, by bin, against 29–73 % in use),
       not into j₀ or η. Four passes leave that share still rising, in both fits.
     - *The drift by colour* (Cauchy, 30-day bins, separate fits): BP − RP < 0.85, 0.85–1.3, 1.3–1.6 and > 1.6 give
       drifts of rms 0.09, 0.06, 0.09 and 0.15 ppt whose differences are 0.08–0.20 ppt rms against errors of about
       0.01 ppt per bin (χ²/n 30–95); the reddest group's drift correlates at −0.37 with the bluest's. **The drift is
       chromatic**: the quiet stars' all-colour curve does not apply to red giants.
     - *ε*: the giants' per-epoch ε from their pairs is 0.2–0.9 % (3 × 3 bins of G and colour), the red quiet stars'
       (1.3–1.6, > 1.6) 0.7–2.4 % under the same Cauchy. A pair's difference cancels an outlier common to both of a
       transit's fields, so the pairs' ε is a lower bound.
     - *The sky pattern*: each giant's white noise from its pairs, against its cell's median, regressed on the base
       instrument's η at its pixel (`dr4-bright-grid-v0`): slope −0.09 ± 0.15 (1 if the giants' noise followed e^η);
       η's spread at the giants is 0.10, so the lever is small.
   - Open (Alexandre, 2026-12-05: "we have not settled yet the proper way to fit the noise model"): the shoulder,
     the chromatic drift (the giants need a drift at their colours), the sky pattern's form for the giants, and
     whether ε comes from the giants' own epochs. **Moved to PLAN T1.30** (2026-12-07), the noise fitted and checked
     on the giants' pairs (`dr4-noise-scale-v0`, then giants-v2, `giants_noise_v2.md`); R3 is done.
4. **R4.** First the copies removed (no result changes), then the amplitude prior (results change).
   - The move (2026-12-05): the prior's numbers are typed once, in `stars/seismic_prior.py`. The readers' defaults are
     `T1_V1`'s fields: `TemplatePrior`'s ranges, `LSPPrior`'s, `GridPriors.q_range`, the population model's LSP ranges
     and `lsp_injection`'s bounds. `grid_refinement.X_RANGE` is gone: its readers (`production_arms`,
     `gold_reference`, `likelihood_profile`, `injection_coverage`, studies 44, 45, 88, 103) take `T1_V1.core_x`, ν_c's
     core in x (new). Every value is unchanged (`test_seismic_prior` pins t1-v1's numbers). The fast suite (1905) and
     the slow ones pass; of the two slow failures in the full run, one was R3's (5913a54) and one passes alone (study
     66's chain read another test's root).
   - The rewrite, decision 2 (2026-12-05): the grid's amplitude prior is flat in ln A over the version's amplitude
     core (10⁻⁵–0.3 in t1-v1 and t1-dr4; `GridPriors.amplitude_range`, `GridPriors.from_seismic`), integrated by a
     Laplace step truncated at the core's edges (`class_evidence.laplace_in_box`: within 0.01 nat of quadrature peaked
     inside, at an edge and flat). Newton starts at 1 % as before (`AMPLITUDE_START`, not a prior). NPE-IS uses the
     grid's likelihood, so it changes with it; the injections of `sbc-coverage` draw A from the same flat prior.
     **Results change** at the next grid or NPE-IS run: a cell gains, against the old log-normal, about
     ½ ((ln Â − ln 0.01) / ln 10)² nats less a constant, so cells whose Â is far from 1 % (faint stars fitted at small
     amplitudes) gain most. Golden numbers (studies 01–06) do not use the grid and are unchanged.
   - The rewrite, decision 3 (2026-12-06): `seismic_prior(name)` has no default and an empty name raises ("every run
     names its prior"). Every task that builds the prior takes `--prior` and builds from the version (`from_seismic`):
     `star-stage`, `train-posterior`, `training-set`, `grid-refine`, `production-is`, `gold-reference`,
     `likelihood-profile`, `injection-coverage`, `sbc-coverage`, `evaluator-benchmark`, `lsp-injection`,
     `exact-chains`, `probe-head`, `posterior-check`, `detected-weights`, `checkpoint-weights`, `drift-information`
     (template); `star-checks` takes the stage file's recorded prior (or `--prior`, checked against it). The grid
     studies' shared selections (`select_star`, `selection_pool`, `selection_index`, `select_stratified`) and the
     one-mode helpers take the version. The studies name what each run used: t1-v1 for every run that named none
     (28–104 and the m10 sets; study 83's bright run, npe-pilot-v0 and the campaign's stars; 115's em-rehearsal), the
     version recorded for the rest (83's v1 NPE pilot and grid pilot, 119, 126, 127: t1-dr4). Study 115's em-dr4-v0
     names t1-dr4 against a t1-v1 head, so `load_head` refuses it: superseded by em-dr4-v1 (the other session).
     No result changes. The classes' defaults (`TemplatePrior()`, `LSPPrior()`, `GridPriors()`) stay `T1_V1`'s
     fields, for the library and its tests; `star_stage.X_RANGE`, `U_RANGE` (t1-v1's stage support) remain for the
     tests and the grid studies' u range, the same in both versions.
5. **R5.** Its last step is a cluster run: re-clean the quiet stars and refit the instrument. It is planned for
   Alexandre to submit.
   - The recording (2026-12-06; no result changes): the windows in named versions in `observations.common_dimming`
     (`COMMON_WINDOWS`: `dr4-w0`, the first, dropped from 2026-12-03 10:07 to 11:56; `dr4-w1`, three dimming windows
     widened, `CURRENT_WINDOWS`), `kept` for a clean-up that dropped none. Each clean file records the version its
     clean-up dropped (`common_windows`, header and summary); a file from before is read from its times
     (`windows_from_times`: an epoch inside `dr4-w0`'s windows means kept, inside `dr4-w1`'s only means `dr4-w0`, inside
     neither `dr4-w1`; `unknown` when, kept, the windows would expect fewer than 20 of its epochs, as for one star).
     `quiet-epochs` refuses clean files of two versions and records theirs in `epochs.npz`; `instrument-fit` records it
     in the instrument file (`InstrumentFit.common_windows`; `unrecorded` for files from before) and its summary, and
     the instruments derived from one (`instrument-giants`, the noise curves, the error model) keep it. A stage file
     records its light curves' version and its instrument's (`common_windows`, `instrument_windows`; `not-dr4` for
     simulated epochs); `star-merge` refuses shards that differ, and `dr4_inputs.check_same` compares both. The
     studies' copy is gone (`study_support` re-exported what `common_dimming` no longer had: study 108's figures read
     `support.DR4_COMMON_DIMMING_WINDOWS`, which no longer existed); studies 108 and 110 read `common_dimming`.
   - What the files hold today, read from their times on the laptop: the quiet stars' input (`dr4-campaign-v0/quiet`,
     27.2 M epochs) kept the windows, and so did `bright-v0` and `giants-v1` fitted on it; `dr4-bright-grid-v0`'s pilot
     kept them; the pilots of `dr4-npe-pilot-v0` (the current `CLEAN`) and `dr4-grid-pilot-v0` dropped `dr4-w1`;
     `dr4-bright-grid-v1`'s clean list dropped `dr4-w0` (register C7; its pilot is not on the laptop). So every stage on the current inputs reads light curves of
     `dr4-w1` with an instrument fitted on epochs that kept the windows.
   - The run (planned 2026-12-06, study 128's `run()`, `dr4-quiet-refit-v0`): the quiet stars' 256 raw batches
     cleaned with `dr4-w1`, `quiet-epochs`, and `instrument-fit` in `bright-v0`'s configuration under the likelihood's
     Cauchy; 3 jobs, 45 genx tasks of 1 CPU, 48 CPU-hours at worst. Whether to submit it, now or once giants-v2 is
     decided, is Alexandre's (`giants_noise_v2.md`: the quiet stars may leave the giants' noise model; the refit then
     serves `bright-v0`'s successor and the book).
   - Decision 5 (**accepted** 2026-12-07): once an instrument of the stars' windows exists, the stage refuses an
     instrument whose recorded windows differ from its light curves' (unless the run names the difference). Until
     then it records them. The refit is planned in another session; R5 closes when its instrument is in.

6. **R6** (added 2026-12-08, Alexandre: "Do we have a central implementation for this selection function? We should";
   then "Yes, build it", to one module with the band as every task's default).
   - The move (no result changes): `stars/selection.py` holds the cut; `amortized/domain.py` keeps what applies it
     to simulated stars (`observables`, `select`, `in_domain`, which reads `Domain.in_g`); every copy above removed and
     every caller imports `T1` or `T1_BOX` by its own name.
   - The rewrite (results change): the fits' domain names a version, default `"t1"`; no cut is `"none"`; an empty
     name raises (as R4's decision 3 for the prior). A simulated survey whose luminosity table does not cover the
     cut's ℓ range is refused (`require_covered`).
   - Done 2026-12-08: the move (`1a4223a`), then the rewrite: `population-fit`, `population-predictive` and
     `pilot-select` resolve `--domain` through `domain(name)`; study 66 v1's selection follows its T1 table and its
     `select` cuts with the thermometer, as DR4's chain. The training tasks (`training`, `posterior-training`: `""`
     meaning every star) are left as they are: their domain is the network's training range, not the law's cut.

**Split** (agreed with the other session, 2026-12-05):
- The other session does R2 for its studies (83, 84, 106, 115, 124, 125), after R1 lands.
- This session does R1, R3, R4, R5 and study 127.
- R1 is done (`e8317c3` the move, `11654c0` the policy; `tasks/short_lag.py` and study 124 after the other
  session's `5be484c`).
- R2 is done (the other session): the move (`a7b86a6`, `studies/dr4_inputs.py`, every run variant planning as
  before) and the rewrite (`333c230`: the runs not yet made on `CURRENT`'s thermometer v5, the comparisons through
  `check_same`, the sheets' noise from the recorded instrument).
- R3 and R4 are done; R3's fit of the noise moved to T1.30. R5 waits on the refit.

## Decisions

All five are accepted.

1. **The outlier shape** (**accepted** 2026-12-05, Alexandre: "align the meaning of epsilon and centralize as much as
   possible the concepts"): the fits that measure ε use the likelihood's Cauchy (floor 0.1), ε refitted under it at
   R5's run. The shape itself is not settled (R3's checks).
2. **The amplitude prior** (**accepted** 2026-12-05, Alexandre: "Accept decisions 2 and 3"): the fits use `t1-dr4`'s flat-in-log A, as the model book's B6.1 and B7.3 already say. Every
   star's integral changes a little, faint stars most.
3. **The prior in tasks** (**accepted** 2026-12-05, same words): no default; every run names its prior. Old studies name `t1-v1`.
4. **The base instrument and the held-out sky** (**accepted** 2026-12-05, Alexandre, against the proposal to leave it
   out): `instrument-fit` takes the whole sky (`TAKE_ALL`, its default; the option stays for a check). The fit
   calibrates the instrument (ε, the drift, the jitter map), not the stars, so nothing about the law leaks; the held-out
   pixels need their own calibration for the unveil; and the jitter map still carries some physics, which the whole
   sky helps to separate from the instrument. Audit B5 is therefore intended, not a fault. The giants' white-noise floor (study 124, `dr4-instrument-giants-v1`)
   keeps the held-out sky out (Alexandre, 2026-12-05: "keep it as is"): it is measured on the target giants themselves.
5. **The windows checked at the stage** (**accepted** 2026-12-07, Alexandre: "accept decision 5"): once an instrument
   fitted on light curves cleaned with the stars' windows exists (R5's refit), the stage refuses an instrument whose
   recorded windows (`instrument_windows`) differ from its light curves' (`common_windows`), unless the run names the
   difference. Until then the stage records both and `star-merge` refuses shards that differ.
