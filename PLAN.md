# PLAN

Living roadmap for turning the asteroseismology study into a modular package, ready for Gaia DR4
and for a blind light-curve challenge with a colleague. **This file is the source of truth for
what we are doing and why.** See [How we work](#how-we-work) for the update and commit rules.

## Status

- **Current milestone:** M2, reorganize into subpackages
- **Next task:** M2.0 (accept the decisions in `design/M2_reorganization.md`)
- **Last updated:** 2026-11-07

## Goals

1. **Modular by mathematical role.** Each subpackage is one topic: sampling, physics, star models,
   spectral analysis, likelihoods, inference and validation, all named in whole words (see Naming rules). Each module's docstring states what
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
  source.py                 Source: position, photometry, astrometry of one star
  lightcurve.py             LightCurve (one star, all bands)
  lightcurve_set.py         LightCurveSet (ragged storage), Batch (padded, masked)
  io/
    schema.py               HDF5 schema v1 (sources, epochs, truth, estimates)
    hdf5.py                 read / write shards, build the VDS master file
    validation.py           file checks (+ CLI `gaia-seismo validate FILE`)
  sampling/
    epochs.py               Epochs, Sampler protocol
    nominal_scanning_law.py analytic Gaia scanning law, FoV transits
    commanded_scanning_law.py   ESA commanded law (via gaiaunlimited)
    data_gaps.py            DR3 gap list, random transit loss
    sky_coordinates.py      ecliptic/galactic conversions, reference sky positions
  physics/
    scaling_relations.py    νmax, Δν, granulation frequency, mass and radius
  photometry/
    photometric_systems.py  bands, zero points (Vega, AB) per data release
    unit_conversions.py     Gaia flux ↔ Vega/AB mag ↔ Jy ↔ relative flux, with errors
    noise_model.py          per-transit σ(G)
  stars/
    star_model.py           StarModel protocol, SHOMode (backend-neutral kernel parameters)
    oscillators.py          stochastically driven damped oscillators (SHO terms), MultiModeStar
    solar_like.py           SolarLikeStar: modes spaced by Δν(νmax) + granulation
    populations.py          OscillatorPopulation, toy luminous-giant draws
  simulation/
    light_curves.py         StarModel + Epochs + noise → LightCurve, Truth
    systematics.py          FoV offsets, scan-angle terms
    outliers.py             outlier injection
  spectral/
    window_function.py
    periodograms.py
    bandpowers.py           bandpower templates, Fisher matrix
  likelihoods/
    likelihood_grid.py      LikelihoodGrid
    sinusoid.py             sinusoid least squares (generalised Lomb–Scargle)
    gaussian_process.py     SHO and solar-like GP likelihoods, Δν scan, 2D grid
    linear_marginalization.py   marginalising linear nuisance terms (Woodbury)
  inference/
    posterior.py            Posterior protocol (grid, samples, SBI all implement it)
    priors.py               νmax priors (log-normal, log-uniform, from L and Teff), samplable
    single_star.py          LightCurveSet → estimates table
  population_inference/
    hierarchical_model.py   Hyperparameters, scaling-relation population model
    likelihood_compression.py   Gaussian-mixture compression of per-star grids
    expectation_maximization.py EM, PX-EM, SQUAREM, online EM
    gradient_optimization.py    L-BFGS on the marginal likelihood
  validation/
    recovery_metrics.py     success / on-mode criteria
    monte_carlo.py          parallel recovery experiments
    blind_challenge.py      score estimates against a truth file
  plotting.py, paths.py
studies/                    the six steps, renamed (see M2.8)
tests/                      unit tests + golden-number regression
docs/                       MkDocs site
notes/reference/            LaTeX math reference;   notes/studies/   the three existing notes
```

Where existing code goes (moved, not rewritten):

| now | goes to |
|---|---|
| `gaia_nsl.py` | `sampling/nominal_scanning_law.py`, `commanded_scanning_law.py`, `data_gaps.py`, `sky_coordinates.py` |
| `population.py` | `stars/oscillators.py`, `stars/populations.py` |
| `spectral.py` | `spectral/` |
| `seismo.py` | `physics/scaling_relations.py`, `photometry/noise_model.py`, `stars/solar_like.py`, `likelihoods/{sinusoid,gaussian_process}.py`, `inference/priors.py`, `simulation/systematics.py` |
| `seismo_mc.py` | `validation/monte_carlo.py`, `validation/recovery_metrics.py` |
| `hier.py` | `population_inference/` |
| `common.py` | `paths.py`, `plotting.py`, `sampling/sky_coordinates.py`, `sampling/epochs.py` |

Renames (done in the M2 task that moves the code; old names kept as aliases until M2.7):

| now | becomes |
|---|---|
| `Psi` | `Hyperparameters` |
| `SeismicStar`, `seismic_kernel` | `SolarLikeStar`, `solar_like_kernel` |
| `population.Star` | `MultiModeStar` |
| `ls_grid`, `gp_grid`, `gp_grid2d` | `sinusoid_loglike_grid`, `gp_loglike_grid`, `gp_loglike_grid_2d` |
| `dnu_of_numax`, `gran_of_numax` | `large_separation`, `granulation_frequency` |
| `estep`, `mstep` | `e_step`, `m_step` |
| `common.Sampler` | `GaiaDR4Sampler` |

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

### M2 Reorganize into subpackages
Design document: [design/M2_reorganization.md](design/M2_reorganization.md).

**Every M2 task** moves one topic into its subpackage. *Done when*, in addition to the task's own criterion:
- the moved modules have D9 docstrings (equations, Symbols, Reference) and are listed in `tests/test_docstrings.py`;
- `ruff check` is clean on the moved code;
- the old flat module re-exports the moved names, so nothing outside breaks until M2.7;
- the renames for that topic are applied (old names kept as aliases until M2.7);
- the golden test and the Monte Carlo regression test pass.

- [ ] M2.0 Accept the M2 design decisions. Add a slow test that regenerates Monte Carlo stars and compares them with `data/seismo_mc.pkl` (skipped when the cache is absent). *Done when:* the decisions are accepted and the test passes.
- [ ] M2.1 `sampling/`: split `gaia_nsl.py` into `nominal_scanning_law.py`, `commanded_scanning_law.py`, `data_gaps.py`, `sky_coordinates.py` (reusing the helpers now in `source.py`); `common.Sampler` → `sampling/gaia_dr4.py: GaiaDR4Sampler`. *Done when:* the sampler tests pass against the new module.
- [ ] M2.2 `physics/scaling_relations.py` (`dnu_of_numax` → `large_separation`, `gran_of_numax` → `granulation_frequency`, the solar reference values from `hier.py`) and `photometry/noise_model.py` (`sigma_G`). *Done when:* the solar values reproduce νmax,☉ and Δν,☉ in a unit test.
- [ ] M2.3 `stars/`: `oscillators.py` (`Star` → `MultiModeStar`), `solar_like.py` (`SeismicStar` → `SolarLikeStar`, `seismic_kernel` → `solar_like_kernel`), `populations.py` (`OscillatorPopulation`, `draw_star`, `simulate`). *Done when:* the StarModel tests pass against the new names.
- [ ] M2.4 `spectral/`: `window_function.py`, `periodograms.py`, `bandpowers.py`. *Done when:* a unit test checks the window function against a direct sum.
- [ ] M2.5 `likelihoods/`: `sinusoid.py`, `gaussian_process.py`, `linear_marginalization.py` (`nuisance_matrix`), grid functions renamed (`ls_grid` → `sinusoid_loglike_grid`, …). Decide D8 first, then build `likelihood_grid.py` (`LikelihoodGrid`, and the `Posterior` protocol if D8 says so). *Done when:* D8 is accepted and grids are returned as `LikelihoodGrid` where D8 says so.
- [ ] M2.6 `inference/priors.py` and `population_inference/` (split `hier.py` into `hierarchical_model.py`, `likelihood_compression.py`, `expectation_maximization.py`, `gradient_optimization.py`; `Psi` → `Hyperparameters`, `estep` → `e_step`). *Done when:* steps 05–06 reproduce their numbers from the caches.
- [ ] M2.7 `validation/` (`recovery_metrics.py`, `monte_carlo.py`), `paths.py`, `plotting.py`; delete the old flat modules (`common`, `gaia_nsl`, `population`, `seismo`, `seismo_mc`, `hier`, `spectral`) and every alias. *Done when:* `ruff check src` is clean, no old name remains (grep), and every module is in the docstring test.
- [ ] M2.8 `scripts/` → `studies/`, renamed by question: `01_gaia_sampling.py`, `02_population_spectrum_forecast.py`, `03_single_star_methods.py`, `04_single_star_recovery.py`, `05_hierarchical_likelihood_grids.py`, `06_hierarchical_inference.py`. Update README, CLAUDE.md and the notes; `studies/remap_caches.py` rewrites pickled module paths. *Done when:* all six steps reproduce their numbers, and the README layout matches the tree.

### M3 Data contract (hand-off to the colleague)
- [ ] M3.1 `io/schema.py`: HDF5 schema v1 for tiers 1–3 as in design decisions D4 and D6 (`/sources`, ragged `/epochs` with `start`/`count`, tier 2 sorted by row count with `tier1_index`, `/provenance`, unit attributes, flag bits, band enum, `schema_version`); truth and estimates files keyed by `source_id`.
- [ ] M3.2 `io/hdf5.py`: write shards, read a `LightCurveSet` (all or a slice), `build_master()` for the VDS file, `lineage(source_id)` and `load_full(source_id)`; truth and estimates. *Done when:* round-trip tests pass for one shard and for a master over three shards, and `lineage` traces a star from tier 3 back to its raw rows.
- [ ] M3.3 `io/validation.py` plus a CLI (`gaia-seismo validate FILE`) with clear error messages.
- [ ] M3.4 `docs/data_format.md` (columns, units, time system, flags, what goes in truth vs data) and an example file in `examples/`.
- [ ] M3.6 Real DR3 epoch photometry as a reader test: run `tests/data/fetch_dr3_epoch_sample.py` (DataLink returned 503 on 2026-11-07), commit the fixture, read it into a `LightCurveSet`, and pass the skipped per-transit magnitude test.
- [ ] M3.5 Send the contract to the colleague and agree on round-1 scope (number of stars, waveform classes allowed, outlier types, what we report).

### Later milestones (broken into tasks when we reach them)
- **M4 Generative simulator:** `simulation/` with systematics, outliers and pluggable waveforms, writing challenge files plus a hidden truth file; a self-challenge as rehearsal.
- **M5 Single-star pipeline end to end:** `LightCurveSet` → estimates table; robust (Student-t) likelihood; joint systematics; a branch for coherent / non-solar-like waveforms.
- **M6 Documentation:** MkDocs + mkdocstrings site; `notes/reference/` LaTeX math reference with one section per subpackage, cited from the docstrings.
- **M7 Blind challenge round 1:** ingest, run, score with `validation/blind_challenge.py`, write up.
- **M8 DR4 readiness:** DR4 epoch-photometry reader (mag/flux, flags, bands), throughput at 10⁸ stars.
- **M9 JAX backend:** JAX versions of the likelihood modules (`celerite2.jax` or `tinygp`), batched with `vmap` over padded light curves; gradient-based sampling (NumPyro / BlackJAX) of per-star and hierarchical posteriors.
- **M10 Simulation-based inference:** vectorised simulator, samplable priors, light-curve embeddings, neural posterior estimation; SBI posteriors compared with grid and GP posteriors on the blind-challenge data.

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
| 2026-11-07 | Whole-word names for modules and classes (Naming rules); `hier` → `population_inference/`, `models/` → `stars/`, `Psi` → `Hyperparameters` | Names drive the docs navigation and the LaTeX reference; abbreviations made the code hard to navigate |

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
| 2026-11-07 | **M1 closed** (tag `m1`); M1.8 deferred to M2.5; M2 planned | see `git log --grep "M1 closed"` |

## Parking lot
Ideas not yet scheduled:
- Host the large caches (`seismo_mc.pkl`, `hier_grids.pkl`) on Zenodo at publication.
- Add a license before going public.
- Joint (νmax, Δν) grid for single stars; ℓ = 1, 2 modes in the toy giants.
- BP/RP amplitude-ratio consistency as a systematics discriminant.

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
