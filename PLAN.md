# PLAN

Living roadmap for turning the asteroseismology study into a modular package, ready for Gaia DR4
and for a blind light-curve challenge with a colleague. **This file is the source of truth for
what we are doing and why.** See [How we work](#how-we-work) for the update and commit rules.

## Status

- **Current milestone:** M1, conventions and core objects
- **Next task:** M1.0 (review the decisions in `design/M1_core_objects.md`)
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
  lightcurve.py             LightCurve, LightCurveSet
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
    photometric_noise.py    per-transit σ(G)
  stars/
    star_model.py           StarModel protocol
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
| `seismo.py` | `physics/scaling_relations.py`, `physics/photometric_noise.py`, `stars/solar_like.py`, `likelihoods/{sinusoid,gaussian_process}.py`, `inference/priors.py`, `simulation/systematics.py` |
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

### M1 Conventions and core objects
Design document: [design/M1_core_objects.md](design/M1_core_objects.md) (decisions D0–D9, open questions Q1–Q6).
New objects go straight to their final location (see the tree above); old code does not move yet.
Every task's *done when* includes a module docstring with the equations and a symbol table (D8).
- [ ] M1.0 Accept or amend decisions D0–D9 in the design document. *Done when:* all are marked accepted and summarised in the Decisions log.
- [ ] M1.1 `conventions.py`: exact `UHZ = 0.0864`, one `PSD_NORM` with its derivation, the time system. Replace the duplicates in `population.py` and `seismo.py`. *Done when:* there is one definition, a test checks that the PSD integrates to the kernel variance, and the golden test passes.
- [ ] M1.2 `sampling/epochs.py`: `Epochs` (`t, fov, psi`) and the `Sampler` protocol with explicit `rng`; `common.Sampler` conforms without changing its random stream (D2). *Done when:* the golden test passes and `seismo_mc` no longer assigns `_S.rng`.
- [ ] M1.3 `source.py`: `Source` dataclass (D3). *Done when:* unit tests cover required and optional fields.
- [ ] M1.4 `lightcurve.py`: `LightCurve` = `Epochs` + `y, sigma, band, flag, value_kind`, with flux↔magnitude conversion and `.band()` views (D4). *Done when:* unit tests cover validation, conversion and band selection.
- [ ] M1.5 `LightCurveSet`: columnar arrays + offsets, `LightCurve` views, `.to_padded(n_max)` (D5). *Done when:* round-trip and padding tests pass.
- [ ] M1.6 `stars/star_model.py`: `StarModel` protocol exposing kernel *parameters* as well as `.kernel()` and `.psd(f)`; `population.Star` and `seismo.SeismicStar` conform. *Done when:* a test checks `psd` against the kernel for both.
- [ ] M1.7 `inference/posterior.py`: `Posterior` protocol; `likelihoods/likelihood_grid.py`: `LikelihoodGrid` implementing it (1D/2D axes, profiled nuisances, density convention) (D7). The grid functions gain thin wrappers that return it. *Done when:* unit tests pass and the golden test is unchanged.

### M2 Reorganize into subpackages
Each task moves one topic, applies the renames for that topic (keeping the old names as aliases until M2.7), updates the imports in `scripts/`, and keeps the regression green. `scripts/` becomes `studies/` at the end.
- [ ] M2.1 `sampling/`: split `gaia_nsl.py`; `Sampler` → `GaiaDR4Sampler`.
- [ ] M2.2 `physics/`: scaling relations and photometric noise.
- [ ] M2.3 `stars/`: oscillators, `SolarLikeStar`, populations.
- [ ] M2.4 `spectral/`: window function, periodograms, bandpowers.
- [ ] M2.5 `likelihoods/`: sinusoid, Gaussian process, linear marginalisation; grid functions renamed.
- [ ] M2.6 `inference/priors.py` and `population_inference/` (split `hier.py`; `Psi` → `Hyperparameters`, `estep` → `e_step`).
- [ ] M2.7 `validation/`, `paths.py`, `plotting.py`; delete the old flat modules and the temporary name aliases.

Lint: the original modules have 23 ruff findings (semicolon statements, import order, `zip` without `strict`, two unused imports). Fix each module's findings when it moves, so `ruff check src` is clean at the end of M2.
- [ ] M2.8 `scripts/` → `studies/`, renamed by question: `01_gaia_sampling.py`, `02_population_spectrum_forecast.py`, `03_single_star_methods.py`, `04_single_star_recovery.py`, `05_hierarchical_likelihood_grids.py`, `06_hierarchical_inference.py`. Update README and notes; remap cache pickles with a documented script.

### M3 Data contract (hand-off to the colleague)
- [ ] M3.1 `io/schema.py`: HDF5 schema v1 as in design decision D9 (`/sources`, `/epochs` columns with `start`/`count` offsets, flag bits, band enum, `schema_version` attribute); truth and estimates files keyed by `source_id`.
- [ ] M3.2 `io/hdf5.py`: write shards, read a `LightCurveSet` (all or a slice of sources), `build_master()` for the VDS file; truth and estimates. *Done when:* round-trip tests pass for one shard and for a master over three shards.
- [ ] M3.3 `io/validation.py` plus a CLI (`gaia-seismo validate FILE`) with clear error messages.
- [ ] M3.4 `docs/data_format.md` (columns, units, time system, flags, what goes in truth vs data) and an example file in `examples/`.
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
| 2026-11-07 | Whole-word names for modules and classes (Naming rules); `hier` → `population_inference/`, `models/` → `stars/`, `Psi` → `Hyperparameters` | Names drive the docs navigation and the LaTeX reference; abbreviations made the code hard to navigate |

## Done log

| date | task | commit |
|---|---|---|
| 2026-11-07 | Baseline (tag `v0.0-scripts`) | `0e97d17` |
| 2026-11-07 | M0.2–M0.4 plan, workflow, test harness | see `git log --grep "^M0"` |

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
