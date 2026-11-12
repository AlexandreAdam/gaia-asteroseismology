# M2b Restructure the package by use

## Status
**Done** (tag `m2b`, 2026-11-08). Opened 2026-11-08, right after M2 closed (tag `m2`) and before M3.
The layout below was proposed and accepted the same day (M2b.0). Tasks in PLAN.md (M2b.0–M2b.5).

M2 split the flat modules into one subpackage per mathematical topic. Each file is well scoped,
but the top level is a list of eleven topics (`sampling`, `physics`, `photometry`, `stars`,
`spectral`, `likelihoods`, `inference`, `population_inference`, `validation`, plus `paths` and
`plotting`), and it does not tell a reader how the package is used. M2b regroups the same files
so that the top level follows the order in which the package is used: observations → star models
→ simulation → single-star inference → population inference → validation. Files keep their
content; only `physics/scaling_relations.py` and `stars/populations.py` are split.

M2b is a short milestone of mechanical moves under the M2 rules (M2 design D2, D3, D5): no
shims or aliases, every caller updated in the move commit, regression numbers unchanged.

## Problems

| # | problem | where it shows | decision |
|---|---|---|---|
| P1 | The top level lists topics, not uses; it does not say where to start or how the parts connect | `src/gaia_asteroseismology/` (11 entries) | D1 |
| P2 | Measuring one star is spread over three subpackages for one job | `spectral/`, `likelihoods/`, `inference/` | D3 |
| P3 | `physics/` holds one module that serves two levels: Δν(νmax), b₁(νmax) for the star model, and the solar references and M, L, T relations for the population model | `physics/scaling_relations.py` | D2 |
| P4 | The Gaia scanning law and gaps sit in `sampling/` next to `Epochs`, a data object; the scanning law is only used to make synthetic epochs | `sampling/` | D4 |
| P5 | `photometry/` mixes what reading data needs (bands, zero points, units) with a simulation input (σ(G)) | `photometry/` | D4 |
| P6 | `paths.py` and `plotting.py` serve only the studies, yet make matplotlib a package dependency | `paths.py`, `plotting.py`, `pyproject.toml` | D5 |

## Decisions
D1–D6 **accepted** 2026-11-08 (M2b.0).

- **D1 · The top level follows how the package is used.**

  ```
  src/gaia_asteroseismology/
    conventions.py, coordinates.py   shared foundations: units, time, PSD normalisation, sky frames

    observations/          what Gaia gives us (and, from M3, the HDF5 file contract)
      lightcurve.py, lightcurve_set.py, source.py, epochs.py
      photometric_systems.py, unit_conversions.py

    stars/                 models of a star, shared by simulation and inference
      star_model.py, oscillators.py
      solar_like.py        SolarLikeStar, solar_like_kernel, Δν(νmax), b₁(νmax)

    simulation/            synthetic Gaia light curves (M4 adds systematics, outliers)
      gaia_dr4.py, nominal_scanning_law.py, commanded_scanning_law.py, data_gaps.py
      photometric_noise.py      per-transit σ(G)
      star_populations.py       OscillatorPopulation, draw_solar_like_star
      light_curves.py           draw_light_curve

    star_inference/        everything that measures one star
      frequency_grid.py, periodograms.py, window_function.py, bandpowers.py
      sinusoid_likelihood.py, gaussian_process_likelihood.py, nuisance_regressors.py
      priors.py, grid_posterior.py

    population_inference/  many stars at once
      scaling_relations.py      solar references, the M, L, T relations (A, b₀)
      hierarchical_model.py, likelihood_compression.py,
      expectation_maximization.py, gradient_optimization.py

    validation/            recovery_metrics.py, monte_carlo.py

  studies/
    study_support.py       output paths, save_numbers, plotting style
  ```

  Inside a subpackage the files stay flat; no third level. Seven entries at the top, each a step
  of the workflow.
- **D2 · `physics/` is dissolved along the two levels it served.**
  - `large_separation` (Δν(νmax)) and `granulation_frequency` (b₁(νmax)) move to
    `stars/solar_like.py`: they define the solar-like template, and the GP likelihood and the
    likelihood compression reach them through the star model.
  - The solar references (`NUMAX_SUN`, `DNU_SUN`, `TEFF_SUN`, `LOG_*_SUN`) move to
    `population_inference/scaling_relations.py`, together with the relation matrix `A` and the
    offsets `B0` from `hierarchical_model.py`, so the M, L, T relations are stated in one place.
  - Putting all of `physics/` in `population_inference/` would make `stars/` import from the
    population code, against the layering in D6.
- **D3 · One `star_inference/` subpackage** merges `spectral/`, `likelihoods/` and `inference/`.
  The name pairs with `population_inference/`. In a flat folder the likelihood modules carry the
  word: `sinusoid.py` → `sinusoid_likelihood.py`, `gaussian_process.py` →
  `gaussian_process_likelihood.py`. M5's `LikelihoodGrid` / `Posterior` (M2 design D1) and the
  single-star pipeline land here.
- **D4 · `sampling/` and `photometry/` are split between `observations/` and `simulation/`.**
  - `Epochs` and the `Sampler` protocol (`sampling/epochs.py`) → `observations/epochs.py`: real
    DR4 light curves carry epochs too.
  - The scanning laws, data gaps and `GaiaDR4Sampler` → `simulation/`: they only make synthetic
    epochs.
  - `photometric_systems.py`, `unit_conversions.py` → `observations/`: reading data needs them.
  - `photometry/noise_model.py` → `simulation/photometric_noise.py` (`per_transit_error`
    unchanged).
  - `stars/populations.py` is split: `OscillatorPopulation` and `draw_solar_like_star` →
    `simulation/star_populations.py`; `draw_light_curve` → `simulation/light_curves.py` (where
    M2's Q1 already planned it for M4).
- **D5 · Study support leaves the package.** `paths.py` and `plotting.py` become
  `studies/study_support.py`, imported by the studies as a local module (like
  `reference_positions.py`). The package then never imports matplotlib; matplotlib moves from the
  package dependencies to a `studies` extra (`pip install -e '.[dev,studies]'`).
- **D6 · Layering, enforced by `tests/test_layering.py`.** Each part imports only from the parts
  before it:

  foundations → observations → stars → simulation → star_inference → population_inference →
  validation.

  Today's imports already satisfy this order once the files move (checked 2026-11-08):
  `star_inference` imports `stars` but not `simulation`; `population_inference` imports `stars`;
  `validation` imports `simulation` and `star_inference`. No module in `src/` imports matplotlib.

## Open questions
- **Q1** Where does M3's file contract go: `observations/` as flat files (`file_schema.py`,
  `hdf5_storage.py`, `file_validation.py`) or an `observations/io/` subfolder? *Decided in M3.0.*
  D1 only fixes that it lives under `observations/` and imports nothing downstream.

## Forward constraints (what later milestones need from M2b)
- **M3 (data contract):** the reader and writer depend only on `observations/` and the
  foundations.
- **M4 (simulator):** `simulation/` is where systematics, outliers and challenge-file writing go;
  it may import `observations/` and `stars/`, never `star_inference/`.
- **M5 (single-star pipeline):** `star_inference/` receives `LikelihoodGrid`, `Posterior` and the
  `LightCurveSet` → estimates driver.
- **M9 (JAX):** the likelihood modules stay small functions of arrays, now in `star_inference/`.
- **M10 (SBI):** `simulation/` is the simulator SBI draws from; it must stay importable without
  any inference code.

## Log
- 2026-11-08: document opened; layout proposed and accepted (D1–D6). Q1 left to M3.0.
- 2026-11-08: M2b.1 done. `physics/` dissolved: Δν(νmax), b₁(νmax) in `stars/solar_like.py`; solar references, `A`, `B0` in `population_inference/scaling_relations.py` (a test checks `A`, `B0` against the power laws). `tests/test_layering.py` now checks the full D6 order (`LAYERS` table, updated each task).
- 2026-11-08: M2b.2 done. `star_inference/` holds the nine single-star modules; `spectral/`, `likelihoods/`, `inference/` deleted. Reference lines point to sections "Star inference: spectral analysis / likelihoods / priors and posteriors".
- 2026-11-08: M2b.3 done. `observations/` holds `source`, `epochs`, `lightcurve`, `lightcurve_set`, `photometric_systems`, `unit_conversions`; it imports only the foundations (layering test). `photometry/` keeps only `noise_model` until M2b.4.
- 2026-11-08: M2b.4 done. `simulation/` holds the scanning laws, gaps, `GaiaDR4Sampler`, `photometric_noise`, `star_populations` and `light_curves` (`draw_light_curve`, as M2's Q1 planned for M4); `sampling/`, `photometry/` and `stars/populations.py` deleted. The layering test checks the full D6 order with one prefix per part.
- 2026-11-08: M2b.5 done; M2b closed. `paths.py` and `plotting.py` became `studies/study_support.py`; matplotlib, SciencePlots, emcee and corner moved to a `studies` extra; a test checks that importing every package module loads no matplotlib, and the script-import test now checks the studies' local modules too. README, CLAUDE.md and the code table of `notes/archive/main.tex` updated (PDF rebuilt).
