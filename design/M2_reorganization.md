# M2 Reorganize into subpackages

## Status
**Done** (tag `m2`, 2026-11-08). Opened 2026-11-07, after M1 closed (tag `m1`). Decisions D2–D8 accepted 2026-11-08
(M2.0), revised so the flat layout is left behind rather than kept working. Tasks in PLAN.md
(M2.0–M2.8).

M2 moves the remaining flat modules (`common`, `gaia_nsl`, `population`, `seismo`, `seismo_mc`,
`hier`, `spectral`) into the subpackages of the target tree, applies the whole-word renames, and
turns `scripts/` into `studies/`. The flat modules and their names are deleted as their code
moves; nothing is kept for backward compatibility. The science must not change: every move is
checked against results frozen before it.

## Problems

| # | problem | where it shows | decision |
|---|---|---|---|
| P1 | Flat modules mix topics. `seismo.py` holds scaling relations, the noise model, star models, likelihoods, priors and systematics | `seismo.py` (258 lines), `common.py`, `hier.py` (467) | D3, D4 |
| P2 | Abbreviated names (`hier`, `seismo`, `Psi`, `ls_grid`, `estep`, `dnu_of_numax`) | throughout | Naming rules in PLAN.md |
| P3 | The ecliptic ↔ ICRS conversion exists twice | `gaia_nsl.radec_to_ecliptic_xyz`, `source.radec_to_ecliptic_unit_vector` | D8 |
| P4 | Pickled caches name module paths (`hier_cache.pkl` stores `…hier.Psi`). Moving a class breaks loading | `data/*.pkl` | D6 |
| P5 | The tests only cover steps 01–03. The Monte Carlo (04) and the hierarchical steps (05–06) have no automatic check | `tests/` | D5 |
| P6 | 23 ruff findings in the old modules | `ruff check src` | D7 |
| P7 | The `LikelihoodGrid` / `Posterior` design (M1's D8) is still open | moved from M1 | D1 (→ M5) |

## Decisions
D2–D8 **accepted** 2026-11-08 (M2.0). D1 deferred to M5 (M2.5).

- **D1 · `LikelihoodGrid` and the `Posterior` protocol (was M1's D8): deferred to M5 (decided in
  M2.5).**
  - Through M2, likelihood grids stay float arrays returned by functions in `likelihoods/`;
    `inference/grid_posterior.py` holds `map_frequency` and `grid_posterior`.
  - Why defer: the per-star output is not settled (grids now; MCMC samples or an SBI posterior
    later), an object would force non-mechanical changes to scripts and caches (against D2), and
    M5 builds the single-star pipeline on `LightCurve`, where a second implementation will exist.
  - Candidate kept for M5: `LikelihoodGrid(axes, log_like, param_names, profiled, method)` with
    priors as log densities per unit of each axis; a minimal `Posterior` protocol (`log_prob`,
    `sample`, `map`, `summary`). Open there: grids vs samples with a JAX sampler; float32 storage.
- **D2 · A move is one complete, mechanical commit.**
  - A move commit moves the code to its subpackage under its new name, updates every caller
    (package modules, scripts, tests), and deletes the old code from the flat module.
  - It changes only names, imports, docstrings and lint. Logic changes go in separate commits, so
    any change to the regression numbers in a move commit is a bug.
- **D3 · No shims, no aliases.**
  - Old names exist nowhere after the commit that moves them. A flat module is deleted when it is
    empty. No new code goes into a flat module.
  - The renames table in PLAN.md is the only record of old → new names (for reading old notes).
- **D4 · Dependency order, and one import rule.**
  - Order: sampling → physics and photometry noise → stars → spectral → likelihoods → priors and
    population inference → validation, paths, plotting → studies.
  - A flat module may import from the new layout while it shrinks; the new layout never imports a
    flat module. `tests/test_layering.py` enforces this, plus the M3 and M4 forward constraints
    (core objects import no downstream code; core, sampling and stars import without matplotlib).
- **D5 · The regression net depends on no old code.** References are plain data, frozen before M2:
  - steps 01–03: `tests/golden_numbers.json` (85 numbers, ≈1 min);
  - step 04: `tests/test_monte_carlo_regression.py` regenerates 12 stars in four (region, S/N)
    cells and compares epochs, light curves and grids with `data/seismo_mc.pkl` (≈10 s);
  - steps 04 and 06 run from the caches: `tests/golden_numbers_cached.json` (328 numbers, ≈2 min);
  - `tests/test_script_imports.py` checks every name each script imports exists (fast).
  The cached tests skip when `data/` has no caches.
- **D6 · Caches hold only plain types.**
  - Script 06 stores `Psi` as `{"psi_vector": psi.vec()}` and rebuilds it on load. The existing
    `hier_cache.pkl` and `hier_results.pkl` were converted once (M2.0); `seismo_mc.pkl` and
    `hier_grids.pkl` were already plain. No cache names a package class, so moves and renames
    cannot break them. No remap script.
  - M3 replaces the pickles with HDF5.
- **D7 · Lint as we go.** Each moved module is ruff-clean in its move commit; `ruff check src tests`
  is clean at M2.7, and `studies/` at M2.8.
- **D8 · Top-level `coordinates.py`.** The ICRS / ecliptic / galactic conversions live next to
  `conventions.py`, imported by `source.py` and `sampling/`. The duplicate in `gaia_nsl.py` is
  deleted in M2.1. The named reference positions (`common.POSITIONS`) are study inputs and go to
  `studies/`. An astropy cross-check is part of the tests.

## Open questions
- **Q1** Where does the exact GP light-curve draw (`population.simulate`, `seismo.simulate`) live?
  **Accepted:** `stars/populations.py`; it moves to `simulation/light_curves.py` in M4.
- **Q2** Is the transit-loss rate `P_DROP = 0.2` a constant or a sampler parameter? **Accepted:**
  a `GaiaDR4Sampler` field `transit_loss` with default 0.2, so the colleague's sampling can be
  mirrored.
- **Q3** Do the studies stay scripts? **Accepted:** scripts; notebooks may come with the docs (M6).
- **Q4** `seismo_mc`'s worker global `_S`: rewritten when it moves to `validation/monte_carlo.py`
  (M2.7); keep a per-process sampler, documented.

## Forward constraints (what later milestones need from M2)
- **M3 (data contract):** `io/` must depend only on `lightcurve*`, `source`, `photometry`, never on
  study code.
- **M4 (simulator):** `stars/` and `sampling/` must be importable without matplotlib or the
  plotting style (today `common.py` imports both).
- **M9 (JAX):** `likelihoods/` isolated behind small functions of arrays, so it can be ported
  module by module.

## Log
- 2026-11-07: document opened. Problems P1–P7, decisions D1–D8 (D1 open), questions Q1–Q4.
- 2026-11-08: decisions revised for leaving the flat layout behind (no shims, no aliases, plain
  caches, top-level `coordinates.py`) and accepted. Q1–Q3 accepted. Regression net built; Step 04
  regeneration agrees with the cache to 1e-6 (the cache predates the exact µHz constant of M1.1).
- 2026-11-08: M2.1 done. `coordinates.py` agrees with astropy to 2×10⁻⁷ rad (obliquity convention); `GaiaDR4Sampler.transit_loss` replaces `P_DROP`.
- 2026-11-08: M2.5 done. D1 deferred to M5. `seismo.py` deleted: likelihoods to `likelihoods/`, priors and grid posteriors to `inference/`; `linear_marginalization.py` named `nuisance_regressors.py` (it holds the design matrix; the profiling is in `sinusoid`).
- 2026-11-08: M2.6 done. `hier.py` split into `population_inference/`; tests check the Fisher-identity gradient against finite differences, EM monotonicity and the exact mass–offset degeneracy.
- 2026-11-08: M2.7 done. No flat modules left; the layering test's flat-module rule removed; the docstring test now covers every module automatically.
- 2026-11-08: M2.8 done; M2 closed. `scripts/` → `studies/` (renamed by question), studies lint-clean (B905/B007/E402 ignored for plotting scripts), step 05 spot-checked against `hier_grids.pkl` (3 stars, grids and best-Q identical).
