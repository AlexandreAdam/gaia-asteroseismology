# M2 Reorganize into subpackages

## Status
**In design.** Opened 2026-11-07, after M1 closed (tag `m1`). Tasks are in PLAN.md (M2.0–M2.8).

M2 moves the remaining flat modules (`common`, `gaia_nsl`, `population`, `seismo`, `seismo_mc`,
`hier`, `spectral`) into the subpackages of the target tree, applies the whole-word renames, and
turns `scripts/` into `studies/`. The science must not change: every move is checked against
results frozen before it.

## Problems

| # | problem | where it shows | decision |
|---|---|---|---|
| P1 | Flat modules mix topics. `seismo.py` holds scaling relations, the noise model, star models, likelihoods, priors and systematics | `seismo.py` (258 lines), `common.py`, `hier.py` (467) | D3, D4 |
| P2 | Abbreviated names (`hier`, `seismo`, `Psi`, `ls_grid`, `estep`, `dnu_of_numax`) | throughout | Naming rules in PLAN.md |
| P3 | The ecliptic ↔ ICRS conversion exists twice | `gaia_nsl.radec_to_ecliptic_xyz`, `source.radec_to_ecliptic_unit_vector` | D8 |
| P4 | Pickled caches name module paths (`hier_cache.pkl` stores `…hier.Psi`). Moving a class breaks loading | `data/*.pkl` | D6 |
| P5 | The tests only cover steps 01–03. The Monte Carlo (04) and the hierarchical steps (05–06) have no automatic check | `tests/` | D5 |
| P6 | 23 ruff findings in the old modules | `ruff check src` | D7 |
| P7 | The `LikelihoodGrid` / `Posterior` design (M1's D8) is still open | moved from M1 | D1 |

## Decisions
Status: **proposed** until accepted in M2.0, except D1, which is decided in M2.5.

- **D1 · `LikelihoodGrid` and the `Posterior` protocol (was M1's D8): open, decided in M2.5.**
  - Candidate: `LikelihoodGrid(axes, log_like, param_names, profiled, method)`. Priors are log
    densities per unit of each axis variable (as `lognormal_prior` already is), and
    `grid + logprior` returns a new grid.
  - A minimal `Posterior` protocol (`log_prob`, `sample`, `map`, `summary`) that MCMC samples and
    SBI posteriors would also implement.
  - To settle:
    - Is the protocol introduced now or when a second implementation exists?
    - Do grids remain the per-star output once a JAX sampler exists?
    - Is float32 enough for stored log likelihoods?
- **D2 · Move commits are mechanical.**
  - A move commit changes only imports, names and docstrings. Logic changes go in separate
    commits.
  - Any change to the golden or Monte Carlo numbers in a move commit is therefore a bug.
- **D3 · Old modules become re-export shims until M2.7.**
  - When code moves, the old flat module keeps importing and re-exporting it, and keeps the old
    names as aliases (e.g. `SeismicStar = SolarLikeStar`). Scripts, tests and pickles keep working
    between tasks.
  - No deprecation warnings (internal project). M2.7 deletes the shims and aliases in one commit.
- **D4 · Move in dependency order:** sampling → physics and photometry noise → stars → spectral →
  likelihoods → priors and population inference → validation, paths, plotting → studies. Each step
  depends only on code already moved.
- **D5 · The regression net covers every step.**
  - **Steps 01–03:** the golden-number test (as now).
  - **Step 04:** a new slow test regenerates Monte Carlo stars (epochs, light curves, likelihood
    grids) and compares them with `data/seismo_mc.pkl`. It is skipped when the cache is absent.
    This is the check run by hand in M1.2 and M1.7, made permanent.
  - **Steps 05–06:** rerun from the caches in a temporary root at M2.6 and M2.8; their numbers
    must be unchanged. Too slow for every commit (≈ 2 min), so done at those two tasks.
- **D6 · Caches stay loadable.**
  - The shims (D3) keep old pickled paths importable during M2.
  - At M2.8, `studies/remap_caches.py` rewrites the pickles to the new paths (the same unpickler
    remapping used in the first extraction), before the shims are deleted.
  - Caches are not in git, so collaborators regenerate rather than remap.
- **D7 · Lint as we go.** Each moved module is ruff-clean in its move commit. `ruff check src` is
  clean at M2.7.
- **D8 · One home for sky coordinates.** `sampling/sky_coordinates.py` holds the ICRS / ecliptic /
  galactic conversions and the reference positions (now `common.POSITIONS`); `source.py` imports
  from it.

## Open questions
- **Q1** Where does the exact GP light-curve draw (`population.simulate`, `seismo.simulate`) live?
  *Lean:* `stars/populations.py` for now; it moves to `simulation/light_curves.py` in M4, where
  noise, systematics and outliers join it.
- **Q2** Is the transit-loss rate `P_DROP = 0.2` a constant or a sampler parameter? *Lean:* a
  `GaiaDR4Sampler` field with default 0.2, so the colleague's sampling choices can be mirrored.
- **Q3** Do the studies stay scripts, or become notebooks? *Lean:* scripts. They are reproducible,
  diffable and tested; notebooks can come with the docs (M6).
- **Q4** Should `seismo_mc`'s worker-process global (`_S`) become an explicit argument? It is
  per-process state for speed, not hidden randomness. *Lean:* keep it, with a docstring saying why.

## Forward constraints (what later milestones need from M2)
- **M3 (data contract):** `io/` must depend only on `lightcurve*`, `source`, `photometry`, never on
  study code.
- **M4 (simulator):** `stars/` and `sampling/` must be importable without matplotlib or the
  plotting style (today `common.py` imports both).
- **M9 (JAX):** `likelihoods/` isolated behind small functions of arrays, so it can be ported
  module by module.

## Log
- 2026-11-07: document opened. Problems P1–P7, decisions D1–D8 (D1 open), questions Q1–Q4.
