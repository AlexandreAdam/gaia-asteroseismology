# PLAN

Living roadmap for turning the asteroseismology study into a modular package, ready for Gaia DR4
and for a blind light-curve challenge with a colleague. **This file is the source of truth for
what we are doing and why.** See [How we work](#how-we-work) for the update and commit rules.

## Status

- **Current milestone:** M1, conventions and core objects
- **Next task:** M1.1
- **Last updated:** 2026-11-07

## Goals

1. **Modular by mathematical role.** Each subpackage is one topic: sampling, physics, star models,
   spectral analysis, likelihoods, inference and validation. Each module's docstring states what
   it computes, with equations, and cites its section in the LaTeX reference.
2. **Real objects instead of dicts.** `LightCurve`, `Epochs`, `StarModel`, `LikelihoodGrid` and
   `Truth`/`Estimates` tables, so that DR4 epoch photometry and foreign simulations can flow
   through the same code.
3. **A file contract for the blind test.** The colleague generates light curves with his own code
   (his Gaia sampling, waveforms and outliers), writes them as Parquet following our schema, and
   keeps the truth to himself. We run the pipeline and he scores it.
4. **Documentation:** a LaTeX math reference (one section per subpackage) plus an MkDocs site
   (tutorials, data format, API generated from docstrings).
5. **Reproducibility:** the study figures and numbers in `notes/` keep regenerating identically.
   A golden-number regression test guards every commit.

## Target structure

```
src/gaia_asteroseismology/
  conventions.py   units (d⁻¹ ↔ µHz), time system (TCB days since 2010.0), one-sided PSD norm
  lightcurve.py    LightCurve, LightCurveSet
  io/              schema.py (Parquet schema v1), parquet.py, validate.py (+ CLI)
  sampling/        base.py (Epochs, Sampler), scanlaw.py, commanded.py, gaps.py, sky.py
  physics/         scaling.py (νmax, Δν, granulation, M/R), noise.py (σ(G))
  models/          oscillator.py, seismic.py, population.py   (StarModel protocol)
  simulate/        generative.py, systematics.py, outliers.py
  spectral/        window.py, periodogram.py, bandpower.py
  likelihood/      grid.py (LikelihoodGrid), sinusoid.py, gp.py, nuisance.py
  inference/       priors.py, single_star.py, hierarchical/{model,compression,em,optimize,online}.py
  validation/      metrics.py, montecarlo.py, challenge.py
  plotting.py, paths.py
studies/           the six numbered steps (now in scripts/), as thin users of the API
tests/             unit tests + golden-number regression
docs/              MkDocs site
notes/reference/   LaTeX math reference;  notes/studies/  the three existing notes
```

Where existing code goes (moved, not rewritten):

| now | goes to |
|---|---|
| `gaia_nsl.py` | `sampling/` |
| `population.py` | `models/population.py`, `models/oscillator.py` |
| `spectral.py` | `spectral/` |
| `seismo.py` | `physics/scaling.py`, `physics/noise.py`, `models/seismic.py`, `likelihood/{sinusoid,gp}.py`, `inference/priors.py`, `simulate/systematics.py` |
| `seismo_mc.py` | `validation/montecarlo.py`, `validation/metrics.py` |
| `hier.py` | `inference/hierarchical/` |
| `common.py` | `paths.py`, `plotting.py`, `sampling/sky.py`, `sampling/base.py` |

## Milestones

Each task has a **done when** criterion. Tick it in the same commit that finishes it.

### M0 Hygiene
- [x] M0.1 Baseline commit and tag `v0.0-scripts`, private GitHub repo. *Done when:* `main` and the tag are on GitHub.
- [x] M0.2 Write PLAN.md and a repo CLAUDE.md describing the workflow.
- [x] M0.3 Dev dependencies, pytest and ruff config in `pyproject.toml`.
- [x] M0.4 Tests: fast import smoke test, plus a slow golden-number regression for steps 01–03. *Done when:* both pass in a fresh venv.

### M1 Conventions and core objects
New modules sit next to the old ones; nothing moves yet.
- [ ] M1.1 `conventions.py`: `UHZ`, d⁻¹↔µHz helpers, one `PSD_NORM` with its derivation in the docstring, time-system constants. Replace the two duplicate `PSD_NORM`s (`population.py`, `seismo.py`). *Done when:* there is one definition, and a unit test checks that the PSD integrates to the kernel variance.
- [ ] M1.2 `LightCurve` (frozen dataclass): `source_id, t, y, sigma, band, fov, psi, flag, meta`, validated on construction (sorted t, matching lengths, finite values), with `.T`, `.n`, `.select(band=…)` and `.mask(flags)`. *Done when:* its unit tests pass.
- [ ] M1.3 `LightCurveSet`: iterate, index by `source_id`, `from_records`/`to_records`. *Done when:* round-trip unit test passes.
- [ ] M1.4 `Epochs` and the `Sampler` protocol; `common.Sampler` implements it, and `epochs()` returns `Epochs`. *Done when:* the regression test passes.
- [ ] M1.5 `StarModel` protocol (`.kernel()`, `.psd(f)`, `.params`); `population.Star` and `seismo.SeismicStar` conform to it. *Done when:* a test checks `psd` against the kernel for both.
- [ ] M1.6 `LikelihoodGrid`: axes, logL, method and meta; `+ logprior`, `.posterior()`, `.map()`, `.save`/`.load`. `ls_grid`/`gp_grid` gain thin wrappers that return it. *Done when:* unit tests pass and the regression is unchanged.

### M2 Reorganize into subpackages
Each task moves one topic, updates the imports in `scripts/`, and keeps the regression green. `scripts/` becomes `studies/` at the end.
- [ ] M2.1 `sampling/` (scan law, commanded law, gaps, sky helpers, Epochs/Sampler).
- [ ] M2.2 `physics/` (scaling relations, σ(G)).
- [ ] M2.3 `models/` (oscillator, seismic template, populations).
- [ ] M2.4 `spectral/`.
- [ ] M2.5 `likelihood/` (sinusoid, GP, nuisance marginalisation, grid).
- [ ] M2.6 `inference/` (priors; `hierarchical/` split into model, compression, em, optimize, online).
- [ ] M2.7 `validation/` (metrics, Monte Carlo), `paths.py`, `plotting.py`; delete the old flat modules.

Lint: the original modules have 23 ruff findings (semicolon statements, import order, `zip` without `strict`, two unused imports). Fix each module's findings when it moves, so `ruff check src` is clean at the end of M2.
- [ ] M2.8 `scripts/` → `studies/`; README layout updated; cache pickles remapped with a documented script.

### M3 Data contract (hand-off to the colleague)
- [ ] M3.1 `io/schema.py`, Parquet schema v1. Light curves as a long table `(source_id, transit_id, band, time, value, value_kind, error, fov, scan_angle, flag)`; truth and estimates tables; a schema version in the file metadata.
- [ ] M3.2 `io/parquet.py`: read/write `LightCurveSet`, truth and estimates.
- [ ] M3.3 `io/validate.py` plus a CLI (`gaia-seismo validate FILE`) with clear error messages.
- [ ] M3.4 `docs/data_format.md` (columns, units, time system, flags, what goes in truth vs data) and an example file in `examples/`.
- [ ] M3.5 Send the contract to the colleague and agree on round-1 scope (number of stars, waveform classes allowed, outlier types, what we report).

### Later milestones (broken into tasks when we reach them)
- **M4 Generative simulator:** `simulate/` with systematics, outliers and pluggable waveforms, writing challenge files plus a hidden truth file; a self-challenge as rehearsal.
- **M5 Single-star pipeline end to end:** `LightCurveSet` → estimates table; robust (Student-t) likelihood; joint systematics; a branch for coherent / non-solar-like waveforms.
- **M6 Documentation:** MkDocs + mkdocstrings site; `notes/reference/` LaTeX math reference with one section per subpackage, cited from the docstrings.
- **M7 Blind challenge round 1:** ingest, run, score with `validation/challenge.py`, write up.
- **M8 DR4 readiness:** DR4 epoch-photometry reader (mag/flux, flags, bands), batching/JAX, throughput.

## Decisions log

| date | decision | why |
|---|---|---|
| 2026-11-07 | Repo stays private until the first paper goes on arXiv | DR4 is imminent and the notes contain the method and results |
| 2026-11-07 | Colleague's blind test uses a file contract, not our simulator | Keeps the test blind and exercises our reader on foreign data |
| 2026-11-07 | Light-curve files are Parquet long tables | Mirrors the DR4 epoch-photometry layout and scales to millions of sources |
| 2026-11-07 | Docs: LaTeX math reference + MkDocs site | Derivations in LaTeX, API and tutorials browsable |
| 2026-11-07 | Commit directly to `main`, small commits, tests green | Single developer for now; PLAN.md gives the trail |
| 2026-11-07 | Restructure by moving code first, rewriting later | The regression test can then prove nothing changed |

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

**At a milestone boundary**
- Tag it (`m1`, `m2`, …) and push the tag.
- Review the next milestone: split it into tasks with *done when* criteria, adjust the roadmap,
  and log why in the Decisions log.

**Golden numbers**
- `tests/golden_numbers.json` freezes the numbers quoted by steps 01–03. If a change is *meant*
  to alter them, regenerate with `python tests/update_golden.py` in the same commit, and say why
  in the commit message.
