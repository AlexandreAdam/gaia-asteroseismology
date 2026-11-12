# CLAUDE.md

Asteroseismology of luminous red giants with Gaia DR4 sampling. This repo is private until the
first paper.

## Read first
- `PLAN.md` is the roadmap and the source of truth. Check its **Status** before starting work, and
  follow its **How we work** section: one task at a time; tick the task, add a Done-log line and
  update Status in the same commit; commit directly to `main` with the task ID as the message prefix.
- `design/Mx_*.md` is the living design document for the current milestone: problems, decisions
  (proposed → accepted), open questions, and what later milestones (JAX, SBI) need. Read it before
  starting a task, and update it in the same commit when a task changes a decision.
- `README.md` describes the layout and how to reproduce the studies.

## Commands
- Install: `pip install -e '.[dev,studies]'` (`studies`: matplotlib, SciencePlots, emcee, corner)
- Fast tests: `pytest -q -m "not slow"`
- Regression (about 4 min): `pytest -q -m slow`. Steps 01–03 against `tests/golden_numbers.json`;
  with the caches in `data/`, also the Monte Carlo regeneration and steps 04 and 06 against
  `tests/golden_numbers_cached.json`. Refreeze only on purpose: `python tests/update_golden.py [--cached]`.
- Lint: `ruff check src tests studies examples docs`
- Check a data file: `gaia-seismo validate FILE`. Hand-off kit for an outside producer: `python examples/build_handoff_kit.py OUT`. After changing `file_schema`, regenerate the docs tables: `python docs/update_data_format.py`
- Notes: `cd notes/model && latexmk -pdf model.tex` (the model and the code), `cd notes/lab_notebook && latexmk -pdf lab_notebook.tex` (lab notebook); shared preamble and drawings in `notes/common/`; the books cross-reference each other (prefix `M-` for model labels in the notebook, `A-` the other way), so build both; `notes/science_case.tex` stands alone; the old notes build from `notes/archive/`

## The cluster: only through autoslurm, only with Alexandre's go
The cluster (rusty) is used only in ways Alexandre can see and control: what runs, which resources it asks for,
and whether it runs at all. So:
- **Never touch the cluster directly**: no `ssh`, `rsync`, `scp`, `srun`, `sbatch`, `salloc`, `scancel` or
  module commands from the shell, not even read-only ones (`squeue`, `module show`, `ls`), and no environments
  built or packages installed there. If something on the cluster needs checking, ask, and say what and why.
- **All work goes through the jobs layer** (`gaia-seismo-jobs` on autoslurm): `plan` shows the jobs and the
  resources and changes nothing; `submit` waits for an explicit go from Alexandre for that run, every time.
  Tests or checks wanted on the cluster become a run of their own (a study or task), planned and shown first.
- **The cluster's environment is Alexandre's**: the code is installed in the project folder there, on scicomp's
  modules. Use the installed versions of packages the scicomp team builds (JAX, PyTorch, NumPy, …); never
  `pip install` over them, and keep this package's requirements loose enough that they are accepted.
- Small steps, one at a time: propose, wait, then act. Speed is never a reason to skip the go.

## Conventions
- Frequencies in d⁻¹ internally; µHz only for display, via `conventions.microhertz_to_per_day` /
  `per_day_to_microhertz`. All units, the time system and the PSD normalisation live in `conventions.py`. Time is TCB days since
  2010.0. PSDs are one-sided, in cycles per day.
- Studies (`studies/`) write to `figures/`, `data/` and `notes/numbers.tex` under the repo root, or under
  `$GAIA_SEISMO_ROOT` if set; their shared helpers (paths, `save_numbers`, figure style) are in
  `studies/study_support.py`. The package never imports matplotlib.
- Layout follows use: foundations → `observations/` → `stars/` → `simulation/` → `star_inference/`
  → `population_inference/` → `validation/`; each part imports only the parts before it
  (`tests/test_layering.py`). Tests set it to a temp dir so the working tree is never touched.
- Naming: whole words for modules, subpackages and classes; variables may use the paper's symbols
  (`numax`, `dnu`, `Q`). See the Naming rules in PLAN.md.
- Moving or renaming code deletes the old code and names and updates every caller in the same
  commit; no shims or aliases. Move first, rewrite in a separate commit. The regression tests must
  stay green.
- Every module docstring has equations, a Symbols table and a `Reference:` line naming its chapter and section of
  the model and the code (or, for pre-evidence modules, the lab notebook) (checked by `tests/test_docstrings.py`).
- Three places for writing, each with one job:
  - **A study reports in the lab notebook** (`notes/lab_notebook/`), one chapter per study (or group), added in
    the same commit as the study's results. Template, roughly: the **purpose** (the question, what we believed,
    what decision waited on it); **what we did** (briefly; the script is the full method); the **results**,
    with plots, math and numbers (numbers from `notes/numbers.tex`, never retyped); the **discussion**; the
    **decisions** taken, in the model and in the code, with their dates. Open questions go to the notebook's
    last chapter ("Open questions and options"), not into the model book.
  - **Refactoring and code work** is tracked in `PLAN.md` (the living plan) and the milestone's design doc;
    no notebook chapter unless it is a study.
  - **The model and the code** (`notes/model/`) presents the model as used now: changed in the same commit
    whenever the model changes, so it stays a coherent picture of what we do. Over time it should get cleaner,
    not longer: what is no longer used, and supporting derivations, move to appendices so the main chapters
    stay a streamlined presentation of the model's elements. No history and no open questions there (those
    belong in the notebook).
- The old notes are kept in `notes/archive/`; `design/M6_documentation.md` has the books' structure.
- Caches in `data/` hold only plain types (arrays, dicts, lists), never package classes.
- Never commit `data/*.pkl` caches or LaTeX build products. Runs of the cluster workflow (`data/runs/`, `data/snapshots/`)
  are data, regenerated from their study: never committed. Heavy work goes through `gaia-seismo-jobs` (design
  M5d, `docs/cluster_workflow_pattern.md`); tasks (`tasks/`) never import autoslurm, only `jobs/` does.
