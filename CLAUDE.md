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
- Install: `pip install -e '.[dev]'`
- Fast tests: `pytest -q -m "not slow"`
- Regression (about 1 min; steps 01–03 against `tests/golden_numbers.json`): `pytest -q -m slow`
- Lint: `ruff check src tests`
- Notes: `cd notes && latexmk -pdf <name>.tex`

## Conventions
- Frequencies in d⁻¹ internally; µHz only for display, via `conventions.microhertz_to_per_day` /
  `per_day_to_microhertz`. All units, the time system and the PSD normalisation live in `conventions.py`. Time is TCB days since
  2010.0. PSDs are one-sided, in cycles per day.
- Scripts write to `figures/`, `data/` and `notes/numbers.tex` under the repo root, or under
  `$GAIA_SEISMO_ROOT` if set. Tests set it to a temp dir so the working tree is never touched.
- Naming: whole words for modules, subpackages and classes; variables may use the paper's symbols
  (`numax`, `dnu`, `Q`). See the Naming rules in PLAN.md.
- During restructuring, move code first and rewrite later. The regression test must stay green.
- Never commit `data/*.pkl` caches or LaTeX build products.
