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
- **On and after DR4's release (2026-12-02): `design/dr4_runbook.md` first** (roles, the steps and their go/no-go, what
  to do when a step fails, the numbers that matter), before the lab notebook; add to it the same day any step, failure or
  number it lacks.

## Commands
- Install: `pip install -e '.[dev,studies,jax]'` (`studies`: matplotlib, SciencePlots, emcee, corner; `jax`: JAX and
  tinygp, an extra so that pip never installs them over the cluster's JAX module)
- Fast tests: `pytest -q -m "not slow"`
- Regression (about 4 min): `pytest -q -m slow`. Steps 01–03 against `tests/golden_numbers.json`;
  with the caches in `data/`, also the Monte Carlo regeneration and steps 04 and 06 against
  `tests/golden_numbers_cached.json`. Refreeze only on purpose: `python tests/update_golden.py [--cached]`.
- Lint: `ruff check src tests studies examples docs`
- Check a data file: `gaia-seismo validate FILE`. Hand-off kit for an outside producer: `python examples/build_handoff_kit.py OUT`. After changing `file_schema`, regenerate the docs tables: `python docs/update_data_format.py`
- Notes: `cd notes/model && latexmk -pdf model.tex` (the model and the code), `cd notes/lab_notebook && latexmk -pdf lab_notebook.tex` (lab notebook); shared preamble and drawings in `notes/common/`; the books cross-reference each other (prefix `M-` for model labels in the notebook, `A-` the other way), so build both; `notes/science_case.tex` stands alone; the old notes build from `notes/archive/`

## The clusters (rusty, popeye): autoslurm only, and Alexandre submits
Alexandre decides what runs on the cluster and sees every resource it asks for. Flatiron's (SCC) rules for
LLM agents apply on top: agents must not submit jobs autonomously (they can flood Slurm, loop on failing
jobs, or hammer ceph). So:
- **Two clusters, two places of work.** Flatiron's `rusty` (our GPUs and most CPUs) and `popeye` (CPUs mostly; not
  yet used, profile and environment to set up): capacities in `design/cluster_resources.md`. At the office Alexandre
  reaches both directly; from home through Flatiron's SSH gateway first. Using both at once (one run per machine,
  grouped in a campaign) and keeping the office/home difference in his SSH config (same aliases everywhere) is
  autoslurm's proposed design MULTI.1 (`../autoslurm/REFACTORING_DOCS/design/MULTI_1_two_clusters_and_remote_access.md`).
  Until it is built: one cluster per run; a study's resources name the cluster as well as the constraint (`a100`,
  `icelake` exist on both, with different hardware). Commands for Alexandre work in both places only through his
  aliases (`rusty`, `popeye`): never write a gateway hop into a command.
- **Plan where you submit.** `resubmit` rebuilds a bundle from the run file on the machine it runs on: after a
  study's options change, plan again on the submitting machine, or submit under a new name (2026-11-23: a resubmit
  on rusty ran the previous day's options).
- **Never touch the cluster directly**: no `ssh`, `rsync`, `scp`, `srun`, `sbatch`, `salloc`, `scancel` or
  module commands, not even read-only ones (`squeue`, `module show`, `ls`). No environments built, packages
  installed or files copied there. If something on the cluster needs checking, ask Alexandre, saying what and why.
- **Some autoslurm calls reach the cluster without saying so.** Resolving a remote profile
  (`resolve_execution_context`, `preview_bundle`, `path_exists`, `remote_storage_root_from_config`, …) SSHes to the
  machine to probe its storage root. Never call them for a remote profile; read profiles with `machine_config` or
  the config file. `gaia-seismo-jobs plan` is offline (a test checks that nothing starts ssh, rsync or scp).
- **autoslurm is the only layer, and I never submit.** I may build a run and its job bundle (`gaia-seismo-jobs
  plan`, which works on the laptop and sends nothing). `submit`, `resubmit`, `status` and `fetch` reach the
  cluster: Alexandre runs them, not me. Tests or checks wanted on the cluster become a run of their own (a study
  or task), planned like any other.
- **Every bundle comes with a high-level view** for Alexandre, before he looks at the file: each job (stage),
  what it does, array size, partition/constraint/GPUs/CPUs/memory/time per task, dependencies, the total
  worst-case GPU-hours and CPU-hours, and what it writes on ceph (number of files, sizes).
  `gaia-seismo-jobs show RUN` prints the mechanical part (`--resources`, read from the bundle file) and the
  purpose (`--context`, the study's docstring in `context.md`): keep study docstrings saying what each stage
  does. Add the ceph estimate by hand. `submit`/`resubmit --context --resources` print them and ask first.
- **Where things live.** Code goes in the home directory, in the projects folder (the profile's
  `software_root`): one checkout in one environment, installed by Alexandre; `gaia-seismo-jobs submit` pulls it
  to the latest commit of `main` through autoslurm (`asl software update`) before submitting. A run's planned
  commit is metadata; jobs run what is installed and record it. The pull reaches the cluster: Alexandre's step.
  **Ceph is for data only** (`results_root`): never code, Python environments or caches.
- **The cluster's environment is Alexandre's**, on scicomp's modules. Use the installed versions of packages the
  scicomp team builds (JAX, PyTorch, NumPy, …); never `pip install` over them, and keep this package's
  requirements loose enough that they are accepted.
- **Be gentle with ceph** (metadata load: creating, opening, listing, searching files; SCC's Storage page):
  no `find` or recursive `du` over ceph trees, in code or commands; no more than ~10k files in one directory,
  never millions in all; aggregate small outputs into one file (HDF5, Parquet) instead of one file per number or
  per star; many small temporary files go to node-local `/tmp`. When a task scales from a few inputs to hundreds
  of jobs, check its I/O pattern (files created, opened, listed per job) before planning the run.
- **Use the cluster's resources optimally: every core and GPU we hold is charged, used or not.** Before planning,
  measure a task's real cost (seconds per item on a spread sample) and size requests to it: CPUs, memory and time
  per task from the measurement, with a safety factor, never "to be safe" reservations.
  - **Small CPU tasks go to `genx`** (`"partition": "genx"`), rusty's partition for jobs smaller than a node, whose
    nodes are shared. `gen` (the default when a study names none) and the centre partitions (`cca`, `ccm`, …) give
    each job **whole nodes**: a 1-core task there holds and is charged 64–128 cores, and fills the per-user core cap
    so the rest of the array waits (2026-11-28: two 1-core injection tasks held 192 cores, ~550 core-hours wasted,
    every other task pending on `QOSMaxCpuPerUserLimit`). Whole-node partitions only for tasks that use a node.
    `gaia-seismo-jobs plan`/`show --resources` print a WARNING for any CPU task under a node outside `genx`.
  - **GPU tasks**: `-p gpu`, one GPU and 1 CPU unless the task is measured to need more cores; no idle CPUs.
  - **No JAX compilation on CPU nodes** where numpy will do: a compilation took 4–12 minutes per call there
    (2026-11-27), longer than the work.
  - **Per-user limits (rusty, `sacctmgr show qos`, 2026-11-28)**: `genx` 256 cores and 50 running jobs; `gpu` 16
    GPUs, 288 cores, 16 running jobs; centre partitions 3840 cores, 45 nodes, 50 running jobs; 500 submitted jobs in
    every QOS, **array tasks counted one by one**. Size arrays so a run fits these (a few hundred tasks), and state in
    the resource view how many tasks run at once and the expected wall time, not only the worst-case hours.
- **At most 50 jobs per submission** (Slurm submissions; an array is one job, whatever its size): arrays of
  hundreds of tasks are fine and need no cap on how many run at once (`--array=0-N`, no `%K`). `bundle` and `submit`
  refuse a bundle of more than 50 jobs; merge stages into arrays instead of adding jobs.
- **Never bypass Flatiron's VPN or gateways**, and use no software that lets outside machines reach FI computers.
- Small steps, one at a time: propose, wait, then act. Speed is never a reason to skip the go.

## Conventions
- Frequencies in d⁻¹ internally; µHz only for display, via `conventions.microhertz_to_per_day` /
  `per_day_to_microhertz`. All units, the time system and the PSD normalisation live in `conventions.py`. Time is TCB days since
  2010.0. PSDs are one-sided, in cycles per day.
- **Figures: import `studies/plot_style.py` before plotting** (`with plot_style.style():`, `plot_style.WIDTH`,
  `plot_style.COLOURS`, `plot_style.sky_map` for sky maps in Galactic coordinates, `plot_style.save`): SciencePlots'
  style with LaTeX text, large type at a page's width, labels in words with units, every colorbar labelled.
  Times as BJD_TCB − 2 450 000 (`plot_style.bjd`, `time_axis`: the year on top), fluxes as ΔF/F in ppt, power in ppt²,
  frequencies in µHz; one star's inspection sheet: `studies/star_plots.py`.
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
- **Release-specific assumptions are registered** in `design/dr4_assumptions.md`: any constant, calibration or format
  taken from Gaia DR3/EDR3 or from the pre-DR4 simulation gets a row (where, value, what DR4 changes, loud or silent
  if left), and is replaced or guarded before DR4 data run through it; prefer a guard that raises over a silent
  default.
- Caches in `data/` hold only plain types (arrays, dicts, lists), never package classes.
- Never commit `data/*.pkl` caches or LaTeX build products. Runs of the cluster workflow (`data/runs/`)
  are data, regenerated from their study: never committed. Heavy work goes through `gaia-seismo-jobs` (design
  M5d, `docs/cluster_workflow_pattern.md`); tasks (`tasks/`) never import autoslurm, only `jobs/` does.
