# M5d Compute: the layer that runs on the cluster

Status: **proposed 2026-11-11**, revised the same day with your answers: Slurm arrays (no process pool), H200
GPUs by default, one GPU per task while developing, short jobs; the submission goes through autoslurm, which
owns the machine (account, roots, environment): D9. Cluster capacity: [cluster_resources.md](cluster_resources.md).

## Problem
The per-star step costs about 400 core-seconds on CPU (study 17: 228 s per star in one worker of ~1.7 cores,
≈3×10⁵ likelihood evaluations over ~47k cells). A 40-star run took 22 minutes here; 1000 stars
would take 6+ hours, M5b.0 needs a few thousand, and DR4 ~10⁸ (≈10⁷ core-hours, ≈100 TB of likelihood files at
today's cells). Two things are missing:

1. **A way to run work elsewhere**: shards as Slurm array tasks on the GPU nodes, merged, brought back,
   reproducible.
2. **A per-star step that uses a GPU**: today each star is its own JAX compilation (its constants are baked
   in), cells are mapped sequentially (`lax.map`), and stars run one per process. Nothing is batched across
   stars, so a GPU would idle.

And, so that heavy runs are decided rather than discovered: **profiles, a cost model, and trade-off plots**.

## What exists to build on
- `run_pipeline(..., stars=slice)` already analyses a slice of a light-curve file and writes its own
  estimates and likelihood files with the input's sha256 and the pipeline version. A shard is almost free.
- `prepare` / `run` split: the parent builds plain, picklable `StarJob`s; `run` does the JAX work.
- `validation.monte_carlo.worker_count` reads `GAIA_SEISMO_PROCS`; studies 07, 09–11 already have the
  `analyse` → cache → `figures()` shape.
- **autoslurm** (`~/Projects/autoslurm`), development installation, MVP3 complete *locally* (not yet installed
  or validated on a cluster; its PLAN says real cluster validation is a separately authorised step). Since
  MVP7.0c a profile has two roots: `software_root` (code and environments, in the home directory) and
  `results_root` (inputs and outputs, on ceph; `project_root` is now an alias of it). It has:
  arrays and dependencies, relative `input_args`/`path_args` resolved under `results_root`,
  per-job `environment` and `runtime_environment` (our G2), per-task status and logs for arrays (G5), exact
  receipts and rediscovery. It does not yet have: filtered result retrieval (G1, its optional MVP4), code
  provenance (G3), a map–reduce helper (G4), resubmitting failed tasks (G6). The requirements we sent are
  `autoslurm/REFACTORING_DOCS/requirements-gaia-asteroseismology.md`.

## Decisions (proposed)

### The workflow (D1–D4, D9; rewritten with your answers, 2026-11-11)

**D1. Two layers, and the studies on top.**
- **Work** (`src/gaia_asteroseismology/tasks/`, no autoslurm): *tasks* are typed functions registered by name,
  `task(ctx, *, option: type = default, …) -> dict | None`, e.g. `pipeline-shard`, `pipeline-merge`,
  `environment-report`. One installed entry point, a Typer app, has one command per task whose options are the
  function's (revised 2026-11-12, your call):
  `gaia-seismo-task pipeline-shard --run R --stage shards --count 2 --output-root DIR --batch 4 --solar-ln-step 0.02 …`
  (the index defaults to `SLURM_ARRAY_TASK_ID`). It calls the task, writes only under the stage's output directory
  (temporary file then rename), records provenance (D4) and exits nonzero on failure. Options are scalars with
  defaults (booleans default to off, lists are comma-separated), so every setting is one named argument. A task is idempotent: a
  finished index (valid `done.json`) is skipped. Everything here runs on the laptop too, one index at a time.
- **Jobs** (`src/gaia_asteroseismology/jobs/`, the only package that imports autoslurm, lazily): turns a run into
  an autoslurm bundle, submits, follows, resubmits, and brings the summary back, only through autoslurm (D9). No
  science.
- **Studies** (`studies/NN_name.py`, on the laptop) declare their run (`run() -> Run`) and make their figures
  from the fetched summary (`figures(summary_dir)`). A study is a short file: what to compute, at which
  settings, and how to plot it.

**D2. A run is data; each job gets its options by name.** `Run(name, stages)`; a `Stage` is a task name, its
config (the task's options by name, checked against the task's signature before any job is written), a count
(the array size; 1 for a single job), its resources, and the stages it depends on. A typical run
is `shards (array) → merge → summarise`, and, when a figure needs the large data, a CPU `figures` stage that
writes PDFs into the summary. The run is written to `data/runs/<run>/run.json`, not committed (your call, 2026-11-12: run files are data, many,
and regenerable from the study at its code id). It is the local record of what was asked. The study states each
setting once (its `Run`), and the jobs layer passes a stage's options one by one to autoslurm as `script_args`, so
the bundle JSON and the job script list every argument by name (your call, 2026-11-12: no encoded run); a task
names the stages it reads in its own options (`--lightcurves-stage set`, `--shards-stage shards --n-shards 2`).
A done marker matches the stage's own hash (run, stage, task, count, options), not the run's. Its outputs on the cluster:
`results_root/gaia-seismo/<run>/<stage>/` for the large data, which stays there, and
`results_root/gaia-seismo/<run>/summary/` for what comes back: small JSON/npz summaries, numbers, and the
figures made on the cluster. Plots are made on the laptop from the summary unless they need the large data.

**D3. One environment, and the code is the latest commit** (revised twice on 2026-11-12, your calls: the jobs layer
reaches the cluster only through autoslurm, and no set of versions is maintained by hand).
- `id` = the commit when `src/` and `pyproject.toml` are clean, or `commit+<hash of the diff>` for a development
  run; only those paths count, so editing the notes or a study does not make a run dirty.
- The cluster has one checkout under autoslurm's `software_root` (home directory, never ceph), installed in the
  profile's single environment on scicomp's packages. `submit` pulls it to the latest commit of `main` itself,
  through autoslurm (`update_software`, MVP7.2e: `git pull --ff-only` on the login host, which has internet),
  then submits; it does not submit when the pull failed or its outcome is unknown, or when the pull changed the
  dependencies (reinstall, then `--no-update`). Jobs run whatever is installed.
- **The commit is metadata, not a gate.** `plan` records the laptop's code id and passes it to every job as
  `--planned-code-id`; each done marker records it next to the code id that actually ran. Nothing refuses to
  run because they differ. `plan` warns when the laptop holds code the cluster cannot get (uncommitted changes,
  unpushed commits); it does not refuse.
- An index that is done stays done when the code moves on (done = same run hash and stage); `--force` redoes it.
  The merge accepts shards made at different commits and records them (`pipeline_version = mixed:<a>,<b>`), so a
  run that straddled a pull is visible in its outputs and `summary.json`, not silently uniform. Shards with
  different settings or inputs are still refused.
- Each job's options travel in its script (autoslurm transfers it); nothing else is copied to the machine.
- The environment is only touched when the dependencies change: the first task compares the checkout's
  `pyproject.toml` dependencies with the installed distribution's and stops with a clear message if they differ
  (reinstalling stays Alexandre's call).
- A pull while another run's jobs are queued changes their code too (one editable checkout); they record it.

**D4. Provenance comes with the code id.** Every task writes `done.json` (code id, run hash, stage, index, host,
device, seconds, memory peak); merges refuse inputs from different code ids. Because the code id names an exact
tree, a result is traceable to the code that made it, dirty runs included.

**D9. The jobs layer on autoslurm's Python API.** `jobs/` drives everything through autoslurm's public
functions (`machine_config` for the profile, read from the local configuration; `save_bundle`; `preview_bundle` for
local profiles only; `submit_jobs`, `inspect_bundle`; autoslurm's development version, MVP3: receipts, per-job
environment, array status). It never opens a connection itself (no `ssh`, `rsync`, `scp`: a test fails if it
does), never writes sbatch scripts, parses terminal output or edits autoslurm's tracking files; the account,
roots and environment come from the machine profile. Functions that resolve a remote profile
(`resolve_execution_context`, `preview_bundle`, `path_exists`, …) probe the machine over SSH, so `plan` never
calls them for a remote profile: planning is offline, and the resource view (stages, arrays, resources per task,
worst-case GPU- and CPU-hours) is computed from the run, printed and kept in the run record. A run maps to one bundle: one job per stage,
`array` for counts above 1, `dependencies` from the stage graph, `input_args` for any real data (checked by
autoslurm before submission), `path_args` for outputs. Slurm keys are written as `#SBATCH
--key=value`, so resources are a plain dict per stage.

One laptop command, `gaia-seismo-jobs`, with the run's name or the study that defines it:
| subcommand | what it does |
|---|---|
| `plan STUDY` | writes `data/runs/<run>/run.json` and the bundle, prints the resource view; reads the profile locally and contacts nothing |
| `show RUN` | prints `context.md` (the study's docstring: purpose and stages; code, machine, warnings) and the resources read from the bundle file (jobs, tasks, GPUs/CPUs/memory/time per task, worst-case GPU- and CPU-hours); local files only |
| `submit RUN` | with `--context`/`--resources`, prints them for the bundle about to be sent and asks first; pulls the machine's checkout (`update_software`), then `submit_jobs` once; evidence and receipt go into the run record (Alexandre runs it) |
| `status RUN` | per stage and index: the scheduler's state (`inspect_bundle`; `DONE` when it completed, `BLOCKED` when pending on a failed dependency; on a local profile, also our done markers); once nothing of the run is queued, every index not done counts as failed; log tails on request |
| `resubmit RUN` | a new bundle for the failed indices only, and the stages that depend on them |
| `fetch RUN` | brings `summary/` back to `data/runs/<run>/`: on a local profile, a copy; on a remote one it waits for autoslurm's filtered retrieval (G1) and says what to copy by hand until then |
| `figures STUDY` | the study's `figures()` on the fetched summary, on the laptop |

Locally the whole path runs against autoslurm's local profile with a fake `sbatch` that executes the generated
scripts (as autoslurm's own tests do), which is how the layer is tested without a cluster.

Asked of autoslurm (`requirements-gaia-asteroseismology.md`): **G1** filtered retrieval of `results_root` (the
summary of a run; until then Alexandre copies it); **G8** an offline preview and execution context (render a
bundle for a remote profile from its configured roots, without the storage-root probe), so `plan` can show the
rendered scripts too; MVP7's prepared releases (D3), detailed as S1–S5 (exact commit pins; environments over
scicomp's packages that never replace them; GPU readiness; status covering the CUDA plugins and our non-site
packages; preparation as a person's step with readable evidence); G4 a stage-graph helper; G6 resubmitting
failed array indices. `jobs/` keeps no transport stopgap: what autoslurm cannot do yet, a person does.

**Compared with substructure_lens.** There, each experiment is a 250–500-line builder module with 30–40 CLI
options that repeat constants already in an assumptions module and again in the bundle's script arguments, with
path-normalisation workarounds and a separate submission step. Here an experiment is a short study file that
returns a `Run` (data); there is one generic task entry point and one jobs command for every study; paths are
relative and resolved by autoslurm; the code version is a commit the job checks.

### The GPU path, profiles and cost (D5–D8, D10)

**D5. A batched per-star step for GPUs**, by turning per-star constants into inputs:
- `StarData` becomes a pytree of arrays (rows, bands, transit index, columns X, prior variances, noise
  variances, outlier rates), with padding and masks, so one compiled function serves every star of a given
  *shape bucket* (rows, transits, columns rounded up to a few sizes). Padded rows get zero weight exactly:
  zero columns, and a variance treatment proven by a test (unpadded vs padded log-likelihood equal to
  1e-8 nats) before anything else is built on it.
- Cells become inputs too: each class's cells padded to a bucket size with mass −∞, so stars with different
  priors (different νmax tails, different baselines) share one compilation.
- The evaluator `vmap`s over a chunk of cells and over a batch of stars; chunk and batch sizes are set from
  device memory (the outlier EM's n×n diagonal is the expected peak, B4 review).
- The CPU path is the same code with a batch of one star and its own bucket, so the evidences of studies
  13 and 17 reproduce exactly (regression test).
This also does two refactors the model book's reviews proposed (B4, B5): the likelihood's entry point and
`StarData` move to their own module, out of `noise_models` and `class_evidence` (move first, then rewrite).

**D6. Profiling is a study** (it reports in the lab notebook): time, compile time and memory peak per star and
class against rows, columns, cells, batch size and device (CPU core, GPU), from the shards' `done.json` and a
small sweep. Results are plain JSON in `data/`, so the cost model reads them.

**D7. A cost model with stated uncertainty.** Functions fitted to the profiles:
`seconds(device, rows, columns, cells, batch)`, `memory(...)`, `storage(cells)`; `estimate(run)` gives
device-hours, peak memory per task, output size, and a suggested `n_shards` and Slurm request (time with a
margin, memory, GPU). Every heavy study prints its estimate before it runs and needs a flag above a budget
(the budget a setting, e.g. 2 hours locally).

**D8. Trade-offs** (M5d.5): Pareto plots of accuracy against cost for the grid resolutions, the compressions
and the integrators, on the same runs, to choose the configurations of M5b.0 and DR4.

**D10. Resource policy** (your call, 2026-11-11; the details are revisited after the workflow is built). *Revised 2026-11-13 (your call):* our GPUs are the A100 80 GB SXM4 (`-C a100-80gb`) and H100 80 GB PCIe (`-C h100-80gb`) nodes, not the H200s, and the genoa, icelake and rome CPU nodes join as a second pool (`cluster_resources.md`). Before that: H200 (`-p gpuxl -C h200`) for production-size runs; A100 80 GB (`-p gpu -C a100-80gb`; `-C a100` also matches 20 GB MIG slices, 2026-11-13) for test and development jobs
(revised 2026-11-12, your call; the code is profiled on H200s before production). While developing: one
node and one GPU per task, jobs of one to a couple of hours (they schedule sooner), arrays only once a one-GPU
run has been profiled. *Revised 2026-11-13 (your call):* no cap on concurrent array tasks; at most 50 jobs (Slurm
submissions, an array counting once) per bundle, enforced by `bundle` and `submit`. The cost model sizes shards so a task
finishes well inside its time limit (target ≤ 1 h of work in a 2 h request) and requests CPU and memory in
proportion to the GPUs taken (12 cores and ~250 GB per H200; 16 cores and ~256 GB per A100).

## Experiments on the cluster, in order
Each step is small, and its result sizes the next. GPU-hours are upper bounds for the requests; the cost
model replaces them with measured numbers after E2.

| # | experiment | resources | what it settles |
|---|---|---|---|
| E0 | **Passed 2026-11-13.** **Environment smoke test** (`studies/e0_gpu_smoke.py`, runbook `docs/cluster_e0_runbook.md`): JAX sees the GPU, float64 on, the GPU's class grids match the CPU's (≤ 1e-6 nats), then 8 self-challenge stars through the batched pipeline in 2 GPU shards | 3 × 1 A100 and 3 CPU jobs, ≤ 30 min each | the environment, the jobs layer and the GPU path, together |
| E1 | **Passed 2026-11-13.** **Shard round trip**: study 17's 40 stars as 4 array tasks + merge, through autoslurm | 4 × 1 A100, ≤ 30 min each | the runner, provenance, merge, retrieval (M5d.2) |
| E2 | **Prepared 2026-11-13** (`studies/18_profiling.py`: batch × chunk and a CPU baseline first; rows and columns are read off each call, a dedicated sweep later if the cost model needs it). **Profiling sweep** (study 18): one GPU, star batch × cell chunk × row bucket × columns × outliers on/off; time, compile time, memory peak | 1 A100, 1–2 h; then 1 H200 (1–2 h) before production runs | throughput per GPU; the batch and chunk sizes; the cost model's coefficients (M5d.4–5) |
| E3 | **One full shard at production settings**: as many stars as fit in 1 h of work | 1 H200, 2 h request | stars per GPU-hour at the chosen settings; stability over a long task |
| E4 | **Trade-offs** (study 19): grid resolutions, compressions, integrators on the same few hundred stars | array of ≤ 8 × 1 H200, ≤ 2 h each | the configuration for M5b.0 (M5d.6) |
| E5 | **M5b.0's input**: a few thousand self-challenge stars at the chosen configuration | array sized by the cost model, ≤ 2 h tasks | the first population fit end to end |

E0 and E1 need M5d.1–M5d.2 and the GPU path of M5d.3 only far enough to run (no tuning); E2 is what tunes it.
Nothing beyond E3 runs before the cost model gives its estimate.

## Where the code goes
- `src/gaia_asteroseismology/tasks/` (work, no autoslurm): the task registry, `__main__` (the
  `gaia-seismo-task` / `python -m gaia_asteroseismology.tasks` entry point), `run_file.py` (Run, Stage,
  hashing), `provenance.py` (code id, `done.json`), and the tasks themselves (`pipeline.py`: shard, merge,
  summarise; later `profiling.py`).
- `src/gaia_asteroseismology/jobs/` (the only autoslurm user, as built): `layout.py` (where files live),
  `bundles.py` (run → bundle, the resource view), `commands.py` (`gaia-seismo-jobs` and run records); later
  `cost_model.py` (D7).
- `star_inference/`: the batched evaluator and the `StarData` pytree (D5), in the module the B4 review named
  (`star_likelihood`).
- `data/runs/<run>/`: run file, run record, fetched summary (none committed).
- `studies/18_profiling.py` (D6), `studies/19_cost_tradeoffs.py` (D8): the first studies written as runs.
- Layering: `tasks/` after `validation/`; `jobs/` last, and nothing imports it.

## Tasks
- [ ] M5d.0 This design reviewed; questions Q1–Q5 answered.
- [x] M5d.1 The work layer (D1, D2, D4; done 2026-11-12): `Run`/`Stage`, the task registry and `gaia-seismo-task`, provenance and
  idempotent indices, the pipeline tasks (shard, merge, summarise). Done when study 17's set runs as a 4-index
  shard stage + merge + summarise by calling `gaia-seismo-task` index by index here, the merged files equal a
  single `run_pipeline` call (evidences to 1e-10), and a missing or mismatched shard fails the merge.
- [x] M5d.2 The jobs layer (D3, D9; built and tested locally 2026-11-12; E0 and E1 passed on rusty 2026-11-13): run → bundle (the run inline, the code id checked), the resource view, the dependency
  check, `gaia-seismo-jobs plan / submit / status / resubmit / fetch / figures`, run records, only through
  autoslurm (revised 2026-11-12: snapshots and our own ssh/rsync removed). Done when, against autoslurm's local
  profile with a fake `sbatch`, study 17's run goes plan → submit → status → fetch → figures, a failed index is
  found and resubmitted alone, a dependency mismatch stops a run at its first task, a job records the planned and
  the actual code id, and a remote profile is planned with no connection; then (Alexandre submits) E0 and E1 on the cluster.
- [x] M5d.3 (built and tested on CPU 2026-11-12; on an A100 in E0, 2026-11-13) The batched per-star step (D5): move the likelihood entry point and `StarData` first; then the
  pytree with padding (exactness test), padded cells, `vmap` over cells and stars, batch sizes from memory.
  Done when padded and unpadded evidences agree to 1e-8 nats, studies 13/17 reproduce, and a batch of stars
  runs on a GPU node.
- [x] M5d.4 Profiling study (D6), CPU and GPU, reported in the lab notebook (done 2026-11-14: study 18, A17).
- [ ] M5d.5 The cost model (D7), shown by `gaia-seismo-jobs plan`; heavy studies state their cost and need a flag above
  the budget.
- [ ] M5d.6 Trade-off study (D8), reported in the lab notebook; it chooses M5b.0's configuration.

M5d.1 and M5d.3 are independent (different modules) and can run in parallel; M5d.2 needs M5d.1; M5d.4 needs
M5d.3 (and M5d.2 for the GPU runs); M5d.5 needs M5d.4; M5d.6 needs M5d.5.

## Questions for you
Answered 2026-11-11: autoslurm's development version will be installed (you pull it into the dev branch); data
stay on the cluster and only small summaries come back, plots on the laptop unless they need the large data
(then a CPU stage); resources later. Still open:
- ~~Q1. Code snapshots (D3)~~ Answered 2026-11-12: no shipping by the jobs layer; one checkout in one environment,
  pulled to the latest commit (D3, revised); autoslurm's MVP7.2 later.
- **Q2. Dependencies**: when `pyproject.toml`'s dependencies change, should the jobs layer only stop and tell you,
  or also offer to update the prepared environment (an install job on a CPU node)?
- **Q3. Order with M6.5**: D5 includes two refactors of the B4/B5 reviews; the other M6.5 refactors are
  independent: before M5d, after, or not now?

## Forward constraints
- **M5c (importance sampling)**: per-star outputs become weighted points of varying number; the shard and merge
  format must carry ragged point tables as it carries ragged cells now, and the batched evaluator must accept
  points (not only grid cells) as its batch axis.
- **M5b.0 / M5b**: the population fit reads merged likelihood files; for 10⁸ stars it will itself need to be
  sharded (map: per-shard sufficient statistics; reduce: sum), the same runner.
- **M8 (DR4)**: shards read slices of a large light-curve file (or its VDS master) by star range; the run file names
  the input by path and sha256.

## Log
- 2026-11-11: proposed (after the documentation refactor, M6).
- 2026-11-11: revised with your answers: Slurm arrays, no process pool (D1); resource policy (D10); H200 by
  default; experiments E0–E5; capacity in `cluster_resources.md`.
- 2026-11-12: E0 prepared: the `environment_report` task, stages with environment variables, the E0 run and its
  runbook; the run's graph passes end to end on the laptop's CPU.
- 2026-11-12: M5d.3 on CPU: `star_likelihood` (moved), masks in the solver, Woodbury and EM, `batched_evidence`
  (pack, class grids of many stars in one call), `analyse_set(batch=)`; equal to one star at a time to 1e-8 nats;
  8 stars on this laptop's CPU: 92 s batched vs 126 s one at a time.
- 2026-11-11: the submission layer on autoslurm's Python API (D9) replaces the old list of workarounds (D9 now);
  questions rewritten around autoslurm's version, deploying our code, inputs and caps.
- 2026-11-11: workflow rewritten with your answers: two layers (tasks without autoslurm; jobs on its API) and
  studies that declare runs as data (D1, D2); exact code snapshots per run shipped from the laptop instead of
  push/pull (D3); provenance from the snapshot (D4); one `gaia-seismo-jobs` command (D9); compared with
  substructure_lens.
- 2026-11-12: M5d.1 built; M5d.2 built and tested locally (fake sbatch). Run files are data, not committed;
  snapshots and the code id cover only `src/` and `pyproject.toml`; status reads our done markers first.
- 2026-11-12: autoslurm only (your call): `machine.py` and `snapshot.py` removed (they ran ssh and rsync
  themselves, and with autoslurm's two roots would have put code on ceph). Jobs run the installed checkout and
  check its commit (D3), the run travels in the bundle, `plan` is offline and prints the resource view, status
  comes from Slurm through autoslurm, a remote fetch waits for G1; G8 (offline preview) asked of autoslurm.
- 2026-11-12: autoslurm's MVP7 read (git releases and prepared environments: 7.1 sources and 7.1b status built,
  7.2 environments and 7.3 execution planned); G8 and S1–S5 written into
  `autoslurm/REFACTORING_DOCS/requirements-gaia-asteroseismology.md`. Your read-only status of rusty: checkout at
  `d21f04d`, venv over scicomp's nix Python, JAX 0.10.2 pip-installed in the venv, GPU support unverified.
- 2026-11-12: D3 revised (your call): one environment, always the latest commit; the code id is metadata
  (`--planned-code-id`), done markers ignore it, the merge records mixed versions; `plan` warns about unpushed
  code instead of refusing. S1 in autoslurm's requirements rewritten to "latest by default, recorded exactly",
  which matches MVP7.2's plan (not implemented yet: `asl software` has only `status`).
- 2026-11-12: autoslurm MVP7.2e (`asl software update`, single-checkout `git pull --ff-only`) wired into
  `gaia-seismo-jobs submit` and `resubmit` (`--no-update` to skip): failed or unknown pulls and changed
  dependencies stop before submitting; the pull's evidence goes into the run record.
- 2026-11-12: `gaia-seismo-jobs show` and `submit`/`resubmit --context --resources [--yes]` (your request): `plan`
  writes `context.md` from the study's docstring; the resource view is read from the bundle file (a resubmission
  shows only what it reruns); declining sends nothing, not even the pull.
- 2026-11-12: test jobs (E0, E1) on one A100 (`-p gpu -C a100`, 8 CPUs, 64G); H200s for production, after
  profiling on them (M5d.4). The Slurm account comes from the autoslurm profile (`slurm_account`), not the studies.
- 2026-11-12: tasks as typed functions and `gaia-seismo-task` a Typer app, one command per task (your call): bundles
  carry each option by name (`--batch 4 --solar-ln-step 0.02 …`), checked against the task's signature at plan;
  the base64 run (`--run-data`) is gone; done markers match a stage hash; typer added to the dependencies.
- 2026-11-13: E0 passed on rusty (Alexandre submitted; every stage done; numbers wait on the fetch, which is G1 for
  a remote profile). Getting there: the venv's pip-installed JAX was a CPU build (`env` stopped it, as designed);
  scicomp's `jax/0.11.0` module with a Python 3.13 venv over it fixed it. JAX unbounded, then moved with tinygp to
  the `jax` extra (pip cannot see the module's jaxlib and would install its own); run records relative to their
  directory. autoslurm gaps met on the way, for its agent: job scripts ignore `env_command` when `venv_path` is set
  (worked around: the module load in the venv's `activate`); the editable refresh builds without isolation, so the
  venv's own build plugins break it (two setuptools_scm), and pip's error is not shown.
- 2026-11-13: E0's numbers (summary fetched by hand to `data/runs/e0-gpu-smoke/summary/`; code `46c2a8a`, A100
  `workergpu052`, jax 0.11.0 with scicomp's self-built jaxlib, Python 3.13.13, float64 on). **Agreement:** 3 stars'
  class grids (1 + 985 + 306 cells), largest GPU–CPU difference of a cell's log likelihood **1.6e-12 nats** (limit
  1e-6). **Speed, untuned:** those 3 stars took 29.6 s on the GPU against 23.6 s on the node's 8 CPU cores, compile
  included; the pipeline (medium grid: median 6609 one-mode and 7671 solar-like cells per star) ran 8 stars in 2
  shards at **16.0 s per star** in the median (16.9 s at most, 128 s in all), all 8 `ok`. Not comparable yet with
  study 17's ~400 core-s per star (other cells, compile not separated): that is E2's job. **On ceph:** the summary is
  7 files, 0.16 MB. **To fix before E2:** the GPU memory figure (`peak_bytes_in_use` = 512 B) is read before any
  work, so it says nothing; read it after the agreement check and per shard, and record compile time apart.
- 2026-11-13: fixed: `environment-report` reads the GPU memory after its check and splits each device's seconds into
  compiling and the rest (JAX's `/jax/core/compile/` monitoring events); `pipeline-shard` records its compile
  seconds and the GPU memory peak in its done marker; `pipeline-summary --shards-stage` lists every shard. E1
  prepared: `studies/e1_shard_round_trip.py` (4 jobs, 7 tasks; 4 × 1 A100 ≤ 30 min, worst case 2.0 GPU-hours and
  19 CPU-hours; on ceph about 20 files, a few MB). Seen while reading the code, for E2: `batched_evidence` builds a
  new `jax.jit` closure per call, so every batch compiles again; E1's compile seconds will say how much that costs.
- 2026-11-13: E1 passed on rusty (code `8eaffec`; summary fetched by hand). 40/40 stars `ok`, 4 A100 shards of 10
  stars at study 17's default cells (12 300 one-mode, 34 803 solar-like per star): 204–274 s per shard, of which
  29–31 s compiling (one compiled call per shard: batch 10); **24.4 s per star** in the median (25.9 at most);
  GPU memory peak 0.4–0.5 GiB per shard (the device allows ~60 GB: batches can grow by two orders of magnitude);
  host memory 1.8 GB. In all 0.27 GPU-hours of the 2.0 requested. Against study 17 (laptop CPU, 228 s per star in
  one worker of ~1.7 cores): the same 40 stars with the same light curves (the regenerated truth equals study 17's
  to 1e-14), the same class for 40/40, νmax within 6.2e-4 dex, and class evidences within **1.6e-2 nats**. That
  last number is larger than E0's GPU–CPU 1e-12 and M5d.3's batched-vs-single 1e-8, so it comes from something
  else: the code changed since study 17 (`f3ed2b8`, M5d.3's masks in the solver; `da07403`), or the JAX version
  (0.11 here, the laptop's then). Open; a local rerun of two stars at `8eaffec` would separate the two. Not a
  blocker for E2 (classes and νmax agree), but it must be explained before the cost model fixes tolerances.
- 2026-11-13: the 1.6e-2 nats narrowed: only 3 of 40 stars moved by more than 1e-4 (median 6e-7), each by the same
  amount in all classes. Stars 5 and 13 rerun on the laptop at `8eaffec` reproduce study 17 to 1e-13 (single and
  batched): not the code. Not the outlier EM (0 iterations), not conditioning (fluxes perturbed by 1e-10 move the
  evidence by ≲1e-7; nuisance condition numbers 1e3–1e4). Candidate left: the light curves regenerated on the cluster
  (other numpy/scipy/celerite2 versions draw the signals). To settle: copy E1's `set/lightcurves.h5` from ceph and
  compare fluxes. Either way: sets compared across machines should travel as files (a `--lightcurves PATH` input).
- 2026-11-13: settled. E1's `set/lightcurves.h5` (copied from ceph) read on the laptop gives E1's evidences exactly, so the
  cluster's arithmetic is fine; the two files differ only by rounding (fluxes 1e-12 rel., errors 2e-15). The flux
  errors become σ 2.6e-4 apart through the reference flux: an error-weighted median (`reference_flux`), a step
  function that picks a neighbouring row when two rows straddle the half weight. Shifts common to all classes; no
  class changes. Whether to smooth it is a model question (lab notebook A17), not a compute one; regenerating sets on
  the cluster is fine.
- 2026-11-13: E2 prepared as study 18 (`studies/18_profiling.py`, tasks `profile-evidences`, `profile-summary` in
  `tasks/profiling.py`): 80 self-challenge stars; a batch sweep (B = 5, 10, 20, 40 at C = 64) and a chunk sweep
  (C = 32, 128, 256 at B = 10), each configuration an array task on its own A100 timing 2
  calls; a 16-core CPU node at B = 10 as the cluster's CPU baseline. Per call: seconds, compile seconds, rows,
  columns, cells; per configuration: GPU and host memory peaks. Worst case 7 GPU-hours (1 h per configuration),
  expected about 1.2. The second call of each configuration says whether `batched_evidence` compiles again.
- 2026-11-13: E2 widened (your review): E1's peak was 0.5 GiB of ~60 GB, and the first sweep stopped at 4× that. The
  chunk sweep is now C = 256, 1024, 4096, 16384 at B = 10 (4×–256× E1's B·C working set), plus one joint
  configuration B = 40, C = 1024 (64×) to check that memory scales with B·C; a call that runs out of device memory
  is recorded (`"oom": true`) instead of failing, so `afterok` still lets the summary run. 12 tasks, worst case 9
  GPU-hours, expected about 1.7. Note: cells are padded to the largest star of a call, so the shapes, and the
  compiled function, change from one call to the next; caching the compiled function alone would not avoid
  recompiling. Fixed cell buckets would (a candidate fix, if E2 shows compiling matters).
- 2026-11-13: concurrency policy revised (your call): no `%K` cap on arrays (E2's caps removed); at most 50 jobs per
  bundle (`MAX_JOBS`, checked in `bundle` and again in `submit`). D10 and `cluster_resources.md` updated.
- 2026-11-13: E2's first run (code `4006c29`): the 9 GPU configurations finished, the CPU baseline (B = 10 on 16
  cores) timed out at 1 h, so the summary was cancelled (autoslurm now cancels jobs whose dependency failed). Profiles
  fetched by hand (`data/runs/e2-profiling/stages/`). **`-C a100` mixed two GPUs:** 7 of 9 tasks landed on
  `workergpu037`/`067`, whose A100s are 20 GB MIG slices (14.6 GiB usable), 2 on A100 80 GB nodes (59.5 GiB; E0 and
  E1 ran on those too). Speeds across configurations are therefore confounded; what holds:
  - on a MIG slice every configuration gives 25–31 s per star (first call): the slice is saturated at E1's settings;
  - on an 80 GB A100, B = 20, C = 64 gave 11.5 s and B = 10, C = 256 gave 10.6 s per star (first call), about half of
    E1's 24 s at B = 10, C = 64 on the same kind of GPU;
  - GPU memory grows with the cells in flight, B·C, at about 0.7–1 MiB per cell (rows ≲ 400): 0.5 GiB at 320–640,
    1–2.5 GiB at 1280–2560, 7.2 GiB at 10 240; 40 960 and more ran out of memory on the slices. An 80 GB A100 should
    hold 60–80 thousand cells in flight;
  - every call compiles again, 25–34 s (cells are padded per call, so shapes change);
  - rows drive the cost: the second call of each configuration (stars sorted by rows; up to 400–480 rows against
    ~210) cost 1.5–2× the first.
  Fixed: `-C a100-80gb` in E0, E1 and E2; profiles and environment reports name the GPU (`device_kind`); a profile is
  rewritten after every call, so a timeout keeps what finished. To do: rerun E2 on 80 GB A100s (a new run name: the
  constraint is not in the stage hash, so the old done markers would skip it), a cheaper CPU baseline, fixed cell
  shapes against recompiling.
- 2026-11-13: our nodes (your call): A100 80 GB SXM4 and H100 80 GB PCIe GPUs, not the H200s; and the CPU nodes
  (genoa 432 × 96 cores, icelake 216 × 64, rome 640 × 128) as a second pool, roughly ten times the GPU fleet in
  aggregate at today's speeds. E2 rewritten as `e2-profiling-80gb`: the same GPU sweep on both GPUs (B = 10, 20, 40 at
  C = 256; C = 1024, 4096 at B = 10; B = 40, C = 1024), an H100 environment check the H100 stages wait on, and one
  whole node of each CPU type running the CPU path (`profile-workers`: one star per process, half the cores' worth,
  2 waves); a set of 160 stars.
- 2026-11-14: E2 (`e2-profiling-80gb`, code `f89d3c5`) done, after fixing the jobs' environment (below); summary in
  `data/runs/e2-profiling-80gb/summary/`. **GPUs** (A100-SXM4-80GB, H100 PCIe), study 17's default cells:
  - run-only time (compile removed) is **6–8 s per star at ~190–230 rows on both GPUs, for every B and C** (B = 10–40,
    C = 256–4096): the GPU is saturated from about 2.5 thousand cells in flight; the H100 PCIe is 0–20 % faster;
  - **padding drives the cost**: a call is padded to its largest star; B = 40's second call padded to 582 rows for a
    median of 268 and cost 17.8 s per star (A100), against 12–13 s for B = 10–20 padded to 399;
  - compiling: 23–41 s per call, every call (26 % of a B = 10 call, about 9 % at B = 40);
  - memory: 10 thousand cells at 582 rows peak at 10.7 GiB; 41 thousand cells run at ~220 rows but run out of memory
    at 399–582 rows (C = 4096 at B = 10, and B = 40 at C = 1024, on both GPUs). Memory grows with cells in flight and
    rows; keep cells in flight ≲ 10–20 thousand at ~500 rows.
  **CPU nodes** (one process per star, half the cores' worth of processes, one thread each), median ~230 rows:
  genoa (EPYC 9474F) 531 s per star, 251 stars per hour per node; icelake (Xeon 8362) 568 s, 138; rome (EPYC 7742)
  1369 s, 131. With one thread per process, half of each node sat idle: one process per core should roughly double
  these (to verify). A GPU star (~7.5 s) is worth about 70 genoa core-seconds' worth of stars per second: an A100 ≈
  0.7 genoa node at one process per core; an H100 node (8 GPUs) ≈ 6 genoa nodes. In aggregate the CPU fleet,
  at one process per core, is about 3.4 times the GPU fleet in stars per hour (lab notebook A17).
  **The jobs' environment** (2026-11-13): a venv does not remember modules, and E0/E1 had only worked because the
  submitting shell had them loaded. Jobs now load them through the autoslurm profile's `env_command`:
  `module load modules/2.5-20261027 python/3.13.13 cuda/13.3.0 && export XLA_FLAGS=--xla_gpu_cuda_data_dir=$CUDA_HOME`
  (scicomp's JAX is an extension of the Python module, and XLA finds libdevice only through that flag).
  Next: batches of similar rows with fixed shapes (row and cell buckets: removes most padding and the recompiling),
  CPU at one process per core, then the cost model (M5d.5) and the lab-notebook chapter of study 18.
