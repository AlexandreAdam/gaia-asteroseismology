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
  or validated on a cluster; its PLAN says real cluster validation is a separately authorised step). It has:
  arrays and dependencies, relative `input_args`/`path_args` resolved under `project_root`/`results_root`,
  per-job `environment` and `runtime_environment` (our G2), per-task status and logs for arrays (G5), exact
  receipts and rediscovery. It does not yet have: filtered result retrieval (G1, its optional MVP4), code
  provenance (G3), a map–reduce helper (G4), resubmitting failed tasks (G6). The requirements we sent are
  `autoslurm/REFACTORING_DOCS/requirements-gaia-asteroseismology.md`.

## Decisions (proposed)

**D1. One work unit: a shard, run as a Slurm array task.** The unit of work is a *shard*: (run spec, shard
index, number of shards) → a partial output directory. On the cluster each shard is one array task on one GPU
(or a few GPUs of one node), and parallelism comes from the array, not from a process pool inside the task.
Inside a task, the stars of the shard go through the batched GPU evaluator (D5) one batch after another.
Nothing scientific knows about Slurm; a thin adapter reads `SLURM_ARRAY_TASK_ID`. Locally, the same entry point
runs a shard in-process (on CPU, for tests and small runs); `analyse_set`'s process pool stays only for the
existing small studies and is not part of the new layer.

**D2. A run spec is a small JSON object, not a list of options.** `RunSpec` (plain types): what to analyse (a
light-curve file, or a self-challenge set by config and seed, regenerated in the shard), the pipeline
configuration (grid options, instrument, priors' population, class weights), the device and batch settings,
`n_shards`, the output directory. Its hash names the run and is written into every output. Studies build
specs; the entry points take the spec inline (`--spec-json`, as the cluster jobs do, D9) or a spec file (locally),
and a shard index.

**D3. Entry points** (installed, `pyproject.toml`), the interface promised to autoslurm, generalised from
"study" to "spec":
- `gaia-seismo-shard --spec-json SPEC [--shard I] --output-dir OUT` → `OUT/partial/shard_I/{estimates,likelihoods}.h5` + `done.json`
  (provenance: package commit and dirty flag, spec hash, host, device, seconds, memory peak). Idempotent:
  a shard with a valid `done.json` is skipped.
- `gaia-seismo-merge --spec-json SPEC --output-dir OUT` → checks that every shard is done with the same spec hash and commit, concatenates
  (estimates by row, likelihood tables by ragged append), writes `OUT/merged/`, and a `run.json` summary.
  Fails loudly naming the missing or inconsistent shards.
- `gaia-seismo-cost SPEC` → the cost model's estimate (D7) before anything runs.

**D4. Provenance on our side.** Every shard and the merge record the git commit and dirty flag themselves
(we do not wait for autoslurm's G3). A merge refuses shards from different commits unless told otherwise.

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
`seconds(device, rows, columns, cells, batch)`, `memory(...)`, `storage(cells)`; `estimate(spec)` gives
device-hours, peak memory per task, output size, and a suggested `n_shards` and Slurm request (time with a
margin, memory, GPU). Every heavy study prints its estimate before it runs and needs a flag above a budget
(the budget a setting, e.g. 2 hours locally).

**D8. Trade-offs** (M5d.5): Pareto plots of accuracy against cost for the grid resolutions, the compressions
and the integrators, on the same specs, to choose the configurations of M5b.0 and DR4.

**D9. The submission layer: our code builds autoslurm bundles and drives them through autoslurm's Python
API; the science never imports autoslurm.** This is the main piece of M5d (your call, 2026-11-11: autoslurm owns
the machine, the account, the roots and the environment; we own what runs and how it is checked). It follows
autoslurm's own client recipe (`autoslurm/agent/01_client_workflow.md`) and its reference client (an array of
shards plus a dependent reducer).

*The two sides.*
- **Science side** (no autoslurm import): the installed entry points `gaia-seismo-shard` and
  `gaia-seismo-merge` (D3). A shard reads `SLURM_ARRAY_TASK_ID` (or `--shard I` locally), writes only under its
  `--output-dir`, exits nonzero on any failure, and is idempotent. The merge validates every expected shard
  (present, same spec hash, same commit) and fails naming what is missing.
- **Submission side** (`compute/submission.py`, imports autoslurm lazily): turns a run into a bundle, previews,
  submits, inspects, resubmits and fetches, all through autoslurm's public functions (`save_bundle`,
  `preview_bundle`, `submit_jobs`, `inspect_bundle`, `refresh_submission`, `resolve_results_path`). We never
  write sbatch scripts, never parse terminal output, never edit autoslurm's tracking files.

*One run = one bundle of two jobs.*
```json
{
  "shards": {
    "script": "gaia-seismo-shard",
    "script_args": {"spec-json": "<the spec, inline>", "output_dir": "gaia-seismo/<run>"},
    "slurm": {"array": "0-63%8", "partition": "gpuxl", "constraint": "h200", "gres": "gpu:1",
              "cpus_per_task": 12, "mem": "200G", "time": "02:00:00"},
    "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "JAX_ENABLE_X64": "1"},
    "runtime_environment": {"OMP_NUM_THREADS": "SLURM_CPUS_PER_TASK"}
  },
  "merge": {
    "script": "gaia-seismo-merge", "dependencies": ["shards"],
    "script_args": {"spec-json": "<the same spec>", "output_dir": "gaia-seismo/<run>"},
    "path_args": ["output_dir"],
    "slurm": {"partition": "<a CPU partition>", "cpus_per_task": 4, "mem": "32G", "time": "00:30:00"}
  }
}
```
(Slurm keys are written as `#SBATCH --key=value`; the account and roots come from autoslurm's machine profile,
so they never appear in our code. Exact keys and the CPU partition to be confirmed in M5d.2's first preview.)

*The spec travels inside the bundle.* autoslurm does not stage inputs, so the spec is passed inline
(`--spec-json`), not as a file to copy: the saved bundle is then the complete record of what was asked, and the
shard re-hashes the spec it received. Self-challenge sets are regenerated from their seed inside each shard,
so they need no input at all. Real light-curve files are declared in `input_args` (relative to the cluster
project root, checked by autoslurm before submission; putting them there is a separate, manual step).

*The code that runs is checked, not assumed.* Compute jobs run the package installed in autoslurm's prepared
environment (no git or installs in jobs). The spec carries the commit we submit from (`expected_commit`,
refused if the local tree is dirty unless forced); each shard compares it with the commit of the package it
imports and exits at once if they differ (a stale checkout on the cluster costs seconds, not GPU-hours).
Updating the cluster's checkout is a deploy step outside the jobs (Q2).

*The run's life, as one command* `gaia-seismo-run` (our CLI, on the workstation):
| subcommand | what it does | autoslurm calls |
|---|---|---|
| `plan SPEC` | cost estimate (D7), shard count and Slurm request, the bundle, the rendered scripts; submits nothing | `save_bundle`, `preview_bundle` |
| `submit RUN` | submits the planned bundle once; writes the receipt path into the run record | `submit_jobs` |
| `status RUN` | per-shard scheduler state + our own `done.json` markers; which shards failed and why (log tails) | `inspect_bundle`, `refresh_submission`, `path_exists` |
| `resubmit RUN` | a *new* bundle for the failed shard indices only (`array: "3,17,40"`) plus a new merge; never re-submits a snapshot | `save_bundle`, `submit_jobs` |
| `fetch RUN` | copies `merged/` and the small files back (rsync over the profile's host until autoslurm's filtered retrieval, MVP4) | `resolve_results_path` |

*Run records.* Each run has a small JSON record here (`runs/<run>.json`: spec, spec hash, commit, cost
estimate, bundle and receipt paths, submissions and resubmissions, fetch time), the hand-off autoslurm's recipe
asks clients to keep. It lets a fresh session find a run without reconstructing paths.

*Testing without a cluster.* The whole path runs locally against autoslurm's local profile with a fake
`sbatch` that executes the generated scripts (as autoslurm's own integration tests do): plan → submit →
status → merge → fetch on 4 CPU shards of study 17. Then one real E1 run, with your go.

*What we wait for in autoslurm, and what we do meanwhile*: G1 retrieval (rsync in `fetch`), G3 provenance (ours,
D4), G4 map–reduce (two jobs with a dependency, above), G6 resubmission (a new bundle of failed indices). Each
stopgap is one function in `compute/submission.py`, removed when autoslurm provides it.

**D10. Resource policy** (your call, 2026-11-11). H200 (`-p gpuxl -C h200`) by default. While developing: one
node and one GPU per task, jobs of one to a couple of hours (they schedule sooner), arrays only once a one-GPU
run has been profiled, and a cap on concurrent tasks (`--array=0-N%K`). The cost model sizes shards so a task
finishes well inside its time limit (target ≤ 1 h of work in a 2 h request) and requests CPU and memory in
proportion to the GPUs taken (12 cores and ~250 GB per H200).

## Experiments on the cluster, in order
Each step is small, and its result sizes the next. GPU-hours are upper bounds for the requests; the cost
model replaces them with measured numbers after E2.

| # | experiment | resources | what it settles |
|---|---|---|---|
| E0 | **Environment smoke test**: JAX sees the GPU, float64 on, one star's evidences match the CPU result to 1e-8 | 1 A100 MIG slice or 1 H200, 15 min | the prepared environment works; GPU and CPU agree |
| E1 | **Shard round trip**: study 17's 40 stars as 4 array tasks + merge, through autoslurm | 4 × 1 H200, ≤ 30 min each | the runner, provenance, merge, retrieval (M5d.2) |
| E2 | **Profiling sweep** (study 18): one GPU, star batch × cell chunk × row bucket × columns × outliers on/off; time, compile time, memory peak | 1 H200, 1–2 h; repeated on 1 H100 and 1 A100 (1 h each) | throughput per GPU; the batch and chunk sizes; the cost model's coefficients (M5d.4–5) |
| E3 | **One full shard at production settings**: as many stars as fit in 1 h of work | 1 H200, 2 h request | stars per GPU-hour at the chosen settings; stability over a long task |
| E4 | **Trade-offs** (study 19): grid resolutions, compressions, integrators on the same few hundred stars | array of ≤ 8 × 1 H200, ≤ 2 h each | the configuration for M5b.0 (M5d.6) |
| E5 | **M5b.0's input**: a few thousand self-challenge stars at the chosen configuration | array sized by the cost model, ≤ 8 concurrent, ≤ 2 h tasks | the first population fit end to end |

E0 and E1 need M5d.1–M5d.2 and the GPU path of M5d.3 only far enough to run (no tuning); E2 is what tunes it.
Nothing beyond E3 runs before the cost model gives its estimate.

## Where the code goes
- `src/gaia_asteroseismology/compute/` (new, after `validation/` in the layering): `run_spec.py` (RunSpec,
  hashing, commit), `shards.py` (shard function, merge, provenance), `entry_points.py` (`gaia-seismo-shard`,
  `-merge`, `-cost`), `cost_model.py`, `submission.py` (D9: bundles, `gaia-seismo-run` and the stopgaps; the
  only module that imports autoslurm, lazily, so the package does not depend on it).
- `runs/`: the run records (small JSON, committed: they are the provenance of the results in the notebook).
- `star_inference/`: the batched evaluator and the `StarData` pytree (D5), in the module the B4 review named
  (`star_likelihood`), plus bucketing and padding helpers.
- `studies/18_profiling.py` (D6), `studies/19_cost_tradeoffs.py` (D8).

## Tasks
- [ ] M5d.0 This design reviewed; questions Q1–Q5 answered.
- [ ] M5d.1 Run specs and shards: `RunSpec`, `gaia-seismo-shard`, `gaia-seismo-merge`, provenance,
  idempotent shards. Done when study 17's set runs as 4 shards (run in-process here) + merge and the merged
  files equal a single `run_pipeline` call (same evidences to 1e-10), and a missing or mismatched shard fails
  the merge.
- [ ] M5d.2 The submission layer (D9): run spec → bundle (shards array + merge), `gaia-seismo-run plan /
  submit / status / resubmit / fetch`, run records, the commit check in shards. Done when, locally with
  autoslurm's local profile and a fake `sbatch`, study 17's set goes plan → submit → status → merge → fetch on
  4 CPU shards, a failed shard is found and resubmitted alone, and a stale commit stops a shard at once; then
  (with your go) E0 and E1 on the cluster.
- [ ] M5d.3 The batched per-star step (D5): move the likelihood entry point and `StarData` first; then the
  pytree with padding (exactness test), padded cells, `vmap` over cells and stars, batch sizes from memory.
  Done when padded and unpadded evidences agree to 1e-8 nats, studies 13/17 reproduce, and a batch of stars
  runs on a GPU node.
- [ ] M5d.4 Profiling study (D6), CPU and GPU, reported in the lab notebook.
- [ ] M5d.5 The cost model (D7) and `gaia-seismo-cost`; heavy studies state their cost and need a flag above
  the budget.
- [ ] M5d.6 Trade-off study (D8), reported in the lab notebook; it chooses M5b.0's configuration.

M5d.1 and M5d.3 are independent (different modules) and can run in parallel; M5d.2 needs M5d.1; M5d.4 needs
M5d.3 (and M5d.2 for the GPU runs); M5d.5 needs M5d.4; M5d.6 needs M5d.5.

## Questions for you
- **Q1. autoslurm's version**: the layer needs the development version (receipts, per-job environment, array
  inspection: MVP2–MVP3). Will it be the one installed on your workstation and the cluster's helper when we
  start E0? (Its own PLAN keeps cluster validation as a separately authorised step.)
- **Q2. Deploying our code**: jobs never pull or install. How should the cluster's checkout of this package be
  updated to the commit we submit from: by you (`git pull` on the cluster, editable install in the prepared
  environment), or by a `gaia-seismo-run deploy` that does it over SSH on the login node? The shards' commit
  check catches a mismatch either way.
- **Q3. Real light-curve files**: copied to the cluster's project root by you, or by a `gaia-seismo-run stage`
  helper (rsync)? Not needed until the DR3 fixture / DR4.
- **Q4. Caps while developing**: a GPU-hour cap per run above which `submit` needs a flag (I suggest 20) and the
  concurrent-task cap (`%8`, one node's worth).
- **Q5. Order with M6.5**: D5 includes two refactors of the B4/B5 reviews; the other M6.5 refactors are
  independent: before M5d, after, or not now?

## Forward constraints
- **M5c (importance sampling)**: per-star outputs become weighted points of varying number; the shard and merge
  format must carry ragged point tables as it carries ragged cells now, and the batched evaluator must accept
  points (not only grid cells) as its batch axis.
- **M5b.0 / M5b**: the population fit reads merged likelihood files; for 10⁸ stars it will itself need to be
  sharded (map: per-shard sufficient statistics; reduce: sum), the same runner.
- **M8 (DR4)**: shards read slices of a large light-curve file (or its VDS master) by star range; the spec names
  the input by path and sha256.

## Log
- 2026-11-11: proposed (after the documentation refactor, M6).
- 2026-11-11: revised with your answers: Slurm arrays, no process pool (D1); resource policy (D10); H200 by
  default; experiments E0–E5; capacity in `cluster_resources.md`.
- 2026-11-11: the submission layer on autoslurm's Python API (D9) replaces the old list of workarounds (D9 now);
  questions rewritten around autoslurm's version, deploying our code, inputs and caps.
