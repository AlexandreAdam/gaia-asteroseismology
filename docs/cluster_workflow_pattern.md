# A workflow pattern for research code on a Slurm cluster

A reference for how a research project runs its heavy work on a cluster through autoslurm, written from
gaia-asteroseismology (2026-11-11) and meant to become a best practice for autoslurm clients. It names what each
part owns, how a run is described, how code versions reach the cluster, and what comes back.

## The problem it solves
- Work is heavy and highly parallel (many independent items: stars, lenses, simulations), so it must run as
  arrays of short jobs on a cluster, not on the laptop.
- Versions drift: going back and forth to make sure the laptop's code was pushed and the cluster's checkout pulled
  is slow and error-prone, and a job may silently run code other than the one you think.
- Experiments become boilerplate: one builder script per experiment, each with dozens of command-line options
  that repeat constants already defined elsewhere and again in the job definitions.
- Data are large and live on the cluster; only small summaries should travel back, and plots are made on the
  laptop.

## The pattern in one picture

```
laptop                                           cluster
──────                                           ───────
study file ──► run file (data, committed)
                 │
jobs layer:      ├─ plan    → bundle + rendered scripts (nothing leaves the laptop)
(autoslurm API)  ├─ submit  → ship code snapshot ──────► code/<id>/   (exact tree, once)
                 │            submit bundle    ──────► array jobs: python -m <pkg>.tasks --run … --stage …
                 ├─ status  ◄── scheduler state + done markers
                 ├─ resubmit (failed indices only)
                 └─ fetch   ◄────────────────────────── results/<run>/summary/   (small)
figures from the summary                          results/<run>/<stage>/   (large, stays)
```

## Three layers

**1. Work (tasks), no autoslurm.** The science, as plain functions registered by name:

```python
@task("pipeline_shard")
def pipeline_shard(config: dict, index: int, count: int, output_dir: Path) -> None: ...
```

One installed entry point runs any task: `<pkg>-task --run RUN.json --stage NAME [--index I]` (the index defaults
to `SLURM_ARRAY_TASK_ID`). A task:
- reads its configuration from the run file, never from a long list of command-line options;
- writes only under its own output directory, through a temporary file and a rename;
- writes a `done.json` marker (code id, run hash, stage, index, host, device, time, memory) and skips an index
  whose marker is valid, so reruns are safe;
- exits nonzero on any failure; a reducer checks that every expected input is present and compatible and names
  what is missing.

Everything in this layer runs on the laptop too, one index at a time: the cluster adds parallelism, not logic.

**2. Jobs, the only code that imports autoslurm.** It turns a run into an autoslurm bundle and drives it through
autoslurm's public Python API (save, preview, submit, inspect, refresh, resolve paths). It never writes sbatch
scripts, parses terminal output or edits autoslurm's tracking files; the account, roots and environment come from
autoslurm's machine profile. It contains no science.

**3. Studies, on top.** A study is a short file that says what to compute and how to plot it:

```python
def run() -> Run:          # what to compute: stages, configs, array sizes, resources
def figures(summary_dir):  # how to plot it, from the fetched summary
```

## A run is data
`Run(name, stages)`; a `Stage` is a task name, its configuration (plain JSON), a count (the array size; 1 for a
single job), its resources (a plain dict of Slurm keys) and the stages it depends on. A typical run is
`shards (array) → merge → summarise`, plus a CPU `figures` stage when a figure needs the large data.

The run is written next to the run's local data (`data/runs/<run>/run.json`) and is not committed: runs are many
(every test and study), and each is regenerated from its study at its code id. It is the record of what was asked
and the jobs' only argument, so no parameter is repeated in a CLI, a constants module and a bundle. It maps to one autoslurm bundle:
one job per stage, `array` for counts above 1, `dependencies` from the stage graph, the run file and any real
input data in `input_args` (autoslurm checks they exist before submitting), outputs in `path_args`.

## Code on the cluster: an exact snapshot per run
Instead of a cluster checkout that has to be kept in step with the laptop:
- each run has a **code id**: the commit when the working tree is clean, or `commit+<hash of the diff>` for a
  development run from a dirty tree (allowed and labelled; the diff is kept with the run record, so trying
  something does not require a commit);
- the snapshot holds only what a task imports (the source and the package metadata), and only those paths count
  for the code id: editing notes or study scripts does not make a run dirty;
- `submit` first **ships** that tree to `project_root/code/<id>/` on the cluster, once (skipped if present), and
  the run file next to it (declared as a job input, so autoslurm checks it is there);
- jobs run from the snapshot (`working_directory: code/<id>/src`, `script: python -m <pkg>.tasks`), so they import
  exactly that code, with the dependencies of the prepared environment. A queued job keeps its code when a later
  run ships newer code; runs at different versions can share the queue;
- nothing pulls on the cluster and nothing has to be pushed first (pushing remains an ordinary habit);
- the environment is only touched when dependencies change: the snapshot carries a hash of the declared
  dependencies, and the first task stops with a clear message if the prepared environment does not match.
Every output records the code id, so every result traces to the exact tree that produced it, dirty runs included.

## Data: large stays, small comes back
- `results_root/<project>/<run>/<stage>/`: the large outputs; they stay on the cluster.
- `results_root/<project>/<run>/summary/`: small JSON or npz summaries, numbers, figures made on the cluster;
  `fetch` brings this back to the laptop (`data/runs/<run>/`, not committed).
- Plots are made on the laptop from the summary, unless they need the large data; then the run gets a CPU
  `figures` stage that writes them into the summary.

## One laptop command
| subcommand | what it does |
|---|---|
| `plan STUDY` | writes the run file, the bundle and the rendered scripts; nothing leaves the laptop |
| `submit RUN` | ships the code snapshot, then submits the bundle once; keeps the receipt in the run record |
| `status RUN` | per stage and index: done if its marker is there, else the scheduler's state (blocked when waiting on a failed dependency); once nothing is queued, an index without a marker has failed |
| `resubmit RUN` | a new bundle for the failed indices only and the stages depending on them; never re-submits a snapshot |
| `fetch RUN` | brings `summary/` back |
| `figures STUDY` | the study's `figures()` on the fetched summary |

Each run keeps a small record (run file, code id, bundle and receipt paths, submissions, fetch time), the hand-off
autoslurm asks clients to keep, so a fresh session finds a run without reconstructing paths.

## Testing without a cluster
The whole path runs against autoslurm's local profile with a fake `sbatch` that executes the generated scripts:
plan → submit → status → fetch → figures on a few CPU indices, a failed index found and resubmitted alone, two
runs at different code ids side by side, a dependency mismatch stopping a run at its first task. Only then a
first small run on the cluster.

## What belongs in autoslurm
Transport and scheduling are autoslurm's; the pattern needs from it:
- **ship a local directory** to a project-relative path on the selected machine, idempotently (code snapshots);
- **filtered retrieval** of one results subtree (the summaries);
- a **stage-graph helper** (array plus dependent jobs from a stage list);
- **resubmitting failed array indices** while keeping dependents intact.
Until autoslurm has each, the client keeps a small stopgap (rsync over the profile's host, a bundle built by hand,
a new bundle of the failed indices), removed when autoslurm provides it.

## Rules of thumb
- Science never imports the scheduler; the scheduler layer never contains science.
- An experiment is data (a run), not a program with its own command line.
- Code versions are exact trees identified by an id, shipped, not synchronised.
- Every output says which code, run, stage and index made it; reducers refuse mismatched inputs.
- Short jobs (an hour or two), sized from measured costs; arrays only after one task has been profiled.
- Large data stay where they were made; summaries travel; plots are made where the summary is.
