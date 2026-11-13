# A workflow pattern for research code on a Slurm cluster

A reference for how a research project runs its heavy work on a cluster through autoslurm, written from
gaia-asteroseismology (2026-11-11) and meant to become a best practice for autoslurm clients. It names what each
part owns, how a run is described, how code versions reach the cluster, and what comes back. Revised
2026-11-12: the client reaches the cluster only through autoslurm, and ships nothing itself.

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
study file ──► run file (data, not committed)        software_root/<pkg>/   checkout at a commit,
                 │                                                          installed by a person (later:
jobs layer:      ├─ plan    → bundle + resource view                        autoslurm's prepared releases)
(autoslurm API   │            (offline: nothing leaves the laptop)
 only; no ssh)   ├─ submit  → bundle (named args) ─────► array jobs: python -m <pkg>.tasks <task> --run … --batch 4 …
                 │                                         --stage … --planned-code-id <commit>
                 ├─ status  ◄── scheduler state (autoslurm inspection)
                 ├─ resubmit (failed indices only)
                 └─ fetch   ◄── autoslurm retrieval ──── results_root/<run>/summary/   (small)
figures from the summary                                 results_root/<run>/<stage>/   (large, stays)
```

## Three layers

**1. Work (tasks), no autoslurm.** The science, as typed functions registered by name:

```python
@task("pipeline-shard")
def pipeline_shard(ctx, lightcurves_stage: str = "", batch: int = 0, solar_ln_step: float | None = None): ...
```

One installed entry point (a Typer app) has one command per task, whose options are the function's:
`<pkg>-task pipeline-shard --run R --stage shards --count N --output-root DIR --batch 4 [--index I]` (the index
defaults to `SLURM_ARRAY_TASK_ID`; `--planned-code-id` records, as metadata, the commit it was planned at). A task:
- takes every setting as a named, typed option with a default (scalars; lists comma-separated; flags off by
  default), so a job's command line, and its bundle, say everything it was asked;
- writes only under its own output directory, through a temporary file and a rename;
- writes a `done.json` marker (code id, run hash, stage, index, host, device, time, memory) and skips an index
  whose marker is valid, so reruns are safe;
- exits nonzero on any failure; a reducer checks that every expected input is present and compatible and names
  what is missing.

Everything in this layer runs on the laptop too, one index at a time: the cluster adds parallelism, not logic.

**2. Jobs, the only code that imports autoslurm.** It turns a run into an autoslurm bundle and drives it through
autoslurm's public Python API (profile, save, preview, submit, inspect). It never opens a connection itself (no
ssh, rsync or scp), never writes sbatch scripts, parses terminal output or edits autoslurm's tracking files; the
account, roots and environment come from autoslurm's machine profile. It contains no science. Planning is
offline: autoslurm functions that resolve a remote profile probe the machine over SSH, so they are only called by
the commands a person runs (submit, status, fetch), never by plan.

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
(every test and study), and each is regenerated from its study at its code id. It is the local record of what was
asked; each setting is stated once, in the study. It maps to one autoslurm bundle: one job per stage, the task as
the script's subcommand, the stage's options one by one in `script_args` (checked against the task's signature
before the bundle is written, so a typo fails on the laptop), `array` for counts above 1, `dependencies` from the
stage graph, any real input data in `input_args` (autoslurm checks they exist before submitting), outputs in
`path_args`. The bundle JSON and the job script are readable as they are.

## Code on the cluster: one environment, the latest commit
- each run has a **code id**: the commit when the code paths (the source and the package metadata) are clean, or
  `commit+<hash of the diff>` for a development run; editing notes or study scripts does not make a run dirty;
- jobs run the package installed in the machine's environment: a checkout in the home directory (autoslurm's
  `software_root`, never the data filesystem), installed on the cluster's own modules by a person;
- `submit` pulls the checkout to the latest commit through the scheduler layer (a fast-forward `git pull` on the
  login host), stops if the pull fails, is uncertain, or changes the declared dependencies, and only then
  submits; jobs run whatever is installed. The
  commit the run was planned at travels as metadata and is recorded next to the commit that ran; nothing
  refuses to run on a difference. Planning warns when local code is uncommitted or unpushed;
- a done index stays done when the code moves on; a reducer accepts parts made at different commits and records
  them all, so a run that straddled an update says so in its outputs;
- the environment is only touched when dependencies change: the first task compares the checkout's declared
  dependencies with the installed ones and stops with a clear message if they differ;
- one checkout means a pull also changes the code of jobs still queued from an earlier run; they record it.
Every output records the code id, so every result traces to the code that produced it.

## Data: large stays, small comes back
- `results_root/<project>/<run>/<stage>/`: the large outputs; they stay on the cluster.
- `results_root/<project>/<run>/summary/`: small JSON or npz summaries, numbers, figures made on the cluster;
  `fetch` brings this back to the laptop (`data/runs/<run>/`, not committed).
- Plots are made on the laptop from the summary, unless they need the large data; then the run gets a CPU
  `figures` stage that writes them into the summary.

## One laptop command
| subcommand | what it does |
|---|---|
| `plan STUDY` | writes the run file and the bundle; prints the resource view (stages, arrays, resources per task, worst-case GPU- and CPU-hours); nothing leaves the laptop |
| `show RUN` | prints the run's context (the study's purpose and stages) and the resources read from the bundle file (tasks, GPUs/CPUs/memory/time per task, worst-case hours) |
| `submit RUN` | optionally prints the context and resources and asks; pulls the cluster's checkout, then submits the bundle once; keeps the pull's evidence and the receipt in the run record |
| `status RUN` | per stage and index: the scheduler's state through autoslurm (blocked when waiting on a failed dependency); once nothing is queued, an index not completed has failed |
| `resubmit RUN` | a new bundle for the failed indices only and the stages depending on them |
| `fetch RUN` | brings `summary/` back through autoslurm |
| `figures STUDY` | the study's `figures()` on the fetched summary |

Each run keeps a small record (run file, code id, bundle and receipt paths, submissions, fetch time), the hand-off
autoslurm asks clients to keep, so a fresh session finds a run without reconstructing paths.

## Testing without a cluster
The whole path runs against autoslurm's local profile with a fake `sbatch` that executes the generated scripts:
plan → submit → status → fetch → figures on a few CPU indices, a failed index found and resubmitted alone, a
dependency mismatch stopping a run at its first task, a job at the wrong code id stopping, and a remote profile
planned while the tests check that nothing started ssh, rsync or scp. Only then a first small run on the cluster.

## What belongs in autoslurm
Transport and scheduling are autoslurm's; the pattern needs from it:
- **prepared code releases** (a bundle names a git revision; autoslurm prepares it under `software_root`);
- **filtered retrieval** of one results subtree (the summaries);
- an **offline preview** of a bundle for a remote profile (rendered from the configured roots, no probe);
- a **stage-graph helper** (array plus dependent jobs from a stage list);
- **resubmitting failed array indices** while keeping dependents intact.
Until autoslurm has each, the client does without (a bundle built by hand, a new bundle of the failed indices) or a
person does the step; the client never opens its own connection to the cluster.

## Rules of thumb
- Science never imports the scheduler; the scheduler layer never contains science.
- An experiment is data (a run), not a program with its own command line.
- One environment, the latest code; every output records the commit that made it.
- The client reaches the cluster only through the scheduler layer; planning never touches it.
- Every output says which code, run, stage and index made it; reducers refuse mismatched inputs.
- Short jobs (an hour or two), sized from measured costs; arrays only after one task has been profiled.
- Large data stay where they were made; summaries travel; plots are made where the summary is.
