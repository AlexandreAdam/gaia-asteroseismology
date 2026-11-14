# Cluster resources (rough capacity)

A rough sense of the GPU nodes we can use, to size jobs and arrays. Not a specification: check `sinfo` and the
cluster's documentation before relying on a number. Updated 2026-11-11 from your description.

## GPU nodes

| GPU | GPU memory | GPUs / node | nodes | GPUs total | CPU (cores / node) | RAM / node | per GPU (cores, RAM) | Slurm selection |
|---|---|---|---|---|---|---|---|---|
| **H200** (production-size runs) | 144 GB | 8 | 24 | 192 | Emerald Rapids, 96 | 2 TB | 12, ~250 GB | `-p gpuxl -C h200` |
| H100 | 94 GB | 4 | 24 | 96 | Genoa, 96 | 1.5 TB | 24, ~375 GB | `-p gpuxl -C h100` |
| H100 | 80 GB | 8 | 18 | 144 | Ice Lake, 64 | 1 TB | 8, ~128 GB | `-C h100` (partition to confirm) |
| A100 (test and development jobs) | 40/80 GB | 4 | 36 | 144 | Ice Lake, 64 | 1 TB | 16, ~256 GB | `-p gpu -C a100` (E0, 2026-11-12); `-C a100-80gb`; MIG slices `-C a100-mig` |

All nodes are on InfiniBand. `-C h100` alone may match both H100 kinds; ask for the one you want.

## What this means for us
- **One GPU is the unit.** Our work is many independent stars, so a job is one GPU (or a few on one node)
  and scale comes from Slurm arrays, not from multi-node jobs. InfiniBand does not matter to us.
- **Memory is plentiful.** 144 GB per H200 holds large batches of stars × cells; the expected peak is the
  outlier EM's n×n diagonal per evaluation (n ≈ 200 rows: 320 kB in float64, times the batch).
- **CPU per GPU is modest on the H200 nodes** (12 cores): enough for reading light curves, padding and
  writing files, not for a CPU fallback. Request `--cpus-per-task` proportionally to the GPUs taken.
- **A100 MIG slices** are a cheap place for smoke tests and small profiling runs.
- **Short jobs** (≤ 1–2 h) get scheduled sooner; size shards so a task finishes well inside its time limit.

## Usage policy while developing
- One node, one GPU, short jobs, until the profiles say what a run costs.
- Every heavy run states its cost (GPU-hours, memory, output size) before it is submitted (M5d cost model).
- Scale out with arrays; no cap on how many array tasks run at once (your call, 2026-11-13: common practice on
  rusty). The limit is on jobs: at most 50 Slurm submissions at a time (an array counts once), checked by
  `gaia-seismo-jobs plan` and `submit`.
- A100s **80 GB** (`-p gpu -C a100-80gb`) for test and development jobs; H200s for production runs, after profiling on them.
  Not `-C a100` alone: it also matches `workergpu037` and `workergpu067`, whose A100s are split into 20 GB slices
  (`a100-mig`, 14.6 GiB usable by JAX); E2 landed there by chance (2026-11-13, `sinfo -p gpu -o "%N %G %f"`).
- The Slurm account is the autoslurm profile's `slurm_account`; partitions and constraints are per study.
