# Cluster resources (rough capacity)

A rough sense of the nodes we use, to size jobs and arrays. Not a specification: check `sinfo` and the cluster's
documentation before relying on a number. Two Flatiron clusters: **rusty** (updated 2026-11-13 from your description and
`sinfo -p gpu -o "%N %G %f"`) and **popeye** (added 2026-11-23 from your table; not yet used, not yet checked with
`sinfo`). Using both at once, and reaching them from home through Flatiron's gateway, is autoslurm's design MULTI.1
(proposed; `autoslurm/REFACTORING_DOCS/design/MULTI_1_two_clusters_and_remote_access.md`).

## At a glance

| cluster | CPU cores (our node types) | GPUs |
|---|---|---|
| rusty | ≈ 137 000 (genoa 41 472, icelake 13 824, rome 81 920) | 136 A100 80 GB, 136 H100 80 GB |
| popeye | ≈ 41 500 (skylake 6 912, cascadelake 20 736, icelake 13 824), plus one 96-core 3 TB node | 16 V100 32 GB, 6 A100 40 GB |

The CPUs outnumber the GPUs by far on both: a task that runs well on CPU cores has some 180 000 of them, against ~270
large GPUs. Which pool a task belongs on is measured, not assumed (the cost model, M5d.5; for the grid evaluator, the
CPU and GPU benchmark of 2026-11-23).

# rusty

**Our nodes (your call, 2026-11-13):** the A100 80 GB SXM4 and H100 80 GB PCIe GPU nodes of the `gpu` partition, and
the genoa, icelake and rome CPU nodes. Not the H200s (`gpuxl`), nor the MIG slices, the H100 SXM5 or the RTX
Blackwell nodes. A deluge of stars is split between the GPU and the CPU pools, by the cost model (M5d.5).

## GPU nodes

| GPU | GPU memory (JAX can use) | GPUs / node | nodes | GPUs | CPU (cores / node) | RAM / node | Slurm selection |
|---|---|---|---|---|---|---|---|
| **A100 80 GB SXM4** | 80 GB (59.5 GiB) | 4 | 34 (`workergpu038`–`072` but `067`) | 136 | Ice Lake, 64 | 1 TB | `-p gpu -C a100-80gb` |
| **H100 80 GB PCIe** | 80 GB | 8 | 17 with the feature (`workergpu151`–`169`); `170` has none | 136 | Ice Lake, 64 | 1 TB | `-p gpu -C h100-80gb` |

Avoid: `-C a100` alone also matches `workergpu037` and `067`, whose A100s are split into 20 GB MIG slices (14.6 GiB usable;
E2's first run landed there); `-C h100` alone also matches the H100 SXM5 nodes (`workergpu201`–`224`). All on
InfiniBand.

## CPU nodes

| type | nodes | cores / node | RAM / node | Slurm selection |
|---|---|---|---|---|
| genoa | 432 | 96 | 1.5 TB | `-C genoa` |
| icelake | 216 | 64 | 1 TB | `-C icelake` |
| rome | 640 | 128 | 1 TB | `-C rome` |

All on InfiniBand. The CPU path runs one star per process (about 1.7 cores each, JAX's intra-op threads off), so a
whole node runs half its cores' worth of stars at a time.

## Partitions, per-user limits and what we are charged (2026-11-28)

Slurm charges what a job holds (cores × time, GPUs × time), not what it uses. The partition decides what a job holds:

| partition | nodes | per user (QOS) | for |
|---|---|---|---|
| `genx` | **shared**: a task holds the cores it asks for | 256 cores, 4 TB memory, 50 running jobs | CPU tasks smaller than a node (our 1-core fits, summaries) |
| `gen` (the default) | **whole nodes** | — | tasks that fill a node |
| `cca`, `ccb`, `ccm`, `ccq`, … (centre) | **whole nodes** | 3840 cores, 45 nodes, 50 running jobs | tasks that fill a node |
| `gpu` | shared, per GPU | 16 GPUs, 288 cores, 4 TB memory, 16 running jobs | our GPU tasks (`-C a100-80gb`/`h100-80gb`) |

Every QOS also caps submitted jobs at 500 per user, **array tasks counted one by one** (study 77's first submission hit
it). From `sacctmgr -n show qos format=name,maxtrespu,maxjobspu,maxsubmitpu`.

The lesson (2026-11-28): studies 77 and 78 asked for 1 core per task without naming a partition, so their tasks went to
`gen` and each held a whole node (`squeue` showed 64 and 128 CPUs for 1-CPU tasks): two running tasks held 192 cores,
some 550 core-hours were charged for ~5 core-hours of work, and the rest of the arrays waited on
`QOSMaxCpuPerUserLimit`. In `genx` the same arrays run 50 at a time and are charged 1 core each. `gaia-seismo-jobs`
now warns at plan time about any CPU task smaller than a node outside `genx` (`jobs.bundles.SHARED_PARTITIONS`).

## What this means for us
- **One GPU is the unit.** Our work is many independent stars, so a job is one GPU (or a few on one node)
  and scale comes from Slurm arrays, not from multi-node jobs. InfiniBand does not matter to us.
- **GPU memory grows with the cells in flight** (stars per call × cells per step): about 0.7–1 MiB per cell at ~400
  rows (E2), so an 80 GB GPU holds some 60–80 thousand cells at once.
- **Two pools.** Untuned (E1, E2, study 17), an 80 GB A100 does about 330 stars per hour and a genoa node about 860;
  the CPU fleet is roughly ten times the GPU fleet in aggregate. GPU tuning will narrow that; E2 measures both.
- **CPU per GPU** is 16 cores (A100 nodes) or 8 (H100 nodes): enough for reading, padding and writing; request
  `--cpus-per-task` in proportion to the GPUs taken.
- **Short jobs** (≤ 1–2 h) get scheduled sooner; size shards so a task finishes well inside its time limit.

# popeye

Not yet used. Your table (2026-11-23); partitions other than `mem`, the account, limits, modules and whether it shares
a file system with rusty are **to check** before the first run there.

| type | nodes | cores / node | RAM / node | GPUs / node | Slurm selection |
|---|---|---|---|---|---|
| skylake | 144 | 48 | 768 GB | — | `-C skylake` |
| cascadelake | 432 | 48 | 768 GB | — | `-C cascadelake` |
| icelake | 216 | 64 | 1 TB | — | `-C icelake` |
| cooperlake | 1 | 96 | 3 TB | — | `-p mem` |
| skylake + V100 | 4 | 48 | 768 GB | 4 × V100 32 GB | `-C v100` |
| A100 | 1 | 64 | 1 TB | 6 × A100 40 GB | `-C a100` |

The icelake row has exactly rusty's icelake numbers (216 nodes, 64 cores, 1 TB): to confirm it is popeye's own and not the same listing.

All on InfiniBand. Its GPUs are few and older (V100) or smaller (A100 40 GB): popeye is a CPU pool for us. Note that
`-C icelake` and `-C a100` are also rusty constraint names, with different hardware behind `a100` (40 GB here, 80 GB
or MIG slices on rusty): a study's resources must name the cluster as well as the constraint.

# Both

## Usage policy while developing
- **Optimal use first**: request what a task is measured to use (cores, memory, time), small CPU tasks in `genx`,
  GPU tasks with one GPU and one CPU unless measured otherwise (partitions above).
- One node, one GPU, short jobs, until the profiles say what a run costs.
- Every heavy run states its cost (GPU-hours, memory, output size) before it is submitted (M5d cost model).
- Scale out with arrays; no cap on how many array tasks run at once (your call, 2026-11-13: common practice on
  rusty). The limit is on jobs: at most 50 Slurm submissions at a time (an array counts once), checked by
  `gaia-seismo-jobs plan` and `submit`.
- rusty GPUs: `-C a100-80gb` and `-C h100-80gb` only (above); not the H200s. rusty CPU nodes: `-C genoa`, `-C icelake`,
  `-C rome`. popeye: its CPU nodes (above), once its profile and environment are set up.
- The 50-job limit is assumed to hold per cluster (to check for popeye).
- **Working from home**: one more SSH hop, through Flatiron's gateway, before rusty or popeye; at the office, direct.
  MULTI.1 proposes to keep that in your SSH config (same aliases in both places), so plans, runs and commands do not
  change with the place.
- The Slurm account is the autoslurm profile's `slurm_account`; partitions and constraints are per study.
