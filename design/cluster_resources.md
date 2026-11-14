# Cluster resources (rough capacity)

A rough sense of the nodes we use, to size jobs and arrays. Not a specification: check `sinfo` and the cluster's
documentation before relying on a number. Updated 2026-11-13 from your description and `sinfo -p gpu -o "%N %G %f"`.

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

## Usage policy while developing
- One node, one GPU, short jobs, until the profiles say what a run costs.
- Every heavy run states its cost (GPU-hours, memory, output size) before it is submitted (M5d cost model).
- Scale out with arrays; no cap on how many array tasks run at once (your call, 2026-11-13: common practice on
  rusty). The limit is on jobs: at most 50 Slurm submissions at a time (an array counts once), checked by
  `gaia-seismo-jobs plan` and `submit`.
- GPUs: `-C a100-80gb` and `-C h100-80gb` only (above); not the H200s. CPU nodes: `-C genoa`, `-C icelake`, `-C rome`.
- The Slurm account is the autoslurm profile's `slurm_account`; partitions and constraints are per study.
