# E0 runbook: the first run on the cluster

E0 checks the whole path once, on a few stars: the jobs layer submits through autoslurm, the code snapshot reaches
the cluster, JAX finds an H200 in 64-bit mode, the GPU gives the CPU's evidences, and a small batched pipeline run
comes back as a summary. Design: `design/M5d_compute.md` (E0); the run: `studies/e0_gpu_smoke.py`.

## Before (once)

**On the laptop**
- autoslurm's development version installed in the environment you run `gaia-seismo-jobs` from (it needs
  receipts, per-job environment and array inspection: MVP2–MVP4).
- An autoslurm machine profile for the cluster with `project_root` and `results_root` (any directories you can
  write; this project writes under `gaia-seismo/` in each) and the environment activation (`venv_path` or
  `env_command`). Passwordless SSH to the profile's host (autoslurm needs it too; our file transfers use rsync
  over it until autoslurm ships directories itself).
- This package installed (`pip install -e '.[dev]'`), so `gaia-seismo-jobs` exists.

**On the cluster** (the environment the profile activates)
- Python ≥ 3.11 with this package's dependencies and JAX for CUDA 12:
  `pip install -e <a checkout of this repository>` then `pip install -U "jax[cuda12]"`.
  Jobs import the shipped snapshot of `src/`, not this checkout; the checkout only provides the dependencies.
  When `pyproject.toml`'s dependencies change, the first task of a run stops and says so; reinstall then.
- autoslurm's helper at the matching development version (autoslurm's own installation steps).

## Run

```bash
gaia-seismo-jobs plan studies/e0_gpu_smoke.py --machine <profile>
```
Writes `data/runs/e0-gpu-smoke/run.json`, builds the code snapshot, saves the bundle. Nothing leaves the laptop.

```bash
gaia-seismo-jobs submit e0-gpu-smoke
```
Ships the snapshot (once per code id) and the run file, then submits five jobs: `env` (1 H200), `set` (CPU),
`shards` (array of 2, 1 H200 each), `merge` and `summary` (CPU), with dependencies. Expected cost: well under one
GPU-hour.

```bash
gaia-seismo-jobs status e0-gpu-smoke
gaia-seismo-jobs status e0-gpu-smoke --logs     # with log tails of failed indices
```
`DONE` means the index left its done marker; `BLOCKED`, waiting on a failed dependency. Once nothing is queued, an
index without a marker is listed as failed.

```bash
gaia-seismo-jobs fetch e0-gpu-smoke
gaia-seismo-jobs figures studies/e0_gpu_smoke.py
```
Prints what E0 settles: JAX's versions and devices, float64, the largest device–CPU difference of a cell's log
likelihood (expected ≈ 1e-10 nats; the run fails above 1e-6), seconds on the GPU and on the CPU, and the pipeline's
status and seconds per star.

## If something fails
| symptom | likely cause | what to do |
|---|---|---|
| `submit` refuses: required input or working directory unavailable | the snapshot or run file did not arrive | check SSH to the host; rerun `submit` (shipping is idempotent) |
| `env` fails: "no GPU" | the job did not land on a GPU node, or JAX is the CPU build | check the partition and constraint in `GPU` of the study; `pip install -U "jax[cuda12]"` |
| `env` fails: 64-bit mode off | an old snapshot | rerun `plan` and `submit` |
| `env` fails: device and CPU differ | a numerical problem on the GPU | keep the run; look at `environment.json` (fetch it by hand) |
| first task stops: dependencies differ | `pyproject.toml` changed since the environment was installed | reinstall the environment |
| `set`, `merge` or `summary` wait forever | the CPU partition of the profile's default is not the right one | add `"partition"` to `CPU` in the study |
| an index failed | anything | `status --logs`, fix, `resubmit e0-gpu-smoke` (failed indices and what follows them only) |

## After
The numbers go into the lab notebook's profiling chapter (M5d.4), with E2. The GPU path's first real cost is the
`seconds_per_star` of `summary.json` at the medium grid, against 228 s per star on one CPU worker (study 17).
