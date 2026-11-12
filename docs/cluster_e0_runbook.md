# E0 runbook: the first run on the cluster

E0 checks the whole path once, on a few stars: the jobs layer submits through autoslurm, the code snapshot reaches
the cluster, JAX finds an H200 in 64-bit mode, the GPU gives the CPU's evidences, and a small batched pipeline run
comes back as a summary. Design: `design/M5d_compute.md` (E0); the run: `studies/e0_gpu_smoke.py`.

**Who does what.** Claude Code builds the run and its bundle (`gaia-seismo-jobs plan`, which sends nothing) and
writes the resource view below. Alexandre does everything that reaches the cluster: the environment, `submit`,
`status`, `resubmit` and `fetch` (CLAUDE.md, "The cluster"; Flatiron's rules for LLM agents).

## What E0 asks for

| stage | what it does | array | partition / constraint | GPUs | CPUs | memory | time | depends on |
|---|---|---|---|---|---|---|---|---|
| `env` | JAX's versions and devices, 64-bit mode; class grids of 3 stars on the GPU and on the CPU, their largest difference (stops the run above 1e-6 nats) | 1 | `gpuxl` / `h200` | 1 | 12 | 100G | 30 min | — |
| `set` | a self-challenge set of 8 stars | 1 | default | 0 | 4 | 16G | 15 min | — |
| `shards` | the pipeline on 4 stars per index, batched in one compiled call | 2 | `gpuxl` / `h200` | 1 | 12 | 100G | 30 min | `set`, `env` |
| `merge` | the shards into one estimates file and one likelihood file | 1 | default | 0 | 4 | 16G | 15 min | `shards` |
| `summary` | what comes back: estimates, truth, `environment.json`, `summary.json` | 1 | default | 0 | 4 | 16G | 15 min | `merge`, `set`, `env` |

- **Worst case** (every job uses its whole time limit): **1.5 GPU-hours** (3 H200 jobs × 30 min) and **21
  CPU-hours** (18 on the GPU jobs, 3 on the CPU jobs). Expected: a few minutes per job.
- **On ceph** (`results_root/gaia-seismo/e0-gpu-smoke/`, from the task code; not measured yet): about 25
  files in 5 stage directories. Each stage writes small HDF5 files (light curves, truth, estimates, likelihoods)
  and JSON files (environment, summary, one `done/<index>.json` per index); the `set` stage also keeps its
  exchange files in `set/exchange/`. Total expected well under 100 MB for 8 stars; the first run gives the real
  number.
- **In the home directory** (`project_root/gaia-seismo/`): the code snapshot (`code/<code id>/`, a copy of `src/`
  and `pyproject.toml`, under 1 MB) and the run file (`runs/e0-gpu-smoke/run.json`).
- `gaia-seismo-jobs plan` writes the bundle with these numbers; check them there before submitting.

## Before (once)

**On the laptop**
- autoslurm's development version installed in the environment you run `gaia-seismo-jobs` from (it needs
  receipts, per-job environment and array inspection: MVP2–MVP4).
- An autoslurm machine profile for the cluster:
  - `project_root` in your home directory's projects folder: code, snapshots, run files and the Python
    environment go there;
  - `results_root` on ceph: data only, never code, environments or caches;
  - the environment activation in `env_command`: scicomp's modules, then the virtual environment below.

  This project writes under `gaia-seismo/` in each root. You need passwordless SSH to the profile's host: autoslurm
  needs it, and `submit` and `fetch` copy files with rsync over it until autoslurm ships directories itself
  (G1, G7).
- This package installed (`pip install -e '.[dev]'`), so `gaia-seismo-jobs` exists.

**On the cluster** (yours; scicomp's packages, never installed over)
- Load scicomp's modules for Python (≥ 3.11) and for JAX with CUDA. Take the names and versions from `module avail`;
  the same module lines go into the profile's `env_command`.
- Create a virtual environment in the home directory that sees the modules' packages
  (`python -m venv --system-site-packages ~/…/gaia-seismo-env`), and put a checkout of this repository under
  `project_root`.
- First a dry run: `pip install --dry-run -e <checkout>`. It should list only packages scicomp does not provide
  (celerite2, finufft, gaiaunlimited, tinygp, …). If it would replace a module's package (jax, jaxlib, numpy, scipy,
  h5py, astropy), stop: the requirement in `pyproject.toml` is too strict, and loosening it is a code change
  (planned like any other). Otherwise run `pip install -e <checkout>`.
- Jobs import the shipped snapshot of `src/`, not this checkout; the checkout only provides the dependencies.
  When `pyproject.toml`'s dependencies change, the first task of a run stops and says so; reinstall then (dry run
  first).
- autoslurm's helper at the matching development version (autoslurm's own installation steps).

## Run

Claude Code runs this step (or you do):
```bash
gaia-seismo-jobs plan studies/e0_gpu_smoke.py --machine <profile>
```
Writes `data/runs/e0-gpu-smoke/run.json`, builds the code snapshot, saves the bundle. Nothing leaves the laptop.

Only Alexandre runs the following commands, after checking the resource view:
```bash
gaia-seismo-jobs submit e0-gpu-smoke
```
Ships the snapshot (once per code id) to the home directory and the run file, then submits the five jobs of the
table, with their dependencies.

```bash
gaia-seismo-jobs status e0-gpu-smoke
gaia-seismo-jobs status e0-gpu-smoke --logs     # with log tails of failed indices
```
`DONE` means the index left its done marker; `BLOCKED`, waiting on a failed dependency. Once nothing is queued, an
index without a marker is listed as failed. `status` lists the done markers once per call; there's no need to
poll it in a loop.

```bash
gaia-seismo-jobs fetch e0-gpu-smoke
```
Brings `summary/` back to `data/runs/e0-gpu-smoke/summary/`. From there, on the laptop (no cluster access):
```bash
gaia-seismo-jobs figures studies/e0_gpu_smoke.py
```
Prints what E0 settles: JAX's versions and devices, float64, the largest device–CPU difference of a cell's log
likelihood (expected ≈ 1e-10 nats; the run fails above 1e-6), seconds on the GPU and on the CPU, and the pipeline's
status and seconds per star.

## If something fails
Every fix that touches the cluster is Alexandre's. Claude Code reads the logs and outputs once they are fetched,
and proposes fixes to the code or the study.

| symptom | likely cause | what to do |
|---|---|---|
| `submit` refuses: required input or working directory unavailable | the snapshot or run file did not arrive | check SSH to the host; rerun `submit` (shipping is idempotent) |
| `env` fails: "no GPU" | the job did not land on a GPU node, or the JAX loaded is a CPU build | check the partition and constraint in `GPU` of the study; check that `env_command` loads scicomp's CUDA JAX module |
| `env` fails: 64-bit mode off | an old snapshot | rerun `plan` and `submit` |
| `env` fails: device and CPU differ | a numerical problem on the GPU | keep the run; fetch `env/environment.json` by hand and share it |
| first task stops: dependencies differ | `pyproject.toml` changed since the environment was installed | dry run, then reinstall (never over a module's package) |
| `set`, `merge` or `summary` wait forever | the CPU partition of the profile's default is not the right one | add `"partition"` to `CPU` in the study, `plan` again |
| an index failed | anything | `status --logs`, then fix the cause before `resubmit e0-gpu-smoke` (failed indices and what follows them only); never resubmit an unchanged failure |

## After
The numbers go into the lab notebook's profiling chapter (M5d.4), with E2, together with the measured sizes on ceph
(they replace the estimate above). The GPU path's first real cost is the `seconds_per_star` of `summary.json` at
the medium grid, against 228 s per star on one CPU worker (study 17).
