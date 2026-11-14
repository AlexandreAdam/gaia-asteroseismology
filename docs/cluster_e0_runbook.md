# E0 runbook: the first run on the cluster

E0 checks the whole path once, on a few stars: the jobs layer submits through autoslurm, the jobs run the
installed checkout, JAX finds an A100 in 64-bit mode, the GPU gives the CPU's evidences, and a small batched pipeline run
comes back as a summary. Design: `design/M5d_compute.md` (E0); the run: `studies/e0_gpu_smoke.py`.

**Who does what.** Claude Code builds the run and its bundle (`gaia-seismo-jobs plan`: offline, it reads the
autoslurm profile from the local configuration and contacts nothing) and writes the resource view below. Alexandre does everything that reaches the cluster: the environment, `submit`,
`status`, `resubmit` and `fetch` (CLAUDE.md, "The cluster"; Flatiron's rules for LLM agents).

## What E0 asks for

| stage | what it does | array | partition / constraint | GPUs | CPUs | memory | time | depends on |
|---|---|---|---|---|---|---|---|---|
| `env` | JAX's versions and devices, 64-bit mode; class grids of 3 stars on the GPU and on the CPU, their largest difference (stops the run above 1e-6 nats) | 1 | `gpu` / `a100` | 1 | 8 | 64G | 30 min | — |
| `set` | a self-challenge set of 8 stars | 1 | default | 0 | 4 | 16G | 15 min | — |
| `shards` | the pipeline on 4 stars per index, batched in one compiled call | 2 | `gpu` / `a100` | 1 | 8 | 64G | 30 min | `set`, `env` |
| `merge` | the shards into one estimates file and one likelihood file | 1 | default | 0 | 4 | 16G | 15 min | `shards` |
| `summary` | what comes back: estimates, truth, `environment.json`, `summary.json` | 1 | default | 0 | 4 | 16G | 15 min | `merge`, `set`, `env` |

- **Worst case** (every job uses its whole time limit): **1.5 GPU-hours** (3 A100 jobs × 30 min) and **15
  CPU-hours** (12 on the GPU jobs, 3 on the CPU jobs). Expected: a few minutes per job.
- **On ceph** (`results_root/gaia-seismo/e0-gpu-smoke/`, from the task code; not measured yet): about 25
  files in 5 stage directories. Each stage writes small HDF5 files (light curves, truth, estimates, likelihoods)
  and JSON files (environment, summary, one `done/<index>.json` per index); the `set` stage also keeps its
  exchange files in `set/exchange/`. Total expected well under 100 MB for 8 stars; the first run gives the real
  number.
- **In the home directory**: nothing new. The jobs run the checkout already installed under `software_root`, and
  the run travels inside the job scripts that autoslurm transfers.
- `gaia-seismo-jobs plan` prints this view (from the run itself) and writes the bundle; check them before
  submitting.

## Before (once)

**On the laptop**
- autoslurm's development version installed in the environment you run `gaia-seismo-jobs` from (it needs
  receipts, per-job environment and array inspection: MVP2–MVP4).
- An autoslurm machine profile for the cluster (`rusty` today):
  - `software_root` in your home directory's projects folder: the checkout and the Python environment go there;
  - `results_root` on ceph: data only, never code, environments or caches;
  - the environment activation (`venv_path`, or `env_command` when scicomp's modules must be loaded first).

  This project writes under `gaia-seismo/` in the results root. autoslurm needs passwordless SSH to the profile's
  host (its `ssh_alias`); the jobs layer itself never opens a connection.
- This package installed (`pip install -e '.[dev,jax]'`), so `gaia-seismo-jobs` exists.

**On the cluster** (yours; scicomp's packages, never installed over)
- Load scicomp's modules for Python (≥ 3.11) and for JAX with CUDA. Take the names and versions from `module avail`;
  the same module lines go into the profile's activation.
- A virtual environment in the home directory that sees the modules' packages
  (`python -m venv --system-site-packages …`), and a git checkout of this repository under `software_root`.
- First a dry run: `pip install --dry-run -e <checkout>` (no `[jax]`: JAX comes from the module). It should list only
  packages scicomp does not provide (celerite2, finufft, gaiaunlimited, typer, …). If it would replace a module's
  package (numpy, scipy, h5py, astropy), stop: the requirement in `pyproject.toml` is too strict, and loosening it is
  a code change (planned like any other). Otherwise run `pip install -e <checkout>`.
- Then tinygp and its pure-Python dependencies, without letting pip pull a jax or jaxlib:
  `pip install --no-deps tinygp equinox jaxtyping wadler-lindig` (skip any the module already provides: `pip list`).
- Check: `python -c "import jax, jaxlib, tinygp; print(jax.__version__, jaxlib.__file__)"` shows the module's path.
- autoslurm's helper at the matching development version (autoslurm's own installation steps).

**Before each run**
- Push `main`. That's all: `gaia-seismo-jobs submit` pulls the checkout under `software_root` itself, through
  autoslurm (`asl software update`: `git pull --ff-only` on the login host, where the home directory has
  internet), then submits. The checkout must be clean, on `main`, tracking origin. Jobs run whatever is
  installed; the planned commit and the pull's before/after commits are recorded in the run record, as
  metadata. `plan` warns when the laptop has uncommitted or unpushed code.
- `submit` does not submit when the pull fails, when its outcome is unknown (check
  `asl software status --machine rusty --project gaia-asteroseismology`; never retry blindly), or when the pull
  changed `pyproject.toml`'s dependencies: then reinstall (dry run first) and `submit --no-update`.
- Pulling while another run's jobs are queued changes their code too: they record it, and a merge of shards
  from two commits records both (`mixed:` in `summary.json`). Pull between runs when that matters.
- If the environment still differs from `pyproject.toml` (a reinstall forgotten), the first task stops and says
  so.

## Run

Claude Code runs this step (or you do):
```bash
gaia-seismo-jobs plan studies/e0_gpu_smoke.py --machine <profile>
```
Writes `data/runs/e0-gpu-smoke/run.json`, saves the bundle and prints the resource view. Nothing leaves the
laptop: for a remote profile it does not render a preview (autoslurm's preview probes the machine); `submit`
renders the scripts.

To read what is about to run, on the laptop (local files only):
```bash
gaia-seismo-jobs show e0-gpu-smoke              # both; or --context / --resources
```
Each job script runs `python -m gaia_asteroseismology.tasks <task>` with every option by name (`--run`, `--stage`,
`--count`, `--output-root`, then the task's own, e.g. `--batch=4 --solar-ln-step=0.02`), the same arguments as
the bundle JSON's `script_args`; `gaia-seismo-task <task> --help` lists a task's options.
`--context` prints `data/runs/e0-gpu-smoke/context.md` (the study's purpose, the stages, code, machine, warnings);
`--resources` reads the bundle file and prints each job's tasks, partition, GPUs, CPUs, memory and time per task,
and the worst-case GPU- and CPU-hours.

Only Alexandre runs the following commands:
```bash
gaia-seismo-jobs submit e0-gpu-smoke --context --resources
```
With either flag, `submit` prints them for the bundle it is about to send and asks `Submit? [y/N]` before
anything reaches the cluster (`--yes` skips the question). `resubmit` takes the same flags and shows only the
jobs it reruns.
Pulls the checkout (prints `code: updated <before> → <after> (planned at …)`), then submits the five jobs of
the table, with their dependencies, through autoslurm.

```bash
gaia-seismo-jobs status e0-gpu-smoke
gaia-seismo-jobs status e0-gpu-smoke --logs     # with log tails of failed indices
```
`DONE` means the index left its done marker; `BLOCKED`, waiting on a failed dependency. Once nothing is queued, an
index without a marker is listed as failed. `status` lists the done markers once per call; there's no need to
poll it in a loop.

Bring `summary/` back to `data/runs/e0-gpu-smoke/summary/`. autoslurm cannot retrieve results yet (G1), so
`gaia-seismo-jobs fetch e0-gpu-smoke` stops and prints what to copy: `results_root/gaia-seismo/e0-gpu-smoke/summary/`
on rusty (a few small files) to that directory. Copy it yourself until autoslurm can. Then, on the laptop:
```bash
gaia-seismo-jobs figures studies/e0_gpu_smoke.py
```
Prints what E0 settles: JAX's versions and devices, float64, the largest device–CPU difference of a cell's log
likelihood (expected ≈ 1e-10 nats; the run fails above 1e-6), seconds on the GPU and on the CPU, and the pipeline's
status and seconds per star.

## From rusty itself (a local profile; no SSH)
The same commands work on a rusty login node, with an autoslurm profile that has no `ssh_alias`: autoslurm then calls
`sbatch` directly. `submit` still pulls the checkout and refreshes its editable install first (the profile's
`software_root` holds it).

Once (the environment E2 ran with, 2026-11-14: scicomp's Python 3.13 module, whose extension is JAX 0.11, CUDA 13.3, and a venv over that Python):
```bash
module load modules/2.5-20261027 python/3.13.13 cuda/13.3.0      # scicomp's Python 3.13 (JAX is its extension) and CUDA
python -m venv --system-site-packages /mnt/home/aadam/envs/python3.13
source /mnt/home/aadam/envs/python3.13/bin/activate
python -I -c "import setuptools; print(setuptools.__version__)"  # the editable refresh builds in the venv: >=68
cd ~/projects/autoslurm && git pull --ff-only && python -m pip install --no-deps --no-build-isolation -e .
cd ~/projects/gaia-asteroseismology
python -m pip install --dry-run -e .                             # no jax, jaxlib or jax-cuda* in the list
python -m pip install -e .
python -m pip install --no-deps tinygp equinox jaxtyping wadler-lindig   # tinygp without pulling a jaxlib
python -c "import jax, jaxlib, tinygp; print(jax.__version__, jaxlib.__file__)"  # 0.11.0, a /mnt/sw/... path
asl config -i                      # add a machine, e.g. rusty-local: slurm_account, venv_path; no ssh_alias
asl config --machine rusty-local --software-root /mnt/home/aadam/projects --results-root /mnt/home/aadam/ceph
asl config --summary               # venv_path = /mnt/home/aadam/envs/python3.13
asl config -i                      # rusty-local, "Environment setup command" (runs before the venv, in every job):
#   module load modules/2.5-20261027 python/3.13.13 cuda/13.3.0 && export XLA_FLAGS=--xla_gpu_cuda_data_dir=$CUDA_HOME
asl software update --machine rusty-local --project gaia-asteroseismology   # first pull + editable install
```
Why the profile loads the modules (2026-11-13): a venv remembers its Python, not the modules around it, and Slurm
passes the submitting shell's environment to the job, so jobs worked only when that shell had the modules loaded.
autoslurm runs the profile's `env_command` before `source <venv>/bin/activate` in every job script. scicomp's JAX is an
extension of the `python` module (`module spider jax`), and XLA finds CUDA's `libdevice` only through `XLA_FLAGS`.
Each run:
```bash
asl software update --machine rusty-local --project gaia-asteroseismology   # pull + editable install, before plan
cd ~/projects/gaia-asteroseismology
gaia-seismo-jobs plan studies/e0_gpu_smoke.py --machine rusty-local
gaia-seismo-jobs submit e0-gpu-smoke --context --resources
gaia-seismo-jobs status e0-gpu-smoke --logs
gaia-seismo-jobs fetch e0-gpu-smoke && gaia-seismo-jobs figures studies/e0_gpu_smoke.py
```
`fetch` works here (a copy from ceph into `data/runs/e0-gpu-smoke/summary/`, git-ignored); copy that directory to
the laptop's `data/runs/e0-gpu-smoke/` to read it there.

## If something fails
Every fix that touches the cluster is Alexandre's. Claude Code reads the logs and outputs once they are fetched,
and proposes fixes to the code or the study.

| symptom | likely cause | what to do |
|---|---|---|
| `env` fails: "no GPU" ("a CUDA-enabled jaxlib is not installed") | the JAX loaded is a CPU build (a pip-installed jax/jaxlib in the venv, 2026-11-13), or the job did not land on a GPU node | the venv's `activate` loads `jax/0.11.0`; no jax/jaxlib pip-installed in the venv (`jaxlib.__file__` under `/mnt/sw`); check the partition and constraint in `GPU` of the study |
| GPU jobs fail: "Can't find libdevice directory", "Autotuning failed … No configs could be compiled" | the job has no CUDA toolkit: the modules were not loaded in the job (a venv does not remember them) | set the profile's environment setup command (above); test with `srun -p gpu -C a100-80gb --gres=gpu:1 -c 8 -t 00:15:00 bash -c "<env setup> && source <venv>/bin/activate && gaia-seismo-task environment-report --run t --stage env --output-root /tmp/t --require-gpu"` |
| `submit` stops at preflight: "could not finish" | the profile's `venv_path` has no runnable `bin/python` (2026-11-13: it still named the old venv) | `asl config --summary`, point `venv_path` at the venv |
| `submit` stops at install: "Editable installation failed" | the build in the venv itself (`--no-build-isolation`): setuptools missing, or a broken build plugin (2026-11-13: two setuptools_scm versions, "no attribute infer_version") | rerun autoslurm's command by hand to see pip's error: `<venv>/bin/python -I -B -m pip install --no-deps --no-build-isolation --no-cache-dir --no-index --editable .`; keep one setuptools_scm |
| `submit` stops: "the pull failed" | the checkout is dirty, detached, without upstream, or diverged | fix the checkout (yours), then `submit` again |
| `submit` stops: "outcome is unknown" | the SSH response was lost | `asl software status --machine rusty --project gaia-asteroseismology`; then `submit` (or `--no-update` if it did update) |
| `submit` stops: "changed pyproject.toml's dependencies" | the pull brought new requirements (typer, 2026-11-12; `jax` unbounded, 2026-11-13: nothing to install) | dry run, `pip install` what is missing, `asl software update …`, then `submit --no-update` |
| `env` fails: 64-bit mode off | `main` is not pushed | push, then `submit` again |
| `env` fails: device and CPU differ | a numerical problem on the GPU | keep the run; fetch `env/environment.json` by hand and share it |
| first task stops: dependencies differ | `pyproject.toml` changed since the environment was installed | dry run, then reinstall (never over a module's package) |
| `set`, `merge` or `summary` wait forever | the CPU partition of the profile's default is not the right one | add `"partition"` to `CPU` in the study, `plan` again |
| an index failed | anything | `status --logs`, then fix the cause before `resubmit e0-gpu-smoke` (failed indices and what follows them only); never resubmit an unchanged failure |

## After
The numbers go into the lab notebook's profiling chapter (M5d.4), with E2, together with the measured sizes on ceph
(they replace the estimate above). The GPU path's first real cost is the `seconds_per_star` of `summary.json` at
the medium grid, against 228 s per star on one CPU worker (study 17).
