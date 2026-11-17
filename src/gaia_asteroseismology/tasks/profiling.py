"""Profiling the per-star step: seconds, compile seconds and memory against the batch and chunk sizes (M5d.4, E2).

``profile-evidences --lightcurves-stage set --batches 5,10,20,40 --chunks 64 --n-batches 2``: index i of the stage
takes configuration i of the product batches × chunks (in that order; the stage's count must equal its size),
reads the first K = n_batches · B stars of the set, sorts them by rows as the pipeline does, and computes their class
grids in K / B calls of ``evidences_batch``, B stars per call and C cells per step of the cell loop (study 17's
default cells; ``--coarse``, a small grid, for tests). For each call it records

    t = t_compile + t_run,   t / B   (seconds per star),

the stars' padded rows and nuisance columns and the cells per class, then, once, the device's memory peak and the
process's host memory peak, and the GPU's model (``device_kind``: on rusty ``-C a100`` also matches 20 GB MIG slices,
so every profile names its device). The profile is rewritten after every call, so a task that times out keeps the
calls it finished. A configuration runs in its own process (an array task), so its memory peak is its
own. The second call of a configuration shows whether the next batch compiles again. A call that runs out of device
memory (XLA's ``RESOURCE_EXHAUSTED``) is a result, not a failure: it is recorded with ``"oom": true`` and the
configuration stops there, so a sweep that looks for the memory limit still completes. Writes ``<index>.json`` in
the stage directory.

``profile-workers --lightcurves-stage set --n-stars S [--workers W]``: the CPU path on a whole node, as study 17 ran
it: the first S stars of the set, one star per process, W processes at a time (default half the task's cores: each
uses about 1.7 cores, with JAX's intra-op threads off), each star on its own (no batching). Records the wall time T,
the seconds of each star, and the node's throughput

    stars per hour per node = 3600 · S / T,

with the CPU model, the cores and the host. S ≈ 2W measures a full node twice over (the processes' compiling is
paid once per process, in the first wave). Writes ``<index>.json``.

``profile-summary --stages batches,chunks,cpu``: every ``<index>.json`` of those stages into ``profiles.json``,
the input of the cost model (M5d.5).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``batch``           B           stars per compiled call
``chunk``           C           cells per step of the cell loop (``lax.map`` batch size)
``n_batches``       —           calls timed per configuration
``t``               t           seconds of one call
``t_compile``       t_compile   seconds JAX spent compiling in that call
``quantum``         —           rows are padded to a multiple of it
``workers``         W           processes at a time on a CPU node (one star each)
``n_stars``         S           stars timed on a CPU node
``wall_seconds``    T           wall time of the S stars on the node
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D6 and experiment E2; the model and the code (notes/model), Appendix BC,
"The per-star step".
"""
from __future__ import annotations

import json
import os
import platform
import socket
import time

import numpy as np

from . import provenance
from .builtin import int_list, write_json
from .diagnostics import SMALL_GRID, compile_clock, device_memory
from .pipeline import LIGHTCURVES
from .registry import task

OUT_OF_MEMORY = ("RESOURCE_EXHAUSTED", "out of memory", "Out of memory")


def out_of_memory(err: BaseException) -> bool:
    """Whether an exception is the device running out of memory (XLA's message)."""
    return any(s in str(err) for s in OUT_OF_MEMORY)


def configurations(batches: str, chunks: str) -> list[tuple[int, int]]:
    """(B, C) for every index, batches outer, chunks inner."""
    return [(b, c) for b in int_list(batches) for c in int_list(chunks)]


@task("profile-evidences")
def profile_evidences(ctx, lightcurves_stage: str = "set", batches: str = "10", chunks: str = "64",
                      n_batches: int = 2, quantum: int = 16, coarse: bool = False):
    """Time the batched class grids at one (batch, chunk) configuration: seconds, compile, memory."""
    import jax

    from ..observations.hdf5_files import read_lightcurves
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.batched_evidence import evidences_batch
    from ..star_inference.class_priors import one_mode_cells, solar_like_cells
    from ..star_inference.evidence_pipeline import prepare
    configs = configurations(batches, chunks)
    if ctx.count != len(configs):
        raise ValueError(f"the stage has {ctx.count} indices but {len(configs)} configurations")
    if n_batches < 1:
        raise ValueError("--n-batches must be ≥ 1")
    batch, chunk = configs[ctx.index]
    n = n_batches * batch
    lcf = read_lightcurves(ctx.stage_dir(lightcurves_stage) / LIGHTCURVES, stars=slice(0, n))
    priors = PopulationPriors()
    jobs = [prepare(lc, src, priors) for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True)]
    jobs = sorted((j for j in jobs if j.priors is not None), key=lambda j: j.star.t.size)
    if len(jobs) < n:
        raise ValueError(f"the set has {len(jobs)} stars with priors here; this configuration needs {n}")
    calls = []

    def save() -> dict:
        memory = device_memory()
        out = {"stage": ctx.stage, "index": ctx.index, "batch": batch, "chunk": chunk, "quantum": quantum,
               "oom": any(c["oom"] for c in calls), "complete": len(calls) == n_batches or any(c["oom"] for c in calls),
               "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
               "device_kind": jax.devices()[0].device_kind, "code_id": provenance.code_id(), "calls": calls,
               "device_peak_bytes": memory.get("peak_bytes_in_use") if memory else None,
               "device_bytes_limit": memory.get("bytes_limit") if memory else None,
               "host_peak_bytes": provenance.peak_memory_bytes()}
        write_json(ctx.output_dir / f"{ctx.index}.json", out)          # after every call: a timeout keeps them
        return out

    for i in range(n_batches):
        group = jobs[i * batch:(i + 1) * batch]
        sol, mod = [j.priors[0] for j in group], [j.priors[1] for j in group]
        grid = SMALL_GRID if coarse else {"solar": {}, "mode": {}}
        solar_cells = [solar_like_cells(p, **grid["solar"]) for p in sol]
        mode_cells = [one_mode_cells(j.star.T, **grid["mode"]) for j in group]
        t0 = time.time()
        oom = False
        with compile_clock() as clock:
            try:
                grids = evidences_batch([j.star for j in group], sol, solar_cells, mod, mode_cells, chunk=chunk,
                                        quantum=quantum)
                jax.block_until_ready([g["solar_like"].log_likelihood for g in grids])
            except Exception as err:                            # out of memory is what a memory sweep looks for
                if not out_of_memory(err):
                    raise
                oom = True
        seconds = time.time() - t0
        calls.append({"call": i, "stars": len(group), "oom": oom, "seconds": seconds,
                      "compile_seconds": clock["seconds"],
                      "seconds_per_star": seconds / len(group),
                      "rows_max": int(max(j.star.t.size for j in group)),
                      "rows_median": float(np.median([j.star.t.size for j in group])),
                      "columns": int(group[0].star.X.shape[1]) if group[0].star.X is not None else 0,
                      "cells_mode": int(np.median([c.values.shape[0] for c in mode_cells])),
                      "cells_solar": int(np.median([c.values.shape[0] for c in solar_cells]))})
        out = save()
        if oom:
            break
    last = calls[-1]
    return {"batch": batch, "chunk": chunk, "oom": out["oom"], "device_kind": out["device_kind"],
            "seconds_per_star_last": last["seconds_per_star"],
            "compile_seconds_last": last["compile_seconds"], "device_peak_bytes": out["device_peak_bytes"]}


def cpu_model() -> str:
    """The CPU's model name (Linux: /proc/cpuinfo), else what ``platform`` knows."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def task_cores() -> int:
    """The cores this task may use: Slurm's allocation, else the machine's."""
    given = os.environ.get("SLURM_CPUS_PER_TASK")
    return int(given) if given else (os.cpu_count() or 1)


@task("profile-workers")
def profile_workers(ctx, lightcurves_stage: str = "set", n_stars: int = 0, workers: int = 0, coarse: bool = False):
    """Time the CPU path on a whole node: one star per process, many processes at a time."""
    from ..observations.hdf5_files import read_lightcurves
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.evidence_pipeline import analyse_set
    from .diagnostics import SMALL_GRID
    if n_stars < 1:
        raise ValueError("profile-workers needs --n-stars ≥ 1")
    cores = task_cores()
    workers = workers or max(1, cores // 2)
    # One thread per process (study 17): the processes, not JAX's threads, fill the node. Spawned workers read these
    # when they import JAX; the parent's own JAX is already set up and is not used for the stars.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    lcf = read_lightcurves(ctx.stage_dir(lightcurves_stage) / LIGHTCURVES, stars=slice(0, n_stars))
    t0 = time.time()
    results = analyse_set(list(lcf.lightcurves), list(lcf.sources), PopulationPriors(),
                          grid=SMALL_GRID if coarse else None, workers=workers)
    wall = time.time() - t0
    seconds = [r.seconds for r in results if r.status == "ok"]
    statuses: dict[str, int] = {}
    for r in results:
        statuses[r.status.split(":")[0]] = statuses.get(r.status.split(":")[0], 0) + 1
    out = {"stage": ctx.stage, "index": ctx.index, "mode": "workers", "backend": "cpu", "device_kind": cpu_model(),
           "host": socket.gethostname(), "cores": cores, "workers": workers, "n_stars": len(results),
           "wall_seconds": wall, "stars_per_hour_node": 3600 * len(results) / wall,
           "seconds_per_star_median": float(np.median(seconds)) if seconds else None,
           "seconds_per_star_max": float(np.max(seconds)) if seconds else None,
           "rows_median": float(np.median([r.n_rows for r in results])), "status": statuses,
           "code_id": provenance.code_id(), "host_peak_bytes": provenance.peak_memory_bytes()}
    write_json(ctx.output_dir / f"{ctx.index}.json", out)
    return {"workers": workers, "stars_per_hour_node": out["stars_per_hour_node"],
            "seconds_per_star_median": out["seconds_per_star_median"]}


@task("profile-summary")
def profile_summary(ctx, stages: str = ""):
    """Collect every <index>.json of the profiling stages into profiles.json."""
    names = [s.strip() for s in stages.split(",") if s.strip()]
    if not names:
        raise ValueError("profile-summary needs --stages")
    profiles = []
    for name in names:
        files = sorted(ctx.stage_dir(name).glob("[0-9]*.json"), key=lambda p: int(p.stem))
        if not files:
            raise RuntimeError(f"stage {name}: no profiles")
        profiles += [json.loads(f.read_text()) for f in files]
    write_json(ctx.output_dir / "profiles.json", {"run": ctx.run, "code_id": provenance.code_id(),
                                                  "profiles": profiles})
    return {"n_profiles": len(profiles)}
