"""Diagnostics of the machine a run lands on: what JAX sees, and whether its device agrees with the CPU (M5d, E0).

``environment-report`` writes ``environment.json``: the code id, Python, JAX and jaxlib versions, the default
backend and its devices, whether 64-bit mode is on, the host and the Slurm job, the device's memory statistics
when it has them; then it computes the class grids of a few synthetic stars (``batched_evidence``) on the default
device and on the CPU, and records the largest difference of the cells' log likelihoods,

    Δ = max_c |log L_c(device) − log L_c(CPU)|,

which should be ≲ 1e-8 nats in 64-bit arithmetic (a summation order differs between devices, nothing else). The
task fails if 64-bit mode is off, or if Δ exceeds ``--tolerance`` (default 1e-6), so a bad environment stops a
run at its first stage. Options: ``--n-stars`` (default 3), ``--require-gpu`` (fail if the default backend is
the CPU), ``--tolerance``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``Δ``               Δ           largest device–CPU difference of a cell's log likelihood [nats]
``tolerance``       —           the largest Δ accepted
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, experiment E0; the model and the code (notes/model), Chapter B4, "JAX".
"""
from __future__ import annotations

import json
import os
import platform
import socket
import time

import numpy as np

from . import provenance
from .registry import task

SMALL_GRID = {"solar": dict(width=2.0, ln_step=0.05, n_linewidth=2, n_dnu_factor=3, tail_step=0.3),
              "mode": dict(ln_step=1.2, oversample=0.25)}


def synthetic_stars(n_stars: int, seed: int = 0):
    """A few three-band stars with a coherent mode, their priors and cells (no file, no simulator)."""
    from ..observations.lightcurve import LightCurve
    from ..observations.source import Source
    from ..population_inference.evidence_priors import PopulationPriors
    from ..star_inference.evidence_pipeline import star_data
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_stars):
        n = int(rng.integers(20, 40))
        tj = np.sort(rng.uniform(1700, 3580, n))
        t, band = np.repeat(tj, 3), np.tile([0, 1, 2], n)
        f = np.array([1e4, 6e3, 8e3])[band]
        rel = 3e-3 * rng.standard_normal(t.size) + 4e-3 * np.sin(2 * np.pi * 0.021 * t)
        lc = LightCurve.from_arrays(k, t, f * (1 + rel), f * 3e-3, band, fov=rng.integers(1, 3, t.size),
                                    psi=rng.uniform(0, 2 * np.pi, t.size))
        src = Source(k, 10.0, 20.0, L=300.0, Teff=4300.0)
        out.append((star_data(lc, src), PopulationPriors()(src)))
    return out


def device_agreement(n_stars: int = 3, grid=None) -> dict:
    """Δ of the module docstring, and the seconds on each device."""
    import jax

    from ..star_inference.batched_evidence import evidences_batch
    from ..star_inference.class_priors import one_mode_cells, solar_like_cells
    grid = grid or SMALL_GRID
    pairs = synthetic_stars(n_stars)
    stars = [s for s, _ in pairs]
    sol, mod = [p[0] for _, p in pairs], [p[1] for _, p in pairs]

    def run():
        t0 = time.time()
        g = evidences_batch(stars, sol, [solar_like_cells(p, **grid["solar"]) for p in sol], mod,
                            [one_mode_cells(s.T, **grid["mode"]) for s in stars])
        return g, time.time() - t0

    dev, t_dev = run()
    with jax.default_device(jax.devices("cpu")[0]):
        cpu, t_cpu = run()
    delta = max(float(np.max(np.abs(a[k].log_likelihood - b[k].log_likelihood)))
                for a, b in zip(dev, cpu, strict=True) for k in a)
    return {"max_abs_diff": delta, "seconds_device": t_dev, "seconds_cpu": t_cpu, "n_stars": n_stars,
            "cells": {k: int(v.values.shape[0]) for k, v in dev[0].items()}}


def environment() -> dict:
    import jax
    import jaxlib
    devices = jax.devices()
    info = {"code_id": provenance.code_id(), "host": socket.gethostname(), "python": platform.python_version(),
            "jax": jax.__version__, "jaxlib": jaxlib.__version__, "backend": jax.default_backend(),
            "devices": [str(d) for d in devices], "x64": str(jax.numpy.zeros(1).dtype) == "float64",
            "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
                                                      "SLURM_CPUS_PER_TASK", "CUDA_VISIBLE_DEVICES")}}
    try:
        stats = devices[0].memory_stats()
        info["memory"] = {k: stats[k] for k in ("bytes_limit", "peak_bytes_in_use") if stats and k in stats}
    except Exception:                                           # CPUs have no memory statistics
        info["memory"] = None
    return info


@task("environment-report")
def environment_report(ctx, n_stars: int = 3, require_gpu: bool = False, tolerance: float = 1e-6):
    """Report what JAX sees and check that the device gives the CPU's class grids (E0)."""
    from ..star_inference import class_priors  # noqa: F401  (importing star_inference turns 64-bit mode on)
    info = environment()
    if not info["x64"]:
        raise RuntimeError("JAX's 64-bit mode is off: the likelihood needs float64")
    if require_gpu and info["backend"] == "cpu":
        raise RuntimeError(f"no GPU: JAX's default backend is the CPU (devices {info['devices']})")
    info["agreement"] = device_agreement(n_stars)
    tmp = ctx.output_dir / "environment.json.tmp"
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    tmp.replace(ctx.output_dir / "environment.json")
    tol = tolerance
    if info["agreement"]["max_abs_diff"] > tol:
        raise RuntimeError(f"device and CPU differ by {info['agreement']['max_abs_diff']:.2e} nats (> {tol:.0e})")
    return {"backend": info["backend"], "max_abs_diff": info["agreement"]["max_abs_diff"]}
