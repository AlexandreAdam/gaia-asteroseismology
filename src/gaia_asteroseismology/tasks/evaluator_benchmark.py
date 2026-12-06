"""What one cell of the grid costs, on a GPU and on CPU cores, by batch size and by the nuisances' node counts (study 47;
lab notebook A41).

* ``evaluator-benchmark``: one star of study 45's selection (``grid_refinement.select_star``); two disjoint sets of
  cells drawn uniformly within ±``half_width`` dex of the star's truth in x = log₁₀ ν_c and u = log₁₀ n (where the
  refinement spends its cells), as many as fill ``rows`` rows of θ = (ν_c, Γ, s, c) for each node count
  (n_s × n_q rows a cell, so that every arm pads to the same batch). For each node count and each ``lax.map`` batch
  size (``CellEvaluator(chunk=…)``), the first set is evaluated once (compilation included, ``seconds_first``), then
  the second (``seconds``); per cell

      cost = seconds / cells,        cost per core = cost × cores (CPU only),

  and the second set's log L is kept, so that the node counts can be compared on the same cells:
  Δ_i = log L_i(n_s × n_q) − log L_i(reference) has a constant part (which cancels in the population fit) and a spread
  (which does not). ``benchmark.json`` is rewritten after each arm, so a job stopped by its time limit keeps what it
  measured; no new arm starts after ``max_minutes``.
* ``benchmark-summary --from-stages S1,S2,…``: every stage's ``benchmark.json`` into one ``summary.json`` (fetched).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``nodes``           n_s × n_q   Lobatto nodes in the template's shape s × Legendre nodes in log Q
``chunks``          —           ``lax.map`` batch sizes, in rows of θ
``rows``            —           rows of θ per set (cells × n_s × n_q)
``cores``           —           CPU cores the process may use (``os.sched_getaffinity``)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A41, "The grid's refinement".
"""
from __future__ import annotations

import json
import os
import resource
import time

import numpy as np

from .registry import task


def _cores() -> int:
    """The CPU cores allocated: Slurm's count where set (the affinity mask can show the whole node, 2026-11-23), else
    the affinity mask, else the machine's count."""
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                                   # macOS
        return os.cpu_count() or 1


def benchmark_cells(theta, n_cells: int, half_width: float, seed: int):
    """Two disjoint sets of (x, u), ``n_cells`` each, uniform within ±``half_width`` of the truth (module docstring),
    u kept inside the grid's range. Each set has its own stream, drawn cell by cell, so that sets of different sizes
    share their first cells: the node counts are compared on the same cells."""
    from ..star_inference.star_stage import U_RANGE
    from ..stars.solar_like import large_separation
    x_true = float(np.log10(theta[1]))
    u_true = x_true - float(np.log10(theta[4] * large_separation(theta[1])))

    def draw(s):
        d = np.random.default_rng(s).uniform(-half_width, half_width, (n_cells, 2))
        return x_true + d[:, 0], np.clip(u_true + d[:, 1], *U_RANGE)
    return draw(seed), draw(seed + 1)


@task("evaluator-benchmark")
def evaluator_benchmark(ctx, star: int = 3, n_stars: int = 64, nodes: str = "7x9,5x5",
                        chunks: str = "16384,4096,1024,256", rows: int = 65536, half_width: float = 0.15,
                        refits: int = 1, max_minutes: float = 40.0, seed: int = 47, prior: str = ""):
    """Time the cell evaluator on one star by node count and batch size (module docstring)."""
    import jax

    from ..star_inference.grid_evaluator import CellEvaluator, GridPriors
    from .grid_refinement import select_star
    t_start = time.monotonic()
    from ..stars.seismic_prior import seismic_prior
    sp = seismic_prior(prior)
    snr, theta, data = select_star(star, n_stars, prior=prior)
    device = jax.devices()[0]
    cores = _cores()
    out = {"star": star, "snr": snr, "theta": theta.tolist(), "rows_per_star": int(len(data.y)), "rows": rows,
           "device": str(device), "platform": device.platform, "cores": cores, "refits": refits, "arms": []}
    print(f"star {star}: S/N {snr:.2f}, device {device}, {cores} cores", flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    for node in nodes.split(","):
        n_s, n_q = (int(v) for v in node.lower().split("x"))
        n_cells = max(1, rows // (n_s * n_q))
        first, second = benchmark_cells(theta, n_cells, half_width, seed)
        for chunk in (int(c) for c in chunks.split(",")):
            if time.monotonic() - t_start > 60 * max_minutes:
                print(f"budget spent: arm {node} chunk {chunk} not run", flush=True)
                continue
            ev = CellEvaluator(data, GridPriors.from_seismic(sp, n_q=n_q, n_s=n_s, refits=refits), chunk=chunk)
            t0 = time.monotonic()
            ev(*first)
            t1 = time.monotonic()
            res = ev(*second)
            t2 = time.monotonic()
            stats = device.memory_stats() if device.platform == "gpu" else None
            arm = {"nodes": node, "n_s": n_s, "n_q": n_q, "chunk": chunk, "cells": n_cells,
                   "seconds_first": t1 - t0, "seconds": t2 - t1, "ms_per_cell": 1e3 * (t2 - t1) / n_cells,
                   "ms_per_cell_core": 1e3 * (t2 - t1) / n_cells * (cores if device.platform == "cpu" else 1),
                   "peak_bytes": (stats or {}).get("peak_bytes_in_use"),
                   "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "log_like": np.asarray(res["log_like"], float).tolist()}
            out["arms"].append(arm)
            print(f"{node} chunk {chunk}: {n_cells} cells, first {arm['seconds_first']:.1f} s, "
                  f"then {arm['seconds']:.1f} s, {arm['ms_per_cell']:.2f} ms per cell", flush=True)
            tmp = ctx.output_dir / "benchmark.tmp.json"
            tmp.write_text(json.dumps(out))
            tmp.replace(ctx.output_dir / "benchmark.json")
    best = min(out["arms"], key=lambda a: a["ms_per_cell"]) if out["arms"] else None
    return {"arms": len(out["arms"]), "best_ms_per_cell": best and best["ms_per_cell"],
            "best_chunk": best and best["chunk"], "best_nodes": best and best["nodes"]}


@task("benchmark-summary")
def benchmark_summary(ctx, from_stages: str = ""):
    """Every stage's ``benchmark.json`` into ``summary.json`` (module docstring)."""
    stages = [s for s in from_stages.split(",") if s.strip()]
    if not stages:
        raise ValueError("benchmark-summary needs --from-stages")
    found = {s: ctx.stage_dir(s) / "benchmark.json" for s in stages}
    missing = [s for s, f in found.items() if not f.exists()]
    if missing:
        raise RuntimeError(f"stages {missing} wrote no benchmark.json")
    rows = {s: json.loads(f.read_text()) for s, f in found.items()}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / "summary.json").write_text(json.dumps(rows))
    return {"stages": len(rows)}
