"""
Study 47: what one cell of the grid costs, on a GPU and on CPU cores, by batch size and by the nuisances' node counts.
(lab notebook A41.)

The profiling run of study 45 (2026-11-23) measured 160–250 ms a cell on an A100, about a thousandth of what the
arithmetic needs (71 rows, 63 Laplace fits of a few Newton steps each), and 627 ms on one laptop core: at study 45's
25–30 thousand evaluations a star, 10⁶ stars would take 10⁶ GPU-hours. Two suspects: the batch, ``lax.map`` over 256
rows of θ at a time (four cells), each running the Newton steps and the outlier EM until its slowest member converges;
and the node count, 7 Lobatto nodes in s × 9 Legendre nodes in log Q (A40's fixes), 63 rows a cell. The CPUs outnumber
the GPUs (about 180 000 cores against 270 large GPUs on rusty and popeye, design/cluster_resources.md), so the CPU's cost
per core matters as much.

One star (study 45's star 3, S/N 2.1, the genuinely 2-D one), the same cells for every arm (``evaluator-benchmark``):

  gpu      one A100 80 GB, one CPU: batch sizes 16384, 4096, 1024, 256 rows; nodes 7 × 9 and 5 × 5; 65 536 rows a set
           (1040 cells at 7 × 9, 2621 at 5 × 5), so both pad to the same batch.
  cpu1     one genoa core (JAX on the CPU): batch sizes 4096, 1024, 256, 64; the same nodes; 4096 rows a set.
  cpu8     eight genoa cores: the same, 16 384 rows a set.
  summary  the three benchmark.json into summary.json (fetched).

Each arm evaluates one set of cells (compilation included), then a second (timed); benchmark.json is rewritten after
each arm, and no arm starts after 40 minutes. What it decides: the batch size for the GPU and the CPU, which pool the
grid belongs on (cost per cell per GPU against per core), whether 5 × 5 nodes are close enough to 7 × 9 (the spread of
Δ log L over the cells, its constant part cancelling), and from these the grid's cost per star for the plan to DR4.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/47_evaluator_benchmark.py --machine <profile>
    gaia-seismo-jobs submit evaluator-benchmark-v0 --context --resources
    gaia-seismo-jobs fetch evaluator-benchmark-v0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "evaluator-benchmark-v0"
STAR = 3
NODES = "7x9,5x5"
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
CPU_ENV = {"JAX_PLATFORMS": "cpu"}
CPU1 = {"constraint": "genoa", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00", "environment": CPU_ENV}
CPU8 = {"constraint": "genoa", "cpus_per_task": 8, "mem": "16G", "time": "01:00:00", "environment": CPU_ENV}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:15:00"}
ARMS = {
    "gpu": ({"chunks": "16384,4096,1024,256", "rows": 65536}, GPU),
    "cpu1": ({"chunks": "4096,1024,256,64", "rows": 4096}, CPU1),
    "cpu8": ({"chunks": "4096,1024,256,64", "rows": 16384}, CPU8),
}
LOCAL = {"chunks": "64,16", "rows": 64, "nodes": "2x2,2x1", "refits": 0}
BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
       "axes.titlesize": 16}


def run(local: bool = False) -> Run:
    stages = []
    for name, (opts, res) in ARMS.items():
        config = {"star": STAR, "nodes": NODES, "max_minutes": 40.0, "prior": "t1-v1", **(LOCAL if local else opts)}
        stages.append(Stage(name, "evaluator-benchmark", config, resources={} if local else res))
    stages.append(Stage("summary", "benchmark-summary", {"from_stages": ",".join(ARMS)},
                        resources={} if local else SUMMARY, depends_on=tuple(ARMS)))
    return Run(NAME, tuple(stages), description="Study 47: a grid cell's cost on an A100 and on genoa cores, by batch "
                                                 "size and node count")


def study_support():
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


def node_spread(arms, reference: str = "7x9"):
    """Per other node count: the constant part (median) and the spread (16–84 % half-width, largest |deviation|) of
    Δ log L against ``reference`` on the same cells (the first batch size of each)."""
    first = {}
    for a in arms:
        first.setdefault(a["nodes"], a)
    if reference not in first:
        return {}
    out = {}
    for node, a in first.items():
        if node == reference:
            continue
        ref, other = np.asarray(first[reference]["log_like"]), np.asarray(a["log_like"])
        n = min(ref.size, other.size)                     # both sets begin with the same cells
        d = other[:n] - ref[:n]
        keep = ref[:n] > ref[:n].max() - 16.0             # the cells the refinement would keep
        d = d[keep]
        c = float(np.median(d))
        out[node] = {"offset": c, "spread": float(np.subtract(*np.percentile(d, [84, 16])) / 2),
                     "max_dev": float(np.max(np.abs(d - c))), "cells": int(keep.sum())}
    return out


# From study 45's profiling run (2026-11-23, star 3's log): evaluations to the cap, and to the round where log Z settled.
PROFILE_EVALUATIONS, PROFILE_SETTLED = 29_782, 5_294
# What a stored cell holds (grid_refinement's arrays): bounds (4), log L, log mass, log L per s node (7), Â, σ_Â, the
# 10-point profile along u: 25 numbers. The cap and the cells where star 3's log Z settled (its log), and T1's stars.
CELL_NUMBERS, CAP_CELLS, SETTLED_CELLS, T1_STARS = 25, 20_000, 3_241, 1_000_000


def allocated_cores(stage: str) -> int:
    """The cores the stage asked Slurm for (the first run recorded the node's 96 from the affinity mask)."""
    return int(ARMS[stage][1].get("cpus_per_task", 1)) if stage in ARMS else 1


def figures(summary_dir, write_numbers: bool = False):
    import matplotlib.pyplot as plt
    support = study_support()
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    for stage, r in rows.items():
        cores = allocated_cores(stage) if r["platform"] == "cpu" else 1
        for a in r["arms"]:
            a["per_unit"] = a["ms_per_cell"] * cores            # per GPU, or per allocated core
    labels = {"gpu": "one A100", "cpu1": "one genoa core", "cpu8": "eight genoa cores, per core"}
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(9, 6.5))
        for stage, r in rows.items():
            for node, style in (("7x9", "o-"), ("5x5", "s--")):
                arms = sorted((a for a in r["arms"] if a["nodes"] == node), key=lambda a: a["chunk"])
                if arms:
                    ax.loglog([a["chunk"] for a in arms], [a["per_unit"] for a in arms], style, ms=8, lw=2,
                              label=f"{labels.get(stage, stage)}, {node.replace('x', ' × ')} nodes")
        ax.set(xlabel="batch [rows of θ]", ylabel="ms per cell", title="a cell's cost (star 3)", ylim=(8, 3e4))
        ax.legend(fontsize=12, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "at01_cell_cost.pdf")
        plt.close(fig)
    gpu, cpu1, cpu8 = rows["gpu"], rows["cpu1"], rows["cpu8"]

    def arm(r, node, chunk=None):
        cand = [a for a in r["arms"] if a["nodes"] == node and (chunk is None or a["chunk"] == chunk)]
        return min(cand, key=lambda a: a["per_unit"])
    g7, g7s, g5 = arm(gpu, "7x9"), arm(gpu, "7x9", 256), arm(gpu, "5x5")
    c1, c8 = arm(cpu1, "7x9"), arm(cpu8, "7x9")
    spread = node_spread(gpu["arms"])["5x5"]
    report = {"gpu_best": g7, "nodes": spread}
    print(f"GPU 7x9 best {g7['ms_per_cell']:.1f} ms (chunk {g7['chunk']}), at 256 {g7s['ms_per_cell']:.1f}; 5x5 "
          f"{g5['ms_per_cell']:.1f}; CPU 1 core {c1['per_unit']:.0f} ms, 8 cores {c8['ms_per_cell']:.0f} ms "
          f"({c8['per_unit']:.0f} per core); nodes {spread}")
    if write_numbers:
        f0 = lambda v: f"{v:,.0f}".replace(",", "\\,")                        # noqa: E731
        f1 = lambda v: f"{v:.1f}"                                              # noqa: E731
        star = lambda ms, n: ms * n / 3.6e6                                    # noqa: E731  hours
        numbers = {"btGpuBest": f1(g7["ms_per_cell"]), "btGpuBestChunk": f0(g7["chunk"]),
                   "btGpuSmall": f0(g7s["ms_per_cell"]), "btGpuGain": f1(g7s["ms_per_cell"] / g7["ms_per_cell"]),
                   "btGpuFive": f1(g5["ms_per_cell"]), "btGpuCompile": f0(g7["seconds_first"] - g7["seconds"]),
                   "btGpuPeak": f1(g7["peak_bytes"] / 1e9), "btGpuRowMs": f"{1e3 * g7['seconds'] / (g7['cells'] * 63):.2f}",
                   "btCpuOne": f0(c1["per_unit"]), "btCpuEight": f0(c8["ms_per_cell"]),
                   "btCpuEightCore": f0(c8["per_unit"]), "btGpuCores": f0(c1["per_unit"] / g7["ms_per_cell"]),
                   "btNodeOffset": f1(spread["offset"]), "btNodeSpread": f1(spread["spread"]),
                   "btNodeMax": f1(spread["max_dev"]), "btNodeCells": str(spread["cells"]),
                   "btProfileEvals": f0(PROFILE_EVALUATIONS), "btProfileSettled": f0(PROFILE_SETTLED),
                   "btStarGpuCap": f0(60 * star(g7["ms_per_cell"], PROFILE_EVALUATIONS)),
                   "btStarGpuSettled": f1(60 * star(g7["ms_per_cell"], PROFILE_SETTLED)),
                   "btStarCpuSettled": f1(star(c1["per_unit"], PROFILE_SETTLED)),
                   "btCpuRss": f1(max(a["max_rss_kb"] for r in (cpu1, cpu8) for a in r["arms"]) / 1e6),
                   "btCellNumbers": str(CELL_NUMBERS), "btCellBytes": str(8 * CELL_NUMBERS),
                   "btStarCapMb": f1(8 * CELL_NUMBERS * CAP_CELLS / 1e6),
                   "btStarSettledMb": f1(8 * CELL_NUMBERS * SETTLED_CELLS / 1e6),
                   "btAllCapTb": f1(8 * CELL_NUMBERS * CAP_CELLS * T1_STARS / 1e12),
                   "btAllSettledTb": f1(4 * CELL_NUMBERS * SETTLED_CELLS * T1_STARS / 1e12),
                   "btNodeRss": f0(96 * max(a["max_rss_kb"] for r in (cpu1, cpu8) for a in r["arms"]) / 1e6)}
        support.replace_numbers("bt", numbers)
        print("\n".join(f"{k} = {v}" for k, v in numbers.items()))
    return report
