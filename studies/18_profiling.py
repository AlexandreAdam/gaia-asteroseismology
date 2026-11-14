"""
Study 18 (E2): what does the batched per-star step cost on our two GPUs, against the batch and chunk sizes?

The profiling study of design/M5d_compute.md (D6, experiment E2, task M5d.4), written as a run. Our GPUs (your call,
2026-11-13): the A100 80 GB SXM4 nodes (``-C a100-80gb``) and the H100 80 GB PCIe nodes (``-C h100-80gb``) of
rusty's ``gpu`` partition; not the H200s. A first run of this study (``e2-profiling``) asked for ``-C a100`` and
landed mostly on 20 GB MIG slices; on the two 80 GB A100s it reached, B = 20 or C = 256 cost 11–12 s per star, half
E1's 24 s at B = 10, C = 64, and memory grew with the cells in flight, B·C, at 0.7–1 MiB per cell. This run measures
both GPUs over the same configurations, chosen around 2.5–41 thousand cells in flight (an 80 GB GPU should hold
60–80 thousand). Its numbers are the cost model's input (M5d.5); the lab-notebook chapter comes with them.

For each GPU g in (a100, h100):

  env-h100       environment-report on one H100: JAX sees it, 64-bit, class grids of 3 synthetic stars equal to the
                 CPU's (≤ 1e-6 nats); the H100 stages wait on it (the A100's check is E0)
  batches-g      batch sweep: B = 10, 20, 40 stars per call at C = 256 cells per step; 2 calls each (the first B·2
                 stars of the set, sorted by rows), at study 17's default cells
  chunks-g       chunk sweep: C = 1024, 4096 at B = 10
  joint-g        B = 40 and C = 1024 together (41 thousand cells in flight)

and once:

  set            a self-challenge set of 160 stars (``matching_inference``, seed 1800), on a CPU; the GPU
                 configurations use the first 20–80
  cpu-n          for each CPU node type n (genoa: 96 cores, icelake: 64, rome: 128), one whole node running the CPU
                 path as study 17 did: one star per process, half the cores' worth of processes (each uses about 1.7
                 cores), 2 waves (2 stars per process); stars per hour per node, seconds per star, the CPU model
  summary        every configuration's profile in profiles.json: what comes back

The CPU nodes outnumber the GPU nodes (genoa 432, icelake 216, rome 640 against 36 A100 and 18 H100 nodes), so a
deluge of stars is likely split between the two pools; this run gives the throughput of each (cost model, M5d.5).

Per call: seconds, compile seconds, seconds per star, padded rows, columns, cells per class; per configuration: the
GPU's model (``device_kind``), its and the host's memory peaks. A configuration that runs out of GPU memory is
recorded (``"oom": true``), not a failure; a profile is rewritten after every call, so a timeout keeps what finished.
Each configuration is an array task in its own process (its memory peak is its own); arrays are not capped.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/18_profiling.py --machine <profile>
    gaia-seismo-jobs submit e2-profiling-80gb --context --resources
    gaia-seismo-jobs status e2-profiling-80gb [--logs]
    gaia-seismo-jobs fetch e2-profiling-80gb
    gaia-seismo-jobs figures studies/18_profiling.py

``run(local=True)`` is the same graph on CPUs with 4 stars and a small grid, for tests on the laptop.
"""
import json
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e2-profiling-80gb"

# Our GPUs: the A100 80 GB SXM4 and H100 80 GB PCIe nodes of the gpu partition. -C a100 alone also matches 20 GB MIG
# slices (workergpu037, 067), and -C h100 alone also the H100 SXM5 nodes; the features below pick exactly ours.
# The largest configuration is 80 stars, about 15 min at the 80 GB A100's 11 s per star: 1 h is the cap.
GPUS = {"a100": "a100-80gb", "h100": "h100-80gb"}
GPU = {"partition": "gpu", "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G", "time": "01:00:00",
       "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
# Whole CPU nodes, one per type: all cores, a share of the memory (about 1 GB per process is enough).
CPU_NODES = {"genoa": 96, "icelake": 64, "rome": 128}
CPU_NODE = {"mem": "256G", "time": "01:00:00"}
CPU = {"cpus_per_task": 4, "mem": "16G", "time": "00:30:00"}

BATCHES, CHUNK = "10,20,40", 256
CHUNKS, BATCH = "1024,4096", 10
JOINT_BATCH, JOINT_CHUNK = 40, 1024
N_STARS, SEED, N_CALLS = 160, 1800, 2


def run(local: bool = False) -> Run:
    cpu = {} if local else CPU
    batches, chunks, n_stars = ("1,2", "8,32", 4) if local else (BATCHES, CHUNKS, N_STARS)
    common = {"lightcurves_stage": "set", "coarse": local}
    stages = [Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": SEED},
                    resources=cpu)]
    profiled = []
    for name, feature in GPUS.items():
        gpu = {} if local else {**GPU, "constraint": feature}
        after = ("set",)
        if name == "h100":                                     # E0 checked the A100; the H100 gets its own check
            stages.append(Stage("env-h100", "environment-report", {"require_gpu": not local,
                                                                    "n_stars": 2 if local else 3}, resources=gpu))
            after = ("set", "env-h100")
        stages += [
            Stage(f"batches-{name}", "profile-evidences",
                  {**common, "batches": batches, "chunks": str(16 if local else CHUNK), "n_batches": N_CALLS},
                  count=len(batches.split(",")), resources=gpu, depends_on=after),
            Stage(f"chunks-{name}", "profile-evidences",
                  {**common, "batches": str(1 if local else BATCH), "chunks": chunks, "n_batches": N_CALLS},
                  count=len(chunks.split(",")), resources=gpu, depends_on=after),
            Stage(f"joint-{name}", "profile-evidences",
                  {**common, "batches": str(2 if local else JOINT_BATCH), "chunks": str(64 if local else JOINT_CHUNK),
                   "n_batches": N_CALLS},
                  resources=gpu, depends_on=after),
        ]
        profiled += [f"batches-{name}", f"chunks-{name}", f"joint-{name}"]
    for name, cores in CPU_NODES.items():
        node = {} if local else {**CPU_NODE, "constraint": name, "cpus_per_task": cores}
        workers = 1 if local else cores // 2
        stages.append(Stage(f"cpu-{name}", "profile-workers",
                            {**common, "n_stars": 2 if local else 2 * workers, "workers": workers},
                            resources=node, depends_on=("set",)))
        profiled.append(f"cpu-{name}")
    stages.append(Stage("summary", "profile-summary", {"stages": ",".join(profiled)}, resources=cpu,
                        depends_on=tuple(profiled)))
    return Run(NAME, tuple(stages),
               description="E2: the per-star step's cost on A100 80 GB, H100 80 GB and whole genoa, icelake, rome nodes")


def study_support():
    """studies/study_support.py (figures and the notes' numbers; needs the ``studies`` extra), or None."""
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    except ImportError as err:
        print(f"(no figure or numbers: {err}; install the studies extra)")
        return None
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


GPU_NODE = {"a100": 4, "h100": 8}                   # GPUs per node (design/cluster_resources.md)
FLEET = {"a100": 136, "h100": 136, "genoa": 432, "icelake": 216, "rome": 640}   # GPUs, or CPU nodes


def gpu_of(profile) -> str:
    return profile["stage"].rsplit("-", 1)[-1]


def run_only(call) -> float:
    """Seconds per star without compiling."""
    return (call["seconds"] - call["compile_seconds"]) / call["stars"]


def numbers_and_figure(data, support, write: bool = True) -> dict:
    """The chapter's numbers (\\eTwo…) and figure g01 (four panels), from profiles.json."""
    import matplotlib.pyplot as plt
    gpu = [p for p in data["profiles"] if p.get("mode") != "workers"]
    cpu = {p["stage"].split("-", 1)[1]: p for p in data["profiles"] if p.get("mode") == "workers"}
    ok_calls = [(p, c) for p in gpu for c in p["calls"] if not c["oom"]]
    first = {g: [run_only(p["calls"][0]) for p in gpu if gpu_of(p) == g] for g in GPU_NODE}
    cells = gpu[0]["calls"][0]["cells_mode"] + gpu[0]["calls"][0]["cells_solar"]
    padded = {g: max(((c["rows_max"], c["rows_median"], run_only(c)) for p, c in ok_calls if gpu_of(p) == g))
              for g in GPU_NODE}
    best = {g: min(p["calls"][0]["seconds_per_star"] for p in gpu if gpu_of(p) == g) for g in GPU_NODE}
    per_gpu_hour = {g: 3600 / best[g] for g in GPU_NODE}
    per_node = {"a100": GPU_NODE["a100"] * per_gpu_hour["a100"], "h100": GPU_NODE["h100"] * per_gpu_hour["h100"]}
    per_node |= {n: p["stars_per_hour_node"] for n, p in cpu.items()}
    per_core = {n: 2 * p["stars_per_hour_node"] for n, p in cpu.items()}        # one process per core: about 2×
    fleet_gpu = sum(FLEET[g] * per_gpu_hour[g] for g in GPU_NODE)
    fleet_cpu = sum(FLEET[n] * per_core[n] for n in cpu)
    oom = [p for p in gpu if p["oom"]]
    big = max((p for p in gpu if not p["oom"]), key=lambda p: p["device_peak_bytes"] or 0)   # largest that fitted
    compile_ = [c["compile_seconds"] for p in gpu for c in p["calls"] if not c["oom"]]
    genoa = cpu["genoa"]["seconds_per_star_median"]
    gpu_star = float(np.median(first["a100"] + first["h100"]))
    fmt = lambda x: f"{x:,.0f}".replace(",", "\\,")
    num = {"eTwoCells": fmt(cells),
           "eTwoRunMinA": f"{min(first['a100']):.1f}", "eTwoRunMaxA": f"{max(first['a100']):.1f}",
           "eTwoRunMinH": f"{min(first['h100']):.1f}", "eTwoRunMaxH": f"{max(first['h100']):.1f}",
           "eTwoRowsFirst": f"{np.median([p['calls'][0]['rows_max'] for p in gpu]):.0f}",
           "eTwoPadRows": f"{padded['a100'][0]}", "eTwoPadMedRows": f"{padded['a100'][1]:.0f}",
           "eTwoPadSecA": f"{padded['a100'][2]:.1f}", "eTwoPadSecH": f"{padded['h100'][2]:.1f}",
           "eTwoCompileMin": f"{min(compile_):.0f}", "eTwoCompileMax": f"{max(compile_):.0f}",
           "eTwoMemBig": f"{big['device_peak_bytes'] / 2**30:.1f}",
           "eTwoMemBigCells": fmt(big["batch"] * big["chunk"]),
           "eTwoMemBigRows": f"{max(c['rows_max'] for c in big['calls'])}",
           "eTwoOomCells": fmt(min(p["batch"] * p["chunk"] for p in oom)) if oom else "--",
           "eTwoLimitGiB": f"{gpu[0]['device_bytes_limit'] / 2**30:.1f}",
           "eTwoEvalGpu": f"{1e3 * gpu_star / cells:.2f}", "eTwoEvalCpu": f"{1e3 * genoa / cells:.0f}",
           "eTwoGpuCores": f"{genoa / gpu_star:.0f}",
           "eTwoBestA": f"{best['a100']:.1f}", "eTwoBestH": f"{best['h100']:.1f}",
           "eTwoNodeA": fmt(per_node["a100"]), "eTwoNodeH": fmt(per_node["h100"]),
           "eTwoFleetGpu": fmt(fleet_gpu / 1e3), "eTwoFleetCpu": fmt(fleet_cpu / 1e3),
           "eTwoFleetRatio": f"{fleet_cpu / fleet_gpu:.1f}"}
    # What 10⁹ stars would cost by today's method (the grid at study 17's resolution, ~200–250 rows per star).
    n_all = 1e9
    gpu_hours = {g: n_all * best[g] / 3600 for g in GPU_NODE}
    core_hours = {n: n_all * p["seconds_per_star_median"] / 3600 for n, p in cpu.items()}
    cluster = fleet_gpu + fleet_cpu                                 # stars per hour, every node of ours
    likelihoods = Path(__file__).resolve().parents[1] / "data" / "pipeline_run" / "out" / "likelihoods.h5"
    per_star_mb = likelihoods.stat().st_size / 40 / 1e6 if likelihoods.exists() else None   # study 17: 40 stars
    num |= {"eTwoBillionGpuA": f"{gpu_hours['a100'] / 1e6:.1f}", "eTwoBillionGpuH": f"{gpu_hours['h100'] / 1e6:.1f}",
            "eTwoBillionGenoa": fmt(core_hours["genoa"] / 1e6), "eTwoBillionRome": fmt(core_hours["rome"] / 1e6),
            "eTwoBillionIcelake": fmt(core_hours["icelake"] / 1e6),
            "eTwoBillionGpuTasks": f"{n_all / per_gpu_hour['a100'] / 1e6:.1f}",
            "eTwoBillionDaysGpu": fmt(n_all / fleet_gpu / 24), "eTwoBillionDaysCpu": fmt(n_all / fleet_cpu / 24),
            "eTwoBillionDaysAll": fmt(n_all / cluster / 24),
            "eTwoBillionYearsTenth": f"{10 * n_all / cluster / 24 / 365:.1f}",
            "eTwoHundredMillionDaysAll": fmt(1e8 / cluster / 24),
            "eTwoAmortizedHours": fmt(n_all * 1e-3 / 3600),
            "eTwoValidationHours": fmt(1e5 * best["a100"] / 3600),
            "eTwoMillionGpuA": fmt(1e6 * best["a100"] / 3600),
            "eTwoTenMillionGpuA": fmt(1e7 * best["a100"] / 3600),
            "eTwoTenMillionDaysGpu": f"{1e7 / fleet_gpu / 24:.1f}",
            "eTwoCrossover": f"{1e3 / (best['a100'] / 3600) / 1e5:.0f}",     # stars per model iteration, 10³ GPU-h training
            "eTwoHinGenoa": f"{per_node['h100'] / per_core['genoa']:.0f}",
            "eTwoAinGenoa": f"{per_node['a100'] / per_core['genoa']:.1f}",
            "eTwoClusterProcs": fmt(sum(FLEET[n] * p["cores"] for n, p in cpu.items()) + FLEET["a100"] + FLEET["h100"])}
    if per_star_mb:
        num |= {"eTwoStoreStar": f"{per_star_mb:.1f}", "eTwoStoreBillion": f"{per_star_mb * n_all / 1e9:.1f}"}
    for n, p in cpu.items():
        key = n.capitalize()
        num |= {f"eTwoSec{key}": f"{p['seconds_per_star_median']:.0f}", f"eTwoNode{key}": fmt(p["stars_per_hour_node"]),
                f"eTwoCore{key}": fmt(per_core[n]), f"eTwoProcs{key}": f"{p['workers']}",
                f"eTwoCores{key}": f"{p['cores']}"}

    support.apply_style()
    color = {"a100": support.COLORS[0], "h100": support.COLORS[2]}
    label = {"a100": "A100 80 GB", "h100": "H100 PCIe"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    ax = axes[0, 0]
    for g in GPU_NODE:
        pts = [(c["rows_max"], run_only(c), p["batch"]) for p, c in ok_calls if gpu_of(p) == g]
        ax.scatter([r for r, _, _ in pts], [t for _, t, _ in pts], s=[12 + 3 * b for _, _, b in pts], color=color[g],
                   alpha=0.8, label=label[g])
    ax.set_xlabel("padded rows (the call's longest star)")
    ax.set_ylabel("seconds per star, compiling excluded")
    ax.set_title("(a) the cost follows the padded rows")
    ax.legend(title="marker size: stars per call", frameon=False)
    ax = axes[0, 1]
    shape = {"batches": "o", "chunks": "s", "joint": "D"}
    for g in GPU_NODE:
        for sweep, m in shape.items():
            pts = sorted((p["batch"] * p["chunk"], run_only(p["calls"][0])) for p in gpu
                         if gpu_of(p) == g and p["stage"].startswith(sweep))
            ax.plot([x for x, _ in pts], [t for _, t in pts], marker=m, ls="-" if len(pts) > 1 else "",
                    color=color[g], label=f"{label[g]}, {sweep}" if g == "a100" or sweep == "batches" else None)
    xs = sorted({p["batch"] * p["chunk"] for p in gpu})
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{x / 1e3:.1f}k" for x in xs])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_xlabel("cells in flight (stars per call × cells per step)")
    ax.set_ylabel("seconds per star, first call, compiling excluded")
    ax.set_title("(b) the GPU is saturated from small batches")
    for x in sorted({p["batch"] * p["chunk"] for p in oom}):
        ax.axvline(x, color=support.COLORS[3], ls=":", lw=1)
    ax.text(0.97, 0.06, "dotted: the second, longer call\nran out of memory", transform=ax.transAxes, ha="right",
            fontsize=9, color=support.COLORS[3])
    handles = [plt.Line2D([], [], color=color[g], lw=2, label=label[g]) for g in GPU_NODE]
    handles += [plt.Line2D([], [], color="k", marker=m, ls="", label=f"{sweep} sweep") for sweep, m in shape.items()]
    ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=9)
    ax = axes[1, 0]
    for g in GPU_NODE:
        fine = [p for p in gpu if gpu_of(p) == g and not p["oom"]]
        x = [p["batch"] * p["chunk"] * max(c["rows_max"] for c in p["calls"]) for p in fine]
        ax.scatter(x, [p["device_peak_bytes"] / 2**30 for p in fine], color=color[g], label=label[g])
        bad = [p for p in oom if gpu_of(p) == g]
        ax.scatter([p["batch"] * p["chunk"] * max(c["rows_max"] for c in p["calls"]) for p in bad],
                   [gpu[0]["device_bytes_limit"] / 2**30] * len(bad), marker="x", s=60, color=color[g])
    ax.axhline(gpu[0]["device_bytes_limit"] / 2**30, color=support.COLORS[5], ls="--", lw=1)
    ax.text(0.02, 0.86, "usable GPU memory\n× = ran out of memory", transform=ax.transAxes, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("cells in flight × padded rows")
    ax.set_ylabel("GPU memory peak [GiB]")
    ax.set_title("(c) memory grows with cells × rows")
    ax.legend(frameon=False, loc="lower right")
    ax = axes[1, 1]
    names = ["a100", "h100", "genoa", "icelake", "rome"]
    ticks = ["A100 node\n(4 GPUs)", "H100 node\n(8 GPUs)", "genoa\n(96 cores)", "icelake\n(64 cores)",
             "rome\n(128 cores)"]
    vals = [per_node[n] for n in names]
    cols = [color["a100"], color["h100"]] + [support.COLORS[1]] * 3
    ax.bar(range(5), vals, color=cols)
    ax.bar(range(2, 5), [per_core[n] - per_node[n] for n in names[2:]], bottom=vals[2:], color="none",
           edgecolor=support.COLORS[1], hatch="//", label="one process per core (about 2×, not measured)")
    ax.set_xticks(range(5), ticks)
    ax.set_ylabel("stars per hour per node")
    ax.set_title("(d) throughput per node")
    ax.set_ylim(0, 1.18 * max(vals))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    path = support.FIGURES / "g01_profiling.pdf"
    if write:
        fig.savefig(path)
        support.save_run_numbers("eTwo", num)
    plt.close(fig)
    return num


def figures(summary_dir, write_numbers: bool = True):
    """Print each configuration; write figure g01 and the chapter's numbers (lab notebook, Chapter A17)."""
    data = json.loads((summary_dir / "profiles.json").read_text())
    print(f"code {data['code_id']}: {len(data['profiles'])} configurations")
    print(f"{'stage':12} {'device':22} {'B':>3} {'C':>5}  {'s/star (calls)':18} {'compile s':12} {'GPU peak':>9}")
    for p in (p for p in data["profiles"] if p.get("mode") != "workers"):
        per_star = ", ".join(f"{c['seconds_per_star']:.1f}" for c in p["calls"])
        compile_ = ", ".join(f"{c['compile_seconds']:.0f}" for c in p["calls"])
        peak = p.get("device_peak_bytes")
        print(f"{p['stage']:12} {p.get('device_kind', p['backend'])[:22]:22} {p['batch']:>3} {p['chunk']:>5}  "
              f"{per_star:18} {compile_:12} {'—' if peak is None else f'{peak / 2**30:.2f} GiB':>9}"
              + ("  OUT OF MEMORY" if p.get("oom") else ""))
    print(f"\n{'stage':12} {'CPU':40} {'cores':>5} {'procs':>5} {'stars':>5}  {'s/star':>7} {'stars/h/node':>12}")
    for p in (p for p in data["profiles"] if p.get("mode") == "workers"):
        print(f"{p['stage']:12} {p['device_kind'][:40]:40} {p['cores']:>5} {p['workers']:>5} {p['n_stars']:>5}  "
              f"{p['seconds_per_star_median'] or 0:7.1f} {p['stars_per_hour_node']:12.0f}")
    support = study_support()
    real_gpus = [p for p in data["profiles"] if p.get("mode") != "workers" and p.get("backend") == "gpu"]
    if support is not None and real_gpus and any(p.get("mode") == "workers" for p in data["profiles"]):
        numbers_and_figure(data, support, write_numbers)          # GPU memory and speeds exist only on GPUs
    return data
