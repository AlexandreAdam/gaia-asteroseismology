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


def figures(summary_dir):
    """No figure yet: print each configuration (the chapter's figures come with the results)."""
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
    return data
