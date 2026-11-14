"""
Study 18 (E2): what does the batched per-star step cost on one A100, against the batch and chunk sizes?

The profiling study of design/M5d_compute.md (D6, experiment E2, task M5d.4), written as a run. E1 measured 24 s per
star on an A100 at study 17's default cells, untuned: 10 stars per compiled call, 64 cells per step of the cell loop,
a GPU memory peak of 0.5 GiB of about 60, and 30 s of compiling per call. This run measures how the cost moves with
the two sizes, and whether a second call of the same shape compiles again. Its numbers are the cost model's input
(M5d.5); the lab-notebook chapter comes with them. The run:

  set       a self-challenge set of 80 stars (``matching_inference``, seed 1800), on a CPU
  batches   batch sweep, one A100 per configuration: B = 5, 10, 20, 40 stars per call, C = 64 cells per step;
            2 calls each (the first B·2 stars of the set, sorted by rows), at study 17's default cells
  chunks    chunk sweep, one A100 per configuration: C = 256, 1024, 4096, 16384 at B = 10, i.e. 4× to 256× E1's
            working set (B·C cells at once): where the GPU's memory binds. A configuration that runs out of memory
            is recorded as such (``"oom": true``), not as a failure
  joint     B = 40 and C = 1024 together (64× E1's working set): does memory scale with B·C?
  cpu       the same step on one CPU node (16 cores), B = 10, C = 64, one call: the CPU baseline on the cluster
  summary   every configuration's profile in profiles.json: what comes back

E1's peak was 0.5 GiB of about 60 at B = 10, C = 64, so the sweeps go well past 1× to find the limit. Each configuration
is an array task in its own process, so its memory peak is its own; the arrays are not capped (9 GPU tasks may run
at once).
Per call: seconds, compile seconds, seconds per star, padded rows, columns, cells per class; per configuration: the
GPU's and the host's memory peaks.

Usage (Alexandre submits):

    gaia-seismo-jobs plan studies/18_profiling.py --machine <profile>
    gaia-seismo-jobs submit e2-profiling --context --resources
    gaia-seismo-jobs status e2-profiling [--logs]
    gaia-seismo-jobs fetch e2-profiling
    gaia-seismo-jobs figures studies/18_profiling.py

``run(local=True)`` is the same graph on CPUs with 8 stars and a small grid, for tests on the laptop.
"""
import json

from gaia_asteroseismology.tasks import Run, Stage

NAME = "e2-profiling"

# One A100 80 GB per configuration (-C a100-80gb: -C a100 also matches 20 GB MIG slices) (test jobs; the H200
# profile follows before production runs, design D10). The largest
# configuration is 80 stars; at E1's 24 s per star that is 32 min of work, so 1 h is the cap.
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 8, "mem": "64G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
CPU_NODE = {"cpus_per_task": 16, "mem": "64G", "time": "01:00:00"}
CPU = {"cpus_per_task": 4, "mem": "16G", "time": "00:15:00"}

BATCHES, CHUNK = "5,10,20,40", 64
CHUNKS, BATCH = "256,1024,4096,16384", 10
JOINT_BATCH, JOINT_CHUNK = 40, 1024
N_STARS, SEED, N_CALLS = 80, 1800, 2


def run(local: bool = False) -> Run:
    gpu, cpu_node, cpu = ({}, {}, {}) if local else (GPU, CPU_NODE, CPU)
    batches, chunks, n_stars = ("1,2", "16", 4) if local else (BATCHES, CHUNKS, N_STARS)
    common = {"lightcurves_stage": "set", "coarse": local}
    return Run(NAME, (
        Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": SEED},
              resources=cpu),
        Stage("batches", "profile-evidences",
              {**common, "batches": batches, "chunks": str(16 if local else CHUNK), "n_batches": N_CALLS},
              count=len(batches.split(",")), resources=gpu, depends_on=("set",)),
        Stage("chunks", "profile-evidences",
              {**common, "batches": str(1 if local else BATCH), "chunks": chunks if not local else "8,32",
               "n_batches": N_CALLS},
              count=2 if local else len(CHUNKS.split(",")), resources=gpu, depends_on=("set",)),
        Stage("joint", "profile-evidences",
              {**common, "batches": str(2 if local else JOINT_BATCH), "chunks": str(64 if local else JOINT_CHUNK),
               "n_batches": N_CALLS},
              resources=gpu, depends_on=("set",)),
        Stage("cpu", "profile-evidences",
              {**common, "batches": str(1 if local else BATCH), "chunks": str(16 if local else CHUNK),
               "n_batches": 1},
              resources=cpu_node, depends_on=("set",)),
        Stage("summary", "profile-summary", {"stages": "batches,chunks,joint,cpu"}, resources=cpu,
              depends_on=("batches", "chunks", "joint", "cpu")),
    ), description="E2: seconds, compile and memory of the batched step against batch and chunk sizes")


def figures(summary_dir):
    """No figure yet: print each configuration (the chapter's figures come with the results)."""
    data = json.loads((summary_dir / "profiles.json").read_text())
    print(f"code {data['code_id']}: {len(data['profiles'])} configurations")
    print(f"{'stage':8} {'device':22} {'B':>3} {'C':>5}  {'s/star (calls)':24} {'compile s (calls)':20} {'GPU peak':>9}")
    for p in data["profiles"]:
        per_star = ", ".join(f"{c['seconds_per_star']:.1f}" for c in p["calls"])
        compile_ = ", ".join(f"{c['compile_seconds']:.0f}" for c in p["calls"])
        peak = p.get("device_peak_bytes")
        print(f"{p['stage']:8} {p.get('device_kind', p['backend'])[:22]:22} {p['batch']:>3} {p['chunk']:>5}  {per_star:24} {compile_:20} "
              f"{'—' if peak is None else f'{peak / 2**30:.2f} GiB':>9}" + ("  OUT OF MEMORY" if p.get("oom") else ""))
    return data
