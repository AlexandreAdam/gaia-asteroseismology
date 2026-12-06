"""
Study 90: the network's methods along two axes, its training and its integration, on 30 gold stars (design
T1_production_rehearsal_and_dr4_first_look.md §1c; PLAN T1.15 (c′.4); lab notebook A54, "Every method on the gold stars").

Study 89 scored the network's methods with one network, study 62's head at the end of its training (4 × 10⁶ steps,
``model_00.eqx``), its sampler integrated in 32 steps. Two questions it left (A54): does the network still improve with
training, and are 32 steps enough? A54 found the guided draws' density not converged at 32 steps (one star's term moved
by about two nats up to 256: the narrow tilt makes the flow stiff), an error in every weight. On 30 gold stars without
an LSP, the first two of each of gold-v2's 15 cells, every method measured along both axes:

  export-<s>    5 tasks (``export-head``): the checkpoint at s = 5 × 10⁵, 10⁶, 2 × 10⁶, 3 × 10⁶, 4 × 10⁶ steps as a
                portable file (~23 MB). genx, 1 CPU, 8 GB, 15 min.
  arms-<s>      5 stages × 30 tasks (``production-is``, that checkpoint): the network's draws as kernels + IS
                (``is<K>``), its draws with their exact density + IS (``flow<K>``) and guided to the population + IS
                (``tmpd<K>``), K = 4 096 and 16 384, the sampler integrated in 128 steps. One A100 80 GB, 1 CPU, 16 GB,
                30 min.
  steps-<n>     3 stages × 30 tasks: the same at the last checkpoint, integrated in n = 32, 64 and 256 steps (128 is
                arms-4000000): the methods along the integration's accuracy.

Each star file holds every method's terms, its effective sample (all draws, and under each of the 27 population
densities) and k̂: study 88 reads ESS and the population-level bias along both axes.

Cost, from study 89 (32 steps: kernels 10 s, exact density 10 s, guided 26 s a star at 16 384 draws; the flows' time
grows with the steps): about 4 minutes a task at 128 steps, 8 at 256. Expected ≈ 15–20 A100-hours; worst case 120 (240
tasks × 30 min) and 1.25 CPU-hours. At most 16 tasks at once. On ceph: 5 heads (~120 MB) and 240 star files (≈ 1 GB).

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/90_checkpoint_curve.py --machine rusty
    gaia-seismo-jobs submit checkpoint-curve-v1 --context --resources
"""
from __future__ import annotations

NAME = "checkpoint-curve-v1"
TRAINING = "template-head-lsp-gband-v0/train/model_00"
STEPS = (500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000)
SAMPLER_STEPS, STEP_CURVE = 128, (32, 64, 256)       # the integration: the checkpoints' setting, and the curve at the last
V2_COUNTS = (8,) * 10 + (10,) * 5
SUBSET = tuple(sum(V2_COUNTS[:k]) + j for k in range(15) for j in range(2))       # the first two stars of each cell
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(str(c) for c in V2_COUNTS),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "00:30:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


ARMS = {"head_draws": 512, "is_draws": "4096,16384", "flow_draws": "4096,16384", "flow_forms": "none,tmpd"}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    stages = []
    common = {**SELECTION, **ARMS, "indices": ",".join(map(str, SUBSET))}
    for s in STEPS:
        stages.append(Stage(f"export-{s}", "export-head", {"model_dir": TRAINING, "step": s}, resources=GENX))
        stages.append(Stage(f"arms-{s}", "production-is",
                            {**common, "head": f"{NAME}/export-{s}/model.eqx", "head_steps": SAMPLER_STEPS},
                            count=len(SUBSET), resources=GPU, depends_on=(f"export-{s}",)))
    last = STEPS[-1]
    for n in STEP_CURVE:
        stages.append(Stage(f"steps-{n}", "production-is",
                            {**common, "head": f"{NAME}/export-{last}/model.eqx", "head_steps": n},
                            count=len(SUBSET), resources=GPU, depends_on=(f"export-{last}",)))
    return Run(NAME, tuple(stages),
               description="Study 90: the network's methods along its training (5 checkpoints) and its integration "
                           "(32-256 steps), 30 gold stars")


NOISE_WORDS = ("A", "B", "C", "D", "E", "F")       # study 62's six validation noise levels, high noise to low


def validation_numbers(path=None) -> dict:
    """Study 62's validation loss, overall and at each of its six noise levels (log SNR), at a few steps of its
    training (``train-posterior``'s ``validation.json``, fetched by hand): numbers ``vlo…`` (A54, "Does the network
    improve with training"). The ε loss's floor at noise finer than any posterior structure is the number of
    parameters the head infers."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    path = path or support.DATA / "runs" / "template-head-lsp-gband-v0" / "train" / "model_00" / "validation.json"
    h = json.loads(Path(path).read_text())
    by_step = {r["step"]: r for r in h}
    steps = {"OneHundredK": 100_000, "FiveHundredK": 500_000, "OneM": 1_000_000, "TwoM": 2_000_000,
             "LastM": max(s for s in by_step if s < 4_000_000 or s == 4_000_000)}
    nums = {}
    levels = h[0]["validation_by_noise"]["log_snr"]
    for w, lam in zip(NOISE_WORDS, levels, strict=True):
        nums[f"vloLambda{w}"] = f"{lam:.1f}"
    for word, step in steps.items():
        r = by_step[step]
        nums[f"vlo{word}Overall"] = f"{r['validation_loss']:.3f}"
        for w, loss in zip(NOISE_WORDS, r["validation_by_noise"]["loss"], strict=True):
            nums[f"vlo{word}{w}"] = f"{loss:.3f}"
    nums["vloLastStep"] = f"{steps['LastM'] / 1e6:.1f}"
    support.replace_numbers("vlo", nums)
    return nums


if __name__ == "__main__":
    import sys
    if "--validation" in sys.argv[1:]:
        print(validation_numbers())
