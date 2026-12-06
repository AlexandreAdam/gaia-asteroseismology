"""
Study 92: where the likelihood's time goes on an A100 (lab notebook A54, "v3"; design
T1_production_rehearsal_and_dr4_first_look.md §1c).

Nested sampling's references are slow because the likelihood is: gold-v2's 168 four-dimensional runs took ≈ 10⁶ calls
in ≈ 18 steps, the sampler's job done well, at ≈ 335 calls a second on an A100; the grid's batched path reaches
≈ 1 400 (study 47), ≈ 0.7 ms of an A100 a call at best, for a star of 40–150 rows. Study 84's adversarial star (rich,
bright, an LSP five times its oscillation) did not finish two seven-dimensional runs in 8 hours. One call is ≈ 60
Gaussian likelihoods (the Laplace in the amplitude: 6 Newton steps by nested forward derivatives; the outlier EM run
twice), in float64. Before sizing gold-v3's LSP stars (part b) and studies 89–91, which all call this likelihood, each
factor is measured (``likelihood-profile``, ``tasks/likelihood_profile.py``):

  profile  4 tasks, study 84's stars (sparse faint, typical, rich bright physical, rich bright adversarial), each the
           model without and with the LSP: the reference's settings at batch 64, 512 (one NS step's deleted points)
           and 16 384 (the grid's): latency against throughput; then 3 Newton steps, none, the EM once, the EM off and
           float32 at 16 384, each one's log L against the reference's on the same rows (what a cheaper setting
           costs in nats); the compiled program's size; and 1–3 steps of the nested sampler itself. One A100 80 GB,
           1 CPU, 32 GB, 1 hour (the arms stop starting after 50 minutes: each compiles in 1–2 minutes, study 47).

**v1** (``likelihood-profile-v1``, after v0's reading): v0 found the likelihood latency-bound (1.0 ms a call at batch
512, one step's replaced points, 0.51 ms at 16 384) and the sampler at about half the kernel's rate. ``nested_runs``
now steps a star's runs together, one batch of every run's replaced points. v1 measures what that buys:

  batch    1 task, v0's typical star (stratum 7, S/N 0.77, 88 rows, outliers), the model without the LSP: the sampler
           alone (no arms), 8, 4 and 1 runs stepped together (the costliest first), 3 steps each (the first with the
           compilation, ≈ 6 minutes), each step timed: calls a second against the number of runs. One A100 80 GB,
           1 CPU, 32 GB, 2 hours (≈ 1 expected; no measurement starts after 100 minutes).

v1: worst case 2 A100-hours. On ceph one ``profile_000.json``. Read with ``--read`` (``--read v0`` for v0).

v0: worst case 4 A100-hours; expected ≈ 2–3. On ceph: four ``profile_<index>.json`` files (v0 wrote one shared file: three were overwritten), a few kB each. Read on the laptop (the
folder fetched) with ``python studies/92_likelihood_profile.py --read``: µs a call per arm and batch, and the nats each
cheaper setting moves log L.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/92_likelihood_profile.py --machine rusty
    gaia-seismo-jobs submit likelihood-profile-v1 --context --resources
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

NAME = "likelihood-profile-v1"
V0 = "likelihood-profile-v0"
STRATA, EPOCHS = "0,0.1,0.3,1,3,1e9", "0,55,95,1e9"
CELLS = {0: 1, 7: 1, 14: 2}                       # study 84's four stars
CELL_COUNTS = ",".join(str(CELLS.get(k, 0)) for k in range(15))
PROFILE = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": CELL_COUNTS, "epoch_strata": EPOCHS, "n_draw": 6000, "seed": 55,
           "lsp": True, "batch": 16384, "repeats": 3, "ns_iterations": 3, "max_minutes": 50.0}
LOCAL = {**PROFILE, "n_draw": 600, "stratum_counts": "1," + ",".join(["0"] * 14), "batch": 64, "repeats": 1,
         "ns_iterations": 1, "ns_live": 40, "arms": "baseline,newton0,float32"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
BATCH = {**PROFILE, "stratum_counts": ",".join("1" if k == 7 else "0" for k in range(15)), "arms": "",
         "models": "template", "ns_iterations": 3, "ns_batches": "8,4,1", "max_minutes": 100.0}
BATCH_LOCAL = {**BATCH, "n_draw": 600, "stratum_counts": "1," + ",".join(["0"] * 14), "ns_live": 40,
               "ns_iterations": 3, "ns_batches": "2,1"}
GPU_BATCH = {**GPU, "time": "02:00:00"}


def run(local: bool = False):
    """v1: the sampler with 1, 4 and 8 runs stepped together (module docstring)."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("batch", "likelihood-profile", BATCH_LOCAL if local else BATCH, count=1,
                            resources={} if local else GPU_BATCH),),
               description="Study 92 v1: nested sampling's calls a second with 1, 4 and 8 runs stepped together")


def run_v0(local: bool = False):
    """v0, as submitted on 2026-11-29 (its arms on study 84's four stars)."""
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(V0, (Stage("profile", "likelihood-profile", LOCAL if local else PROFILE,
                          count=1 if local else sum(CELLS.values()), resources={} if local else GPU),),
               description="Study 92: the likelihood's cost by factor (Laplace, EM, precision, batch) on study 84's stars")


def read(folder: Path | None = None) -> list[dict]:
    """Per star, model and arm: µs a call, calls a second, compile seconds, and the nats the arm moves log L."""
    import study_support as support
    folder = folder or (support.DATA / "runs" / V0 / "profile" if "v0" in sys.argv[1:] else
                        support.DATA / "runs" / NAME / "batch")
    rows = []
    for f in sorted(folder.glob("*/profile.json")) or sorted(folder.glob("profile*.json")):
        p = json.loads(f.read_text())
        print(f"star {p['index']} (stratum {p['stratum']}): S/N {p['snr']:.2f}, {p['rows']} rows, "
              f"outliers {p['outliers']}")
        for a in p["arms"]:
            if "error" in a:
                print(f"  {a['model']:8s} {a['arm']:9s} {a['batch']:6d}  error {a['error'][:80]}")
                continue
            row = {"star": p["index"], **{k: a.get(k) for k in ("model", "arm", "batch", "us_per_call",
                                                                 "calls_per_second", "seconds_first", "delta_max",
                                                                 "delta_spread")}, **a.get("hlo", {})}
            rows.append(row)
            d = (f"  Δ max {a['delta_max']:.1e} spread {a['delta_spread']:.1e}" if a.get("delta_max") is not None
                 else "")
            print(f"  {a['model']:8s} {a['arm']:9s} {a['batch']:6d}  {a['us_per_call']:9.1f} µs  "
                  f"{a['calls_per_second']:8.0f}/s  compile {a['seconds_first']:5.0f} s{d}")
        for ns in p["ns"]:
            if "step_seconds" in ns:                                 # v1: runs stepped together, each step timed
                s, c = ns["step_seconds"], ns["step_calls"]
                rate = f"{ns['calls_per_second']:.0f} calls/s" if ns["calls_per_second"] else "one step only"
                print(f"  {ns['model']:8s} NS {ns['runs']} runs: first step {s[0]:.0f} s; then "
                      + ", ".join(f"{a:.0f} s/{b}" for a, b in zip(s[1:], c[1:], strict=True)) + f": {rate}")
                rows.append({"star": p["index"], "model": ns["model"], "ns_runs": ns["runs"],
                             "calls_per_second": ns["calls_per_second"], "first_step": s[0]})
                continue
            r = ns["runs"]
            steps = [f"{b['seconds'] - a['seconds']:.0f} s, {b['calls'] - a['calls']} calls"
                     for a, b in zip(r, r[1:], strict=False)]
            print(f"  {ns['model']:8s} NS step: {'; '.join(steps) or 'one run only'}")
    return rows


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    read()
