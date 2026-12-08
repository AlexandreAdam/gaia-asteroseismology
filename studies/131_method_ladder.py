"""
Study 131: the method ladder, the inference tested piece by piece on simulated stars before DR4 again (2026-12-08,
Alexandre: "write the testing ladder into a cluster campaign"; PLAN T1.32).

The EM pilot on DR4 (study 115, ``em-dr4-v1``) ran every piece at once: the network, the noise model, the population
fit, the conditioned loop. Its round 1 failed on a wrong flag (fixed 2026-12-08), and round 0's law came out off the
textbook on a stratified sample with the old noise; nothing in it says which piece is right. The ladder runs the
pieces one at a time, on stars whose truth is known, each rung adding one piece to rungs already passed:

  rung 1   **the per-star stage** on a simulated DR4-like survey: does the network (network-dr4-v1, unguided, the null
           population), reweighted to the exact likelihood (NPE-IS, rung 1 of the fallback at 16 384 draws), recover
           each star's true (log ν_max, log Δν), and at what flag rate, by S/N?
  rung 2   **the population fit** on the same survey: the law from the true (log ν_max, log Δν) (exact per-star
           posteriors: the fit's and the selection term's own bias), and from the stage's draws (what the per-star
           stage costs). With exact posteriors the loop has nothing to do: the fit is direct, one step.
  rung 3   **the EM loop with the network**: rounds 1–3, each star's population from the round before
           (``population-centres``), the conditioned network's draws under it, the fit again. Does each round's law
           stay at the truth (or move to it), with the flag on k̂ of w N (``star-stage``, 2026-12-08)?
  rung 4   **the noise model's ablation** (PLAN T1.31): the per-star likelihood with each noise term on and off, on
           injections over S/N and on the pilots' giants. **Not built**: the likelihood's switches (T1.31 (a)) and the
           full noise model in the likelihood (the DR4 book's "What remains before the refit", step 4) come first.

Rungs 1 and 2 are one run (``LADDER_STEP=sim``, ``SIM``): study 66 v1's chain (the rehearsal under DR4's conditions:
simulated raw DR4 batches through the reader and the clean step, ψ through the scan law's join, the quiet stars'
instrument planted and fitted, T1's population and cut, light curves richer than the template, LSPs from OGLE donors)
at its law size (~3 000 stars drawn, ~2 000 kept), with network-dr4-v1's head (``em-dr4-v1/head/model.eqx``, the
training's latest checkpoint) under ``t1-dr4`` in place of study 62's under ``t1-v1``, and the fits on genx cores.
Study 66's own law run (``rehearsal-v1-law``, planned with study 62's network) was never submitted; this replaces it.
Rung 3 (``LADDER_STEP=em``, ``EM``) is study 115's loop on rung 1's stars, round 0 being rung 1's draws and rung 2's
fit; planned after rung 1 and 2 are read (autoslurm has no dependency on another run). Rung 4 refuses to plan.

**The reading, fixed before the data** (``--read``, after the fetch; numbers ``mld…``):

  rung 1   per star, against the truth (``truth.npz``'s ``logy``): (posterior median − truth) / posterior half-width in
           log ν_max and log Δν, by G quartile and spectrum kind (template, model N, model P); the share flagged and
           failed after rung 1; k̂ and effective draws. **Go**: in the brightest G half the pulls' median within ±0.3 and
           their robust width within 0.7–1.5; the flagged share after rung 1 below 20 %. The faint stars' posteriors are
           the prior's (S/N < 1): reported, not judged.
  rung 2   the four exponents' pulls (``fit.json``'s ``pulls_cells``) and the science budget's biases (study 66's
           ``budget_bias``) for the truth fit and the stage's fit. **Go**: the truth fit's pulls within ±2 (else the
           fit or the selection term is wrong, and nothing above it can be judged); the stage's within ±2.
  rung 3   each round's pulls and its step from the round before, the flagged share and k̂ per round. **Go**: every
           round's pulls within ±2 and no drift across rounds beyond the errors.
  The survey's LSPs come from OGLE donors and from t1-v1's LSP prior; ``t1-dr4`` bounds P_L below by 10/ν_c: the reading
  counts the stars whose true LSP lies outside t1-dr4's support (their likelihood cannot represent it).

Resources (``gaia-seismo-jobs show RUN --resources`` prints the bundle's): ``sim``, 19 jobs, 59 tasks, worst 82
A100-h and 113.5 CPU-h (the GPU tasks' cores included): the survey and the clean-up on genx (1 core each; the survey
32 GB, 4 h), 20 + 20 A100 tasks for the stage and rung 1 (2 h each, worst 80 A100-h; DR4's em-dr4-v1 took ~20 s a
star, so ~11 A100-h expected for ~2 000 stars, rung 1 on the flagged only), 7 fits on genx (16 GB, 3 h; a 300-star fit
took 38 s and 2.3 GB on the laptop), 2 predictive checks on an A100 (1 h). On ceph ~3 GB in ~200 files (the pilot's
survey, 100 stars and the same 30 000 quiet stars, was 1.2 GB; the stage's draws ~0.1 MB a star, twice).
``em``: 12 jobs, 3 rounds of a genx centre, 20 A100 tasks (1 h), a merge and a genx fit.

Usage (Alexandre; on the laptop, offline):

    LADDER_STEP=sim gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty
    gaia-seismo-jobs submit ladder-sim-v0 --context --resources
    LADDER_STEP=em gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty     # after sim is read
    gaia-seismo-jobs submit ladder-em-v0 --context --resources

Reference: the DR4 book (notes/dr4_book), "The EM pilot"; the lab notebook, A49 (the rehearsal v1); PLAN T1.32.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SIM = "ladder-sim-v0"
EM = "ladder-em-v0"
HEAD = "em-dr4-v1/head/model.eqx"       # network-dr4-v1's latest checkpoint, as em-dr4-v1 exported it
PRIOR = "t1-dr4"
STAGE = {"prior": PRIOR, "head": HEAD, "null_population": True}     # rung 1: the conditioned network unguided
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HDF5_USE_FILE_LOCKING": "FALSE"}
FIT_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "03:00:00", "environment": CPU_ENV}
STEPS = ("sim", "em", "ablation")


def _study(number: str, file: str):
    spec = importlib.util.spec_from_file_location(f"s{number}", Path(__file__).parent / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sim_run(local: bool = False):
    """Rungs 1 and 2 (module docstring): study 66 v1's chain at its law size, network-dr4-v1 under t1-dr4."""
    s66 = _study("66", "66_rehearsal_v1.py")
    return s66.run(local=local, size="law", run_name=SIM, stage_options=STAGE, fit_resources=FIT_CPU)


def em_spec() -> dict:
    """Rung 3's run in study 115's terms: round 0 is rung 1's merged draws (the stage and rung 1) and rung 2's fit."""
    sv = f"{SIM}/survey"
    thermo = f"{sv}/thermometer.npz"
    return {"name": EM, "prior": PRIOR, "head": HEAD, "base": f"{SIM}/merge1/stars.h5",
            "lightcurves": f"{SIM}/select/pilot.h5", "instrument": f"{SIM}/instrument/instrument.npz",
            "thermometer": thermo,
            "fit": {"truth": f"{sv}/truth.npz", "survey": f"{sv}/survey.json", "measurements": thermo,
                    "domain": "t1-box", "hold_out": True, "hold_out_sky": "none", "max_draws": 1024,
                    "maxiter": 10000},                    # rung 2's fit's options (study 66 v1's), so rounds compare
            "centres": {"measurements": thermo}, "fit0": f"{SIM}/fit/fit.npz", "tasks": 20, "hours": 1.0,
            "task_minutes": 50.0, "fit_resources": FIT_CPU}


def em_run(local: bool = False):
    """Rung 3 (module docstring): study 115's loop on rung 1's stars."""
    return _study("115", "115_em_conditioned.py").run(local=local, spec=em_spec())


def run(local: bool = False):
    """The rung ``LADDER_STEP`` names (one of ``STEPS``; ``sim`` by default)."""
    step = os.environ.get("LADDER_STEP", "sim")
    if step == "sim":
        return sim_run(local)
    if step == "em":
        return em_run(local)
    if step == "ablation":
        raise NotImplementedError("rung 4, the noise ablation (PLAN T1.31), needs the likelihood's switches and the "
                                  "full noise model in the per-star likelihood first")
    raise ValueError(f"LADDER_STEP={step!r}: one of {STEPS}")


if __name__ == "__main__":
    print(run().name)
