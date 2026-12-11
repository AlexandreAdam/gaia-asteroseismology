"""
Study 132: why we read ν_max low above 3 µHz (PLAN T1.35 (4)). Is it the likelihood or the fit?

``kepler-tess-calibration-v1`` (study 127) is calibrated below 1 µHz and reads low above it: −0.15 dex at 1–3 µHz,
−0.42 at 3–6, −0.30 at 6–10, −0.79 at 10–20. None of its 210 stars settled, and 209 stopped at their 30 minutes, so
those posteriors are where the grid stood when time ran out. This study takes the budget out. On 14 of those stars it
computes the likelihood itself along ν_max (``star_inference.numax_profile``):

    Δ(ν) = log L(ν) − log L₀,      L(ν) = (1/n_u) Σ_k L(log₁₀ ν, u_k),

with L(x, u) the grid's own cell likelihood (the amplitude by Laplace, Q and s on their nodes, the outlier EM) on a
fixed lattice of 120 values of ν_c from 0.05 to 40 µHz and 8 values of u = log₁₀ (ν_c/Δν) over the prior's support,
and L₀ the star without oscillation.

**The stars** (``choose``) come from the calibration run: G 9.5–12.6 (inside v5's G bins and away from the G ≈ 13
window step), catalogue ν_max in four bins, two from Kepler and two from TESS per bin where both exist, drawn at
random (``SEED``):
- 0.3–1 µHz: 2, the controls (calibrated there);
- 3–6 µHz: 4 (Kepler only);
- 6–10 µHz: 4;
- 10–20 µHz: 4.

**Five arms per star** (``tasks.numax_profile``):
- **old:** giants-v1's floor and drift, as the calibration run;
- **old with the LSP:** the same with the LSP held at the run's posterior mean φ̄;
- **v5:** the one noise model, θ of the star's G bin from the per-star fit (``dr4-noise-v5-star-v2`` until v3 is
  read), around the drift v5 was fitted around;
- **v5 with the LSP:** the same with φ̄;
- **the twin:** the star's own epochs drawn under v5 at its catalogue ν_max, with the amplitude the real star favours
  there.

A transit present twice in the cleaned files (9 % of giants; the same time, two transit ids, values within their
errors) is kept once, the smaller error (the reader's rule 6, ``cleaning.same_time``; v0 ran it in the task).

**Laptop check (2026-12-11):** one star, catalogue 4.68 µHz, under v5 without the LSP. Δ is +173 nat at the
catalogue's value and +177 at 0.05 µHz. The twin peaks at the catalogue's value (+185). The likelihood without an LSP
prefers the lowest ν_c over the right one.

**Go/no-go, fixed before the data** (``read``), on the 12 stars above 3 µHz:
1. The profile peaks within 0.1 dex of the catalogue for ≥ 8 of 12 in an arm → that arm's likelihood is right, and
   the low readings are the fit's or its budget's (PLAN T1.35 (5); the grid's seeds).
2. Δ's maximum below half the catalogue's ν, by > 2 nat over Δ at the catalogue's, for ≥ 6 of 12 → the likelihood
   prefers low values. Which arm removes it names the cause:
   - v5 against old: the noise;
   - the LSP arms: a slow signal the template lacks;
   - the twins reading low too: Gaia's sampling.
3. Δ at the catalogue's ν_max < 2 nat in the best arm for ≥ 6 of 12 → the modes are not detectable there: T1 limited to
   ν_max below about 3 µHz for the first paper.
4. The controls peak within 0.1 dex in every arm, or the study's set-up is wrong.
5. The twins peak within 0.1 dex for ≥ 10 of 12, or the template cannot recover its own signal at Gaia's epochs.

**The run** (``numax-profile-v0``): 1 GPU job, 2 tasks of 7 stars, 1 A100 and 1 CPU, 32 GB, 2 h each. Per star, 5
arms of 960 cells at ~44 ms a cell (study 47) is ~4 min plus compilation, so ~45 min a task. Worst 4 GPU-hours.
Ceph: 2 npz of ~3 MB. Needs on ceph: the calibration run's ``pilot/pilot.h5`` and ``merge/stars.h5``, giants-v1's
instrument, ``dr4-quiet-refit-v2/unflagged``'s drift and ``dr4-noise-v5-star-v2/star-fit/``.

Usage:

    gaia-seismo-jobs plan studies/132_numax_profile.py --machine rusty
    gaia-seismo-jobs submit numax-profile-v0 --context --resources
    python studies/132_numax_profile.py --stars    # the chosen stars
    (the read, against the go/no-go above, is written once profile/ is fetched)

Reference: the DR4 book (notes/dr4_book), "Along the branch"; the model and the code (notes/model), Chapter B11,
"The adaptive grid"; PLAN T1.35 (4).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

_spec = importlib.util.spec_from_file_location("calibration", Path(__file__).resolve().parent /
                                               "127_kepler_tess_calibration.py")
calibration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibration)

NAME = "numax-profile-v0"
CALIBRATION = calibration.NAME
LIGHTCURVES = f"{CALIBRATION}/pilot/pilot.h5"
STAGE = f"{CALIBRATION}/merge/stars.h5"
INSTRUMENT = calibration.INSTRUMENT
DRIFT = "dr4-quiet-refit-v2/unflagged/instrument.npz"
NOISE_TABLE = "dr4-noise-v5-star-v2/star-fit"
G_RANGE = (9.5, 12.6)
BINS = (((0.3, 1.0), 2, 0), ((3.0, 6.0), 2, 2), ((6.0, 10.0), 2, 2), ((10.0, 20.0), 2, 2))   # (µHz, Kepler, TESS)
SEED = 132
PER_TASK = 7
LATTICE = {"nu_lo": 0.05, "nu_hi": 40.0, "n_x": 120, "n_u": 8}
RESOURCES = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
             "time": "02:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def candidates() -> dict:
    """The calibration run's stars with their catalogue ν_max [µHz], catalogue, G and status."""
    import h5py
    d = np.load(calibration.OUT / "stars.npz", allow_pickle=True)
    row = {int(v): i for i, v in enumerate(d["source_id"])}
    with h5py.File(support.DATA / "runs" / STAGE, "r") as f:
        sid = f["stars/source_id"][:]
        G, status = f["stars/G"][:], np.char.decode(f["stars/status"][:].astype("S8"))
    j = np.array([row[int(s)] for s in sid])
    return {"source_id": sid, "numax": d["numax"][j], "catalogue": d["catalogue"][j].astype(str), "G": G,
            "status": status}


def choose(c: dict | None = None, seed: int = SEED) -> dict:
    """The study's stars (module docstring): per bin, Kepler's then TESS's, the missing TESS stars taken from Kepler."""
    c = candidates() if c is None else c
    rng = np.random.default_rng(seed)
    ok = (c["G"] >= G_RANGE[0]) & (c["G"] < G_RANGE[1]) & (c["status"] != "failed")
    tess = c["catalogue"] == "hon21"
    picked = []
    for (lo, hi), n_k, n_t in BINS:
        inbin = ok & (c["numax"] >= lo) & (c["numax"] < hi)
        t = rng.permutation(np.flatnonzero(inbin & tess))[:n_t]
        k = rng.permutation(np.flatnonzero(inbin & ~tess))[:n_k + n_t - t.size]
        if k.size + t.size < n_k + n_t:
            raise ValueError(f"bin {lo}–{hi} µHz: {k.size + t.size} stars, {n_k + n_t} wanted")
        picked += [*k, *t]
    i = np.array(picked)
    return {k: v[i] for k, v in c.items()}


def run(local: bool = False, stars: dict | None = None):
    """The profiles (module docstring)."""
    from gaia_asteroseismology.tasks import Run, Stage
    s = choose() if stars is None else stars
    n = len(s["source_id"])
    options = {"lightcurves": LIGHTCURVES, "stage_file": STAGE, "instrument": INSTRUMENT, "drift": DRIFT,
               "noise_table": NOISE_TABLE, "prior": "t1-dr4", "per_task": PER_TASK, **LATTICE,
               "source_ids": ",".join(str(int(x)) for x in s["source_id"]),
               "truths": ",".join(f"{float(x):.4f}" for x in s["numax"])}
    count = -(-n // PER_TASK)
    return Run(NAME, (Stage("profile", "numax-profile", options, count=count, resources={} if local else RESOURCES),),
               description="Study 132: the likelihood along ν_max on 14 Kepler/TESS giants, two noises, LSP, twins")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stars", action="store_true", help="print the chosen stars")
    a = p.parse_args()
    if a.stars:
        s = choose()
        for i in range(len(s["source_id"])):
            print(f"{s['source_id'][i]}  {s['catalogue'][i]:6}  ν_max {s['numax'][i]:6.2f} µHz  G {s['G'][i]:.2f}")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
