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

**The read of v0 (2026-12-11):** above 3 µHz the likelihood is a plateau a decade wide, for the stars and their
twins alike: the twins peak at the catalogue on average (median 0.00 dex) but within 0.1 dex for only 5 of 12, so
Gaia's sampling alone leaves ν_max there weakly bound. The stars under v5 lean low (median −0.71 dex), the LSP held or
not: the star's light curve holds something its twin, drawn under the same θ, does not. v0's θ was the per-star fit
v2's, with one κ_W for all colours, and the weeks term is 13–45 % larger in the reddest third at G 11.25–13 (v4's
colour thirds); slow noise the model lacks reads as power at low ν_c.

**v1 (``numax-profile-v1``, ``STUDY132_RUN=v1``): the same 14 stars on the adopted noise.** Two stages, the arms
v5, v5 with the LSP, and the twin (the old noise is v0's, unchanged):
- ``profile-v3``: θ from the per-star fit v3 (``dr4-noise-v5-star-v3`` with bins 6 and 9 from ``-r1``), adopted
  2026-12-11;
- ``profile-colour``: θ from the per-star fit v5's colour arm (``dr4-noise-v5-star-v5/star-fit:colour``), κ_W at each
  star's BP − RP (κ_W γ^{c − 1}; the quiet stars reach BP − RP 1.8, three of the 14 are redder, by up to 0.25 mag).

Go/no-go, fixed before the data, on the 12 stars above 3 µHz:
1. The bias is the noise's if the stars' median offset moves from −0.71 dex to within 0.2 dex of the twins' in either
   stage; the colour's if only ``profile-colour`` moves it.
2. If neither moves it (median below −0.5 dex in both), the slow excess is not the weeks term's colour, and the
   decision on ν_max above 3 µHz (T1 limited, or a prior) is taken on v0's plateau.
3. The widths: the 2-nat sets are expected to stay a decade wide (the twins'); a stage that narrows the stars' sets
   to under 0.3 dex for ≥ 6 of 12 would mean the noise also hid information, and is read star by star.
4. The controls (0.3–1 µHz) peak within 0.1 dex in both stages, or the set-up is wrong.

**v1 failed (2026-12-11, first submission, jobs 7668250–1):** every task stopped at the noise table's drift check: the per-star fits' ``run.json`` is written where a run is planned, not on ceph. The study now reads each table's drift from the local ``run.json`` when it plans, refuses one other than ``DRIFT``, and passes it as ``table_drift``.

**v1's first run was void (2026-12-12, ``numax-profile-v1``, jobs 7668332–3):** both stages ran, and the stars' peaks
did not move (median −0.71 dex, as in v0). But between the stages, where κ_W doubles for the reddest stars, the cells'
log L(ν, u) changed by < 0.06 nat anywhere while L₀ moved by up to 18 nat: ``grid_evaluator._cell`` called ``_loglike``
without ``shared``, so the cells had no v5 kernel and L₀ (``constant_grids``) had it. Under the v5 arms (v0's, v1's, the
twins') Δ mixed two noise models; v0's ``old`` arm, one model throughout, stands (median −0.90 dex, 2-nat sets ~1.5 dex).
Fixed: ``CellEvaluator`` carries the star's ``shared_noise`` into every cell (test: ``test_the_adaptive_grid_s_cells_carry_v5``).
Rerun as ``numax-profile-v1-r1``, the same stages and go/no-go, with v5's terms ablated in ``profile-v3`` (Alexandre,
2026-12-12: "Instead of old, let's have the ablation with the v5 model, where we test the effect of removing each
term"): arms ``v5``, ``v5_no_T`` for each of its six terms T (white, fov, weeks, drift, early, large: v5 less T), ``v5_white``
(all four correlated terms off) and the twin; ``profile-colour`` keeps v5, v5 with the LSP and the twin (v0's LSP
changed nothing). Added before the data:
5. Read, no bar: each arm's median offset and 2-nat widths on the 12 stars above 3 µHz. A term whose removal moves the
   median by more than 0.2 dex from v5's is the term the peaks depend on; none → the plateau does not depend on the
   noise's terms, and (2) decides on v1-r1's v5.
6. The controls peak within 0.1 dex under v5 (as (4)); per arm, read beside it.

**v1-r1's run:** 2 GPU jobs. ``profile-v3``: 14 tasks of 1 star, 9 arms, 3 h each; ``profile-colour``: 7 tasks
of 2 stars, 3 arms, 2.5 h each; 1 A100, 1 CPU, 32 GB. The cells under v5 cost ~6.5× v1's (laptop, one star: 8 rows in
7.8 s against 1.2 s); v1's arms took 70–100 s a star on the A100, so ~11 min an arm now, ~1.5 h a ``profile-v3`` star
and ~1.1 h a ``profile-colour`` task. Worst 59.5 GPU-h, expected ~30; 16 GPUs at once, ~3–4 h of wall time. Ceph:
21 npz, ~10 MB in all.

**v1's run:** 2 GPU jobs (one a stage), each 2 tasks of 7 stars, 1 A100 and 1 CPU, 32 GB, 1 h each (v0's five arms
took 51–53 min a task; three arms ~35 min). Worst 4 GPU-hours. Ceph: 4 npz of ~2 MB. Needs on ceph v0's inputs and
``dr4-noise-v5-star-v3{,-r1}/star-fit/`` and ``dr4-noise-v5-star-v5/star-fit/`` (its colour arm's files).

Usage:

    gaia-seismo-jobs plan studies/132_numax_profile.py --machine rusty
    gaia-seismo-jobs submit numax-profile-v0 --context --resources
    STUDY132_RUN=v1 gaia-seismo-jobs plan studies/132_numax_profile.py --machine rusty
    gaia-seismo-jobs submit numax-profile-v1-r1 --context --resources
    python studies/132_numax_profile.py --stars    # the chosen stars
    python studies/132_numax_profile.py --read     # the read: nmp01-02, numbers nmp (after fetch)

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
NAME_V1 = "numax-profile-v1-r1"          # v1 rerun with the grid's cells under v5 (the first, numax-profile-v1, had none)
V1_TABLES = {"profile-v3": "dr4-noise-v5-star-v3/star-fit,dr4-noise-v5-star-v3-r1/star-fit",
             "profile-colour": "dr4-noise-v5-star-v5/star-fit:colour"}
V1_ABLATION = "v5_white,v5_no_white,v5_no_fov,v5_no_weeks,v5_no_drift,v5_no_early,v5_no_large"
V1_ARMS = {"profile-v3": f"v5,{V1_ABLATION},twin", "profile-colour": "v5,v5_lsp,twin"}    # r1: the ablation in v3's
V1_PER_TASK = {"profile-v3": 1, "profile-colour": 2}     # stars a task (r1: the cells under v5 cost ~6.5×, laptop)
V1_TIME = {"profile-v3": "03:00:00", "profile-colour": "02:30:00"}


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
    """The profiles (module docstring); with ``STUDY132_RUN=v1``, v1's (``run_v1``)."""
    import os
    if os.environ.get("STUDY132_RUN") == "v1":
        return run_v1(local, stars)
    if os.environ.get("STUDY132_RUN", "") not in ("", "v0"):
        raise ValueError(f"STUDY132_RUN={os.environ['STUDY132_RUN']!r}: v0 or v1")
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


def table_drift(table: str) -> str:
    """The drift ``table``'s runs were fitted around, read here from their ``run.json`` (written where they were
    planned; the cluster's storage has none) and checked to be ``DRIFT``, for the task to declare (v1 failed without)."""
    from gaia_asteroseismology.star_inference.noise_table import run_drift
    drifts = {run_drift(support.DATA / "runs" / d) for d in table.split(",") if d.strip()}
    if drifts != {DRIFT}:
        raise ValueError(f"{table}: fitted around {sorted(drifts)}, not {DRIFT}")
    return DRIFT


def run_v1(local: bool = False, stars: dict | None = None):
    """v1: the same stars under v3's θ and v5's colour arm's, three arms (module docstring)."""
    from gaia_asteroseismology.tasks import Run, Stage
    s = choose() if stars is None else stars
    base = {"lightcurves": LIGHTCURVES, "stage_file": STAGE, "instrument": INSTRUMENT, "drift": DRIFT,
            "prior": "t1-dr4", **LATTICE,
            "source_ids": ",".join(str(int(x)) for x in s["source_id"]),
            "truths": ",".join(f"{float(x):.4f}" for x in s["numax"])}
    n = len(s["source_id"])
    stages = tuple(Stage(name, "numax-profile", {**base, "arms": V1_ARMS[name], "per_task": V1_PER_TASK[name],
                                                    "noise_table": table, "table_drift": table_drift(table)},
                         count=-(-n // V1_PER_TASK[name]), resources={} if local else {**RESOURCES, "time": V1_TIME[name]})
                   for name, table in V1_TABLES.items())
    return Run(NAME_V1, stages, description="Study 132 v1: the likelihood along ν_max on v3's noise and v5's colour arm")


ARMS = ("old", "old_lsp", "v5", "v5_lsp", "twin")
FLAT = 2.0            # nat: the profile's set within this of its maximum


def profiles(name: str = NAME, stage: str = "profile") -> dict:
    """The fetched profiles (run ``name``'s ``stage``), the two tasks' stars together, ordered by catalogue ν_max: ``nu`` the
    lattice [µHz], ``truth`` [µHz], ``G``, and per arm Δ(ν) = log L(ν) − log L₀ (stars × lattice)."""
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    files = sorted((support.DATA / "runs" / name / stage).glob("profile_*.npz"))
    if not files:
        raise FileNotFoundError(f"{name}/{stage}/ not fetched")
    fs = [dict(np.load(f, allow_pickle=False)) for f in files]
    cat = {k: np.concatenate([f[k] for f in fs]) for k in ("source_id", "truth", "G", "bp_rp")}
    out = {"nu": per_day_to_microhertz(10 ** fs[0]["x"]), "source_id": cat["source_id"],
           "truth": per_day_to_microhertz(cat["truth"]), "G": cat["G"], "bp_rp": cat["bp_rp"]}
    arms = [k[:-len("_profile")] for k in fs[0] if k.endswith("_profile")]     # v1-r1's ablation arms too
    for a in arms:
        if not all(f[f"{a}_have"].all() for f in fs):
            continue
        out[a] = np.concatenate([f[f"{a}_profile"] - f[f"{a}_log_l0"][:, None] for f in fs])
    o = np.argsort(out["truth"])
    return {k: (v[o] if k != "nu" else v) for k, v in out.items()}


def summary(P: dict, arm: str) -> list:
    """Per star under one arm: the peak [µHz], Δ at the catalogue's ν_max, the maximum's height above it, the set within
    ``FLAT`` nat of the maximum [µHz], and Δ's best below half the catalogue's value less Δ at it."""
    lx = np.log10(P["nu"])
    rows = []
    for D, tr in zip(P[arm], P["truth"], strict=True):
        k = int(np.nanargmax(D))
        at = float(np.interp(np.log10(tr), lx, D))
        near = P["nu"][D >= D[k] - FLAT]
        rows.append({"peak": float(P["nu"][k]), "at_truth": at, "gap": float(D[k] - at),
                     "lo": float(near.min()), "hi": float(near.max()),
                     "low_excess": float(np.nanmax(D[P["nu"] < tr / 2]) - at)})
    return rows


def read(write: bool = True) -> dict:
    """The profiles against the go/no-go (module docstring), the DR4 book's section "The likelihood along ν_max"
    (Alexandre, 2026-12-11: "I do want to see the likelihood"). nmp01: each star's Δ(ν) under v5, the giants-v1 noise
    and its twin, each relative to its own maximum. nmp02: per star, the set within 2 nat of the maximum against the
    catalogue's ν_max. Numbers ``nmp``."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    P = profiles()
    S = {a: summary(P, a) for a in ARMS}
    n = len(P["truth"])
    above = [i for i in range(n) if P["truth"][i] > 3.0]
    ctrl = [i for i in range(n) if P["truth"][i] < 1.0]
    show = (("v5", "the star, v5", "k", 2.0, "-"), ("old", "the star, giants-v1", ps.COLOURS[1], 1.2, "--"),
            ("twin", "its twin", ps.COLOURS[3], 2.0, "-"))
    if write:
        with ps.style():
            fig, axes = plt.subplots(4, 4, figsize=(ps.WIDTH, ps.WIDTH * 1.05), sharex=True, sharey=True)
            for ax, i in zip(axes.flat, range(n)):
                for arm, lab, c, lw, ls in show:
                    ax.plot(P["nu"], P[arm][i] - np.nanmax(P[arm][i]), color=c, lw=lw, ls=ls, label=lab)
                ax.axvline(P["truth"][i], color=ps.COLOURS[0], lw=1.5)
                ax.axhline(-FLAT, color="0.6", lw=0.8, ls=":")
                ax.set_xscale("log")
                ax.set_ylim(-15, 1)
                ax.text(0.04, 0.06, f"{P['truth'][i]:.1f}\\,µHz", transform=ax.transAxes, fontsize=9)
            for ax in axes.flat[n:]:
                ax.axis("off")
            axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, loc="center", fontsize=9)
            for ax in axes[-1]:
                ax.set_xlabel("$\\nu_{\\max}$ [µHz]")
            for ax in axes[:, 0]:
                ax.set_ylabel("$\\Delta\\log L$ [nat]")
            fig.tight_layout()
            ps.save(fig, "nmp01_profiles.pdf", write)

            fig, ax = plt.subplots(figsize=(ps.WIDTH * 0.75, 4.2))
            for j, i in enumerate(range(n)):
                for arm, c, dy in (("v5", "k", 0.15), ("twin", ps.COLOURS[3], -0.15)):
                    s = S[arm][i]
                    ax.plot([s["lo"], s["hi"]], [j + dy] * 2, color=c, lw=3, solid_capstyle="butt",
                            label=("the star, v5" if arm == "v5" else "its twin") if j == 0 else None)
                    ax.plot(s["peak"], j + dy, "o", color=c, ms=4)
                ax.plot(P["truth"][i], j, "*", color=ps.COLOURS[0], ms=11,
                        label="catalogue $\\nu_{\\max}$" if j == 0 else None)
            ax.set_xscale("log")
            ax.set_yticks(range(n), [f"{t:.1f}" for t in P["truth"]], fontsize=9)
            ax.set(xlabel="$\\nu_{\\max}$ within 2 nat of the best [µHz]", ylabel="catalogue $\\nu_{\\max}$ [µHz]",
                   xlim=(0.04, 50))
            ax.legend(frameon=False, fontsize=9, loc="lower right")
            fig.tight_layout()
            ps.save(fig, "nmp02_flat_sets.pdf", write)

    def count(arm, test):
        return sum(test(S[arm][i], P["truth"][i]) for i in above)
    nums = {"nmpStars": str(n), "nmpAbove": str(len(above)), "nmpFlat": f"{FLAT:g}"}
    for arm, w in zip(ARMS, ("Old", "OldLsp", "Five", "FiveLsp", "Twin"), strict=True):
        nums[f"nmp{w}Peak"] = str(count(arm, lambda s, t: abs(np.log10(s["peak"] / t)) < 0.1))
        nums[f"nmp{w}Low"] = str(count(arm, lambda s, t: s["low_excess"] > 2))
        nums[f"nmp{w}Weak"] = str(count(arm, lambda s, t: s["at_truth"] < 2))
        nums[f"nmp{w}Ctrl"] = str(sum(abs(np.log10(S[arm][i]["peak"] / P["truth"][i])) < 0.1 for i in ctrl))
        nums[f"nmp{w}Offset"] = f"{np.median([np.log10(S[arm][i]['peak'] / P['truth'][i]) for i in above]):+.2f}"
    gaps = [S["v5"][i]["gap"] for i in above]
    nums.update({"nmpGapLo": f"{min(gaps):.1f}", "nmpGapHi": f"{max(gaps):.1f}",
                 "nmpGapMedian": f"{np.median(gaps):.1f}",
                 "nmpAtLo": f"{min(S['v5'][i]['at_truth'] for i in above):.0f}",
                 "nmpAtHi": f"{max(S['v5'][i]['at_truth'] for i in above):.0f}",
                 "nmpReachLow": str(sum(S["v5"][i]["lo"] < P["truth"][i] / 5 for i in above)),
                 "nmpTwinReachLow": str(sum(S["twin"][i]["lo"] < P["truth"][i] / 5 for i in above))})
    for w, i in zip("ABCDEFGHIJKLMN", range(n), strict=False):
        v, tw = S["v5"][i], S["twin"][i]
        nums.update({f"nmp{w}Truth": f"{P['truth'][i]:.2f}", f"nmp{w}G": f"{P['G'][i]:.2f}",
                     f"nmp{w}At": f"{v['at_truth']:.0f}", f"nmp{w}Gap": f"{v['gap']:.1f}",
                     f"nmp{w}Set": f"{v['lo']:.2g}--{v['hi']:.3g}", f"nmp{w}TwinSet": f"{tw['lo']:.2g}--{tw['hi']:.3g}",
                     f"nmp{w}TwinAt": f"{tw['at_truth']:.0f}"})
    if write:
        support.replace_numbers("nmp", nums)
    return nums


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stars", action="store_true", help="print the chosen stars")
    p.add_argument("--read", action="store_true", help="the read: figures nmp01-02 and numbers nmp (after fetch)")
    a = p.parse_args()
    if a.read:
        for k, v in read().items():
            print(k, v)
    elif a.stars:
        s = choose()
        for i in range(len(s["source_id"])):
            print(f"{s['source_id'][i]}  {s['catalogue'][i]:6}  ν_max {s['numax'][i]:6.2f} µHz  G {s['G'][i]:.2f}")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
