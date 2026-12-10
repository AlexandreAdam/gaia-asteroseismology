"""
Study 115: the population-conditioned network in an EM loop with the population fit (2026-12-03, Alexandre: "run EM on
this arm, so we get a sense of how well this does on fitting the population parameters"; PLAN T1.15 (c′)).

Study 95 v1's ``pop-seven-d`` is study 62's network trained with each star's population in its context, a Gaussian in
y = (log₁₀ ν_c, log₁₀ Δν), centre m and widths s: its draws target the star's posterior under that population,
p(θ | D, m, S) ∝ L π N(y; m, S), and on study 99's 130 gold stars it was the best network method by the law-level bias
(below the references' own floor) and the effective sample (about 3 times production's). Its draws are reweighted to
the exact likelihood as any NPE-IS draws (``star-stage --method npe-is``: the head's kernels, w = L π / q), so each
star's term in the population fit stays exact whatever population the head was given; a population far from the truth
costs effective draws, not bias. The loop:

    round 0     θ̂₀: the population fit on the unguided arm's draws (study 62's network, no population)
    round k     E: each star's population from θ̂_{k−1}, its predictive mean and width of y from its own (ℓ̂, τ̂, [Fe/H]^)
                   (``population-centres``), the conditioned network's draws under it (``star-stage --population``)
                M: θ̂_k, the population fit on those draws (``population-fit``)

   ============  ===================  ========================================================================
   stage         task                 what it does
   ============  ===================  ========================================================================
   fit-0         population-fit       (DR4 only) θ̂₀ on the unguided arm's merged draws
   centres-k     population-centres   each star's population under θ̂_{k−1} (1 genx task)
   stars-k       star-stage           the conditioned network on every star (``TASKS`` A100 tasks, 4 096 draws)
   merge-k       star-merge           the shards into ``stars.h5``
   fit-k         population-fit       θ̂_k on round k's draws (an A100, 64 GB; v2: a genx core)
   ============  ===================  ========================================================================

``ROUNDS`` rounds. What it shows, each round: θ̂_k and its errors (the exponents a_g, b_ν, a_ρ, b_Δν and the scatters),
its step from θ̂_{k−1}, each star's effective draws and k̂ (``is_ess``, ``k_hat`` in the merged file), and the share
flagged; on the rehearsal also each round's pulls against the true law (``fit.json``'s ``pulls_cells``) beside the
unguided fit's. Two runs:

  em-rehearsal-v0   on the rehearsal's law size (study 66 v1, ``rehearsal-v1-law``: 3 000 simulated stars under DR4's
                    conditions, the true law known): round 0 is that run's own ``fit`` (unguided NPE-IS and rung 1).
                    Submitted after ``rehearsal-v1-law``.
  em-dr4-v0         on the network's pilot (study 83, ``dr4-npe-pilot-v0``: ≤ 900 DR4 stars, unguided NPE-IS and rung
                    1), the fit as study 84's (T1's domain, the held-out sky out): a stratified pilot, so the law is a
                    check of the loop, not the result. **Superseded, not to be run** (2026-12-05): its head
                    (study 95's ``pop-seven-d``) and base were made under t1-v1 while it names t1-dr4, so star-stage's
                    ``load_head`` refuses it; em-dr4-v1 (network-dr4-v1, trained under t1-dr4, a t1-dr4 base) replaces
                    it.
  em-dr4-v1         (2026-12-06, Alexandre: "prepare the EM pilot with the network") on the grid pilot's 300 stars
                    (study 83's ``dr4-grid-pilot-v0``, so each round is scored against the grid posteriors and against
                    ``dr4-npe-pilot-v1``, the v0 network unguided on the same stars), with study 119 v1's network
                    (``network-dr4-v1``, conditioned with 15 % null populations) for both arms: round 0 is that network
                    run unguided (``stars-0``, ``--null-population``) and its fit, so the loop needs no other run; the
                    prior t1-dr4, the giants' instrument, thermometer v5, the fit leaving out the stars flagged for the
                    law (quality t1-v2). The old noise (giants-v1): a pilot of the loop, not the run (PLAN T1.30).
                    The head: the training's latest checkpoint (stage ``head``, ``export-head --step -1`` on
                    ``HEAD_CHECKPOINT``; Alexandre, 2026-12-06: "let's just pick the latest checkpoint"), the training
                    having stopped short of its 10⁶ steps; the first submission failed looking for
                    ``one-b/model_00.eqx``, which one-b would have exported in one-a's folder.

  em-dr4-v2         (2026-12-08, Alexandre: "replan the EM pilot") em-dr4-v1's rounds 1–3 again, the stage now flagging
                    a conditioned round on k̂ of w N(y; m, s) (``star-stage``; em-dr4-v1's round 1 lost every star to
                    k̂ of w alone: re-flagged from its draws, 196 of 300 kept, and refitted on the laptop, every
                    exponent toward the textbook; ``reflag``, ``refit``). Reuses em-dr4-v1's head
                    (``em-dr4-v1/head/model.eqx``), round 0's merged draws and its fit (``em-dr4-v1/fit-0``): round 0
                    is unconditioned, its flag was right. The same stars, prior, instrument (giants-v1, the old noise),
                    thermometer and quality; the fits on a genx core (measured: 2.3 GB, under a minute of CPU), the
                    stages 10 A100 tasks of 30 min (round 1 took ~7–10 min a task of 30 stars).

Usage (Alexandre; on the laptop, offline):

    EM_RUN=rehearsal gaia-seismo-jobs plan studies/115_em_conditioned.py --machine rusty
    gaia-seismo-jobs submit em-rehearsal-v0 --context --resources
    EM_RUN=dr4 gaia-seismo-jobs plan studies/115_em_conditioned.py --machine rusty
    gaia-seismo-jobs submit em-dr4-v0 --context --resources
    EM_RUN=dr4-v1 gaia-seismo-jobs plan studies/115_em_conditioned.py --machine rusty
    gaia-seismo-jobs submit em-dr4-v1 --context --resources
    EM_RUN=dr4-v2 gaia-seismo-jobs plan studies/115_em_conditioned.py --machine rusty
    gaia-seismo-jobs submit em-dr4-v2 --context --resources

then fetch each run's ``fit-*/fit.json`` and ``merge-*/stars.h5`` and read with
``python studies/115_em_conditioned.py --read RUN``. em-dr4-v2's figures for the DR4 book: ``python studies/115_em_conditioned.py v2-figures``
(emv01–03, numbers ``emv``).

Reference: the lab notebook, A67 ("The gold flows", the conditioned network) and A53 (guided sampling); PLAN T1.15 (c′).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dr4_inputs  # noqa: E402
import study_support as support  # noqa: E402

HEAD_CHECKPOINT = "network-dr4-v1/one-a/model_00"   # network-dr4-v1's training (one-b continues it in one-a's folder)
POP_HEAD = "network-variants-v1/pop-seven-d/model_00.eqx"   # study 95 v1's population-conditioned 7-D network
ROUNDS = 3
NPE = {"method": "npe-is", "head": POP_HEAD, "head_draws": 512, "is_draws": 4096, "batch": 64, "blend_prior": "fixed"}
GPU_ENV = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HDF5_USE_FILE_LOCKING": "FALSE"}


def gpu(hours: float, mem: str = "32G") -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": mem,
            "time": f"{int(hours):02d}:{int(60 * (hours % 1)):02d}:00", "environment": GPU_ENV}


def genx(mem: str, time: str) -> dict:
    return {"partition": "genx", "cpus_per_task": 1, "mem": mem, "time": time, "environment": CPU_ENV}


# each run's inputs: the base (unguided) arm's merged stage file, its light curves, instrument and thermometer (the
# head's context), the fit's measurements or truth, the stage's tasks and hours, and round 0's fit when the base run
# made it
_EM_DR4 = dr4_inputs.inputs_of("em-dr4-v0")
_EM_DR4_V1 = dr4_inputs.inputs_of("em-dr4-v1")
RUNS = {
    "rehearsal": {"name": "em-rehearsal-v0", "prior": "t1-v1", "base": "rehearsal-v1-law/merge1/stars.h5",
                  "lightcurves": "rehearsal-v1-law/select/pilot.h5",
                  "instrument": "rehearsal-v1-law/instrument/instrument.npz",
                  "thermometer": "rehearsal-v1-law/survey/thermometer.npz",
                  "fit": {"measurements": "rehearsal-v1-law/survey/thermometer.npz",
                          "truth": "rehearsal-v1-law/survey/truth.npz", "survey": "rehearsal-v1-law/survey/survey.json",
                          "domain": "t1", "max_draws": 1024, "maxiter": 10000},
                  "centres": {"measurements": "rehearsal-v1-law/survey/thermometer.npz"},
                  "fit0": "rehearsal-v1-law/fit/fit.npz", "tasks": 20, "hours": 2.0, "fit_hours": 4.0,
                  "task_minutes": 110.0},
    "dr4": {"name": "em-dr4-v0", "prior": _EM_DR4["prior"], "base": _EM_DR4["stars"],
            "lightcurves": "dr4-npe-pilot-v0/pilot/pilot.h5",
            "instrument": _EM_DR4["instrument"],
            "thermometer": _EM_DR4["thermometer"],
            "fit": {"measurements": _EM_DR4["thermometer"], "domain": "t1",
                    "hold_out_sky": "test", "max_draws": 1024, "maxiter": 10000},
            "centres": {"measurements": _EM_DR4["thermometer"]},
            "fit0": "", "tasks": 20, "hours": 1.0, "fit_hours": 4.0, "task_minutes": 50.0},
    "dr4-v1": {"name": "em-dr4-v1", "prior": _EM_DR4_V1["prior"], "head_from": HEAD_CHECKPOINT,
               "round0": True, "base": "em-dr4-v1/merge-0/stars.h5",
               "lightcurves": "dr4-grid-pilot-v0/pilot/pilot.h5",
               "instrument": _EM_DR4_V1["instrument"],
               "thermometer": _EM_DR4_V1["thermometer"],
               "fit": {"measurements": _EM_DR4_V1["thermometer"], "domain": "t1", "hold_out_sky": "test",
                       "quality": _EM_DR4_V1["quality"], "max_draws": 1024, "maxiter": 10000},
               "centres": {"measurements": _EM_DR4_V1["thermometer"]},
               "fit0": "", "tasks": 10, "hours": 1.0, "fit_hours": 4.0, "task_minutes": 50.0},
    # em-dr4-v1's rounds 1–3 again with the stage's corrected flag (2026-12-08): its head, round 0's draws and fit reused
    "dr4-v2": {"name": "em-dr4-v2", "prior": _EM_DR4_V1["prior"], "head": "em-dr4-v1/head/model.eqx",
               "base": "em-dr4-v1/merge-0/stars.h5",
               "lightcurves": "dr4-grid-pilot-v0/pilot/pilot.h5",
               "instrument": _EM_DR4_V1["instrument"],
               "thermometer": _EM_DR4_V1["thermometer"],
               "fit": {"measurements": _EM_DR4_V1["thermometer"], "domain": "t1", "hold_out_sky": "test",
                       "quality": _EM_DR4_V1["quality"], "max_draws": 1024, "maxiter": 10000},
               "centres": {"measurements": _EM_DR4_V1["thermometer"]},
               "fit0": "em-dr4-v1/fit-0/fit.npz", "tasks": 10, "hours": 0.5, "task_minutes": 25.0,
               "fit_cpu": True},
}


def run(local: bool = False, which: str | None = None, spec: dict | None = None):
    """The EM run (module docstring) for ``which`` (a key of ``RUNS``; ``EM_RUN`` by default). A run's fits go to a
    genx core when ``fit_cpu`` (measured 2026-12-08: em-dr4-v1's fit-0, 300 stars, 136 s on its A100, 38 s and 2.3 GB on
    the laptop's CPU), else to an A100. ``spec``: a run described as ``RUNS``' entries are, in place of ``which``.
    ``fit_resources`` in ``spec``: the fits' resources, in place of either."""
    from gaia_asteroseismology.tasks import Run, Stage
    if spec is not None:                               # another study's run (study 131's method ladder)
        r, which = spec, spec["name"]
    else:
        which = which or os.environ.get("EM_RUN", "rehearsal")
        if which not in RUNS:
            raise ValueError(f"EM_RUN={which!r}: one of {sorted(RUNS)}")
        r = RUNS[which]
    name = r["name"]
    res = (lambda spec: {}) if local else (lambda spec: spec)
    fit_res = r.get("fit_resources") or (genx("8G", "01:00:00") if r.get("fit_cpu")
                                         else gpu(r.get("fit_hours", 4.0), "64G"))
    stages = []
    fit_prev = r["fit0"]
    after_fit: tuple = ()
    head = r.get("head", POP_HEAD)
    before_stars: tuple = ()
    if r.get("head_from"):                             # the training's latest checkpoint as this run's head
        stages.append(Stage("head", "export-head", {"model_dir": r["head_from"], "step": -1},
                            resources=res(genx("16G", "00:30:00"))))
        head, before_stars = f"{name}/head/model.eqx", ("head",)
    if r.get("round0"):                                # round 0's draws in this run: the same network, unguided
        stage0 = {**NPE, "head": head, "prior": r["prior"], "lightcurves": r["lightcurves"],
                  "instrument": r["instrument"], "thermometer": r["thermometer"], "null_population": True,
                  "task_minutes": r["task_minutes"]}
        stages += [Stage("stars-0", "star-stage", stage0, count=r["tasks"], resources=res(gpu(r["hours"])),
                         depends_on=before_stars),
                   Stage("merge-0", "star-merge", {"from_stage": "stars-0", "from_count": r["tasks"]},
                         resources=res(genx("16G", "00:30:00")), depends_on=("stars-0",))]
        after_fit = ("merge-0",)
    if not fit_prev:                                   # round 0's fit in this run (the base run made none)
        stages.append(Stage("fit-0", "population-fit", {**r["fit"], "stars": r["base"]},
                            resources=res(fit_res), depends_on=after_fit))
        fit_prev, after_fit = f"{name}/fit-0/fit.npz", ("fit-0",)
    for k in range(1, ROUNDS + 1):
        stage = {**NPE, "head": head, "prior": r["prior"], "lightcurves": r["lightcurves"], "instrument": r["instrument"],
                 "thermometer": r["thermometer"], "population": f"{name}/centres-{k}/centres.npz",
                 "task_minutes": r["task_minutes"]}
        stages += [
            Stage(f"centres-{k}", "population-centres", {**r["centres"], "stars": r["base"], "fit": fit_prev},
                  resources=res(genx("8G", "00:20:00")), depends_on=after_fit),
            Stage(f"stars-{k}", "star-stage", stage, count=r["tasks"], resources=res(gpu(r["hours"])),
                  depends_on=(f"centres-{k}",)),
            Stage(f"merge-{k}", "star-merge", {"from_stage": f"stars-{k}", "from_count": r["tasks"]},
                  resources=res(genx("16G", "00:30:00")), depends_on=(f"stars-{k}",)),
            Stage(f"fit-{k}", "population-fit", {**r["fit"], "stars": f"{name}/merge-{k}/stars.h5"},
                  resources=res(fit_res), depends_on=(f"merge-{k}",)),
        ]
        fit_prev, after_fit = f"{name}/fit-{k}/fit.npz", (f"fit-{k}",)
    return Run(name, tuple(stages), description=f"Study 115: the population-conditioned network in an EM loop with "
                                                f"the population fit, {ROUNDS} rounds ({which})")


EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu", "log_s_nu", "log_s_dnu")


def read(name: str, root=support.DATA / "runs"):
    """Each round's θ̂ (the exponents and scatters) with its errors, the step from the round before, the pulls against
    the truth where the run has one, and the stars' effective draws and flagged share."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    base = root / name
    rows = []
    for k in range(ROUNDS + 1):
        path = base / f"fit-{k}" / "fit.json"
        if not path.exists():
            continue
        fit = json.loads(path.read_text())
        cells = fit["fit_cells"]
        row = {"round": k, **{e: (cells["theta"][e], cells["error"][e]) for e in EXPONENTS},
               "converged": cells.get("converged"), "stars": fit["stars_used"],
               "pulls": {e: (fit.get("pulls_cells") or {}).get(e) for e in EXPONENTS}}
        merged = base / f"merge-{k}" / "stars.h5"
        if merged.exists():
            st = ss.read(merged)["stars"]
            status = np.char.decode(np.asarray(st["status"]).astype("S8"))
            row.update(ess_median=float(np.nanmedian(st["is_ess"])), k_hat_median=float(np.nanmedian(st["k_hat"])),
                       flagged=float(np.mean(status == "flagged")))
        rows.append(row)
    for row in rows:
        print(f"round {row['round']}: {row['stars']} stars, converged {row['converged']}; "
              + ", ".join(f"{e} {v[0]:+.3f}±{v[1]:.3f}" for e, v in ((e, row[e]) for e in EXPONENTS))
              + (f"; ESS median {row['ess_median']:.0f}, k̂ median {row['k_hat_median']:.2f}, "
                 f"flagged {100 * row['flagged']:.1f} %" if "ess_median" in row else ""))
        if any(v is not None for v in row["pulls"].values()):
            print("   pulls: " + ", ".join(f"{e} {v:+.2f}" for e, v in row["pulls"].items() if v is not None))
    return rows


TEXTBOOK = {"a_g": 1.0, "b_nu": -0.5, "a_rho": 0.5, "b_dnu": 0.0}     # exponent_fit's textbook law
GRID_PILOT_STUDY = Path(__file__).parent / "112_bright_first_look.py"


def _stars(path):
    from gaia_asteroseismology.star_inference import star_stage as ss
    st = ss.read(path)["stars"]
    out = {k: np.asarray(st[k], float) for k in ("numax_16", "numax_50", "numax_84", "dnu_16", "dnu_50", "dnu_84",
                                                  "k_hat", "is_ess", "rung")}
    out["source_id"] = np.asarray(st["source_id"], np.int64)
    out["status"] = np.char.decode(np.asarray(st["status"]).astype("S8"))
    for k in ("pop_m_x", "pop_m_d", "pop_s_x", "pop_s_d"):
        out[k] = np.asarray(st[k], float)
    return out


def reflag(name: str = "em-dr4-v1", k: int = 1, k_hat_max: float = 0.7, root=support.DATA / "runs") -> Path:
    """Round k's merged stars flagged again from their stored draws, on k̂ of w N(y; m, s), the target the conditioned
    head was given, instead of k̂ of w = L π / q (2026-12-08: the stage flagged on the latter until then, and q's
    narrowness, s_d ≈ 0.03 dex against the data's 0.5, makes w heavy-tailed whatever the draws: round 1 lost every
    star). Writes ``merge-{k}-reflag/stars.h5``: the merged file with ``k_hat``, ``is_ess`` and ``status`` (ok or
    flagged, for stars with draws) recomputed as ``star-stage`` now does, and w's own k̂ and ESS in ``k_hat_star``,
    ``is_ess_star``."""
    import shutil

    import h5py

    from gaia_asteroseismology.amortized import importance_terms as it
    from gaia_asteroseismology.star_inference import star_stage as ss
    src = root / name / f"merge-{k}" / "stars.h5"
    out = root / name / f"merge-{k}-reflag" / "stars.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    stage = ss.read(src)
    st = stage["stars"]
    n = len(st["source_id"])
    status = np.char.decode(np.asarray(st["status"]).astype("S8")).astype(object)
    k_hat, ess = np.asarray(st["k_hat"], float).copy(), np.asarray(st["is_ess"], float).copy()
    k_star, ess_star = k_hat.copy(), ess.copy()
    for i in range(n):
        if int(st["draws_count"][i]) == 0 or status[i] not in ("ok", "flagged"):
            continue
        d = ss.star_draws(stage, i)
        log_w = np.asarray(d["log_l"], float) + np.asarray(d["log_pi"], float) - np.asarray(d["log_q"], float)
        z = np.asarray(d["z"], float)
        dens = it.population_density(*(float(st[c][i]) for c in ss.POPULATION_ROW))
        k_star[i], ess_star[i] = it.weight_diagnostics(log_w)
        k_hat[i], ess[i] = it.weight_diagnostics(log_w + np.where(np.isfinite(log_w), dens(z[:, 0], z[:, 1]), -np.inf))
        status[i] = "ok" if k_hat[i] <= k_hat_max else "flagged"
    with h5py.File(out, "r+") as f:
        g = f["stars"]
        for key, v in (("k_hat", k_hat), ("is_ess", ess), ("k_hat_star", k_star), ("is_ess_star", ess_star)):
            if key in g:
                del g[key]
            g.create_dataset(key, data=v)
        dtype = g["status"].dtype
        del g["status"]
        g.create_dataset("status", data=np.array(list(status), dtype=dtype))
    print(f"{name} round {k} reflagged: {int(np.sum(status == 'ok'))} ok, {int(np.sum(status == 'flagged'))} flagged; "
          f"k̂ median {np.nanmedian(k_hat):.2f} (w alone {np.nanmedian(k_star):.2f}), ESS median {np.nanmedian(ess):.0f} "
          f"(w alone {np.nanmedian(ess_star):.0f}) → {out}")
    return out


LOCAL_FIT = "em-dr4-v1-local"      # the laptop's fits of em-dr4-v1's rounds (``refit``)
QUALITY = ("dr4-quality-flags-v2/flags/quality.npz", "dr4-quality-flags-v1/flags/quality.npz")


def refit(name: str = "em-dr4-v1", stars: str = "merge-1-reflag", stage: str = "fit-1-reflag",
          root=support.DATA / "runs") -> dict:
    """A population fit of one of the run's merged stage files on the laptop, with fit-1's options (T1's domain, the
    held-out sky out, 1 024 draws a star, 10 000 iterations), thermometer v5's summary and the quality flags (v2, the
    run's, where fetched; else v1, which on these stars leaves out the same 5: 2026-12-08, both reproduce fit-0 within
    0.003 in every parameter).
    Writes ``LOCAL_FIT/<stage>/fit.json``; ~1 min."""
    from gaia_asteroseismology.tasks.runner import execute
    quality = next(q for q in QUALITY if (root / q).exists())
    execute("population-fit", run=LOCAL_FIT, stage=stage, index=0, count=1, output_root=root / LOCAL_FIT, force=True,
            options={"domain": "t1", "hold_out_sky": "test", "max_draws": 1024, "maxiter": 10000,
                     "measurements": str(root.resolve() / "dr4-thermometer-v5/thermo-summary/thermometer.npz"),
                     "quality": str(root.resolve() / quality), "stars": str(root.resolve() / name / stars / "stars.h5")})
    return json.loads((root / LOCAL_FIT / stage / "fit.json").read_text())


def pilot_figures(write: bool = True, name: str = "em-dr4-v1") -> dict:
    """emp01, the EM pilot read (Alexandre, 2026-12-07: the results "ought to be" in the DR4 book): round 0 (the network
    unguided, ``--null-population``) and round 1 (conditioned on round 0's fit) star by star, k̂ and effective draws and
    the share flagged, round 1 both as the stage flagged it (k̂ of w) and as it should have (k̂ of w N, ``reflag``); round 0's ν_max against the grid pilot and against ``dr4-npe-pilot-v1`` (the v0 network
    unguided, with rung 1); round 0's exponents against the textbook law; round 1's populations against round 0's
    posteriors (are the centres the network was given consistent with the data?). Numbers ``emp``."""
    import importlib.util

    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.conventions import per_day_to_microhertz as uhz
    runs = support.DATA / "runs"
    r0, r1 = (_stars(runs / name / f"merge-{k}" / "stars.h5") for k in (0, 1))
    reflagged = runs / name / "merge-1-reflag" / "stars.h5"
    rf = _stars(reflagged if reflagged.exists() else reflag(name))     # round 1 flagged on k̂ of w N (``reflag``)
    pv1 = _stars(runs / "dr4-npe-pilot-v1" / "merge1" / "stars.h5")
    fit = json.loads((runs / name / "fit-0" / "fit.json").read_text())
    cells = fit["fit_cells"]
    os.environ["FIRST_LOOK_RUN"] = "dr4-grid-pilot-v0"      # study 112 reads the grid pilot, not the bright grid
    spec = importlib.util.spec_from_file_location("s112", GRID_PILOT_STUDY)
    s112 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s112)
    grid = s112.grid_pilot_table()

    def match(a, b):
        ib = {int(x): i for i, x in enumerate(b["source_id"])}
        return np.array([ib.get(int(x), -1) for x in a["source_id"]])

    half = lambda t, q: (t[f"{q}_84"] - t[f"{q}_16"]) / 2        # noqa: E731
    j1 = match(r1, r0)
    cx = (r0["numax_50"][j1] - r1["pop_m_x"]) / np.hypot(r1["pop_s_x"], half(r0, "numax")[j1])
    cd = (r0["dnu_50"][j1] - r1["pop_m_d"]) / np.hypot(r1["pop_s_d"], half(r0, "dnu")[j1])
    jg = match(r0, grid)
    have = jg >= 0
    lg = np.full((r0["source_id"].size, 3), np.nan)
    lg[have] = grid["log_q"][jg[have]]
    ok0 = (r0["status"] == "ok") & np.all(np.isfinite(lg), 1)
    d = r0["numax_50"] - lg[:, 1]
    z = d / np.hypot(half(r0, "numax"), (lg[:, 2] - lg[:, 0]) / 2)
    jp = match(r0, pv1)
    both = ok0 & (jp >= 0)
    dp = r0["numax_50"] - np.where(jp >= 0, pv1["numax_50"][np.maximum(jp, 0)], np.nan)
    gw = (lg[:, 2] - lg[:, 0]) / 2
    nums = {"empStars": str(r0["source_id"].size),
            "empROk": str(int(np.sum(r0["status"] == "ok"))), "empRFlagged": str(int(np.sum(r0["status"] == "flagged"))),
            "empRKhat": f"{np.nanmedian(r0['k_hat']):.2f}", "empREss": f"{np.nanmedian(r0['is_ess']):.0f}",
            "empRWidth": f"{np.nanmedian(half(r0, 'numax')):.2f}",
            "empOneFlagged": str(int(np.sum(r1["status"] == "flagged"))),
            "empOneOk": str(int(np.sum(r1["status"] == "ok"))),
            "empOneKhat": f"{np.nanmedian(r1['k_hat']):.2f}", "empOneEss": f"{np.nanmedian(r1['is_ess']):.0f}",
            "empOneKhatOk": f"{np.nanmedian(r1['k_hat'][r0['status'][j1] == 'ok']):.2f}",
            "empReOk": str(int(np.sum(rf["status"] == "ok"))),
            "empReFlagged": str(int(np.sum(rf["status"] == "flagged"))),
            "empReKhat": f"{np.nanmedian(rf['k_hat']):.2f}", "empReEss": f"{np.nanmedian(rf['is_ess']):.0f}",
            "empReGained": str(int(np.sum((rf["status"] == "ok") & (r0["status"][match(rf, r0)] == "flagged")))),
            "empReLost": str(int(np.sum((rf["status"] == "flagged") & (r0["status"][match(rf, r0)] == "ok")))),
            "empSx": f"{np.nanmedian(r1['pop_s_x']):.2f}", "empSd": f"{np.nanmedian(r1['pop_s_d']):.2f}",
            "empDnuWidth": f"{np.nanmedian(half(r0, 'dnu')):.2f}",
            "empCentreZx": f"{np.nanmedian(np.abs(cx)):.1f}", "empCentreZd": f"{np.nanmedian(np.abs(cd)):.1f}",
            "empFitStars": str(fit["stars_used"]), "empFitDomain": str(fit["left_out"]["outside_domain"]),
            "empFitQuality": str(fit["left_out"]["quality"]),
            "empGridN": str(int(ok0.sum())), "empGridZOne": f"{100 * np.mean(np.abs(z[ok0]) < 1):.0f}",
            "empGridZTwo": f"{100 * np.mean(np.abs(z[ok0]) < 2):.0f}", "empGridDiff": f"{np.median(d[ok0]):+.2f}",
            "empGridWidth": f"{np.nanmedian(gw[ok0]):.2f}",
            "empPvDiff": f"{np.median(dp[both]):+.2f}", "empPvAbs": f"{np.median(np.abs(dp[both])):.2f}",
            "empPvFlagged": str(int(np.sum(pv1["status"] == "flagged"))),
            "empPvFirstFlagged": str(int(np.sum(pv1["rung"] > 0))),
            "empPvKhat": f"{np.nanmedian(pv1['k_hat']):.2f}", "empPvEss": f"{np.nanmedian(pv1['is_ess']):.0f}",
            "empPvWidth": f"{np.nanmedian(half(pv1, 'numax')):.2f}"}
    snr = np.full(r0["source_id"].size, np.nan)
    snr[have] = grid["snr"][jg[have]]
    for st, tag in (("ok", "Ok"), ("flagged", "Flag")):
        sel = (r0["status"] == st) & np.isfinite(gw)
        nums[f"emp{tag}Snr"], nums[f"emp{tag}GridWidth"] = f"{np.nanmedian(snr[sel]):.1f}", f"{np.median(gw[sel]):.2f}"
    for e, tag in (("a_g", "Ag"), ("b_nu", "Bnu"), ("a_rho", "Arho"), ("b_dnu", "Bdnu")):
        v, err = cells["theta"][e], cells["error"][e]
        nums[f"emp{tag}"], nums[f"emp{tag}Err"] = f"{v:+.2f}", f"{err:.2f}"
        nums[f"emp{tag}Pull"] = f"{(v - TEXTBOOK[e]) / err:+.1f}"
    for e, tag in (("log_s_nu", "Snu"), ("log_s_dnu", "Sdnu")):
        nums[f"emp{tag}"] = f"{np.exp(cells['theta'][e]):.3f}"
    one = runs / LOCAL_FIT / "fit-1-reflag" / "fit.json"      # round 1's fit on the re-flagged stars (``refit``)
    if one.exists():
        f1 = json.loads(one.read_text())
        c1 = f1["fit_cells"]
        nums["empRfStars"], nums["empRfDomain"] = str(f1["stars_used"]), str(f1["left_out"]["outside_domain"])
        for e, tag in (("a_g", "Ag"), ("b_nu", "Bnu"), ("a_rho", "Arho"), ("b_dnu", "Bdnu")):
            v, err = c1["theta"][e], c1["error"][e]
            nums[f"empRf{tag}"], nums[f"empRf{tag}Err"] = f"{v:+.2f}", f"{err:.2f}"
            nums[f"empRf{tag}Pull"] = f"{(v - TEXTBOOK[e]) / err:+.1f}"
            nums[f"empRf{tag}Step"] = f"{(v - cells['theta'][e]) / np.hypot(err, cells['error'][e]):+.1f}"
        for e, tag in (("log_s_nu", "Snu"), ("log_s_dnu", "Sdnu")):
            nums[f"empRf{tag}"] = f"{np.exp(c1['theta'][e]):.3f}"
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.45 * ps.WIDTH))
        bins = np.linspace(0, 3, 31)
        for t, lab, c, ls in ((pv1, "Earlier network", 0, "-"), (r0, "Round 0", 1, "-"),
                              (r1, r"Round 1, $\hat k$ of $w$", 3, "--"), (rf, r"Round 1, $\hat k$ of $wN$", 3, "-")):
            axs[0].hist(np.clip(t["k_hat"], 0, 2.99), bins, histtype="step", lw=2, ls=ls, color=ps.COLOURS[c],
                        label=lab)
        axs[0].axvline(0.7, color="k", ls=":", lw=1)
        axs[0].set(xlabel=r"$\hat k$ (weights reliable below 0.7)", ylabel="Stars", ylim=(0, 95))
        axs[0].legend(frameon=False, fontsize="small")
        m = np.isfinite(lg[:, 1]) & np.isfinite(r0["numax_50"])
        for st, c, lab in (("ok", 0, "kept"), ("flagged", 3, "flagged")):
            sel = m & (r0["status"] == st)
            axs[1].scatter(uhz(10 ** lg[sel, 1]), uhz(10 ** r0["numax_50"][sel]), s=8, color=ps.COLOURS[c], label=lab)
        lim = [0.1, 40]
        axs[1].plot(lim, lim, "k:", lw=1)
        axs[1].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"Grid $\nu_{\max}$ [$\mu$Hz]",
                   ylabel=r"Round 0 $\nu_{\max}$ [$\mu$Hz]")
        axs[1].legend(frameon=False, fontsize="small")
        fig.tight_layout()
        ps.save(fig, "emp01_em_pilot.pdf", write)
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("emp", nums)
    return nums


SAME_SET = ((2, 1), (3, 1), (1, 3))     # (round whose draws, round whose kept stars): the refits that split the swings


def with_status(name: str, k: int, from_k: int, root=support.DATA / "runs") -> str:
    """Round k's merged file with round ``from_k``'s statuses (which stars the fit keeps), by source_id: the same draws
    on another round's star set. Writes ``merge-{k}-set{from_k}/stars.h5``; returns that stage's name."""
    import shutil

    import h5py
    out = root / name / f"merge-{k}-set{from_k}" / "stars.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / name / f"merge-{k}" / "stars.h5", out)
    with h5py.File(root / name / f"merge-{from_k}" / "stars.h5", "r") as f:
        ref = dict(zip(f["stars/source_id"][:].astype(np.int64), f["stars/status"][:], strict=True))
    with h5py.File(out, "r+") as f:
        sid, dtype = f["stars/source_id"][:].astype(np.int64), f["stars/status"].dtype
        new = np.array([ref.get(int(s), b"failed") for s in sid], dtype=dtype)
        del f["stars/status"]
        f["stars"].create_dataset("status", data=new)
    return out.parent.name


def em_v2_figures(write: bool = True, name: str = "em-dr4-v2") -> dict:
    """em-dr4-v2 read (Alexandre, 2026-12-08: "put all of this in the book, with plots showing some of the posteriors at
    various rounds, showing the predicted vs expected and also showing the scaling law vs textbook"). emv01: six stars'
    ν_max posteriors (the weighted draws, w = L π / q) in rounds 0–3, beside the grid's 68 % interval, with the
    population each conditioned round was given. emv02: each kept star's ν_max (round 3's posterior median) against
    the fitted law's prediction from its (ℓ̂, τ̂, [Fe/H]^) (round 3's fit, ``predictive.moments``), and against the
    textbook scaling at 1.2 M☉ from its (L, T_eff) (study 112's ``expected_numax``). emv03: the four exponents round by
    round against the textbook, with the same draws refitted on another round's stars (``SAME_SET``, ``with_status``,
    ``refit``). Numbers ``emv``."""
    import importlib.util

    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.conventions import per_day_to_microhertz as uhz
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.rehearsal import measurements_of
    runs = support.DATA / "runs"
    paths = {0: runs / "em-dr4-v1" / "merge-0" / "stars.h5",
             **{k: runs / name / f"merge-{k}" / "stars.h5" for k in range(1, ROUNDS + 1)}}
    R = {k: _stars(p) for k, p in paths.items()}
    fits = {0: json.loads((runs / "em-dr4-v1" / "fit-0" / "fit.json").read_text()),
            **{k: json.loads((runs / name / f"fit-{k}" / "fit.json").read_text()) for k in range(1, ROUNDS + 1)}}
    same = {}
    for k, fk in SAME_SET:
        stage = f"v2-merge-{k}-set{fk}"
        out = runs / LOCAL_FIT / stage / "fit.json"
        same[(k, fk)] = json.loads(out.read_text()) if out.exists() else refit(name, with_status(name, k, fk), stage)
    os.environ["FIRST_LOOK_RUN"] = "dr4-grid-pilot-v0"
    spec = importlib.util.spec_from_file_location("s112", GRID_PILOT_STUDY)
    s112 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s112)
    grid = s112.grid_pilot_table()

    def match(a, b):
        ib = {int(x): i for i, x in enumerate(b["source_id"])}
        return np.array([ib.get(int(x), -1) for x in a["source_id"]])

    half = lambda t, q: (t[f"{q}_84"] - t[f"{q}_16"]) / 2        # noqa: E731
    nums = {}
    for k, t in R.items():
        nums[f"emvOk{'ABCD'[k]}"] = str(int(np.sum(t["status"] == "ok")))
        nums[f"emvFlagged{'ABCD'[k]}"] = f"{100 * np.mean(t['status'] == 'flagged'):.0f}"
        nums[f"emvEss{'ABCD'[k]}"] = f"{np.nanmedian(t['is_ess']):.0f}"
        nums[f"emvKhat{'ABCD'[k]}"] = f"{np.nanmedian(t['k_hat']):.2f}"
        nums[f"emvFit{'ABCD'[k]}"] = str(fits[k]["stars_used"])
        c = fits[k]["fit_cells"]
        for e, tag in (("a_g", "Ag"), ("b_nu", "Bnu"), ("a_rho", "Arho"), ("b_dnu", "Bdnu")):
            nums[f"emv{tag}{'ABCD'[k]}"] = f"{c['theta'][e]:+.2f}"
            nums[f"emv{tag}Err{'ABCD'[k]}"] = f"{c['error'][e]:.2f}"
        nums[f"emvSnu{'ABCD'[k]}"] = f"{np.exp(c['theta']['log_s_nu']):.3f}"
        nums[f"emvSdnu{'ABCD'[k]}"] = f"{np.exp(c['theta']['log_s_dnu']):.3f}"
    for (k, fk), f in same.items():
        c = f["fit_cells"]
        for e, tag in (("a_g", "Ag"), ("a_rho", "Arho"), ("b_dnu", "Bdnu")):
            nums[f"emvSame{tag}{'ABCD'[k]}{'ABCD'[fk]}"] = f"{c['theta'][e]:+.2f}"
    z_move, w_ratio = {}, {}
    for a, b in ((1, 2), (2, 3), (0, 3)):
        j = match(R[b], R[a])
        m = (j >= 0) & (R[b]["status"] == "ok") & (R[a]["status"][np.maximum(j, 0)] == "ok")
        z = (R[b]["numax_50"][m] - R[a]["numax_50"][j[m]]) / np.hypot(half(R[b], "numax")[m], half(R[a], "numax")[j[m]])
        z_move[(a, b)] = float(np.median(np.abs(z)))
        w_ratio[(a, b)] = float(np.median(half(R[b], "numax")[m] / half(R[a], "numax")[j[m]]))
        sa, sb = R[a]["status"][np.maximum(j, 0)], R[b]["status"]
        nums[f"emvSwap{'ABCD'[a]}{'ABCD'[b]}"] = str(int(np.sum((j >= 0) & (sa != sb) & np.isin(sa, ("ok", "flagged"))
                                                              & np.isin(sb, ("ok", "flagged")))))
    nums.update({"emvMoveBC": f"{z_move[(1, 2)]:.2f}", "emvMoveCD": f"{z_move[(2, 3)]:.2f}",
                 "emvMoveAD": f"{z_move[(0, 3)]:.2f}", "emvWidthAD": f"{w_ratio[(0, 3)]:.2f}"})
    jg = match(R[0], grid)
    j3 = match(R[0], R[3])
    both = (jg >= 0) & (j3 >= 0) & (R[0]["status"] == "ok") & (R[3]["status"][np.maximum(j3, 0)] == "ok")
    gw = (grid["log_q"][jg[both], 2] - grid["log_q"][jg[both], 0]) / 2
    fin = np.isfinite(gw)
    nums["emvGridWidthA"] = f"{np.median(half(R[0], 'numax')[both][fin] / gw[fin]):.2f}"
    nums["emvGridWidthD"] = f"{np.median(half(R[3], 'numax')[j3[both]][fin] / gw[fin]):.2f}"

    # emv02: round 3's kept stars against the fitted law (round 3's fit) and the textbook at 1.2 M☉
    t3 = R[3]
    keep = t3["status"] == "ok"
    with np.load(runs / "dr4-thermometer-v5" / "thermo-summary" / "thermometer.npz") as f:
        th = {k: f[k] for k in ("source_id", "ell", "tau", "cov", "feh_measured", "status")}
    tidx = {int(s): i for i, s in enumerate(th["source_id"])}
    has = keep & np.array([int(s) in tidx and th["status"][tidx[int(s)]] == 0 for s in t3["source_id"]])
    meas = measurements_of(t3["source_id"][has], th, None)
    with np.load(runs / name / f"fit-{ROUNDS}" / "fit.npz") as f:
        by_name = dict(zip((str(n) for n in f["names"]), np.asarray(f["theta"], float), strict=True))
    theta = np.array([by_name[n] for n in ef.NAMES], float)
    placeholder = [ef.components_from_truth(np.zeros(2))] * int(has.sum())
    data = ef.Survey.build(placeholder, meas["L_obs"], meas["T_obs"], meas["M_obs"], meas["F_obs"], meas["F_err"],
                           R_obs=meas["R_obs"])
    mean, sd = pr.moments(theta, data)
    observed = uhz(10 ** t3["numax_50"][has])
    lo, hi = uhz(10 ** t3["numax_16"][has]), uhz(10 ** t3["numax_84"][has])
    law = uhz(10 ** mean[:, 0])
    jg3 = match(t3, grid)
    textbook = np.where(jg3 >= 0, grid["expected"][np.maximum(jg3, 0)], np.nan)[has]
    tb = np.isfinite(textbook)
    from_logg = support.spectra_expected_numax(t3["source_id"][has])     # the spectra's log g (2026-12-10)
    tg = np.isfinite(from_logg)
    rg = np.log10(observed[tg] / from_logg[tg])
    rl, rt = np.log10(observed / law), np.log10(observed[tb] / textbook[tb])
    nums.update({"emvPredN": str(int(has.sum())), "emvPredLawMedian": f"{np.median(rl):+.2f}",
                 "emvPredLawRms": f"{1.4826 * np.median(np.abs(rl - np.median(rl))):.2f}",
                 "emvPredBookN": str(int(tb.sum())), "emvPredBookMedian": f"{np.median(rt):+.2f}",
                 "emvPredBookRms": f"{1.4826 * np.median(np.abs(rt - np.median(rt))):.2f}",
                 "emvPredWidth": f"{np.median(half(t3, 'numax')[has]):.2f}",
                 "emvPredLoggN": str(int(tg.sum())), "emvPredLoggMedian": f"{np.median(rg):+.2f}",
                 "emvPredLoggRms": f"{1.4826 * np.median(np.abs(rg - np.median(rg))):.2f}"})

    # emv01: six stars spanning the grid's S/N, kept in round 3 and with a grid interval
    snr = np.where(jg3 >= 0, grid["snr"][np.maximum(jg3, 0)], np.nan)
    gq = np.where((jg3 >= 0)[:, None], grid["log_q"][np.maximum(jg3, 0)], np.nan)
    cand = np.flatnonzero(keep & np.isfinite(snr) & np.all(np.isfinite(gq), 1))
    cand = cand[np.argsort(snr[cand])]
    pick = cand[np.linspace(0, cand.size - 1, 6).round().astype(int)][::-1]
    stages = {k: ss.read(p) for k, p in paths.items()}
    words = {0: "round 0 (unguided)", 1: "round 1", 2: "round 2", 3: "round 3"}
    with ps.style():
        fig, axs = plt.subplots(2, 3, figsize=(ps.WIDTH, 0.62 * ps.WIDTH))
        for ax, i in zip(axs.flat, pick):
            sid = int(t3["source_id"][i])
            ax.axvspan(*uhz(10 ** gq[i, [0, 2]]), color="0.85", lw=0, label="grid, 68 \\%")
            ax.axvline(uhz(10 ** gq[i, 1]), color="0.5", lw=1)
            edges = np.linspace(gq[i, 1] - 0.9, gq[i, 1] + 0.9, 46)
            for k in range(ROUNDS + 1):
                st = stages[k]["stars"]
                row = int(np.flatnonzero(np.asarray(st["source_id"], np.int64) == sid)[0])
                d = ss.star_draws(stages[k], row)
                lw = ss.draw_log_weights(d)
                ok = np.isfinite(lw)
                w = np.exp(lw[ok] - lw[ok].max())
                h, _ = np.histogram(d["z"][ok, 0], edges, weights=w)
                h = h / (h.sum() * np.diff(edges)[0])
                ax.stairs(h, uhz(10 ** edges), color=ps.COLOURS[k], lw=1.6, label=words[k])
                if k == ROUNDS:
                    m_x, s_x = float(st["pop_m_x"][row]), float(st["pop_s_x"][row])
                    xx = np.linspace(edges[0], edges[-1], 200)
                    ax.plot(uhz(10 ** xx), h.max() * np.exp(-0.5 * ((xx - m_x) / s_x) ** 2), ":", color="k", lw=1,
                            label="population given (round 3)")
            ax.set_xscale("log")
            ax.set_xlim(uhz(10 ** edges[[0, -1]]))
            ax.xaxis.set_minor_formatter(lambda v, _: "")
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.set_yticks([])
            ax.set_title(f"S/N {snr[i]:.1f}", fontsize="medium")
        for ax in axs[1]:
            ax.set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
        for ax in axs[:, 0]:
            ax.set_ylabel("Posterior density")
        h, lab = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize="small", bbox_to_anchor=(0.5, 0.0))
        ps.save(fig, "emv01_posteriors.pdf", write)

        for right, rsel, rtitle, name in ((textbook, tb, r"Textbook scaling, 1.2\,M$_\odot$", "emv02_predicted.pdf"),
                                          (from_logg, tg, r"Spectra's $\log g$", "emv02_predicted_logg.pdf")):
            emv02_figure(law, right, rsel, rtitle, observed, lo, hi, name, write)

        fig, axs = plt.subplots(1, 4, figsize=(ps.WIDTH, 0.42 * ps.WIDTH))
        labels = {"a_g": r"$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$", "b_dnu": r"$b_{\Delta\nu}$"}
        for ax, e in zip(axs, ("a_g", "b_nu", "a_rho", "b_dnu")):
            v = [fits[k]["fit_cells"]["theta"][e] for k in range(ROUNDS + 1)]
            s = [fits[k]["fit_cells"]["error"][e] for k in range(ROUNDS + 1)]
            ax.errorbar(range(ROUNDS + 1), v, yerr=s, fmt="o", ms=6, color=ps.COLOURS[0], capsize=3, label="each round")
            for (k, fk), f in same.items():
                if fk == 1:
                    ax.plot(k + 0.18, f["fit_cells"]["theta"][e], "o", mfc="white", ms=6, color=ps.COLOURS[2],
                            label="draws of that round, round 1's stars" if (k, fk) == (2, 1) else None)
            ax.axhline(TEXTBOOK[e], color=ps.COLOURS[3], ls="--", lw=1.5, label="textbook")
            lo_, hi_ = ax.get_ylim()
            pad = 0.08 * (max(hi_, TEXTBOOK[e]) - min(lo_, TEXTBOOK[e]))
            ax.set_ylim(min(lo_, TEXTBOOK[e] - pad), max(hi_, TEXTBOOK[e] + pad))
            ax.set_title(labels[e])
            ax.set_xticks(range(ROUNDS + 1))
            ax.set_xlabel("Round")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize="small", bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        ps.save(fig, "emv03_law.pdf", write)
    nums = {k: (rf"\ensuremath{{{v[0]}}}{v[1:]}" if v[:1] in "+-" else v) for k, v in nums.items()}   # maths signs
    print(json.dumps(nums, indent=1))
    if write:
        support.replace_numbers("emv", nums)
    return nums



def emv02_figure(law, right, rsel, rtitle, observed, lo, hi, name, write):
    """emv02: round 3's kept stars, measured ν_max against the fitted law (left) and against ``right`` (the textbook at
    1.2 M☉, or the spectra's log g; ``rtitle``)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH), sharey=True)
        lim = [0.15, 40]
        for ax, x, sel, title in ((axs[0], law, np.ones(law.size, bool), "Fitted law (round 3)"),
                                  (axs[1], right, rsel, rtitle)):
            ax.errorbar(x[sel], observed[sel], yerr=[observed[sel] - lo[sel], hi[sel] - observed[sel]], fmt="o", ms=3,
                        color=ps.COLOURS[0], ecolor="0.75", elinewidth=0.8)
            ax.plot(lim, lim, "k:", lw=1)
            ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title,
                   xlabel=r"Predicted $\nu_{\max}$ [$\mu$Hz]")
        axs[0].set_ylabel(r"Measured $\nu_{\max}$ [$\mu$Hz]")
        fig.tight_layout()
        ps.save(fig, name, write)


if __name__ == "__main__":
    if "--read" in sys.argv[1:]:
        read(sys.argv[sys.argv.index("--read") + 1])
    elif sys.argv[1:2] == ["pilot-figures"]:          # emp01: the EM pilot read, for the DR4 book
        pilot_figures()
    elif sys.argv[1:2] == ["reflag"]:                 # round 1's stars flagged on k̂ of w N (merge-1-reflag)
        reflag()
    elif sys.argv[1:2] == ["refit"]:                  # round 1's fit on the re-flagged stars, on the laptop
        refit()
    elif sys.argv[1:2] == ["v2-figures"]:             # emv01–03: em-dr4-v2 read, for the DR4 book
        em_v2_figures()
