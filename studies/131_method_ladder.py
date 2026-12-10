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

**ladder-sim-v0's survey was too quiet** (read 2026-12-08): every posterior as wide as the prior (1.3 dex at every G,
DR4's 0.25–0.36), because the survey drew each giant's signal from the Kepler amplitude relation (0.86 ppt at 1 µHz),
5–6 times below DR4's giants at fixed νmax (median robust excess ŝ 2.0 ppt against DR4's 8.9 at the same median G): S/N
below 1 for nearly every star, a regime the DR4 pilots never ran in. Its truth fit passed (the fit and the selection term
are right); the stage's fit took the prior's law. **The amplitude calibration** (``calibrate``,
``amplitude_calibration``): DR4's ŝ (the pilot selection's ``candidates.npz``, 60 000 of 761 376 T1-range stars, the
noise re-based on the giants' floor of ``dr4-quiet-refit-v2``) fitted forward by the population's own amplitude model
(νmax from the thermometer with the simulation's scatter of true about expected, the LSP and large-amplitude shares, each
star's noise through the same estimator, an excess white noise): A₀ 5.0 ppt at 1 µHz, b −0.69, σ 0.09 dex with an LSP share of
0.1 (``population_model.AMPLITUDES["dr4"]``); the method recovers the simulation's own relation within 0.03 dex in A₀ and
0.05 in b. Figure lad01, numbers ``mla``.

**ladder-sim-v1 was cancelled before it ran** (2026-12-08): the audit of the simulation against DR4
(``design/simulation_vs_dr4_audit.md``) found its noise per epoch 2.6× DR4's (S/N median 1.4 against 3.7), which a
rung 0 on ŝ alone would have passed. **ladder-sim-v2** (``SURVEY``, ``INSTRUMENT``, ``FIT``; the audit's fixes A–I) makes
the survey DR4-like in its noise and its population too:

  A, F, I  the planted instrument is DR4's (``quiet_stars.DR4Instrument`` from ``dr4-quiet-refit-v2``): j₀ by G and
           colour, the sky term η, the daily drift, the giants' floor j_g (the stars' jitter max(j₀ e^η, j_g)); the
           reported errors σ_G(G) times a log-normal factor (median 0.24, σ_ln 0.24: DR4's giants' 0.44–0.63 ppt); the
           quiet stars with the same errors, DR4's variable share and outliers 0.3 %; the giants' ε log-uniform 0.1–1 %;
           the bad epochs at DR4's common dimming windows (``dr4-w1``, 5 % of rows inside dimmed by 10 ppt), which the
           clean step drops as on DR4. The instrument fitted as DR4's was (daily drift bins, ``star_excess``, DR4's G
           bins): on 4 000 laptop quiet stars it recovers the planted j₀ within 0.1 ppt and the drift's rms (0.18 ppt
           against 0.16).
  B, E     T1's population from DR4 (``population_inference/t1_dr4_table.py``, ``table``, ``dr4_table``): ℓ̂ over
           1.8–3.6, the branch's ridge and width in T_eff, each star's G, thermometer errors and A₀ from a DR4 donor
           (E(BP − RP) = 0.40 A₀), the large-amplitude share per bin (ŝ > 50 ppt) and their rms a power law above
           50 ppt (index 2.08, DR4's tail); the fits in the band (``domain: "t1"``) as DR4's.
  C        each LSP's period log-uniform over t1-dr4's support at the star's ν (``lsp_prior``), σ_L/A from the OGLE
           donors only (``ogle_share`` 1).
  G        the epoch library's transit loss 0.045 (DR4's n_g median 86, not 72).
  H        each giant's blend from its physical prior and the instrumental ψ floor (``BlendPrior``, ``ScanFloor``).

On the laptop (3 000 giants, 4 000 quiet stars, DR4's instrument as the fitted one) the extended rung 0 passes every
check: noise and S/N medians within 0.06 dex of DR4's in every G bin (v0: +0.31–0.43 and −0.72–−0.87 dex), n_g within
0.02 dex, BP − RP within 0.12 mag, the share above 50 ppt 1.4× DR4's (v0: 2.7×). Not fixed (the audit's later items): the
slow correlated noise (κ, ℓ: it enters with the likelihood's, T1.31), the intrinsic scatter about the law (an arm once
DR4's law gives a value), the G ≈ 11 excess.

Rungs 1 and 2 are one run (``LADDER_STEP=sim``, ``SIM``, now ``ladder-sim-v2``): study 66 v1's chain (the rehearsal under DR4's conditions:
simulated raw DR4 batches through the reader and the clean step, ψ through the scan law's join, the quiet stars'
instrument planted and fitted, T1's population and cut, light curves richer than the template, LSPs from OGLE donors)
at its law size (~3 000 stars drawn, ~2 000 kept), with network-dr4-v1's head (``em-dr4-v1/head/model.eqx``, the
training's latest checkpoint) under ``t1-dr4`` in place of study 62's under ``t1-v1``, and the fits on genx cores.
Study 66's own law run (``rehearsal-v1-law``, planned with study 62's network) was never submitted; this replaces it.
**The giants' floor check** (``LADDER_STEP=floor``, ``FLOOR``, ``ladder-floor-v0``; 2026-12-09, Alexandre: "Plan the
check"). ladder-sim-v2's rung 1 found 164 unflagged stars with a ν_max pull beyond 3 (8 %, 20–35 % below 1 µHz),
confidently wrong (half-width 0.13 dex against 0.28) and ~4.5 times too high, more often the redder the star at fixed
ν_max (10 / 28 / 47 % for BP − RP 2–2.5 / 2.5–3 / > 3 below 1 µHz), with a planted white noise of 1.18 ppt against the
0.71 the stage applied; the flagged share rises with colour likewise. The suspect: the survey plants the giants' floor
(``DR4_INSTRUMENT``'s ``giant_j0``, up to 6.4 ppt for the reddest), but the stage's instrument, fitted on the quiet
stars, has none, so the excess white noise is read as power at higher frequency. (DR4's own stage runs with a giants'
instrument, giants-v1.) The check: the same stars through v2's stage and rung 1 twice, once with v2's instrument
(``base``, the control: the head's draws are seeded by the star's row, so a subset must be rerun) and once with that
instrument plus the floor the survey planted (``floor``, ``instrument-giants --from-instrument``; the fitted instrument
interpolates the floor in G between bin centres where the survey stepped it, close but not exact). The stars
(``floor_sample``, ``ladder_floor_sample.py``): the 164 ``wrong``, 100 ``flagged`` drawn at random, and 100 ``control``
stars with pulls within ±2 matched to the wrong ones in ν_max and colour. **The reading, fixed before the data**:
the cause is **confirmed** if (i) ``base`` reproduces v2 (≥ 70 % of the wrong stars wrong again or flagged: else the
effect was the draws' noise), (ii) under ``floor`` at most 25 % of them are wrong and fewer than half of ``base``'s,
and (iii) the controls stay calibrated under ``floor`` (pull median within ±0.3, robust width 0.7–1.5); **refuted** if
``floor``'s wrong share is within 10 points of ``base``'s. The flagged stars' share still flagged after rung 1, ``base``
against ``floor``, says how much of v2's 33 % the floor explains (reported, not judged). If confirmed, ladder-sim-v3
builds the giants' instrument from the simulated giants as DR4's chain does (``instrument-giants --table``).

Rung 3 (``LADDER_STEP=em``, ``EM``) is study 115's loop on rung 1's stars, round 0 being rung 1's draws and rung 2's
fit; planned after rung 1 and 2 are read (autoslurm has no dependency on another run). Rung 4 refuses to plan.

**The reading, fixed before the data** (``--read``, after the fetch; numbers ``mld…``):

  rung 0   the survey against DR4 (``survey_check``, ``rung0 RUN``): the selected stars' ŝ quantiles (10, 25, 50, 75,
           90 %) in bins of expected νmax (``select/candidates.npz`` against the calibration's DR4 table); the noise per
           epoch and S/N medians in G bins 7.5–9.5–10.5–11.5–12.5–13.5, BP − RP and n_g at 5/50/95 %, the share with ŝ
           above 50 ppt, against DR4's (``data/ladder/rung0_dr4.json``, ``rung0-reference``). **Go**: ŝ medians within
           ±0.1 dex of DR4's in every bin of 0.3–10 µHz with ≥ 20 stars, noise, S/N and n_g within ±0.1 dex, BP − RP
           within 0.15 mag, the share above 50 ppt within a factor 1.5; otherwise rungs 1–3 test another survey than
           DR4's and are not read.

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
  The survey's LSP periods lie within ``t1-dr4``'s support (fix C); their σ_L/A are the OGLE donors' (median 0.62,
  DR4's ~0.25 from em-dr4-v2: the reading reports rung 1's pulls by σ_L/A).

Resources (``gaia-seismo-jobs show RUN --resources`` prints the bundle's): ``sim``, 19 jobs, 59 tasks, worst 82
A100-h and 113.5 CPU-h (the GPU tasks' cores included): the survey and the clean-up on genx (1 core each; the survey
32 GB, 4 h), 20 + 20 A100 tasks for the stage and rung 1 (2 h each, worst 80 A100-h; DR4's em-dr4-v1 took ~20 s a
star, so ~11 A100-h expected for ~2 000 stars, rung 1 on the flagged only), 7 fits on genx (16 GB, 3 h; a 300-star fit
took 38 s and 2.3 GB on the laptop), 2 predictive checks on an A100 (1 h). On ceph ~3 GB in ~200 files (the pilot's
survey, 100 stars and the same 30 000 quiet stars, was 1.2 GB; the stage's draws ~0.1 MB a star, twice).
``em``: 12 jobs, 3 rounds of a genx centre, 20 A100 tasks (1 h), a merge and a genx fit.

Usage (Alexandre; on the laptop, offline):

    python studies/131_method_ladder.py calibrate                                       # the amplitude law, lad01
    python studies/131_method_ladder.py v0-figures                                      # v0's read, lad02-03
    python studies/131_method_ladder.py table                                           # t1_dr4_table.py (B, E)
    python studies/131_method_ladder.py rung0-reference                                 # DR4's rung-0 numbers
    LADDER_STEP=sim gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty
    gaia-seismo-jobs submit ladder-sim-v2 --context --resources
    python studies/131_method_ladder.py rung0 ladder-sim-v2                             # rung 0, after the fetch
    python studies/131_method_ladder.py v2-figures                                      # v2's read, lad04-06
    python studies/131_method_ladder.py v2-diagnosis                                    # where v2 fails, lad07
    python studies/131_method_ladder.py floor-sample                                    # ladder_floor_sample.py
    LADDER_STEP=floor gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty
    gaia-seismo-jobs submit ladder-floor-v0 --context --resources
    LADDER_STEP=em gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty     # after sim is read
    gaia-seismo-jobs submit ladder-em-v0 --context --resources

Reference: the DR4 book (notes/dr4_book), "The EM pilot"; the lab notebook, A49 (the rehearsal v1); PLAN T1.32.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SIM_V0 = "ladder-sim-v0"                # the Kepler amplitude relation: too quiet (module docstring)
SIM_V1 = "ladder-sim-v1"                # DR4's amplitudes, the rest v0's: cancelled before it ran (noise 2.6× DR4's)
SIM = "ladder-sim-v2"
DR4_INSTRUMENT = "dr4-quiet-refit-v2/instrument/instrument.npz"     # planted as the survey's instrument (fixes A, F)
SURVEY = {"amplitude": "dr4", "lsp_fraction": 0.1,      # the survey's amplitudes as DR4's (``amplitude_calibration``)
          "instrument": DR4_INSTRUMENT,                 # DR4's noise, drift, outliers, blends, epochs (A, F, G, H, I)
          "t1_table": "dr4",                            # DR4's luminosity function, branch, errors, A₀, LPV tail (B, E)
          "lsp_prior": "t1-dr4", "ogle_share": 1.0}     # LSP periods within t1-dr4's support, σ_L/A the donors' (C)
INSTRUMENT = {"drift_bin": 1.0, "star_excess": True,    # fitted as DR4's quiet stars were (dr4-quiet-refit-v2): the
              "g_edges": "7.5,8.5,9.5,10.5,10.8,11.6,12.5,13.5",      # drift in daily bins (F), each variable
              "iterations": 4, "no_scale_check": True}  # star's own excess, DR4's G bins
FIT = {"domain": "t1"}                                  # the band, as DR4's fits (B)
EM = "ladder-em-v0"
HEAD = "em-dr4-v1/head/model.eqx"       # network-dr4-v1's latest checkpoint, as em-dr4-v1 exported it
PRIOR = "t1-dr4"
STAGE = {"prior": PRIOR, "head": HEAD, "null_population": True}     # rung 1: the conditioned network unguided
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HDF5_USE_FILE_LOCKING": "FALSE"}
FIT_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "03:00:00", "environment": CPU_ENV}
INSTRUMENT_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "02:00:00",    # 59 s, 1.2 GB on 4 000
                  "environment": CPU_ENV}                                                     # quiet stars (laptop)
FLOOR = "ladder-floor-v0"
FLOOR_TASKS = 4                         # A100 tasks per pass: ~91 stars of ~15 s (rung 1: ~40 % of them, ~36 s)
STEPS = ("sim", "em", "floor", "ablation")


def _study(number: str, file: str):
    spec = importlib.util.spec_from_file_location(f"s{number}", Path(__file__).parent / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sim_run(local: bool = False):
    """Rungs 1 and 2 (module docstring): study 66 v1's chain at its law size, network-dr4-v1 under t1-dr4."""
    s66 = _study("66", "66_rehearsal_v1.py")
    return s66.run(local=local, size="law", run_name=SIM, stage_options=STAGE, fit_resources=FIT_CPU,
                   survey_options=SURVEY, instrument_options=INSTRUMENT, instrument_resources=INSTRUMENT_CPU,
                   fit_options=FIT)


def em_spec() -> dict:
    """Rung 3's run in study 115's terms: round 0 is rung 1's merged draws (the stage and rung 1) and rung 2's fit."""
    sv = f"{SIM}/survey"
    thermo = f"{sv}/thermometer.npz"
    return {"name": EM, "prior": PRIOR, "head": HEAD, "base": f"{SIM}/merge1/stars.h5",
            "lightcurves": f"{SIM}/select/pilot.h5", "instrument": f"{SIM}/instrument/instrument.npz",
            "thermometer": thermo,
            "fit": {"truth": f"{sv}/truth.npz", "survey": f"{sv}/survey.json", "measurements": thermo,
                    "domain": "t1", "hold_out": True, "hold_out_sky": "none", "max_draws": 1024,
                    "maxiter": 10000},                    # rung 2's fit's options (study 66 v1's), so rounds compare
            "centres": {"measurements": thermo}, "fit0": f"{SIM}/fit/fit.npz", "tasks": 20, "hours": 1.0,
            "task_minutes": 50.0, "fit_resources": FIT_CPU}


def em_run(local: bool = False):
    """Rung 3 (module docstring): study 115's loop on rung 1's stars."""
    return _study("115", "115_em_conditioned.py").run(local=local, spec=em_spec())


def floor_sample(write: bool = True, seed: int = 131) -> dict:
    """The giants' floor check's stars (module docstring) from ladder-sim-v2's fetched files: every unflagged star with
    a ν_max pull beyond 3 (``wrong``), 100 flagged ones at random, and 100 controls (pull within ±2) matched to the
    wrong ones in log ν_max (0.1 dex) and BP − RP (0.2 mag), nearest first; written as ``ladder_floor_sample.py``."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    root = Path(__file__).resolve().parent.parent / "data" / "runs" / SIM
    st = ss.read(root / "merge1" / "stars.h5")["stars"]
    status = np.char.decode(np.asarray(st["status"]).astype("S8"))
    sid = np.asarray(st["source_id"], np.int64)
    with np.load(root / "survey" / "truth.npz") as f:
        index = {int(x): i for i, x in enumerate(f["source_id"])}
        truth = np.asarray(f["logy"][:, 0], float)[[index[int(x)] for x in sid]]
    ok = status == "ok"
    lo, md, hi = (np.asarray(st[f"numax_{q}"], float) for q in ("16", "50", "84"))
    pull = (md - truth) / np.where(md > truth, md - lo, hi - md)
    wrong = ok & (np.abs(pull) > 3)
    colour = np.asarray(st["bp_rp"], float)
    rng = np.random.default_rng(seed)
    flagged = np.sort(sid[rng.choice(np.flatnonzero(~ok), 100, replace=False)])
    pool = list(np.flatnonzero(ok & (np.abs(pull) < 2)))
    control = []
    for i in rng.permutation(np.flatnonzero(wrong))[:100]:
        d = np.hypot((truth[pool] - truth[i]) / 0.1, (colour[pool] - colour[i]) / 0.2)
        control.append(int(sid[pool.pop(int(np.argmin(d)))]))
    out = {"wrong": sorted(int(x) for x in sid[wrong]), "flagged": [int(x) for x in flagged],
           "control": sorted(control)}
    if write:
        body = "\n".join(f"{k.upper()} = {tuple(v)!r}" for k, v in out.items())
        (Path(__file__).resolve().parent / "ladder_floor_sample.py").write_text(
            f'''"""The giants' floor check's stars (study 131, ``floor_sample``; generated, do not edit): ladder-sim-v2's source_ids.

``WRONG``: unflagged, ν_max pull beyond 3 ({len(out["wrong"])}); ``FLAGGED``: flagged after rung 1, at random
({len(out["flagged"])}); ``CONTROL``: pull within ±2, matched to the wrong ones in ν_max and colour ({len(out["control"])}).
"""
{body}
''')
    return {k: len(v) for k, v in out.items()}


def floor_run(local: bool = False):
    """The giants' floor check (module docstring): v2's stage and rung 1 on the sample, with v2's instrument and with the
    floor the survey planted."""
    import ladder_floor_sample as sample

    from gaia_asteroseismology.tasks import Run, Stage
    v2 = {st.name: st for st in sim_run(local).stages}
    ids = ",".join(str(x) for x in sample.WRONG + sample.FLAGGED + sample.CONTROL)
    pilot = f"{FLOOR}/select/pilot.h5"
    instruments = {"base": f"{SIM}/instrument/instrument.npz", "floor": f"{FLOOR}/floor-instrument/instrument.npz"}
    hour = {**v2["stars"].resources, "time": "01:00:00"}
    stages = [Stage("floor-instrument", "instrument-giants",
                    {"instrument": instruments["base"], "from_instrument": DR4_INSTRUMENT},
                    resources={**INSTRUMENT_CPU, "mem": "4G", "time": "00:15:00"}),
              Stage("select", "pilot-select", {**v2["select"].config, "clean": f"{SIM}/clean-list",
                                               "instrument": instruments["base"], "domain": "none",
                                               "thermometer": "", "source_ids": ids},
                    resources=v2["select"].resources)]
    for arm, inst in instruments.items():
        after = ("select", "floor-instrument") if arm == "floor" else ("select",)
        stages += [Stage(f"stars-{arm}", "star-stage", {**v2["stars"].config, "lightcurves": pilot, "instrument": inst},
                         count=FLOOR_TASKS, resources=hour, depends_on=after),
                   Stage(f"merge-{arm}", "star-merge", {"from_stage": f"stars-{arm}", "from_count": FLOOR_TASKS},
                         resources=v2["merge"].resources, depends_on=(f"stars-{arm}",)),
                   Stage(f"rung1-{arm}", "star-stage", {**v2["rung1"].config, "lightcurves": pilot, "instrument": inst,
                                                         "fallback_from": f"{FLOOR}/merge-{arm}/stars.h5"},
                         count=FLOOR_TASKS, resources=hour, depends_on=(f"merge-{arm}",)),
                   Stage(f"merge1-{arm}", "star-merge", {"from_stage": f"rung1-{arm}", "from_count": FLOOR_TASKS,
                                                         "over_stage": f"merge-{arm}"},
                         resources=v2["merge1"].resources, depends_on=(f"rung1-{arm}",))]
    return Run(FLOOR, tuple(stages), description="Study 131: the giants' floor check on ladder-sim-v2's wrong stars")


def run(local: bool = False):
    """The rung ``LADDER_STEP`` names (one of ``STEPS``; ``sim`` by default)."""
    step = os.environ.get("LADDER_STEP", "sim")
    if step == "sim":
        return sim_run(local)
    if step == "em":
        return em_run(local)
    if step == "floor":
        return floor_run(local)
    if step == "ablation":
        raise NotImplementedError("rung 4, the noise ablation (PLAN T1.31), needs the likelihood's switches and the "
                                  "full noise model in the per-star likelihood first")
    raise ValueError(f"LADDER_STEP={step!r}: one of {STEPS}")


# ------------------------------------------------------------------------------ the amplitude calibration (rung 0)

DR4_CANDIDATES = "dr4-npe-pilot-v0/pilot/candidates.npz"       # every T1-range star's ŝ, S/N, G epochs (pilot-select)
DR4_SELECT_INSTRUMENT = "dr4-bright-grid-v0/instrument/instrument.npz"    # the instrument that ŝ was measured under
DR4_NOISE = "dr4-quiet-refit-v2/instrument/instrument.npz"       # the giants' floor on the daily-drift instrument
DR4_THERMOMETER = "dr4-thermometer-v5/thermo-summary/thermometer.npz"
NU_BINS = np.array([0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 30.0])  # expected νmax [µHz]
QUANTILES = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
SAMPLE, D2U = 60_000, 11.574074074074074


def expected_numax(ell, log_teff, mass: float = 1.2):
    """ν_max,exp [µHz] = 3090 µHz × M (T_eff / 5772 K)^3.5 / (L / L☉), the thermometer's (ℓ̂, log T̂_eff)."""
    return 3090.0 * mass * (10 ** np.asarray(log_teff) / 5772.0) ** 3.5 / 10 ** np.asarray(ell)


def _thermometer(path, source_id):
    with np.load(path) as th:
        row = {int(s): k for k, s in enumerate(th["source_id"])}
        k = np.array([row[int(s)] for s in source_id])
        return th["ell"][k], th["tau"][k]


def _noise_variance(scale, snr, g):
    """Each star's noise variance per epoch v = (ŝ / S/N)²; where ŝ is 0, the median of its G bin's."""
    v = np.where(scale > 0, (scale / np.where(snr > 0, snr, 1.0)) ** 2, np.nan)
    edges = np.arange(7.5, 13.6, 0.25)
    b = np.clip(np.digitize(g, edges), 1, edges.size - 1)
    med = {j: np.nanmedian(v[b == j]) for j in np.unique(b)}
    return np.where(np.isfinite(v), v, np.array([med[j] for j in b]))


def _mad_factor(n, rng):
    """(1.4826 MAD z)² of n standard normals, per star: ŝ's own sampling (the estimator scales with the variance)."""
    c = np.empty(len(n))
    for k in np.unique(n):
        w = np.flatnonzero(n == k)
        z = rng.standard_normal((w.size, int(k)))
        c[w] = (1.4826 * np.median(np.abs(z - np.median(z, 1, keepdims=True)), 1)) ** 2
    return c


class AmplitudeModel:
    """The survey population's ŝ given its amplitude relation (module docstring): for each star, log νmax = log ν_exp + δ
    (δ resampled from the simulated survey's true about expected), A = A₀ (νmax/µHz)^b (T_eff/5934 K)^−0.8 10^(σ z), ×
    √(1 + r²) for an LSP (share f, r from the survey's LSP stars), the large-amplitude stars' rms instead with T1's
    probability per luminosity bin; ŝ = √max(0, c (A² + e₀² + v) − v), c the estimator's sampling, e₀ an excess white
    noise."""

    def __init__(self, nu, log_teff, ell, v, n, delta, lsp_r, seed=0):
        from gaia_asteroseismology.population_inference import t1_list_table as table
        from gaia_asteroseismology.population_inference.population_model import NUMAX_REF
        rng = np.random.default_rng(seed)
        size = len(nu)
        self.lognu = np.log10(nu) + rng.choice(delta, size)
        self.logt, self.v, self.c, self.z = np.asarray(log_teff), v, _mad_factor(n, rng), rng.standard_normal(size)
        self.u, self.boost = rng.random(size), np.sqrt(1 + rng.choice(lsp_r, size) ** 2)
        edges = np.asarray(table.LOG_L_EDGES, float)
        b = np.clip(np.searchsorted(edges, ell, side="right") - 1, 0, edges.size - 2)
        self.big = rng.random(size) < np.asarray(table.VARIABLE, float)[b] * table.LPV_SHARE
        self.lpv = 10 ** (table.LPV_LOG_RMS_MEDIAN - 0.71 * np.log10(10 ** self.lognu / D2U / NUMAX_REF)
                          + table.LPV_LOG_RMS_SD * rng.standard_normal(size))

    def shat(self, log_a0, slope, scatter, e0=0.0, lsp=0.4):
        a = 10 ** (log_a0 + slope * self.lognu - 0.8 * (self.logt - np.log10(5934.0)) + scatter * self.z)
        a = np.where(self.big, self.lpv, a * np.where(self.u < lsp, self.boost, 1.0))
        return np.sqrt(np.clip(self.c * (a ** 2 + e0 ** 2 + self.v) - self.v, 0.0, None))


def quantile_table(nu, shat, min_stars: int = 20):
    """ŝ's quantiles ``QUANTILES`` in each bin of ``NU_BINS`` (NaN for a bin with fewer than ``min_stars``)."""
    out = np.full((NU_BINS.size - 1, QUANTILES.size), np.nan)
    for j, (lo, hi) in enumerate(zip(NU_BINS[:-1], NU_BINS[1:], strict=True)):
        x = (nu >= lo) & (nu < hi)
        if x.sum() >= min_stars:
            out[j] = np.quantile(shat[x], QUANTILES)
    return out


def _log(q):
    return np.log10(np.maximum(q, 2e-4))


def _survey_ingredients(base):
    """The simulated survey's scatter of true about expected log νmax and its LSP stars' rms ratios to the relation."""
    from gaia_asteroseismology.population_inference.population_model import AMPLITUDES
    with np.load(base / "survey" / "truth.npz") as t:
        t = {k: t[k] for k in t.files}
    ell, tau = _thermometer(base / "survey" / "thermometer.npz", t["source_id"])
    delta = t["logy"][:, 0] + np.log10(D2U) - np.log10(expected_numax(ell, tau))
    relation = 10 ** AMPLITUDES["kepler"].mean_log(10 ** t["logy"][:, 0], 10 ** (t["tau"] + np.log10(5772.0)))
    has = (t["lsp_sigma"] > 0) & ~t["large_amplitude"]
    return delta, t["lsp_sigma"][has] / relation[has]


def amplitude_calibration(write: bool = True, lsp_shares=(0.0, 0.1, 0.2, 0.4), seeds: int = 4) -> dict:
    """DR4's amplitude relation (module docstring), figure lad01 and numbers ``mla``; the jitter under both instruments
    cached in ``data/ladder/dr4_jitter.npz``."""
    import json

    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    from scipy.optimize import minimize

    from gaia_asteroseismology.population_inference.population_model import AMPLITUDES
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.star_inference.instrument_model import likelihood_instrument
    runs = support.DATA / "runs"
    cache = support.DATA / "ladder" / "dr4_jitter.npz"
    with np.load(runs / DR4_CANDIDATES) as f:
        cand = {k: f[k] for k in f.files}
    if cache.exists():
        with np.load(cache) as f:
            idx, j_old, j_new = f["idx"], f["j_old"], f["j_new"]
    else:                                      # ~4 min: the two instruments' jitter for a random 60 000
        idx = np.random.default_rng(1).choice(cand["source_id"].size, SAMPLE, replace=False)
        old, new = (InstrumentFit.from_npz(runs / p) for p in (DR4_SELECT_INSTRUMENT, DR4_NOISE))
        base = likelihood_instrument()
        j_old, j_new = (np.array([fit.instrument_for(int(cand["source_id"][k]), float(cand["G"][k]),
                                                     float(cand["bp_rp"][k]), base).jitter for k in idx])
                        for fit in (old, new))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, idx=idx, j_old=j_old, j_new=j_new)
    sid, g, n = cand["source_id"][idx], cand["G"][idx], cand["n_g"][idx]
    v_old = _noise_variance(cand["scale"][idx], cand["snr"][idx], g)
    v = v_old - j_old ** 2 + j_new ** 2                   # the noise under the giants' floor
    shat = np.sqrt(np.clip(cand["scale"][idx] ** 2 + v_old - v, 0.0, None))
    ell, tau = _thermometer(runs / DR4_THERMOMETER, sid)
    nu = expected_numax(ell, tau)
    delta, lsp_r = _survey_ingredients(runs / SIM_V0)
    models = [AmplitudeModel(nu, tau, ell, v, n, delta, lsp_r, seed=s) for s in range(seeds)]
    observed = quantile_table(nu, shat)
    usable = np.isfinite(observed) & (observed > 0)

    def loss(p, lsp):
        q = np.nanmean([quantile_table(nu, m.shat(p[0], p[1], abs(p[2]), abs(p[3]), lsp)) for m in models], 0)
        return float(np.sum((_log(q) - _log(observed))[usable] ** 2))

    fits = {}
    for f in lsp_shares:
        best = min((minimize(loss, x0, args=(f,), method="Nelder-Mead",
                             options={"maxiter": 1200, "xatol": 1e-4, "fatol": 1e-5})
                    for x0 in ([-2.28, -0.69, 0.11, 5e-4], [-2.4, -0.74, 0.03, 8e-4])), key=lambda r: r.fun)
        fits[f] = {"log_a0": float(best.x[0]), "slope": float(best.x[1]), "scatter": float(abs(best.x[2])),
                   "e0": float(abs(best.x[3])), "loss": float(best.fun)}
    # the simulated survey v0 (Kepler relation) as measured, and the model under each relation
    with np.load(runs / SIM_V0 / "select" / "candidates.npz") as f:
        sim = {k: f[k] for k in f.files}
    se, st = _thermometer(runs / SIM_V0 / "survey" / "thermometer.npz", sim["source_id"])
    sim_q = quantile_table(expected_numax(se, st), sim["scale"])
    chosen = AMPLITUDES["dr4"]
    model_dr4 = np.nanmean([quantile_table(nu, m.shat(chosen.log_a0, chosen.slope, chosen.scatter,
                                                      fits[0.1]["e0"], SURVEY["lsp_fraction"])) for m in models], 0)
    kep = AMPLITUDES["kepler"]
    model_kep = np.nanmean([quantile_table(nu, m.shat(kep.log_a0, kep.slope, kep.scatter, fits[0.1]["e0"], 0.4))
                            for m in models], 0)
    centres = np.sqrt(NU_BINS[:-1] * NU_BINS[1:])
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 4.6))
        ax.fill_between(centres, 1e3 * observed[:, 1], 1e3 * observed[:, 3], color="0.8", lw=0,
                        label="DR4 (middle half)")
        ax.plot(centres, 1e3 * observed[:, 2], "k-o", lw=2.5, label="DR4")
        ax.plot(centres, 1e3 * model_dr4[:, 2], "-s", color=ps.COLOURS[0], lw=2, label="new law (model)")
        ax.plot(centres, 1e3 * model_kep[:, 2], "--", color=ps.COLOURS[3], lw=2, label="old law (model)")
        ok = np.isfinite(sim_q[:, 2]) & (sim_q[:, 2] > 0)
        ax.plot(centres[ok], np.maximum(1e3 * sim_q[ok, 2], 0.05), "v", color=ps.COLOURS[3], ms=9,
                label="ladder-sim-v0")
        ax.set(xscale="log", yscale="log", xlabel=r"expected $\nu_{\max}$ [µHz]",
               ylabel="star's excess scatter [ppt]")
        ax.legend(loc="lower left", frameon=False)
        ps.save(fig, "lad01_amplitude_law.pdf", write=write)
        plt.close(fig)
    nums = {"mlaStars": f"{nu.size:,}".replace(",", "\\,"), "mlaCandidates": f"{cand['source_id'].size:,}".replace(",", "\\,"),
            "mlaAzero": f"{1e3 * 10 ** chosen.log_a0:.1f}", "mlaAzeroOld": f"{1e3 * 10 ** kep.log_a0:.2f}",
            "mlaSlope": f"\\ensuremath{{{chosen.slope:.2f}}}", "mlaScatter": f"{chosen.scatter:.2f}",
            "mlaExcessNoise": f"{1e3 * fits[0.1]['e0']:.2f}",
            "mlaLossBest": f"{fits[0.0]['loss']:.2f}", "mlaLossChosen": f"{fits[0.1]['loss']:.2f}",
            "mlaLossFour": f"{fits[0.4]['loss']:.2f}", "mlaAzeroFour": f"{1e3 * 10 ** fits[0.4]['log_a0']:.1f}",
            "mlaMedianDR": f"{1e3 * np.median(shat):.1f}", "mlaMedianSim": f"{1e3 * np.median(sim['scale']):.1f}",
            "mlaSnrDR": f"{np.median(cand['snr']):.1f}", "mlaSnrSim": f"{np.median(sim['snr']):.2f}"}
    out = {"fits": {str(k): v for k, v in fits.items()}, "observed": observed.tolist(), "model_dr4": model_dr4.tolist(),
           "model_kepler": model_kep.tolist(), "sim_v0": sim_q.tolist(), "nu_bins": NU_BINS.tolist(),
           "quantiles": QUANTILES.tolist(), "numbers": nums}
    if write:
        (support.DATA / "ladder").mkdir(parents=True, exist_ok=True)
        (support.DATA / "ladder" / "amplitude_dr4.json").write_text(json.dumps(out, indent=1))
        support.replace_numbers("mla", nums)
    return out


def v0_figures(write: bool = True) -> dict:
    """ladder-sim-v0's read (module docstring): lad02, each star's ν_max posterior against its truth beside DR4's widths
    (em-dr4-v1 round 0, the same stage unguided); lad03, the law from the true values and from the stage's draws against
    the truth; numbers ``mlv``."""
    import json

    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support

    from gaia_asteroseismology.conventions import per_day_to_microhertz as uhz
    from gaia_asteroseismology.star_inference import star_stage as ss
    runs = support.DATA / "runs"
    base = runs / SIM_V0
    with np.load(base / "survey" / "truth.npz") as f:
        truth = {k: f[k] for k in f.files}
    stars = ss.read(base / "merge1" / "stars.h5")["stars"]
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    j = np.array([row[int(s)] for s in stars["source_id"]])
    status = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in stars["status"]])
    ok = status == "ok"
    true = truth["logy"][j, 0]
    lo, med, hi = stars["numax_16"], stars["numax_50"], stars["numax_84"]
    half = (hi - lo) / 2
    pull = (med - true) / half
    dr4 = ss.read(runs / "em-dr4-v1" / "merge-0" / "stars.h5")["stars"]
    dr4_half = (dr4["numax_84"] - dr4["numax_16"]) / 2
    dr4_half = dr4_half[np.isfinite(dr4_half)]
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        bins = np.linspace(0, 1.6, 33)
        a.hist(dr4_half, bins, density=True, color="0.6", label="DR4 pilot")
        a.hist(half[ok], bins, density=True, histtype="step", lw=2.5, color=ps.COLOURS[3], label="simulated")
        a.set(xlabel=r"posterior half-width [dex]", ylabel="share of stars", yticks=[])
        a.legend(loc="upper center", frameon=False)
        x, y = uhz(10 ** true[ok]), uhz(10 ** med[ok])
        b.scatter(x, y, s=4, color=ps.COLOURS[3], alpha=0.4, lw=0)
        lim = (0.02, 40)
        b.plot(lim, lim, "k:", lw=1.5)
        b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"true $\nu_{\max}$ [µHz]",
              ylabel=r"measured $\nu_{\max}$ [µHz]")
        ps.save(fig, "lad02_v0_posteriors.pdf", write)
    fits = {}
    for arm in ("fit", "fit-contam"):
        js = json.loads((base / arm / "fit.json").read_text())
        with np.load(base / arm / "fit.npz") as z:
            names = [str(n) for n in z["names"]]
            fits[arm] = {"theta": dict(zip(names, z["theta"], strict=True)),
                         "err": dict(zip(names, np.sqrt(np.clip(np.diag(z["covariance"]), 0, None)), strict=True))}
            if arm == "fit":
                fits["truth"] = {"theta": dict(zip(names, z["theta_truth"], strict=True)),
                                 "err": dict(zip(names, np.sqrt(np.diag(z["covariance_truth"])), strict=True))}
                textbook, used, pulls = js["truth"], js["stars_used"], js["pulls_truth"]
    labels = (r"$a_g$", r"$b_\nu$", r"$a_\rho$", r"$b_{\Delta}$")
    keys = ("a_g", "b_nu", "a_rho", "b_dnu")
    with ps.style():
        fig, axes = plt.subplots(1, 4, figsize=(ps.WIDTH, 3.0))
        for ax, k, lab in zip(axes, keys, labels, strict=True):
            ax.axhline(textbook[k], color="k", ls="--", lw=1.5)
            ax.errorbar([0], [fits["truth"]["theta"][k]], [fits["truth"]["err"][k]], fmt="o", ms=8, capsize=3,
                        color=ps.COLOURS[0])
            ax.errorbar([1], [fits["fit"]["theta"][k]], [fits["fit-contam"]["err"][k]], fmt="s", ms=8, capsize=3,
                        color=ps.COLOURS[3])
            ax.set(xlim=(-0.6, 1.6), xticks=[0, 1], title=lab)
            ax.set_xticklabels(["truth", "stage"])
        ps.save(fig, "lad03_v0_law.pdf", write)
    corr = float(np.corrcoef(med, true)[0, 1])
    sgn = lambda v, f=".2f": f"\\ensuremath{{{v:+{f}}}}"          # noqa: E731
    nums = {"mlvStars": f"{len(status):,}".replace(",", "\\,"), "mlvFlagged": str(int((~ok).sum())),
            "mlvRungOne": str(int(np.sum(stars["rung"] == 1))), "mlvKhat": f"{np.median(stars['k_hat']):.2f}",
            "mlvEss": f"{np.median(stars['is_ess']):.0f}", "mlvHalf": f"{np.median(half[ok]):.2f}",
            "mlvHalfDR": f"{np.median(dr4_half):.2f}", "mlvPull": sgn(np.median(pull[ok]), ".1f"),
            "mlvOffset": sgn(np.median((med - true)[ok]), ".1f"), "mlvCorr": sgn(corr),
            "mlvUsed": f"{used:,}".replace(",", "\\,"), "mlvMuLPull": sgn(pulls["mu_l"], ".1f")}
    for k, word in zip(keys, ("Ag", "Bnu", "Arho", "Bdnu"), strict=True):
        nums[f"mlvTruth{word}"] = sgn(fits["truth"]["theta"][k])
        nums[f"mlvTruth{word}Err"] = f"{fits['truth']['err'][k]:.2f}"
        nums[f"mlvTruth{word}Pull"] = sgn(pulls[k], ".1f")
        nums[f"mlvStage{word}"] = sgn(fits["fit"]["theta"][k])
        nums[f"mlvStage{word}Err"] = f"{fits['fit-contam']['err'][k]:.2f}"
    if write:
        support.replace_numbers("mlv", nums)
    return nums


RUNG1_GO = {"median": 0.3, "width": (0.7, 1.5), "flagged": 0.2}     # the go fixed before the data (module docstring)
RUNG2_GO = 2.0
KINDS = ("template", "model N", "model P")          # truth.npz's spectrum_kind 0, 1, 2 (tasks/rehearsal.py)
STALE = ("mu_l", "log_sig_l", "tau0", "beta", "log_sig_tau")    # fit.json's truth is the parametric population's ℓ, τ;
#                                                  fix B draws them from DR4's table: these pulls are not judgeable


def v2_figures(write: bool = True) -> dict:
    """ladder-sim-v2's read (module docstring, "The reading"): lad04, rung 0 (the survey's ŝ by expected νmax and its
    noise, S/N and n_g by G against DR4's); lad05, rung 1 (the pulls of the bright half's ok stars in ν_max and Δν, the
    flagged share after the stage and after rung 1 by G quartile against the go); lad06, rung 2 (the pulls of the truth fit
    and the stage's fit, the ℓ and τ parameters marked as judged against a stale truth); numbers ``lvt``. ``fit-nosel``
    is not read (empty locally)."""
    import json

    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support

    from gaia_asteroseismology.star_inference import star_stage as ss
    base = support.DATA / "runs" / SIM

    def sgn(v, f=".2f"):
        text = f"{v:+{f}}"
        return f"\\ensuremath{{{text[1:] if float(text) == 0 else text}}}"
    pct = lambda v: f"{100 * v:.0f}"                                 # noqa: E731
    grp = lambda n: f"{int(n):,}".replace(",", "\\,")               # noqa: E731
    nums = {}

    # rung 0
    r0 = survey_check(base / "select" / "candidates.npz", base / "survey" / "thermometer.npz")
    centres = np.sqrt(NU_BINS[:-1] * NU_BINS[1:])
    q = np.asarray(r0["quantiles"])
    ref = np.asarray(json.loads((support.DATA / "ladder" / "amplitude_dr4.json").read_text())["observed"])
    judged = (centres > 0.3) & (centres < 10) & np.isfinite(q[:, 2])
    diff = np.asarray(r0["median_dex"])
    g_mid = (G_BINS[:-1] + G_BINS[1:]) / 2
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        a.axvspan(0.3, 10, color="0.92", lw=0)
        a.plot(centres, 1e3 * ref[:, 2], "k-", lw=2.5, label="DR4")
        a.plot(centres, 1e3 * q[:, 2], "o", ms=8, color=ps.COLOURS[0], label="simulated")
        a.set(xscale="log", yscale="log", xlabel=r"expected $\nu_{\max}$ [µHz]", ylabel="median excess scatter [ppt]")
        a.legend(frameon=False)
        b.axhspan(-RUNG0_TOLERANCE["dex"], RUNG0_TOLERANCE["dex"], color="0.92", lw=0)
        b.axhline(0, color="k", lw=1)
        b.plot(g_mid - 0.1, r0["dex"]["noise"], "s", ms=8, color=ps.COLOURS[0], label="noise per epoch")
        b.plot(g_mid + 0.1, r0["dex"]["snr"], "o", ms=8, color=ps.COLOURS[2], label="S/N")
        b.set(xlabel=r"$G$ [mag]", ylabel="simulated $-$ DR4 [dex]", ylim=(-0.2, 0.2))
        b.legend(frameon=False, loc="lower right")
        ps.save(fig, "lad04_v2_rung0.pdf", write)
    k = int(np.argmax(np.abs(diff[judged])))
    nums.update({"lvtSurvey": grp(r0["sim"]["stars"]), "lvtShatMax": sgn(diff[judged][k]), "lvtShatLow": sgn(diff[0]),
                 "lvtNoiseLo": sgn(min(r0["dex"]["noise"])), "lvtNoiseHi": sgn(max(r0["dex"]["noise"])),
                 "lvtSnrLo": sgn(min(r0["dex"]["snr"])), "lvtSnrHi": sgn(max(r0["dex"]["snr"])),
                 "lvtNgMax": f"{np.max(np.abs(r0['dex']['n_g'])):.2f}",
                 "lvtColourMax": f"{np.max(np.abs(r0['colour_mag'])):.2f}", "lvtLoud": f"{r0['loud_ratio']:.2f}",
                 "lvtGo": "go" if r0["go"] else "no-go"})

    # rung 1
    with np.load(base / "survey" / "truth.npz") as f:
        truth = {key: f[key] for key in f.files}
    row = {int(s): i for i, s in enumerate(truth["source_id"])}

    def flags(name):
        st = ss.read(base / name / "stars.h5")["stars"]
        return st, np.array([x.decode() if isinstance(x, bytes) else str(x) for x in st["status"]]) == "ok"
    stage, ok0 = flags("merge")
    stars, ok = flags("merge1")
    j = np.array([row[int(s)] for s in stars["source_id"]])
    G, kind = stars["G"], truth["spectrum_kind"][j]
    bright = G <= np.median(G)
    quart = np.clip(np.searchsorted(np.quantile(G, [0.25, 0.5, 0.75]), G, side="right"), 0, 3)
    robust = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    pull, half = {}, {}
    for c, key in enumerate(("numax", "dnu")):
        half[key] = (stars[f"{key}_84"] - stars[f"{key}_16"]) / 2
        pull[key] = (stars[f"{key}_50"] - truth["logy"][j, c]) / half[key]
    sel = ok & bright
    large = truth["large_amplitude"][j].astype(bool)
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        bins = np.linspace(-4, 4, 41)
        xs = np.linspace(-4, 4, 200)
        a.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1.5, label="ideal")
        a.hist(pull["numax"][sel], bins, density=True, histtype="step", lw=2.5, color=ps.COLOURS[0],
               label=r"$\nu_{\max}$")
        a.hist(pull["dnu"][sel], bins, density=True, histtype="step", lw=2.5, color=ps.COLOURS[2], label=r"$\Delta\nu$")
        a.set(xlabel="pull (bright half)", ylabel="share of stars", yticks=[])
        a.legend(frameon=False, loc="upper left")
        x = np.arange(5)
        share = lambda okk, m: 1 - okk[m].mean()                     # noqa: E731
        groups = [quart == i for i in range(4)] + [np.ones_like(ok)]
        b.bar(x - 0.2, [share(ok0, m) for m in groups], 0.4, color="0.7", label="after the stage")
        b.bar(x + 0.2, [share(ok, m) for m in groups], 0.4, color=ps.COLOURS[0], label="after rung 1")
        b.axhline(RUNG1_GO["flagged"], color=ps.COLOURS[3], ls="--", lw=2, label="go line")
        b.set(xticks=x, xlabel="G quartile (bright to faint)", ylabel="share flagged", ylim=(0, 0.8))
        b.set_xticklabels(["1", "2", "3", "4", "all"])
        b.legend(frameon=False, loc="upper left")
        ps.save(fig, "lad05_v2_rung1.pdf", write)
    nums.update({"lvtStage": grp(len(ok)), "lvtFlagStage": pct(1 - ok0.mean()), "lvtFlagRung": pct(1 - ok.mean()),
                 "lvtFlagRungN": grp((~ok).sum()), "lvtRungOne": grp(np.sum(stars["rung"] == 1)),
                 "lvtFlagGo": pct(RUNG1_GO["flagged"]), "lvtKhat": f"{np.median(stars['k_hat']):.2f}",
                 "lvtEss": f"{np.median(stars['is_ess']):.0f}", "lvtBright": grp(sel.sum()),
                 "lvtNuPull": sgn(np.median(pull["numax"][sel])), "lvtNuWidth": f"{robust(pull['numax'][sel]):.2f}",
                 "lvtDnuPull": sgn(np.median(pull["dnu"][sel])), "lvtDnuWidth": f"{robust(pull['dnu'][sel]):.2f}",
                 "lvtNuHalf": f"{np.median(half['numax'][sel]):.2f}", "lvtDnuHalf": f"{np.median(half['dnu'][sel]):.2f}",
                 "lvtLarge": grp(large.sum()), "lvtLargeFlag": pct(1 - ok[large].mean()),
                 "lvtGoMedian": f"{RUNG1_GO['median']:.1f}", "lvtGoWidthLo": f"{RUNG1_GO['width'][0]:.1f}",
                 "lvtGoWidthHi": f"{RUNG1_GO['width'][1]:.1f}"})
    rows = {f"Q{w}": ok & (quart == i) for i, w in enumerate(("One", "Two", "Three", "Four"))}
    rows.update({f"Kind{w}": sel & (kind == i) for i, w in enumerate(("Template", "N", "P"))})
    for name, m in rows.items():
        everyone = (quart == ("One", "Two", "Three", "Four").index(name[1:])) if name.startswith("Q") else None
        nums[f"lvt{name}Stars"] = grp(m.sum())
        nums[f"lvt{name}Nu"] = sgn(np.median(pull["numax"][m]))
        nums[f"lvt{name}NuW"] = f"{robust(pull['numax'][m]):.2f}"
        nums[f"lvt{name}Dnu"] = sgn(np.median(pull["dnu"][m]))
        nums[f"lvt{name}DnuW"] = f"{robust(pull['dnu'][m]):.2f}"
        if everyone is not None:
            nums[f"lvt{name}Flag"] = pct(1 - ok[everyone].mean())

    # rung 2
    def fit(arm):
        js = json.loads((base / arm / "fit.json").read_text())
        with np.load(base / arm / "fit.npz") as z:
            names = [str(n) for n in z["names"]]
            out = {"js": js, "theta": dict(zip(names, z["theta"], strict=True)),
                   "err": dict(zip(names, np.sqrt(np.clip(np.diag(z["covariance"]), 0, None)), strict=True))}
            if "theta_truth" in z.files:
                out["theta_truth"] = dict(zip(names, z["theta_truth"], strict=True))
                out["err_truth"] = dict(zip(names, np.sqrt(np.clip(np.diag(z["covariance_truth"]), 0, None)),
                                            strict=True))
        return out
    main = fit("fit")
    textbook, p_truth, p_stage = main["js"]["truth"], main["js"]["pulls_truth"], main["js"]["pulls_cells"]
    keys = ("a_g", "b_nu", "a_rho", "b_dnu", "log_s_nu", "log_s_dnu") + STALE
    labels = {"a_g": r"$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$", "b_dnu": r"$b_\Delta$",
              "log_s_nu": r"scatter $s_\nu$", "log_s_dnu": r"scatter $s_\Delta$", "mu_l": r"$\mu_\ell$",
              "log_sig_l": r"$\sigma_\ell$", "tau0": r"$\tau_0$", "beta": r"$\beta$", "log_sig_tau": r"$\sigma_\tau$"}
    lim = 8.0
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 5.6))
        y = np.arange(len(keys))[::-1].astype(float)
        y[len(keys) - len(STALE):] -= 0.6
        ax.axvspan(-RUNG2_GO, RUNG2_GO, color="0.92", lw=0)
        ax.axvline(0, color="k", lw=1)
        stale_top = y[len(keys) - len(STALE)] + 0.5
        ax.axhspan(y[-1] - 0.5, stale_top, color="#f3e3e3", lw=0)
        ax.text(lim - 0.2, stale_top - 0.15, "stale truth: not judged", ha="right", va="top")
        for pulls, dy, mark, colour, lab in ((p_truth, 0.2, "o", ps.COLOURS[0], "from the true values"),
                                             (p_stage, -0.2, "s", ps.COLOURS[3], "from the stage's draws")):
            v = np.array([pulls[key] for key in keys])
            ax.plot(np.clip(v, -lim + 0.3, lim - 0.3), y + dy, mark, ms=8, color=colour, label=lab)
            for vi, yi in zip(v, y + dy, strict=True):
                if abs(vi) > lim - 0.3:
                    ax.annotate(f"{vi:+.0f}", (np.sign(vi) * (lim - 0.3), yi), xytext=(-np.sign(vi) * 26, 0),
                                textcoords="offset points", ha="center", va="center", color=colour, fontsize=11)
        ax.set(yticks=y, xlim=(-lim, lim), ylim=(y[-1] - 0.6, y[0] + 1.2),
               xlabel="pull (fitted $-$ truth) / error")
        ax.set_yticklabels([labels[key] for key in keys])
        ax.legend(frameon=False, loc="upper left", ncol=2)
        ps.save(fig, "lad06_v2_rung2.pdf", write)
    words = {"a_g": "Ag", "b_nu": "Bnu", "a_rho": "Arho", "b_dnu": "Bdnu", "log_s_nu": "Snu", "log_s_dnu": "Sdnu",
             "mu_l": "MuL", "log_sig_l": "SigL", "tau0": "TauZero", "beta": "Beta", "log_sig_tau": "SigTau"}
    for key in keys:
        w = words[key]
        nums[f"lvtTruth{w}Pull"] = sgn(p_truth[key], ".1f")
        nums[f"lvtStage{w}Pull"] = sgn(p_stage[key], ".1f")
    for key in keys[:4]:
        w = words[key]
        nums[f"lvtTruth{w}"] = sgn(main["theta_truth"][key])
        nums[f"lvtTruth{w}Err"] = f"{main['err_truth'][key]:.3f}"
        nums[f"lvtStage{w}"] = sgn(main["theta"][key])
        nums[f"lvtStage{w}Err"] = f"{main['err'][key]:.2f}"
        nums[f"lvtTextbook{w}"] = sgn(textbook[key], ".1f")
    used = main["js"]["stars_used"]
    left = main["js"]["left_out"]
    nums.update({"lvtUsed": grp(used), "lvtHeldOut": grp(left["held_out"]), "lvtOutside": grp(left["outside_domain"]),
                 "lvtPullGo": f"{RUNG2_GO:.0f}",
                 "lvtTruthMaxPull": f"{max(abs(p_truth[key]) for key in keys[:4]):.1f}",
                 "lvtSdnuTrue": f"{np.exp(textbook['log_s_dnu']):.3f}",
                 "lvtSdnuStage": f"{np.exp(main['theta']['log_s_dnu']):.2f}",
                 "lvtParamMuL": f"{textbook['mu_l']:.1f}", "lvtParamSigL": f"{np.exp(textbook['log_sig_l']):.2f}",
                 "lvtTableMuL": f"{np.mean(truth['l']):.2f}", "lvtTableSigL": f"{np.std(truth['l']):.2f}"})
    contam = fit("fit-contam")["js"]["pulls_cells"]
    nums["lvtContamAgPull"] = sgn(contam["a_g"], ".1f")
    quartile_truth = []
    for i, w in enumerate(("One", "Two", "Three", "Four"), start=1):
        js = json.loads((base / f"fit-g{i}" / "fit.json").read_text())
        nums[f"lvtQ{w}StageAgPull"] = sgn(js["pulls_cells"]["a_g"], ".1f")
        quartile_truth += [abs(js["pulls_truth"][key]) for key in keys[:4]]
    nums["lvtQuartTruthMax"] = f"{max(quartile_truth):.1f}"
    nosel = base / "fit-nosel" / "fit.json"
    nums["lvtNoselMissing"] = "empty" if not nosel.exists() else "present"
    if write:
        support.replace_numbers("lvt", nums)
    return nums


NU_EDGES_UHZ = (0.0, 0.5, 1.0, 3.0, 10.0, 100.0)       # true ν_max bins of the diagnosis [µHz]
COLOUR_EDGES = (2.0, 2.5, 3.0, 9.0)                     # BP − RP bins below 1 µHz


def v2_diagnosis(write: bool = True) -> dict:
    """Where ladder-sim-v2's stage fails (2026-12-09; the floor check's motive, module docstring): per star, the ν_max
    pull against the half-width on the truth's side ((median − truth) / (median − p16) above the truth, (p84 − median)
    below), as ``floor_sample``; ``wrong`` an unflagged star beyond 3. By true ν_max: the wrong share of the unflagged
    stars and the flagged share of all; below 1 µHz, the same by BP − RP; the wrong stars' half-width, ratio to the
    truth, planted white noise (the truth's ``jitter``) and the jitter the stage applied; the flagged share by S/N.
    Figure lad07, numbers ``lvd``."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    base = support.DATA / "runs" / SIM
    st = ss.read(base / "merge1" / "stars.h5")["stars"]
    ok = np.char.decode(np.asarray(st["status"]).astype("S8")) == "ok"
    sid = np.asarray(st["source_id"], np.int64)
    with np.load(base / "survey" / "truth.npz") as f:
        row = {int(x): i for i, x in enumerate(f["source_id"])}
        j = np.array([row[int(x)] for x in sid])
        truth, planted = np.asarray(f["logy"][:, 0], float)[j], np.asarray(f["jitter"], float)[j]
        large, lsp = np.asarray(f["large_amplitude"], bool)[j], np.asarray(f["lsp_sigma"], float)[j] > 0
    with np.load(base / "select" / "pilot.npz") as f:
        snr_of = dict(zip(f["source_id"].astype(np.int64).tolist(), np.asarray(f["snr"], float), strict=True))
    snr = np.array([snr_of[int(x)] for x in sid])
    lo, md, hi = (np.asarray(st[f"numax_{q}"], float) for q in ("16", "50", "84"))
    pull = (md - truth) / np.where(md > truth, md - lo, hi - md)
    wrong = ok & (np.abs(pull) > 3)
    good = ok & ~wrong
    nu = per_day_to_microhertz(10 ** truth)
    colour = np.asarray(st["bp_rp"], float)
    applied = np.asarray(st["jitter"], float)
    share = lambda m, of: m.sum() / max(of.sum(), 1)                  # noqa: E731
    pct = lambda v: f"{100 * v:.0f}"                                  # noqa: E731
    words = ("A", "B", "C", "D", "E")
    nums = {"lvdStars": f"{len(sid):,}".replace(",", "\\,"), "lvdWrong": str(int(wrong.sum())),
            "lvdWrongShare": pct(share(wrong, ok)), "lvdFlagged": pct(share(~ok, ok | ~ok))}
    rows = []
    for w, a, b in zip(words, NU_EDGES_UHZ[:-1], NU_EDGES_UHZ[1:], strict=True):
        m = (nu >= a) & (nu < b)
        rows.append((share(wrong & m, ok & m), share(~ok & m, m)))
        nums.update({f"lvdNu{w}Ok": str(int((ok & m).sum())), f"lvdNu{w}Wrong": pct(rows[-1][0]),
                     f"lvdNu{w}Flag": pct(rows[-1][1])})
    low = nu < 1.0
    crow = []
    for w, a, b in zip(words, COLOUR_EDGES[:-1], COLOUR_EDGES[1:], strict=False):
        m = low & (colour >= a) & (colour < b)
        crow.append((share(wrong & m, ok & m), share(~ok & m, m)))
        nums.update({f"lvdCol{w}Ok": str(int((ok & m).sum())), f"lvdCol{w}Wrong": pct(crow[-1][0]),
                     f"lvdCol{w}Flag": pct(crow[-1][1])})
    for w, a, b in zip(words, (0, 1, 2, 4, 8), (1, 2, 4, 8, np.inf), strict=True):
        nums[f"lvdSnr{w}Flag"] = pct(share(~ok & (snr >= a) & (snr < b), (snr >= a) & (snr < b)))
    half = (hi - lo) / 2
    nums.update({"lvdHalfWrong": f"{np.median(half[wrong]):.2f}", "lvdHalfGood": f"{np.median(half[good]):.2f}",
                 "lvdRatio": f"{np.median(10 ** (md - truth)[wrong]):.1f}",
                 "lvdPlantedWrong": f"{1e3 * np.median(planted[wrong]):.2f}",
                 "lvdPlantedGood": f"{1e3 * np.median(planted[good]):.2f}",
                 "lvdAppliedWrong": f"{1e3 * np.nanmedian(applied[wrong]):.2f}",
                 "lvdLarge": str(int(large.sum())), "lvdLspWrong": pct(lsp[wrong].mean()), "lvdLspAll": pct(lsp.mean()),
                 "lvdKhatWrong": f"{np.median(np.asarray(st['k_hat_star'])[wrong]):.2f}",
                 "lvdKhatGood": f"{np.median(np.asarray(st['k_hat_star'])[good]):.2f}"})
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6))
        x = np.arange(len(rows))
        a.plot(x, [100 * r[0] for r in rows], "o-", ms=8, color=ps.COLOURS[3], label="wrong (unflagged)")
        a.plot(x, [100 * r[1] for r in rows], "s-", ms=8, color="0.45", label="flagged")
        a.set_xticks(x, [f"{p:g}–{q:g}" for p, q in zip(NU_EDGES_UHZ[:-1], NU_EDGES_UHZ[1:], strict=True)])
        a.set(xlabel=r"true $\nu_{\max}$ [µHz]", ylabel="share [\\%]", ylim=(0, 70))
        a.legend(frameon=False)
        x = np.arange(len(crow))
        b.plot(x, [100 * r[0] for r in crow], "o-", ms=8, color=ps.COLOURS[3], label="wrong (unflagged)")
        b.plot(x, [100 * r[1] for r in crow], "s-", ms=8, color="0.45", label="flagged")
        b.set_xticks(x, ["2–2.5", "2.5–3", "$>3$"])
        b.set(xlabel=r"BP $-$ RP [mag], $\nu_{\max} < 1$ µHz", ylabel="share [\\%]", ylim=(0, 70))
        ps.save(fig, "lad07_v2_where_it_fails.pdf", write)
    if write:
        support.replace_numbers("lvd", nums)
    return nums


FLOOR_BARS = {"reproduce": 0.70, "wrong_floor": 0.25, "halve": 0.5, "median": 0.3, "width": (0.7, 1.5),
              "refute": 0.10}   # the floor check's reading (module docstring), fixed before the data


def star_pulls(stars, truth) -> dict:
    """Each star's status and ν_max pull, (median − truth) over the half-width on the truth's side (as
    ``floor_sample``), from a merged stage file and a survey's ``truth.npz``: {source_id: (ok, pull)}."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    st = ss.read(stars)["stars"]
    sid = np.asarray(st["source_id"], np.int64)
    ok = np.char.decode(np.asarray(st["status"]).astype("S8")) == "ok"
    with np.load(truth) as f:
        row = {int(x): i for i, x in enumerate(f["source_id"])}
        t = np.asarray(f["logy"][:, 0], float)[[row[int(x)] for x in sid]]
    lo, md, hi = (np.asarray(st[f"numax_{q}"], float) for q in ("16", "50", "84"))
    pull = (md - t) / np.where(md > t, md - lo, hi - md)
    return {int(k): (bool(o), float(q)) for k, o, q in zip(sid, ok, pull, strict=True)}


def floor_verdict(base: dict, floor: dict, groups: dict) -> dict:
    """The floor check's reading (module docstring) from each arm's ``star_pulls`` after rung 1 and the sample's
    groups (``ladder_floor_sample``): per arm and group the flagged, wrong (unflagged, |pull| > 3) and right shares,
    the controls' pull median and robust width; tests (i)–(iii), the refutation and the verdict."""
    robust = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")  # noqa: E731
    out = {"arms": {}}
    for arm, P in (("base", base), ("floor", floor)):
        out["arms"][arm] = {}
        for g, ids in groups.items():
            ids = [i for i in ids if i in P]
            ok = np.array([P[i][0] for i in ids], bool)
            pull = np.array([P[i][1] for i in ids], float)
            wrong = ok & (np.abs(pull) > 3)
            out["arms"][arm][g] = {"stars": len(ids), "flagged": float(np.mean(~ok)) if ids else None,
                                   "wrong": float(np.mean(wrong)) if ids else None,
                                   "right": float(np.mean(ok & ~wrong)) if ids else None,
                                   "pull_median": float(np.median(pull[ok])) if ok.any() else None,
                                   "pull_width": robust(pull[ok]) if ok.any() else None}
    b, f = out["arms"]["base"], out["arms"]["floor"]
    B = FLOOR_BARS
    c = f["control"]
    tests = {"i_base_reproduces": b["wrong"]["wrong"] + b["wrong"]["flagged"] >= B["reproduce"],
             "ii_floor_fixes": (f["wrong"]["wrong"] <= B["wrong_floor"]
                                and f["wrong"]["wrong"] < B["halve"] * b["wrong"]["wrong"]),
             "iii_controls_calibrated": (c["pull_median"] is not None and abs(c["pull_median"]) <= B["median"]
                                         and B["width"][0] <= c["pull_width"] <= B["width"][1])}
    refuted = abs(f["wrong"]["wrong"] - b["wrong"]["wrong"]) <= B["refute"]
    if not tests["i_base_reproduces"]:
        verdict = "void: base does not reproduce v2 (the effect was the draws' noise)"
    elif refuted:
        verdict = "refuted: the floor leaves the wrong share within 10 points"
    elif all(tests.values()):
        verdict = "confirmed"
    else:
        verdict = "neither: " + ", ".join(k for k, v in tests.items() if not v) + " failed"
    out.update({"tests": tests, "refuted": refuted, "verdict": verdict})
    return out


def floor_read(write: bool = True, base_stars=None, floor_stars=None) -> dict:
    """The giants' floor check read (module docstring; written 2026-12-10 before its rung 1 ran): ``floor_verdict``
    on ``ladder-floor-v0``'s ``merge1-base`` and ``merge1-floor`` (or the files given, for a stand-in), against
    ladder-sim-v2's truth. Figure lad08 (each group's wrong, flagged and right shares, base beside floor; the
    controls' pulls), numbers ``lfc``."""
    import ladder_floor_sample as sample
    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    run = support.DATA / "runs" / FLOOR
    truth = support.DATA / "runs" / SIM / "survey" / "truth.npz"
    base = star_pulls(base_stars or run / "merge1-base" / "stars.h5", truth)
    floor = star_pulls(floor_stars or run / "merge1-floor" / "stars.h5", truth)
    groups = {"wrong": sample.WRONG, "flagged": sample.FLAGGED, "control": sample.CONTROL}
    res = floor_verdict(base, floor, groups)
    pct = lambda v: f"{100 * v:.0f}"                                  # noqa: E731
    word = {"wrong": "Wrong", "flagged": "Flagged", "control": "Control"}
    nums = {"lfcVerdict": res["verdict"].split(":")[0]}
    for arm, A in (("base", "Base"), ("floor", "Floor")):
        for g, G in word.items():
            r = res["arms"][arm][g]
            nums.update({f"lfc{A}{G}Wrong": pct(r["wrong"]), f"lfc{A}{G}Flag": pct(r["flagged"]),
                         f"lfc{A}{G}Stars": str(r["stars"])})
        c = res["arms"][arm]["control"]
        nums[f"lfc{A}ControlMedian"] = f"{c['pull_median']:+.2f}".replace("-", "$-$")
        nums[f"lfc{A}ControlWidth"] = f"{c['pull_width']:.2f}"
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.8))
        x = np.arange(3)
        for k, (arm, label) in enumerate((("base", "without floor"), ("floor", "with floor"))):
            bottom = np.zeros(3)
            for part, colour in (("wrong", ps.COLOURS[3]), ("flagged", "0.6"), ("right", ps.COLOURS[0])):
                v = np.array([100 * res["arms"][arm][g][part] for g in word])
                a.bar(x + (k - 0.5) * 0.38, v, 0.36, bottom=bottom, color=colour, alpha=1.0 if k else 0.55,
                      label=part if k else None)
                bottom += v
        a.set_xticks(x, ["wrong in v2", "flagged in v2", "controls"])
        a.set(ylabel="share after rung 1 [\\%]", ylim=(0, 122), yticks=(0, 25, 50, 75, 100))
        a.legend(frameon=False, loc="upper center", ncol=3, fontsize="small", handlelength=1.0, columnspacing=1.0)
        a.set_title("pale: without floor, dark: with floor", fontsize="small")
        bins = np.linspace(-6, 6, 25)
        for arm, colour, label in (("base", "0.5", "without floor"), ("floor", ps.COLOURS[0], "with floor")):
            P = base if arm == "base" else floor
            v = [P[i][1] for i in sample.CONTROL if i in P and P[i][0]]
            b.hist(np.clip(v, -6, 6), bins, histtype="step", lw=2, color=colour, label=label)
        b.set(xlabel=r"controls' $\nu_{\max}$ pull", ylabel="stars")
        b.legend(frameon=False, loc="upper left")
        ps.save(fig, "lad08_floor_check.pdf", write)
    if write:
        support.replace_numbers("lfc", nums)
    return res


DR4_TABLE_EDGES = np.round(np.arange(1.8, 3.61, 0.1), 1)
DR4_TABLE_DONORS = 32
DR4_LARGE_RMS = 0.05                   # a star with ŝ above 50 ppt is large-amplitude (3× the relation at ℓ 3.4)


def dr4_table(write: bool = True, seed: int = 131) -> dict:
    """Fix B and E (module docstring): T1's population as DR4 serves it, from the pilot selection's candidates and
    thermometer v5, written as ``population_inference/t1_dr4_table.py``: per 0.1 dex of ℓ̂ the stars' share, the
    branch's ridge and intrinsic width in log T_eff, 32 donors' (G, σ_ℓ̂, σ_τ̂, corr, A₀), and the large-amplitude
    share (ŝ > 50 ppt); their rms a power law above 50 ppt, its index by maximum likelihood on DR4's ŝ > 50 ppt;
    E(BP − RP) per A₀ by least squares."""
    from pprint import pformat

    import study_support as support

    from gaia_asteroseismology.stars.colours import colour_of_teff
    runs = support.DATA / "runs"
    with np.load(runs / DR4_CANDIDATES) as f:
        cand = {k: f[k] for k in ("source_id", "G", "bp_rp", "scale")}
    with np.load(runs / DR4_THERMOMETER) as th:
        row = {int(s): k for k, s in enumerate(th["source_id"])}
        k = np.array([row[int(s)] for s in cand["source_id"]])
        ell, tau, cov, a0, status = th["ell"][k], th["tau"][k], th["cov"][k], th["a0"][k], th["status"][k]
    sl, st = np.sqrt(cov[:, 0, 0]), np.sqrt(cov[:, 1, 1])
    corr = cov[:, 0, 1] / (sl * st)
    ok = (status == 0) & np.isfinite(ell) & np.isfinite(tau) & np.isfinite(a0) & (sl > 0) & (st > 0)
    excess = cand["bp_rp"] - colour_of_teff(10 ** tau)
    warm = ok & np.isfinite(excess) & (10 ** tau > 3800.0)                 # inside the colour law's calibration
    k_e = float(np.linalg.lstsq(np.stack([a0[warm], np.ones(warm.sum())], 1), excess[warm], rcond=None)[0][0])
    loud = cand["scale"][ok & (cand["scale"] > DR4_LARGE_RMS)]
    index = float(loud.size / np.sum(np.log(loud / DR4_LARGE_RMS)))        # Pareto's maximum-likelihood index
    rng = np.random.default_rng(seed)
    density, ridge, width, donors, large = [], [], [], [], []
    for a, b in zip(DR4_TABLE_EDGES[:-1], DR4_TABLE_EDGES[1:], strict=True):
        m = np.flatnonzero(ok & (ell >= a) & (ell < b))
        density.append(m.size)
        ridge.append(round(float(np.median(tau[m])), 4))
        width.append(round(float(np.sqrt(max(np.var(tau[m]) - np.median(st[m]) ** 2, 1e-6))), 4))
        large.append(round(float(np.mean(cand["scale"][m] > DR4_LARGE_RMS)), 4))
        pick = rng.choice(m, DR4_TABLE_DONORS, replace=m.size < DR4_TABLE_DONORS)
        donors.append([[round(float(cand["G"][j]), 3), round(float(sl[j]), 4), round(float(st[j]), 4),
                        round(float(corr[j]), 3), round(float(a0[j]), 3)] for j in pick])
    density = (np.array(density) / np.sum(density)).round(5).tolist()
    out = {"edges": DR4_TABLE_EDGES.tolist(), "density": density, "ridge": ridge, "width": width, "large": large,
           "reddening": round(k_e, 3), "index": round(index, 3), "stars": int(ok.sum())}
    if write:
        def fmt(x):
            return pformat(x, width=115, compact=True)
        path = Path(__file__).resolve().parent.parent / "src" / "gaia_asteroseismology" / "population_inference" \
            / "t1_dr4_table.py"
        path.write_text(DR4_TABLE_TEMPLATE.format(
            stars=out["stars"], edges=out["edges"], density=fmt(density), ridge=fmt(ridge), width=fmt(width),
            large=fmt(large), donors=fmt(donors), reddening=out["reddening"], index=out["index"],
            rms_min=DR4_LARGE_RMS))
    return out


DR4_TABLE_TEMPLATE = '''"""T1's population as DR4 serves it (the method ladder's survey v2, fixes B and E of the audit of 2026-12-08):
the luminosity function, the giant branch, the thermometer's errors, the extinction and the share of large-amplitude
stars, from the pilot selection's candidates and thermometer v5 ({stars} stars). Generated by
``studies/131_method_ladder.py table``: do not edit.

Per 0.1 dex bin k of ℓ̂ = log L̂ over 1.8–3.6 (``LOG_L_EDGES``):

    p(ℓ ∈ bin k) = ``DENSITY[k]``,     ℓ uniform within the bin,
    log T_eff = ``TAU_RIDGE[k]`` + N(0, ``TAU_WIDTH[k]``²)   (the measured τ̂'s median; its spread less σ_τ̂),
    (G, σ_ℓ̂, σ_τ̂, corr(ℓ̂, τ̂), A₀) drawn from the bin's ``DONORS[k]`` (32 DR4 stars),
    E(BP − RP) = ``REDDENING_PER_A0`` · A₀,
    P(large amplitude | bin k) = ``LARGE[k]``   (the share with ŝ > 50 ppt),
    a large-amplitude star's rms A = ``LPV_RMS_MIN`` · u^(−1/α), u ~ U(0, 1), α = ``LPV_RMS_INDEX``
    (DR4's ŝ above 50 ppt fall as a power law, N(> A) ∝ A^−α, not DR3's log-normal; no dependence on νmax).

The luminosities and temperatures are measured, so ``DENSITY`` is the true function widened by their errors.

Symbols
-------
==========================  ==========  ===============================================================
code                        math        meaning
==========================  ==========  ===============================================================
``LOG_L_EDGES``             —           the bins' edges in log L/L☉
``DENSITY``                 p           each bin's share of DR4's candidates
``TAU_RIDGE``               —           the branch's log₁₀ T_eff per bin [log K]
``TAU_WIDTH``               —           its intrinsic spread [dex]
``DONORS``                  —           32 stars' (G, σ_ℓ̂, σ_τ̂, corr, A₀) per bin
``REDDENING_PER_A0``        —           E(BP − RP) / A₀
``LARGE``                   —           each bin's share of large-amplitude stars
``LPV_RMS_MIN``             —           their smallest rms [relative flux]
``LPV_RMS_INDEX``           α           the power law's index
==========================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A65, "T1's selection in the population fit"; the model and
the code (notes/model), Chapter B5, "The population as the simulator draws it".
"""
LOG_L_EDGES = {edges}
DENSITY = {density}
TAU_RIDGE = {ridge}
TAU_WIDTH = {width}
LARGE = {large}
REDDENING_PER_A0 = {reddening}
LPV_RMS_MIN = {rms_min}
LPV_RMS_INDEX = {index}
DONORS = {donors}
'''


G_BINS = np.array([7.5, 9.5, 10.5, 11.5, 12.5, 13.5])
RUNG0_TOLERANCE = {"dex": 0.1, "colour": 0.15, "loud_factor": 1.5}    # the go (module docstring, rung 0)


def survey_stats(G, noise, snr, bp_rp, n_g, shat) -> dict:
    """Rung 0's numbers of one survey: the noise per epoch and S/N medians by G (``G_BINS``), BP − RP and n_g at 5/50/95 %,
    and the share with ŝ above 50 ppt."""
    b = np.digitize(G, G_BINS) - 1
    inside = (b >= 0) & (b < G_BINS.size - 1)
    med = lambda x: [float(np.median(x[inside & (b == k)])) if np.any(inside & (b == k)) else float("nan")  # noqa: E731
                     for k in range(G_BINS.size - 1)]
    return {"noise": med(noise), "snr": med(snr), "bp_rp": np.percentile(bp_rp, [5, 50, 95]).tolist(),
            "n_g": np.percentile(n_g, [5, 50, 95]).tolist(), "loud": float(np.mean(shat > DR4_LARGE_RMS)),
            "stars": int(np.size(G))}


def dr4_rung0_reference(write: bool = True) -> dict:
    """DR4's rung-0 numbers (``survey_stats``) from the pilot selection's candidates, the noise re-based to the giants'
    floor as in the calibration (the cached jitter of ``amplitude_calibration``), written to
    ``data/ladder/rung0_dr4.json``."""
    import json

    import study_support as support
    with np.load(support.DATA / "runs" / DR4_CANDIDATES) as f:
        cand = {k: f[k] for k in f.files}
    with np.load(support.DATA / "ladder" / "dr4_jitter.npz") as f:
        idx, j_old, j_new = f["idx"], f["j_old"], f["j_new"]
    g = cand["G"][idx]
    v_old = _noise_variance(cand["scale"][idx], cand["snr"][idx], g)
    v = v_old - j_old ** 2 + j_new ** 2
    shat = np.sqrt(np.clip(cand["scale"][idx] ** 2 + v_old - v, 0.0, None))
    out = survey_stats(g, np.sqrt(v), shat / np.sqrt(v), cand["bp_rp"][idx], cand["n_g"][idx], shat)
    if write:
        (support.DATA / "ladder" / "rung0_dr4.json").write_text(json.dumps(out, indent=1))
    return out


def survey_check(candidates, thermometer, reference=None, rung0=None) -> dict:
    """Rung 0 (module docstring): a simulated survey against DR4. ŝ medians by expected νmax against the calibration's
    table (0.3–10 µHz), noise and S/N medians by G (``survey_stats``) within ``RUNG0_TOLERANCE["dex"]``; BP − RP's
    quantiles within ``["colour"]`` mag, n_g's within the dex tolerance, the share above 50 ppt within a factor
    ``["loud_factor"]``. The go: all of them."""
    import json

    import study_support as support
    with np.load(candidates) as f:
        c = {k: f[k] for k in f.files}
    ell, tau = _thermometer(thermometer, c["source_id"])
    q = quantile_table(expected_numax(ell, tau), c["scale"])
    ref = np.asarray(json.loads(Path(reference or support.DATA / "ladder" / "amplitude_dr4.json").read_text())
                     ["observed"])
    dr4 = json.loads(Path(rung0 or support.DATA / "ladder" / "rung0_dr4.json").read_text())
    centres = np.sqrt(NU_BINS[:-1] * NU_BINS[1:])
    judged = (centres > 0.3) & (centres < 10) & np.isfinite(q[:, 2])
    diff = _log(q[:, 2]) - _log(ref[:, 2])
    v = _noise_variance(c["scale"], c["snr"], c["G"])
    sim = survey_stats(c["G"], np.sqrt(v), c["scale"] / np.sqrt(v), c["bp_rp"], c["n_g"], c["scale"])
    tol = RUNG0_TOLERANCE
    dex = {k: (np.log10(sim[k]) - np.log10(dr4[k])).tolist() for k in ("noise", "snr", "n_g")}
    colour = (np.asarray(sim["bp_rp"]) - np.asarray(dr4["bp_rp"])).tolist()
    loud = sim["loud"] / dr4["loud"]
    checks = {"shat": bool(np.all(np.abs(diff[judged]) <= tol["dex"])),
              **{k: bool(np.all(np.abs(np.nan_to_num(dex[k], nan=0.0)) <= tol["dex"])) for k in dex},
              "bp_rp": bool(np.all(np.abs(colour) <= tol["colour"])),
              "loud": bool(1 / tol["loud_factor"] <= loud <= tol["loud_factor"])}
    return {"median_dex": diff.tolist(), "quantiles": q.tolist(), "dex": dex, "colour_mag": colour,
            "loud_ratio": loud, "sim": sim, "dr4": dr4, "checks": checks, "go": all(checks.values())}


if __name__ == "__main__":
    if sys.argv[1:2] == ["calibrate"]:
        print({k: v for k, v in amplitude_calibration()["fits"].items()})
    elif sys.argv[1:2] == ["rung0-reference"]:
        print(dr4_rung0_reference())
    elif sys.argv[1:2] == ["rung0"]:                    # rung0 RUN: a simulated survey's select stage against DR4
        r = Path(__file__).resolve().parent.parent / "data" / "runs" / sys.argv[2]
        res = survey_check(r / "select" / "candidates.npz", r / "survey" / "thermometer.npz")
        print({k: res[k] for k in ("checks", "go", "dex", "colour_mag", "loud_ratio")})
    elif sys.argv[1:2] == ["v2-diagnosis"]:
        print(v2_diagnosis())
    elif sys.argv[1:2] == ["floor-read"]:              # after the fetch of merge1-base and merge1-floor
        r = floor_read()
        print(r["verdict"], r["tests"], r["arms"])
    elif sys.argv[1:2] == ["floor-sample"]:
        print(floor_sample())
    elif sys.argv[1:2] == ["table"]:
        print({k: v for k, v in dr4_table().items()})
    elif sys.argv[1:2] == ["v0-figures"]:
        print(v0_figures())
    elif sys.argv[1:2] == ["v2-figures"]:
        print(v2_figures())
    else:
        print(run().name)
