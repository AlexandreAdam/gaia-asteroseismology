"""
Study 66 v1: the rehearsal v1, T1's chain under DR4's conditions, from simulated DR4 files to the law, its systematic bias
and its predictions on a held-out sky (PLAN T1.21; design ``T1_production_rehearsal_and_dr4_first_look.md`` §3; lab
notebook A49; the DR4 runbook's drill, ``design/dr4_runbook.md``).

v0 (``66_full_rehearsal.py``) tested the hand-off from stars to the law: 400 stars drawn from the template itself, the
grid, the instrument given. v1 removes every simplification production does not make, and runs the steps DR4's campaign
runs (study 83's tasks, the same options), so that it is also the drill:

  survey       ``rehearsal-survey --dr4-files``: T1's population (its luminosity function, S/N mix, per-star (ℓ̂, τ̂, φ̂)
               covariances, the large-amplitude stars), light curves **richer than the fitted model** (60 % model N, 20 %
               model P's ℓ = 0, 1, 2 comb, both from *Kepler* giants' fits mapped to each star's νmax and Δν from the law,
               20 % the template; ``simulation.richer_truths``), LSPs in 40 % of stars (three quarters from OGLE giants of
               similar ν, sequence D's scaling; the rest from the strong half of the model's prior, so captures happen),
               the instrument planted as on the quiet stars (``quiet_stars.PlantedInstrument``: the drift, a jitter by sky,
               G and colour) with the bad epochs kept, and ``N_QUIET`` quiet stars under the same instrument. Written as
               DR4 will serve them: raw DataLink batches (``batch_<k>.zip``, study 82's layout), gaia_source columns, the
               commanded scan law; ``truth.npz`` per star, with ``held_out`` for the stars on the network's test lune
               (36° of ecliptic longitude, 10 % of the sky: never seen by the network nor, below, by the fit), exactly
               a tenth of the stars drawn there, the rest on the training sky (``--held-out-share``; the pilot of
               2026-11-30 drew from the training sky alone, the simulator's default, and held none out).
  clean-list   ``epochs-to-clean``, as study 83: the reader, ψ joined from the scan law, the clean files.
  clean-quiet  the same for the quiet stars.
  quiet        ``quiet-epochs``; instrument ``instrument-fit``: the jitter, outliers and drift **fitted**, as on DR4.
  select       ``pilot-select`` with one cell taking every star: T1's cut on G, the G rows and ŝ_G with the fitted
               instrument, and on (ℓ̂, τ̂) with the survey's thermometer (``--thermometer``, ``--domain``), as DR4's
               chain cuts. The selection follows the survey's T1 table (``SELECTION``: the December list's covers the
               box, ``t1-box``; DR4's the band, ``t1``), checked at plan time to cover the cut (``require_covered``).
  stars        ``star-stage --method npe-is``: study 62's head proposing, importance sampling under the exact likelihood
               (the LSP in), the fitted instrument, k̂ flagging; every draw stored.
  merge        ``star-merge``, with each star's LSP-capture flag (A61's |log ν_c − log ν_L| < 0.6 dex, as a probability).
  rung1        ``star-stage --fallback-from``: the flagged and failed stars at 16 384 draws (the ladder's rung 1).
  merge1       ``star-merge --over-stage merge``: the rung over the stage.
  fit          ``population-fit --domain D --hold-out``: the law from the stage's draws, held-out stars left out,
               beside the same fit on the true (log νmax, log Δν) (what the per-star stage costs).
  fit-nosel    the same without the selection term (an arm: what ignoring the cut costs).
  fit-contam   the same with the contamination component (``baseline+contamination``).
  predictive   ``population-predictive``: each held-out star's (log νmax, log Δν) predicted from its (ℓ̂, τ̂, φ̂) by the
               fitted law, against the truth (PIT, coverage) and against its own likelihood (log score), with the
               truth-fit's prediction beside it.
  pred-contam  the same for the contamination model's fit: the two models ranked on stars neither saw.
  fit-g<k>     ``population-fit --g-bin k/n``: the fit on the k-th of n equal-count bins in G, brightest first (the
               S/N-split check; n = 2 in the pilot, 4 at the law's and calibration's sizes), each with its truth fit.
               The faint stars carry most of the law's information (A54, about four fifths of it on the νmax centre
               below S/N 1) and the coverage tests found the template's likelihood biased there (A66, study 93 v1):
               if the law comes out of the faint bins differently from the bright ones, the faint stars are biasing
               it; a single bin away from the others points at outliers rather than a trend with S/N. Split on G, not S/N: S/N depends on the amplitude, which falls
               with νmax, so a cut on it would select on y and bias even a correct model.

**Three sizes** (``SIZE``, one run name each; each read before the next is planned):

  ``pilot``        ~100 stars drawn (~60 kept by T1's cut), 30 000 quiet stars (study 63's size: the instrument fit's
                   bins filled): every piece end to end, checked by hand, and the per-star cost measured.
  ``law``          ~3 000 drawn (~2 000 kept, about 200 held out): does the law come back; the diagnostics' rates (k̂,
                   the ladder, the captures, the checks) DR4's pilot (runbook D2, 2 000 stars) is judged against.
  ``calibration``  ~40 000 drawn (~25 000 kept): the fast route's systematic bias measured at the science budget's
                   resolution (0.01 in b, 0.1 in c; A54), while DR4's first days need CPUs only.

**The reading, fixed before the data** (``--read``; numbers ``rhv…``, figures br01–br03): per parameter, the fit's
pull (Λ̂ − Λ_true over its error) and its bias in the science budget's units, for the stage's fit and the truth's fit
(their difference is the per-star stage's own); the arms (selection off, contamination on) beside them; the stars' fates
(ok, flagged, retried by rung 1, failed, captured by the flag, outside the domain); the held-out check's coverage of the
central 50 % and 90 % intervals by G third, spectrum kind and LSP, and the two models' mean log scores; the S/N split
(figure br04): each budget parameter's bias in each G bin, and each bin's difference from the brightest over its error
(above 2: they disagree), for the stage's fits and the truth fits (the latter's differences are the bins' own sampling
and selection, the former's beyond them the per-star stage's).
What it decides: whether the chain is ready for DR4's pilot as built (pulls within ±2, coverage within a few points of
α, the rates as the gold sample's), and, from ``calibration``, the measured bias the fast route is used at (A54, "Using
a fast method at a measured bias").

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first; ``SIZE`` set and
committed before each plan):

    gaia-seismo-jobs plan studies/66_rehearsal_v1.py --machine rusty
    gaia-seismo-jobs submit rehearsal-v1-pilot-r2 --context --resources
    python studies/66_rehearsal_v1.py --read            # after the fetch
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

SIZE = "law"          # 2026-12-01: after pilot r2 (A49, "go to law, the fit run to convergence")
SIZES = {   # stars drawn, quiet stars, stage tasks, A100 hours a stage task, the fit's draws a star and hours
    "pilot": {"n_stars": 100, "n_quiet": 30_000, "tasks": 2, "hours": 1, "max_draws": 1024, "fit_hours": 1,
              "g_bins": 2},
    "law": {"n_stars": 3000, "n_quiet": 30_000, "tasks": 20, "hours": 2, "max_draws": 1024, "fit_hours": 4,
            "g_bins": 4},
    "calibration": {"n_stars": 40_000, "n_quiet": 30_000, "tasks": 100, "hours": 4, "max_draws": 256, "fit_hours": 8,
                    "g_bins": 4},
}
PER_FILE = 1000                     # stars a raw batch (study 82)
PER_TASK = 10                       # batches an epochs-to-clean task (study 83)
SPECTRA = "template-injection-v0/input/mocks.npz"       # study 77's input: the Kepler giants' N and P fits
LSP_DONORS = "lsp-injection-v0/input/mocks.npz"         # study 78's input: the OGLE donors
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"  # study 62
SURVEY = {"seed": 66, "lsp_fraction": 0.4, "n_positions": 20_000, "spectra": SPECTRA, "lsp_donors": LSP_DONORS,
          "shares": "0.2,0.6,0.2", "ogle_share": 0.75, "dr4_files": True, "per_file": PER_FILE}
BLEND_PRIOR = "fixed"               # stated as study 83 states it (runbook D2, audit F6)
NPE = {"prior": "t1-v1", "method": "npe-is", "head": HEAD, "head_draws": 512, "is_draws": 4096, "batch": 64, "blend_prior": BLEND_PRIOR}
RUNG1 = {"prior": "t1-v1", "method": "npe-is", "head": HEAD, "head_draws": 512, "is_draws": 16384, "batch": 16,
         "blend_prior": BLEND_PRIOR}
SELECTION = {"dr3": "t1-box", "dr4": "t1"}   # the cut each T1 table covers (December list ℓ 2.2–4.0; DR4's 1.8–3.6)
ONE_CELL = {"strata": "0,1e9", "epoch_strata": "0,1e9", "cell_counts": "100000000"}

CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "HDF5_USE_FILE_LOCKING": "FALSE"}   # ceph releases an HDF5 lock late after close (study 83, 2026-12-03)


def genx(mem: str, time: str) -> dict:
    return {"partition": "genx", "cpus_per_task": 1, "mem": mem, "time": time, "environment": CPU_ENV}


def gpu(hours: float, mem: str = "32G") -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": mem,
            "time": f"{int(hours):02d}:{int(60 * (hours % 1)):02d}:00",
            "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


RERUN = ""            # the law size runs under its own name (rehearsal-v1-law); "r2" was the pilot's rerun:
                      # the pilot of 2026-11-30 (rehearsal-v1-pilot) held no star out and named its giants by the
                      # simulator's ids; its rerun, with both fixed, writes to its own folder (its done markers stay)


def selection_for(t1_table: str, named: str = "") -> str:
    """The selection of a survey drawn from ``t1_table`` (``SELECTION``, or ``named`` when given), refused at plan time
    if the table's luminosities do not cover its cut (``stars.selection.require_covered``)."""
    from gaia_asteroseismology.population_inference import t1_dr4_table, t1_list_table
    from gaia_asteroseismology.stars.selection import domain, require_covered
    name_ = named or SELECTION[t1_table]
    edges = (t1_dr4_table if t1_table == "dr4" else t1_list_table).LOG_L_EDGES
    require_covered(domain(name_), (edges[0], edges[-1]), f"the survey's T1 table {t1_table!r}")
    return name_


def name(size: str = SIZE) -> str:
    return f"rehearsal-v1-{size}" + (f"-{RERUN}" if RERUN else "")


def run(local: bool = False, root: str = "", size: str = SIZE, run_name: str = "", stage_options: dict | None = None,
        fit_resources: dict | None = None, survey_options: dict | None = None, instrument_options: dict | None = None,
        instrument_resources: dict | None = None, fit_options: dict | None = None):
    """The chain (module docstring) at ``size``. ``local``: a few stars, tiny budgets, no resources (the tests;
    ``root`` the local project folder so the stages find each other's files). Another study's variant of the chain
    (study 131's method ladder): ``run_name`` in place of ``name(size)``, ``stage_options`` laid over both NPE-IS stages'
    options (the head, the prior, ``null_population``), ``fit_resources`` in place of the fits' A100, ``survey_options``
    laid over the survey's (ladder-sim-v1: DR4's amplitude relation and LSP share), ``instrument_options`` and
    ``instrument_resources`` over the instrument fit's (ladder-sim-v2: the drift in daily bins), ``fit_options`` over the
    population fits' (ladder-sim-v2: the domain ``t1``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    sz = dict(SIZES[size])
    n = run_name or name(size)
    base = f"{root}/{n}" if root else n
    survey = {**SURVEY, "n_stars": sz["n_stars"], "n_quiet": sz["n_quiet"], **(survey_options or {})}
    npe, rung1 = {**NPE, **(stage_options or {})}, {**RUNG1, **(stage_options or {})}
    fit_extra = {"max_draws": sz["max_draws"], "maxiter": 10_000}      # A49: pilot r2 stopped unconverged at 3 000
    res = (lambda r: {}) if local else (lambda r: r)
    fit_res = fit_resources or gpu(sz["fit_hours"], "64G")
    if local:
        import study_support as support
        data = support.DATA
        survey.update(n_stars=16, n_quiet=400, n_positions=300, held_out_share=0.25, spectra=str(data / "template_injection" / "mocks.npz"),
                      lsp_donors=str(data / "lsp_injection" / "mocks.npz"), per_file=10)
        npe.update(head_draws=32, is_draws=64, batch=8, k_hat_max=100.0)       # a stand-in head: nothing flagged
        rung1.update(head_draws=32, is_draws=128, batch=8, k_hat_max=100.0)
        fit_extra.update(max_draws=32, maxiter=100)
    list_batches = math.ceil(survey["n_stars"] / survey["per_file"])
    quiet_batches = math.ceil(survey["n_quiet"] / survey["per_file"])
    sv = f"{base}/survey"
    instrument = f"{base}/instrument/instrument.npz"
    thermo = f"{sv}/thermometer.npz"               # the measurements, in the thermometer's format (its stand-in)
    selection = selection_for(survey.get("t1_table", "dr3"), (fit_options or {}).get("domain", ""))
    fit = {"truth": f"{sv}/truth.npz", "survey": f"{sv}/survey.json", "measurements": thermo, "domain": selection,
           "hold_out": True, "hold_out_sky": "none",      # the truth's held_out, the whole simulated sky (T1.28 R1)
           **fit_extra, **(fit_options or {})}
    stars, over = f"{base}/merge/stars.h5", f"{base}/merge1/stars.h5"
    predictive = {"stars": over, "truth": f"{sv}/truth.npz", "measurements": thermo, "domain": selection,
                  "max_draws": fit_extra["max_draws"],
                  "n_theta": 8 if local else 64}
    tasks = sz["tasks"] if not local else 2
    clean = lambda k, kind: math.ceil(k / PER_TASK)   # noqa: E731
    stages = (
        Stage("survey", "rehearsal-survey", survey, resources=res(genx("32G" if size != "pilot" else "8G",
                                                                       "04:00:00"))),
        Stage("clean-list", "epochs-to-clean", {"batches": f"{sv}/epochs/list", "sources": f"{sv}/sources.npz",
                                                "scan_law": f"{sv}/scan_law.npz", "per_task": PER_TASK,
                                                "n_batches": list_batches},
              count=clean(list_batches, "list"), resources=res(genx("4G", "00:30:00")), depends_on=("survey",)),
        Stage("clean-quiet", "epochs-to-clean", {"batches": f"{sv}/epochs/quiet",
                                                 "sources": f"{sv}/quiet_sources.npz",
                                                 "scan_law": f"{sv}/scan_law.npz", "per_task": PER_TASK,
                                                 "n_batches": quiet_batches},
              count=clean(quiet_batches, "quiet"), resources=res(genx("4G", "00:30:00")), depends_on=("survey",)),
        Stage("quiet", "quiet-epochs", {"clean": f"{base}/clean-quiet", "batches": quiet_batches},
              resources=res(genx("8G", "00:30:00")), depends_on=("clean-quiet",)),
        Stage("instrument", "instrument-fit", {"epochs": f"{base}/quiet/epochs.npz",
                                               **(instrument_options or {}),
                                               **({"min_stars": 5, "iterations": 2, "no_scale_check": True}
                                                  if local else {})},
              resources=res(instrument_resources or genx("16G", "02:00:00")), depends_on=("quiet",)),
        Stage("select", "pilot-select", {"clean": f"{base}/clean-list", "batches": list_batches,
                                         "instrument": instrument, "hold_out_sky": "none", "thermometer": thermo,
                                         "domain": "none" if local else selection,     # the tests' few stars
                                         **ONE_CELL},
              resources=res(genx("8G", "01:00:00")), depends_on=("clean-list", "instrument")),
        Stage("stars", "star-stage", {**npe, "lightcurves": f"{base}/select/pilot.h5", "instrument": instrument,
                                       "thermometer": thermo},
              count=tasks, resources=res(gpu(sz["hours"])), depends_on=("select",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": tasks},
              resources=res(genx("16G", "00:30:00")), depends_on=("stars",)),
        Stage("rung1", "star-stage", {**rung1, "fallback_from": stars, "lightcurves": f"{base}/select/pilot.h5",
                                      "instrument": instrument, "thermometer": thermo},
              count=tasks, resources=res(gpu(sz["hours"])), depends_on=("merge",)),
        Stage("merge1", "star-merge", {"from_stage": "rung1", "from_count": tasks, "over_stage": "merge"},
              resources=res(genx("16G", "00:30:00")), depends_on=("rung1",)),
        Stage("fit", "population-fit", {**fit, "stars": over}, resources=res(fit_res),
              depends_on=("merge1",)),
        Stage("fit-nosel", "population-fit", {**fit, "stars": over, "domain": "none", "no_truth_fit": True},
              resources=res(fit_res), depends_on=("merge1",)),
        Stage("fit-contam", "population-fit", {**fit, "stars": over, "model": "baseline+contamination",
                                               "no_truth_fit": True},
              resources=res(fit_res), depends_on=("merge1",)),
        *(Stage(f"fit-g{k}", "population-fit", {**fit, "stars": over, "g_bin": f"{k}/{sz['g_bins']}",
                                                 **({"domain": "none"} if local else {})},     # the tests' few stars
                resources=res(fit_res), depends_on=("merge1",))
          for k in range(1, sz["g_bins"] + 1)),
        Stage("predictive", "population-predictive", {**predictive, "fit": f"{base}/fit/fit.npz"},
              resources=res(gpu(1)), depends_on=("fit",)),
        Stage("pred-contam", "population-predictive", {**predictive, "fit": f"{base}/fit-contam/fit.npz",
                                                       "model": "baseline+contamination"},
              resources=res(gpu(1)), depends_on=("fit-contam",)),
    )
    return Run(n, stages, description=f"Study 66 v1 ({size}): the rehearsal under DR4's conditions, the NPE route, "
                                      "the law, its bias and its held-out predictions")


# The science budget's parameters (A54; ``validation.population_budget``): y = a + B (ℓ, τ), B = [[b₁, c₁], [b₂, c₂]],
# in the fit's θ at fixed mass: b₁ = −a_g, c₁ = 4 a_g + b_ν, b₂ = −1.5 a_ρ, c₂ = 6 a_ρ + b_Δ.
BUDGET = {"b1": ({"a_g": -1.0}, 0.01), "c1": ({"a_g": 4.0, "b_nu": 1.0}, 0.1),
          "b2": ({"a_rho": -1.5}, 0.01), "c2": ({"a_rho": 6.0, "b_dnu": 1.0}, 0.1)}
BUDGET_WORDS = {"b1": "BOne", "c1": "COne", "b2": "BTwo", "c2": "CTwo"}      # LaTeX macro names take no digits
ARMS = {"fit": "the stage's draws", "fit-truth": "the true y", "fit-nosel": "no selection term",
        "fit-contam": "contamination"}
EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu")


def budget_bias(theta: dict, names, cov, truth: dict) -> dict:
    """Each budget parameter's bias (estimate − truth) and error, in the science budget's units."""
    names = list(names)
    out = {}
    for k, (combo, budget) in BUDGET.items():
        g = np.zeros(len(names))
        for name, w in combo.items():
            g[names.index(name)] = w
        est = sum(w * theta[n] for n, w in combo.items())
        true = sum(w * truth[n] for n, w in combo.items())
        err = float(np.sqrt(max(g @ np.asarray(cov) @ g, 0.0)))
        out[k] = ((est - true) / budget, err / budget)
    return out


def read(size: str = SIZE, path: Path | None = None) -> dict:
    """Figures br01 (the budget parameters' bias by arm), br02 (the held-out coverage) and br04 (the S/N split, when its
    fits are there), numbers ``rhv…`` (module docstring)."""
    import json

    import matplotlib.pyplot as plt
    import study_support as support
    base = path or support.DATA / "runs" / name(size)
    nums, out = {}, {}
    fits = {}
    for arm in ("fit", "fit-nosel", "fit-contam"):
        f = base / arm / "fit.json"
        if not f.exists():
            continue
        js = json.loads(f.read_text())
        with np.load(base / arm / "fit.npz") as z:
            fits[arm] = (js, {k: z[k] for k in z.files})
    js, z = fits["fit"]
    truth = js["truth"]
    names = [str(n) for n in z["names"]]
    bias = {}
    for arm, (_, zz) in fits.items():                 # each arm its own parameters (a model may add some)
        own = [str(n) for n in zz["names"]]
        bias[arm] = budget_bias(dict(zip(own, zz["theta"], strict=True)), own, zz["covariance"], truth)
    if "theta_truth" in z:
        bias["fit-truth"] = budget_bias(dict(zip(names, z["theta_truth"], strict=True)), names, z["covariance_truth"],
                                        truth)
    out["bias"] = bias
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.axhspan(-1, 1, color="tab:green", alpha=0.12, lw=0)
        ax.axhline(0, color="0.5", lw=1)
        arms = [a for a in ARMS if a in bias]
        for j, arm in enumerate(arms):
            x = np.arange(len(BUDGET)) + 0.18 * (j - (len(arms) - 1) / 2)
            b = np.array([bias[arm][k][0] for k in BUDGET])
            e = np.array([bias[arm][k][1] for k in BUDGET])
            ax.errorbar(x, b, e, fmt="o", ms=8, capsize=3, label=ARMS[arm])
        ax.set_xticks(range(len(BUDGET)), ["$b_1$", "$c_1$", "$b_2$", "$c_2$"])
        ax.set_ylabel("bias / science budget")
        ax.text(0.01, 0.97, "green: within the budget", transform=ax.transAxes, va="top", fontsize=13,
                color="tab:green")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "br01_rehearsal_bias.pdf", bbox_inches="tight")
        plt.close(fig)
    for arm, d in bias.items():
        tag = {"fit": "Stage", "fit-truth": "Truth", "fit-nosel": "NoSel", "fit-contam": "Contam"}[arm]
        for k, (b, e) in d.items():
            nums[f"rhv{BUDGET_WORDS[k]}{tag}Bias"] = f"{b:+.1f}"
            nums[f"rhv{BUDGET_WORDS[k]}{tag}Err"] = f"{e:.1f}"
    for k in EXPONENTS:
        p = js["pulls_cells"].get(k) if js.get("pulls_cells") else None
        if p is not None:
            nums[f"rhvPull{k.replace('_', '').capitalize()}"] = f"{p:+.1f}"
    st = js["statuses"]
    nums.update(rhvStars=str(js["stars_in_stage"]), rhvUsed=str(js["stars_used"]),
                rhvHeldOut=str(js["left_out"].get("held_out", 0)), rhvFlagged=str(st.get("flagged", 0)),
                rhvFailed=str(st.get("failed", 0)), rhvRetried=str(js["rungs"].get("1", 0)),
                rhvOutside=str(js["left_out"].get("outside_domain", 0)))
    try:
        from gaia_asteroseismology.star_inference import star_stage as ss
        stars = ss.read(base / "merge1" / "stars.h5")["stars"]
        if "lsp_flag" in stars:
            nums["rhvCaptureFlagged"] = str(int(np.sum(stars["lsp_flag"])))
        sec = np.asarray(stars["seconds"], float)
        nums.update(rhvSecondsMedian=f"{np.median(sec):.0f}", rhvSecondsMean=f"{np.mean(sec):.0f}",
                    rhvSecondsMax=f"{np.max(sec):.0f}", rhvKhatMedian=f"{np.median(stars['k_hat']):.2f}",
                    rhvEssMedian=f"{np.median(stars['is_ess']):.0f}")
    except (OSError, KeyError):
        pass
    try:                                              # the survey, the selection and the fitted instrument
        sv = json.loads((base / "survey" / "survey.json").read_text())
        sel = json.loads((base / "select" / "summary.json").read_text())
        ins = json.loads((base / "instrument" / "summary.json").read_text())
        nums.update(rhvDrawn=str(sv["n_stars"]), rhvSelected=str(sel["pilot"]), rhvOutsideG=str(sel["outside_g"]),
                    rhvDriftPlanted=f"{1e3 * sv['instrument']['drift_rms']:.2f}",
                    rhvDriftFitted=f"{1e3 * ins['drift_rms']:.2f}",
                    rhvJitterPlanted=f"{1e3 * sv['instrument']['j_ref']:.2f}",
                    rhvJitterFittedLow=f"{1e3 * np.min(ins['j0']):.2f}", rhvJitterFittedHigh=f"{1e3 * np.max(ins['j0']):.2f}",
                    rhvJitterFittedMedian=f"{1e3 * np.median(ins['j0']):.2f}",
                    rhvFitConverged="yes" if js["fit_cells"].get("converged") else "no")
    except (OSError, KeyError):
        pass
    preds = {}
    for arm in ("predictive", "pred-contam"):
        f = base / arm / "predictive.json"
        if f.exists():
            preds[arm] = json.loads(f.read_text())
    if "predictive" in preds:
        pr = preds["predictive"]
        alphas = np.linspace(0, 1, 41)
        with np.load(base / "predictive" / "per_star.npz") as zz:
            pit = {"the stage's law": zz["pit"]}
            if "pit_truth_fit" in zz.files:
                pit["the true y's law"] = zz["pit_truth_fit"]
        with plt.rc_context(big):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
            for d, (a, label) in enumerate(zip(axes, (r"$\log\nu_{\max}$", r"$\log\Delta\nu$"), strict=True)):
                a.plot([0, 1], [0, 1], color="0.6", ls=":")
                for key, p in pit.items():
                    a.plot(alphas, [np.mean(np.abs(p[:, d] - 0.5) < al / 2) for al in alphas], lw=2.4, label=key)
                a.set(title=label, xlabel=r"central interval $\alpha$", xlim=(0, 1), ylim=(0, 1))
            axes[0].set_ylabel("held-out truths inside")
            axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
            fig.tight_layout()
            fig.savefig(support.FIGURES / "br02_rehearsal_predictive.pdf", bbox_inches="tight")
            plt.close(fig)
        cov = pr["coverage"]["all"]
        nums.update(rhvPredStars=str(pr["stars"]),
                    rhvPredNuFifty=f"{100 * cov['central50'][0]:.0f}", rhvPredNuNinety=f"{100 * cov['central90'][0]:.0f}",
                    rhvPredDnuFifty=f"{100 * cov['central50'][1]:.0f}",
                    rhvPredDnuNinety=f"{100 * cov['central90'][1]:.0f}",
                    rhvPredSdNu=f"{pr['predictive_sd_median'][0]:.3f}", rhvPredScore=f"{pr['score_mean']:.2f}")
        if "pred-contam" in preds:
            nums["rhvPredScoreContam"] = f"{preds['pred-contam']['score_mean']:.2f}"
    split = split_check(base, truth)
    if split:
        out["split"] = split["halves"]
        nums.update(split["numbers"])
    support.replace_numbers("rhv", nums)
    out["numbers"] = nums
    return out


SPLIT_Z = 2.0          # a bin disagrees with the brightest when a budget parameter's difference exceeds this many of its errors


def split_check(base: Path, truth: dict, write: bool = True) -> dict | None:
    """The S/N-split check (module docstring): each budget parameter's bias in each G bin (``fit-g<k>``, 1 the
    brightest), for the stage's fits and the truth fits, and each bin's difference from the brightest over its error
    (the bins share no star, so their errors add in quadrature). Figure br04, numbers ``rhvSplit…`` (bins named One,
    Two, ...). None when the bin fits are absent."""
    import json

    import matplotlib.pyplot as plt
    import study_support as support
    words = ("One", "Two", "Three", "Four", "Five", "Six")
    bins = []
    for k in range(1, len(words) + 1):
        f = base / f"fit-g{k}" / "fit.json"
        if not f.exists():
            break
        js = json.loads(f.read_text())
        with np.load(base / f"fit-g{k}" / "fit.npz") as z:
            names = [str(n) for n in z["names"]]
            row = {"stars": js["stars_used"], "g_range": js.get("g_range"),
                   "stage": budget_bias(dict(zip(names, z["theta"], strict=True)), names, z["covariance"], truth)}
            if "theta_truth" in z.files:
                row["truth"] = budget_bias(dict(zip(names, z["theta_truth"], strict=True)), names,
                                           z["covariance_truth"], truth)
        bins.append(row)
    if len(bins) < 2:
        return None
    nums = {"rhvSplitBins": str(len(bins))}
    worst = {}
    for j, b in enumerate(bins):
        nums[f"rhvSplit{words[j]}Stars"] = str(b["stars"])
        if b["g_range"]:
            nums[f"rhvSplit{words[j]}G"] = f"{b['g_range'][0]:.1f}--{b['g_range'][1]:.1f}"
    for kind, tag in (("stage", "Stage"), ("truth", "Truth")):
        if not all(kind in b for b in bins):
            continue
        zs = []
        for k in BUDGET:
            b0, e0 = bins[0][kind][k]
            for j, b in enumerate(bins):
                bj, ej = b[kind][k]
                nums[f"rhvSplit{BUDGET_WORDS[k]}{words[j]}{tag}"] = f"{bj:+.1f}"
                if j:
                    z = (bj - b0) / max(np.hypot(ej, e0), 1e-12)
                    zs.append(abs(z))
                    nums[f"rhvSplit{BUDGET_WORDS[k]}{words[j]}Z{tag}"] = f"{z:+.1f}"
        worst[kind] = float(max(zs))
        nums[f"rhvSplitWorst{tag}"] = f"{worst[kind]:.1f}"
    nums["rhvSplitAgree"] = "yes" if worst.get("stage", np.inf) <= SPLIT_Z else "no"
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(bins)))
    with plt.rc_context(big):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.axhspan(-1, 1, color="tab:green", alpha=0.12, lw=0)
        ax.axhline(0, color="0.5", lw=1)
        width = 0.7 / (2 * len(bins))
        for j, b in enumerate(bins):
            g = f"G {b['g_range'][0]:.1f}–{b['g_range'][1]:.1f}" if b["g_range"] else f"bin {j + 1}"
            for m, (kind, marker) in enumerate((("stage", "o"), ("truth", "s"))):
                if kind not in b:
                    continue
                x = np.arange(len(BUDGET)) + width * (2 * j + m - len(bins) + 0.5)
                v = np.array([b[kind][k][0] for k in BUDGET])
                e = np.array([b[kind][k][1] for k in BUDGET])
                ax.errorbar(x, v, e, fmt=marker, ms=8, capsize=3, color=colours[j],
                            mfc=colours[j] if kind == "stage" else "none", label=g if kind == "stage" else None)
        ax.set_xticks(range(len(BUDGET)), ["$b_1$", "$c_1$", "$b_2$", "$c_2$"])
        ax.set_ylabel("bias / science budget")
        ax.set_title("the law from each G bin (open: true y)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "br04_rehearsal_split.pdf", bbox_inches="tight")
        plt.close(fig)
    return {"halves": bins, "numbers": nums, "worst": worst}


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    print(read()["numbers"])
