"""
Study 66: the full rehearsal, from simulated DR4 light curves to the population's exponents (T1.14d–e, T1.8; lab notebook
A49).

The question the whole pipeline answers: given a survey of luminous giants drawn from a population whose scaling
relations we know, does the chain (the instrument, each star's stored likelihood, the population fit) return the
relations' exponents within their errors? The first round recovers the **textbook** law (your call, 2026-11-24: the
simpler start), with the exponents **free** in the fit.

**Done (``--check``, the laptop): the population fit alone, on synthetic surveys.** Stars drawn from the population model
(``population_model.default_population(template=True)``: masses log-normal, luminosities uniform over log L 2.5–3.7,
T_eff along the giant branch, [Fe/H] falling with luminosity and the mass shifted by it (0.36 dex per dex at fixed
L and T_eff), the textbook relations (no metallicity term) with offsets f and scatter s, the catalogue's [Fe/H] to 0.1 dex, Gaia's L and T_eff with their errors
and a share of luminosity outliers, 5 % of stars with a measured mass), each star's (log νmax, log Δν) measured to 0.01
dex (one narrow Gaussian component, the per-star method left out), and the fit
(``population_inference.exponent_fit``) with the four exponents free:

  * one survey of 400 stars and eight of 4000: each parameter's pull (fit − truth over its error);
  * the metallicity terms and the mass's slope recovered; a catalogue offset of 0.1 dex; the metallicity ignored;
  * the same 4000-star survey with the latents' population flat (the M5 model's broad priors on l and τ,
    ``FLAT_LATENTS``): the dilution the latents' population removes.

Numbers ``frh…``, figure bf01 (the exponents' pulls over the eight surveys, and the flat-latents fit beside them).

**The chain (the cluster; ``run()``):**

  survey   one task: 400 giants from the same population, their nested-template light curves on DR4's sampling (G only,
           the calibrated systematics, a known planted jitter, an LSP in 40 % of them over the model's own prior), the light-curve file, the truth (each star's m, l, τ,
           y; Gaia's measurements) and the instrument file. 1 CPU, 8 GB, 30 min.
  stars    ``star-stage`` (T1.14b), 100 tasks of 4 stars, the LSP in every star's model (references in 8 bands), the
           known instrument; one A100, 1 CPU, 32 GB, 4 h (23–45 A100-minutes a star measured on its first submission,
           2026-11-26: four fit in 4 h; a task starts a star only if its longest so far fits). Its stored cells.
  merge    ``star-merge``.
  fit      the population fit on the cells (every cell's integral: ``pieces_from_cells``) and, beside it, on the truth's y (the fit's own
           check): each parameter's pull. 1 CPU, 16 GB, 30 min.

Left out of this round, on purpose (A49, "What the rehearsal leaves out"): the LSP's physics (its periods follow the
model's prior), the instrument's own fit, a law other
than the textbook's, the metallicity catalogue's full error model, masses from isochrones, the selection function, the thermometer, Kepler's anchors, BP
and RP, the drift, contaminated calibrators, the posterior predictive checks.

Usage:

    python studies/66_full_rehearsal.py --check        # the population fit on synthetic surveys -> numbers frh…, bf01
    gaia-seismo-jobs plan studies/66_full_rehearsal.py --machine rusty-local
    gaia-seismo-jobs submit full-rehearsal-v0 --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

sys.path.insert(0, str(Path(__file__).parent))

NAME = "full-rehearsal-v0"
N_STARS, N_SHARDS = 400, 100
SURVEY = {"n_stars": N_STARS, "seed": 66, "jitter": 1e-3, "lsp_fraction": 0.4}
STAGE = {"prior": "t1-v1", "lightcurves": f"{NAME}/survey/lightcurves.h5", "instrument": f"{NAME}/survey/instrument.npz",
         "lsp_bands": 8, "max_minutes": 15.0, "task_minutes": 230.0}
FIT = {"stars": f"{NAME}/merge/stars.h5", "truth": f"{NAME}/survey/truth.npz", "survey": f"{NAME}/survey/survey.json",
       "hold_out_sky": "none", "domain": "none"}                                  # the whole simulated sky (T1.28 R1)
CPU = {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "04:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
FIT_CPU = {"cpus_per_task": 1, "mem": "16G", "time": "00:30:00"}


def run(local: bool = False, root: str = "") -> Run:
    """The chain (module docstring). ``local``: 4 stars in one shard, tiny budgets (the tests; ``root``: the local
    results' project folder, so that the stages find each other's files by absolute paths)."""
    if local:
        base = f"{root}/{NAME}" if root else NAME
        survey = {**SURVEY, "n_stars": 4, "n_positions": 100}
        stage = {**STAGE, "lightcurves": f"{base}/survey/lightcurves.h5", "instrument": f"{base}/survey/instrument.npz",
                 "max_cells": 150, "max_minutes": 0.2, "lsp_points": 8, "lsp_bands": 2, "n_q": 2, "n_s": 2,
                 "chunk": 512, "task_minutes": 0.0}
        fit = {"stars": f"{base}/merge/stars.h5", "truth": f"{base}/survey/truth.npz",
               "survey": f"{base}/survey/survey.json", "maxiter": 200, "hold_out_sky": "none", "domain": "none"}
        shards, res = 1, (lambda r: {})
    else:
        survey, stage, fit, shards, res = SURVEY, STAGE, FIT, N_SHARDS, (lambda r: r)
    return Run(NAME, (
        Stage("survey", "rehearsal-survey", survey, resources=res(CPU)),
        Stage("stars", "star-stage", stage, count=shards, resources=res(GPU), depends_on=("survey",)),
        Stage("merge", "star-merge", {"from_stage": "stars", "from_count": shards}, resources=res(CPU),
              depends_on=("stars",)),
        Stage("fit", "population-fit", fit, resources=res(FIT_CPU), depends_on=("merge", "survey"))),
        description="Study 66: the full rehearsal, simulated DR4 light curves to the population's exponents")

EXPONENTS = ("a_g", "b_nu", "a_rho", "b_dnu")
SHOWN = EXPONENTS + ("f_nu", "f_dnu", "log_s_nu", "log_s_dnu", "mu_M", "log_sig_M", "logit_eta")
MEASURE = 0.01                       # dex: each star's (log νmax, log Δν) in the synthetic surveys
SEEDS = tuple(range(10, 18))


METAL = ("gamma_nu", "gamma_dnu", "k_feh")


def population(metallicity: bool = True, offset: float = 0.0):
    from gaia_asteroseismology.population_inference.population_model import default_population
    return default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=metallicity,
                              feh_offset=offset)


def synthetic(pop, n: int, seed: int, ignore_metallicity: bool = False):
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    s = pop.sample(n, np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 100)
    comps = [ef.components_from_truth(y + rng.normal(0, MEASURE, 2), MEASURE) for y in s["logy"]]
    feh = None if ignore_metallicity or not pop.metallicity else s["feh_obs"]
    return ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"], feh, pop.feh_error)


def check(write: bool = False) -> dict:
    """The population fit on synthetic surveys (module docstring)."""
    import json

    import matplotlib.pyplot as plt
    import study_support as support
    from misspecification_figures import style

    from gaia_asteroseismology.population_inference import exponent_fit as ef
    pop = population()
    truth = ef.truth_theta(pop.hyper, population=pop)
    pull = lambda r, k: (r["theta"][k] - truth[k]) / r["error"][k] if r["error"][k] > 0 else np.nan   # noqa: E731
    small = ef.fit(synthetic(pop, 400, 3))
    many = [ef.fit(synthetic(pop, 4000, s), maxiter=1500) for s in SEEDS]
    flat = ef.fit(synthetic(pop, 4000, SEEDS[0]), fixed=ef.FLAT_LATENTS)
    offset = ef.fit(synthetic(population(offset=0.1), 4000, SEEDS[0]), maxiter=1500)
    ignored = [ef.fit(synthetic(pop, 4000, s, ignore_metallicity=True), maxiter=1500) for s in SEEDS]
    pulls = np.array([[pull(r, k) for k in SHOWN + METAL] for r in many])
    ign = np.array([[pull(r, k) for k in EXPONENTS] for r in ignored])
    with style():
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for j, k in enumerate(EXPONENTS):
            ax.scatter(np.full(len(SEEDS), j) + np.linspace(-0.15, 0.15, len(SEEDS)), pulls[:, j], s=30, color="0.3",
                       label="latents' population fitted" if j == 0 else None)
            ax.scatter(j + 0.3, pull(flat, k), s=60, marker="x", color="tab:red", label="latents flat (M5)" if j == 0 else None)
        ax.axhspan(-1, 1, color="0.9", zorder=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xticks=range(len(EXPONENTS)), xticklabels=[r"$a_g$", r"$b_\nu$", r"$a_\rho$", r"$b_{\Delta\nu}$"],
               ylabel="fit $-$ truth (error bars)", title="8 synthetic surveys of 4000 stars")
        ax.set_yscale("symlog", linthresh=2)
        ax.set_ylim(-30, 30)
        ax.set_yticks([-20, -10, -2, -1, 0, 1, 2, 10, 20], ["$-20$", "$-10$", "$-2$", "$-1$", "0", "1", "2", "10", "20"])
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bf01_exponent_pulls.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"frhSmallAg": f"{small['theta']['a_g']:.3f}", "frhSmallAgErr": f"{small['error']['a_g']:.3f}",
               "frhSmallArho": f"{small['theta']['a_rho']:.3f}", "frhSmallArhoErr": f"{small['error']['a_rho']:.3f}",
               "frhSmallBnuErr": f"{small['error']['b_nu']:.2f}",
               "frhSmallMaxPull": f"{max(abs(pull(small, k)) for k in EXPONENTS):.1f}",
               "frhManyAgErr": f"{np.median([r['error']['a_g'] for r in many]):.3f}",
               "frhManyArhoErr": f"{np.median([r['error']['a_rho'] for r in many]):.3f}",
               "frhManyBnuErr": f"{np.median([r['error']['b_nu'] for r in many]):.2f}",
               "frhManyMeanPullMax": f"{np.nanmax(np.abs(np.nanmean(pulls[:, :4], 0))):.2f}",
               "frhManyPullSdLo": f"{np.nanmin(np.nanstd(pulls[:, :4], 0)):.2f}",
               "frhManyPullSdHi": f"{np.nanmax(np.nanstd(pulls[:, :4], 0)):.2f}",
               "frhFlatAg": f"{flat['theta']['a_g']:.2f}", "frhFlatAgPull": f"{abs(pull(flat, 'a_g')):.0f}",
               "frhFlatArho": f"{flat['theta']['a_rho']:.2f}", "frhSurveys": str(len(SEEDS)),
               "frhMeasure": f"{MEASURE:g}",
               "frhGammaNuErr": f"{np.median([r['error']['gamma_nu'] for r in many]):.3f}",
               "frhGammaDnuErr": f"{np.median([r['error']['gamma_dnu'] for r in many]):.3f}",
               "frhKErr": f"{np.median([r['error']['k_feh'] for r in many]):.3f}",
               "frhMetalMeanPullMax": f"{np.nanmax(np.abs(np.nanmean(pulls[:, -3:], 0))):.1f}",
               "frhMetalPullSd": f"{np.nanmean(np.nanstd(pulls[:, -3:], 0)):.1f}",
               "frhOffsetShift": f"{max(abs(offset['theta'][k] - many[0]['theta'][k]) / many[0]['error'][k] for k in EXPONENTS):.2f}",
               "frhIgnoredMeanPullMax": f"{np.nanmax(np.abs(np.nanmean(ign, 0))):.1f}",
               "frhIgnoredWorst": {0: "a_g", 1: "b_nu", 2: "a_rho", 3: "b_dnu"}[int(np.nanargmax(np.abs(np.nanmean(ign, 0))))]}
    numbers["frhIgnoredWorst"] = {"a_g": r"$a_g$", "b_nu": r"$b_\nu$", "a_rho": r"$a_\rho$",
                                  "b_dnu": r"$b_{\Delta\nu}$"}[numbers["frhIgnoredWorst"]]
    if write:
        support.replace_numbers("frh", numbers)
    print(json.dumps(numbers, indent=1))
    return numbers


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(write=True)
    else:
        print(__doc__)
