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

Rungs 1 and 2 are one run (``LADDER_STEP=sim``, ``SIM``, now ``ladder-sim-v1``: v0's chain with DR4's amplitude relation
and an LSP share of 0.1): study 66 v1's chain (the rehearsal under DR4's conditions:
simulated raw DR4 batches through the reader and the clean step, ψ through the scan law's join, the quiet stars'
instrument planted and fitted, T1's population and cut, light curves richer than the template, LSPs from OGLE donors)
at its law size (~3 000 stars drawn, ~2 000 kept), with network-dr4-v1's head (``em-dr4-v1/head/model.eqx``, the
training's latest checkpoint) under ``t1-dr4`` in place of study 62's under ``t1-v1``, and the fits on genx cores.
Study 66's own law run (``rehearsal-v1-law``, planned with study 62's network) was never submitted; this replaces it.
Rung 3 (``LADDER_STEP=em``, ``EM``) is study 115's loop on rung 1's stars, round 0 being rung 1's draws and rung 2's
fit; planned after rung 1 and 2 are read (autoslurm has no dependency on another run). Rung 4 refuses to plan.

**The reading, fixed before the data** (``--read``, after the fetch; numbers ``mld…``):

  rung 0   the survey against DR4: the selected stars' ŝ quantiles (10, 25, 50, 75, 90 %) in bins of expected νmax
           (``select/candidates.npz`` against the calibration's DR4 table). **Go**: medians within ±0.1 dex of DR4's in
           every bin of 0.3–10 µHz with ≥ 20 stars; otherwise rungs 1–3 test another survey than DR4's and are not read.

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

    python studies/131_method_ladder.py calibrate                                       # the amplitude law, lad01
    python studies/131_method_ladder.py v0-figures                                      # v0's read, lad02-03
    LADDER_STEP=sim gaia-seismo-jobs plan studies/131_method_ladder.py --machine rusty
    gaia-seismo-jobs submit ladder-sim-v1 --context --resources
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
SIM = "ladder-sim-v1"
SURVEY = {"amplitude": "dr4", "lsp_fraction": 0.1}     # the survey's amplitudes as DR4's (``amplitude_calibration``)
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
    return s66.run(local=local, size="law", run_name=SIM, stage_options=STAGE, fit_resources=FIT_CPU,
                   survey_options=SURVEY)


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


def survey_check(candidates, thermometer, reference=None) -> dict:
    """Rung 0 (module docstring): a simulated survey's ŝ medians by expected νmax against DR4's (the calibration's
    table), the go on 0.3–10 µHz."""
    import json

    import study_support as support
    with np.load(candidates) as f:
        sid, scale = f["source_id"], f["scale"]
    ell, tau = _thermometer(thermometer, sid)
    q = quantile_table(expected_numax(ell, tau), scale)
    ref = np.asarray(json.loads(Path(reference or support.DATA / "ladder" / "amplitude_dr4.json").read_text())
                     ["observed"])
    centres = np.sqrt(NU_BINS[:-1] * NU_BINS[1:])
    judged = (centres > 0.3) & (centres < 10) & np.isfinite(q[:, 2])
    diff = _log(q[:, 2]) - _log(ref[:, 2])
    return {"median_dex": diff.tolist(), "go": bool(np.all(np.abs(diff[judged]) <= 0.1)), "quantiles": q.tolist()}


if __name__ == "__main__":
    if sys.argv[1:2] == ["calibrate"]:
        print({k: v for k, v in amplitude_calibration()["fits"].items()})
    elif sys.argv[1:2] == ["v0-figures"]:
        print(v0_figures())
    else:
        print(run().name)
