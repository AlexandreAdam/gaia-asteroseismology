"""
Step 11: does a per-star drift term remove the false detections of a shared calibration drift? (M5.3)

Re-analyses study 07's drift-dose sets (a drift shared by all stars: a red-noise curve of timescale
200 d and rms sigma_d = 2.5e-4 ... 2e-3, plus steps of rms sigma_d / 2 at the ends of the long DR3
gaps) and its baseline, three bands together, relative jitter marginalised, per-band and FoV
offsets marginalised, and two nuisance variants:

  A        no drift term
  drift    a cosine series of M = 8 terms per band over the star's baseline (prior rms 1e-3)

for the template and the constant star alike; Lambda > 3 is a detection.

The per-star term can only absorb drifts slower than about T/M (the likelihood note explains why);
this study measures how much of study 07's 200-day drift it removes before the population node of
M5b.

Cached results: data/drift_terms.pkl (--rerun). Figure d01; numbers \\drift... in notes/numbers.tex.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle
import sys
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from study_support import COLORS, DATA, FIGURES, apply_style, save_numbers

from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
from gaia_asteroseismology.observations.unit_conversions import reference_flux
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.marginal_likelihood import DiagonalSolver
from gaia_asteroseismology.star_inference.multiband import MultibandSolver
from gaia_asteroseismology.star_inference.noise_models import JitterPrior, NoiseModel, fit_noise
from gaia_asteroseismology.star_inference.nuisance_models import (
    band_offsets,
    drift_basis,
    fov_offsets,
)
from gaia_asteroseismology.stars.solar_like import solar_like_kernel
from gaia_asteroseismology.validation.monte_carlo import worker_count
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered

CACHE = DATA / "drift_terms.pkl"
SET_DIR = DATA / "misspecification"
SETS = {"baseline": 0.0, "dose_drift_rms_0.00025": 2.5e-4, "dose_drift_rms_0.0005": 5e-4,
        "dose_drift_rms_0.001": 1e-3, "dose_drift_rms_0.002": 2e-3}
VARIANTS = {"A": None, "drift": 8}
RATIO = (1.0, 1.4, 0.8)
Q_TEMPLATE = 20.0
AMPLITUDES = np.array([0.5, 1.0, 2.0, 4.0])
FINE_AMPLITUDES = 2.0 ** np.arange(-1.5, 2.75, 0.25)
FREQ_STEP = 2
SCREEN_NOISE = NoiseModel(jitter=JitterPrior.half_normal(1.0, (0.0, 1.0)), relative_jitter=True)
FINE_NOISE = NoiseModel(jitter=JitterPrior.half_normal(1.0, np.arange(0.0, 3.01, 0.125)),
                        relative_jitter=True)
THRESHOLD = 3.0


def template(t, band, y, sigma, f, amps, noise, cols):
    lls = []
    for a in amps:
        kernel = solar_like_kernel(f, a, Q_TEMPLATE)
        fit = fit_noise(lambda var, k=kernel: MultibandSolver(k, t, band, np.sqrt(var), RATIO),
                        y, sigma, band, noise, X=cols.X, prior_var=cols.prior_var)
        lls.append(fit.log_likelihood)
    return float(logsumexp(lls) - np.log(len(amps)))


def analyse(star):
    t, band, y, sigma, fov, psi = (star[k] for k in ("t", "band", "y", "sigma", "fov", "psi"))
    T = t.max() - t.min()
    fr = frequency_grid(T)[::FREQ_STEP]
    fr = fr[fr - 0.08 * fr > 0]
    sg = float(np.median(sigma[band == 0]))
    out = {"T": T}
    offsets = band_offsets(band) + fov_offsets(band, fov)
    for name, n_drift in VARIANTS.items():
        cols = offsets if n_drift is None else offsets + drift_basis(t, band, n_drift)
        screen = [template(t, band, y, sigma, f, AMPLITUDES * sg, SCREEN_NOISE, cols) for f in fr]
        k = int(np.argmax(screen))
        best = template(t, band, y, sigma, fr[k], FINE_AMPLITUDES * sg, FINE_NOISE, cols)
        const = fit_noise(DiagonalSolver, y, sigma, band, FINE_NOISE, X=cols.X,
                          prior_var=cols.prior_var).log_likelihood
        out[f"{name}_f"], out[f"{name}_lambda"] = float(fr[k]), float(best - const)
    return out


def stars_of(name):
    lc, truth_path = SET_DIR / name / "lightcurves.h5", SET_DIR / name / "truth.h5"
    if not lc.exists():
        raise SystemExit(f"{lc} missing: run studies/07_misspecification.py --rerun first")
    truth = read_truth(truth_path)["truth"]
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    lcf = read_lightcurves(lc, unit="relative_flux")
    stars = []
    for j, src in enumerate(lcf.sources):
        lc_j = lcf.lightcurves[j]
        y = lc_j.value.copy()
        for b in (0, 1, 2):                       # a starting point only: offsets are marginalised
            sel = lc_j.band == b
            if sel.any():
                y[sel] -= reference_flux(y[sel], lc_j.error[sel])
        i = row[src.source_id]
        stars.append(dict(t=lc_j.t, band=lc_j.band.astype(int), y=y, sigma=lc_j.error,
                          fov=lc_j.epochs.fov.astype(int), psi=lc_j.epochs.psi,
                          cls=str(truth["variability_class"][i]), numax=float(truth["numax"][i]),
                          dnu=float(truth["dnu"][i])))
    return stars


def run_all():
    results = {}
    for name in SETS:
        ts = time.time()
        stars = stars_of(name)
        with Pool(worker_count()) as pool:
            res = pool.map(analyse, stars, chunksize=1)
        for st, r in zip(stars, res, strict=True):
            r.update(cls=st["cls"], numax=st["numax"], dnu=st["dnu"])
        results[name] = res
        print(f"{name:28s} {time.time() - ts:5.0f} s", flush=True)
    return results


def col(res, key):
    return np.array([r[key] for r in res])


def rates(res, lam, f):
    cls = col(res, "cls")
    const, solar = cls == "constant", cls == "solar_like"
    rec = numax_recovered(f[solar], col(res, "numax")[solar], col(res, "dnu")[solar],
                          col(res, "T")[solar])
    return (float(np.mean(lam[const] > THRESHOLD)), float(np.mean(lam[solar] > THRESHOLD)),
            float(np.mean(rec)))


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run_all()
        CACHE.write_bytes(pickle.dumps(results))

    print("per variant: false / true detections / recovered [%]")
    num = {}
    keys = {"baseline": "Base", "dose_drift_rms_0.00025": "A", "dose_drift_rms_0.0005": "B",
            "dose_drift_rms_0.001": "C", "dose_drift_rms_0.002": "D"}
    vkey = {"A": "None", "drift": "Basis"}
    for name, res in results.items():
        row = []
        for v in VARIANTS:
            fp, det, rec = rates(res, col(res, f"{v}_lambda"), col(res, f"{v}_f"))
            row.append(f"{v}: {100 * fp:3.0f} {100 * det:3.0f} {100 * rec:3.0f}")
            num[f"driftFalse{vkey[v]}{keys[name]}"] = round(100 * fp)
            num[f"driftDet{vkey[v]}{keys[name]}"] = round(100 * det)
            num[f"driftRec{vkey[v]}{keys[name]}"] = round(100 * rec)
        print(f"{name:28s} " + "   ".join(row))
    save_numbers(num)

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    qs = [q for q in SETS.values() if q > 0]
    labels = {"A": "no drift term", "drift": "cosine basis, $M=8$"}
    for k, v in enumerate(VARIANTS):
        r = [rates(results[n], col(results[n], f"{v}_lambda"), col(results[n], f"{v}_f"))
             for n, q in SETS.items() if q > 0]
        label = labels[v]
        for i in range(3):
            axes[i].plot(qs, [100 * x[i] for x in r], "o-", color=COLORS[k], label=label)
            base = rates(results["baseline"], col(results["baseline"], f"{v}_lambda"),
                         col(results["baseline"], f"{v}_f"))
            axes[i].axhline(100 * base[i], color=COLORS[k], ls=":", lw=0.8)
    for ax, lab in zip(axes, (r"constant stars detected [\%]", r"solar-like stars detected [\%]",
                              r"$\nu_{\max}$ recovered [\%]"), strict=True):
        ax.set_xscale("log")
        ax.set_xticks(qs, [f"{q:g}" for q in qs])
        ax.minorticks_off()
        ax.set_xlabel(r"drift rms $\sigma_d$")
        ax.set_ylabel(lab)
        ax.set_ylim(0, 100)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "d01_drift_terms.pdf")
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
