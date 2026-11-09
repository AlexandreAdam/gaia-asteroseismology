"""
Step 10: blend terms for every star, or only for stars Gaia's image diagnostics flag? (M5 Q4)

Re-analyses study 07's blend-dose sets (every star blended, companion flux ratio q = 0.02, 0.05,
0.1, 0.3) and its baseline (no blends), three bands together, relative jitter marginalised
(study 09's V2), per-band offsets marginalised in every model, and three nuisance variants:

  A        no blend columns
  floor    scan-angle harmonics (K = 3 per FoV and band, 36 columns) with a narrow prior, tau = 0.003
  broad    the same columns with a broad prior, tau = 0.03

for both the solar-like template (free amplitude) and the constant star, so that
  Lambda = log p(y | template, best nu_max) - log p(y | constant)  (detection: Lambda > 3).

The options of the M5 design (Q4 context) are then combinations, for an IPD flag that catches
companions with q >= q_det (an unknown: scanned):
  flag-only        A where unflagged, broad where flagged
  every star       floor where unflagged, broad where flagged (prior set by the diagnostics)
  every star, one prior: broad everywhere

Cached results: data/blend_terms.pkl (--rerun). Figure b01; numbers \\blend... in notes/numbers.tex.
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
from gaia_asteroseismology.star_inference.nuisance_models import band_offsets, scan_harmonics
from gaia_asteroseismology.stars.solar_like import solar_like_kernel
from gaia_asteroseismology.validation.monte_carlo import worker_count
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered

CACHE = DATA / "blend_terms.pkl"
SET_DIR = DATA / "misspecification"
SETS = {"baseline": 0.0, "dose_blend_flux_ratio_0.02": 0.02, "dose_blend_flux_ratio_0.05": 0.05,
        "dose_blend_flux_ratio_0.1": 0.1, "dose_blend_flux_ratio_0.3": 0.3}
VARIANTS = {"A": None, "floor": 0.003, "broad": 0.03}
RATIO = (1.0, 1.4, 0.8)
Q_TEMPLATE = 20.0
AMPLITUDES = np.array([0.5, 1.0, 2.0, 4.0])
FINE_AMPLITUDES = 2.0 ** np.arange(-1.5, 2.75, 0.25)
FREQ_STEP = 2
SCREEN_NOISE = NoiseModel(jitter=JitterPrior.half_normal(1.0, (0.0, 1.0)), relative_jitter=True)
FINE_NOISE = NoiseModel(jitter=JitterPrior.half_normal(1.0, np.arange(0.0, 3.01, 0.125)),
                        relative_jitter=True)
THRESHOLD = 3.0
Q_DET = [0.0, 0.02, 0.05, 0.1, 0.3, np.inf]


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
    offsets = band_offsets(band)
    for name, scale in VARIANTS.items():
        cols = offsets if scale is None else offsets + scan_harmonics(band, fov, psi, scale)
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


def option(res, q, q_det, kind):
    """Lambda and f of each star under an option, for a set whose blends have flux ratio q."""
    flagged = q > 0 and q >= q_det
    use = {"flag-only": "broad" if flagged else "A",
           "every star (IPD prior)": "broad" if flagged else "floor",
           "every star (broad)": "broad", "never": "A"}[kind]
    return col(res, f"{use}_lambda"), col(res, f"{use}_f")


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run_all()
        CACHE.write_bytes(pickle.dumps(results))

    print("per variant: false / true detections / recovered [%]")
    num = {}
    keys = {"baseline": "Base", "dose_blend_flux_ratio_0.02": "QA",
            "dose_blend_flux_ratio_0.05": "QB", "dose_blend_flux_ratio_0.1": "QC",
            "dose_blend_flux_ratio_0.3": "QD"}
    vkey = {"A": "None", "floor": "Floor", "broad": "Broad"}
    for name, res in results.items():
        row = []
        for v in VARIANTS:
            fp, det, rec = rates(res, col(res, f"{v}_lambda"), col(res, f"{v}_f"))
            row.append(f"{v}: {100 * fp:3.0f} {100 * det:3.0f} {100 * rec:3.0f}")
            num[f"blendFalse{vkey[v]}{keys[name]}"] = round(100 * fp)
            num[f"blendDet{vkey[v]}{keys[name]}"] = round(100 * det)
            num[f"blendRec{vkey[v]}{keys[name]}"] = round(100 * rec)
        print(f"{name:28s} " + "   ".join(row))

    kinds = ["never", "flag-only", "every star (IPD prior)", "every star (broad)"]
    print("\noptions: mean over the four blend sets of false detections, and baseline recovery")
    summary = {}
    for kind in kinds:
        for q_det in Q_DET:
            fps = [rates(results[n], *option(results[n], q, q_det, kind))[0]
                   for n, q in SETS.items() if q > 0]
            base = rates(results["baseline"], *option(results["baseline"], 0.0, q_det, kind))
            summary[kind, q_det] = (float(np.mean(fps)), base[2], base[1])
        print(f"{kind:24s} " + "  ".join(f"q_det={q:g}: {100 * summary[kind, q][0]:3.0f}% fp"
                                         for q in Q_DET[1:-1]))
    save_numbers(num)

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    qs = [q for q in SETS.values() if q > 0]
    for k, v in enumerate(VARIANTS):
        r = [rates(results[n], col(results[n], f"{v}_lambda"), col(results[n], f"{v}_f"))
             for n, q in SETS.items() if q > 0]
        label = {"A": "no blend columns", "floor": r"columns, $\tau=0.003$",
                 "broad": r"columns, $\tau=0.03$"}[v]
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
        ax.set_xlabel("companion flux ratio $q$")
        ax.set_ylabel(lab)
        ax.set_ylim(0, 100)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "b01_blend_terms.pdf")
    plt.close(fig)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
