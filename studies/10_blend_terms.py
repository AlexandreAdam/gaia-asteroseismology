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

Cached results: data/blend_terms.pkl (--rerun). Figure b01, tables notes/tables/blend_terms_*.tex,
numbers \\blend... in notes/numbers.tex (study_support's four-number report).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.special import logsumexp
from study_support import (
    DATA,
    FIGURES,
    TABLES,
    bias_macro,
    oscillation_report,
    replace_numbers,
    report_figure,
    report_table,
)

from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
from gaia_asteroseismology.observations.unit_conversions import reference_flux
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.marginal_likelihood import DiagonalSolver
from gaia_asteroseismology.star_inference.noise_models import JitterPrior, StarNoise
from gaia_asteroseismology.star_inference.object_nuisance import band_offsets, scan_harmonics
from gaia_asteroseismology.star_inference.signal_models import SolarLike, solver_factory
from gaia_asteroseismology.star_inference.star_likelihood import fit_noise
from gaia_asteroseismology.validation.monte_carlo import worker_count

CACHE = DATA / "blend_terms.pkl"
SET_DIR = DATA / "misspecification"
SETS = {"baseline": 0.0, "dose_blend_flux_ratio_0.02": 0.02, "dose_blend_flux_ratio_0.05": 0.05,
        "dose_blend_flux_ratio_0.1": 0.1, "dose_blend_flux_ratio_0.3": 0.3}
VARIANTS = {"A": None, "floor": 0.003, "broad": 0.03}
RATIO = (1.0, 1.4, 0.8)
Q_TEMPLATE = 20.0
TEMPLATE = SolarLike()          # the solar-like class's kernel (signal_models), Γ = f/Q
AMPLITUDES = np.array([0.5, 1.0, 2.0, 4.0])
FINE_AMPLITUDES = 2.0 ** np.arange(-1.5, 2.75, 0.25)
FREQ_STEP = 2
SCREEN_NOISE = StarNoise(jitter=JitterPrior.half_normal(1.0, (0.0, 1.0)), relative_jitter=True)
FINE_NOISE = StarNoise(jitter=JitterPrior.half_normal(1.0, np.arange(0.0, 3.01, 0.125)),
                        relative_jitter=True)
THRESHOLD = 3.0
Q_DET = [0.0, 0.02, 0.05, 0.1, 0.3, np.inf]


def template(t, band, y, sigma, f, amps, noise, cols):
    lls = []
    for a in amps:
        fit = fit_noise(solver_factory(TEMPLATE, (f, 1.0, f / Q_TEMPLATE), a, t, band, RATIO),
                        y, sigma, band, noise, X=cols.X, prior_var=cols.prior_var)
        lls.append(float(fit.log_likelihood))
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


def report(res, lam, f):
    """The four numbers of one set (study_support.oscillation_report)."""
    return oscillation_report(col(res, "cls") == "solar_like", lam > THRESHOLD, f,
                              col(res, "numax"), col(res, "dnu"), col(res, "T"))


def pooled(parts):
    """One report over several sets: (res, lam, f) triples concatenated."""
    res = [r for p in parts for r in p[0]]
    return report(res, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))


def option(res, q, q_det, kind):
    """Lambda and f of each star under an option, for a set whose blends have flux ratio q."""
    flagged = q > 0 and q >= q_det
    use = {"flag-only": "broad" if flagged else "A",
           "every star, IPD prior": "broad" if flagged else "floor",
           "every star, broad prior": "broad", "never": "A"}[kind]
    return col(res, f"{use}_lambda"), col(res, f"{use}_f")


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run_all()
        CACHE.write_bytes(pickle.dumps(results))

    labels = {"A": "no blend columns", "floor": r"columns, narrow prior ($\tau=0.003$)",
              "broad": r"columns, broad prior ($\tau=0.03$)"}
    names = {"baseline": "none", **{f"dose_blend_flux_ratio_{q}": f"$q={q}$"
                                    for q in ("0.02", "0.05", "0.1", "0.3")}}
    reports = {n: {v: report(res, col(res, f"{v}_lambda"), col(res, f"{v}_f")) for v in VARIANTS}
               for n, res in results.items()}
    print(f"claimed to oscillate: Lambda > {THRESHOLD}")
    for n, row in reports.items():
        print(f"{n:28s} " + "   ".join(
            f"{v}: {100 * r['alarm']:3.0f} {100 * r['missed']:3.0f} {100 * r['right']:3.0f} "
            f"{r['bias']:+.2f}" for v, r in row.items()))
    report_table(TABLES / "blend_terms_variants.tex",
                 [(names[n], [reports[n][v] for v in VARIANTS]) for n in SETS],
                 first_column="companion", groups=["none", "narrow", "broad"])

    # the options of the M5 design (Q4): the blend sets pooled, for each assumed q_det
    blend_sets = [n for n, q in SETS.items() if q > 0]
    rows = []
    for kind, q_dets in (("never", [np.inf]), ("every star, broad prior", [0.0]),
                         ("flag-only", Q_DET[1:-1]), ("every star, IPD prior", Q_DET[1:-1])):
        for q_det in q_dets:
            parts = [(results[n], *option(results[n], SETS[n], q_det, kind)) for n in blend_sets]
            label = kind if len(q_dets) == 1 else f"{kind}, $q_{{\\rm det}}={q_det:g}$"
            rows.append((label, pooled(parts)))
    report_table(TABLES / "blend_terms_options.tex", rows, first_column="option (blend sets pooled)")
    for label, r in rows:
        print(f"{label:40s} alarms {100 * r['alarm']:3.0f}%  missed {100 * r['missed']:3.0f}%  "
              f"right {100 * r['right']:3.0f}%  bias {r['bias']:+.2f}")

    qs = [SETS[n] for n in blend_sets]
    report_figure(FIGURES / "b01_blend_terms.pdf", qs, "companion flux ratio $q$",
                  {labels[v]: [reports[n][v] for n in blend_sets] for v in VARIANTS},
                  baseline={labels[v]: reports["baseline"][v] for v in VARIANTS},
                  xticklabels=[f"{q:g}" for q in qs], log_x=True)
    num = {}
    keys = {"baseline": "Base", "dose_blend_flux_ratio_0.02": "QA",
            "dose_blend_flux_ratio_0.05": "QB", "dose_blend_flux_ratio_0.1": "QC",
            "dose_blend_flux_ratio_0.3": "QD"}
    vkey = {"A": "None", "floor": "Floor", "broad": "Broad"}
    for n, row in reports.items():
        for v, r in row.items():
            k = f"{vkey[v]}{keys[n]}"
            num[f"blendAlarm{k}"] = round(100 * r["alarm"])
            num[f"blendMissed{k}"] = round(100 * r["missed"])
            num[f"blendRight{k}"] = round(100 * r["right"])
            num[f"blendBias{k}"] = bias_macro(r)
    replace_numbers("blend", num)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
