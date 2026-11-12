"""
Step 9: does the M5 noise model undo the damage of misdescribed errors and outliers? (M5.2)

Re-analyses the self-challenge sets of study 07 (baseline, error-scale doses, outlier-rate doses;
written by studies/07_misspecification.py under data/misspecification/) with the three bands
together (star_inference/multiband.py) and four noise models of increasing richness:

  V0  Gaussian, reported errors                               (the old assumption)
  V1  + additive jitter j (run 1 only: relative jitter fits multiplicative error doses better)
  V2  + relative jitter eta (a per-star error scale), marginalised (half-normal, scale 1)
  V3  V2 + outlier mixture (eps = 2 %, width max(10 sigma, 0.3)), EM with leave-one-out residuals

  V4  V3 with a much broader outlier component (width max(10 sigma, 3.0)), outlier sets only:
      `python studies/09_noise_model.py --add-v4` adds it to the cache

Run 1 (data/noise_model_run1.pkl) used no refine and a 10-sigma outlier width; see
the lab notebook, Chapter A8, for why both were too coarse. Run 2 centred each band on its weighted mean, which
outliers pull; bands are now centred on their error-weighted median, for every set
(`--rerun-outliers`, then `--rerun-others` for the baseline and error-scale sets: mean and median
differ slightly even without outliers, by about 1 in Lambda).

Every variant uses a free amplitude (marginalised on a log grid) for the solar-like template, and
compares it with a constant star under the same noise model. Two stages (design M5 D4): a screen
over the frequency grid with coarse jitter and amplitude grids, then a refine at the best frequency
with fine grids (jitter in steps of 0.125 sigma, amplitude in steps of 2^(1/4)), which is where the
detection statistic is computed:
  Lambda = log L(template, best frequency) - log L(constant).
Detection: Lambda > 3 (an evidence ratio of e^3 ~ 20). The 95th percentile of the baseline's
constant stars (study 07's convention) is printed too; with marginalised noise the null
distribution of Lambda is narrow and sits near -4, so that convention puts the threshold at
Lambda ~ -1, where the template is not even preferred.
Recovery: nu_max recovered by the best frequency.

Cached results: data/noise_model.pkl (--rerun). Figures n01-n02, tables notes/tables/noise_model_*.tex,
numbers \\noise... in notes/numbers.tex (study_support's four-number report).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle
import sys
import time
from dataclasses import dataclass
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
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.marginal_likelihood import DiagonalSolver
from gaia_asteroseismology.star_inference.noise_models import JitterPrior, StarNoise
from gaia_asteroseismology.star_inference.signal_models import SolarLike, solver_factory
from gaia_asteroseismology.star_inference.star_likelihood import fit_noise
from gaia_asteroseismology.validation.monte_carlo import worker_count

CACHE = DATA / "noise_model.pkl"
SET_DIR = DATA / "misspecification"
SETS = (["baseline"] + [f"dose_error_scale_{v}" for v in ("1.1", "1.25", "1.5", "2")]
        + [f"dose_outlier_rate_{v}" for v in ("0.005", "0.01", "0.02", "0.05")])
VARIANTS = ["V0", "V2", "V3"]
LABELS = {"V0": "Gaussian, reported errors", "V1": "+ additive excess",
          "V2": "+ per-star excess (relative)", "V3": "+ excess + outlier mixture"}
RATIO = (1.0, 1.4, 0.8)
Q_TEMPLATE = 20.0
TEMPLATE = SolarLike()          # the solar-like class's kernel (signal_models), Γ = f/Q
AMPLITUDES = np.array([0.5, 1.0, 2.0, 4.0])          # x median G error (screen)
FINE_AMPLITUDES = 2.0 ** np.arange(-1.5, 2.75, 0.25)  # x median G error (refine)
FINE_JITTER = np.arange(0.0, 3.01, 0.125)             # refine grid (relative to the prior scale)
FREQ_STEP = 2                                         # every 2nd frequency of the grid
JITTER_GRID = (0.0, 0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Noise:
    """A variant: the star's own noise (jitter) and the instrument's (error scale, outliers)."""

    star: StarNoise
    instrument: InstrumentModel


def noise_models(sigma_g):
    relative = StarNoise(jitter=JitterPrior.half_normal(1.0, JITTER_GRID), relative_jitter=True)
    return {"V0": Noise(StarNoise(), InstrumentModel()),
            "V2": Noise(relative, InstrumentModel()),
            "V3": Noise(relative, InstrumentModel(outlier_rate=0.02, outlier_scale=10.0,
                                                  outlier_floor=0.3)),
            "V4": Noise(relative, InstrumentModel(outlier_rate=0.02, outlier_scale=10.0,
                                                  outlier_floor=3.0))}


def refined(noise, sigma_g):
    """The same model with the fine jitter grid of the refine."""
    star = noise.star
    scale = sigma_g if not star.relative_jitter and star.jitter.values.size > 1 else 1.0
    jitter = (star.jitter if star.jitter.values.size == 1
              else JitterPrior.half_normal(scale, FINE_JITTER))
    return Noise(StarNoise(jitter=jitter, relative_jitter=star.relative_jitter), noise.instrument)


def template_loglike(t, band, y, sigma, f, a, noise, gamma=None):
    fit = fit_noise(solver_factory(TEMPLATE, (f, 1.0, f / Q_TEMPLATE), a, t, band, RATIO),
                    y, sigma, band, noise.star, noise.instrument, gamma=gamma)
    return fit


def amplitude_marginal(t, band, y, sigma, f, amps, noise, gamma=None):
    lls = [float(template_loglike(t, band, y, sigma, f, a, noise, gamma).log_likelihood)
           for a in amps]
    return float(logsumexp(lls) - np.log(len(amps)))


def analyse(star, variants=("V0", "V2", "V3")):
    t, band, y, sigma = (star[k] for k in ("t", "band", "y", "sigma"))
    T = t.max() - t.min()
    fr = frequency_grid(T)[::FREQ_STEP]
    fr = fr[fr - 0.08 * fr > 0]
    sigma_g = float(np.median(sigma[band == 0]))
    amps = AMPLITUDES * sigma_g
    out = {"T": T}
    fine_amps = FINE_AMPLITUDES * sigma_g
    for name, noise in noise_models(sigma_g).items():
        if name not in variants:
            continue
        fine = refined(noise, sigma_g)
        const = fit_noise(DiagonalSolver, y, sigma, band, fine.star, fine.instrument)
        gaussian = Noise(noise.star, InstrumentModel(error_scale=noise.instrument.error_scale))
        screen = np.array([amplitude_marginal(t, band, y, sigma, f, amps, gaussian) for f in fr])
        if noise.instrument.outlier_rate:
            # outlier probabilities from an EM at the screen's best frequency, then a second
            # screen with them held fixed, and a final EM at its best frequency
            k = int(np.argmax(screen))
            a_best = amps[int(np.argmax([template_loglike(t, band, y, sigma, fr[k], a, gaussian)
                                         .log_likelihood for a in amps]))]
            gamma = template_loglike(t, band, y, sigma, fr[k], a_best, noise).gamma
            screen = np.array([amplitude_marginal(t, band, y, sigma, f, amps, noise, gamma)
                               for f in fr])
            k = int(np.argmax(screen))
            # refine: one EM at the best coarse point, then γ held fixed over the fine grids
            a_best = amps[int(np.argmax([template_loglike(t, band, y, sigma, fr[k], a, gaussian)
                                         .log_likelihood for a in amps]))]
            gamma = template_loglike(t, band, y, sigma, fr[k], a_best, noise).gamma
            best = amplitude_marginal(t, band, y, sigma, fr[k], fine_amps, fine, gamma)
        else:
            k = int(np.argmax(screen))
            best = amplitude_marginal(t, band, y, sigma, fr[k], fine_amps, fine)
        out[f"{name}_f"] = float(fr[k])
        out[f"{name}_lambda"] = float(best - const.log_likelihood)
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
        for b in (0, 1, 2):            # remove the error-weighted median of each band
            sel = lc_j.band == b      # (a weighted mean is pulled by outliers: see the note)
            if sel.any():
                y[sel] -= reference_flux(y[sel], lc_j.error[sel])
        i = row[src.source_id]
        stars.append(dict(t=lc_j.t, band=lc_j.band.astype(int), y=y, sigma=lc_j.error,
                          cls=str(truth["variability_class"][i]), numax=float(truth["numax"][i]),
                          dnu=float(truth["dnu"][i])))
    return stars


def run_all(names=SETS, results=None):
    results = {} if results is None else results
    for name in names:
        ts = time.time()
        stars = stars_of(name)
        with Pool(worker_count()) as pool:
            res = pool.map(analyse, stars, chunksize=1)
        for st, r in zip(stars, res, strict=True):
            r.update(cls=st["cls"], numax=st["numax"], dnu=st["dnu"])
        results[name] = res
        print(f"{name:26s} {time.time() - ts:5.0f} s", flush=True)
    return results


def analyse_v4(star):
    return analyse(star, variants=("V4",))


def add_v4(results):
    """V4 on the outlier sets, merged into the cached results star by star."""
    for name in [n for n in SETS if "outlier" in n]:
        ts = time.time()
        stars = stars_of(name)
        with Pool(worker_count()) as pool:
            res = pool.map(analyse_v4, stars, chunksize=1)
        for old, new in zip(results[name], res, strict=True):
            old.update({k: v for k, v in new.items() if k.startswith("V4")})
        print(f"V4 {name:26s} {time.time() - ts:5.0f} s", flush=True)
    return results


def col(res, key):
    return np.array([r[key] for r in res])


THRESHOLD = 3.0


def report(res, v):
    """The four numbers of one set for one variant (study_support.oscillation_report)."""
    cls = col(res, "cls")
    return oscillation_report(cls == "solar_like", col(res, f"{v}_lambda") > THRESHOLD,
                              col(res, f"{v}_f"), col(res, "numax"), col(res, "dnu"),
                              col(res, "T"))


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run_all()
        CACHE.write_bytes(pickle.dumps(results))
    if "--rerun-outliers" in sys.argv:          # after the centring fix: outlier sets only
        results = run_all([n for n in SETS if "outlier" in n], results)
        CACHE.write_bytes(pickle.dumps(results))
    if "--rerun-others" in sys.argv:            # the baseline and error-scale sets, same centring
        results = run_all([n for n in SETS if "outlier" not in n], results)
        CACHE.write_bytes(pickle.dumps(results))
    if "--add-v4" in sys.argv:
        results = add_v4(results)
        CACHE.write_bytes(pickle.dumps(results))
    reports = {name: {v: report(res, v) for v in VARIANTS} for name, res in results.items()}
    print(f"claimed to oscillate: Lambda > {THRESHOLD}")
    print(f"{'set':26s} " + "   ".join(f"{v}: alarms missed right bias" for v in VARIANTS))
    for name, row in reports.items():
        print(f"{name:26s} " + "   ".join(
            f"{100 * row[v]['alarm']:5.0f} {100 * row[v]['missed']:6.0f} "
            f"{100 * row[v]['right']:5.0f} {row[v]['bias']:+5.2f}" for v in VARIANTS))

    scale_sets = ["baseline"] + SETS[1:5]
    out_sets = ["baseline"] + SETS[5:]
    short = {"V0": "Gaussian", "V2": "+ excess", "V3": "+ excess + mixture"}
    labels = {"baseline": "none", **{f"dose_error_scale_{v}": f"$s={v}$"
                                     for v in ("1.1", "1.25", "1.5", "2")},
              **{f"dose_outlier_rate_{v}": f"$\\epsilon={100 * float(v):g}\\%$"
                 for v in ("0.005", "0.01", "0.02", "0.05")}}
    for names, stem, head in ((scale_sets, "noise_model_scale", "error scale"),
                              (out_sets, "noise_model_outliers", "outlier rate")):
        report_table(TABLES / f"{stem}.tex",
                     [(labels[n], [reports[n][v] for v in VARIANTS]) for n in names],
                     first_column=head, groups=[short[v] for v in VARIANTS])
    report_figure(FIGURES / "n01_noise_model_scale.pdf", [1.0, 1.1, 1.25, 1.5, 2.0],
                  "error scale $s$ (true errors / reported)",
                  {LABELS[v]: [reports[n][v] for n in scale_sets] for v in VARIANTS})
    report_figure(FIGURES / "n02_noise_model_outliers.pdf", [0.0, 0.005, 0.01, 0.02, 0.05],
                  r"outlier rate $\epsilon$",
                  {LABELS[v]: [reports[n][v] for n in out_sets] for v in VARIANTS})

    num = {}
    keys = {"baseline": "Base", "dose_error_scale_1.1": "ScaleA", "dose_error_scale_1.25": "ScaleB",
            "dose_error_scale_1.5": "ScaleC", "dose_error_scale_2": "ScaleD",
            "dose_outlier_rate_0.005": "OutA", "dose_outlier_rate_0.01": "OutB",
            "dose_outlier_rate_0.02": "OutC", "dose_outlier_rate_0.05": "OutD"}
    vkey = {"V0": "Gauss", "V2": "Rel", "V3": "Mix"}
    for name, row in reports.items():
        for v in VARIANTS:
            r = row[v]
            k = f"{vkey[v]}{keys[name]}"
            num[f"noiseAlarm{k}"] = round(100 * r["alarm"])
            num[f"noiseMissed{k}"] = round(100 * r["missed"])
            num[f"noiseRight{k}"] = round(100 * r["right"])
            num[f"noiseBias{k}"] = bias_macro(r)
    replace_numbers("noise", num)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
