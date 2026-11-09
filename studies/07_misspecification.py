"""
Step 7: misspecification. What breaks today's inference when the data are richer than its model?

Design M4, D1: draw self-challenge sets (validation/self_challenge.py) that each switch on one
component the inference does not model, read them through the M3 path (validate, clean, read,
relative flux), and run the current single-star methods unchanged on the G band:

  LS    sinusoid least squares                     (star_inference/sinusoid_likelihood.py)
  LSX   the same with FoV offsets and cos/sin 2psi profiled out (nuisance_regressors.py)
  GPS   GP with the solar-like template, Q in {5, 20, 80}     (gaussian_process_likelihood.py)
  SHO   GP with one SHO mode, on a log grid of Q from 1 to 1e4: the Q diagnostic (design M4, D6)

Detection: the best log-likelihood gain over white noise exceeds the 95th percentile of the
constant stars of the baseline set (5 % false positives there by construction).
Recovery: nu_max recovered (validation/recovery_metrics.py) by the maximum of the grid, no prior.

Sets (300 stars each; baseline mix 80 % solar-like, 20 % constant):
  baseline      only what the inference models (Gaussian noise, exact errors)
  fov           + FoV offsets (S1), rms 1e-3
  blends        + every star blended: scan-angle signal (S2)
  drift         + shared calibration drift and steps (S3)
  noise         + errors underestimated by 1.5 and Student-t (nu = 3) noise (S4)
  outliers      + 2 % row outliers (spike, scaled, foreign)
  bad_epochs    + 10 bad epochs shared by all stars
  classes       the realistic class mix (long-period, SHO, sinusoid, constant) and nothing else
  all           realistic mix, every component at its default rate

Figures: q01 recovery and false detections by set, q02 where false peaks fall (blends, drift),
         q03 best-fit Q of one SHO mode by kind of signal.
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
from study_support import COLORS, DATA, FIGURES, apply_style, save_numbers

from gaia_asteroseismology.conventions import per_day_to_microhertz
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
from gaia_asteroseismology.population_inference.population_model import (
    REALISTIC_CLASS_WEIGHTS,
    default_population,
)
from gaia_asteroseismology.simulation.gaia_dr4 import GaiaDR4Sampler
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.gaussian_process_likelihood import gp_loglike_grid
from gaia_asteroseismology.star_inference.nuisance_regressors import nuisance_matrix
from gaia_asteroseismology.star_inference.sinusoid_likelihood import sinusoid_loglike_grid
from gaia_asteroseismology.validation.monte_carlo import worker_count
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, make_self_challenge

N_STAR = int(os.getenv("GAIA_SEISMO_MISSPEC_N", 300))
Q_DIAG = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 1e4])
CACHE = DATA / "misspecification.pkl"
SET_DIR = DATA / "misspecification"
METHODS = ["ls", "lsx", "gps", "sho"]
LABELS = {"ls": "LS", "lsx": "LS + regressors", "gps": "GP template", "sho": "GP one SHO"}

BASE_MIX = {"solar_like": 0.8, "constant": 0.2}
OFF = dict(blend_fraction=0.0, fov_offset_rms=0.0, drift_rms=0.0, drift_step_rms=0.0,
           outlier_rate=0.0, n_bad_epochs=0, n_unusable=0)


def population(mix):
    return default_population(class_weights=dict(mix))


SETS = {
    "baseline": dict(OFF, population=population(BASE_MIX)),
    "fov": dict(OFF, population=population(BASE_MIX), fov_offset_rms=1e-3),
    "blends": dict(OFF, population=population(BASE_MIX), blend_fraction=1.0),
    "drift": dict(OFF, population=population(BASE_MIX), drift_rms=2e-3, drift_step_rms=1e-3),
    "noise": dict(OFF, population=population(BASE_MIX), error_scale=1.5, noise_dof=3.0),
    "outliers": dict(OFF, population=population(BASE_MIX), outlier_rate=0.02),
    "bad_epochs": dict(OFF, population=population(BASE_MIX), n_bad_epochs=10),
    "classes": dict(OFF, population=population(REALISTIC_CLASS_WEIGHTS)),
    "all": dict(population=population(REALISTIC_CLASS_WEIGHTS)),
}


# ---------------------------------------------------------------- per star (worker)
def analyse(star):
    """Grids of the four methods for one star's G band; returns a small summary."""
    t, y, s, fov, psi = (star[k] for k in ("t", "y", "sigma", "fov", "psi"))
    T = t.max() - t.min()
    fr = frequency_grid(T)
    out = {"T": T, "n": t.size}
    grids = {"ls": sinusoid_loglike_grid(t, y, s, fr),
             "lsx": sinusoid_loglike_grid(t, y, s, fr, X=nuisance_matrix(fov, psi)),
             "gps": gp_loglike_grid(t, y, s, fr, model="seismic")}
    sho = np.stack([gp_loglike_grid(t, y, s, fr, Qs=(q,), model="sho") for q in Q_DIAG])
    grids["sho"] = sho.max(0)
    for m, g in grids.items():
        k = int(np.argmax(g))
        out[f"{m}_f"], out[f"{m}_gain"] = float(fr[k]), float(g[k])
    qi, fi = np.unravel_index(int(np.argmax(sho)), sho.shape)
    out["sho_Q"] = float(Q_DIAG[qi])
    return out


def stars_of(lc_path):
    """G-band relative-flux arrays of every star, read through the M3 path."""
    lcs = read_lightcurves(lc_path, unit="relative_flux").lightcurves
    out = []
    for j in range(len(lcs)):
        lc = lcs[j]
        g = lc.band == 0
        out.append(dict(source_id=lc.source_id, t=lc.t[g], y=lc.value[g], sigma=lc.error[g],
                        fov=lc.epochs.fov[g], psi=lc.epochs.psi[g]))
    return out


def run_set(name, kw, seed):
    lc, truth_path = make_self_challenge(SET_DIR / name, ChallengeConfig(n_stars=N_STAR, **kw),
                                         seed=seed)
    stars = stars_of(lc)
    with Pool(worker_count()) as pool:
        res = pool.map(analyse, stars, chunksize=2)
    truth = read_truth(truth_path)["truth"]
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    keep = ("variability_class", "numax", "dnu", "Q", "blended", "amplitude", "frequency")
    for st, r in zip(stars, res, strict=True):
        i = row[st["source_id"]]
        for k in keep:
            v = truth[k][i]
            r[k] = v.item() if hasattr(v, "item") else v
        r["source_id"] = st["source_id"]
    return res


# ---------------------------------------------------------------- summaries
def column(res, key):
    return np.array([r[key] for r in res])


def detected(res, method, thresholds):
    return column(res, f"{method}_gain") > thresholds[method]


def recovered(res, method):
    numax = column(res, "numax")          # d^-1 (truth file converted on reading)
    ok = np.isfinite(numax)
    out = np.zeros(len(res), bool)
    out[ok] = numax_recovered(column(res, f"{method}_f")[ok], numax[ok], column(res, "dnu")[ok],
                              column(res, "T")[ok])
    return out


def scan_law_frequencies():
    f_prec = GaiaDR4Sampler().precession_frequency
    n = np.arange(-2, 3)
    return np.concatenate([f_prec + n / 365.25, 2 * f_prec + n / 365.25])


def near_scan_law(f, T, combos):
    return np.min(np.abs(np.asarray(f)[:, None] - combos[None, :]), axis=1) < 1.0 / np.asarray(T)


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = {}
        for i, (name, kw) in enumerate(SETS.items()):
            ts = time.time()
            results[name] = run_set(name, kw, seed=100 + i)
            print(f"{name:11s} {len(results[name])} stars, {time.time() - ts:.0f} s", flush=True)
        CACHE.write_bytes(pickle.dumps(results))

    base = results["baseline"]
    const = column(base, "variability_class") == "constant"
    thresholds = {m: float(np.percentile(column(base, f"{m}_gain")[const], 95)) for m in METHODS}
    combos = scan_law_frequencies()

    table, num = {}, {}
    for name, res in results.items():
        cls = column(res, "variability_class")
        solar = cls == "solar_like"
        row = {}
        for m in METHODS:
            row[f"rec_{m}"] = recovered(res, m)[solar].mean() if solar.any() else np.nan
            row[f"det_{m}"] = {c: detected(res, m, thresholds)[cls == c].mean()
                               for c in np.unique(cls)}
        table[name] = row
    for name, row in table.items():
        key = "".join(w.capitalize() for w in name.split("_"))
        for m in METHODS:
            num[f"misRec{m.capitalize()}{key}"] = round(100 * row[f"rec_{m}"])
            if "constant" in row[f"det_{m}"]:
                num[f"misFalse{m.capitalize()}{key}"] = round(100 * row[f"det_{m}"]["constant"])

    # where false detections fall (constant stars of the blends and drift sets)
    peaks = {}
    for name in ("baseline", "blends", "drift"):
        res = results[name]
        cls = column(res, "variability_class")
        fd = detected(res, "gps", thresholds) & (cls == "constant")
        if name == "blends":                    # every star is blended there: use all non-solar
            fd = detected(res, "gps", thresholds) & (cls != "solar_like")
        f = column(res, "gps_f")[fd]
        peaks[name] = (f, near_scan_law(f, column(res, "T")[fd], combos).mean() if fd.any() else np.nan)
        num[f"misScanLawFrac{name.capitalize()}"] = round(100 * peaks[name][1]) if fd.any() else 0

    # Q diagnostic: best-fit Q of one SHO mode
    groups = {}
    allres = [(name, r) for name, res in results.items() for r in res]
    in_set = np.array([name for name, _ in allres])
    det_sho = np.array([r["sho_gain"] > thresholds["sho"] for _, r in allres])
    cls = np.array([r["variability_class"] for _, r in allres])
    blended = np.array([bool(r["blended"]) for _, r in allres])
    q = np.array([r["sho_Q"] for _, r in allres])
    groups["solar-like (detected)"] = q[det_sho & (cls == "solar_like") & ~blended]
    groups["constant + blend"] = q[det_sho & (cls == "constant") & blended]
    groups["constant + drift"] = q[det_sho & (cls == "constant") & (in_set == "drift")]
    groups["sinusoid (Q = inf)"] = q[det_sho & (cls == "sinusoid")]
    groups["long period"] = q[det_sho & (cls == "long_period")]
    for g, v in groups.items():
        key = "".join(w.capitalize() for w in g.replace("(", "").replace(")", "").replace("=", "")
                      .replace("+", "").replace("-", " ").split())
        num[f"misQMedian{key}"] = int(np.median(v)) if v.size else 0
        num[f"misQN{key}"] = int(v.size)
        num[f"misQLow{key}"] = round(100 * np.mean(v <= 3)) if v.size else 0
        num[f"misQHigh{key}"] = round(100 * np.mean(v >= 300)) if v.size else 0
    num["misNStar"] = N_STAR
    for m in METHODS:
        num[f"misThreshold{m.capitalize()}"] = round(thresholds[m], 1)

    print_table(table, thresholds, peaks, groups)
    figures(table, peaks, groups, combos)
    save_numbers(num)
    print(f"done in {time.time() - t0:.0f} s")


def print_table(table, thresholds, peaks, groups):
    print("thresholds (log L gain):", {m: round(v, 1) for m, v in thresholds.items()})
    print(f"{'set':11s} " + " ".join(f"rec_{m:4s}" for m in METHODS) + "   false+ (constant) "
          + " ".join(f"{m:4s}" for m in METHODS))
    for name, row in table.items():
        rec = " ".join(f"{100 * row[f'rec_{m}']:8.0f}" for m in METHODS)
        fp = " ".join(f"{100 * row[f'det_{m}'].get('constant', np.nan):4.0f}" for m in METHODS)
        print(f"{name:11s} {rec}   {'':18s}{fp}")
    for name in ("classes", "all"):
        print(name, "GP-template detections by class:",
              {c: round(100 * v) for c, v in table[name]["det_gps"].items()})
    for name, (f, frac) in peaks.items():
        print(f"false peaks {name}: {f.size}, near precession ± n/yr: {frac:.2f}")
    for g, v in groups.items():
        print(f"Q best ({g}): n = {v.size}, median {np.median(v) if v.size else np.nan}")


def figures(table, peaks, groups, combos):
    apply_style()
    names = list(table)
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, m in enumerate(METHODS):
        ax[0].bar(x + (i - 1.5) * 0.2, [100 * table[n][f"rec_{m}"] for n in names], 0.2,
                  color=COLORS[i], label=LABELS[m])
        ax[1].bar(x + (i - 1.5) * 0.2,
                  [100 * table[n][f"det_{m}"].get("constant", np.nan) for n in names], 0.2,
                  color=COLORS[i], label=LABELS[m])
    for a, lab in zip(ax, (r"$\nu_{\max}$ recovered [\%]", r"constant stars detected [\%]"), strict=True):
        a.set_xticks(x, names, rotation=40, ha="right")
        a.set_ylabel(lab)
    ax[1].axhline(5, color="k", ls=":", lw=0.8)
    ax[0].legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q01_misspecification_matrix.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 0.06, 61)
    for i, (name, (f, frac)) in enumerate(peaks.items()):
        if f.size:
            ax.hist(f, bins, histtype="step", color=COLORS[i], lw=1.4,
                    label=rf"{name} ({f.size}, {100 * frac:.0f}\% at scan-law freqs)")
    for c in combos[(combos > 0) & (combos < 0.06)]:
        ax.axvline(c, color="k", ls=":", lw=0.7)
    ax.set_xlabel(r"frequency of the false GP-template peak [d$^{-1}$]")
    ax.set_ylabel("stars")
    ax.legend(fontsize=9)
    sec = ax.secondary_xaxis("top", functions=(per_day_to_microhertz,
                                               lambda u: u * 0.0864))
    sec.set_xlabel(r"[$\mu$Hz]")
    fig.tight_layout()
    fig.savefig(FIGURES / "q02_false_peak_frequencies.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = [g for g, v in groups.items() if v.size]
    for i, g in enumerate(labels):
        v = groups[g]
        frac = np.array([np.mean(v == q) for q in Q_DIAG])
        ax.plot(Q_DIAG * (1 + 0.04 * (i - 2)), frac, "o-", color=COLORS[i], label=f"{g} ({v.size})")
    ax.set_xscale("log")
    ax.set_xlabel("best-fit $Q$ of one SHO mode")
    ax.set_ylabel("fraction of detections")
    ax.axvspan(5, 100, color="0.9", zorder=0)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q03_q_diagnostic.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
