"""
Step 7: misspecification. What breaks today's inference when the data are richer than its model?

Write-up: notes/misspecification.tex. Design M4, D1 ("M4 measures, M5 models").

Self-challenge sets (validation/self_challenge.py) switch on, one at a time, a component of the
generative model that the inference does not model: instrumental systematics S1-S4, row outliers,
shared bad epochs, other variability classes. Each set is written to an exchange file, read back
through the M3 path (validate, clean, relative flux), and analysed on the G band by the current
methods, unchanged:

  LS    sinusoid least squares                      (star_inference/sinusoid_likelihood.py)
  LSX   the same, FoV offsets and cos/sin 2psi profiled (nuisance_regressors.py)
  GPS   GP with the solar-like template, Q in {5, 20, 80}      (gaussian_process_likelihood.py)
  SHO   GP with one SHO mode, Q on a log grid 1 ... 1e4: the Q diagnostic (design M4, D6)

Detection: best log-likelihood gain over white noise above the 95th percentile of the constant
stars of the baseline set. Recovery: nu_max recovered (recovery_metrics) by the grid maximum,
without a prior, and with log-normal priors of width 0.3 and 0.1 dex centred on the truth offset
by z * width, z ~ N(0, 1) (a Gaia-luminosity prior; study 04's convention).

Two experiments:
  sets    one component on at its nominal strength (noise split into scale and tails)
  doses   five components at four strengths each (dose-response)

Figures q01-q09 (see figures()). Cached results: data/misspecification.pkl (--rerun to redo).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import pickle
import sys
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from astropy.timeseries import LombScargle
from study_support import COLORS, DATA, FIGURES, NUMBERS_JSON, apply_style, save_numbers

from gaia_asteroseismology.conventions import microhertz_to_per_day, per_day_to_microhertz
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.population_inference.population_model import (
    REALISTIC_CLASS_WEIGHTS,
    default_population,
)
from gaia_asteroseismology.simulation.gaia_dr4 import GaiaDR4Sampler
from gaia_asteroseismology.simulation.outliers import RowOutliers
from gaia_asteroseismology.simulation.star_data import draw_star_data
from gaia_asteroseismology.simulation.systematics import (
    ErrorModel,
    FieldOfViewOffset,
    ScanAngleSignal,
    SharedDrift,
    calibration_step_epochs,
)
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.gaussian_process_likelihood import gp_loglike_grid
from gaia_asteroseismology.star_inference.nuisance_regressors import nuisance_matrix
from gaia_asteroseismology.star_inference.priors import lognormal_prior
from gaia_asteroseismology.star_inference.sinusoid_likelihood import sinusoid_loglike_grid
from gaia_asteroseismology.validation.monte_carlo import worker_count
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, make_self_challenge

N_STAR = int(os.getenv("GAIA_SEISMO_MISSPEC_N", 300))
Q_DIAG = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 1e4])
PRIOR_WIDTHS = (0.3, 0.1)
CACHE = DATA / "misspecification.pkl"
SET_DIR = DATA / "misspecification"
METHODS = ["ls", "lsx", "gps", "sho"]
LABELS = {"ls": "LS", "lsx": "LS + regressors", "gps": "GP template", "sho": "GP one SHO"}
MACRO = {"ls": "Ls", "lsx": "Lsx", "gps": "Gps", "sho": "Sho"}

BASE_MIX = {"solar_like": 0.8, "constant": 0.2}
OFF = dict(blend_fraction=0.0, fov_offset_rms=0.0, drift_rms=0.0, drift_step_rms=0.0,
           outlier_rate=0.0, n_bad_epochs=0, n_unusable=0)


def population(mix):
    return default_population(class_weights=dict(mix))


def matched_tails(dof):
    """Student-t noise rescaled to the variance of the reported errors: only the shape changes."""
    return dict(noise_dof=dof, error_scale=float(np.sqrt((dof - 2) / dof)))


BASE = dict(OFF, population=population(BASE_MIX))
SETS = {
    "baseline": BASE,
    "fov": dict(BASE, fov_offset_rms=1e-3),
    "blends": dict(BASE, blend_fraction=1.0),
    "drift": dict(BASE, drift_rms=2e-3, drift_step_rms=1e-3),
    "error_scale": dict(BASE, error_scale=1.5),
    "tails": dict(BASE, **matched_tails(3.0)),
    "noise": dict(BASE, error_scale=1.5, noise_dof=3.0),
    "outliers": dict(BASE, outlier_rate=0.02),
    "bad_epochs": dict(BASE, n_bad_epochs=10),
    "classes": dict(OFF, population=population(REALISTIC_CLASS_WEIGHTS)),
    "all": dict(population=population(REALISTIC_CLASS_WEIGHTS)),
}
DOSES = {
    "error_scale": ([1.1, 1.25, 1.5, 2.0], lambda v: dict(error_scale=v), r"error scale $s$"),
    "tails": ([30.0, 10.0, 5.0, 3.0], matched_tails, r"Student-$t$ $\nu$ (variance matched)"),
    "outlier_rate": ([0.005, 0.01, 0.02, 0.05], lambda v: dict(outlier_rate=v),
                     r"outlier rate $\epsilon$"),
    "drift_rms": ([2.5e-4, 5e-4, 1e-3, 2e-3], lambda v: dict(drift_rms=v, drift_step_rms=v / 2),
                  r"drift rms $\sigma_d$"),
    "blend_flux_ratio": ([0.02, 0.05, 0.1, 0.3],
                         lambda v: dict(blend_fraction=1.0, blend_flux_ratio=(v, v)),
                         r"companion flux ratio $q$"),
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
    qi, _ = np.unravel_index(int(np.argmax(sho)), sho.shape)
    out["sho_Q"] = float(Q_DIAG[qi])
    if np.isfinite(star["numax"]):
        for w in PRIOR_WIDTHS:
            lp = lognormal_prior(fr, star["numax"] * 10 ** (star["z"] * w), w)
            for m in ("ls", "gps"):
                out[f"{m}_f_prior{w}"] = float(fr[int(np.argmax(grids[m] + lp))])
    return out


def stars_of(lc_path, truth):
    """G-band relative-flux arrays of every star, read through the M3 path, with its truth."""
    lcf = read_lightcurves(lc_path, unit="relative_flux")
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    out = []
    for j, src in enumerate(lcf.sources):
        lc = lcf.lightcurves[j]
        g = lc.band == 0
        i = row[src.source_id]
        out.append(dict(source_id=src.source_id, t=lc.t[g], y=lc.value[g], sigma=lc.error[g],
                        fov=lc.epochs.fov[g], psi=lc.epochs.psi[g],
                        numax=float(truth["numax"][i]),
                        z=float(np.random.default_rng(src.source_id).standard_normal()),
                        beta=float(np.degrees(np.arcsin(src.u[2]))), G=src.G))
    return out


def run_set(name, kw, seed):
    lc, truth_path = make_self_challenge(SET_DIR / name, ChallengeConfig(n_stars=N_STAR, **kw),
                                         seed=seed)
    truth = read_truth(truth_path)["truth"]
    stars = stars_of(lc, truth)
    with Pool(worker_count()) as pool:
        res = pool.map(analyse, stars, chunksize=2)
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    keep = ("variability_class", "numax", "dnu", "Q", "blended", "amplitude")
    for st, r in zip(stars, res, strict=True):
        i = row[st["source_id"]]
        for k in keep:
            v = truth[k][i]
            r[k] = v.item() if hasattr(v, "item") else v
        r.update(source_id=st["source_id"], beta=st["beta"], G=st["G"])
    return res


def run_all():
    results = {"sets": {}, "doses": {}}
    seed = 100
    for name, kw in SETS.items():
        ts = time.time()
        results["sets"][name] = run_set(name, kw, seed)
        seed += 1
        print(f"set  {name:16s} {time.time() - ts:4.0f} s", flush=True)
    for family, (values, make, _) in DOSES.items():
        for v in values:
            ts = time.time()
            key = f"{family}={v:g}"
            results["doses"][key] = run_set(f"dose_{family}_{v:g}", dict(BASE, **make(v)), seed)
            seed += 1
            print(f"dose {key:24s} {time.time() - ts:4.0f} s", flush=True)
    return results


# ---------------------------------------------------------------- summaries
def column(res, key, default=np.nan):
    return np.array([r.get(key, default) for r in res])


def detected(res, method, thresholds):
    return column(res, f"{method}_gain") > thresholds[method]


def recovered(res, method, prior=None):
    key = f"{method}_f" if prior is None else f"{method}_f_prior{prior}"
    numax = column(res, "numax")          # d^-1 (truth file converted on reading)
    ok = np.isfinite(numax)
    out = np.zeros(len(res), bool)
    out[ok] = numax_recovered(column(res, key)[ok], numax[ok], column(res, "dnu")[ok],
                              column(res, "T")[ok])
    return out


def rate(mask, sel):
    """Fraction, its binomial standard error, and the number of stars."""
    n = int(np.sum(sel))
    if n == 0:
        return np.nan, np.nan, 0
    p = float(np.mean(mask[sel]))
    return p, float(np.sqrt(max(p * (1 - p), 1.0 / n) / n)), n


def summarise(res, thresholds):
    cls = column(res, "variability_class")
    solar, const = cls == "solar_like", cls == "constant"
    row = {"n_solar": int(solar.sum()), "n_constant": int(const.sum())}
    for m in METHODS:
        row[f"rec_{m}"] = rate(recovered(res, m), solar)
        row[f"fp_{m}"] = rate(detected(res, m, thresholds), const)
        row[f"det_{m}"] = {str(c): rate(detected(res, m, thresholds), cls == c)
                           for c in np.unique(cls)}
    for m in ("ls", "gps"):
        for w in PRIOR_WIDTHS:
            row[f"rec_{m}_prior{w}"] = rate(recovered(res, m, w), solar)
    return row


def scan_law_frequencies():
    f_prec = GaiaDR4Sampler().precession_frequency
    n = np.arange(-2, 3)
    return f_prec, np.concatenate([f_prec + n / 365.25, 2 * f_prec + n / 365.25])


def near_scan_law(f, T, combos):
    return np.min(np.abs(np.asarray(f)[:, None] - combos[None, :]), axis=1) < 1.0 / np.asarray(T)


def pct(p):
    """A rate as a whole percentage, or '--' when there were no stars."""
    return "--" if not np.isfinite(p) else round(100 * p)


PRIOR_NAMES = {0.3: "Wide", 0.1: "Narrow"}
LEVELS = "ABCD"


def macro_key(name):
    """A LaTeX-safe macro suffix: letters only."""
    words = "".join(c if c.isalpha() else " " for c in name).split()
    return "".join(w.capitalize() for w in words)


def main():
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        results = run_all()
        CACHE.write_bytes(pickle.dumps(results))
    sets, doses = results["sets"], results["doses"]

    base = sets["baseline"]
    const = column(base, "variability_class") == "constant"
    thresholds = {m: float(np.percentile(column(base, f"{m}_gain")[const], 95)) for m in METHODS}
    f_prec, combos = scan_law_frequencies()
    table = {name: summarise(res, thresholds) for name, res in sets.items()}
    dose_table = {k: summarise(res, thresholds) for k, res in doses.items()}

    num = {"misNStar": N_STAR, "misNSets": len(sets), "misNDoses": len(doses)}
    for m in METHODS:
        num[f"misThreshold{MACRO[m]}"] = round(thresholds[m], 1)
    for name, row in table.items():
        key = macro_key(name)
        for m in METHODS:
            num[f"misRec{MACRO[m]}{key}"] = pct(row[f"rec_{m}"][0])
            num[f"misFalse{MACRO[m]}{key}"] = pct(row[f"fp_{m}"][0])
        for m in ("ls", "gps"):
            for w in PRIOR_WIDTHS:
                num[f"misRec{MACRO[m]}Prior{PRIOR_NAMES[w]}{key}"] = \
                    pct(row[f"rec_{m}_prior{w}"][0])
        num[f"misNSolar{key}"] = row["n_solar"]
        num[f"misNConstant{key}"] = row["n_constant"]
    for family, (values, _, _) in DOSES.items():
        for level, v in zip(LEVELS, values, strict=True):
            row = dose_table[f"{family}={v:g}"]
            key = macro_key(family) + level
            for m in ("ls", "gps"):
                num[f"misDoseRec{MACRO[m]}{key}"] = pct(row[f"rec_{m}"][0])
                num[f"misDoseFalse{MACRO[m]}{key}"] = pct(row[f"fp_{m}"][0])
    for c, (p, _, n) in table["classes"]["det_gps"].items():
        num[f"misDetGpsClass{macro_key(c)}"] = pct(p)
        num[f"misNClass{macro_key(c)}"] = n

    peaks = false_peaks(sets, thresholds, combos)
    for name, (f, frac, _) in peaks.items():
        num[f"misScanLawFrac{macro_key(name)}"] = round(100 * frac) if f.size else 0
        num[f"misNFalsePeaks{macro_key(name)}"] = int(f.size)
    num["misPrecessionPeriod"] = round(1 / f_prec, 1)
    groups = q_groups(sets, thresholds)
    for g, v in groups.items():
        key = macro_key(g)
        num[f"misQN{key}"] = int(v.size)
        num[f"misQMedian{key}"] = int(np.median(v)) if v.size else 0
        num[f"misQLow{key}"] = round(100 * np.mean(v <= 3)) if v.size else 0
        num[f"misQHigh{key}"] = round(100 * np.mean(v >= 300)) if v.size else 0
        num[f"misQPhys{key}"] = round(100 * np.mean((v >= 5) & (v <= 100))) if v.size else 0
    numax_all = np.concatenate([column(r, "numax") for r in sets.values()])
    numax_all = per_day_to_microhertz(numax_all[np.isfinite(numax_all)])
    num["misNumaxLo"], num["misNumaxHi"] = (round(float(v), 2) for v in
                                            np.percentile(numax_all, [5, 95]))
    num["misMedianEpochs"] = int(np.median(column(base, "n")))
    num["misMedianBaseline"] = int(np.median(column(base, "T")))

    print_table(table, dose_table, thresholds, peaks, groups)
    num["misExampleNumax"] = round(float(figures(sets, table, dose_table, thresholds, peaks,
                                                 groups, f_prec, combos)), 2)
    replace_numbers(num)
    print(f"done in {time.time() - t0:.0f} s")


def replace_numbers(num):
    """This study owns the 'mis' macros: drop stale ones, then save."""
    if NUMBERS_JSON.exists():
        cur = json.loads(NUMBERS_JSON.read_text())
        NUMBERS_JSON.write_text(json.dumps({k: v for k, v in cur.items()
                                            if not k.startswith("mis")}, indent=1))
    save_numbers(num)


def false_peaks(sets, thresholds, combos):
    out = {}
    for name in ("baseline", "fov", "blends", "drift", "outliers", "error_scale"):
        res = sets[name]
        cls = column(res, "variability_class")
        fd = detected(res, "gps", thresholds) & (cls == "constant")
        f, T = column(res, "gps_f")[fd], column(res, "T")[fd]
        out[name] = (f, near_scan_law(f, T, combos).mean() if f.size else np.nan, T)
    return out


def q_groups(sets, thresholds):
    rows = [(name, r) for name, res in sets.items() for r in res]
    in_set = np.array([n for n, _ in rows])
    det = np.array([r["sho_gain"] > thresholds["sho"] for _, r in rows])
    cls = np.array([r["variability_class"] for _, r in rows])
    blended = np.array([bool(r["blended"]) for _, r in rows])
    q = np.array([r["sho_Q"] for _, r in rows])
    const = det & (cls == "constant")
    return {
        "solar-like": q[det & (cls == "solar_like") & ~blended],
        "constant, blend": q[const & blended],
        "constant, drift": q[const & (in_set == "drift")],
        "constant, noise": q[const & np.isin(in_set, ["error_scale", "tails", "noise"])],
        "constant, outliers": q[const & (in_set == "outliers")],
        "sinusoid": q[det & (cls == "sinusoid")],
        "one SHO": q[det & (cls == "sho")],
        "long period": q[det & (cls == "long_period")],
    }


def print_table(table, dose_table, thresholds, peaks, groups):
    print("thresholds (log L gain):", {m: round(v, 1) for m, v in thresholds.items()})
    head = " ".join(f"{m:>5s}" for m in METHODS)
    print(f"{'set':22s} rec: {head}   false+: {head}   prior0.3/0.1 (gps)")
    for name, row in list(table.items()) + list(dose_table.items()):
        rec = " ".join(f"{100 * row[f'rec_{m}'][0]:5.0f}" for m in METHODS)
        fp = " ".join(f"{100 * row[f'fp_{m}'][0]:5.0f}" for m in METHODS)
        pr = " ".join(f"{100 * row[f'rec_gps_prior{w}'][0]:4.0f}" for w in PRIOR_WIDTHS)
        print(f"{name:22s}      {rec}           {fp}   {pr}")
    for name in ("classes", "all"):
        print(name, "GP-template detections by class:",
              {c: pct(v[0]) for c, v in table[name]["det_gps"].items()})
    for name, (f, frac, _) in peaks.items():
        print(f"false peaks {name}: {f.size}, near scan-law frequencies: {frac:.2f}")
    for g, v in groups.items():
        print(f"Q best ({g}): n = {v.size}, median {np.median(v) if v.size else np.nan}")


# ---------------------------------------------------------------- figures
SET_LABELS = {"baseline": "baseline", "fov": "S1 FoV offsets", "blends": "S2 blends",
              "drift": "S3 shared drift", "error_scale": r"S4 errors $\times1.5$",
              "tails": r"S4 $t_3$ tails", "noise": r"S4 both", "outliers": "row outliers",
              "bad_epochs": "shared bad epochs", "classes": "other classes",
              "all": "everything"}


def figures(sets, table, dose_table, thresholds, peaks, groups, f_prec, combos):
    apply_style()
    fig_matrix(table)
    example_numax = fig_examples(combos)
    fig_doses(dose_table, table)
    fig_numax_latitude(sets)
    fig_gains(sets, thresholds)
    fig_false_peaks(peaks, combos)
    fig_q(groups, sets, thresholds)
    fig_priors(table)
    fig_classes(table)
    fig_noise_models()
    return example_numax


def fig_matrix(table):
    """q01: recovery and false detections, sets x methods, as annotated heat maps."""
    names = list(table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, kind, title, cmap in ((axes[0], "rec", r"$\nu_{\max}$ recovered, solar-like", "Blues"),
                                  (axes[1], "fp", "false detections, constant stars", "Reds")):
        val = np.array([[100 * table[n][f"{kind}_{m}"][0] for m in METHODS] for n in names])
        err = np.array([[100 * table[n][f"{kind}_{m}"][1] for m in METHODS] for n in names])
        ax.imshow(val, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(len(names)):
            for j in range(len(METHODS)):
                ax.text(j, i, rf"{val[i, j]:.0f}$\pm${err[i, j]:.0f}", ha="center", va="center",
                        fontsize=9, color="white" if val[i, j] > 60 else "black")
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS], rotation=25, ha="right")
        ax.set_title(title + r" [\%]")
        ax.minorticks_off()
    axes[0].set_yticks(range(len(names)),
                       [f"{SET_LABELS[n]} ({table[n]['n_solar']}/{table[n]['n_constant']})"
                        for n in names])
    fig.tight_layout()
    fig.savefig(FIGURES / "q01_misspecification_matrix.pdf")
    plt.close(fig)


def fig_examples(combos):
    """q02: one solar-like star, each misspecification alone, in time and in frequency."""
    rng = np.random.default_rng(7)
    pop = population({"solar_like": 1.0})
    stars = pop.sample(400, rng)
    j = int(np.argmin(np.abs(per_day_to_microhertz(stars["numax"]) - 0.5)))
    star = {k: v[j] for k, v in stars.items()}
    signal = pop.signal(star, rng)
    src = Source.from_ecliptic(1, 40.0, 25.0, G=11.0)
    epochs = GaiaDR4Sampler().epochs(src, rng, scan_angle=True)
    sigma_g = 0.0023
    drift = SharedDrift.draw(rng, rms=2e-3, timescale=200.0, step_rms=1e-3,
                             step_epochs=calibration_step_epochs())
    cases = [("clean: what the inference assumes", dict()),
             (r"S1 FoV offsets $\pm10^{-3}$",
              dict(systematics=[FieldOfViewOffset([[1e-3, 0, 0], [-1e-3, 0, 0]])])),
             (r"S2 blend: $\rho=0.3''$, $q=0.3$",
              dict(systematics=[ScanAngleSignal.from_pair(0.3, 0.3, 0.6)])),
             (r"S3 shared drift, rms $2\times10^{-3}$", dict(systematics=[drift])),
             (r"S4 errors $\times1.5$ and Student-$t_3$",
              dict(error_model=ErrorModel(1.5, 0.0, 3.0))),
             (r"row outliers, $\epsilon = 2\%$", dict(outliers=[RowOutliers(0.02)]))]
    f = np.linspace(1e-3, 0.08, 4000)
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 2.0 * len(cases)), sharex="col",
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    for i, (title, kw) in enumerate(cases):
        data = draw_star_data(1, epochs, signal, sigma_g=sigma_g, rng=np.random.default_rng(3),
                              bands=(0,), **kw)
        t, y, err = data.rows["time"], data.rows["value"], data.rows["error"]
        clean = data.parts["signal"]
        if "error_model" in kw:          # S4: show the noise beyond 3 reported sigma
            extra = np.where(np.abs(data.parts["noise"]) > 3 * err, data.parts["noise"], 0.0)
        else:
            extra = y - clean - data.parts["noise"]
        ax = axes[i, 0]
        ax.errorbar(t, 1e3 * y, 1e3 * err, fmt=".", ms=3, lw=0.5, color="0.4", label="data")
        ax.plot(t, 1e3 * clean, "_", ms=6, color=COLORS[0], label="star signal")
        hit = np.abs(extra) > 1e-9
        if hit.any():
            ax.plot(t[hit], 1e3 * extra[hit], ".", ms=5, color=COLORS[3],
                    label="injected component")
        lo, hi = np.percentile(1e3 * y, [3, 97])
        pad = 0.3 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        off = (1e3 * y > hi + pad) | (1e3 * y < lo - pad)
        if off.any():
            ax.text(0.99, 0.95, f"{off.sum()} point(s) off scale", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color=COLORS[3])
        ax.set_ylabel(r"$y$ [$10^{-3}$]")
        ax.text(0.01, 0.95, title, transform=ax.transAxes, fontsize=10, va="top")
        if i in (1, 2):
            ax.legend(fontsize=8, loc="lower right", ncol=3)
        p = LombScargle(t, y, data.rows["error"]).power(f)
        ax = axes[i, 1]
        ax.plot(f, p, color="0.2", lw=0.8)
        ax.axvline(star["numax"], color=COLORS[1], lw=1.6, label=r"true $\nu_{\max}$")
        for c in combos[(combos > 0) & (combos < 0.08)]:
            ax.axvline(c, color=COLORS[3], ls=":", lw=0.6)
        ax.set_ylabel("LS power")
    axes[0, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("time [TCB d since 2010.0]")
    axes[-1, 1].set_xlabel(r"frequency [d$^{-1}$]")
    fig.tight_layout()
    fig.savefig(FIGURES / "q02_misspecification_examples.pdf")
    plt.close(fig)
    return per_day_to_microhertz(star["numax"])


def fig_doses(dose_table, table):
    """q03: dose-response of recovery and false detections, LS and GP template."""
    fig, axes = plt.subplots(2, len(DOSES), figsize=(15, 6), sharey="row")
    base = table["baseline"]
    for j, (family, (values, _, xlabel)) in enumerate(DOSES.items()):
        rows = [dose_table[f"{family}={v:g}"] for v in values]
        x = np.arange(len(values))
        for i, kind in enumerate(("rec", "fp")):
            ax = axes[i, j]
            for k, m in enumerate(("ls", "gps")):
                color = COLORS[[0, 2][k]]
                p = np.array([100 * r[f"{kind}_{m}"][0] for r in rows])
                e = np.array([100 * r[f"{kind}_{m}"][1] for r in rows])
                ax.errorbar(x, p, e, fmt="o-", color=color, capsize=3, label=LABELS[m])
                ax.axhline(100 * base[f"{kind}_{m}"][0], color=color, ls=":", lw=0.8)
            ax.set_xticks(x, [f"{v:g}" for v in values])
            ax.minorticks_off()
            ax.set_ylim(0, 100)
            if i == 1:
                ax.set_xlabel(xlabel)
        axes[0, j].set_title(family.replace("_", " "))
    axes[0, 0].set_ylabel(r"$\nu_{\max}$ recovered [\%]")
    axes[1, 0].set_ylabel(r"constant stars detected [\%]")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q03_misspecification_doses.pdf")
    plt.close(fig)


def fig_numax_latitude(sets):
    """q04: GP-template recovery against nu_max and ecliptic latitude, per set."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = ["baseline", "blends", "drift", "error_scale", "outliers"]
    nu_edges = np.logspace(np.log10(0.03), np.log10(5), 8)
    b_edges = np.array([0, 15, 30, 45, 60, 90])
    for k, name in enumerate(names):
        res = sets[name]
        solar = column(res, "variability_class") == "solar_like"
        ok = recovered(res, "gps")
        nu = per_day_to_microhertz(column(res, "numax"))
        beta = np.abs(column(res, "beta"))
        for ax, xval, edges, geo in ((axes[0], nu, nu_edges, True),
                                     (axes[1], beta, b_edges, False)):
            idx = np.digitize(xval, edges) - 1
            centres, p, e = [], [], []
            for b in range(len(edges) - 1):
                sel = solar & (idx == b)
                if sel.sum() >= 5:
                    r = rate(ok, sel)
                    centres.append(np.sqrt(edges[b] * edges[b + 1]) if geo
                                   else 0.5 * (edges[b] + edges[b + 1]))
                    p.append(100 * r[0])
                    e.append(100 * r[1])
            ax.errorbar(np.array(centres) * (1 + 0.02 * (k - 2) if geo else 1) + (0 if geo else k - 2),
                        p, e, fmt="o-", color=COLORS[k], capsize=2, label=SET_LABELS[name])
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"true $\nu_{\max}$ [$\mu$Hz]")
    axes[1].set_xlabel(r"$|$ecliptic latitude$|$ [deg]")
    for ax in axes:
        ax.set_ylabel(r"GP template: $\nu_{\max}$ recovered [\%]")
        ax.set_ylim(0, 100)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q04_misspecification_numax_latitude.pdf")
    plt.close(fig)


def fig_gains(sets, thresholds):
    """q05: the detection statistic of constant stars, per set, against the threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = ["baseline", "fov", "blends", "drift", "error_scale", "tails", "outliers", "bad_epochs"]
    for ax, m in zip(axes, ("ls", "gps"), strict=True):
        bins = np.logspace(-1, 4, 50)
        for k, name in enumerate(names):
            res = sets[name]
            const = column(res, "variability_class") == "constant"
            g = np.clip(column(res, f"{m}_gain")[const], 0.1, None)
            ax.hist(g, bins, histtype="step", lw=1.3, color=(COLORS * 2)[k],
                    ls="-" if k < 7 else "--", label=SET_LABELS[name])
        ax.axvline(thresholds[m], color="k", lw=1.2)
        ax.set_xscale("log")
        ax.set_xlabel(rf"{LABELS[m]}: best $\Delta\log L$ over white noise")
        ax.set_ylabel("constant stars")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "q05_misspecification_gains.pdf")
    plt.close(fig)


def fig_false_peaks(peaks, combos):
    """q06: where the false GP-template peaks of constant stars fall."""
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.linspace(0, 0.06, 61)
    for k, (name, (f, frac, _)) in enumerate(peaks.items()):
        if f.size:
            ax.hist(f, bins, histtype="step", color=COLORS[k], lw=1.4,
                    label=rf"{SET_LABELS[name]}: {f.size} stars, {100 * frac:.0f}\% at a scan-law frequency")
    for c in combos[(combos > 0) & (combos < 0.06)]:
        ax.axvline(c, color="k", ls=":", lw=0.7)
    ax.set_xlabel(r"frequency of the false GP-template peak [d$^{-1}$]")
    ax.set_ylabel("constant stars")
    ax.legend(fontsize=8)
    sec = ax.secondary_xaxis("top", functions=(per_day_to_microhertz, microhertz_to_per_day))
    sec.set_xlabel(r"[$\mu$Hz]")
    fig.tight_layout()
    fig.savefig(FIGURES / "q06_false_peak_frequencies.pdf")
    plt.close(fig)


def fig_q(groups, sets, thresholds):
    """q07: best-fit Q of one SHO mode by kind of signal, and the measurability limit."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axes[0]
    labels = [g for g, v in groups.items() if v.size]
    for i, g in enumerate(labels):
        v = groups[g]
        frac = np.array([np.mean(v == q) for q in Q_DIAG])
        ax.plot(Q_DIAG * (1 + 0.035 * (i - 3)), frac, marker="o", color=plt.cm.tab10(i),
                ls="-" if i == 0 else "--" if g.startswith("constant") else ":",
                lw=2.0 if i == 0 else 1.2, label=f"{g} ({v.size})")
    ax.set_xscale("log")
    ax.set_xlabel("best-fit $Q$ of one SHO mode")
    ax.set_ylabel("fraction of detections")
    ax.axvspan(5, 100, color="0.9", zorder=0)
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1]
    res = [r for name in ("baseline", "classes") for r in sets[name]]
    det = np.array([r["sho_gain"] > thresholds["sho"] for r in res])
    f = column(res, "sho_f")[det]
    T = column(res, "T")[det]
    q = column(res, "sho_Q")[det]
    cls = column(res, "variability_class")[det]
    for k, c in enumerate(("solar_like", "sinusoid", "sho", "long_period")):
        sel = cls == c
        ax.scatter(per_day_to_microhertz(f[sel]), q[sel] * (1 + 0.15 * (k - 1.5)), s=10,
                   color=COLORS[k], label=c.replace("_", " "), alpha=0.7)
    fg = np.logspace(-3, np.log10(0.4), 50)
    ax.plot(per_day_to_microhertz(fg), np.pi * fg * np.median(T), "k--", lw=1,
            label=r"$Q = \pi f T$ (lifetime $=T$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"best frequency [$\mu$Hz]")
    ax.set_ylabel("best-fit $Q$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "q07_q_diagnostic.pdf")
    plt.close(fig)


def fig_priors(table):
    """q08: does a nu_max prior protect against misspecification?"""
    names = [n for n in table if n != "classes"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, m in zip(axes, ("ls", "gps"), strict=True):
        for k, (key, lab) in enumerate(((f"rec_{m}", "no prior"),
                                        (f"rec_{m}_prior0.3", "0.3 dex prior"),
                                        (f"rec_{m}_prior0.1", "0.1 dex prior"))):
            p = [100 * table[n][key][0] for n in names]
            e = [100 * table[n][key][1] for n in names]
            ax.bar(x + (k - 1) * 0.27, p, 0.27, yerr=e, color=COLORS[k], capsize=2, label=lab)
        ax.set_xticks(x, [SET_LABELS[n] for n in names], rotation=40, ha="right")
        ax.minorticks_off()
        ax.set_title(LABELS[m])
    axes[0].set_ylabel(r"$\nu_{\max}$ recovered [\%]")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q08_misspecification_priors.pdf")
    plt.close(fig)


def fig_classes(table):
    """q09: detection rate by true class, realistic mix, per method."""
    row = table["classes"]
    classes = list(row["det_gps"])
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, m in enumerate(METHODS):
        p = [100 * row[f"det_{m}"][c][0] for c in classes]
        e = [100 * row[f"det_{m}"][c][1] for c in classes]
        ax.bar(x + (k - 1.5) * 0.2, p, 0.2, yerr=e, color=COLORS[k], capsize=2, label=LABELS[m])
    ax.set_xticks(x, [f"{c.replace('_', ' ')} ({row['det_gps'][c][2]})" for c in classes])
    ax.minorticks_off()
    ax.set_ylabel(r"detected [\%]")
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "q09_misspecification_classes.pdf")
    plt.close(fig)


def fig_noise_models():
    """q10: how Gaussian, Student-t and mixture noise models treat a residual r = (y - mu)/sigma."""
    from scipy import stats

    r = np.linspace(0, 15, 600)
    eps, s_out = 0.02, 10.0
    models = {
        "Gaussian": (-stats.norm.logpdf(r), np.ones_like(r)),
        r"Student-$t$, $\nu=5$": (-stats.t(5).logpdf(r), (5 + 1) / (5 + r**2)),
        r"Student-$t$, $\nu=3$": (-stats.t(3).logpdf(r), (3 + 1) / (3 + r**2)),
    }
    good = (1 - eps) * stats.norm.pdf(r)
    bad = eps * stats.norm.pdf(r, scale=np.hypot(1.0, s_out))
    models[rf"mixture, $\epsilon={eps}$, $\sigma_{{\rm out}}={s_out:g}\sigma$"] = (
        -np.log(good + bad), good / (good + bad))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for k, (lab, (nll, w)) in enumerate(models.items()):
        axes[0].plot(r, nll - nll[0], color=COLORS[k], label=lab)
        axes[1].plot(r, w, color=COLORS[k], label=lab)
    axes[0].set_ylim(0, 40)
    axes[0].set_xlabel(r"standardised residual $r=(y-\mu)/\sigma$")
    axes[0].set_ylabel(r"penalty $-\log p(r)+\log p(0)$")
    axes[1].set_xlabel(r"standardised residual $r$")
    axes[1].set_ylabel(r"weight of the row, $w(r)$")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q10_noise_models.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
