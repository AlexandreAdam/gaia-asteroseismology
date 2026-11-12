"""
Step 7: misspecification. What breaks today's inference when the data are richer than its model?

Write-up: the lab notebook (notes/lab_notebook), Chapter A6. Design M4, D1 ("M4 measures, M5 models").

Self-challenge sets (validation/self_challenge.py) switch on, one at a time, a component of the
generative model that the inference does not model: instrumental systematics S1-S4, row outliers,
shared bad epochs, other variability classes. Each set is written to an exchange file, read back
through the M3 path (validate, clean, relative flux), and analysed on the G band by the current
methods, unchanged:

  LS    sinusoid least squares                      (star_inference/sinusoid_likelihood.py)
  LSX   the same, FoV offsets and cos/sin 2psi profiled (nuisance_regressors.py)
  GPS   GP with the solar-like template, Q in {5, 20, 80}      (gaussian_process_likelihood.py)
  SHO   GP with one SHO mode, Q on a log grid 1 ... 1e4: the Q diagnostic (design M4, D6)

A star is claimed to oscillate when its best log-likelihood gain over white noise exceeds a
threshold calibrated per method: the 95th percentile of the constant stars of the baseline set
(each method tuned to 5% false alarms on clean data; the raw gains of the four methods are not on
a common scale, so an absolute threshold like study 09's Lambda > 3 does not apply). Results are
study_support's four numbers: false alarms, missed, nu_max right (recovery_metrics), nu_max bias;
nu_max from the grid maximum without a prior, and with log-normal priors of width 0.3 and 0.1 dex
centred on the truth offset by z * width, z ~ N(0, 1) (a Gaia-luminosity prior; study 04's
convention).

Two experiments:
  sets    one component on at its nominal strength (noise split into scale and tails)
  doses   five components at four strengths each (dose-response)

Figures q01-q10 (see figures()), tables notes/tables/misspecification_*.tex. Cached results:
data/misspecification.pkl (--rerun to redo).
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
from astropy.timeseries import LombScargle
from study_support import (
    COLORS,
    DATA,
    FIGURES,
    TABLES,
    apply_style,
    bias_macro,
    draw_report,
    fmt_bias,
    fmt_count,
    oscillation_report,
    replace_numbers,
    report_table,
)

from gaia_asteroseismology.conventions import microhertz_to_per_day, per_day_to_microhertz
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.population_inference.population_model import (
    MISSPECIFIED_CLASS_WEIGHTS,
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
    "classes": dict(OFF, population=population(MISSPECIFIED_CLASS_WEIGHTS)),
    "all": dict(population=population(MISSPECIFIED_CLASS_WEIGHTS)),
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


def report(res, method, thresholds, prior=None):
    """The four numbers of one method on one set: solar-like stars oscillate, constant stars do
    not; other classes are left out here (their claim rates: ``claimed``)."""
    cls = column(res, "variability_class")
    sel = np.isin(cls, ["solar_like", "constant"])
    key = f"{method}_f" if prior is None else f"{method}_f_prior{prior}"
    return oscillation_report((cls == "solar_like")[sel], detected(res, method, thresholds)[sel],
                              column(res, key)[sel], column(res, "numax")[sel],
                              column(res, "dnu")[sel], column(res, "T")[sel])


def claimed(res, method, thresholds):
    """Per true class: (stars claimed to oscillate, stars of the class)."""
    cls = column(res, "variability_class")
    det = detected(res, method, thresholds)
    return {str(c): (int(det[cls == c].sum()), int((cls == c).sum())) for c in np.unique(cls)}


def summarise(res, thresholds):
    row = {m: report(res, m, thresholds) for m in METHODS}
    row["claimed"] = {m: claimed(res, m, thresholds) for m in METHODS}
    for m in ("ls", "gps"):
        for w in PRIOR_WIDTHS:
            row[f"{m}_prior{w}"] = report(res, m, thresholds, w)
    return row


def scan_law_frequencies():
    f_prec = GaiaDR4Sampler().precession_frequency
    n = np.arange(-2, 3)
    return f_prec, np.concatenate([f_prec + n / 365.25, 2 * f_prec + n / 365.25])


def near_scan_law(f, T, combos):
    return np.min(np.abs(np.asarray(f)[:, None] - combos[None, :]), axis=1) < 1.0 / np.asarray(T)


def put(num, key, r):
    """The four numbers of a report as macros key -> Alarm/Missed/Right/Bias."""
    for name, k in (("Alarm", "alarm"), ("Missed", "missed"), ("Right", "right")):
        num[key.replace("@", name)] = "--" if not np.isfinite(r[k]) else round(100 * r[k])
    num[key.replace("@", "Bias")] = bias_macro(r)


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
            put(num, f"mis@{MACRO[m]}{key}", row[m])
        for m in ("ls", "gps"):
            for w in PRIOR_WIDTHS:
                put(num, f"mis@{MACRO[m]}Prior{PRIOR_NAMES[w]}{key}", row[f"{m}_prior{w}"])
        num[f"misNSolar{key}"] = row["gps"]["n_osc"]
        num[f"misNConstant{key}"] = row["gps"]["n_quiet"]
    for family, (values, _, _) in DOSES.items():
        for level, v in zip(LEVELS, values, strict=True):
            row = dose_table[f"{family}={v:g}"]
            key = macro_key(family) + level
            for m in ("ls", "gps"):
                put(num, f"misDose@{MACRO[m]}{key}", row[m])
    for c, (k, n) in table["classes"]["claimed"]["gps"].items():
        num[f"misClaimGpsClass{macro_key(c)}"] = round(100 * k / n)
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
    tables(table, dose_table)
    num["misExampleNumax"] = round(float(figures(sets, table, dose_table, thresholds, peaks,
                                                 groups, f_prec, combos)), 2)
    replace_numbers("mis", num)
    print(f"done in {time.time() - t0:.0f} s")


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
        "one mode": q[det & (cls == "mode")],
        "long period": q[det & (cls == "long_period")],
    }


def print_table(table, dose_table, thresholds, peaks, groups):
    print("thresholds (log L gain):", {m: round(v, 1) for m, v in thresholds.items()})
    print("per method: false alarms / missed / nu_max right [%] / median bias [dex]")
    for name, row in list(table.items()) + list(dose_table.items()):
        print(f"{name:22s} " + "  ".join(
            f"{m}: {100 * row[m]['alarm']:3.0f} {100 * row[m]['missed']:3.0f} "
            f"{100 * row[m]['right']:3.0f} {row[m]['bias']:+.2f}" for m in METHODS))
    for name in ("classes", "all"):
        print(name, "GP template, claimed to oscillate per class:",
              {c: f"{k}/{n}" for c, (k, n) in table[name]["claimed"]["gps"].items()})
    for name, (f, frac, _) in peaks.items():
        print(f"false peaks {name}: {f.size}, near scan-law frequencies: {frac:.2f}")
    for g, v in groups.items():
        print(f"Q best ({g}): n = {v.size}, median {np.median(v) if v.size else np.nan}")


def tables(table, dose_table):
    """notes/tables/misspecification_{sets,doses,priors,classes}.tex."""
    TABLES.mkdir(parents=True, exist_ok=True)
    report_table(TABLES / "misspecification_sets.tex",
                 [(SET_LABELS[n], [row[m] for m in METHODS]) for n, row in table.items()],
                 first_column="set", groups=[LABELS[m] for m in METHODS], group_column="method")
    rows = []
    for family, (values, _, xlabel) in DOSES.items():
        for v in values:
            rows.append((f"{xlabel} $={v:g}$", [dose_table[f"{family}={v:g}"][m]
                                                for m in ("ls", "gps")]))
    report_table(TABLES / "misspecification_doses.tex", rows, first_column="dose",
                 groups=[LABELS["ls"], LABELS["gps"]], group_column="method")
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{$\nu_{\max}$ prior} \\",
             r"set & & none & 0.3 dex & 0.1 dex \\", r"\midrule"]
    for i, (n, row) in enumerate((n, r) for n, r in table.items() if n != "classes"):
        reps = [row["gps"]] + [row[f"gps_prior{w}"] for w in PRIOR_WIDTHS]
        if i:
            lines.append(r"\addlinespace")
        lines.append(f"{SET_LABELS[n]} & $\\nu_{{\\max}}$ right & "
                     + " & ".join(fmt_count(r["n_right"], r["n_osc"]) for r in reps) + r" \\")
        lines.append(r" & bias [dex] & " + " & ".join(fmt_bias(r) for r in reps) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "misspecification_priors.tex").write_text("\n".join(lines) + "\n")
    row = table["classes"]["claimed"]
    lines = [r"\begin{tabular}{l" + "c" * len(METHODS) + "}", r"\toprule",
             r"true class & " + " & ".join(LABELS[m] for m in METHODS) + r" \\", r"\midrule"]
    for c in row["gps"]:
        lines.append(c.replace("_", " ") + " & "
                     + " & ".join(fmt_count(*row[m][c]) for m in METHODS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "misspecification_classes.tex").write_text("\n".join(lines) + "\n")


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
    fig_false_peaks(peaks, combos)
    fig_q(groups, sets, thresholds)
    fig_priors(table)
    fig_classes(table)
    fig_noise_models()
    return example_numax


def fig_matrix(table):
    """q01: false alarms and median nu_max bias, sets x methods, as annotated heat maps."""
    names = list(table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    alarm = np.array([[100 * table[n][m]["alarm"] for m in METHODS] for n in names])
    bias = np.array([[table[n][m]["bias"] for m in METHODS] for n in names])
    for ax, val, title, cmap, lim, fmt in (
            (axes[0], alarm, r"Does it invent oscillations? false alarms [\%]", "Reds", (0, 100),
             "{:.0f}"),
            (axes[1], bias, r"Is $\nu_{\max}$ biased? median $\log_{10}(\hat\nu_{\max}/\nu_{\max})$",
             "RdBu_r", (-0.5, 0.5), "{:+.2f}")):
        ax.imshow(val, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
        for i in range(len(names)):
            for j in range(len(METHODS)):
                dark = val[i, j] > 60 if cmap == "Reds" else abs(val[i, j]) > 0.3
                ax.text(j, i, fmt.format(round(val[i, j], 2) + 0.0), ha="center", va="center", fontsize=9,
                        color="white" if dark else "black")
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS], rotation=25, ha="right")
        ax.set_title(title, fontsize=10)
        ax.minorticks_off()
    axes[0].set_yticks(range(len(names)),
                       [f"{SET_LABELS[n]} ({table[n]['gps']['n_osc']}/{table[n]['gps']['n_quiet']})"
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
    """q03: the four numbers against the dose of each component, LS and GP template."""
    fig, axes = plt.subplots(4, len(DOSES), figsize=(16, 11), sharex="col", sharey="row")
    base = table["baseline"]
    for j, (family, (values, _, xlabel)) in enumerate(DOSES.items()):
        rows = [dose_table[f"{family}={v:g}"] for v in values]
        x = np.arange(len(values))
        draw_report(axes[:, j], x, {LABELS[m]: [r[m] for r in rows] for m in ("ls", "gps")},
                    baseline={LABELS[m]: base[m] for m in ("ls", "gps")}, labels=j == 0)
        axes[0, j].set_title(family.replace("_", " "))
        axes[-1, j].set_xticks(x, [f"{v:g}" for v in values])
        axes[-1, j].set_xlabel(xlabel)
        for ax in axes[:, j]:
            ax.minorticks_off()
    for ax, label in zip(axes[:, 0], [r"false alarms [\% of non-osc.]", r"missed [\% of osc.]",
                                      r"$\nu_{\max}$ right [\% of osc.]",
                                      r"$\nu_{\max}$ bias [dex]"], strict=True):
        ax.set_title("")
        ax.set_ylabel(label)
    axes[0, 0].set_title("error scale")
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
        ax.set_ylabel(r"GP template: $\nu_{\max}$ right [\% of oscillating]")
        ax.set_ylim(0, 100)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q04_misspecification_numax_latitude.pdf")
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
    for k, c in enumerate(("solar_like", "sinusoid", "mode", "long_period")):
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
    """q08: does a nu_max prior protect against misspecification? nu_max right and bias."""
    names = [n for n in table if n != "classes"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey="row")
    for j, m in enumerate(("ls", "gps")):
        for k, (key, lab) in enumerate(((m, "no prior"), (f"{m}_prior0.3", "0.3 dex prior"),
                                        (f"{m}_prior0.1", "0.1 dex prior"))):
            reps = [table[n][key] for n in names]
            axes[0, j].bar(x + (k - 1) * 0.27, [100 * r["right"] for r in reps], 0.27,
                           color=COLORS[k], label=lab)
            med = np.array([r["bias"] for r in reps])
            err = np.array([[r["bias"] - r["bias_lo"] for r in reps],
                            [r["bias_hi"] - r["bias"] for r in reps]])
            axes[1, j].errorbar(x + (k - 1) * 0.27, med, err, fmt="o", color=COLORS[k], capsize=2)
        axes[1, j].axhline(0, color="k", lw=0.8)
        axes[0, j].set_title(LABELS[m])
        axes[1, j].set_xticks(x, [SET_LABELS[n] for n in names], rotation=40, ha="right")
        for ax in axes[:, j]:
            ax.minorticks_off()
    axes[0, 0].set_ylabel(r"Is $\nu_{\max}$ right? [\% of oscillating]")
    axes[1, 0].set_ylabel(r"Is $\nu_{\max}$ biased? [dex]" "\n" r"median, 16--84\%")
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "q08_misspecification_priors.pdf")
    plt.close(fig)


def fig_classes(table):
    """q09: the fraction of each true class claimed to oscillate, realistic mix, per method."""
    row = table["classes"]["claimed"]
    classes = list(row["gps"])
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, m in enumerate(METHODS):
        p = [100 * row[m][c][0] / row[m][c][1] for c in classes]
        ax.bar(x + (k - 1.5) * 0.2, p, 0.2, color=COLORS[k], label=LABELS[m])
    ax.set_xticks(x, [f"{c.replace('_', ' ')} ({row['gps'][c][1]})" for c in classes])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_title("fraction of each true class claimed to oscillate")
    ax.set_ylabel(r"claimed to oscillate [\% of class]")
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
