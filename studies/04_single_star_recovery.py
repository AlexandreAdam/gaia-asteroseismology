"""
Step 4: Monte Carlo of single-star nu_max / Delta nu recovery with Gaia DR4 sampling.

Toy solar-like luminous giants (stars.SolarLikeStar): nu_max with P = 1/nu_max
log-uniform in [5, 500] d, radial modes at nu_max and nu_max +- Delta nu, Q
log-uniform in [5, 100], granulation
S/N = rms of the central mode / per-transit noise.

Methods (likelihood grids over trial nu_max, seismo.py):
  LS   sinusoid least squares (generalised Lomb-Scargle)
  GP   one SHO mode (celerite2)
  GPS  seismic template: modes spaced by the Delta nu scaling relation + granulation
Priors on nu_max: none (log-uniform), the population range, log-normal of width s dex
(e.g. from Gaia luminosity + Teff).

Figures: m01 recovery vs period, m02 alias offsets, m03 recovery vs S/N,
         m04 recovery vs prior width, m05 Delta nu recovery.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle
import time

import matplotlib.pyplot as plt
import numpy as np

from gaia_asteroseismology.conventions import per_day_to_microhertz
from gaia_asteroseismology.paths import DATA, FIGURES, NOTES, save_numbers
from gaia_asteroseismology.plotting import COLORS, apply_style
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.star_inference.gaussian_process_likelihood import (
    large_separation_loglike_scan,
)
from gaia_asteroseismology.star_inference.priors import lognormal_prior, loguniform_prior
from gaia_asteroseismology.star_inference.sinusoid_likelihood import sinusoid_loglike_grid
from gaia_asteroseismology.stars.solar_like import large_separation
from gaia_asteroseismology.validation.monte_carlo import run
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered

REGIONS = [("Ecliptic", "Ecl", 0.0), ("Mid latitude", "Mid", 20.0), ("Coverage ridge", "Ridge", 45.0),
           ("High latitude", "High", 70.0), ("LMC-like cap", "Cap", -85.0)]
SNRS = [1.0, 2.0, 4.0, 8.0, 16.0]
N_STAR = 240
METHODS = [("ls", "least squares (sinusoid)"), ("gp", "GP, one SHO mode"), ("gps", "GP, seismic template")]


def priors_for(r, fr, width, z):
    if width is None:
        return loguniform_prior(fr)
    if width == "pop":
        lp = loguniform_prior(fr)
        lp[(fr < 1 / 500) | (fr > 1 / 5)] = -np.inf
        return lp
    return lognormal_prior(fr, r["numax"] * 10 ** (z * width), width)


def f_hat(r, m, width=None, z=0.0):
    fr = frequency_grid(r["T"])
    L = r[m].astype(float)
    return fr[np.argmax(L + priors_for(r, fr, width, z))]


def ok(r, m, width=None, z=0.0):
    return bool(numax_recovered(f_hat(r, m, width, z), r["numax"], r["dnu"], r["T"]))


def on_mode(f, r):
    """Fine test: f lies on one of the true modes, within its half linewidth f/2Q or 2/T."""
    modes = r["numax"] + np.array([-1, 0, 1]) * r["dnu"]
    j = np.argmin(np.abs(f - modes))
    return bool(abs(f - modes[j]) < max(modes[j] / (2 * r["Q"]), 2.0 / r["T"]))


def ok_fine(r, m, width=None, z=0.0):
    f = f_hat(r, m, width, z)
    return on_mode(f, r) and bool(numax_recovered(f, r["numax"], r["dnu"], r["T"]))


def prior_alone(r, width, z, fine=False):
    """Baseline: the prior centre itself taken as the estimate (no data)."""
    f = r["numax"] * 10 ** (z * width)
    s = bool(numax_recovered(f, r["numax"], r["dnu"], r["T"]))
    return s and on_mode(f, r) if fine else s


def main():
    apply_style()
    cache = DATA / "seismo_mc.pkl"
    if cache.exists():
        res = pickle.loads(cache.read_bytes())
    else:
        res = {}
        t0 = time.time()
        for snr in SNRS:
            for name, mac, beta in REGIONS:
                res[(mac, snr)] = run(N_STAR, beta, snr, seed=int(100 * snr + beta + 1000))
                print(f"  S/N={snr:4.0f} {name:15s} done ({time.time() - t0:.0f}s)", flush=True)
        for v in res.values():
            for r in v:
                r.pop("y_full", None)
        cache.write_bytes(pickle.dumps(res))
    rng = np.random.default_rng(1)
    zs = {k: rng.standard_normal(len(v)) for k, v in res.items()}
    num = {}

    # ---------------------------------------------------------------- m01 vs period (S/N = 4)
    snr0 = 4.0
    Pbins = np.geomspace(5, 500, 7)
    Pc = np.sqrt(Pbins[1:] * Pbins[:-1])
    variants = [("ls", None, "least squares", COLORS[5], "-"),
                ("gp", None, "GP, one mode", COLORS[1], "-"),
                ("gps", None, "GP, seismic template", COLORS[0], "-"),
                ("gps", 0.2, "seismic template + 0.2 dex prior", COLORS[3], "--"),
                ("gps", 0.1, "seismic template + 0.1 dex prior", COLORS[4], ":")]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    table = {}
    for a, (name, mac, beta) in zip(ax.ravel(), REGIONS):
        R = res[(mac, snr0)]
        P = np.array([1 / r["numax"] for r in R])
        for m, w, lab, c, ls in variants:
            s = np.array([ok(r, m, w, z) for r, z in zip(R, zs[(mac, snr0)])])
            sf = np.array([ok_fine(r, m, w, z) for r, z in zip(R, zs[(mac, snr0)])])
            frac = [sf[(P >= lo) & (P < hi)].mean() for lo, hi in zip(Pbins[:-1], Pbins[1:])]
            a.plot(Pc, frac, ls, color=c, marker="o", ms=4, lw=1.6, label=lab)
            table[(mac, lab)] = s.mean()
            table[(mac, lab, "fine")] = sf.mean()
        base = np.array([prior_alone(r, 0.1, z, True) for r, z in zip(R, zs[(mac, snr0)])])
        a.plot(Pc, [base[(P >= lo) & (P < hi)].mean() for lo, hi in zip(Pbins[:-1], Pbins[1:])],
               "k--", lw=1.5, label="0.1 dex prior alone (no data)")
        for w in (0.2, 0.1):
            lab = f"{w} dex prior alone (no data)"
            table[(mac, lab)] = np.mean([prior_alone(r, w, z) for r, z in zip(R, zs[(mac, snr0)])])
            table[(mac, lab, "fine")] = np.mean([prior_alone(r, w, z, True) for r, z in zip(R, zs[(mac, snr0)])])
        a.set_xscale("log")
        a.set_ylim(0, 1.05)
        a.set_title(f"{name} ($\\beta={beta:.0f}^\\circ$), $n\\approx{np.median([r['n'] for r in R]):.0f}$")
        a.axvline(per_day_to_microhertz(1) / 1.54, color="0.6", ls=":", lw=1)
    for a in ax[-1]:
        a.set_xlabel(r"$1/\nu_{\max}$ [d]")
    for a in ax[:, 0]:
        a.set_ylabel("fraction on a true mode")
    ax[-1, -1].axis("off")
    h, l = ax[0, 0].get_legend_handles_labels()
    ax[-1, -1].legend(h, l, loc="center", fontsize=11, title=f"S/N = {snr0:.0f} per transit")
    fig.tight_layout()
    fig.savefig(FIGURES / "m01_recovery_vs_period.pdf")
    fig.savefig(FIGURES / "m01_recovery_vs_period.png")
    plt.close(fig)

    # LaTeX table of overall success at S/N = 4
    rows = []
    for lab in [v[2] for v in variants] + ["0.2 dex prior alone (no data)", "0.1 dex prior alone (no data)"]:
        rows.append(lab + " & " + " & ".join(f"{100 * table[(mac, lab)]:.0f} / {100 * table[(mac, lab, 'fine')]:.0f}"
                                             for _, mac, _ in REGIONS) + r" \\")
    (NOTES / "seismo_table.tex").write_text(
        "\\begin{tabular}{l" + "c" * len(REGIONS) + "}\n\\toprule\nmethod & "
        + " & ".join(f"{n}" for n, _, _ in REGIONS) + r" \\" + "\n\\midrule\n" + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n")
    for _, mac, _ in REGIONS:
        num[f"succLS{mac}"] = f"{100 * table[(mac, 'least squares')]:.0f}"
        num[f"succGP{mac}"] = f"{100 * table[(mac, 'GP, one mode')]:.0f}"
        num[f"succGPS{mac}"] = f"{100 * table[(mac, 'GP, seismic template')]:.0f}"
        num[f"succPriorTwo{mac}"] = f"{100 * table[(mac, 'seismic template + 0.2 dex prior')]:.0f}"
        num[f"succPriorOne{mac}"] = f"{100 * table[(mac, 'seismic template + 0.1 dex prior')]:.0f}"
        num[f"succAloneTwo{mac}"] = f"{100 * table[(mac, '0.2 dex prior alone (no data)')]:.0f}"
        num[f"succAloneOne{mac}"] = f"{100 * table[(mac, '0.1 dex prior alone (no data)')]:.0f}"
        for key, lab in (("LS", "least squares"), ("GPS", "GP, seismic template"),
                         ("PriorTwo", "seismic template + 0.2 dex prior"),
                         ("PriorOne", "seismic template + 0.1 dex prior"),
                         ("AloneOne", "0.1 dex prior alone (no data)")):
            num[f"fine{key}{mac}"] = f"{100 * table[(mac, lab, 'fine')]:.0f}"

    # ---------------------------------------------------------------- m02 offsets
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True)
    bins = np.linspace(-0.8, 0.8, 161)
    for j, mac in enumerate(["Ecl", "Cap"]):
        R = res[(mac, snr0)]
        for i, (m, lab) in enumerate([("ls", "least squares"), ("gps", "GP, seismic template")]):
            off = []
            for r in R:
                f = f_hat(r, m)
                modes = r["numax"] + np.array([-1, 0, 1]) * r["dnu"]
                off.append(per_day_to_microhertz(f - modes[np.argmin(np.abs(f - modes))]))
            off = np.array(off)
            a = ax[i, j]
            a.hist(np.clip(off, -0.79, 0.79), bins=bins, color=COLORS[0 if i else 5], alpha=0.85)
            for k in (-2, -1, 1, 2):
                a.axvline(per_day_to_microhertz(k / 62.9), color=COLORS[3], ls=":", lw=1)
            for k in (-1, 1):
                a.axvline(per_day_to_microhertz(k / 365.25), color=COLORS[2], ls="--", lw=0.8)
            name = dict((mm, n) for n, mm, _ in REGIONS)[mac]
            a.set_title(f"{lab}: {name}", loc="left", fontsize=11)
            a.text(0.98, 0.9, f"{100 * np.mean(np.abs(off) < per_day_to_microhertz(0.6 / 62.9)):.0f}\\% within $\\pm0.6/63$\\,d$^{-1}$",
                   transform=a.transAxes, ha="right", fontsize=10)
            if j == 0:
                a.set_ylabel("stars")
            num[f"onMode{'LS' if m == 'ls' else 'GPS'}{mac}"] = f"{100 * np.mean(np.abs(off) < per_day_to_microhertz(0.6 / 62.9)):.0f}"
            num[f"farHigh{'LS' if m == 'ls' else 'GPS'}{mac}"] = f"{100 * np.mean(off > 0.79):.0f}"
    for a in ax[-1]:
        a.set_xlabel(r"$\hat\nu - \nu_{\rm nearest\ mode}$ [$\mu$Hz] (clipped at $\pm0.8$)")
    fig.tight_layout()
    fig.savefig(FIGURES / "m02_alias_offsets.pdf")
    fig.savefig(FIGURES / "m02_alias_offsets.png")
    plt.close(fig)

    # ---------------------------------------------------------------- m03 vs S/N
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for a, (m, w, lab) in zip(ax, [("ls", None, "least squares"), ("gps", None, "GP, seismic template"),
                                   ("gps", 0.2, "seismic template + 0.2 dex prior")]):
        for i, (name, mac, beta) in enumerate(REGIONS):
            fr_ = [np.mean([ok(r, m, w, z) for r, z in zip(res[(mac, s)], zs[(mac, s)])]) for s in SNRS]
            a.plot(SNRS, fr_, "o-", color=COLORS[i], label=name)
            if m == "gps" and w is None:
                num[f"succSNRone{mac}"] = f"{100 * fr_[0]:.0f}"
                num[f"succSNRsixteen{mac}"] = f"{100 * fr_[-1]:.0f}"
            if m == "ls":
                num[f"succLSSNRsixteen{mac}"] = f"{100 * fr_[-1]:.0f}"
        a.set_xscale("log", base=2)
        a.set_xticks(SNRS, [f"{s:.0f}" for s in SNRS])
        a.minorticks_off()
        a.set_xlabel("S/N per transit")
        a.set_title(lab)
        a.set_ylim(0, 1.05)
    ax[0].set_ylabel(r"fraction with $\nu_{\max}$ recovered")
    ax[0].legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "m03_recovery_vs_snr.pdf")
    fig.savefig(FIGURES / "m03_recovery_vs_snr.png")
    plt.close(fig)

    # ---------------------------------------------------------------- m04 vs prior width
    widths = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for a, (m, lab) in zip(ax, [("ls", "least squares"), ("gps", "GP, seismic template")]):
        for i, (name, mac, beta) in enumerate(REGIONS):
            R, Z = res[(mac, snr0)], zs[(mac, snr0)]
            fw = [np.mean([ok(r, m, w, z) for r, z in zip(R, Z)]) for w in widths]
            flat = np.mean([ok(r, m) for r in R])
            pop = np.mean([ok(r, m, "pop") for r in R])
            a.plot(widths, fw, "o-", color=COLORS[i], label=name)
            if i == 0:
                base = [np.mean([prior_alone(r, w, z) for r, z in zip(R, Z)]) for w in widths]
                a.plot(widths, base, "k--", lw=1.5, label="prior alone (no data)")
            a.plot([1.6], [flat], "s", color=COLORS[i], ms=7)
            a.plot([0.58], [pop], "D", color=COLORS[i], ms=7, mfc="white")
            if m == "ls":
                num[f"succLSPriorOne{mac}"] = f"{100 * fw[2]:.0f}"
            if m == "gps":
                num[f"succPopPrior{mac}"] = f"{100 * pop:.0f}"
                num[f"succPriorFive{mac}"] = f"{100 * fw[1]:.0f}"
        a.set_xscale("log")
        a.set_xticks([0.03, 0.1, 0.3, 1.0, 1.6], ["0.03", "0.1", "0.3", "1", "none"])
        a.minorticks_off()
        a.set_xlabel(r"width of the $\nu_{\max}$ prior [dex]")
        a.set_title(f"{lab} (S/N = {snr0:.0f})")
        a.set_ylim(0, 1.05)
    ax[0].set_ylabel(r"fraction with $\nu_{\max}$ recovered")
    ax[1].plot([], [], "D", color="0.3", mfc="white", label="population range prior")
    ax[1].plot([], [], "s", color="0.3", label="no prior")
    ax[1].legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "m04_recovery_vs_prior.pdf")
    fig.savefig(FIGURES / "m04_recovery_vs_prior.png")
    plt.close(fig)

    # ---------------------------------------------------------------- m05 Delta nu
    factors = np.linspace(0.6, 1.6, 51)
    fig, ax = plt.subplots(figsize=(9, 4.3))
    width = 0.26
    meths = [("LS prewhitening, global", COLORS[5]), ("LS prewhitening, scaling window", COLORS[1]),
             ("GP seismic template, $\\Delta\\nu$ scan", COLORS[0])]
    for snr, hatch in ((4.0, None), (16.0, "//")):
        for i, (name, mac, beta) in enumerate(REGIONS):
            R, Z = res[(mac, snr)], zs[(mac, snr)]
            hits = np.zeros(3)
            for r, z in zip(R, Z):
                f1 = f_hat(r, "gps", 0.2, z)
                t, y, sig = r["t"], r["y"], r["sig"]
                fr = frequency_grid(r["T"])
                A = np.stack([np.ones_like(t), np.cos(2 * np.pi * f1 * t), np.sin(2 * np.pi * f1 * t)], 1)
                res_y = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
                L2 = sinusoid_loglike_grid(t, res_y, sig, fr)
                L2[np.abs(fr - f1) < 2 / r["T"]] = -np.inf
                d_glob = abs(fr[np.argmax(L2)] - f1)
                dp = large_separation(f1)
                win = (np.abs(fr - f1) > 0.6 * dp) & (np.abs(fr - f1) < 1.6 * dp)
                d_win = abs(fr[win][np.argmax(L2[win])] - f1) if win.any() else np.nan
                Ls = large_separation_loglike_scan(t, y, sig, f1, factors)
                d_gp = factors[np.argmax(Ls)] * dp
                for k, dh in enumerate((d_glob, d_win, d_gp)):
                    hits[k] += abs(dh / r["dnu"] - 1) < 0.1
            for k, (lab, c) in enumerate(meths):
                x = i + (k - 1) * width + (0.0 if snr == 4.0 else 0.0)
                frac = hits[k] / len(R)
                if snr == 4.0:
                    ax.bar(x, frac, width * 0.9, color=c, alpha=0.9, label=lab if i == 0 else None)
                else:
                    ax.plot(x, frac, "_", color="k", ms=18, mew=2, label="S/N = 16" if (i == 0 and k == 0) else None)
                num[f"dnu{['Glob', 'Win', 'GP'][k]}{mac}{int(snr)}".replace("4", "Four").replace("16", "Sixteen")] = f"{100 * frac:.0f}"
    ax.set_xticks(range(len(REGIONS)), [n for n, _, _ in REGIONS])
    ax.set_ylabel(r"fraction with $\Delta\nu$ within 10\%")
    ax.set_ylim(0, 1)
    ax.set_title(r"$\Delta\nu$ after $\nu_{\max}$ (seismic template + 0.2 dex prior); bars: S/N = 4")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "m05_dnu_recovery.pdf")
    fig.savefig(FIGURES / "m05_dnu_recovery.png")
    plt.close(fig)

    num.update(mcNstar=f"{N_STAR}", mcNtotal=f"{N_STAR * len(SNRS) * len(REGIONS)}")
    save_numbers(num)
    print("done")


if __name__ == "__main__":
    main()
