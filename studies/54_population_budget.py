"""
Study 54: the budget, T1.15 (a): how precisely T1's population measures the relations' exponents, and each star's
tolerance for a computation error that leans the same way for every star (lab notebook A44; PLAN T1.15).

A simulated T1 population (the amortized stream's validation draws on DR4-like sampling, kept in T1's domain:
``stars.selection.T1``) with its realistic S/N mix; for each star, the information its own G light curve carries about
(log ν_max, log Δν) (``validation.population_budget.star_c_y``: the nested template's Fisher matrix, marginalised over
its other parameters), then the budget model's Fisher matrix in the population parameters Λ (relations linear in
(log L, log T_eff) with free slopes and zero points, intrinsic scatter, the thermometer's correlated errors), averaged
over the stars: F̄. At N stars, σ_k = √((F̄⁻¹)_kk / N); the budget is 0.1 σ on the four exponents (your call,
2026-11-23; the zero points, scatter and LSP fraction followed but not budgeted); the tolerance on a shared per-star
Λ-gradient follows (A44). N = 10⁶ (the forecast's T1 count; study 50's refined list will replace it: σ and the
tolerance scale as 1/√N). Where the information lives: F̄'s exponent entries by S/N stratum.

Figures az01 (each star's σ(log ν_max) against S/N; the share of the exponents' information by S/N); numbers ``bud…``.

Usage: ``python studies/54_population_budget.py`` (laptop; minutes).
"""
from __future__ import annotations

import numpy as np
import study_support as support

from gaia_asteroseismology.validation import population_budget as pb

OUT = support.DATA / "population_budget"
N_DRAW = 3000
N_STARS = 1_000_000
EPSILON = 0.1
SNR_EDGES = (0.0, 0.1, 0.3, 1.0, 3.0, np.inf)
FONTS = {"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
         "legend.fontsize": 9, "lines.linewidth": 1.4, "savefig.dpi": 300}


def population(n=N_DRAW, seed=54):
    """The simulated T1 stars: per star its G epochs, G errors, template θ, L, T_eff and S/N."""
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.stars.selection import T1
    lib = build_epoch_library(300, np.random.default_rng(5), split_seed=2026)
    toks, _, _ = draw_stars(n, stream_rng(seed, "validation", 0), library=lib, split="validation", prior=TemplatePrior())
    obs = observables(toks)
    ok = in_domain(obs, T1)
    stars = []
    for tok, keep, lum, teff in zip(toks, ok, obs["L"], obs["Teff"], strict=True):
        if not keep:
            continue
        g = tok.values[:, 2] > 0.5                                          # band_G
        a, nu, gamma, s, c = tok.theta[:5]
        stars.append({"t": np.asarray(tok.dt)[g], "sigma": np.asarray(tok.values[:, 1])[g],
                      "theta": (nu, gamma, s, c, a), "ell": float(np.log10(lum)), "tau": float(np.log10(teff)),
                      "snr": float(a / np.median(tok.values[:, 1][g]))})
    return stars


def run():
    stars = population()
    model = pb.BudgetModel()
    rows = []
    for k, st in enumerate(stars):
        c_y = pb.star_c_y(st["t"], st["sigma"], st["theta"])
        F = model.star_fisher(c_y, st["ell"], st["tau"])
        rows.append({"snr": st["snr"], "ell": st["ell"], "tau": st["tau"], "sd_nu": float(np.sqrt(c_y[0, 0])),
                     "sd_dnu": float(np.sqrt(c_y[1, 1])), "F": F})
        if k % 250 == 0:
            print(f"{k} of {len(stars)} stars", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    np.savez(OUT / "stars.npz", **table)
    return table


def figure(z, path):
    import matplotlib.pyplot as plt
    with plt.style.context("science"), plt.rc_context(FONTS):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
        a1.scatter(z["snr"], z["sd_nu"], s=2, lw=0, color="tab:blue", rasterized=True)
        a1.set(xscale="log", yscale="log", xlabel="S/N", ylabel=r"$\sigma(\log_{10}\nu_{\max})$ from the light curve",
               ylim=(1e-4, 1e2))
        F = z["F"]
        idx = [pb.LAMBDA.index(n) for n in pb.EXPONENTS]
        labels = {"b1": r"$\nu_{\max}$: $L$", "c1": r"$\nu_{\max}$: $T_{\rm eff}$", "b2": r"$\Delta\nu$: $L$",
                  "c2": r"$\Delta\nu$: $T_{\rm eff}$"}
        mids = []
        for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:], strict=True):
            mids.append(f"{lo:g}–{hi:g}" if np.isfinite(hi) else f"$>${lo:g}")
        x = np.arange(len(mids))
        for j, (name, k) in enumerate(zip(pb.EXPONENTS, idx, strict=True)):
            share = []
            for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:], strict=True):
                m = (z["snr"] >= lo) & (z["snr"] < hi)
                share.append(F[m, k, k].sum() / F[:, k, k].sum())
            a2.bar(x + (j - 1.5) * 0.2, share, width=0.2, label=labels[name])
        a2.set_xticks(x, mids, fontsize=8)
        a2.set(xlabel="S/N", ylabel="share of the information")
        a2.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def main():
    z = run()
    f_bar = z["F"].mean(axis=0)
    out = pb.budget(f_bar, N_STARS, EPSILON)
    figure(z, support.FIGURES / "az01_budget_information.pdf")
    numbers = {"budStars": str(z["snr"].size), "budN": support.sci(N_STARS, 0),
               "budSnrMedian": f"{np.median(z['snr']):.2f}"}
    for name, word in zip(pb.EXPONENTS, ("BOne", "COne", "BTwo", "CTwo"), strict=True):
        numbers[f"bud{word}Sigma"] = support.sci(out[name]["sigma"], 1)
        numbers[f"bud{word}Tol"] = support.sci(out[name]["tolerance"], 1)
    k = pb.LAMBDA.index("b1")
    bright = z["snr"] >= 1.0
    numbers["budBrightShare"] = f"{100 * z['F'][bright, k, k].sum() / z['F'][:, k, k].sum():.0f}"
    numbers["budBrightFraction"] = f"{100 * bright.mean():.0f}"
    support.replace_numbers("bud", numbers)
    print(numbers)
    for name in pb.EXPONENTS:
        print(name, out[name])


if __name__ == "__main__":
    main()
