"""
Study 46: the thermometer from first principles: the relations it rests on, what its tests verify, and what its
errors do to the population fit (T1.7; lab notebook A42).

Laptop, about a minute; needs the MARCS grid in data/bc_marcs (``stars.synthetic_photometry``).

  relations    the empirical colour–T_eff relations (Mucciarelli, Bellazzini & Massari 2021; González Hernández &
               Bonifacio 2009) against MARCS synthetic colours, over their calibrated ranges and below. Figure as01.
  degeneracy   how cooling and dust move a K giant and an M giant in two colour planes, and each band's extinction
               coefficient against T_eff. Figure as02.
  posterior    the posterior on (T_eff, A₀) for a K giant and an M giant, with a flat prior on A₀ and with a map's.
               Figure as03.
  calibration  injection and recovery: 300 stars drawn over 3500–5000 K, A₀ 0–2.5, log L 2.5–3.6, with the model's own
               noise (errors, floors, the parallax); the pulls, the (ℓ, τ) covariance's Mahalanobis distance, T_eff's
               error against T_eff, with a flat prior and a map's (0.15 mag). Figure as04.
  population   the stars' (ℓ, τ) error ellipses on the HR diagram; the error of the textbook prediction
               log ν_max = m − ℓ + 3.5 τ + c with and without the (ℓ, τ) correlation; and the attenuation a fit that
               ignored τ's error would suffer on the temperature exponent, for T1's spread in τ. Figure as05.

Numbers ``thm…``.

  metallicity  (T1.17 (c), 2026-11-24; ``--metallicity``, numbers ``thf…``) what assuming solar metallicity does to a
               giant of [Fe/H] −1, −0.5 and +0.3 over 3500–5000 K (A₀ 1, ℓ 3): the shift of the fitted T_eff and A₀ with
               A₀ fitted under a flat prior, under a dust map's (0.15 mag, centred on the truth), and known; and the
               local slope ∂T_eff/∂[Fe/H] that ``fit_star_metallicity`` propagates (flat prior). Figure as06.

Usage:

    python studies/46_thermometer.py
    python studies/46_thermometer.py --metallicity
"""
from __future__ import annotations

import numpy as np
import study_support as support

from gaia_asteroseismology.stars import colour_temperature as ct
from gaia_asteroseismology.stars import thermometer as th
from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry

DR3 = {"photometric_system": "Gaia DR3", "zero_point_applied": True}   # synthetic stars: no zero point
BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
       "axes.titlesize": 16}
ERRS = {"G": 0.003, "BP": 0.005, "RP": 0.004, "J": 0.025, "H": 0.03, "Ks": 0.025}
PLX, PLX_ERR = 0.4, 0.02                  # mas: 2.5 kpc, a 5 % parallax
MAP_SD = 0.15
STARS = {"K giant": (4500.0, 1.0, 3.0), "M giant": (3650.0, 1.0, 3.4)}    # T_eff, A₀, ℓ
TAU_SPREAD_T1 = (3500.0, 5000.0)          # T1's range of T_eff, for the attenuation


def fig_relations(sp, path):
    import matplotlib.pyplot as plt
    t = np.linspace(3000, 5600, 300)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        for ax, name, (a, b) in zip(axes, ("G-Ks", "BP-RP", "J-Ks"), (("G", "Ks"), ("BP", "RP"), ("J", "Ks")),
                                    strict=True):
            rel = ct.GIANTS[name]
            c = ct.colour_of_teff(rel, t, 0.0)
            inside = (c >= rel.colour_range[0]) & (c <= rel.colour_range[1])
            ax.plot(c[inside], t[inside], color="k", lw=3, label="empirical (IRFM)")
            ax.plot(c[~inside], t[~inside], color="k", lw=2, ls=":", label="extrapolated")
            for logg, style in ((0.5, "-"), (1.5, "--")):
                ax.plot(sp.colour(a, b, t, logg, 0.0), t, color="#D62728", lw=2, ls=style,
                        label=f"MARCS, log g = {logg}")
            ax.set(xlabel=f"$({a.replace('Ks', 'K_s')}-{b.replace('Ks', 'K_s')})_0$ [mag]",
                   ylabel=r"$T_{\rm eff}$ [K]",
                   title="Mucciarelli et al. 2021" if rel.form == "mbm21" else r"Gonz\'alez Hern\'andez \& Bonifacio 2009")
        axes[0].legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_degeneracy(sp, path):
    """Left: G − K_s against J − K_s; arrows for cooling by 300 K and for A₀ = 1 mag, from a K and an M giant. Right:
    A_x / A₀ against T_eff."""
    import matplotlib.pyplot as plt
    out = {}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
        ax = axes[0]
        t = np.linspace(3300, 5200, 100)
        ax.plot(sp.colour("J", "Ks", t, 1.0, 0.0), sp.colour("G", "Ks", t, 1.0, 0.0), color="0.6", lw=2,
                label="giants, no dust")
        for label, (t0, _, _) in STARS.items():
            x0, y0 = sp.colour("J", "Ks", t0, 1.0, 0.0), sp.colour("G", "Ks", t0, 1.0, 0.0)
            xc, yc = sp.colour("J", "Ks", t0 - 300, 1.0, 0.0), sp.colour("G", "Ks", t0 - 300, 1.0, 0.0)
            e = 1.0 / 3.1
            xd, yd = sp.colour("J", "Ks", t0, 1.0, 0.0, e), sp.colour("G", "Ks", t0, 1.0, 0.0, e)
            ax.annotate("", (xc, yc), (x0, y0), arrowprops=dict(color="#1F77B4", lw=3, arrowstyle="->"))
            ax.annotate("", (xd, yd), (x0, y0), arrowprops=dict(color="#D62728", lw=3, arrowstyle="->"))
            ax.plot(x0, y0, "ko", ms=8)
            ax.text(x0 - 0.05, y0 + 0.12, label, ha="right")
            ang = np.degrees(np.arctan2(yc - y0, xc - x0) - np.arctan2(yd - y0, xd - x0))
            out[label] = float(abs(ang))
        ax.plot([], [], color="#1F77B4", lw=3, label="cooler by 300 K")
        ax.plot([], [], color="#D62728", lw=3, label=r"$A_0=1$ mag")
        ax.set(xlabel=r"$J-K_s$ [mag]", ylabel=r"$G-K_s$ [mag]")
        ax.legend(frameon=False, loc="lower right")
        ax = axes[1]
        for b, color in (("BP", "#1F77B4"), ("G", "#2CA02C"), ("RP", "#D62728"), ("J", "#9467BD"), ("H", "#8C564B"),
                         ("Ks", "k")):
            ax.plot(t, sp.extinction(b, t, 1.0, 0.0, 1 / 3.1), color=color, lw=2.5, label=b.replace("Ks", "$K_s$"))
        ax.set(xlabel=r"$T_{\rm eff}$ [K]", ylabel=r"$A_x/A_0$", yscale="log")
        ax.legend(frameon=False, ncol=2, loc="center right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return out


def fig_posterior(model, path):
    import matplotlib.pyplot as plt
    out = {}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
        for ax, (label, (t0, a0, ell)) in zip(axes, STARS.items(), strict=True):
            mags = th.synthetic_star(model, t0, a0, ell, PLX)
            logg = float(np.clip(th.LOGG_SUN + np.log10(th.MASS) + 4 * np.log10(t0 / th.TEFF_SUN) - ell, -0.5, 3))
            logg = round(logg * 4) / 4
            for prior, color, name in ((th.ExtinctionPrior(), "#D62728", "flat prior on $A_0$"),
                                       (th.ExtinctionPrior(a0, MAP_SD), "k", f"map, {MAP_SD} mag")):
                p = th.posterior_grid(model, mags, ERRS, logg, prior, photometric_system="Gaia DR3")
                top = np.sort(p.ravel())[::-1]
                level = top[np.searchsorted(np.cumsum(top), 0.68)]
                ax.contour(model.a0, model.teff, p, levels=[level], colors=color, linewidths=2.5)
                ax.plot([], [], color=color, lw=2.5, label=name)
                T, A = np.meshgrid(model.teff, model.a0, indexing="ij")
                mt, ma = np.sum(p * T), np.sum(p * A)
                sd = float(np.sqrt(np.sum(p * (T - mt) ** 2)))
                tag = "flat" if prior.mean is None else "map"
                out[(label, tag)] = sd
                if tag == "flat":                                # along the degeneracy: dT/dA₀ of the posterior
                    out[(label, "slope")] = float(np.sum(p * (T - mt) * (A - ma)) / np.sum(p * (A - ma) ** 2))
            ax.plot(a0, t0, "*", color="#FF7F0E", ms=18, mec="k")
            ax.set(xlabel=r"$A_0$ [mag]", ylabel=r"$T_{\rm eff}$ [K]", title=f"{label}: 68" + r"\,\%" + " region",
                   xlim=(0, 2.6), ylim=(t0 - 700, t0 + 900))
            ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return out


def calibration(model, n=300, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for name, sd in (("flat", None), ("map", MAP_SD)):
        rows = []
        for _ in range(n):
            T, A, ell = rng.uniform(3500, 5000), rng.uniform(0, 2.5), rng.uniform(2.5, 3.6)
            floors = {b: float(v) for b, v in th.floors(T).items()}
            mags = th.synthetic_star(model, T, A, ell, PLX, errs={b: np.hypot(ERRS[b], floors[b]) for b in ERRS},
                                     rng=rng)
            prior = th.ExtinctionPrior() if sd is None else th.ExtinctionPrior(max(0.0, A + sd * rng.normal()), sd)
            f = th.fit_star(model, mags, ERRS, PLX + PLX_ERR * rng.normal(), PLX_ERR, prior=prior, **DR3)
            z = np.array([f.ell - ell, f.tau - np.log10(T)])
            rows.append({"T": T, "A": A, "ell": ell, "fit": f, "maha": float(z @ np.linalg.solve(f.cov, z)),
                         "pT": (f.teff - T) / f.teff_sd, "pA": (f.a0 - A) / f.a0_sd,
                         "pL": (f.ell - ell) / np.sqrt(f.cov[0, 0])})
        out[name] = rows
    return out


def fig_calibration(cal, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        x = np.linspace(-4, 4, 200)
        ax = axes[0]
        for name, color in (("flat", "#D62728"), ("map", "k")):
            pulls = np.concatenate([[r["pT"], r["pA"], r["pL"]] for r in cal[name]])
            ax.hist(pulls, bins=np.linspace(-4, 4, 33), density=True, histtype="step", lw=2.5, color=color,
                    label=f"{name} prior")
        ax.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), color="0.5", lw=2, ls=":", label="N(0, 1)")
        ax.set(xlabel=r"pull of $T_{\rm eff}$, $A_0$, $\ell$", ylabel="density")
        ax.legend(frameon=False, loc="upper left")
        ax = axes[1]
        q = np.linspace(0, 14, 200)
        for name, color in (("flat", "#D62728"), ("map", "k")):
            ax.hist([r["maha"] for r in cal[name]], bins=np.linspace(0, 14, 29), density=True, histtype="step", lw=2.5,
                    color=color)
        ax.plot(q, 0.5 * np.exp(-q / 2), color="0.5", lw=2, ls=":", label=r"$\chi^2_2$")
        ax.set(xlabel=r"$(\ell,\tau)$ Mahalanobis distance$^2$", ylabel="density", yscale="log", ylim=(1e-3, 1))
        ax.legend(frameon=False)
        ax = axes[2]
        for name, color in (("flat", "#D62728"), ("map", "k")):
            ax.semilogy([r["T"] for r in cal[name]], [r["fit"].teff_sd for r in cal[name]], "o", color=color, ms=4,
                        alpha=0.6, label=f"{name} prior")
        ax.set(xlabel=r"true $T_{\rm eff}$ [K]", ylabel=r"error of $T_{\rm eff}$ [K]")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def population(cal):
    """The map prior's fits: σ_ℓ, σ_τ, their correlation; the error of −ℓ + 3.5 τ with and without the correlation;
    the attenuation of the temperature exponent for T1's spread in τ if τ's error were ignored."""
    fits = [r["fit"] for r in cal["map"]]
    s_l = np.array([np.sqrt(f.cov[0, 0]) for f in fits])
    s_t = np.array([np.sqrt(f.cov[1, 1]) for f in fits])
    rho = np.array([f.cov[0, 1] / np.sqrt(f.cov[0, 0] * f.cov[1, 1]) for f in fits])
    a = np.array([-1.0, 3.5])
    with_corr = np.array([np.sqrt(a @ f.cov @ a) for f in fits])
    without = np.array([np.sqrt(f.cov[0, 0] + 3.5**2 * f.cov[1, 1]) for f in fits])
    tau = np.log10(np.random.default_rng(0).uniform(*TAU_SPREAD_T1, 100_000))
    var_pop = np.var(tau)
    atten = var_pop / (var_pop + np.median(s_t) ** 2)
    s_t_flat = np.median([np.sqrt(r["fit"].cov[1, 1]) for r in cal["flat"]])
    return {"s_l": s_l, "s_t": s_t, "rho": rho, "with": with_corr, "without": without, "atten": atten,
            "atten_flat": var_pop / (var_pop + s_t_flat**2), "s_t_flat": s_t_flat, "tau_sd": np.sqrt(var_pop)}


def kelvin_ticks(ax, ticks=(2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000)):
    """An HR diagram's x axis in log10 T_eff coordinates, ticked and labelled in kelvin (log spacing, kelvin labels)."""
    from matplotlib.ticker import FixedLocator, NullLocator
    lo, hi = sorted(ax.get_xlim())
    ax.xaxis.set_major_locator(FixedLocator([np.log10(t) for t in ticks if lo <= np.log10(t) <= hi]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{10**v:.0f}")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Effective temperature $T_{\rm eff}$ [K]")


def fig_population(cal, pop, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    rows = cal["map"]
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        ax = axes[0]
        for r in rows[::6]:
            f = r["fit"]
            w, v = np.linalg.eigh(f.cov)
            ang = np.degrees(np.arctan2(v[0, 1], v[1, 1]))
            ax.add_patch(Ellipse((f.tau, f.ell), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=-ang, fill=False,
                                 lw=1.5, color="k"))
            ax.plot(np.log10(r["T"]), r["ell"], ".", color="#D62728", ms=6)
        ax.set(ylabel=r"$\ell=\log_{10}L/L_\odot$", xlim=(3.75, 3.5), title=r"1$\sigma$ ellipses (map prior)")
        kelvin_ticks(ax)
        ax = axes[1]
        ax.hist(pop["without"], bins=30, histtype="step", lw=2.5, color="#D62728", label="correlation ignored")
        ax.hist(pop["with"], bins=30, histtype="step", lw=2.5, color="k", label="with the covariance")
        ax.set(xlabel=r"error of $-\ell+3.5\,\tau$ [dex]", ylabel="stars")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


FEH_CASES = (-1.0, -0.5, 0.3)
TEFF_STEPS = np.arange(3500.0, 5000.0 + 1, 250.0)


def metallicity_effect(model):
    """Per (T_eff, [Fe/H]): the fit's T_eff and A₀ shifts when solar is assumed, and ∂T_eff/∂[Fe/H] at the truth."""
    out = []
    for feh in FEH_CASES:
        for T in TEFF_STEPS:
            mags = th.synthetic_star(model, T, 1.0, 3.0, PLX, feh=feh)
            solar = th.fit_star(model, mags, ERRS, PLX, PLX_ERR, feh=0.0, **DR3)
            right = th.fit_star_metallicity(model, mags, ERRS, PLX, PLX_ERR, feh=feh, feh_err=0.1, **DR3)
            known = th.ExtinctionPrior(1.0, 0.01)                         # A₀ held at the truth: the colours alone
            solar_k = th.fit_star(model, mags, ERRS, PLX, PLX_ERR, prior=known, feh=0.0, **DR3)
            right_k = th.fit_star(model, mags, ERRS, PLX, PLX_ERR, prior=known, feh=feh, **DR3)
            dust = th.ExtinctionPrior(1.0, MAP_SD)                         # a dust map's prior, centred on the truth
            solar_m = th.fit_star(model, mags, ERRS, PLX, PLX_ERR, prior=dust, feh=0.0, **DR3)
            right_mm = th.fit_star_metallicity(model, mags, ERRS, PLX, PLX_ERR, feh=feh, feh_err=0.1, prior=dust, **DR3)
            right_m = right_mm.fit
            out.append({"feh": feh, "T": T, "dT": solar.teff - right.fit.teff, "dA": solar.a0 - right.fit.a0,
                        "dT_known": solar_k.teff - right_k.teff, "dT_map": solar_m.teff - right_m.teff,
                        "dA_map": solar_m.a0 - right_m.a0, "chi2": solar.chi2, "chi2_known": solar_k.chi2,
                        "slope": float(right.fit.teff * np.log(10) * right.jacobian[1]),
                        "slope_map": float(right_m.teff * np.log(10) * right_mm.jacobian[1])})
    return out


def fig_metallicity(rows, path):
    """as06: ΔT_eff (solar assumed less right) against T_eff, with A₀ fitted under a flat prior, under a dust map's
    prior (0.15 mag), and known."""
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharex=True, sharey=True)
        for feh, colour in zip(FEH_CASES, ("tab:blue", "tab:green", "tab:red"), strict=True):
            r = [x for x in rows if x["feh"] == feh]
            for a, key in zip(axes, ("dT", "dT_map", "dT_known"), strict=True):
                a.plot([x["T"] for x in r], [x[key] for x in r], "o-", color=colour, ms=7,
                       label=rf"[Fe/H] $= {feh:+.1f}$")
        titles = (r"$A_0$ fitted, flat prior", rf"$A_0$ fitted, a map's prior ($\pm{MAP_SD}$)", r"$A_0$ known")
        for a, title in zip(axes, titles, strict=True):
            a.axhline(0, color="k", lw=0.8)
            a.set(xlabel=r"True $T_{\rm eff}$ [K]", title=title)
        axes[0].set_ylabel(r"$T_{\rm eff}$ with solar assumed $-$ right [K]")
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


def metallicity_main():
    support.apply_style()
    model = th.PhotometricModel(SyntheticPhotometry())
    rows = metallicity_effect(model)
    fig_metallicity(rows, support.FIGURES / "as06_metallicity.pdf")
    pick = lambda feh, T, k: next(x[k] for x in rows if x["feh"] == feh and x["T"] == T)   # noqa: E731
    slopes = np.array([x["slope"] for x in rows])
    slopes_map = np.array([x["slope_map"] for x in rows])
    numbers = {"thfSlopeMedian": f"{np.median(np.abs(slopes)):.0f}",
               "thfSlopeMax": f"{np.max(np.abs(slopes)):.0f}",
               "thfSlopeMapMedian": f"{np.median(np.abs(slopes_map)):.0f}",
               "thfSlopeMapMax": f"{np.max(np.abs(slopes_map)):.0f}",
               "thfHalfCool": f"{pick(-0.5, 3750.0, 'dT'):+.0f}", "thfHalfWarm": f"{pick(-0.5, 4500.0, 'dT'):+.0f}",
               "thfOneCool": f"{pick(-1.0, 3750.0, 'dT'):+.0f}", "thfOneWarm": f"{pick(-1.0, 4500.0, 'dT'):+.0f}",
               "thfRichWarm": f"{pick(0.3, 4500.0, 'dT'):+.0f}",
               "thfHalfA": f"{pick(-0.5, 4500.0, 'dA'):+.2f}", "thfOneA": f"{pick(-1.0, 4500.0, 'dA'):+.2f}",
               "thfHalfKnownWarm": f"{pick(-0.5, 4500.0, 'dT_known'):+.0f}",
               "thfOneKnownWarm": f"{pick(-1.0, 4500.0, 'dT_known'):+.0f}",
               "thfHalfKnownCool": f"{pick(-0.5, 3750.0, 'dT_known'):+.0f}",
               "thfHalfMapWarm": f"{pick(-0.5, 4500.0, 'dT_map'):+.0f}",
               "thfOneMapWarm": f"{pick(-1.0, 4500.0, 'dT_map'):+.0f}",
               "thfRichMapWarm": f"{pick(0.3, 4500.0, 'dT_map'):+.0f}",
               "thfOneMapA": f"{pick(-1.0, 4500.0, 'dA_map'):+.2f}",
               "thfMapMax": f"{max(abs(x['dT_map']) for x in rows):.0f}",
               "thfOneChi": f"{pick(-1.0, 4500.0, 'chi2'):.1f}", "thfOneChiKnown": f"{pick(-1.0, 4500.0, 'chi2_known'):.1f}"}
    support.replace_numbers("thf", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


def main():
    support.apply_style()
    sp = SyntheticPhotometry()
    model = th.PhotometricModel(sp)
    fig_relations(sp, support.FIGURES / "as01_relations.pdf")
    fig_degeneracy(sp, support.FIGURES / "as02_degeneracy.pdf")
    post = fig_posterior(model, support.FIGURES / "as03_posterior.pdf")
    cal = calibration(model)
    fig_calibration(cal, support.FIGURES / "as04_calibration.pdf")
    pop = population(cal)
    fig_population(cal, pop, support.FIGURES / "as05_population.pdf")
    f = lambda v, d=2: f"{v:.{d}f}"                                       # noqa: E731
    numbers = {"thmSlopeK": f(post[("K giant", "slope")], 0), "thmSlopeM": f(post[("M giant", "slope")], 0),
               "thmPostKFlat": f(post[("K giant", "flat")], 0), "thmPostKMap": f(post[("K giant", "map")], 0),
               "thmPostMFlat": f(post[("M giant", "flat")], 0), "thmPostMMap": f(post[("M giant", "map")], 0),
               "thmMapSd": f(MAP_SD), "thmStars": str(len(cal["map"])), "thmPlxPct": f(100 * PLX_ERR / PLX, 0)}
    for name, word in (("flat", "Flat"), ("map", "Map")):
        rows = cal[name]
        for key, w in (("pT", "T"), ("pA", "A"), ("pL", "L")):
            v = np.array([r[key] for r in rows])
            numbers[f"thm{word}Pull{w}Mean"] = f(v.mean())
            numbers[f"thm{word}Pull{w}Sd"] = f(v.std())
        m = np.array([r["maha"] for r in rows])
        numbers[f"thm{word}Maha"] = f(m.mean())
        numbers[f"thm{word}MahaTail"] = f(100 * np.mean(m > 5.99), 1)
        cool = np.array([r["T"] < 4000 for r in rows])
        sd = np.array([r["fit"].teff_sd for r in rows])
        numbers[f"thm{word}SdCool"] = f(np.median(sd[cool]), 0)
        numbers[f"thm{word}SdWarm"] = f(np.median(sd[~cool]), 0)
    numbers.update({"thmSigL": f(np.median(pop["s_l"]), 3), "thmSigT": f(np.median(pop["s_t"]), 3),
                    "thmRho": f(np.median(pop["rho"])), "thmNuWith": f(np.median(pop["with"]), 3),
                    "thmNuWithout": f(np.median(pop["without"]), 3), "thmAtten": f(pop["atten"], 2),
                    "thmTauSpread": f(pop["tau_sd"], 3), "thmAttenFlat": f(pop["atten_flat"], 2),
                    "thmSigTFlat": f(pop["s_t_flat"], 3)})
    support.replace_numbers("thm", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))


if __name__ == "__main__":
    import sys
    metallicity_main() if "--metallicity" in sys.argv else main()
