"""
Step 14: figures of the science-case note (notes/science_case.tex).

  h01  the giant branches in the HR diagram: RGB, red clump, early AGB, TP-AGB, the RGB tip, Miras and
       carbon stars. SCHEMATIC: tracks sketched by hand from typical values for a 1 and a 2.5 M_sun star
       of solar metallicity (no stellar-evolution code is run); positions are indicative only.
  h02  where our simulated stars sit: the default population model's draws (log L, log Teff), coloured
       by nu_max, with lines of constant nu_max from the scaling relation
       nu_max = nu_max,sun (M/M_sun) (L/L_sun)^-1 (Teff/Teff_sun)^3.5 at the mean mass; the RGB tip.
  h03  period-luminosity sequences of luminous red giants (Wood et al. 1999; Soszynski et al.),
       SCHEMATIC: parallel bands at indicative offsets, labelled by their usual names and pulsation types,
       with the period range our nu_max prior spans.

No cache; seconds.
"""
import matplotlib.pyplot as plt
import numpy as np
from study_support import COLORS, FIGURES, apply_style

from gaia_asteroseismology.conventions import per_day_to_microhertz
from gaia_asteroseismology.population_inference.population_model import default_population
from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN

LOG_L_TIP = 3.4          # the RGB tip, M_bol ~ -3.6 (indicative)
PHASE_COLORS = {"RGB": COLORS[0], "red clump": COLORS[1], "early AGB": COLORS[4],
                "TP-AGB": COLORS[3], "core He burning": COLORS[1]}


def track(points, n=60):
    """A smooth curve through hand-placed (log Teff, log L) points."""
    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0, s[-1], n)
    return np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])


def giant_branches(ax):
    """h01: schematic tracks (module docstring)."""
    one = {"RGB": [(3.70, 0.6), (3.68, 1.2), (3.65, 2.0), (3.60, 2.8), (3.545, 3.4)],
           "red clump": [(3.672, 1.70), (3.676, 1.72)],
           "early AGB": [(3.672, 1.75), (3.655, 2.3), (3.62, 2.9), (3.575, 3.3)],
           "TP-AGB": [(3.575, 3.3), (3.54, 3.55), (3.50, 3.75)]}
    two = {"RGB": [(3.72, 1.4), (3.69, 1.8), (3.66, 2.2)],
           "core He burning": [(3.69, 2.15), (3.71, 2.2), (3.69, 2.25)],
           "early AGB": [(3.69, 2.3), (3.64, 2.9), (3.60, 3.4)],
           "TP-AGB": [(3.60, 3.4), (3.54, 3.8), (3.47, 4.05)]}
    for label, (tr, ls, lw) in {r"$1\,M_\odot$": (one, "-", 2.4), r"$2.5\,M_\odot$": (two, "--", 1.8)}.items():
        for phase, pts in tr.items():
            x, y = track(pts)
            ax.plot(x, y, ls=ls, lw=lw, color=PHASE_COLORS[phase])
        ax.plot([], [], "k", ls=ls, lw=lw, label=f"{label} (schematic)")
    ax.plot([3.672], [1.71], "o", ms=9, color=PHASE_COLORS["red clump"])
    ax.annotate("", xy=(3.672, 1.71), xytext=(3.545, 3.4),
                arrowprops=dict(arrowstyle="->", color="0.5", ls=":", lw=1))
    ax.text(3.585, 2.45, "helium flash", color="0.4", fontsize=9, rotation=-62)
    ax.axhline(LOG_L_TIP, color="k", lw=0.8, ls=":")
    ax.text(3.83, LOG_L_TIP + 0.04, "tip of the RGB", fontsize=9)
    ax.fill_between([3.38, 3.52], 3.45, 4.1, color=PHASE_COLORS["TP-AGB"], alpha=0.12, lw=0)
    ax.text(3.395, 4.12, "Miras", fontsize=9, color=PHASE_COLORS["TP-AGB"])
    ax.fill_between([3.42, 3.50], 3.55, 4.05, color="k", alpha=0.06, hatch="//", lw=0)
    ax.text(3.43, 3.42, "C stars", fontsize=8, color="0.3")
    ax.annotate("superwind, dust:\nfades in the optical", xy=(3.45, 3.95), xytext=(3.42, 2.9),
                fontsize=8, color="0.3", arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
    ax.annotate("to post-AGB", xy=(3.80, 4.0), xytext=(3.66, 4.12), fontsize=8, color="0.4",
                arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
    for phase, (x, y) in {"RGB": (3.66, 1.35), "red clump": (3.665, 1.55), "early AGB": (3.635, 2.75),
                          "TP-AGB": (3.585, 3.75)}.items():
        ax.text(x, y, phase, color=PHASE_COLORS[phase], fontsize=10, ha="right" if phase != "red clump"
                else "left")
    ax.text(3.725, 2.12, "core He burning\n(no flash)", fontsize=7, color=PHASE_COLORS["core He burning"],
            ha="right")
    ax.set_xlim(3.85, 3.28)
    ax.set_ylim(0.5, 4.3)
    kelvin_ticks(ax)
    ax.set_box_aspect(1)                       # square, as every HR diagram (plot_style.hr_axes)
    ax.set_ylabel(r"$\log_{10} L/L_\odot$")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title("the giant branches (schematic)")


def kelvin_ticks(ax, ticks=(2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 7000)):
    """An HR diagram's x axis in log10 T_eff coordinates, ticked and labelled in kelvin (log spacing, kelvin labels)."""
    from matplotlib.ticker import FixedLocator, NullLocator
    lo, hi = sorted(ax.get_xlim())
    ax.xaxis.set_major_locator(FixedLocator([np.log10(t) for t in ticks if lo <= np.log10(t) <= hi]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{10**v:.0f}")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Effective temperature $T_{\rm eff}$ [K]")


def numax_on_hrd(ax):
    """h02: the population model's stars and lines of constant nu_max (module docstring)."""
    pop = default_population()
    s = pop.sample(6000, np.random.default_rng(14))
    log_t = s["tau"] + LOG_TEFF_SUN
    nu = per_day_to_microhertz(s["numax"])
    sc = ax.scatter(log_t, s["l"], c=np.log10(nu), s=3, cmap="viridis", rasterized=True)
    plt.colorbar(sc, ax=ax, label=r"$\log_{10}\nu_{\max}$ [$\mu$Hz] of the simulated stars")
    # nu_max = nu_max,sun * M * L^-1 * (T/Tsun)^3.5, at the mean mass
    t = np.linspace(3.45, 3.75, 50)
    m = 10**pop.hyper.mu_M
    for target in (0.01, 0.1, 1.0, 10.0, 100.0):
        log_l = np.log10(3090.0 / target) + np.log10(m) + 3.5 * (t - LOG_TEFF_SUN)
        ax.plot(t, log_l, color="0.4", lw=0.8, ls="--")
        k = 12
        if 0.5 < log_l[k] < 4.4:
            ax.text(t[k], log_l[k] + 0.06, rf"{target:g} $\mu$Hz", fontsize=8, color="0.3", rotation=-35)
    ax.axhline(LOG_L_TIP, color="k", lw=0.8, ls=":")
    ax.text(3.74, LOG_L_TIP + 0.04, "tip of the RGB", fontsize=9)
    ax.set_xlim(3.75, 3.45)
    ax.set_ylim(0.5, 4.5)
    kelvin_ticks(ax)
    ax.set_box_aspect(1)
    ax.set_ylabel(r"$\log_{10} L/L_\odot$")
    ax.set_title(r"our simulated sample and lines of constant $\nu_{\max}$")


def pl_sequences(ax):
    """h03: schematic period-luminosity sequences (module docstring)."""
    # indicative period at the RGB tip [d] for each sequence; L ∝ P^1.4 (M_K ∝ −3.5 log P)
    seqs = {"A'": (15, "OSARG, high overtone"), "A": (25, "OSARG / SR, overtone"),
            "B": (45, "SR, first overtone"), "C'": (80, "SR"),
            "C": (180, "Miras, fundamental"), "D": (500, "long secondary periods")}
    log_l = np.linspace(2.6, 4.2, 30)
    for k, (name, (p_tip, kind)) in enumerate(seqs.items()):
        log_p = np.log10(p_tip) + (log_l - LOG_L_TIP) / 1.4
        color = COLORS[k % len(COLORS)]
        ax.fill_betweenx(log_l, log_p - 0.07, log_p + 0.07, color=color, alpha=0.35, lw=0)
        ax.text(log_p[-1] + 0.02, 4.22, name, color=color, fontsize=11, ha="center")
        ax.text(log_p[3] + 0.09, log_l[3], kind, color=color, fontsize=8, rotation=58, va="bottom")
    ax.axhline(LOG_L_TIP, color="k", lw=0.8, ls=":")
    ax.text(0.33, LOG_L_TIP + 0.03, "tip of the RGB", fontsize=9)
    ax.text(0.33, LOG_L_TIP - 0.12, "below: RGB and AGB stars on slightly offset sequences", fontsize=8,
            color="0.3")
    period_lo, period_hi = 1 / (4.6 * 0.0864), 1 / (0.03 * 0.0864)
    ax.axvspan(np.log10(period_lo), np.log10(period_hi), color="0.85", zorder=0)
    ax.text(np.log10(period_lo) + 0.05, 2.45, r"$1/\nu_{\max}$ of our prior", fontsize=8, color="0.3")
    ax.set_xlim(0.3, 3.6)
    ax.set_ylim(2.35, 4.4)
    ax.set_xlabel(r"$\log_{10} P$ [d]")
    ax.set_ylabel(r"$\log_{10} L/L_\odot$")
    ax.set_title("period-luminosity sequences (schematic)")


def main():
    apply_style()
    for name, fn, size in (("h01_giant_branches", giant_branches, (8, 8)),
                           ("h02_numax_on_hrd", numax_on_hrd, (8, 6.9)),
                           ("h03_pl_sequences", pl_sequences, (8, 6.0))):
        fig, ax = plt.subplots(figsize=size)
        fn(ax)
        fig.tight_layout()
        fig.savefig(FIGURES / f"{name}.pdf")
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
