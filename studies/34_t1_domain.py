"""
Study 34: T1's domain, and whether the training prior covers the populations the data might ask for. (T1.1; lab
notebook A30.)

Two questions, both on the laptop.

**The selection function.** T1's stars are selected on observables (``amortized.domain``): log L in [2.5, 3.7],
T_eff in [3300, 5200] K, G in [8, 13], at least 30 G rows, and the robust scale in G, ŝ_G (the encoder's per-star mixture
fit, an estimate of the signal's rms A), at most 0.1. A selection on the data alone leaves each star's posterior
unchanged; it enters the population fit through p(S | θ, star). 2 × 10⁴ stars of the stream (the calibrated preset, the
whole template prior, an epoch library of 2000 positions) give: how many pass each cut; how well ŝ_G tracks A; and the
amplitude cut's selection function p(S | A), by magnitude and by period (stars whose period exceeds the baseline show
less than their variance).

**The coverage of a law.** The training prior must contain every population the fit may reach, including laws that
deviate from *Kepler*'s. The template ties Δν to ν_c by Δν = c Δν_SR(ν_c), Δν_SR the Stello et al. (2009) relation
calibrated at ν_max of tens of µHz, with log₁₀ c ~ N(μ₀, 0.05²) clipped at ±3σ. A population law anchored at
ν_K = 3 µHz, with free offset b, slope change a and scatter s,

    log₁₀ c ~ N(μ₀ + b + a (log₁₀ ν_c − log₁₀ ν_K), s²),   |b| ≤ Δb, |a| ≤ Δa, s ≤ s_max,

(the hyperprior, deliberately broad: Δb = Δa = s_max = 0.15 dex) reaches deviations that grow with the distance from
the anchor. A first proposal widened the prior with that distance, log₁₀ c ~ N(μ₀, w(ν_c)²), w(ν) = √(s_max² + (Δb +
Δa |log₁₀ ν − log₁₀ ν_K|)²), kept for the record; the prior adopted drops the reference law and draws the orders between
modes, n = ν_c/Δν, broadly (``TemplatePrior``: log₁₀(n − 1) super-Gaussian over the core n ∈ [1.2, 15]). The side
modes' positive frequency, n > 1, is a physical limit c < c_max(ν_c), for the populations too. For the corner
populations of the hyperprior, on a grid of ν_c: the mass each puts outside the training prior's support, and the
importance efficiency 1/∫ p²/π of reweighting a star whose data say nothing (its posterior is the prior) to it.

Figures ac01 (ŝ_G against A; p(S | A) by magnitude and by period) and ac02 (the bands of log₁₀ c the priors and the
populations occupy against ν_c, with the physical limit; the efficiency against ν_c), and the numbers ``dom…``.

Usage: ``python studies/34_t1_domain.py`` (a few minutes).
"""
from __future__ import annotations

import time

import numpy as np
import study_support as support
from scipy.stats import norm

from gaia_asteroseismology.amortized.domain import in_domain, observables
from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
from gaia_asteroseismology.conventions import PER_DAY_PER_MICROHERTZ
from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.stars.selection import T1_BOX
from gaia_asteroseismology.stars.solar_like import large_separation

SEED, N_STARS, CHUNK, N_POSITIONS = 34, 20_000, 1000, 2000
G_BINS = ((8.0, 10.0), (10.0, 11.5), (11.5, 13.0))
P_BINS = ((2.0, 50.0), (50.0, 500.0), (500.0, 1000.0))
A_EDGES = np.logspace(-3, np.log10(0.3), 19)
NU_K = 3.0 * PER_DAY_PER_MICROHERTZ          # the anchor of the population law [d⁻¹]
HYPER = {"db": 0.15, "da": 0.15, "s_max": 0.15}     # deliberately broad (A30)
N_EDGE = 1.1      # laws reaching n < 1.1 (the fundamental mode's regime, Miras: outside T1) are not asked of the prior
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 14}


# --- the selection function ------------------------------------------------------------------------------------------
def draw():
    library = build_epoch_library(N_POSITIONS, np.random.default_rng(SEED), split_seed=2026)
    prior = TemplatePrior()
    stars = []
    for k in range(N_STARS // CHUNK):
        stars += draw_stars(CHUNK, stream_rng(SEED, "train", k), library=library, split="train", prior=prior)[0]
    return stars


def selection(stars) -> dict:
    obs = observables(stars)
    theta = np.stack([s.theta for s in stars])
    log_l = np.log10(obs["L"])
    cuts = {"luminosity": (log_l >= T1_BOX.log_l[0]) & (log_l <= T1_BOX.log_l[1]),
            "temperature": (obs["Teff"] >= T1_BOX.teff[0]) & (obs["Teff"] <= T1_BOX.teff[1]),
            "magnitude": (obs["G"] >= T1_BOX.g[0]) & (obs["G"] <= T1_BOX.g[1]),
            "rows": obs["n_g"] >= T1_BOX.min_rows,
            "amplitude": obs["scale"] <= T1_BOX.max_scale}
    return {"obs": obs, "A": theta[:, 0], "P": 1.0 / theta[:, 1], "cuts": cuts, "keep": in_domain(obs)}


def p_select(sel, mask):
    """p(ŝ_G ≤ s_max | A) among the stars of ``mask`` that pass every other cut, by bins of A."""
    others = np.all([v for k, v in sel["cuts"].items() if k != "amplitude"], axis=0) & mask
    centres, p = [], []
    for lo, hi in zip(A_EDGES[:-1], A_EDGES[1:], strict=True):
        b = others & (sel["A"] >= lo) & (sel["A"] < hi)
        centres.append(np.sqrt(lo * hi))
        p.append(np.mean(sel["cuts"]["amplitude"][b]) if b.sum() >= 10 else np.nan)
    return np.array(centres), np.array(p)


def half_point(a, p):
    """The amplitude where p(S | A) crosses ½ (log interpolation)."""
    ok = np.isfinite(p)
    a, p = a[ok], p[ok]
    k = np.flatnonzero((p[:-1] >= 0.5) & (p[1:] < 0.5))
    if not k.size:
        return np.nan
    i = k[0]
    t = (p[i] - 0.5) / (p[i] - p[i + 1])
    return float(10 ** (np.log10(a[i]) + t * (np.log10(a[i + 1]) - np.log10(a[i]))))


# --- the coverage of the Δν law --------------------------------------------------------------------------------------
NU = np.logspace(np.log10(1 / 1000.0), np.log10(1 / 2.0), 200)          # ν_c [d⁻¹], the training prior's range
LOGC = np.linspace(-2.0, 1.0, 12001)
MU0, SD0 = -0.043, 0.05            # the prior on log₁₀ c until 2026-11-17: around Δν_SR, clipped at ±3σ


def width(nu, h=HYPER):
    d = np.abs(np.log10(nu) - np.log10(NU_K))
    return np.sqrt(h["s_max"] ** 2 + (h["db"] + h["da"] * d) ** 2)


def quantiles(p, q=(0.0015, 0.9985)):
    """The quantiles of a density on ``LOGC``."""
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(LOGC))])
    return np.interp(q, cdf / cdf[-1], LOGC)


def widened_prior(nu):
    """The first proposal, kept for the record: log₁₀ c ~ N(μ₀, w(ν)²), cut at the physical limit."""
    return norm.pdf(LOGC, MU0, width(nu))


def log_c_max(nu):
    """The physical limit: the side modes at positive frequency, c < ν/Δν_SR(ν)."""
    return np.log10(nu / large_separation(nu))


def current_prior(nu):
    lo, hi = MU0 - 3 * SD0, MU0 + 3 * SD0
    p = np.where((LOGC >= lo) & (LOGC <= hi), norm.pdf(LOGC, MU0, SD0), 0.0)
    return p / np.trapezoid(p, LOGC)


def proposed_prior(nu):
    """The training prior in orders (``TemplatePrior``): φ_n = (log₁₀(n − 1) − m)/h ~ e^{−|φ|⁴}, as a density in
    log₁₀ c at ν, with n = ν/(c Δν_SR(ν))."""
    from math import gamma

    from gaia_asteroseismology.simulation.template_prior import orders_coordinate
    m, h = orders_coordinate(TemplatePrior().orders_range)
    log_n = np.log10(nu / large_separation(nu)) - LOGC
    n = 10.0**log_n
    ok = n > 1.0
    u = np.log10(np.where(ok, n - 1.0, 1.0))
    p = np.where(ok, np.exp(-np.abs((u - m) / h) ** 4) / (2 * gamma(1.25) * h) * n / (n - 1.0 + ~ok), 0.0)
    return p / np.trapezoid(p, LOGC)


def _cut(p, nu):
    p = np.where(LOGC < log_c_max(nu), p, 0.0)
    return p / np.trapezoid(p, LOGC)


def corners(h=HYPER):
    """The hyperprior's corner populations (b, a, s), the narrowest scatter included."""
    return [(b, a, s) for b in (-h["db"], h["db"]) for a in (-h["da"], h["da"]) for s in (0.01, h["s_max"])]


def population(nu, b, a, s):
    """A population law at ν, truncated at the physical limit like every population."""
    p = np.where(LOGC < log_c_max(nu), norm.pdf(LOGC, MU0 + b + a * (np.log10(nu) - np.log10(NU_K)), s), 0.0)
    return p / np.trapezoid(p, LOGC)


def coverage(prior_fn, tail: float = 1e-4) -> dict:
    """Per corner population and ν: whether T1 asks it of the prior (its core stays above n = ``N_EDGE``; otherwise
    excluded, NaN), its mass where the prior is zero, and the efficiency 1/∫ q²/π over the central
    1 − 2·``tail`` of it. The far tails are left out: a Gaussian population's tails are heavier than a super-Gaussian
    prior's, so ∫ p²/π over all of it diverges from regions holding a negligible share of the population."""
    outside, eff = [], []
    for b, a, s in corners():
        o, e = [], []
        for nu in NU:
            centre = MU0 + b + a * (np.log10(nu) - np.log10(NU_K))
            if norm.sf(log_c_max(nu) - np.log10(N_EDGE), centre, s) > tail:   # the law's core reaches n < N_EDGE
                o.append(np.nan)
                e.append(np.nan)
                continue
            pi, p = prior_fn(nu), population(nu, b, a, s)
            lo, hi = norm.ppf(tail, centre, s), norm.ppf(1 - tail, centre, s)
            core = (LOGC >= lo) & (LOGC <= hi)
            o.append(float(np.trapezoid(np.where(pi > 0, 0.0, p), LOGC)))
            q = np.where(core & (pi > 0), p, 0.0)
            q = q / np.trapezoid(q, LOGC)
            e.append(1.0 / np.trapezoid(np.where(core & (pi > 0), q**2 / np.where(pi > 0, pi, 1.0), 0.0), LOGC))
        outside.append(o)
        eff.append(e)
    return {"outside": np.array(outside), "efficiency": np.array(eff)}


def excluded_share(cov) -> float:
    return float(np.mean(np.isnan(cov["efficiency"])))


# --- figures and numbers ---------------------------------------------------------------------------------------------
def figure_selection(sel):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        g = sel["obs"]["G"]
        sc = axes[0].scatter(sel["A"], np.maximum(sel["obs"]["scale"], 1e-5), c=g, s=3, cmap="viridis", alpha=0.5)
        axes[0].plot([1e-5, 0.3], [1e-5, 0.3], color="0.3", lw=2, ls="--")
        axes[0].axhline(T1_BOX.max_scale, color=support.COLORS[3], lw=2.5)
        axes[0].set(xscale="log", yscale="log", xlim=(1e-4, 0.3), ylim=(1e-4, 1.0), xlabel="true rms $A$",
                    ylabel=r"robust scale $\hat s_G$")
        fig.colorbar(sc, ax=axes[0], label="G")
        for k, (lo, hi) in enumerate(G_BINS):
            a, p = p_select(sel, (g >= lo) & (g < hi))
            axes[1].plot(a, p, lw=3, marker="o", color=support.COLORS[k], label=f"G {lo:g}--{hi:g}")
        for k, (lo, hi) in enumerate(P_BINS):
            a, p = p_select(sel, (sel["P"] >= lo) & (sel["P"] < hi))
            axes[2].plot(a, p, lw=3, marker="o", color=support.COLORS[k], label=f"P {lo:g}--{hi:g} d")
        for ax in axes[1:]:
            ax.axvline(T1_BOX.max_scale, color="0.5", lw=1.5, ls=":")
            ax.set(xscale="log", ylim=(-0.02, 1.02), xlabel="true rms $A$", ylabel=r"$p(S\mid A)$")
            ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ac01_t1_selection.pdf")
        plt.close(fig)


def figure_coverage(cov_now, cov_new):
    import matplotlib.pyplot as plt
    mu = NU / PER_DAY_PER_MICROHERTZ
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
        ax = axes[0]
        ax.fill_between(mu, MU0 - 3 * SD0, MU0 + 3 * SD0, color=support.COLORS[6], alpha=0.35, label=r"prior today ($\pm3\sigma$, clipped)")
        band = np.array([quantiles(proposed_prior(nu)) for nu in NU])
        ax.plot(mu, band[:, 1], color=support.COLORS[1], lw=3, label=r"in orders $n$: central 99.7\,\%")
        ax.plot(mu, band[:, 0], color=support.COLORS[1], lw=3)
        for b, a, s in corners():
            if s < HYPER["s_max"]:
                continue
            m = MU0 + b + a * (np.log10(NU) - np.log10(NU_K))
            ax.plot(mu, m + 3 * s, color=support.COLORS[0], lw=1.5, ls="--")
            ax.plot(mu, m - 3 * s, color=support.COLORS[0], lw=1.5, ls="--")
        ax.plot([], [], color=support.COLORS[0], lw=1.5, ls="--", label=r"corner populations, $\pm3s$")
        ax.plot(mu, log_c_max(NU), color=support.COLORS[3], lw=3, label=r"side modes at $\nu>0$")
        ax.axvline(NU_K / PER_DAY_PER_MICROHERTZ, color="0.5", lw=1.5, ls=":")
        ax.set(xscale="log", ylim=(-1.5, 0.9), xlabel=r"$\nu_c$ [$\mu$Hz]", ylabel=r"$\log_{10} c$")
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        ax = axes[1]
        broad = [k for k, c in enumerate(corners()) if c[2] > 0.05]
        narrow = [k for k, c in enumerate(corners()) if c[2] < 0.05]
        ax.plot(mu, np.nanmin(cov_new["efficiency"][broad], 0), color=support.COLORS[1], lw=3,
                label=rf"in orders, worst broad population ($s={HYPER['s_max']:g}$)")
        ax.plot(mu, np.nanmin(cov_new["efficiency"][narrow], 0), color=support.COLORS[1], lw=3, ls="--",
                label=r"in orders, worst narrow population ($s=0.01$)")
        ax.plot(mu, 1 - np.nanmax(cov_now["outside"], 0), color=support.COLORS[6], lw=3,
                label="today: worst population's mass inside the prior")
        ax.set(xscale="log", yscale="log", ylim=(1e-3, 1.1), xlabel=r"$\nu_c$ [$\mu$Hz]",
               ylabel="efficiency, or mass inside")
        ax.legend(frameon=False, loc="lower left", fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ac02_t1_coverage.pdf")
        plt.close(fig)


def numbers(sel, cov_now, cov_new) -> dict:
    n = sel["keep"].size
    num = {"domStars": str(n), "domKept": f"{100 * sel['keep'].mean():.1f}"}
    words = {"luminosity": "Luminosity", "temperature": "Temperature", "magnitude": "Magnitude", "rows": "Rows",
             "amplitude": "Amplitude"}
    for k, v in sel["cuts"].items():
        num[f"domPass{words[k]}"] = f"{100 * v.mean():.1f}"
    big = sel["A"] > 0.03
    ratio = sel["obs"]["scale"][big] / sel["A"][big]
    num.update({"domScaleRatio": f"{np.median(ratio):.2f}",
                "domScaleSpread": f"{(np.percentile(ratio, 84) - np.percentile(ratio, 16)) / 2:.2f}"})
    others = np.all([v for k, v in sel["cuts"].items() if k != "amplitude"], axis=0)
    small = others & (sel["A"] < 0.03)
    num["domLossSmall"] = f"{100 * (1 - sel['cuts']['amplitude'][small].mean()):.1f}"
    g_words = ("Bright", "Mid", "Faint")
    for (lo, hi), w in zip(G_BINS, g_words, strict=True):
        a, p = p_select(sel, (sel["obs"]["G"] >= lo) & (sel["obs"]["G"] < hi))
        num[f"domHalf{w}"] = f"{half_point(a, p):.3f}"
    long = sel["P"] >= 500
    a, p = p_select(sel, long)
    num["domHalfLong"] = f"{half_point(a, p):.3f}"
    lowest = 0                                              # ν index at the lowest frequency
    num.update({"domOutsideNowLowest": f"{100 * np.nanmax(cov_now['outside'][:, lowest]):.0f}",
                "domInsideNowLowest": f"{100 * (1 - np.nanmax(cov_now['outside'][:, lowest])):.0f}",
                "domOutsideNowWorst": f"{100 * np.nanmax(cov_now['outside']):.0f}",
                "domEffNowWorst": f"{np.nanmin(cov_now['efficiency']):.3f}",
                "domEffNewWorst": f"{np.nanmin(cov_new['efficiency']):.3f}",
                "domEffNewBroad": f"{np.nanmin(cov_new['efficiency'][[k for k, c in enumerate(corners()) if c[2] > 0.05]]):.2f}",
                "domEffNewNarrow": f"{np.nanmin(cov_new['efficiency'][[k for k, c in enumerate(corners()) if c[2] < 0.05]]):.3f}",
                "domOutsideNewWorst": f"{100 * np.nanmax(cov_new['outside']):.2f}",
                "domExcluded": f"{100 * excluded_share(cov_new):.0f}",
                "domWideWidthLowest": f"{width(NU[0]):.2f}", "domWideWidthAnchor": f"{width(NU_K):.2f}",
                "domWideBeyond": f"{100 * norm.sf(log_c_max(NU[0]), MU0, width(NU[0])):.0f}",
                "domNLo": f"{TemplatePrior().orders_range[0]:g}", "domNHi": f"{TemplatePrior().orders_range[1]:g}",
                "domNLawLowest": f"{NU[0] / large_separation(NU[0]):.2f}",
                "domCmaxLowest": f"{10 ** log_c_max(NU[0]):.2f}", "domHyper": f"{HYPER['db']:g}",
                "domNEdge": f"{N_EDGE:g}"})
    return num


def main():
    support.apply_style()
    t0 = time.time()
    stars = draw()
    sel = selection(stars)
    print(f"{len(stars)} stars drawn and measured in {time.time() - t0:.0f} s")
    cov_now, cov_new = coverage(current_prior), coverage(proposed_prior)
    figure_selection(sel)
    figure_coverage(cov_now, cov_new)
    num = numbers(sel, cov_now, cov_new)
    support.replace_numbers("dom", num)
    for k, v in num.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
