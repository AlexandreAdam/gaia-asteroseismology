"""
Study 25: the training stream as the network sees it, and Gaia's sampling as a training distribution (M10.4; lab
notebook A26).

On the laptop, at the held-out run's split (split seed 2026, lunes 36° wide):

  prior     the training prior and the stream's other draws, as a table (``notes/tables/stream_prior.tex``)
  stars     6000 training stars from the stream (``amortized.stream.draw_stars``), the examples of figure r01 chosen
            among them by length and signal
  sampling  an epoch library of 20 000 positions: transits per position against ecliptic latitude; rows per star;
            the share of training draws by number of transits, as the sky gives it and flattened in log transits
            (positions weighted by the inverse of their density in log transits, the option of A26)

Writes figures r01 (example light curves) and r02 (Gaia's sampling as a training distribution), the table, and the
numbers ``ts…``.

Usage: ``python studies/25_training_stream.py`` (about 1 min).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.encoder import EncoderConfig
from gaia_asteroseismology.amortized.parameters import ParameterSpace
from gaia_asteroseismology.amortized.stream import CONTEXT, PARAMS, draw_stars, stream_rng
from gaia_asteroseismology.amortized.trainer import Training
from gaia_asteroseismology.conventions import per_day_to_microhertz
from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
from gaia_asteroseismology.simulation.gaia_dr4 import DEFAULT_TRANSIT_LOSS
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig

SPLIT_SEED, N_POSITIONS, SEED, N_STARS = 2026, 20_000, 25, 6000
N_BINS = 16
BAND_COLORS = {0: support.COLORS[1], 1: support.COLORS[0], 2: support.COLORS[3]}
BAND_NAMES = {0: "G", 1: "BP", 2: "RP"}


def build():
    library = build_epoch_library(N_POSITIONS, np.random.default_rng(SEED), split_seed=SPLIT_SEED)
    stars = draw_stars(N_STARS, stream_rng(SEED, "train", 0), library=library, split="train")[0]
    return library, stars


# ------------------------------------------------------------------------------------------------ the prior

def prior_table():
    p, cfg = TemplatePrior(), ChallengeConfig()
    space = ParameterSpace.from_prior(PARAMS)
    nu_lo, nu_hi = 1 / p.period_range[1], 1 / p.period_range[0]
    mu, sd = p.log10_dnu_factor
    rows = [
        (r"amplitude $A$ (rms, relative flux)", r"log-uniform", rf"${support.sci(p.amplitude_range[0], 0)}$ to "
         rf"${p.amplitude_range[1]:g}$", r"$(\log_{10}A-m_A)/h_A$"),
        (r"frequency $\nu_c=1/P$", r"$\log P$ uniform",
         rf"$P$ = {p.period_range[0]:g}--{p.period_range[1]:g}\,d "
         rf"({per_day_to_microhertz(nu_lo):.3f}--{per_day_to_microhertz(nu_hi):.2f}\,$\mu$Hz)",
         r"$(\log_{10}\nu_c-m_\nu)/h_\nu$"),
        (r"linewidth $\Gamma=\nu_c/Q$", r"$\log Q$ uniform", rf"$Q$ = {p.q_range[0]:g} to ${support.sci(p.q_range[1], 0)}$",
         r"$(\log_{10}Q-m_Q)/h_Q$"),
        (r"shape $s$", r"uniform", rf"{p.shape_range[0]:g} to {p.shape_range[1]:g}", r"$\mathrm{logit}(s)/1.8$"),
        (r"$\Delta\nu$ factor $c$", r"$\log_{10}c$ normal, clipped at $3\sigma$",
         rf"$\mu={mu:g}$, $\sigma={sd:g}$", r"$(\log_{10}c-\mu)/3\sigma$"),
        (r"\midrule mean magnitude $G$", r"uniform", rf"{cfg.g_range[0]:g} to {cfg.g_range[1]:g}", r"context"),
        (r"sky position", r"uniform on the sky (in $\lambda$ and $\sin\beta$)", r"the train split, 80\% of the sky",
         r"context; sets the epochs"),
        (r"transit loss", r"each transit kept with probability $1-\ell$", rf"$\ell={DEFAULT_TRANSIT_LOSS:g}$", "--"),
    ]
    lines = [r"\begin{tabularx}{\textwidth}{l l l X}", r"\toprule",
             r"draw & distribution & range & what the network gets \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (support.TABLES / "stream_prior.tex").write_text("\n".join(lines) + "\n")
    assert space.names == PARAMS


# ------------------------------------------------------------------------------------------------ the stars

def snr(s):
    """A / σ per row: the star's amplitude against its median per-row error."""
    return s.theta[0] / np.median(s.values[:, 1])


def examples(stars):
    """Six stars: short, typical and long light curves with a clear signal; red noise; a near-coherent mode; a signal
    below the noise."""
    rows = np.array([s.n_rows for s in stars])
    q = np.array([s.theta[1] / s.theta[2] for s in stars])
    r = np.array([snr(s) for s in stars])
    p5, p50, p99 = np.percentile(rows, [5, 50, 99])
    clear = (r > 3) & (q > 1) & (q < 1000)
    picks = [
        ("short", clear & (rows <= p5)),
        ("typical", clear & (np.abs(rows - p50) < 15)),
        ("long", clear & (rows >= p99 * 0.95)),
        ("red noise", (q < 1) & (r > 3) & (np.abs(rows - p50) < 40)),
        ("near-coherent", (q > 1000) & (r > 3) & (np.abs(rows - p50) < 40)),
        ("below the noise", (r < 0.1) & (np.abs(rows - p50) < 40)),
    ]
    out = []
    for name, sel in picks:
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            idx = np.argsort(np.abs(rows - p50))[:1]
        target = 0.05 if name == "below the noise" else 8.0              # A/σ: a clear but ordinary signal
        out.append((name, stars[int(idx[np.argmin(np.abs(np.log(r[idx] / target)))])]))
    return out


def figure_examples(stars):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey=False)
    for ax, (name, s) in zip(axes.ravel(), examples(stars), strict=True):
        band = np.argmax(s.values[:, 2:5], 1)
        for b in (1, 2, 0):
            sel = band == b
            ax.errorbar(s.dt[sel], 1e3 * s.values[sel, 0], 1e3 * s.values[sel, 1], fmt="o", ms=2.5, lw=0.6,
                        color=BAND_COLORS[b], label=BAND_NAMES[b])
        a, nu, gam = s.theta[:3]
        lo, hi = np.percentile(1e3 * s.values[:, 0], [1, 99])
        pad = 0.25 * (hi - lo) + 1e-3
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{name}: {s.n_rows} rows\n$A = {1e3 * a:.2g}\\times10^{{-3}}$, $A/\\sigma = {snr(s):.2g}$, "
                     f"$P = {1 / nu:.0f}$ d, $Q = {nu / gam:.2g}$", fontsize=14)
        ax.set_xlabel("days since first epoch")
        ax.set_ylabel(r"relative flux [$10^{-3}$]")
    axes[0, 0].legend(frameon=False, markerscale=2, loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(support.FIGURES / "r01_stream_examples.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ the sampling

def flattened_weights(count):
    """Weights over positions that make the draws uniform in log transits (A26's option), over N_BINS bins."""
    edges = np.linspace(np.log(count.min()), np.log(count.max()) + 1e-9, N_BINS + 1)
    k = np.digitize(np.log(count), edges) - 1
    hist = np.bincount(k, minlength=N_BINS).astype(float)
    w = 1.0 / hist[k]
    return w / w.sum(), edges


def figure_sampling(library, stars):
    train = library.split == 0
    count, lat = library.count[train].astype(float), np.abs(library.lat[train])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    ax = axes[0]
    bins = np.linspace(0, 90, 19)
    mid = 0.5 * (bins[1:] + bins[:-1])
    k = np.digitize(lat, bins) - 1
    q = np.array([np.percentile(count[k == i], [5, 50, 95]) for i in range(len(mid))])
    ax.fill_between(mid, q[:, 0], q[:, 2], color=support.COLORS[0], alpha=0.25, label="5–95 %")
    ax.plot(mid, q[:, 1], color=support.COLORS[0], lw=2.5, label="median")
    ax.set_xlabel(r"$|\beta|$, ecliptic latitude [deg]")
    ax.set_ylabel("transits per position")
    ax.legend(frameon=False)
    ax.set_title("(a) the scanning law", fontsize=15)

    ax = axes[1]
    rows = np.array([s.n_rows for s in stars])
    ax.hist(rows, bins=np.arange(0, rows.max() + 25, 20), color=support.COLORS[5], alpha=0.8)
    for p in (50, 95, 99):
        v = np.percentile(rows, p)
        ax.axvline(v, color="k", ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.92, f" {p}%", fontsize=13)
    ax.set_yscale("log")
    ax.set_xlabel("rows per star")
    ax.set_ylabel("stars")
    ax.set_title("(b) the training stars' lengths", fontsize=15)

    ax = axes[2]
    w, edges = flattened_weights(count)
    centres = np.exp(0.5 * (edges[1:] + edges[:-1]))
    sky = np.histogram(np.log(count), edges)[0] / count.size
    flat = np.histogram(np.log(count), edges, weights=w)[0]
    ax.step(centres, sky, where="mid", color=support.COLORS[5], lw=2.5, label="as the sky gives it")
    ax.step(centres, flat, where="mid", color=support.COLORS[2], lw=2.5, label="flattened in log transits")
    ax.set_xscale("log")
    ax.set_xlabel("transits per position")
    ax.set_ylabel("share of training draws")
    ax.legend(frameon=False)
    ax.set_title("(c) two ways to draw positions", fontsize=15)
    fig.tight_layout()
    fig.savefig(support.FIGURES / "r02_stream_sampling.pdf")
    plt.close(fig)
    return count, w


def numbers(library, stars, count, w):
    rows = np.array([s.n_rows for s in stars])
    lat = np.abs(library.lat[library.split == 0])
    p99 = np.percentile(count, 99)
    seen = Training().steps * Training().batch
    med = {b: np.median(count[np.abs(lat - b) < 5]) for b in (2.5, 45)}
    num = {
        "tsTransitsMedian": f"{np.median(count):.0f}",
        "tsTransitsPfive": f"{np.percentile(count, 5):.0f}",
        "tsTransitsPninetyfive": f"{np.percentile(count, 95):.0f}",
        "tsTransitsPninetynine": f"{p99:.0f}",
        "tsTransitsMax": f"{count.max():.0f}",
        "tsTransitsEcliptic": f"{med[2.5]:.0f}",
        "tsTransitsFortyFive": f"{med[45]:.0f}",
        "tsRowsMedian": f"{np.median(rows):.0f}",
        "tsRowsPninetyfive": f"{np.percentile(rows, 95):.0f}",
        "tsRowsPninetynine": f"{np.percentile(rows, 99):.0f}",
        "tsRowsMax": f"{rows.max()}",
        "tsRowsPerTransit": f"{np.median(rows) / np.median(count):.1f}",
        "tsFracRowsAbove": f"{100 * np.mean(rows > 256):.0f}",
        "tsFracRowsAboveFiveTwelve": f"{100 * np.mean(rows > 512):.1f}",
        "tsMaxRows": str(EncoderConfig().max_rows),
        "tsStarsSeen": support.sci(seen, 1),
        "tsTailStarsSky": support.sci(0.01 * seen, 1),
        "tsTailShareFlat": f"{100 * w[count > p99].sum():.0f}",
        "tsTailFactorFlat": f"{w[count > p99].sum() / 0.01:.0f}",
        "tsBulkShareFlat": f"{100 * w[(count > np.percentile(count, 25)) & (count < np.percentile(count, 75))].sum():.0f}",
        "tsContext": str(len(CONTEXT)),
        "tsPositionsTrain": f"{count.size:,}".replace(",", "\\,"),
        "tsFlatEss": f"{1 / np.sum(w**2):,.0f}".replace(",", "\\,"),
        "tsTailPositions": f"{np.sum(count > p99)}",
    }
    support.replace_numbers("ts", num)
    return num


def main():
    support.apply_style()
    library, stars = build()
    prior_table()
    figure_examples(stars)
    count, w = figure_sampling(library, stars)
    for k, v in numbers(library, stars, count, w).items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
