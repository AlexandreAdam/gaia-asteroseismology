"""
Study 19: what the amortized pipeline trains on, and the encoder that reads it (M10.3–M10.4; lab notebook A19).

On the laptop, at the held-out run's split (``m10-heldout-v0``: split seed 2026, lunes 36° wide, no guard):

  library   an epoch library of 20 000 sky positions (``simulation.epoch_library``), its split and its transits
  stars     4000 training stars, 1000 validation and 1000 test stars from the stream (``amortized.stream``), timed
  encoder   the encoder's parameters and cost over a ladder of sizes (``amortized.encoder``), and the score head's
            parameters (``amortized.score``)

Writes figures t01 (the sky: splits, transits per position, rows per star) and t02 (the stars: one star's tokens,
the training prior's θ, the context), the table ``notes/tables/encoder_sizes.tex``, and the numbers ``td…``.

Usage: ``python studies/19_training_data.py`` (about 2 min).
"""
from __future__ import annotations

import time

import jax
import matplotlib.pyplot as plt
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.encoder import (
    EncoderConfig,
    StarEncoder,
    flops_per_star,
    n_parameters,
)
from gaia_asteroseismology.amortized.posterior import build_posterior, parameter_counts
from gaia_asteroseismology.amortized.score import HeadConfig
from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
from gaia_asteroseismology.simulation.epoch_library import (
    SPLITS,
    UNUSED,
    build_epoch_library,
    lune_edges,
)

SPLIT_SEED, N_POSITIONS, SEED = 2026, 20_000, 19
N_STARS = {"train": 4000, "validation": 1000, "test": 1000}
SPLIT_COLORS = {"train": support.COLORS[5], "validation": support.COLORS[0], "test": support.COLORS[3],
                "unused": support.COLORS[6]}
SIZES = [(64, 2, 4), (128, 4, 4), (256, 6, 8), (384, 8, 8), (512, 12, 8)]


def sky(lon_deg, lat_deg):
    """Mollweide coordinates [rad], east to the left as on the sky."""
    return -np.deg2rad(((np.asarray(lon_deg) + 180) % 360) - 180), np.deg2rad(lat_deg)


def build():
    t = time.time()
    library = build_epoch_library(N_POSITIONS, np.random.default_rng(SEED), split_seed=SPLIT_SEED)
    library_seconds = time.time() - t
    stars, seconds = {}, {}
    for split, n in N_STARS.items():
        t = time.time()
        stars[split] = draw_stars(n, stream_rng(SEED, split, 0), library=library, split=split)[0]
        seconds[split] = time.time() - t
    return library, library_seconds, stars, seconds


def figure_sky(library, stars):
    fig = plt.figure(figsize=(16, 4.6))
    lon, lat = sky(library.lon, library.lat)
    ax = fig.add_subplot(1, 3, 1, projection="mollweide")
    for name, code in (("train", SPLITS["train"]), ("validation", SPLITS["validation"]), ("test", SPLITS["test"]),
                       ("unused", UNUSED)):
        sel = library.split == code
        if sel.any():
            ax.scatter(lon[sel], lat[sel], s=0.4, color=SPLIT_COLORS[name], label=name, rasterized=True)
    ax.grid(True, lw=0.3)
    ax.set_xticklabels([])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, markerscale=12, frameon=False)
    ax.set_title("(a) the splits, ecliptic coordinates", fontsize=11)

    ax = fig.add_subplot(1, 3, 2, projection="mollweide")
    hb = ax.hexbin(lon, lat, C=library.count, reduce_C_function=np.median, gridsize=30, cmap="viridis")
    ax.grid(True, lw=0.3)
    ax.set_xticklabels([])
    fig.colorbar(hb, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8, label="transits per position (no loss)")
    ax.set_title("(b) Gaia DR4 transits, ecliptic coordinates", fontsize=11)

    ax = fig.add_subplot(1, 3, 3)
    bins = np.arange(0, 1100, 25)
    for split, group in stars.items():
        rows = [s.n_rows for s in group]
        ax.hist(rows, bins=bins, histtype="step", density=True, color=SPLIT_COLORS[split], label=split, lw=1.3)
    ax.axvline(EncoderConfig().max_rows, color="k", ls="--", lw=1)
    ax.text(EncoderConfig().max_rows - 15, ax.get_ylim()[1] * 0.9, "max_rows", ha="right", fontsize=10)
    ax.set_xlabel("rows per star (after cleaning)")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    ax.set_title("(c) the stars' lengths", fontsize=11)
    fig.tight_layout()
    fig.savefig(support.FIGURES / "t01_training_sky.pdf")
    plt.close(fig)


def figure_stars(stars):
    train = stars["train"]
    theta = np.array([s.theta for s in train])
    context = np.array([s.context for s in train])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()

    ax = axes[0]
    def score(s):                                  # a clear, long, mid-period star
        return s.n_rows > 200 and 0.02 < s.theta[0] < 0.08 and 20 < 1 / s.theta[1] < 200 and s.theta[3] > 0.5
    star = next(s for s in train if score(s))
    lo, hi = np.percentile(star.values[:, 0], [0.5, 99.5])
    for b, name in enumerate(("G", "BP", "RP")):
        sel = star.values[:, 2 + b] > 0
        ax.errorbar(star.dt[sel], star.values[sel, 0], yerr=star.values[sel, 1], fmt=".", ms=3, lw=0.5,
                    color=support.COLORS[[0, 2, 3][b]], label=name)
    ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    ax.set_xlabel(r"$\Delta t$ since the first epoch [d]")
    ax.set_ylabel(r"$y$ (relative flux, centred)")
    ax.set_title(rf"(a) one star: {star.n_rows} rows, $A={star.theta[0]:.3f}$, $1/\nu_c={1 / star.theta[1]:.0f}$\,d, "
                 rf"$s={star.theta[3]:.2f}$", fontsize=10)
    ax.legend(frameon=False, ncol=3, fontsize=9)

    ax = axes[1]
    sc = ax.scatter(1 / theta[:, 1], theta[:, 0], c=theta[:, 3], s=3, cmap="viridis", rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"period $1/\nu_c$ [d]")
    ax.set_ylabel(r"total rms $A$")
    fig.colorbar(sc, ax=ax, label="shape $s$")
    ax.set_title(r"(b) the training prior: $A$, $\nu_c$, $s$", fontsize=11)

    ax = axes[2]
    ax.hist(np.log10(theta[:, 1] / theta[:, 2]), bins=40, histtype="step", color=support.COLORS[0], lw=1.3)
    ax.set_xlabel(r"$\log_{10}Q$, $Q=\nu_c/\Gamma$")
    ax.set_ylabel("stars")
    ax.set_title(r"(c) the training prior: coherence $Q$", fontsize=11)

    ax = axes[3]
    ax.hist(theta[:, 4], bins=40, histtype="step", color=support.COLORS[2], lw=1.3)
    ax.set_xlabel(r"$c=\Delta\nu/\Delta\nu_{\rm SR}(\nu_c)$")
    ax.set_ylabel("stars")
    ax.set_title(r"(d) the training prior: $\Delta\nu$ factor $c$", fontsize=11)

    ax = axes[4]
    sc = ax.scatter(context[:, 4], context[:, 3], c=context[:, 1], s=3, cmap="magma_r", rasterized=True)
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"$T_{\rm eff}$ [K]")
    ax.set_ylabel(r"$L$ [$L_\odot$]")
    fig.colorbar(sc, ax=ax, label="$G$")
    ax.set_title("(e) the context: the stars' HR diagram", fontsize=11)

    ax = axes[5]
    ax.hist([s.n_rows for s in train], bins=40, histtype="step", color=support.COLORS[5], lw=1.3, label="rows")
    ax.set_xlabel("rows per star")
    ax.set_ylabel("stars")
    ax2 = ax.twiny()
    ax2.hist(context[:, 0], bins=40, histtype="step", color=support.COLORS[4], lw=1.0)
    ax2.set_xlabel(r"start time $t_0$ [d since 2010.0] (purple)", fontsize=10)
    ax.set_title("(f) rows per star (black), start time (purple)", fontsize=11, pad=28)
    fig.tight_layout()
    fig.savefig(support.FIGURES / "t02_training_stars.pdf")
    plt.close(fig)


def encoder_table():
    rows = []
    for d, depth, heads in SIZES:
        c = EncoderConfig(width=d, depth=depth, heads=heads)
        p = n_parameters(StarEncoder(c, jax.random.PRNGKey(0)))
        mark = r"\textbf{default}" if c == EncoderConfig() else ""
        rows.append(f"{d} & {depth} & {heads} & {p / 1e6:.2f} & {flops_per_star(c, 225) / 1e9:.2f} & "
                    f"{flops_per_star(c, c.max_rows) / 1e9:.1f} & {mark} \\\\")
    lines = [r"\begin{tabular}{rrrrrrl}", r"\toprule",
             r"width $D$ & depth $L$ & heads $H$ & parameters [M] & GFLOP, 225 rows & GFLOP, 1024 rows & \\",
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "encoder_sizes.tex").write_text("\n".join(lines) + "\n")


def numbers(library, library_seconds, stars, seconds):
    c = library.count
    frac = {k: np.mean(library.split == v) for k, v in SPLITS.items()}
    rows = np.array([s.n_rows for s in stars["train"]])
    edges = lune_edges(SPLIT_SEED)
    n_star = sum(N_STARS.values())
    default = EncoderConfig()
    num = {
        "tdPositions": f"{N_POSITIONS:,}".replace(",", "\\,"),
        "tdSplitSeed": str(SPLIT_SEED),
        "tdLuneWidth": f"{library.width:.0f}",
        "tdLonValidation": f"{edges['validation']:.0f}",
        "tdLonTest": f"{edges['test']:.0f}",
        "tdFracTrain": f"{100 * frac['train']:.1f}",
        "tdFracValidation": f"{100 * frac['validation']:.1f}",
        "tdFracTest": f"{100 * frac['test']:.1f}",
        "tdTransitsMedian": f"{np.median(c):.0f}",
        "tdTransitsHigh": f"{np.percentile(c, 99.9):.0f}",
        "tdTransitsMax": f"{c.max()}",
        "tdRowsMedian": f"{np.median(rows):.0f}",
        "tdRowsHigh": f"{np.percentile(rows, 99):.0f}",
        "tdRowsMax": f"{rows.max()}",
        "tdMaxRows": str(default.max_rows),
        "tdMsPosition": f"{1000 * library_seconds / N_POSITIONS:.1f}",
        "tdMsStar": f"{1000 * sum(seconds.values()) / n_star:.2f}",
        "tdStarsPerSecond": f"{n_star / sum(seconds.values()):,.0f}".replace(",", "\\,"),
        "tdBytesPosition": f"{(library.t.nbytes + library.fov.nbytes + library.psi.nbytes) / N_POSITIONS:.0f}",
        "tdEncoderParams": f"{n_parameters(StarEncoder(default, jax.random.PRNGKey(0))) / 1e6:.2f}",
        "tdEncoderGflop": f"{flops_per_star(default, 225) / 1e9:.2f}",
        "tdHeadParams": f"{parameter_counts(build_posterior())['head'] / 1e6:.2f}",
        "tdHeadWidth": str(HeadConfig().width),
    }
    support.replace_numbers("td", num)
    return num


def main():
    support.apply_style()
    library, library_seconds, stars, seconds = build()
    figure_sky(library, stars)
    figure_stars(stars)
    encoder_table()
    for k, v in numbers(library, library_seconds, stars, seconds).items():
        print(f"{k:20s} {v}")


if __name__ == "__main__":
    main()
