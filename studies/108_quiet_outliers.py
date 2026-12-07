"""
Study 108: the "quiet" stars that are not quiet (DR4's instrument fit, 2026-12-03; the DR4 runbook's instrument
findings). The instrument fit (``dr4-campaign-v0/instrument``) ran without its star-excess model, and 176 of its 3 072
sky pixels came out with a jitter factor above 2: each driven by one star whose scatter is hundreds of times its
reported error. This study finds those stars among the 309 638 quiet stars and writes them as a catalogue, to be kept
out of the instrument fit and studied on their own (eclipsing binaries, large-amplitude variables the flags missed).

Per star, from its epochs in G outside the instrument's common dimming (``observations.common_dimming.DR4_COMMON_DIMMING_WINDOWS``:
five windows when many quiet stars dim at once, found with study 110), (y_i = ΔF/F, centred on 0, reported error σ_i, the clean epochs only):

    MAD   = 1.4826 median |y_i − median y|      (the robust scatter: sustained variability raises it)
    s_sd  = std(y_i)                            (raised by a few large excursions too)
    q     = MAD / median σ_i,   r = s_sd / median σ_i
    f_out = share of epochs with |y_i − median y| > 5 MAD,   f_dip = share of those fainter than the median

A star enters the catalogue if r > ``R_MIN`` (its scatter far above the noise: ~1 % of the quiet stars), or it holds
most of a hot pixel's excess (``e^η > 2`` and the largest s_sd² − σ² of its pixel). Its kind, a first guess for the
separate study: ``two-state`` when 20–80 % of its epochs sit above 1.5× its median flux, spread over the five years
(not one episode, so not microlensing: a neighbour in the window on some scan directions, or a resolved pair),
``glitch`` when at most ``GLITCH_EPOCHS`` epochs are off and the rest is quiet-like (a bad epoch the
cleaning kept: a flux many times the star's, a transit of a neighbour), ``dimmings`` when the excursions are mostly fainter and the robust scatter is quiet-like (q < ``Q_QUIET``,
f_dip > 0.75: eclipses), ``variable`` when the robust scatter itself is high (q ≥ ``Q_QUIET``: pulsators, rotators),
``excursions`` otherwise. DR4's own variability classification is not read here (the mirror's variability tables are
to be checked); ``phot_variable_flag`` was already used to choose the quiet stars.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``mad``             MAD         robust scatter of a star's G epochs [relative flux]
``sd``              s_sd        standard deviation of a star's G epochs [relative flux]
``sigma``           σ̃           median reported error [relative flux]
``q``, ``r``        q, r        MAD / σ̃ and s_sd / σ̃
``f_out``           f_out       share of epochs beyond 5 MAD
``f_dip``           f_dip       share of those fainter than the median
``f_high``          f_high      share of epochs above 1.5× the median flux
``episode``         —           its bright epochs (≥ 2) all within ``EPISODE_DAYS``: one brightening
``eta``             η           the star's sky pixel's jitter factor (log), from the fit
==================  ==========  ===============================================================

Reads ``data/runs/dr4-campaign-v0/quiet/epochs.npz`` (2.8 GB, fetched) and ``…/instrument/instrument.npz``; writes
``data/dr4_quiet_outliers.npz`` and ``.csv`` and the numbers ``qo…``.

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "The instrument fitted on quiet stars"; the DR4 runbook,
the instrument fit's findings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations.common_dimming import (  # noqa: E402
    DR4_COMMON_BRIGHT_WINDOWS,
    DR4_COMMON_DIMMING_WINDOWS,
    TIME_TO_BJD,
    in_common_dimming,
)

RUN = support.DATA / "runs" / "dr4-campaign-v0"
R_MIN = 20.0          # s_sd / σ̃ above which a star is not quiet (the hot pixels' stars: a median 212)
Q_QUIET = 3.0         # MAD / σ̃ below which the star's bulk is quiet-like (the quiet stars' median: 1.9)
EPISODE_DAYS = 150.0  # a star's bright epochs (> 1.5× its flux) all within this: one episode, a candidate event
GLITCH_EPOCHS = 2     # at most this many epochs beyond 5 MAD, the rest quiet: bad epochs, not the star
LEVEL = 4             # the instrument fit's sky pixels (HEALPix, nested)


def per_star(path=RUN / "quiet" / "epochs.npz") -> dict:
    """Each quiet star's scatter statistics (module docstring)."""
    with np.load(path) as f:
        sid, G, c = f["source_id"], f["G"], f["bp_rp"]
        y, m, s = f["y"], f["mask"].astype(bool), f["sigma"]
    m &= np.isfinite(y) & np.isfinite(s)
    with np.load(path) as f:
        m &= ~in_common_dimming(f["t"])             # the instrument's common dimming (study 110), left out
    yz = np.where(m, y, np.nan)
    med = np.nanmedian(yz, 1)
    dev = yz - med[:, None]
    mad = 1.4826 * np.nanmedian(np.abs(dev), 1)
    sd = np.nanstd(yz, 1)
    sigma = np.nanmedian(np.where(m, s, np.nan), 1)
    big = np.abs(dev) > 5 * mad[:, None]
    n = m.sum(1)
    high = (dev > 0.5).sum(1)                            # epochs at more than 1.5× the star's median flux (y = ΔF/F)
    n_big = big.sum(1)
    episode = np.zeros(y.shape[0], bool)                     # all epochs above 1.5× within 150 days, ≥ 2 of them:
    with np.load(path) as f:                                 # one brightening (a microlensing event, an outburst)
        times = f["t"]
    for i in np.flatnonzero(high >= 2):
        th = times[i][(dev[i] > 0.5) & m[i]]
        episode[i] = th.max() - th.min() < EPISODE_DAYS
    with np.errstate(invalid="ignore", divide="ignore"):
        f_dip = np.where(n_big > 0, (big & (dev < 0)).sum(1) / n_big, np.nan)
        return {"source_id": np.asarray(sid, np.int64), "G": G, "bp_rp": c, "n": n, "mad": mad, "sd": sd,
                "sigma": sigma, "q": mad / sigma, "r": sd / sigma, "f_out": n_big / n, "f_dip": f_dip,
                "max_dev": np.nanmax(np.abs(dev), 1), "f_high": high / n, "episode": episode}


def catalogue(st: dict, instrument=RUN / "instrument" / "instrument.npz") -> dict:
    """The stars that are not quiet, with their pixel's η and a first guess at their kind (module docstring)."""
    with np.load(instrument) as f:
        eta = f["eta"]
    pix = (st["source_id"] // 2**35) >> (2 * (12 - LEVEL))
    st = {**st, "pixel": pix, "eta": eta[pix]}
    excess = np.clip(st["sd"] ** 2 - st["sigma"] ** 2, 0, None)
    top = np.zeros(pix.size, bool)                       # each hot pixel's largest excess
    for p in np.flatnonzero(np.exp(eta) > 2):
        k = np.flatnonzero(pix == p)
        if k.size:
            top[k[np.argmax(excess[k])]] = True
    pick = (st["r"] > R_MIN) | top
    n_big = np.rint(st["f_out"] * st["n"]).astype(int)
    kind = np.where((st["f_high"] >= 0.2) & (st["f_high"] <= 0.8), "two-state",
                    np.where((n_big <= GLITCH_EPOCHS) & (st["q"] < Q_QUIET), "glitch",
                    np.where(st["q"] >= Q_QUIET, "variable",
                             np.where(np.nan_to_num(st["f_dip"]) > 0.75, "dips", "excursions"))))
    out = {k: np.asarray(v)[pick] for k, v in st.items()}
    out["kind"] = kind[pick]
    out["hot_pixel_top"] = top[pick]
    return out


def noise_numbers(st: dict) -> dict:
    """The quiet stars' noise against the reported errors and the simulator's, and the G ≈ 11 feature (the DR4 book's
    instrument chapter; the runbook's findings): numbers ``qo…``."""
    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    from gaia_asteroseismology.simulation.star_data import relative_error
    G, c, ok = st["G"], st["bp_rp"], st["n"] >= 30

    def band(lo, hi, extra=True):
        return ok & (G >= lo) & (G < hi) & extra
    nums = {}
    for g, word in ((10, "Ten"), (11, "Eleven"), (12, "Twelve"), (13, "Thirteen")):
        k = band(g - 0.25, g + 0.25)
        nums[f"qoScatter{word}"] = f"{1e3 * np.median(st['mad'][k]):.2f}"
        nums[f"qoReported{word}"] = f"{1e3 * np.median(st['sigma'][k]):.2f}"
    sim = float(relative_error(per_transit_error(11.0)))
    nums["qoSimulatorEleven"] = f"{1e3 * sim:.2f}"
    nums["qoSimulatorJitterEleven"] = f"{1e3 * np.hypot(sim, 1.2e-3):.2f}"
    outside = band(7.5, 10.7) | band(11.8, 13.5)
    nums["qoOutlierOutside"] = f"{100 * np.mean(st['f_out'][outside]):.1f}"
    nums["qoOutlierFeature"] = f"{100 * np.mean(st['f_out'][band(11.0, 11.5)]):.1f}"
    nums["qoOutlierFeatureRed"] = f"{100 * np.mean(st['f_out'][band(11.0, 11.5, c >= 1.3)]):.1f}"
    red = band(7.5, 10.5, c >= 1.3)
    nums["qoRedBrightStars"] = str(int(red.sum()))
    nums["qoRedBrightOutlier"] = f"{100 * np.mean(st['f_out'][red]):.1f}"
    with np.errstate(invalid="ignore", divide="ignore"):
        tail = st["sd"] / st["mad"]
    nums["qoTailOutside"] = f"{np.median(tail[outside]):.1f}"
    nums["qoTailFeature"] = f"{np.median(tail[band(11.0, 11.5)]):.1f}"
    return nums


KIND_WORDS = {"variable": "Variable", "dips": "Dimmings (eclipse-like)", "excursions": "Excursions both ways",
              "glitch": "Glitch (one or two bad epochs)", "two-state": "Two-state"}


def examples(cat: dict) -> list[tuple[int, str]]:
    """One star per kind (the kind's median r among stars with ≥ 60 epochs: typical, not the worst), the star with the
    largest excursion, a single-episode brightening and a hot pixel's top star: (source_id, label)."""
    out = []
    enough = cat["n"] >= 60
    for kind, word in KIND_WORDS.items():
        k = np.flatnonzero((cat["kind"] == kind) & enough)
        if k.size:
            i = k[np.argsort(cat["r"][k])[k.size // 2]]
            out.append((int(cat["source_id"][i]), word))
    i = int(np.argmax(np.where(enough, cat["max_dev"], -1)))
    out.append((int(cat["source_id"][i]), "The largest excursion"))
    k = np.flatnonzero(cat["episode"] & enough)
    if k.size:
        out.append((int(cat["source_id"][k[np.argmax(cat["max_dev"][k])]]), "One brightening episode"))
    k = np.flatnonzero(cat["hot_pixel_top"] & enough & (cat["kind"] != "variable"))
    if k.size:
        out.append((int(cat["source_id"][k[np.argsort(cat["r"][k])[k.size // 2]]]), "A hot pixel's top star"))
    return out


def examples_figure(cat: dict, path=RUN / "quiet" / "epochs.npz", write: bool = True):
    """qo01: example light curves from the catalogue (``examples``), ΔF/F in ppt against time, the epochs more than 5
    MAD from the star's median in red; a symmetric-log axis (linear within ±5 MAD), so that a bad epoch at ×18 and
    the star's quiet bulk show on one panel."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    picks = examples(cat)
    with np.load(path) as f:
        index = {int(s): i for i, s in enumerate(f["source_id"])}
        rows = [index[s] for s, _ in picks]
        y, m, sig, t = (np.asarray(f[k][rows]) for k in ("y", "mask", "sigma", "t"))
    by_id = {int(s): i for i, s in enumerate(cat["source_id"])}
    with ps.style():
        fig, axes = plt.subplots(len(picks), 1, figsize=(ps.WIDTH, 1.55 * len(picks) + 0.6), sharex=True)
        for a, (sid, label), yy, mm, ss, tt in zip(axes, picks, y, m.astype(bool), sig, t, strict=True):
            yy, ss, tt = 1e3 * yy[mm], 1e3 * ss[mm], ps.bjd(tt[mm])
            med = np.median(yy)
            mad = 1.4826 * np.median(np.abs(yy - med))
            red = np.abs(yy - med) > 5 * mad
            a.errorbar(tt[~red], yy[~red], ss[~red], fmt="o", ms=2.5, lw=0.6, color=ps.COLOURS[0], capsize=0)
            a.plot(tt[red], yy[red], "o", ms=5, color=ps.COLOURS[3], zorder=3)
            lin = max(10 * mad, 2.0)
            a.set_yscale("symlog", linthresh=lin, linscale=1.5)
            lo, hi = a.get_ylim()
            ticks = [v for v in (-1e4, -1e3, -1e2, -1e1, 0, 1e1, 1e2, 1e3, 1e4) if lo <= v <= hi and (v == 0 or abs(v) >= 0.5 * lin)]
            a.set_yticks(ticks, [f"{v:+,.0f}".replace("+0", "0") for v in ticks])
            a.yaxis.set_minor_locator(plt.NullLocator())
            a.axhline(med, color="0.5", lw=0.8)
            c = by_id[sid]
            a.set_title(f"{label}: G {cat['G'][c]:.1f}, BP$-$RP {cat['bp_rp'][c]:.2f}, scatter "
                        f"{cat['r'][c]:.0f}" + r"$\times$" + f" its error, {int(red.sum())} of {red.size} epochs in red",
                        fontsize=10, loc="left")
        axes[len(picks) // 2].set_ylabel(r"$\Delta F/F$ [ppt]")
        ps.time_axis(axes[-1], years=False)
        for a in axes[:-1]:
            a.set_xlabel("")
        ps.save(fig, "qo01_quiet_outlier_examples.pdf", write)
    return picks


def common_dimming(path=RUN / "quiet" / "epochs.npz", write: bool = True) -> dict:
    """qo02, the instrument's common dimming (``observations.common_dimming.DR4_COMMON_DIMMING_WINDOWS``), with every epoch kept: top, the
    share of the quiet stars' epochs more than 5 MAD below their star's median (and above it) in 2-day bins over the
    mission, the windows shaded; bottom, the largest window's days, a random 400 of the stars observed then, each a
    line of ΔF/F in ppt. Numbers ``qoCd…``: the stars observed in each window and the share of them that dim there."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    with np.load(path) as f:
        y, m, t = f["y"], f["mask"].astype(bool), f["t"]
    yz = np.where(m, y, np.nan)
    med = np.nanmedian(yz, 1)
    mad = 1.4826 * np.nanmedian(np.abs(yz - med[:, None]), 1)
    dev = (yz - med[:, None]) / mad[:, None]
    b = t + TIME_TO_BJD
    edges = np.arange(6862.0, 8880.0, 2.0)
    k = np.digitize(b[m], edges) - 1
    ok = (k >= 0) & (k < edges.size - 1)
    n = np.bincount(k[ok], minlength=edges.size - 1)
    low = np.bincount(k[ok], weights=(dev[m] < -5)[ok].astype(float), minlength=edges.size - 1)
    high = np.bincount(k[ok], weights=(dev[m] > 5)[ok].astype(float), minlength=edges.size - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        low_share, high_share = np.where(n > 200, 100 * low / n, np.nan), np.where(n > 200, 100 * high / n, np.nan)
    nums, stars_any, dimmed_any = {}, np.zeros(y.shape[0], bool), np.zeros(y.shape[0], bool)
    words = ("One", "Two", "Three", "Four", "Five")
    for word, (lo, hi) in zip(words, DR4_COMMON_DIMMING_WINDOWS, strict=True):
        w = m & (b >= lo) & (b < hi)
        seen, dimmed = w.any(1), (w & (dev < -5)).any(1)
        stars_any |= seen
        dimmed_any |= dimmed
        nums[f"qoCd{word}Lon"] = f"{lo:.0f}--{hi:.0f}"
        nums[f"qoCd{word}Seen"] = f"{int(seen.sum()):,}".replace(",", r"\,")
        nums[f"qoCd{word}Dipped"] = f"{int(dimmed.sum()):,}".replace(",", r"\,")
        nums[f"qoCd{word}Share"] = f"{100 * dimmed.sum() / max(seen.sum(), 1):.0f}"
        nums[f"qoCd{word}Peak"] = f"{np.nanmax(low_share[(edges[:-1] >= lo) & (edges[:-1] < hi)]):.0f}"
    nums.update(qoCdStars=f"{y.shape[0]:,}".replace(",", r"\,"),
                qoCdSeen=f"{int(stars_any.sum()):,}".replace(",", r"\,"),
                qoCdSeenShare=f"{100 * stars_any.mean():.0f}",
                qoCdDipped=f"{int(dimmed_any.sum()):,}".replace(",", r"\,"),
                qoCdDippedShare=f"{100 * dimmed_any.mean():.0f}",
                qoCdBaseline=f"{np.nanmedian(low_share):.1f}")
    with ps.style():
        fig, ax = plt.subplots(2, 1, figsize=(ps.WIDTH, 6.4), gridspec_kw={"height_ratios": [1.1, 1]})
        x = ps.bjd(edges[:-1] - TIME_TO_BJD) + 1.0
        for lo, hi in DR4_COMMON_DIMMING_WINDOWS:
            ax[0].axvspan(lo - 2, hi + 2, color=ps.COLOURS[3], alpha=0.3, lw=0)   # widened to show at this scale
        ax[0].plot(x, low_share, color=ps.COLOURS[0], lw=1.2, label=r"Fainter by $>5\sigma$")
        ax[0].plot(x, high_share, color="0.55", lw=0.9, label=r"Brighter by $>5\sigma$")
        ax[0].set(yscale="log", ylim=(0.3, 70), ylabel=r"Share of the epochs [\%]")
        for lo, hi in DR4_COMMON_BRIGHT_WINDOWS:
            ax[0].axvspan(lo, hi, color=ps.COLOURS[2], alpha=0.3, lw=0)
        ax[0].plot([], [], "s", color=ps.COLOURS[3], alpha=0.3, ms=9, label="Dimming windows (widened 2 days)")
        ax[0].plot([], [], "s", color=ps.COLOURS[2], alpha=0.3, ms=9, label="Bright-scatter window")
        ax[0].legend(loc="upper right", fontsize=10)
        ax[0].set_title("Observed epochs, in 2-day bins", fontsize=11, loc="left")
        ps.time_axis(ax[0])
        lo, hi = DR4_COMMON_DIMMING_WINDOWS[-1]
        seen = np.flatnonzero((m & (b >= lo) & (b < hi)).any(1))
        pick = np.random.default_rng(0).choice(seen, min(400, seen.size), replace=False)
        for i in pick:
            w = m[i] & (b[i] >= lo - 12) & (b[i] < hi + 12)
            d = dev[i][w] < -5
            ax[1].plot(b[i][w][~d], 1e3 * (y[i][w][~d] - med[i]), "o", ms=2, color=ps.COLOURS[0], alpha=0.4)
            ax[1].plot(b[i][w][d], 1e3 * (y[i][w][d] - med[i]), "o", ms=2.5, color=ps.COLOURS[3], alpha=0.7)
        ax[1].axvspan(lo, hi, color=ps.COLOURS[3], alpha=0.15, lw=0)
        ax[1].set_yscale("symlog", linthresh=5, linscale=1.0)
        ticks = [-100, -10, 0, 10, 100]
        ax[1].set_yticks(ticks, [str(v) for v in ticks])
        ax[1].yaxis.set_minor_locator(plt.NullLocator())
        ax[1].set(xlim=(lo - 12, hi + 12), xlabel=ps.TIME_LABEL, ylabel=r"$\Delta F/F$ [ppt]")
        ax[1].set_title(rf"{pick.size} of the {seen.size:,} stars observed in BJD 2\,45{lo:.0f}--{hi:.0f}",
                        fontsize=11, loc="left")
        ps.save(fig, "qo02_common_dimming.pdf", write)
    return nums


SCAN_LAW = support.DATA / "runs" / "dr4-mirror-late-v0" / "scan-law" / "scan_law.npz"


def scan_circles(scan_law, t0: float, t1: float, step: float = 0.25):
    """Gaia's scan circles between ``t0`` and ``t1`` (TCB days since 2010), one every ``step`` days: for each, (time,
    Galactic l, b of 360 points on the great circle normal to the spin axis)."""
    from astropy.coordinates import SkyCoord
    out = []
    for t in np.arange(t0, t1, step):
        z = scan_law.axis_at(np.array([t]), np.array([1]))[0]
        e1 = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(z, e1)
        phi = np.linspace(0, 2 * np.pi, 361)
        v = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
        c = SkyCoord(x=v[:, 0], y=v[:, 1], z=v[:, 2], representation_type="cartesian",
                     frame="barycentrictrueecliptic").galactic
        out.append((t, c.l.deg, c.b.deg))
    return out


def common_dimming_sky(path=RUN / "quiet" / "epochs.npz", scan_law_path=SCAN_LAW, write: bool = True):
    """qo03_<k>: where the common dimming happens, one figure per window (and the bright-scatter window). One sky map per window (``observations.common_dimming.DR4_COMMON_DIMMING_WINDOWS``), Galactic
    Mollweide: the quiet stars observed in the window (grey), those dimming there (an epoch more than 5 MAD below their
    median; red), and, when DR4's scan law has been fetched (``SCAN_LAW``), Gaia's scan circles during the window,
    coloured by time, one a day (half a day in a short window), translucent over the stars. Positions from each
    source_id's level-12 pixel."""
    import astropy.units as u
    import healpy as hp
    import matplotlib.pyplot as plt
    import plot_style as ps
    from astropy.coordinates import SkyCoord
    scan_law = None
    if Path(scan_law_path).exists():
        from gaia_asteroseismology.observations.scan_law import ScanLaw
        scan_law = ScanLaw.read(scan_law_path)
    with np.load(path) as f:
        sid, y, m, t = f["source_id"], f["y"], f["mask"].astype(bool), f["t"]
    yz = np.where(m, y, np.nan)
    med = np.nanmedian(yz, 1)
    mad = 1.4826 * np.nanmedian(np.abs(yz - med[:, None]), 1)
    dev = (yz - med[:, None]) / mad[:, None]
    b = t + TIME_TO_BJD
    ra, dec = hp.pix2ang(2**12, np.asarray(sid, np.int64) // ps.GAIA_ID_SHIFT, nest=True, lonlat=True)
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    x, yy = np.radians(-((g.l.deg + 180) % 360 - 180)), np.radians(g.b.deg)
    windows = [(lo, hi, "dimming") for lo, hi in DR4_COMMON_DIMMING_WINDOWS] + \
              [(lo, hi, "bright") for lo, hi in DR4_COMMON_BRIGHT_WINDOWS]
    names = []
    with ps.style():
        for k, (lo, hi, kind) in enumerate(windows):
            fig = plt.figure(figsize=(ps.WIDTH, 3.4))
            ax = ps.sky_axes(fig, 111)
            w = m & (b >= lo) & (b < hi)
            hit = (dev < -5) if kind == "dimming" else (dev > 5)
            seen, flagged = w.any(1), (w & hit).any(1)
            ax.scatter(x[seen & ~flagged], yy[seen & ~flagged], s=0.5, color="0.72", rasterized=True, lw=0, zorder=3)
            ax.scatter(x[flagged], yy[flagged], s=1.4, color=ps.COLOURS[3] if kind == "dimming" else ps.COLOURS[2],
                       rasterized=True, lw=0, zorder=4)
            if scan_law is not None:
                step = 1.0 if hi - lo > 3 else 0.5               # one a day (half a day in a short window)
                circles = scan_circles(scan_law, lo - TIME_TO_BJD, hi - TIME_TO_BJD, step)
                cmap = plt.get_cmap("viridis")
                for j, (tc, cl, cb) in enumerate(circles):
                    cx = np.radians(-((cl + 180) % 360 - 180))
                    cut = np.flatnonzero(np.abs(np.diff(cx)) > np.pi) + 1      # no line across the map's edge
                    for seg_x, seg_y in zip(np.split(cx, cut), np.split(np.radians(cb), cut), strict=True):
                        ax.plot(seg_x, seg_y, color=cmap(j / max(len(circles) - 1, 1)), lw=2.2, alpha=0.3, zorder=5,
                                solid_capstyle="round")
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, hi - lo))
                cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
                cbar.set_label("Scan circle: days into the window", fontsize=9)
            word = "dimming" if kind == "dimming" else "brighter"
            ax.set_title(f"BJD 2\\,45{lo:.0f}--{hi:.0f}: {int(seen.sum()):,} observed, "
                         f"{int(flagged.sum()):,} {word} by $>5\\sigma$", fontsize=10, loc="left")
            name = f"qo03_{k + 1}_sky_{lo:.0f}_{hi:.0f}.pdf"
            ps.save(fig, name, write)
            names.append(name)
    return names


def main():
    st = per_star()
    cat = catalogue(st)
    order = np.argsort(-cat["r"])
    cat = {k: v[order] for k, v in cat.items()}
    support.DATA.mkdir(parents=True, exist_ok=True)
    np.savez(support.DATA / "dr4_quiet_outliers.npz", **cat)
    cols = ("source_id", "G", "bp_rp", "n", "q", "r", "f_out", "f_dip", "f_high", "max_dev", "eta", "hot_pixel_top",
            "episode", "kind")
    with open(support.DATA / "dr4_quiet_outliers.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(cat["source_id"].size):
            fh.write(",".join(str(cat[c][i]) for c in cols) + "\n")
    kinds, counts = np.unique(cat["kind"], return_counts=True)
    n = cat["source_id"].size
    print(f"{n} of {st['source_id'].size} quiet stars are not quiet:", dict(zip(kinds.tolist(), counts.tolist())))
    print(f"hot pixels' top stars: {int(cat['hot_pixel_top'].sum())}, of which r > {R_MIN:g}: "
          f"{int((cat['hot_pixel_top'] & (cat['r'] > R_MIN)).sum())}")
    nums = {"qoStars": f"{n:,}".replace(",", r"\,"), "qoShare": f"{100 * n / st['source_id'].size:.2f}",
            "qoHotTop": str(int(cat["hot_pixel_top"].sum())), "qoRmin": f"{R_MIN:g}",
            "qoEpisodes": str(int(cat["episode"].sum())), "qoAboveTwice": str(int((cat["max_dev"] > 1).sum())),
            **{f"qo{k.replace('-', ' ').title().replace(' ', '')}": str(int(c)) for k, c in zip(kinds, counts, strict=True)}}
    nums.update(noise_numbers(st))
    for k in sorted(nums):
        print(k, nums[k])
    support.replace_numbers("qo", nums)
    support.save_numbers(common_dimming())
    for sid, label in examples_figure(cat):
        print("qo01:", label, sid)
    return cat


if __name__ == "__main__":
    main()
