"""The project's plotting style: import it before plotting, so every figure looks the same.

    import plot_style as ps
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.0))
        ...
        ps.save(fig, "dr01_sample.pdf")

* ``style()``: SciencePlots' "science" style (LaTeX text, so figures share the documents' font), large type (labels 13
  pt, ticks and legends 11 pt) for figures drawn at ``WIDTH``, a page's text width, so that they print at true size;
* ``COLOURS``: the palette (SciencePlots' own, as ``study_support.COLORS``);
* colormaps from colorcet (Kovesi's perceptually uniform maps; Alexandre's preference over matplotlib's, 2026-12-03):
  ``SEQUENTIAL`` (the default inside ``style()``), ``SEQUENTIAL_LIGHT`` (white to dark, densities), ``DIVERGING``
  (blue-white-red), ``GREYS``, ``BLUES``; ``colormap(name)`` turns a matplotlib name into its colorcet counterpart, which
  ``sky_map`` and ``hr_density`` apply to what they are given;
* ``hr_axes``, ``hr_figure``: an HR diagram, square, temperature on a log scale ticked in kelvin, at full width;
* ``sky_map``: a HEALPix map on a Mollweide projection in Galactic coordinates, longitude growing to the left (the
  astronomers' convention), the graticule labelled in degrees, a horizontal colorbar beneath with its label and units;
* ``pixel_means``: per-star values averaged in HEALPix pixels from the stars' Gaia source_id alone (a source_id holds its
  star's level-12 nested pixel in ICRS: ``source_id // 2**35``), so a million stars need no positions;
* ``save``: tight bounding box, into ``figures/``.

Time series: times as BJD_TCB − 2 450 000 (``bjd``, ``time_axis``: the calendar year on top), fluxes as ΔF/F in parts
per thousand (``FLUX_LABEL``, ``PPT``), power in ppt² (``POWER_LABEL``), frequencies in µHz.

Labels: say what is plotted in words, with its units in brackets ("Excess white noise [10⁻³]", "Galactic latitude"),
a symbol only beside the words; a colorbar always carries its quantity and units.
"""
from __future__ import annotations

import contextlib

import numpy as np

WIDTH = 7.0                     # inches: a page's text width, the figures printed at true size
FONTS = {"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
         "legend.fontsize": 11, "lines.linewidth": 1.8, "lines.markersize": 6, "savefig.dpi": 300,
         "legend.frameon": False}
COLOURS = ("#0C5DA5", "#00B945", "#FF9500", "#FF2C00", "#845B97", "#474747", "#9e9e9e")
GAIA_ID_SHIFT = 2**35           # source_id // 2**35: the level-12 nested HEALPix pixel (ICRS)
# colorcet's maps (registered by importing colorcet as "cet_<name>"); module docstring
SEQUENTIAL = "cet_CET_L20"         # linear_kbgoy_20_95_c57: dark blue to yellow, in place of viridis
SEQUENTIAL_LIGHT = "cet_CET_L17"   # linear_worb_100_25_c53: white, orange, red, dark: densities (magma_r's place)
DIVERGING = "cet_CET_D1A"          # diverging_bwr_20_95_c54: blue, white, red, the ends dark (RdBu_r's place)
GREYS = "cet_CET_L1_r"             # linear_grey: white to black
BLUES = "cet_CET_L12"              # linear_blue_95_50_c20: pale to mid blue
_FROM_MATPLOTLIB = {"viridis": SEQUENTIAL, "cividis": SEQUENTIAL, "magma_r": SEQUENTIAL_LIGHT,
                    "inferno_r": SEQUENTIAL_LIGHT, "RdBu_r": DIVERGING, "coolwarm": DIVERGING, "bwr": DIVERGING,
                    "Greys": GREYS, "Blues": BLUES}


# Categories on a map (sky sectors, …): tab10 without orange and grey (orange marks held-out things), the colours of
# dr31's sector legend
CATEGORY_COLOURS = ("#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf")


def pixel_modes(source_id, values, level: int, n: int) -> np.ndarray:
    """The most common of the integers ``values`` (0 … n − 1; negative ones ignored) in each HEALPix pixel of
    ``level`` (nested, ICRS), from the stars' source_id; NaN where a pixel holds none. A category map's pixels: a mean
    would mix two categories on a border into a third."""
    pix = (np.asarray(source_id, np.int64) // GAIA_ID_SHIFT) >> (2 * (12 - level))
    v = np.asarray(values, int)
    ok = (v >= 0) & (v < n)
    counts = np.bincount(pix[ok] * n + v[ok], minlength=12 * 4**level * n).reshape(-1, n)
    return np.where(counts.sum(axis=1) > 0, np.argmax(counts, axis=1), np.nan)


def colormap(name: str) -> str:
    """The colorcet counterpart of a matplotlib colormap's name (``_FROM_MATPLOTLIB``), else ``name`` itself; colorcet
    is imported, so its "cet_" names exist."""
    import colorcet  # noqa: F401  (registers the "cet_" colormaps with matplotlib)
    return _FROM_MATPLOTLIB.get(name, name)


@contextlib.contextmanager
def style():
    """The project's figure style for everything plotted inside (module docstring)."""
    import colorcet  # noqa: F401  (registers the "cet_" colormaps)
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401  (registers the "science" style)
    with plt.style.context("science"), plt.rc_context({**FONTS, "image.cmap": SEQUENTIAL}):
        yield


def save(fig, name: str, write: bool = True):
    """Tight layout, saved under ``figures/`` (``study_support.FIGURES``), and closed."""
    import matplotlib.pyplot as plt
    import study_support as support
    fig.tight_layout()
    if write:
        fig.savefig(support.FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def pixel_means(source_id, values, level: int) -> np.ndarray:
    """The mean of ``values`` in each HEALPix pixel of ``level`` (nested, ICRS), from the stars' Gaia source_id; NaN where
    a pixel holds no star. (12 · 4^level pixels.)"""
    pix12 = np.asarray(source_id, np.int64) // GAIA_ID_SHIFT
    pix = pix12 >> (2 * (12 - level))
    n = 12 * 4**level
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    total = np.bincount(pix[ok], weights=v[ok], minlength=n)
    count = np.bincount(pix[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _galactic_grid(n_lon: int = 720, n_lat: int = 360):
    """A (b, l) grid over the sky in degrees, l from +180 at the left edge to −180 at the right (l growing leftward), and
    each point's ICRS (ra, dec)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    l_edges = np.linspace(180.0, -180.0, n_lon + 1)
    b_edges = np.linspace(-90.0, 90.0, n_lat + 1)
    lc, bc = 0.5 * (l_edges[1:] + l_edges[:-1]), 0.5 * (b_edges[1:] + b_edges[:-1])
    L, B = np.meshgrid(lc, bc)
    c = SkyCoord(l=L.ravel() * u.deg, b=B.ravel() * u.deg, frame="galactic").icrs
    return l_edges, b_edges, c.ra.deg.reshape(L.shape), c.dec.deg.reshape(L.shape)


def sky_axes(fig, position=111, latitude_label: bool = True):
    """A Mollweide axis in Galactic coordinates, longitude growing to the left, the graticule labelled in degrees (the
    longitudes inside the map, black with a white halo so that they read over any colour)."""
    import matplotlib.patheffects as pe
    ax = fig.add_subplot(position, projection="mollweide")
    ticks = np.array([-120, -60, 0, 60, 120])
    ax.set_xticks(np.radians(ticks))
    ax.set_xticklabels([])                                                     # drawn below, small and grey
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
    ax.set_yticklabels([rf"${v:+d}^\circ$" if v else r"$0^\circ$" for v in (-60, -30, 0, 30, 60)])
    halo = [pe.withStroke(linewidth=1.5, foreground="white", alpha=0.7)]
    for t in ticks:                       # x = −l: 120° on the left, 240° right; just under the equator, out of the way
        ax.text(np.radians(t), np.radians(-4), rf"${(-t) % 360:d}^\circ$", ha="center", va="top", fontsize=8,
                color="0.2", path_effects=halo, zorder=5)
    ax.grid(True, color="0.55", lw=0.5, alpha=0.7)
    ax.set_xlabel(r"Galactic longitude $\ell$")
    if latitude_label:
        ax.set_ylabel(r"Galactic latitude $b$")
    return ax


def sky_map(fig, position, healpix_map, label: str, nest: bool = True, cmap: str = SEQUENTIAL, vmin=None, vmax=None,
            log: bool = False, centre: float | None = None, title: str | None = None, latitude_label: bool = True,
            categories: list[str] | None = None, colours=None):
    """A HEALPix map (ICRS; ``nest``: nested order) on a Galactic Mollweide axis (``sky_axes``) with a horizontal
    colorbar labelled ``label`` (the quantity and its units). ``log``: a logarithmic colour scale; ``centre``: a
    diverging scale symmetric about that value (``cmap`` should then be diverging). ``categories``: the map holds
    integers 0 … n − 1, one colour each (``colours``, else ``CATEGORY_COLOURS``), the colorbar one block per category
    with its name centred under it. Empty pixels (NaN) are left white. Returns the axis."""
    import healpy as hp
    import matplotlib.colors as mcolors
    m = np.asarray(healpix_map, float)
    nside = hp.npix2nside(m.size)
    l_edges, b_edges, ra, dec = _galactic_grid()
    img = m[hp.ang2pix(nside, ra, dec, nest=nest, lonlat=True)]
    finite = img[np.isfinite(img)]
    if categories is not None:
        n_cat = len(categories)
        cmap = mcolors.ListedColormap(list(colours if colours is not None else CATEGORY_COLOURS)[:n_cat])
        norm = mcolors.BoundaryNorm(np.arange(n_cat + 1) - 0.5, n_cat)
    elif log:
        norm = mcolors.LogNorm(vmin=vmin or np.nanpercentile(finite, 1), vmax=vmax or np.nanpercentile(finite, 99))
    elif centre is not None:
        half = np.nanpercentile(np.abs(finite - centre), 99) if finite.size else 1.0
        norm = mcolors.TwoSlopeNorm(vcenter=centre, vmin=vmin if vmin is not None else centre - half,
                                    vmax=vmax if vmax is not None else centre + half)
    else:
        norm = mcolors.Normalize(vmin=vmin if vmin is not None else np.nanpercentile(finite, 1),
                                 vmax=vmax if vmax is not None else np.nanpercentile(finite, 99))
    ax = sky_axes(fig, position, latitude_label)
    x = -np.radians(l_edges)                                                     # x = −l, l growing leftward
    y = np.radians(b_edges)
    mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(img), cmap=cmap if categories is not None else colormap(cmap),
                         norm=norm, shading="flat",
                         rasterized=True)
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.12, fraction=0.06, aspect=35)
    cb.set_label(label)
    if categories is not None:
        cb.set_ticks(np.arange(len(categories)), labels=list(categories))
        cb.ax.xaxis.set_tick_params(which="minor", bottom=False, top=False)
        cb.ax.xaxis.set_tick_params(which="major", length=0)
    if log:                                         # a few round values, no crowded minor labels
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        lo, hi = norm.vmin, norm.vmax
        if hi / lo < 10:                            # under a decade: round values inside, so more than one shows
            from matplotlib.ticker import FixedLocator
            nice = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2, 3, 4, 5, 6, 8])
            decade = 10.0 ** np.floor(np.log10(lo))
            ticks = np.concatenate([nice * decade, nice * decade * 10])
            cb.ax.xaxis.set_major_locator(FixedLocator(ticks[(ticks >= lo * 0.999) & (ticks <= hi * 1.001)]))
        else:
            cb.ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        cb.ax.xaxis.set_minor_formatter(NullFormatter())
    if title:
        ax.set_title(title, pad=10)
    return ax


# ---- time series ---------------------------------------------------------------------------------------------------
BJD_OFFSET = 2_450_000.0          # times shown as BJD − 2 450 000, the astronomers' habit
TIME_LABEL = r"Time [BJD$_{\rm TCB}$ $-$ 2\,450\,000]"
FLUX_LABEL = r"Relative flux $\Delta F/F$ [ppt]"            # parts per thousand (1 ppt ≈ 1.09 mmag)
POWER_LABEL = r"Power [ppt$^2$]"
PPT = 1e3                         # relative flux → ppt


def bjd(t_days):
    """Gaia's times (TCB days since 2010.0, ``conventions``; barycentric already) as BJD_TCB − 2 450 000."""
    from gaia_asteroseismology.conventions import TIME_REFERENCE_JD
    return np.asarray(t_days, float) + TIME_REFERENCE_JD - BJD_OFFSET


def time_axis(ax, years: bool = True):
    """Label a light curve's time axis (x in ``bjd`` units) and, with ``years``, add the calendar year along the top (unlabelled: the years say what they are)."""
    ax.set_xlabel(TIME_LABEL)
    if years:
        jd2000 = 2451545.0 - BJD_OFFSET                       # J2000.0; a Julian year is 365.25 days
        top = ax.secondary_xaxis("top", functions=(lambda x: 2000.0 + (x - jd2000) / 365.25,
                                                   lambda y: jd2000 + (y - 2000.0) * 365.25))
        top.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
        top.minorticks_off()
    return ax


# ---- the HR diagram ------------------------------------------------------------------------------------------------
HR_TEFF_TICKS = (3000, 3500, 4000, 4500, 5000, 6000)                 # K
T1_BOX = {"log_l": (2.5, 3.7), "teff": (3300.0, 5200.0)}             # T1's box until 2026-12-02 (domain.T1_BOX)
T1_BAND = {"log_l": (2.0, 3.4), "teff": (3300.0, 5200.0), "hot": (3.6802, -0.0816)}   # amortized.domain.T1 (no JAX)


def t1_hot_edge(log_l):
    """T1's hot edge T_hot(ℓ) [K]: log₁₀ T_hot = t_h + k (ℓ − 2.0), capped at 5200 K (``amortized.domain``)."""
    (t_h, k), l0 = T1_BAND["hot"], T1_BAND["log_l"][0]
    return np.minimum(10 ** (t_h + k * (np.asarray(log_l, float) - l0)), T1_BAND["teff"][1])


def t1_inside(teff, log_l):
    """Inside T1's band (``amortized.domain.T1.inside``)."""
    t, ll = np.asarray(teff, float), np.asarray(log_l, float)
    (l0, l1) = T1_BAND["log_l"]
    with np.errstate(invalid="ignore"):
        return (ll >= l0) & (ll <= l1) & (t >= T1_BAND["teff"][0]) & (t <= t1_hot_edge(ll))


def t1_outline(ax, colour="k", ls="--", lw=1.5, label=None):
    """T1's band on an HR diagram (T_eff on x): the hot edge, the luminosity edges and 3300 K."""
    ll = np.linspace(*T1_BAND["log_l"], 60)
    hot, cool = t1_hot_edge(ll), T1_BAND["teff"][0]
    return ax.plot(np.r_[hot, cool, cool, hot[0]], np.r_[ll, ll[-1], ll[0], ll[0]], color=colour, ls=ls, lw=lw,
                   zorder=5, label=label)
MIST_PHASES = {"rgb": 2.0, "cheb": 3.0, "eagb": 4.0, "tpagb": 5.0}   # MIST's phase codes (study 36)


def hr_axes(ax, teff_range=(2900, 6500), log_l_range=(0.5, 4.5)):
    """An HR diagram's axes, square: temperature growing to the left on a log scale, ticks in kelvin; log luminosity
    up. ``hr_figure`` gives one at a page's full width."""
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.set_xscale("log")
    ax.set_xlim(teff_range[1], teff_range[0])
    ax.set_ylim(*log_l_range)
    ax.xaxis.set_major_locator(FixedLocator([t for t in HR_TEFF_TICKS if teff_range[0] <= t <= teff_range[1]]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Effective temperature $T_{\rm eff}$ [K]")
    ax.set_ylabel(r"Luminosity $\log_{10}(L/L_\odot)$")
    ax.set_box_aspect(1)                     # square (Alexandre, 2026-12-03): a rectangular HR diagram misleads the eye
    return ax


def hr_figure(colorbar: bool = True):
    """One HR diagram at a page's full width, square (``hr_axes``), room for a colorbar on its right."""
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=(WIDTH, WIDTH * (0.86 if colorbar else 0.98)))


def hr_density(ax, teff, log_l, weights=None, bins=(160, 160), cmap=SEQUENTIAL_LIGHT, label="Stars per pixel",
               colorbar: bool = True, scatter_below: int = 3000, **scatter):
    """The stars on an HR diagram (``hr_axes``): a 2-D histogram in (log T_eff, log L) on a logarithmic colour scale, so
    that millions of stars cost one image; below ``scatter_below`` stars, the points themselves."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    t, ll = np.asarray(teff, float), np.asarray(log_l, float)
    ok = np.isfinite(t) & np.isfinite(ll) & (t > 0)
    if ok.sum() < scatter_below:
        return ax.scatter(t[ok], ll[ok], s=scatter.pop("s", 6), color=scatter.pop("color", "0.2"), lw=0, **scatter)
    x0, x1 = np.log10(sorted(ax.get_xlim())), sorted(ax.get_ylim())
    h, xe, ye = np.histogram2d(np.log10(t[ok]), ll[ok], bins=bins, range=[x0, x1],
                               weights=None if weights is None else np.asarray(weights, float)[ok])
    mesh = ax.pcolormesh(10 ** xe, ye, np.ma.masked_less_equal(h.T, 0), cmap=colormap(cmap), rasterized=True,
                         norm=mcolors.LogNorm(vmin=1, vmax=max(h.max(), 2)))
    if colorbar:
        plt.colorbar(mesh, ax=ax, label=label, fraction=0.05, pad=0.02)
    return mesh


def mist_tracks(cache=None):
    """MIST v1.2 isochrones from the base of the giant branch up (phases 2–5, log L > 0.5), every [Fe/H] and age, as
    plain arrays (cached in ``data/isochrones/hr_tracks.npz``; parsed once from the raw files, ~1 min)."""
    import study_support as support
    cache = cache or support.DATA / "isochrones" / "hr_tracks.npz"
    if cache.exists():
        return dict(np.load(cache))
    import pandas as pd
    out = {k: [] for k in ("feh", "log_age", "m_init", "log_teff", "log_l", "phase")}
    for path in sorted((support.DATA / "isochrones" / "raw").glob("*/*.iso.cmd")):
        tag = path.name.split("_feh_")[1].split("_")[0]
        feh = float(tag[1:]) * (-1 if tag[0] == "m" else 1)
        d = pd.read_csv(path, comment="#", sep=r"\s+", header=None, usecols=[1, 2, 4, 6, 33]).to_numpy()
        keep = (d[:, 4] >= 2) & (d[:, 4] <= 5) & (d[:, 3] > 0.5) & (d[:, 0] >= 8.0)
        d = d[keep]
        for k, col in (("log_age", 0), ("m_init", 1), ("log_teff", 2), ("log_l", 3), ("phase", 4)):
            out[k].append(d[:, col])
        out["feh"].append(np.full(len(d), feh))
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(cache, **arrays)
    return arrays


def hr_isochrones(ax, choices, tracks=None, colour="0.25", agb: bool = False, clump: bool = False,
                  labels: bool = True):
    """Isochrones over an HR diagram, discreet: thin dashed lines in one grey, one per (age in Gyr, [Fe/H]) in
    ``choices`` (the nearest of MIST's grid): the red giant branch (the asymptotic giant branch with ``agb``, the
    core-helium-burning loop with ``clump``). With ``labels``, each is named low on the diagram, where the branches
    are furthest apart ("3 Gyr, −0.5"), so no colour or legend is needed."""
    import matplotlib.patheffects as pe
    tr = tracks or mist_tracks()
    fehs, ages = np.unique(tr["feh"]), np.unique(np.round(tr["log_age"], 2))
    lines = []
    (x_hi, x_lo), (y_lo, y_hi) = ax.get_xlim(), ax.get_ylim()
    for i, (age_gyr, feh) in enumerate(choices):
        a = ages[np.argmin(np.abs(ages - np.log10(age_gyr * 1e9)))]
        f = fehs[np.argmin(np.abs(fehs - feh))]
        m = (np.round(tr["log_age"], 2) == a) & (tr["feh"] == f)
        for phases in ((2.0,),) + (((4.0, 5.0),) if agb else ()) + (((3.0,),) if clump else ()):
            s = m & np.isin(tr["phase"], phases)
            o = np.argsort(tr["m_init"][s])
            lines += ax.plot(10 ** tr["log_teff"][s][o], tr["log_l"][s][o], color=colour, lw=0.9, ls=(0, (5, 3)),
                             zorder=3)
        if labels:                                    # near the RGB's foot, each a little higher than the last
            rgb = m & (tr["phase"] == 2.0)
            t, ll = 10 ** tr["log_teff"][rgb], tr["log_l"][rgb]
            inside = (t > x_lo) & (t < x_hi) & (ll > y_lo) & (ll < y_hi)
            if inside.any():
                j = np.argmin(np.where(inside, np.abs(ll - (y_lo + (0.06 + 0.09 * i) * (y_hi - y_lo))), np.inf))
                ax.text(t[j], ll[j], f" {10 ** a / 1e9:.2g} Gyr, {f:+.1f}", fontsize=8, color=colour, ha="left",
                        va="bottom", rotation=0, zorder=5,
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white", alpha=0.7)])
    return lines


def hr_selection(ax, teff, log_l, selected, levels=(0.1, 0.5, 0.9), bins=(60, 60), box: bool = True, smooth=1.0,
                 colour="#0C5DA5"):
    """The selection function on an HR diagram: contours of the share of stars ``selected`` among all those given, in
    (log T_eff, log L) pixels (smoothed by ``smooth`` pixels), and T1's band dashed. Returns the contour set."""
    from scipy.ndimage import gaussian_filter
    t, ll, sel = np.asarray(teff, float), np.asarray(log_l, float), np.asarray(selected, bool)
    ok = np.isfinite(t) & np.isfinite(ll) & (t > 0)
    x0, x1 = np.log10(sorted(ax.get_xlim())), sorted(ax.get_ylim())
    kw = {"bins": bins, "range": [x0, x1]}
    n_all, xe, ye = np.histogram2d(np.log10(t[ok]), ll[ok], **kw)
    n_sel, _, _ = np.histogram2d(np.log10(t[ok & sel]), ll[ok & sel], **kw)
    a, s = gaussian_filter(n_all, smooth), gaussian_filter(n_sel, smooth)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(a > 0.5, s / a, np.nan)
    xc, yc = 10 ** (0.5 * (xe[1:] + xe[:-1])), 0.5 * (ye[1:] + ye[:-1])
    cs = ax.contour(xc, yc, share.T, levels=levels, colors=colour, linewidths=(1.0, 1.8, 1.0)[:len(levels)])
    ax.clabel(cs, fmt=lambda v: f"{100 * v:.0f}\\%", fontsize=9)
    if box:
        t1_outline(ax)
    return cs
