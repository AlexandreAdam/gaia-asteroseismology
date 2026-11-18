"""
Study 38: what DR3's luminous giants look like. (notes/forecast.tex, "What DR3 says".)

Context for study 37's counts: where its giants sit in the Hertzsprung–Russell diagram, what metallicities Gaia
measures for them, and to which of the Galaxy's components they belong. One query to the Gaia archive (anonymous),
star by star, with study 37's cuts (query A) on a random tenth of DR3 (``random_index`` < 1.81 × 10⁸):

  G ∈ [6, 14], G_BP − G_RP > 1, ϖ > 0, ϖ/σ_ϖ > 5, RUWE < 1.4, M_G' = G + 5 log₁₀ ϖ − 10 < 1 (ϖ in mas, extinction not
  corrected), with position, proper motion, radial velocity, and (left join) the astrophysical parameters'
  metallicities: [M/H] from the RVS spectra (GSP-Spec, Recio-Blanco et al. 2023) and from the BP/RP spectra and the
  parallax (GSP-Phot, Andrae et al. 2023; noisier, and biased for cool giants).

The HR diagram shows every star of the sample as a dot, coloured by the local density of the sample (a grid of 0.01
mag in colour and 0.02 in M_G', smoothed by a Gaussian of one cell), the densest drawn last;
the sparsest 5 % saturate to black. The metallicities and components
use its luminous part, M_G' < 0.

**Which component a star belongs to.** Position alone does not tell: the thin disc, the thick disc and the halo overlap
everywhere near the Sun, and the forecast's model only gives each a density. What separates them is how stars move and
what they are made of. Kinematics: a star's velocity in Galactocentric cylindrical components at its own position,
v_R (radial, outward), v_φ (along rotation), v_z (toward the north pole), relative to circular rotation
(v_φ − V_c); the thin disc moves within ~70 km/s of circular rotation, the thick disc lags by 70–180 km/s, halo stars
move faster (Toomre diagram; Bensby et al. 2003, 2014, as simple cuts on the peculiar speed
|(v_R, v_φ − V_c, v_z)|). Cylindrical, not the heliocentric Cartesian (U, V, W): for giants kpc away the directions
of rotation and of the Galactic centre turn, and fixed Cartesian axes would mix rotation into the radial component
and read the turn as a lag. Chemistry: at a given [M/H] the thick disc is richer in α-elements ([α/Fe] ≈ 0.2–0.3
against ≈ 0 for the thin disc). Both are shown; the kinematic cut labels the stars,
within 2 kpc only: at ϖ/σ_ϖ = 5 a distance error of 20 % turns a distant star's reflex of the Sun's motion into tens of
km/s of spurious velocity (the halo's share grows from 0 within 1 kpc to 17 % at 4–8 kpc, which no real halo does).

GSP-Spec's [M/H] is used with its quality flags' first 13 characters all 0 (the "best" sample of Recio-Blanco et al.
2023, Sect. 9.1.1; this also drops the cool K and M giants whose parameters the pipeline had to correct), and calibrated
against the raw log g, as giants' metallicities come out low (their Eqs. 2–3, Tables 3–4, arXiv v1):

    [M/H]  += 0.274 − 0.1373 g − 0.0050 g² + 0.0048 g³,
    [α/Fe] += −0.2838 + 0.3713 g − 0.1236 g² + 0.0106 g³ + 0.0002 g⁴     (only for 0.84 ≤ g ≤ 4.44; else dropped),

with g = log g from GSP-Spec. To check against the published version (A&A 674, A29).

**Fetching.** The archive returns at most 50 000 rows a query and cuts long scans after about a minute (a short table
or an HTTP 500), so the sample comes in slices of source_id, which is indexed and orders the sky by HEALPix: one per
level-1 pixel (48), a slice that keeps failing split into its four sub-pixels, down to level 3. One aggregate query
counts the sample per level-3 pixel first; a slice whose rows fall short of its count is fetched again. Each slice is
saved as it arrives (data/dr3_giants_slices/), so a rerun resumes.

Usage: ``python studies/38_dr3_context.py --fetch`` (the query; cached in data/dr3_giants.npz), then
``python studies/38_dr3_context.py`` (figures ag01–ag03, numbers ``ctx…``).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import study_support as support

QUERY_GIANTS = """
SELECT g.l, g.b, g.ra, g.dec, g.parallax, g.pmra, g.pmdec, g.radial_velocity, g.phot_g_mean_mag, g.bp_rp,
       ap.mh_gspspec, ap.alphafe_gspspec, ap.logg_gspspec, ap.teff_gspspec, ap.flags_gspspec,
       ap.mh_gspphot, ap.teff_gspphot
FROM gaiadr3.gaia_source AS g LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id
WHERE g.source_id >= {lo} AND g.source_id < {hi} AND g.random_index < 181170977
  AND g.phot_g_mean_mag BETWEEN 6 AND 14 AND g.bp_rp > 1.0
  AND g.parallax > 0 AND g.parallax_over_error > 5 AND g.ruwe < 1.4
  AND g.parallax < POWER(10, (11 - g.phot_g_mean_mag) / 5)
"""
GIANTS_CACHE = support.ROOT / "data" / "dr3_giants.npz"
SLICES = support.ROOT / "data" / "dr3_giants_slices"
LEVEL3 = 2**53                    # source_id span of one level-3 HEALPix pixel (2^35 · 4^9); 768 of them
V_CIRCULAR = 229.0                # km/s
THIN_MAX, THICK_MAX = 70.0, 180.0                 # km/s, the Toomre cuts (module docstring)
KINEMATIC_MAX_DIST = 2.0                          # kpc: farther, distance errors inflate the velocities (docstring)
COMPONENTS = ("thin disc", "thick disc", "halo")
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 15}


def fetch_table(query, tries):
    """One archive job, retried; None if it keeps failing (HTTP 500s, dropped connections)."""
    from astroquery.gaia import Gaia
    for attempt in range(tries):
        try:
            return Gaia.launch_job_async(query).get_results()
        except Exception as error:                     # noqa: BLE001 (the archive's errors are bare HTTP 500s)
            print(f"  attempt {attempt + 1}: {error!r:.80}", flush=True)
            time.sleep(10)
    return None


def as_arrays(table) -> dict:
    out = {}
    for col in table.colnames:
        if table[col].dtype.kind in "SUO":
            out[col] = np.asarray(np.ma.filled(table[col], ""), str)
        else:
            out[col] = np.ma.filled(np.ma.asarray(table[col]).astype(float), np.nan)
    return out


def fetch_range(lo, hi, expected) -> list[dict]:
    """The sample's stars with lo ≤ source_id / LEVEL3 < hi: from the slice cache if there, else from the archive;
    a range that keeps failing or coming back short is split in four (module docstring)."""
    path = SLICES / f"{lo:03d}_{hi:03d}.npz"
    want = sum(expected.get(k, 0) for k in range(lo, hi))
    if path.exists():
        return [dict(np.load(path))]
    quarter = (hi - lo) // 4
    children = [(lo + i * quarter, lo + (i + 1) * quarter) for i in range(4)] if quarter else []
    if want == 0:
        return []
    if not any((SLICES / f"{a:03d}_{b:03d}.npz").exists() for a, b in children):
        query = QUERY_GIANTS.format(lo=lo * LEVEL3, hi=hi * LEVEL3).strip()
        for _ in range(2):
            table = fetch_table(query, tries=2)
            if table is not None and len(table) == want:
                arrays = as_arrays(table)
                np.savez(path, **arrays)
                print(f"pixels {lo}–{hi - 1}: {want} stars", flush=True)
                return [arrays]
            print(f"  pixels {lo}–{hi - 1}: {'failed' if table is None else f'{len(table)} of {want}'}", flush=True)
        if not children:
            raise RuntimeError(f"level-3 pixel {lo} keeps failing")
        print(f"  splitting pixels {lo}–{hi - 1}", flush=True)
    return [part for a, b in children for part in fetch_range(a, b, expected)]


def fetch():
    """The sample, slice by slice (module docstring), concatenated into one cache of plain arrays."""
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    SLICES.mkdir(parents=True, exist_ok=True)
    counts_path = SLICES / "counts.npz"
    if counts_path.exists():
        counts = dict(np.load(counts_path))
    else:
        body = QUERY_GIANTS[QUERY_GIANTS.index("FROM"):].format(lo=0, hi=768 * LEVEL3).strip()
        table = fetch_table(f"SELECT FLOOR(g.source_id / {LEVEL3}) AS k, COUNT(*) AS n {body} GROUP BY k", tries=4)
        if table is None:
            raise RuntimeError("the count query keeps failing")
        counts = {"k": np.asarray(table["k"], int), "n": np.asarray(table["n"], int)}
        np.savez(counts_path, **counts)
    expected = {int(k): int(n) for k, n in zip(counts["k"], counts["n"])}
    print(f"expected: {sum(expected.values())} stars", flush=True)
    parts = [part for pixel in range(48) for part in fetch_range(16 * pixel, 16 * (pixel + 1), expected)]
    out = {col: np.concatenate([p[col] for p in parts]) for col in parts[0]}
    assert len(out["l"]) == sum(expected.values())
    np.savez(GIANTS_CACHE, query=QUERY_GIANTS.strip(), **out)
    print(f"sample: {len(out['l'])} stars")


def velocities(d):
    """Galactocentric cylindrical velocity (v_R, v_φ − V_c, v_z) at each star's own position [km/s]: v_R radial
    (outward), v_φ along rotation, v_z toward the north pole. Galactocentric frame: astropy's defaults (R₀ = 8.122 kpc, the Sun's
    velocity from GRAVITY and the proper motion of Sgr A*); flat rotation curve V_c = 229 km/s (Eilers et al. 2019).
    For a star at the Sun this is the usual (−U, V, W) relative to the LSR; for giants kpc away the local direction
    of rotation turns, and fixed Cartesian axes would mistake that turn for a lag."""
    import astropy.units as u
    from astropy.coordinates import ICRS, Galactocentric, SkyCoord
    c = SkyCoord(ra=d["ra"] * u.deg, dec=d["dec"] * u.deg, distance=(1.0 / d["parallax"]) * u.kpc,
                 pm_ra_cosdec=d["pmra"] * u.mas / u.yr, pm_dec=d["pmdec"] * u.mas / u.yr,
                 radial_velocity=d["radial_velocity"] * u.km / u.s, frame=ICRS).transform_to(Galactocentric())
    x, y = c.x.to(u.kpc).value, c.y.to(u.kpc).value
    vx, vy, vz = (c.velocity.d_x.to(u.km / u.s).value, c.velocity.d_y.to(u.km / u.s).value,
                  c.velocity.d_z.to(u.km / u.s).value)
    r = np.hypot(x, y)
    return np.array([(x * vx + y * vy) / r, (y * vx - x * vy) / r - V_CIRCULAR, vz])


def classify(v):
    """Each star's component from its peculiar speed (module docstring)."""
    speed = np.sqrt(np.sum(v**2, axis=0))
    return np.select([speed < THIN_MAX, speed < THICK_MAX], [0, 1], 2)


MH_CALIBRATION = (0.274, -0.1373, -0.0050, 0.0048)
ALPHA_CALIBRATION = (-0.2838, 0.3713, -0.1236, 0.0106, 0.0002)
ALPHA_LOGG = (0.84, 4.44)


def calibrate_spec(d):
    """GSP-Spec's [M/H] and [α/Fe] calibrated against log g (module docstring), in place."""
    g = d["logg_gspspec"]
    d["mh_gspspec"] = d["mh_gspspec"] + np.polynomial.polynomial.polyval(g, MH_CALIBRATION)
    alpha = d["alphafe_gspspec"] + np.polynomial.polynomial.polyval(g, ALPHA_CALIBRATION)
    d["alphafe_gspspec"] = np.where((g >= ALPHA_LOGG[0]) & (g <= ALPHA_LOGG[1]), alpha, np.nan)


def best_spec(d):
    """GSP-Spec's best sample: the first 13 quality flags all 0 (module docstring)."""
    flags = d["flags_gspspec"]
    return np.array([f[:13] == "0" * 13 for f in flags]) & np.isfinite(d["mh_gspspec"])


def absolute_magnitude(g):
    """M_G' = G + 5 log₁₀ ϖ − 10, ϖ in mas (extinction not corrected)."""
    return g["phot_g_mean_mag"] + 5 * np.log10(g["parallax"]) - 10


def density(colour, mg, d_colour=0.01, d_mg=0.02, smooth=1.0):
    """Each star's local density [stars per mag²]: the sample on a fine grid (0.01 mag in colour, 0.02 in M_G'),
    smoothed by a Gaussian of ``smooth`` cells, read at the star's cell (module docstring)."""
    from scipy.ndimage import gaussian_filter
    c_edges = np.arange(colour.min(), colour.max() + d_colour, d_colour)
    m_edges = np.arange(mg.min(), mg.max() + d_mg, d_mg)
    h, _, _ = np.histogram2d(colour, mg, [c_edges, m_edges])
    h = gaussian_filter(h, smooth) / (d_colour * d_mg)
    ci = np.clip(np.searchsorted(c_edges, colour, side="right") - 1, 0, h.shape[0] - 1)
    mi = np.clip(np.searchsorted(m_edges, mg, side="right") - 1, 0, h.shape[1] - 1)
    return h[ci, mi]


TIP_BAND = (-3.8, -3.0)    # M_G' of the RGB tip in this sample, |b| ≥ 20°: the luminosity function's sharpest drop,
                           # −3.2 to −3.9 depending on colour (few stars; a band, not a measurement)


def label(ax, high_latitude):
    """The HR diagram's regions: red clump, RGB, its tip, the AGB above it, the M giants, and the dust's reddening."""
    blue = support.COLORS[0]
    kw = dict(fontsize=17, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.axhspan(*TIP_BAND, color=blue, alpha=0.12, lw=0)
    ax.text(4.95, TIP_BAND[1] + 0.1, "RGB tip", color=blue, ha="right", va="top", **kw)
    ax.text(1.05, -4.6, "above the tip:\nAGB stars only", color=blue, ha="left", va="center", **kw)
    ax.annotate("red clump", xy=(1.3, 0.55), xytext=(2.2, 0.75), color=blue, va="center",
                arrowprops=dict(arrowstyle="->", color=blue, lw=2), **kw)
    ax.annotate("red giant branch", xy=(1.75, -1.6), xytext=(3.0, -2.5), color=blue, va="center",
                arrowprops=dict(arrowstyle="->", color=blue, lw=2), **kw)
    if high_latitude:
        ax.text(3.6, -1.0, "M giants\n(cool RGB and AGB,\nmany variable)", color=blue, ha="center", va="center", **kw)
    else:
        ax.annotate("", xy=(3.4 + 0.84, -0.6 + 1.6), xytext=(3.4, -0.6),
                    arrowprops=dict(arrowstyle="->", color=blue, lw=2.5))
        ax.text(3.45, -0.75, "dust: $A_V = 2$", color=blue, ha="left", va="bottom", **kw)


def figure_hr(g):
    """The sample's stars as dots in colour and M_G', coloured by their neighbours, the densest drawn last."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    colour, mg = g["bp_rp"], absolute_magnitude(g)
    high = np.abs(g["b"]) >= 20
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(17, 8), sharey=True)
        for ax, sel, title in ((axes[0], np.ones_like(high, dtype=bool), "all"), (axes[1], high, r"$|b| \geq 20^\circ$ (little dust)")):
            n = density(colour[sel], mg[sel])
            order = np.argsort(n, kind="stable")
            lo, hi = np.percentile(n, [5, 99.9])
            im = ax.scatter(colour[sel][order], mg[sel][order], c=n[order], s=2.0, lw=0, cmap="magma",
                            norm=LogNorm(lo, hi))
            label(ax, high_latitude=sel is high)
            ax.set(xlim=(1.0, 5.0), ylim=(1.0, -6.0), xlabel=r"$G_{BP} - G_{RP}$ [mag]", title=title)
            fig.colorbar(im, ax=ax, label=r"stars per mag$^2$", pad=0.02)
        axes[0].set_ylabel(r"$M_G'$ (from parallax, no extinction)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ag01_dr3_hr.pdf")
        plt.close(fig)


def figure_metallicity(g, comp, spec):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
        bins = np.arange(-2.5, 0.81, 0.05)
        both = np.isfinite(g["mh_gspphot"]) & spec
        axes[0].hist(g["mh_gspspec"][spec], bins, histtype="step", lw=3, color=support.COLORS[0], density=True,
                     label="RVS spectra (calibrated)")
        axes[0].hist(g["mh_gspphot"][np.isfinite(g["mh_gspphot"])], bins, histtype="step", lw=3,
                     color=support.COLORS[3], density=True, label="BP/RP (GSP-Phot)")
        axes[0].set(xlabel="[M/H]", ylabel="density", title="the two metallicities")
        axes[0].legend(frameon=False, loc="upper left")
        axes[1].hexbin(g["mh_gspspec"][both], g["mh_gspphot"][both], gridsize=60, bins="log", cmap="Greys",
                       extent=(-2.5, 0.8, -2.5, 0.8))
        axes[1].plot([-2.5, 0.8], [-2.5, 0.8], color=support.COLORS[3], lw=2)
        axes[1].set(xlabel="[M/H], RVS spectra", ylabel="[M/H], BP/RP", title="same stars")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ag02_dr3_metallicity.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
        v = velocities(g)
        has_rv = np.isfinite(g["radial_velocity"])
        colors = [support.COLORS[0], support.COLORS[1], support.COLORS[3]]
        for k, name in enumerate(COMPONENTS):
            sel = has_rv & (comp == k)
            axes[0].scatter(v[1][sel], np.hypot(v[0][sel], v[2][sel]), s=6, alpha=0.3, color=colors[k],
                            rasterized=True)
            axes[0].scatter([], [], s=60, color=colors[k], label=name)
        t = np.linspace(0, np.pi, 200)
        for r in (THIN_MAX, THICK_MAX):
            axes[0].plot(r * np.cos(t), r * np.sin(t), color="k", lw=1.5, ls="--")
        axes[0].set(xlim=(-400, 150), ylim=(0, 400), aspect="equal", xlabel=r"$v_\phi - V_c$ [km/s]",
                    ylabel=r"$\sqrt{v_R^2 + v_z^2}$ [km/s]", title="Toomre diagram")
        axes[0].legend(frameon=False, loc="upper left", markerscale=1)
        ok = spec & has_rv & np.isfinite(g["alphafe_gspspec"])
        for k in range(3):
            sel = ok & (comp == k)
            axes[1].scatter(g["mh_gspspec"][sel], g["alphafe_gspspec"][sel], s=6, alpha=0.3, color=colors[k],
                            rasterized=True)
        axes[1].set(xlim=(-2.5, 0.7), ylim=(-0.3, 0.7), xlabel="[M/H]", ylabel=r"[$\alpha$/Fe]",
                    title="what they are made of")
        bins = np.arange(-2.5, 0.81, 0.1)
        for k, name in enumerate(COMPONENTS):
            sel = spec & has_rv & (comp == k)
            axes[2].hist(g["mh_gspspec"][sel], bins, histtype="step", lw=3, color=colors[k], label=name)
        axes[2].set(yscale="log", xlabel="[M/H]", ylabel="giants per 0.1 dex", title="metallicity by component")
        axes[2].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ag03_dr3_components.pdf")
        plt.close(fig)


def main():
    if "--fetch" in sys.argv:
        fetch()
        return
    support.apply_style()
    sample = dict(np.load(GIANTS_CACHE))
    figure_hr(sample)
    lum = absolute_magnitude(sample) < 0                                  # the luminous part (module docstring)
    g = {k: v[lum] for k, v in sample.items() if np.ndim(v)}
    calibrate_spec(g)
    near = np.isfinite(g["radial_velocity"]) & (1.0 / g["parallax"] < KINEMATIC_MAX_DIST)
    comp = np.full(len(g["l"]), -1)
    comp[near] = classify(velocities({k: v[near] for k, v in g.items()}))
    spec = best_spec(g)
    figure_metallicity(g, comp, spec)
    numbers = {"ctxSample": support.sci(len(sample["l"]), 1), "ctxGiants": support.sci(len(g["l"]), 1),
               "ctxGiantsNear": support.sci(near.sum(), 1), "ctxGiantsSpec": support.sci(spec.sum(), 1),
               "ctxGiantsPhot": support.sci(np.isfinite(g["mh_gspphot"]).sum(), 1)}
    for k, name in zip(range(3), ("Thin", "Thick", "Halo")):
        sel = comp == k
        numbers[f"ctxShare{name}"] = f"{100 * sel.sum() / near.sum():.0f}"
        numbers[f"ctxMedianMh{name}"] = f"{np.median(g['mh_gspspec'][spec & sel]):+.2f}"
        numbers[f"ctxSpec{name}"] = f"{(spec & sel).sum():d}"
    for key, value in numbers.items():
        print(f"{key:20s} {value}")
    support.replace_numbers("ctx", numbers)


if __name__ == "__main__":
    main()
