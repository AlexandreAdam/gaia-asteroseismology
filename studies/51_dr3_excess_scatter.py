"""
Study 51: how Gaia's per-epoch excess scatter varies over the sky and with magnitude, from DR3's mean photometry
(T1.15; the jitter's form, lab notebook A44). To query before the archive closes (2026-11-25 12:00 CET).

The instrument model's jitter j adds a white variance to every epoch's reported error. Whether it should depend on the
sky (crowding, the scanning pattern) or only on G (the detectors' window and gating regimes over G 8–13) is a question
DR3 can answer for all sources, although its epoch photometry covers only variables: ``gaia_source`` gives each star's
mean G flux F, the error of that mean σ_F and the number of CCD observations n, so that

    a = σ_F √n / F

is the star's per-CCD relative scatter (for a constant star, the noise; Gaia's mean error is the scatter of the epochs
over √n). Over non-variable stars (``phot_variable_flag`` not VARIABLE, RUWE < 1.4), the spread of a at fixed G across
the sky, against its change with G, says whether the jitter needs the sky. Aggregated in the archive, never star by
star: per level-4 HEALPix pixel (3072, from source_id), per 1-mag G bin (7.5–13.5) and per colour (BP − RP above or
below 0.85, our giants or not): the count and the sums of log₁₀ a and its square. Two queries (one per colour) per
level-1 pixel (48 slices of source_id), each slice saved as it arrives, so a rerun resumes; ~40 000 rows in all.

Usage (Alexandre, on a rusty login node or the laptop: network, the archive, anonymous):

    export GAIA_SEISMO_ROOT=~/ceph/gaia-seismo              # on rusty; outputs under data/dr3_excess_scatter/
    python studies/51_dr3_excess_scatter.py --check        # one slice, to see the query run
    python studies/51_dr3_excess_scatter.py --fetch        # the 48 slices -> table.npz
    python studies/51_dr3_excess_scatter.py --numbers      # (laptop) the sky against G -> numbers es…, figure
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402

OUT = support.ROOT / "data" / "dr3_excess_scatter"
LEVEL1 = 2**35 * 4**11                    # source_id span of one level-1 HEALPix pixel (48 of them)
LEVEL4_DIV = 2**35 * 4**8                 # source_id // this = the level-4 pixel
G_RANGE = (7.5, 13.5)
RED = 0.85
AMP = "LOG10(g.phot_g_mean_flux_error * SQRT(g.phot_g_n_obs) / g.phot_g_mean_flux)"
# No CASE in GROUP BY (the archive failed on it, 2026-11-23: "results is null"): one query per colour, grouped by
# Gaia's own HEALPix function and the aliases.
COLOURS = {1: f"g.bp_rp > {RED}", 0: f"g.bp_rp <= {RED}"}
QUERY = f"""SELECT GAIA_HEALPIX_INDEX(4, g.source_id) AS hpx4, FLOOR(g.phot_g_mean_mag) AS gbin, {{red}} AS red,
       COUNT(*) AS n, SUM({AMP}) AS s1, SUM(POWER({AMP}, 2)) AS s2
FROM gaiadr3.gaia_source AS g
WHERE g.source_id >= {{lo}} AND g.source_id < {{hi}} AND {{colour}}
  AND g.phot_g_mean_mag BETWEEN {G_RANGE[0]} AND {G_RANGE[1]}
  AND g.phot_variable_flag <> 'VARIABLE' AND g.ruwe < 1.4
  AND g.phot_g_mean_flux_error > 0 AND g.phot_g_n_obs > 0
GROUP BY hpx4, gbin"""


def slice_query(k: int, red: int = 1, lo: int | None = None, hi: int | None = None) -> str:
    lo = k * LEVEL1 if lo is None else lo
    hi = (k + 1) * LEVEL1 if hi is None else hi
    return QUERY.format(lo=lo, hi=hi, red=red, colour=COLOURS[red])


def fetch_slice(k: int):
    path = OUT / "slices" / f"{k:02d}.npz"
    if path.exists():
        return dict(np.load(path))
    parts = []
    for red in (1, 0):
        table = archive.fetch_table(slice_query(k, red), 6)
        if table is None:
            raise RuntimeError(f"slice {k}, colour {red} keeps failing")
        parts.append(archive.as_arrays(table))
    arrays = {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in parts[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"slice {k}: {arrays['n'].size} rows", flush=True)
    return arrays


def check():
    """One small piece first (a level-4 pixel's source_id range, one colour), then the first slice's red half."""
    small = slice_query(0, 1, lo=0, hi=LEVEL4_DIV)
    print(small)
    print(archive.fetch_table(small, 2))
    print(archive.fetch_table(slice_query(0, 1), 2))


def fetch() -> dict:
    parts = [fetch_slice(k) for k in range(48)]
    out = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    np.savez(OUT / "table.npz", **out)
    return out


def sky_versus_g(z: dict) -> dict:
    """For each (G bin, colour): the stars' mean log₁₀ a, the spread of the pixels' means across the sky (weighted by
    their counts, pixels with ≥ 30 stars) and the stars' own spread; and the change of the mean across G."""
    rows = {}
    for g in np.unique(z["gbin"]):
        for red in (0, 1):
            s = (z["gbin"] == g) & (z["red"] == red) & (z["n"] >= 30)
            if s.sum() < 10:
                continue
            n, m = z["n"][s], z["s1"][s] / z["n"][s]
            var_star = z["s2"][s] / n - m**2
            mean = np.average(m, weights=n)
            rows[(int(g), red)] = {"mean": float(mean), "sky_sd": float(np.sqrt(np.average((m - mean) ** 2, weights=n))),
                                   "star_sd": float(np.sqrt(np.average(var_star, weights=n))), "pixels": int(s.sum()),
                                   "stars": int(n.sum())}
    return rows


def pixel_map(z, gbin: int, red: int, min_stars: int = 30):
    """Each level-4 pixel's mean log₁₀ a less the bin's count-weighted mean, at one G bin and colour, with the pixels'
    Galactic (l, b) [deg]."""
    import healpy as hp
    from astropy.coordinates import SkyCoord
    s = (z["gbin"] == gbin) & (z["red"] == red) & (z["n"] >= min_stars)
    m = z["s1"][s] / z["n"][s]
    ra, dec = hp.pix2ang(16, z["hpx4"][s].astype(int), nest=True, lonlat=True)
    g = SkyCoord(ra=ra, dec=dec, unit="deg").galactic
    return g.l.deg, g.b.deg, m - np.average(m, weights=z["n"][s])


def figure(z, rows):
    """aq01 (left) the per-CCD scatter's mean against G, red and blue, with its spread across the sky and from star to
    star; (right) the sky's pattern at G 12–13 for the blue stars (the instrument's, least touched by the giants' own
    variability)."""
    import importlib.util

    import matplotlib.pyplot as plt
    spec = importlib.util.spec_from_file_location("s48", Path(__file__).with_name("48_dust_maps.py"))
    s48 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s48)
    with s48.style():
        fig = plt.figure(figsize=(11.0, 4.2))
        a = fig.add_subplot(121)
        for red, colour, label in ((1, "tab:red", r"$G_{\rm BP}-G_{\rm RP}>0.85$"), (0, "tab:blue", "bluer")):
            keys = sorted(k for k in rows if k[1] == red)
            g = np.array([k[0] + 0.5 for k in keys]) + (0.08 if red else -0.08)
            mean = np.array([rows[k]["mean"] for k in keys])
            a.fill_between(g, mean - np.array([rows[k]["star_sd"] for k in keys]),
                           mean + np.array([rows[k]["star_sd"] for k in keys]), color=colour, alpha=0.12, lw=0)
            a.errorbar(g, mean, yerr=[rows[k]["sky_sd"] for k in keys], fmt="o-", color=colour, ms=6, capsize=3,
                       label=label)
        a.set(xlabel=r"$G$ [mag]", ylabel=r"$\log_{10}$ per-CCD scatter $a$")
        a.legend(frameon=False, fontsize=11, loc="lower left")
        a.text(0.97, 0.95, "bars: across the sky\nband: star to star", transform=a.transAxes, ha="right", va="top",
               fontsize=11)
        ax = s48.mollweide_axes(fig, 122)
        l, b, d = pixel_map(z, 12, 0)
        m = ax.scatter(s48.x_of(l), np.radians(b), c=d, s=6, cmap="RdBu_r", vmin=-0.15, vmax=0.15, lw=0,
                       rasterized=True)
        ax.set_title(r"Across the sky, $12<G<13$, bluer stars", pad=10)
        fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.08, aspect=40,
                     label=r"pixel mean $-$ all-sky mean [dex]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "aq01_excess_scatter.pdf", bbox_inches="tight")
        plt.close(fig)


CCDS_PER_TRANSIT = 9            # the astrometric field's CCDs a star crosses in one field-of-view transit (AF1–AF9)


def background(rows):
    """aq00: the noise of one epoch against G, as the simulator draws it (``photometric_noise``: a calibration floor, the
    photons and background, the faint end) and as DR3's per-CCD scatter implies if a transit's nine CCDs were
    independent (a/3), with T1's range shaded."""
    import importlib.util

    import matplotlib.pyplot as plt

    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    spec = importlib.util.spec_from_file_location("s48", Path(__file__).with_name("48_dust_maps.py"))
    s48 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s48)
    g = np.linspace(6, 20, 300)
    to_pct = 100 * np.log(10) / 2.5                         # mag to % of the flux
    floor = np.full_like(g, 0.002)
    photon = 0.003 * 10 ** (0.2 * (g - 15))
    faint = 0.0015 * 10 ** (0.4 * (g - 17))
    with s48.style():
        fig, a = plt.subplots(figsize=(7.0, 4.4))
        a.axvspan(8, 13, color="0.9", lw=0)
        a.text(10.5, 0.065, "T1's range", ha="center", fontsize=12)
        a.plot(g, to_pct * per_transit_error(g), color="k", lw=2, label="simulator: total")
        a.plot(g, to_pct * floor, color="tab:green", ls="--", label="calibration floor (the jitter's kind)")
        a.plot(g, to_pct * photon, color="tab:orange", ls="--", label="photons and background")
        a.plot(g, to_pct * faint, color="tab:purple", ls="--", label="faint end")
        keys = sorted(k for k in rows if k[1] == 0)
        a.plot([k[0] + 0.5 for k in keys], [100 * 10 ** rows[k]["mean"] / np.sqrt(CCDS_PER_TRANSIT) for k in keys],
               "o", color="tab:blue", ms=7, label=r"DR3: per-CCD scatter $/\sqrt{9}$ (bluer stars)")
        a.set(yscale="log", xlim=(6, 20), ylim=(0.05, 10), xlabel=r"$G$ [mag]",
              ylabel=r"Noise of one epoch [\% of the flux]")
        from matplotlib.ticker import FuncFormatter, NullFormatter
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.yaxis.set_minor_formatter(NullFormatter())
        a.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 1.0))
        a.set_ylim(0.05, 30)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "aq00_noise_budget.pdf", bbox_inches="tight")
        plt.close(fig)


def numbers():
    z = dict(np.load(OUT / "table.npz"))
    rows = sky_versus_g(z)
    figure(z, rows)
    background(rows)
    for (g, red), r in sorted(rows.items()):
        print(f"G {g}–{g + 1} {'red ' if red else 'blue'}: mean log a {r['mean']:.3f}, across sky {r['sky_sd']:.3f} dex, "
              f"star to star {r['star_sd']:.3f} dex, {r['pixels']} pixels, {r['stars']} stars")
    means = np.array([r["mean"] for (g, red), r in sorted(rows.items()) if red == 1])
    sky = np.array([r["sky_sd"] for (g, red), r in sorted(rows.items()) if red == 1])
    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    blue = [r for (g, red), r in sorted(rows.items()) if red == 0 and g >= 9]
    red_rows = [r for (g, red), r in sorted(rows.items()) if red == 1]
    blue_means = np.array([r["mean"] for r in blue])
    numbers = {"esGSpan": f"{means.max() - means.min():.2f}", "esSkyMedian": f"{np.median(sky):.3f}",
               "esSkyBlue": f"{np.median([r['sky_sd'] for r in blue]):.3f}",
               "esGSpanBlue": f"{blue_means.max() - blue_means.min():.2f}",
               "esStarRed": f"{np.median([r['star_sd'] for r in red_rows]):.2f}",
               "esStarBlue": f"{np.median([r['star_sd'] for r in blue]):.2f}",
               "esLevel": f"{100 * 10 ** np.median(means):.1f}",
               "esStars": f"{sum(r['stars'] for r in rows.values()) / 1e6:.1f}",
               "esTransit": f"{100 * 10 ** np.median(blue_means) / np.sqrt(CCDS_PER_TRANSIT):.2f}",
               "esSimTransit": f"{100 * np.log(10) / 2.5 * float(per_transit_error(12.0)):.2f}"}
    support.replace_numbers("es", numbers)
    print(numbers)
    return rows


if __name__ == "__main__":
    steps = {"--check": check, "--fetch": fetch, "--numbers": numbers}
    args = [a for a in sys.argv[1:] if a in steps]
    if not args:
        print(__doc__)
    for a in args:
        steps[a]()
