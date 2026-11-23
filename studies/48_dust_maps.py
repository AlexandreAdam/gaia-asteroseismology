"""
Study 48: the dust maps behind the prior on A₀, drawn (lab notebook A43; T1.7).

What each map is, where it reaches and how the prior uses it, from the maps staged in data/dust_maps (dustmaps'
layout): the whole sky's dust column (SFD, recalibrated) with the 3D maps' footprints; Bayestar19's extinction at three
distances (how a 3D map fills up with distance, and its southern hole); the extinction against distance along four
sightlines, every map that reaches each; and where DR3's luminous giants fall among the prior's regions
(stars.dust_prior). Edenhofer et al. (2024) is drawn only if its file is complete.

Usage: ``python studies/48_dust_maps.py`` (laptop; minutes, the maps' loading). Figures au01–au04, and au05 (Edenhofer's
slices) once its file is complete; numbers ``dmp…``.
"""
from __future__ import annotations

import os

import numpy as np
import study_support as support

from gaia_asteroseismology.stars import dust_prior as dp

MAPS = support.ROOT / "data" / "dust_maps"
EDENHOFER = MAPS / "edenhofer_2023" / "mean_and_std_healpix.fits"
EDENHOFER_MD5 = "10c823a5fcf81b47b6e15530bcdf54dc"   # dustmaps' (and Zenodo's) checksum: a partial download fails it
BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
       "axes.titlesize": 17}
STEP = 0.5                                 # deg, the sky maps' grid
SLICES = (1.0, 3.0, 8.0)                   # kpc
EDENHOFER_SLICES = (0.3, 0.7, 1.25)        # kpc
SIGHTLINES = (("inner plane, north", 30.0, 0.0), ("high latitude", 60.0, 40.0),
              ("anticentre", 180.0, 2.0), ("inner plane, south", 330.0, 0.0))
REGION_COLOURS = {1: "tab:green", 2: "tab:blue", 3: "tab:purple", 4: "tab:orange", 5: "tab:red"}


def have_edenhofer() -> bool:
    import hashlib
    if not EDENHOFER.exists() or os.path.getsize(EDENHOFER) < 1e9:
        return False
    h = hashlib.md5()
    with open(EDENHOFER, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest() == EDENHOFER_MD5


def coords(l, b, d=None):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    kw = {} if d is None else {"distance": np.asarray(d, float) * u.kpc}
    return SkyCoord(l=np.asarray(l, float) * u.deg, b=np.asarray(b, float) * u.deg, frame="galactic", **kw)


def sky_grid(step=STEP):
    le, be = np.arange(-180, 180 + step, step), np.arange(-90, 90 + step, step)
    lc, bc = (le[:-1] + le[1:]) / 2, (be[:-1] + be[1:]) / 2
    L, B = np.meshgrid(lc, bc)
    return le, be, L, B


def mollweide_axes(fig, pos):
    ax = fig.add_subplot(pos, projection="mollweide")
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
    ax.set_xticklabels(["120°", "60°", "0°", "300°", "240°"])           # l grows to the left
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
    ax.grid(alpha=0.3)
    return ax


def x_of(l):
    """Mollweide x for galactic longitude, l growing to the left (the astronomers' convention)."""
    return -np.radians((np.asarray(l, float) + 180.0) % 360.0 - 180.0)


def dec_line(dec=-30.0):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(ra=np.linspace(0, 360, 721) * u.deg, dec=np.full(721, dec) * u.deg, frame="icrs").galactic
    x, y = x_of(c.l.deg), np.radians(c.b.deg)
    jump = np.flatnonzero(np.abs(np.diff(x)) > np.pi) + 1                # break at the edge of the map
    return np.split(x, jump), np.split(y, jump)


def draw_footprints(ax):
    for xs, ys in zip(*dec_line(), strict=True):
        ax.plot(xs, ys, color="k", lw=2.5)
    box_l = np.concatenate([np.linspace(-100, 100, 50), np.full(10, 100), np.linspace(100, -100, 50), np.full(10, -100)])
    box_b = np.concatenate([np.full(50, -10), np.linspace(-10, 10, 10), np.full(50, 10), np.linspace(10, -10, 10)])
    ax.plot(-np.radians(box_l), np.radians(box_b), color="k", lw=2.5, ls="--")


def fig_sky(sfd, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    le, be, L, B = sky_grid()
    a0 = sfd(L.ravel(), B.ravel())[0].reshape(L.shape)
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(12, 6.8))
        ax = mollweide_axes(fig, 111)
        m = ax.pcolormesh(-np.radians(le), np.radians(be), a0, norm=LogNorm(0.02, 20), cmap="magma_r",
                          shading="flat", rasterized=True)
        draw_footprints(ax)
        ax.set_title("the whole column of dust (SFD): $A_0$ to infinity", pad=18)
        fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.06, label="$A_0$ [mag]")
        fig.text(0.5, 0.01, "solid line: δ = −30°, Bayestar's southern edge;  dashed box: Marshall's map", ha="center",
                 fontsize=14)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return a0


def fig_slices(bayestar_median, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    le, be, L, B = sky_grid(1.0)
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(11, 15))
        for k, d in enumerate(SLICES):
            a0 = bayestar_median(L.ravel(), B.ravel(), np.full(L.size, d)).reshape(L.shape)
            ax = mollweide_axes(fig, 311 + k)
            m = ax.pcolormesh(-np.radians(le), np.radians(be), np.where(a0 > 0, a0, np.nan),
                              norm=LogNorm(0.02, 20), cmap="magma_r", shading="flat", rasterized=True)
            ax.set_title(f"Bayestar19: $A_0$ out to {d:g} kpc", pad=14)
        fig.colorbar(m, ax=fig.axes, orientation="horizontal", fraction=0.03, pad=0.04, label="$A_0$ [mag]")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def fig_edenhofer(edenhofer, path):
    """Edenhofer's A₀ out to three distances within its reach, the same scale as Bayestar's slices."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    le, be, L, B = sky_grid(1.0)
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(11, 15))
        for k, d in enumerate(EDENHOFER_SLICES):
            a0, _ = edenhofer(L.ravel(), B.ravel(), np.full(L.size, d))
            a0 = a0.reshape(L.shape)
            ax = mollweide_axes(fig, 311 + k)
            m = ax.pcolormesh(-np.radians(le), np.radians(be), np.where(a0 > 0, a0, np.nan),
                              norm=LogNorm(0.02, 20), cmap="magma_r", shading="flat", rasterized=True)
            ax.set_title(f"Edenhofer et al. (2024): $A_0$ out to {d:g} kpc", pad=14)
        fig.colorbar(m, ax=fig.axes, orientation="horizontal", fraction=0.03, pad=0.04, label="$A_0$ [mag]")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def fig_sightlines(readers, sfd, edenhofer, path):
    import matplotlib.pyplot as plt
    d = np.geomspace(0.1, 15.0, 80)
    rows = {}
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True)
        for ax, (name, l, b) in zip(axes.ravel(), SIGHTLINES, strict=True):
            ll, bb = np.full(d.size, l), np.full(d.size, b)
            total = sfd([l], [b])[0][0]
            ax.axhline(total, color="0.5", ls=":", lw=2.5, label="SFD, whole column")
            dec = coords([l], [b]).icrs.dec.deg[0]
            if dec > dp.BAYESTAR_DEC:
                q, ok = readers["bayestar_pct"](ll, bb, d)
                ax.fill_between(d, q[0], q[2], where=ok, color="tab:blue", alpha=0.3)
                ax.plot(np.where(ok, d, np.nan), q[1], color="tab:blue", lw=2.5, label="Bayestar19")
                ax.plot(np.where(ok, np.nan, d), q[1], color="tab:blue", lw=1.5, ls="--",
                        label="Bayestar19, beyond its reliable range")
                rows[name] = {"bayestar_far": float(q[1][-1])}
            if abs(b) <= dp.PLANE_B and abs((l + 180) % 360 - 180) < dp.MARSHALL_L:
                a, s = readers["marshall"](ll, bb, d)
                ok = np.isfinite(a)
                ax.errorbar(d[ok][::4], a[ok][::4], s[ok][::4], fmt="o", color="tab:orange", ms=6, label="Marshall")
            if edenhofer is not None:
                a, s = edenhofer(ll, bb, d)
                near = d <= dp.EDENHOFER_REACH
                ax.plot(d[near], a[near], color="tab:green", lw=2.5, label="Edenhofer")
            ax.axvline(dp.EDENHOFER_REACH, color="tab:green", ls="--", lw=1.5, alpha=0.6)
            ax.set(xscale="log", yscale="log", ylim=(0.01, max(40.0, 2 * total)), title=f"{name} ($l={l:g}°$, $b={b:g}°$)")
            ax.legend(loc="upper left")
            rows.setdefault(name, {})["sfd"] = float(total)
        for ax in axes[1]:
            ax.set_xlabel("distance [kpc]")
        for ax in axes[:, 0]:
            ax.set_ylabel("$A_0$ [mag]")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return rows


def fig_regions(path):
    import matplotlib.pyplot as plt
    z = np.load(support.DATA / "dr3_giants.npz")
    mg = z["phot_g_mean_mag"] + 5 * np.log10(z["parallax"]) - 10
    s = mg < 0
    l, b, dec, d = z["l"][s], z["b"][s], z["dec"][s], 1 / z["parallax"][s]
    reg = dp.regions(l, b, dec, d)
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(12, 11))
        ax = mollweide_axes(fig, 211)
        order = np.random.default_rng(0).permutation(l.size)
        ax.scatter(x_of(l[order]), np.radians(b[order]), s=0.3, c=[REGION_COLOURS[r] for r in reg[order]],
                   rasterized=True)
        draw_footprints(ax)
        ax.set_title("DR3's luminous giants by the map that gives their prior", pad=16)
        ax2 = fig.add_subplot(212)
        bins = np.geomspace(0.2, 20, 50)
        ax2.hist([d[reg == r] for r in REGION_COLOURS], bins=bins, stacked=True,
                 color=list(REGION_COLOURS.values()), label=[f"{r}: {dp.REGIONS[r]}" for r in REGION_COLOURS])
        ax2.axvline(dp.EDENHOFER_REACH, color="k", ls="--", lw=1.5)
        ax2.set(xscale="log", xlabel="distance 1/ϖ [kpc]", ylabel="giants")
        ax2.legend(loc="upper left", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    share = {r: float(np.mean(reg == r)) for r in REGION_COLOURS}
    neither = (dec <= dp.BAYESTAR_DEC) & (d >= dp.EDENHOFER_REACH)
    return {"n": int(s.sum()), "share": share, "north": float(np.mean(dec > dp.BAYESTAR_DEC)),
            "near": float(np.mean(d < dp.EDENHOFER_REACH)), "neither": float(np.mean(neither)),
            "neither_plane": float(np.mean(np.abs(b[neither]) <= dp.PLANE_B)),
            "neither_far": float(np.mean(d[neither] > 2.8)), "median_d": float(np.median(d))}


def main():
    from dustmaps.bayestar import BayestarQuery
    maps = dp.DustMaps(MAPS)
    sfd = maps.reader("sfd")
    q = BayestarQuery(map_fname=str(MAPS / "bayestar" / "bayestar2019.h5"), version="bayestar2019")
    scale = dp.BAYESTAR_RKS / dp.K_KS
    readers = {
        "bayestar_pct": lambda l, b, d: (lambda v, f: (scale * np.asarray(v, float).T, np.asarray(f["reliable_dist"])))(
            *q(coords(l, b, d), mode="percentile", pct=[16, 50, 84], return_flags=True)),
        "marshall": maps.reader("marshall"),
    }
    edenhofer = maps.reader("edenhofer") if have_edenhofer() else None
    a0_sky = fig_sky(sfd, support.FIGURES / "au01_sky_column.pdf")
    fig_slices(lambda l, b, d: scale * np.asarray(q(coords(l, b, d), mode="median"), float),
               support.FIGURES / "au02_bayestar_slices.pdf")
    rows = fig_sightlines(readers, sfd, edenhofer, support.FIGURES / "au03_sightlines.pdf")
    if edenhofer is not None:
        fig_edenhofer(edenhofer, support.FIGURES / "au05_edenhofer_slices.pdf")
    reg = fig_regions(support.FIGURES / "au04_regions.pdf")
    z = np.load(support.DATA / "dr3_giants.npz")
    s = (z["phot_g_mean_mag"] + 5 * np.log10(z["parallax"]) - 10) < 0
    l, b, dec, d = z["l"][s], z["b"][s], z["dec"][s], 1 / z["parallax"][s]
    north = dp.regions(l, b, dec, d) == 2
    _, flags = q(coords(l[north], b[north], d[north]), mode="median", return_flags=True)
    far = ~np.asarray(flags["reliable_dist"], bool)
    lw = (l[north] + 180) % 360 - 180
    to_marshall = far & (np.abs(b[north]) <= dp.PLANE_B) & (np.abs(lw) < dp.MARSHALL_L)
    raw = q(coords([60.0], [40.0], [3.0]), mode="median")[0]
    raw_sfd = sfd([60.0], [40.0])[0][0] / dp.SFD_A0
    pct = lambda v: f"{100 * v:.0f}"                                       # noqa: E731
    numbers = {"dmpGiants": f"{reg['n']:,}".replace(",", "\\,"), "dmpNorth": pct(reg["north"]),
               "dmpNear": pct(reg["near"]), "dmpNeither": pct(reg["neither"]),
               "dmpNeitherPlane": pct(reg["neither_plane"]), "dmpNeitherFar": pct(reg["neither_far"]),
               "dmpMedianDist": f"{reg['median_d']:.1f}",
               "dmpHighBayestar": f"{raw:.2f}", "dmpHighSfd": f"{raw_sfd:.3f}",
               "dmpHighDiffAzero": f"{scale * raw - dp.SFD_A0 * raw_sfd:.2f}",
               "dmpSkyBelowPointOne": pct(np.mean(a0_sky < 0.1)), "dmpEdenhofer": "yes" if edenhofer else "no",
               "dmpNorthBeyond": pct(far.mean()), "dmpNorthToMarshall": pct(to_marshall.mean()),
               "dmpNorthWide": pct((far & ~to_marshall).mean())}
    for r, word in zip(range(1, 6), ("One", "Two", "Three", "Four", "Five"), strict=True):
        numbers[f"dmpRegion{word}"] = pct(reg["share"][r])
    support.replace_numbers("dmp", numbers)
    print("\n".join(f"{k} = {v}" for k, v in numbers.items()))
    print(rows)


if __name__ == "__main__":
    main()
