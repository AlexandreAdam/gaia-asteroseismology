"""
Study 116: TESS for the shortlisted eclipse candidates (2026-12-03).

Gaia caught each candidate's eclipses once to a few times in five years, so their periods are undetermined (study 113:
HS Cet's single eclipse fits 5 697 periods; #15's allowed periods span 2.2–8.6 d). TESS watches a field for ~27 days at
a time, every 2 to 30 minutes: an eclipsing binary of a few days shows several eclipses in one sector. For study 113's
shortlist (35 stars: at least two partner-confirmed dimmed epochs, at least two events), ``observations.tess``:

  TIC              the TESS Input Catalog entry nearest DR3's position within 5″ (MAST), its TESS magnitude, its Gaia
                   DR2 id (the match confirmed when it is the star's own) and ``contratio`` (neighbours' flux in a TESS
                   aperture over the star's: TESS's 21″ pixels see more neighbours than Gaia)
  EB catalogue     the TESS eclipsing-binary catalogue (Prša et al. 2022) within 5″ (VizieR, Harvard's mirror first)
  light curves     every sector's, one a sector: SPOC's 2-minute, else TESS-SPOC's or QLP's from the full frames
  the period       the box-shaped eclipse search on each sector, summed over sectors, refined over all at once; an
                   eclipse at least 10 times its depth's error is a detection

**Suspect detections.** A period within 8 % of the grid's edges (0.5 and 15 d) or of TESS's 13.7-day orbit, whose
scattered light and data gaps make spurious periods, is flagged suspect and not drawn.

**The comparison with Gaia.** For each detection, Gaia's light curve is folded on TESS's period, with its own
mid-eclipse time from a search at that one period (TESS's epoch cannot be carried over five years of Gaia without its
own error), and its dimmed epochs counted inside the eclipse (half TESS's duration plus an hour, at phase 0 or ½: an
eclipsing binary with alike eclipses is found at half its period). Gaia agrees when at least two, and at least half, of
its dimmings fall inside, and that many would fall inside by chance with probability below 1 % (binomial, the windows'
share of the phase: at periods under a day they cover most of it). HS Cet is the test: TESS should find VSX's 3.69098 d or half of it.

**How big the stars can be.** A circular orbit of period P around a pair of total mass M has the semi-major axis
(Kepler's third law)

    a = (G M P² / 4π²)^⅓ = 4.21 R☉ (M/M☉)^⅓ (P/d)^⅔,

and a central eclipse (the smaller star crossing the larger's middle) lasts D ≈ (P/π)(R₁ + R₂)/a, so

    R₁ + R₂ ≈ π a D / P,

with M = 2 M☉ (``M_PAIR``; a doubles only if M grows eightfold). An eclipse off-centre is shorter for the same stars:
the sum is a lower bound. A giant (R ≳ 4 R☉) in a short orbit makes long eclipses.

**#51's companion.** A companion much fainter than the star, wholly in front of it, blocks the share of its disc

    depth ≈ (R₂ / R₁)²,    R₂ ≈ R₁ √depth,

with R₁ FLAME's radius (DR3, study 113). For a low-mass star R₂/R☉ ≈ M₂/M☉ (0.1–0.6 M☉), and in a circular orbit seen
edge-on the brighter star's radial velocity swings by ±K₁,

    K₁ = (2π G M☉ / P)^⅓ M₂ / (M₁ + M₂)^⅔        (masses in M☉),

M₁ FLAME's mass: what DR4's epoch radial velocities have to show if the companion is that star.

Usage:

    python studies/116_eb_tess.py --fetch     # the queries and the light curves (network; ~1 MB a sector), into
                                              # data/eb_candidates/tess/; what is there is kept (--again redoes it)
    python studies/116_eb_tess.py             # periods, the comparison, tess.csv, the figures and the numbers

Reads study 113's candidates, shortlist, DR3 positions and Gaia light curves; writes ``data/eb_candidates/tess/{tic.npz,
eb_catalogue.npz, lc/<TIC>/*.fits, tess.csv, periods.npz}`` (not in git), the figures ``tess01_folds_<k>`` (each detection, TESS and Gaia
side by side) and ``tess02_overlay`` (the named binaries, TESS over Gaia) and the numbers ``tess…``.

Reference: the lab notebook (notes/lab_notebook), Chapter A72, "The eclipse candidates".
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import known_variables as kv  # noqa: E402
from gaia_asteroseismology.observations import tess  # noqa: E402
from gaia_asteroseismology.observations.common_dimming import in_common_windows  # noqa: E402

_spec = importlib.util.spec_from_file_location("eb_known", Path(__file__).resolve().parent / "113_eb_known.py")
known = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(known)

OUT = support.DATA / "eb_candidates" / "tess"
LC = OUT / "lc"
PERIODS = OUT / "periods.npz"
PER_PAGE = 4
TESS_ORBIT = 13.7                # d: TESS's orbit, whose scattered light and gaps make spurious periods near it
SUSPECT = 0.08                   # a detection within this fraction of a grid edge or of TESS_ORBIT is suspect
MIN_IN_ECLIPSE = 2               # Gaia's dimmings in TESS's eclipse (and at least half of them) for agreement
CHANCE = 0.01                    # ... and that many unlikely by chance (binomial, the windows' share of the phase)
KEPLER_A = 4.2084                # a [R☉] = KEPLER_A (M/M☉)^⅓ (P/d)^⅔: Kepler's third law (215 R☉ per au, 365.25 d)
G_SUN = 1.32712e20               # m³ s⁻²: G M☉
M_PAIR = 2.0                     # M☉: the pair's total mass assumed for the eclipse-size bound (a ∝ M^⅓)
NAMED = {"Hs": 2499270026780595968, "Fifteen": 330070440016090368, "FiftyOne": 144687350735493632,
         "Four": 4094861647288979584}


def shortlisted() -> dict:
    """Study 113's shortlist: source_id, rank, G and DR3's positions (study 110's where DR3 has none)."""
    c = known.candidates()
    pick, _ = known.shortlist(c)
    ra, dec = known.positions(c, known.fetched())
    return {"source_id": c["source_id"][pick], "rank": c["rank"][pick], "G": c["G"][pick], "ra": ra[pick],
            "dec": dec[pick]}


def fetch(again: bool = False) -> None:
    """The TIC entries, the EB catalogue's and every sector's light curve (module docstring)."""
    s = shortlisted()
    OUT.mkdir(parents=True, exist_ok=True)
    if again or not (OUT / "tic.npz").exists():
        tic = tess.tic_match(s["source_id"], s["ra"], s["dec"])
        np.savez(OUT / "tic.npz", **tic)
    with np.load(OUT / "tic.npz") as z:
        tic = {k: z[k] for k in z.files}
    print(f"TIC: {tic['source_id'].size} of {s['source_id'].size}, {int(tic['confirmed'].sum())} confirmed by Gaia's id",
          flush=True)
    if again or not (OUT / "eb_catalogue.npz").exists():
        def query(cat1, server, radius):
            return tess.eb_catalogue(cat1["source_id"], cat1["ra"], cat1["dec"], server, radius)
        cat = kv.xmatch(s["source_id"], s["ra"], s["dec"], "vsx", radius=tess.TIC_RADIUS, query=query)
        np.savez(OUT / "eb_catalogue.npz", **cat)
    with np.load(OUT / "eb_catalogue.npz") as z:
        print(f"TESS EB catalogue: {z['source_id'].size} matches", flush=True)
    total = 0
    for k, t in enumerate(tic["ID"]):
        folder = LC / str(int(t))
        if folder.exists() and any(folder.glob("*.fits")) and not again:
            files = list(folder.glob("*.fits"))
        else:
            files = tess.download_light_curves(int(t), folder)
        size = sum(f.stat().st_size for f in files)
        total += size
        print(f"  {k + 1}/{tic['ID'].size} TIC {int(t)}: {len(files)} sectors, {size / 1e6:.1f} MB", flush=True)
    print(f"light curves: {total / 1e6:.0f} MB in {LC}", flush=True)


def load(tic_id: int) -> list[dict]:
    return [tess.read_light_curve(f) for f in sorted((LC / str(int(tic_id))).glob("*.fits"))]


def tess_periods(tic) -> dict:
    """``tess.tess_period`` for each matched star, cached in ``PERIODS`` by TIC id and its files (rerun when a star's
    files change)."""
    cache = {}
    if PERIODS.exists():
        with np.load(PERIODS, allow_pickle=True) as z:
            cache = z["results"].item()
    out = {}
    for j, sid in enumerate(tic["source_id"]):
        files = tuple(sorted(f.name for f in (LC / str(int(tic["ID"][j]))).glob("*.fits")))
        key = (int(tic["ID"][j]), files)
        if key not in cache:
            print(f"TESS period: TIC {int(tic['ID'][j])}, {len(files)} sectors", flush=True)
            cache[key] = tess.tess_period(load(tic["ID"][j]))
            np.savez(PERIODS, results=np.array(cache, dtype=object))        # kept star by star
        out[int(sid)] = cache[key]
    return out


def suspect(period: float) -> bool:
    """A detection at the period grid's edges or near TESS's orbit (``SUSPECT``): instrumental more often than not."""
    near = (abs(period / tess.P_MIN - 1) < SUSPECT or abs(period / tess.P_MAX - 1) < SUSPECT
            or abs(period / TESS_ORBIT - 1) < SUSPECT)
    return bool(near)


def gaia_check(results: dict) -> dict:
    """For each TESS detection: Gaia's light curve folded on TESS's period, its own mid-eclipse time from a search at
    that one period, and how many of its dimmed epochs fall within the eclipse (half TESS's duration plus an hour of
    either side of it, at phase 0 or ½: an eclipsing binary with alike eclipses is found at half its period).
    ``agrees`` when at least ``MIN_IN_ECLIPSE`` and at least half of Gaia's dimmings do, and that many would fall in the
    windows by chance with probability below ``CHANCE`` (binomial, the windows' share of the phase): at short periods
    the windows cover most of the phase, and agreement there means little."""
    from scipy import stats
    ids = [s for s, r in results.items() if r.get("detected")]
    if not ids:
        return {}
    light = dict(zip(ids, known.curves(np.array(ids), sigma=True), strict=True))
    out = {}
    for s in ids:
        p, half = results[s]["period"], results[s]["duration"] / 2 + 1 / 24
        t, y, e = light[s]
        win = in_common_windows(t)
        _, _, red = known._dimmed_epochs(1e3 * y, win)
        t0 = _t0_at(t, y, e, p, known.DURATIONS)
        dt = known.f_period(t, t0, p)
        dt_half = known.f_period(t, t0 + p / 2, p)
        inside = red & ((np.abs(dt) <= half) | (np.abs(dt_half) <= half))
        n_in, n_dip = int(inside.sum()), int(red.sum())
        share = min(1.0, 4 * half / p)                       # two windows, each 2·half wide, in a period
        chance = float(stats.binom.sf(n_in - 1, n_dip, share)) if n_dip else 1.0
        out[s] = {"t0_gaia": t0, "in_eclipse": n_in, "dips": n_dip, "share": share, "chance": chance,
                  "agrees": bool(n_in >= MIN_IN_ECLIPSE and n_in >= 0.5 * n_dip and chance < CHANCE)}
    return out


def draw(rows, s, results, tic, check) -> None:
    """tess01: each detection's TESS light curve folded on its period (left) and Gaia's on the same period (right)."""
    import matplotlib.pyplot as plt
    gaia = dict(zip(rows, known.curves(np.array(rows)), strict=True))
    for k, p0 in enumerate(range(0, len(rows), PER_PAGE), start=1):
        chunk = rows[p0:p0 + PER_PAGE]
        with ps.style():
            fig, axes = plt.subplots(len(chunk), 2, figsize=(ps.WIDTH, 2.6 * len(chunk) + 0.6), squeeze=False)
            for (a, b), sid in zip(axes, chunk, strict=True):
                r, i = results[sid], int(np.flatnonzero(s["source_id"] == sid)[0])
                j = int(np.flatnonzero(tic["source_id"] == sid)[0])
                lcs = load(tic["ID"][j])
                tt = np.concatenate([x["t"] for x in lcs])
                yy = ps.PPT * np.concatenate([x["y"] for x in lcs])
                ph = ((tt - r["t0"]) / r["period"] + 0.5) % 1 - 0.5
                a.plot(ph, yy, ".", ms=1, color=ps.COLOURS[0], alpha=0.4, rasterized=True)
                a.set_xlim(-0.5, 0.5)
                a.set_ylim(np.percentile(yy, 0.05) * 1.2, max(np.percentile(yy, 99.9) * 1.5, 5))
                tg, yg = gaia[sid]
                win = in_common_windows(tg)
                med, mad, red = known._dimmed_epochs(ps.PPT * yg, win)
                phg = ((tg - check[sid]["t0_gaia"]) / r["period"] + 0.5) % 1 - 0.5
                known._points(b, phg, ps.PPT * yg, win, red)
                known._flux_axis(b, ps.PPT * yg, med, mad)
                b.set_xlim(-0.5, 0.5)
                ck = check[sid]
                agree = (f"{ck['in_eclipse']} of {ck['dips']} dimmings in eclipse" + "\n"
                         + f"(chance {ck['chance']:.2g}: " + ("agrees)" if ck["agrees"] else "not significant)"))
                a.set_title(rf"\#{s['rank'][i]}  TIC {int(tic['ID'][j])}, $G$ {s['G'][i]:.1f}" + "\n"
                            + rf"TESS: $P$ = {r['period']:.5f} d, {r['sectors']} sectors" + "\n"
                            + f"S/N {r['snr']:.0f}, contamination {tic['contratio'][j]:.2f}", loc="left", fontsize=10)
                b.set_title(f"Gaia, on TESS's period\n{agree}", loc="left", fontsize=10)
            axes[-1, 0].set_xlabel("Phase (TESS)")
            axes[-1, 1].set_xlabel("Phase (Gaia)")
            fig.supylabel(ps.FLUX_LABEL)
            ps.save(fig, f"tess01_folds_{k}.pdf")


def _binned(x, y, width):
    """y's median in bins of ``width`` in x (bins with at least 3 points)."""
    if x.size == 0:
        return x, y
    edges = np.arange(x.min(), x.max() + width, width)
    k = np.digitize(x, edges)
    keep = [i for i in np.unique(k) if np.sum(k == i) >= 3]
    return (np.array([np.median(x[k == i]) for i in keep]), np.array([np.median(y[k == i]) for i in keep]))


def _t0_at(t, y, e, period, durations):
    """The mid-eclipse time of a box search at the one ``period``."""
    from astropy.timeseries import BoxLeastSquares
    r = BoxLeastSquares(t, y - np.median(y), e).power([period], np.array(durations), objective="likelihood")
    return float(r.transit_time[0])


def draw_overlay(s, results, tic) -> None:
    """tess02: the named binaries (``NAMED``), TESS over Gaia: left, both light curves on one time axis (TESS binned to
    30 minutes); right, both folded on one period (TESS's where it detects an eclipse, else Gaia's best), each with
    its own mid-eclipse time at that period, TESS binned in phase."""
    import matplotlib.pyplot as plt
    ids = [sid for sid in NAMED.values() if sid in tic["source_id"]]
    gaia = dict(zip(ids, known.curves(np.array(ids), sigma=True), strict=True))
    searches = known.periods(ids, gaia)
    c = known.candidates()
    s113 = kv.known_status(c["source_id"], known.fetched())
    with ps.style():
        fig, axes = plt.subplots(len(ids), 2, figsize=(ps.WIDTH, 2.7 * len(ids) + 0.6),
                                 gridspec_kw={"width_ratios": (1.5, 1.0)}, squeeze=False)
        for (a, b), sid in zip(axes, ids, strict=True):
            i = int(np.flatnonzero(s["source_id"] == sid)[0])
            j = int(np.flatnonzero(tic["source_id"] == sid)[0])
            r = results.get(sid, {})
            lcs = load(tic["ID"][j])
            tt = np.concatenate([x["t"] for x in lcs]) if lcs else np.zeros(0)
            yy = ps.PPT * np.concatenate([x["y"] for x in lcs]) if lcs else np.zeros(0)
            ee = np.concatenate([x["err"] for x in lcs]) if lcs else np.zeros(0)
            tg, yg, eg = gaia[sid]
            win = in_common_windows(tg)
            med, mad, red = known._dimmed_epochs(ps.PPT * yg, win)
            # left: one time axis, BJD − 2 450 000
            xb, yb = _binned(tt + 7000.0, yy, 30 / 1440)
            a.plot(xb, yb, ".", ms=1.5, color=ps.COLOURS[6], rasterized=True, label="TESS (30 min)")
            known._points(a, ps.bjd(tg), ps.PPT * yg, win, red)
            a.set_ylim(min(np.nanmin(ps.PPT * yg), np.nanmin(yb) if yb.size else 0) * 1.1, 20)
            # right: one period
            k = int(np.flatnonzero(c["source_id"] == sid)[0])
            vsx = s113["period"][k] if s113["known_binary"][k] and np.isfinite(s113["period"][k]) else np.nan
            if r.get("detected"):
                period, origin = r["period"], "TESS"
            elif np.isfinite(vsx):
                period, origin = float(vsx), "VSX"
            else:
                period, origin = searches[sid]["period"], "Gaia's best"
            ph_g = ((tg - _t0_at(tg, yg, eg, period, known.DURATIONS)) / period + 0.5) % 1 - 0.5
            if tt.size:
                t0t = _t0_at(tt, yy / ps.PPT, ee, period, tess.DURATIONS)
                ph_t = ((tt - t0t) / period + 0.5) % 1 - 0.5
                xp, yp = _binned(ph_t, yy, 0.005)
                b.plot(xp, yp, "-", lw=1.2, color=ps.COLOURS[6], label="TESS")
            known._points(b, ph_g, ps.PPT * yg, win, red)
            b.set_xlim(-0.5, 0.5)
            b.set_ylim(a.get_ylim())
            tess_word = (f"TESS: {r['sectors']} sectors, eclipse S/N {r['snr']:.0f}, contamination "
                         f"{tic['contratio'][j]:.2f}") if r.get("sectors") else "TESS: no light curve"
            a.set_title(rf"\#{s['rank'][i]}  Gaia {sid}, $G$ {s['G'][i]:.1f}" + "\n" + tess_word, loc="left",
                        fontsize=10)
            b.set_title(rf"folded on $P$ = {period:.5f} d" + "\n" + f"({origin})", loc="left", fontsize=10)
        axes[0, 0].legend(frameon=False, loc="lower left", markerscale=6, fontsize=9)
        axes[-1, 0].set_xlabel(ps.TIME_LABEL)
        axes[-1, 1].set_xlabel("Phase")
        fig.supylabel(ps.FLUX_LABEL)
        ps.save(fig, "tess02_overlay.pdf")


def orbit_radius(period: float, mass: float = M_PAIR) -> float:
    """The orbit's semi-major axis [R☉] for ``period`` [d] and total ``mass`` [M☉] (module docstring)."""
    return KEPLER_A * mass ** (1 / 3) * period ** (2 / 3)


def radius_sum(period: float, duration: float, mass: float = M_PAIR) -> float:
    """The two stars' radii summed [R☉] that a central eclipse lasting ``duration`` [d] implies (module docstring)."""
    return np.pi * orbit_radius(period, mass) * duration / period


def companion_radius(r1: float, depth: float) -> float:
    """The eclipsing companion's radius [R☉] for a star of radius ``r1`` [R☉] and a fractional eclipse ``depth``
    (module docstring: a dark companion wholly in front)."""
    return r1 * np.sqrt(depth)


def semi_amplitude(period: float, m1: float, m2: float) -> float:
    """The brighter star's radial-velocity semi-amplitude [km/s] in a circular, edge-on orbit of ``period`` [d] with a
    companion of ``m2`` [M☉] (module docstring)."""
    return (2 * np.pi * G_SUN / (period * 86400.0)) ** (1 / 3) * m2 / (m1 + m2) ** (2 / 3) / 1e3


def named_details(tic, results, check) -> dict:
    """The numbers the book quotes for the named binaries: HS Cet's two eclipses' depths at twice TESS's period;
    #51's TESS depth, S/N and the chance of Gaia's agreement; #15's deepest TESS point and its scatter over 30 minutes
    (the largest of its sectors')."""
    out = {}
    j = {int(x): k for k, x in enumerate(tic["source_id"])}
    hs, r = NAMED["Hs"], results.get(NAMED["Hs"], {})
    if r.get("detected") and hs in j:
        lcs = load(tic["ID"][j[hs]])
        t, y = np.concatenate([x["t"] for x in lcs]), np.concatenate([x["y"] for x in lcs])
        p2 = 2 * r["period"]
        ph = ((t - r["t0"]) / p2 + 0.5) % 1 - 0.5
        for name, centre in (("One", 0.0), ("Two", 0.5)):
            near = np.abs(((ph - centre) + 0.5) % 1 - 0.5) * p2 * 24 < 0.5
            out[f"tessHsDepth{name}"] = f"{-1e3 * np.median(y[near]):.0f}"
        out["tessHsDepth"] = f"{1e3 * r['depth']:.0f}"
    fo, r = NAMED["FiftyOne"], results.get(NAMED["FiftyOne"], {})
    if r.get("detected"):
        out.update({"tessFiftyOneDepth": f"{1e3 * r['depth']:.0f}", "tessFiftyOneSnr": f"{r['snr']:.0f}",
                    "tessFiftyOneHours": f"{24 * r['duration']:.1f}",
                    "tessFiftyOneChance": known.support.sci(check[fo]["chance"]) if fo in check else "--",
                    "tessFiftyOneContamination": f"{tic['contratio'][j[fo]]:.3f}",
                    "tessFiftyOneOrbit": f"{orbit_radius(r['period']):.0f}",
                    "tessFiftyOneRadiusSum": f"{radius_sum(r['period'], r['duration']):.1f}"})
        ap = known.fetched().get("dr3_ap")
        if ap is not None and fo in ap["source_id"]:
            k = int(np.flatnonzero(ap["source_id"] == fo)[0])
            r1, m1 = float(ap["radius_flame"][k]), float(ap["mass_flame"][k])
            r2 = companion_radius(r1, r["depth"])
            out.update({"tessFiftyOneCompanionRadius": f"{r2:.2f}",
                        "tessFiftyOneSemiAmplitude": f"{semi_amplitude(r['period'], m1, r2):.0f}"})
    fi = NAMED["Fifteen"]
    if fi in j:
        lcs = load(tic["ID"][j[fi]])
        if lcs:
            out["tessFifteenDeepest"] = f"{-1e3 * min(x['y'].min() for x in lcs):.0f}"
            scatter = [1e3 * np.std(tess.binned(x, 30 / 1440)["y"]) for x in lcs if x["t"].size > 100]
            out["tessFifteenScatter"] = f"{max(scatter):.1f}"
            out["tessFifteenArcsec"] = f"{tic['dstArcSec'][j[fi]]:.1f}"
    return out


def main(draw_figures: bool = True) -> dict:
    s = shortlisted()
    with np.load(OUT / "tic.npz") as z:
        tic = {k: z[k] for k in z.files}
    with np.load(OUT / "eb_catalogue.npz") as z:
        cat = {k: z[k] for k in z.files}
    results = tess_periods(tic)
    check = gaia_check(results)
    per = next((k for k in cat if k.lower() in ("per", "period", "p")), None)
    cat_period = dict(zip(cat["source_id"].tolist(), np.asarray(cat[per], float).tolist(), strict=True)) if per else {}
    with open(OUT / "tess.csv", "w") as fh:
        fh.write("rank,source_id,tic,tic_arcsec,Tmag,contratio,sectors,detected,suspect,period,depth,snr,"
                 "catalogue_period,gaia_dips_in_eclipse,chance,gaia_agrees\n")
        for i, sid in enumerate(s["source_id"].tolist()):
            j = np.flatnonzero(tic["source_id"] == sid)
            r = results.get(sid, {"sectors": 0, "detected": False})
            row = [s["rank"][i], sid]
            row += ([int(tic["ID"][j[0]]), f"{tic['dstArcSec'][j[0]]:.2f}", f"{tic['Tmag'][j[0]]:.2f}",
                     f"{tic['contratio'][j[0]]:.3f}"] if j.size else ["", "", "", ""])
            ck = check.get(sid, {})
            row += [r["sectors"], r["detected"], bool(r.get("detected") and suspect(r["period"])),
                    f"{r.get('period', np.nan):.6f}", f"{r.get('depth', np.nan):.5f}", f"{r.get('snr', np.nan):.1f}",
                    f"{cat_period.get(sid, np.nan):.6f}",
                    f"{ck['in_eclipse']} of {ck['dips']}" if ck else "", f"{ck['chance']:.2g}" if ck else "",
                    ck.get("agrees", "")]
            fh.write(",".join(str(v) for v in row) + "\n")
    detected = [sid for sid in s["source_id"].tolist() if results.get(sid, {}).get("detected")]
    credible = [sid for sid in detected if not suspect(results[sid]["period"])]
    with_lc = [sid for sid, r in results.items() if r["sectors"] > 0]
    nums = {"tessShortlist": int(s["source_id"].size), "tessTic": int(tic["source_id"].size),
            "tessConfirmed": int(tic["confirmed"].sum()), "tessWithLc": len(with_lc),
            "tessSectorsMedian": f"{np.median([results[x]['sectors'] for x in with_lc]):.0f}" if with_lc else "0",
            "tessDetected": len(detected), "tessSuspect": len(detected) - len(credible),
            "tessCredible": len(credible), "tessCatalogue": int(cat["source_id"].size),
            "tessGaiaAgrees": sum(1 for x in credible if check[x]["agrees"]),
            "tessGaiaAgreesList": ", ".join(rf"\#{s['rank'][int(np.flatnonzero(s['source_id'] == x)[0])]}"
                                            for x in credible if check[x]["agrees"])}
    for name, sid in NAMED.items():
        r = results.get(sid, {})
        nums[f"tess{name}Sectors"] = r.get("sectors", 0)
        nums[f"tess{name}P"] = f"{r['period']:.5f}" if r.get("detected") else "none"
        ck = check.get(sid)
        nums[f"tess{name}InEclipse"] = f"{ck['in_eclipse']} of {ck['dips']}" if ck else "--"
    nums.update(named_details(tic, results, check))
    support.replace_numbers("tess", nums)
    print(nums)
    if draw_figures:
        if credible:
            draw(credible, s, results, tic, check)
        draw_overlay(s, results, tic)
    return nums


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch(again="--again" in sys.argv[1:])
    else:
        main(draw_figures="--no-figures" not in sys.argv[1:])
