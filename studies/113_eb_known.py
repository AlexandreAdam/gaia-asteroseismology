"""
Study 113: what catalogues already know about study 110's eclipse candidates, and what else the candidates tell us
(2026-12-03).

Study 110 lists 380 quiet stars dimming on a few epochs, the five common windows of DR4 left out. Which of them are
known binaries, and with what period? Asked of the catalogues (``observations.known_variables``):

  Gaia DR3, by source_id    gaia_source (position, RUWE, flags; parallax, radial velocity's scatter),
                            vari_eclipsing_binary (period, depths), the classifier's best class, nss_two_body_orbit,
                            astrophysical_parameters (T_eff, log g, A_G, FLAME's radius)
  VSX and SIMBAD            by DR3's position, within 3″ (VizieR's and SIMBAD's services, Harvard's mirrors first)
  variability surveys       ATLAS, ASAS-SN, ZTF, Catalina and WISE's variable-star catalogues (VizieR), within 3″,
                            each match's class and period (``surveys.csv``)
  K2                        the shortlist's K2 light curves, where K2 observed (MAST)

DR4's own tables (its variability classes, ``AllSourceFlags``, its orbits) are study 111's, read on the mirror.

**The shortlist.** The candidates whose dimmings look most like the star's: at least two dimmed epochs with the other field of
view's transit (106 minutes away) measured, at least half of them low too, and at least two events. Split by whether
the dimmings repeat at a similar depth (at least two events at half the deepest one's depth or more: "repeating") or one
event dominates ("one event": an eclipse seen once, or a bad pass).

**The folds.** A candidate with a known period P has its G light curve folded on it, phase 0 at its deepest dimming,

    φ = ((t − t_deepest)/P + ½) mod 1 − ½,

so that a real eclipse's other dimmings fall at φ = 0 (the primary) or near ±½ (the secondary), and dimmings from the data
fall anywhere.

**Dimmings shared by neighbours on the sky.** Two candidates within ``NEAR_DEG`` of each other on the sky whose events fall
within ``SAME_DAYS`` of each other: Gaia sees stars a few degrees apart in the same pass, so an event of the
instrument confined to part of the focal plane (or to one pass) dims both, as the five common windows dim thousands of
stars at once. Counted over all such pairs, against the same count with the candidates' event-time lists shuffled
among them (``SHUFFLES`` times): the count expected by chance from the stars' own number of events.

**What the stars are.** For the eclipsing binaries (``ECLIPSING``), DR3's parallax ϖ [mas], GSP-Phot's extinction
A_G, T_eff and log g, FLAME's radius, and the RVS radial velocity's range over its transits and the chance of a constant
velocity (``rv_chisq_pvalue``), in the book's table ``kv_eb_physics.tex``; the absolute magnitude

    M_G = G + 5 log10(ϖ / mas) − 10 − A_G        (A_G taken as 0, and marked, where GSP-Phot gives none)

tells a giant (M_G ≲ 2) from a dwarf (M_G ≳ 3.5).

**DR4's word on the named candidates.** Study 111's ``AllSourceFlags`` (DR4's per-source flags, matched on the mirror):
each named candidate's non-single-star bits, crowding and variability flag, in words (``dr4_words``).

**DR4's epoch flags.** Gaia's reasons for each epoch, as our flag bits 1–7 (``observations.gaia_epochs.FLAG_MAP``), read
on every clean quiet star's G epochs (``dr4-campaign-v0/clean-quiet``): the share of epochs with each bit, outside the
common windows, in the five common dimmings, in the bright window, and on the candidates' dimmed and other epochs. A flag that
marked the dimmings would be set more often on them.

Usage:

    python studies/113_eb_known.py --fetch     # the queries (network; a few small ones), into data/eb_candidates/crossmatch/;
                                               # tables already there are kept (--fetch --again redoes them all)
    python studies/113_eb_known.py             # read them: known.csv, every page and fold (PNG), the book's figures
                                               # (figures/kv*.pdf: the targets) and numbers (kv…)

Reads ``data/eb_candidates/eb_candidates.npz`` (study 110), ``data/runs/dr4-campaign-v0/quiet/epochs.npz`` and
``data/runs/dr4-campaign-v0/clean-quiet/clean_*.h5`` and study 111's ``AllSourceFlags.npz``; writes ``data/eb_candidates/crossmatch/*.npz`` (the catalogues'
rows), ``data/eb_candidates/known/{known.csv, shortlist_*.png, folds_*.png}`` (every page, not in git: to share as
files), the book's figures ``kv01``–``kv05`` (the targets: the detached-eclipse and the shallow-dimming candidates, the shared
dimmings, HS Cet, the eclipsing binaries folded, two pages), its tables ``kv_eb_table.tex`` and ``kv_eb_physics.tex`` and the numbers ``kv…``.

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet"; the DR4 book's
section "The eclipse candidates".
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import known_variables as kv  # noqa: E402
from gaia_asteroseismology.observations.common_dimming import (  # noqa: E402
    DR4_COMMON_DIMMING_WINDOWS,
    TIME_TO_BJD,
    in_common_dimming,
    in_common_windows,
)
from gaia_asteroseismology.observations.gaia_epochs import FLAG_MAP  # noqa: E402

CANDIDATES = support.DATA / "eb_candidates" / "eb_candidates.npz"
EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
CLEAN = support.DATA / "runs" / "dr4-campaign-v0" / "clean-quiet"
FETCHED = support.DATA / "eb_candidates" / "crossmatch"
DR4_FLAGS = support.DATA / "runs" / "dr4-catalogue-match-v0" / "merge" / "AllSourceFlags.npz"     # study 111
OUT = support.DATA / "eb_candidates" / "known"
PER_PAGE = 6
NEAR_DEG = 5.0          # two candidates "neighbours" on the sky [deg]
SAME_DAYS = 0.3         # two events "the same" [d]: one pass, its two fields of view
SHUFFLES = 200
NAMED = {"Fifteen": 330070440016090368, "FiftyOne": 144687350735493632, "Four": 4094861647288979584,
         "Two": 4650494144633272320, "Six": 4625663358133609984, "Hs": 2499270026780595968,
         "OneTwoOne": 5950099330849730816}                     # the book's named candidates, by source_id
ECLIPSING = (2499270026780595968, 330070440016090368, 144687350735493632, 4094861647288979584)   # HS Cet, #15, #51, #4
PERIODS = support.DATA / "eb_candidates" / "known" / "periods.npz"    # the period search's cache (about a minute a star)
DURATIONS = (0.05, 0.1, 0.2, 0.4)      # trial eclipse durations [d]
P_MIN = 0.5                            # shortest trial period [d] (longer than the longest duration)
DLNL_ALIAS = 2.0                       # periods within this of the best log-likelihood "fit as well"
NSS_WORDS = ((1, "an astrometric binary"), (2, "a spectroscopic binary"), (4, "an eclipsing binary"),
             (8, "a resolved pair"))                          # DR4's non_single_star bits (as study 111 reads them)
TARGETS = {                                    # the book's figures: the most interesting candidates, by source_id
    "kv01_detached": (330070440016090368, 144687350735493632, 4094861647288979584),     # #15, #51, #4
    "kv02_shallow": (4650494144633272320, 4625663358133609984),                         # #2, #6
}
SEED = 113
FIRST_WINDOWS = ((6874.0, 6880.0), (6898.0, 6902.0), (6912.0, 6924.0), (7124.0, 7126.0), (7150.0, 7156.0))
# the common windows as first drawn (before 2026-12-03's widening): the shared dimmings just outside them, for the record
EDGE_DAYS = 1.0        # a shared time "at a window's edge": within this of one, outside it [d]


def candidates() -> dict:
    with np.load(CANDIDATES) as z:
        return {k: z[k] for k in z.files}


def fetch(again: bool = False) -> None:
    """The catalogues' rows for the candidates (module docstring), one file each; a table already fetched is kept
    unless ``again``."""
    sid = candidates()["source_id"]
    FETCHED.mkdir(parents=True, exist_ok=True)
    have = {} if again else fetched()
    for name, query in kv.DR3_QUERIES.items():
        if name in have:
            print(f"{name}: kept ({have[name]['source_id'].size} rows)", flush=True)
            continue
        have[name] = kv.dr3_rows(sid, query)
        np.savez(FETCHED / f"{name}.npz", **have[name])
        print(f"{name}: {have[name]['source_id'].size} rows", flush=True)
    src = have["dr3_source"]
    for name in (*kv.CATALOGUES, *kv.SURVEYS):
        if name in have:
            print(f"{name}: kept ({have[name]['source_id'].size} matches)", flush=True)
            continue
        if name in kv.SURVEYS:
            print(f"{name}: {kv.SURVEYS[name]} = {survey_title(kv.SURVEYS[name])!r}", flush=True)
        try:
            out = kv.xmatch(src["source_id"], src["ra"], src["dec"], name)
        except RuntimeError as error:                     # a survey no server answers for: the others still run
            print(f"{name}: failed ({error!r:.200})", flush=True)
            continue
        np.savez(FETCHED / f"{name}.npz", **out)
        print(f"{name}: {out['source_id'].size if out else 0} matches", flush=True)
    k2(again)


K2_DIR = support.DATA / "eb_candidates" / "k2"


def survey_title(catalogue: str) -> str:
    """VizieR's title for ``catalogue`` (Harvard's mirror), to see that the identifier names the survey meant."""
    from astroquery.vizier import Vizier
    try:
        found = Vizier(vizier_server=kv.SERVERS["vsx"][0]).find_catalogs(catalogue)
        return next((v.description for k, v in found.items() if k.startswith(catalogue)), "not found")
    except Exception as error:                            # noqa: BLE001 (a title is a check, not a result)
        return f"title not read: {error!r:.80}"


def k2(again: bool = False) -> None:
    """K2's light curves for the shortlist (``tess.k2_light_curves``), one folder a star; a star already asked is kept."""
    from gaia_asteroseismology.observations import tess
    c = candidates()
    pick, _ = shortlist(c)
    ra, dec = positions(c, fetched())
    K2_DIR.mkdir(parents=True, exist_ok=True)
    for i in np.flatnonzero(pick):
        folder = K2_DIR / str(int(c["source_id"][i]))
        done = folder / "asked"
        if done.exists() and not again:
            continue
        files = tess.k2_light_curves(float(ra[i]), float(dec[i]), folder)
        folder.mkdir(parents=True, exist_ok=True)
        done.write_text(str(len(files)))
        print(f"  K2 #{c['rank'][i]}: {len(files)} light curves", flush=True)


def fetched() -> dict:
    out = {}
    for p in sorted(FETCHED.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[p.stem] = {k: z[k] for k in z.files}
    return out


def _floats(text) -> np.ndarray:
    return np.array([float(v) for v in str(text).split(";") if v])


def shortlist(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(in the shortlist, repeating) per candidate (module docstring)."""
    pick = (c["n_paired"] >= 2) & (np.nan_to_num(c["partner_low"]) >= 0.5) & (c["n_events"] >= 2)
    rep = np.zeros(pick.size, bool)
    for i in np.flatnonzero(pick):
        d = _floats(c["event_depths"][i])
        rep[i] = np.sum(d >= 0.5 * d.max()) >= 2
    return pick, rep


def positions(c: dict, tables: dict) -> tuple[np.ndarray, np.ndarray]:
    """(ra, dec) [deg]: DR3's where it has the source, else study 110's (its level-12 pixel's centre, about 1′)."""
    ra, dec = c["ra"].astype(float).copy(), c["dec"].astype(float).copy()
    src = tables.get("dr3_source")
    if src:
        at = {int(s): i for i, s in enumerate(src["source_id"])}
        for i, s in enumerate(c["source_id"]):
            if int(s) in at:
                ra[i], dec[i] = src["ra"][at[int(s)]], src["dec"][at[int(s)]]
    return ra, dec


def _shared(times, pairs, same=SAME_DAYS) -> np.ndarray:
    """For each pair (i, j), whether any event of i lies within ``same`` days of one of j's."""
    return np.array([np.min(np.abs(times[i][:, None] - times[j][None, :])) < same for i, j in pairs], bool)


def coincidences(c: dict, ra, dec, near=NEAR_DEG, same=SAME_DAYS, shuffles=SHUFFLES, seed=SEED) -> dict:
    """Pairs of candidates within ``near`` degrees sharing an event within ``same`` days, against the shuffled null
    (module docstring), and the times shared by most candidates."""
    times = [_floats(s) for s in c["event_times"]]
    r, d = np.radians(ra), np.radians(dec)
    xyz = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]
    i, j = np.nonzero(np.triu(xyz @ xyz.T > np.cos(np.radians(near)), 1))
    pairs = list(zip(i.tolist(), j.tolist(), strict=True))
    hit = _shared(times, pairs, same)
    rng = np.random.default_rng(seed)
    null = np.array([_shared([times[k] for k in rng.permutation(len(times))], pairs, same).sum()
                     for _ in range(shuffles)])
    # the shared times: each pair's matching events, grouped into times within `same` of each other
    ev = []
    for (a, b), h in zip(pairs, hit, strict=True):
        if h:
            for ta in times[a]:
                for tb in times[b][np.abs(times[b] - ta) < same]:
                    ev += [(0.5 * (ta + tb), a), (0.5 * (ta + tb), b)]
    ev.sort()
    groups, cur = [], []
    for t, k in ev:
        if cur and t - cur[-1][0] > same:
            groups.append(cur)
            cur = []
        cur.append((t, k))
    if cur:
        groups.append(cur)
    shared = sorted(((np.mean([t for t, _ in g]) + TIME_TO_BJD, len({k for _, k in g})) for g in groups),
                    key=lambda x: -x[1])
    return {"pairs": len(pairs), "shared": int(hit.sum()), "null": null, "shared_times": shared,
            "stars_sharing": len({k for p, h in zip(pairs, hit, strict=True) if h for k in p})}


def flag_rates(c: dict) -> dict:
    """The share of G epochs carrying each of Gaia's flag bits, by group (module docstring)."""
    import h5py
    files = sorted(glob.glob(str(CLEAN / "clean_*.h5")))
    if not files:
        raise FileNotFoundError(f"no clean files in {CLEAN}: the epoch flags need dr4-campaign-v0's clean-quiet output")
    parts = {k: [] for k in ("source_id", "time", "value", "flag", "band")}
    for p in files:
        with h5py.File(p, "r") as f:
            for k in parts:
                parts[k].append(f["lightcurves"][k][...])
    lc = {k: np.concatenate(v) for k, v in parts.items()}
    g = lc["band"] == 0
    sid, t, value, flag = lc["source_id"][g], lc["time"][g], lc["value"][g], lc["flag"][g].astype(int)
    windows, dimmings = in_common_windows(t), in_common_dimming(t)
    order = np.argsort(sid, kind="stable")
    ss = sid[order]
    is_dimmed, in_cand = np.zeros(sid.size, bool), np.zeros(sid.size, bool)
    for s in c["source_id"]:
        lo, hi = np.searchsorted(ss, s), np.searchsorted(ss, s, "right")
        rows = order[lo:hi]
        ok = rows[((flag[rows] & 1) == 0) & ~windows[rows]]
        if ok.size == 0:
            continue
        y = value[ok] / np.median(value[ok]) - 1
        med = np.median(y)
        mad = 1.4826 * np.median(np.abs(y - med))
        in_cand[ok] = True
        is_dimmed[ok[(y - med) < -5 * mad]] = True
    groups = {"outside": ~windows, "dips": dimmings, "bright": windows & ~dimmings, "cand_dip": is_dimmed,
              "cand_other": in_cand & ~is_dimmed}
    rates = {name: {b: float(np.mean((flag[sel] >> b) & 1)) for b in range(1, 8)} for name, sel in groups.items()}
    return {"rates": rates, "n": {name: int(sel.sum()) for name, sel in groups.items()}, "stars": int(np.unique(sid).size),
            "bits": {b: n for n, b in FLAG_MAP.items()}}


def dr4_words(source_ids) -> dict:
    """What DR4's AllSourceFlags (study 111) says of each source, in words: its non-single-star bits (``NSS_WORDS``),
    a crowded environment (``sea_env_flag`` > 0), its variability flag; "not in study 111's match" where it has no row
    (the match's ids predate the source's entry in study 108's catalogue)."""
    if not DR4_FLAGS.exists():
        return {int(s): "not read (study 111's AllSourceFlags not fetched)" for s in source_ids}
    with np.load(DR4_FLAGS, allow_pickle=False) as z:
        sid = z["source_id"].astype(np.int64)
        nss, env, var = (z[k] for k in ("non_single_star", "sea_env_flag", "phot_variable_flag"))
        out = {}
        for s in source_ids:
            i = np.flatnonzero(sid == int(s))
            if i.size == 0:
                out[int(s)] = "not in study 111's match"
                continue
            i = i[0]
            word = int(np.nan_to_num(nss[i]))
            parts = [w for bit, w in NSS_WORDS if word & bit]
            if np.nan_to_num(env[i]) > 0:
                parts.append("in a crowded field")
            parts.append({"VARIABLE": "variable", "POSSIBLE": "possibly variable"}.get(str(var[i]), "not variable"))
            out[int(s)] = ", ".join(parts) if word or np.nan_to_num(env[i]) > 0 else "single, " + parts[-1]
    return out


def period_search(t, y, sigma) -> dict:
    """The box-shaped eclipse search (BLS, astropy) on one light curve, the common windows left out (module
    docstring): the best period, its mid-eclipse time, duration and depth; how many separate periods fit within
    ``DLNL_ALIAS`` of its log-likelihood (aliases), and their range; and the log-likelihood on the whole grid."""
    from astropy.timeseries import BoxLeastSquares
    keep = ~in_common_windows(t)
    t, y, sigma = t[keep], y[keep], sigma[keep]
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    span = t.max() - t.min()
    step = min(DURATIONS) / span / 3                    # in ln f: a phase drift of a third of the shortest box
    freq = np.exp(np.arange(np.log(1 / span), np.log(1 / P_MIN), step))
    period = 1 / freq[::-1]
    r = BoxLeastSquares(t, y - med, np.sqrt(sigma**2 + mad**2)).power(period, np.array(DURATIONS),
                                                                       objective="likelihood", method="fast")
    ll = np.asarray(r.log_likelihood)
    best = int(np.argmax(ll))
    ok = np.flatnonzero(ll >= ll[best] - DLNL_ALIAS)
    groups = np.split(ok, np.flatnonzero(np.diff(ok) > 5) + 1)
    return {"period": float(period[best]), "t0": float(r.transit_time[best]), "duration": float(r.duration[best]),
            "depth": float(r.depth[best]), "aliases": len(groups), "p_low": float(period[ok].min()),
            "p_high": float(period[ok].max()), "grid": period, "log_likelihood": ll}


def periods(source_ids, light) -> dict:
    """``period_search`` for each source, cached in ``PERIODS`` (rerun only when a source is new)."""
    cache = {}
    if PERIODS.exists():
        with np.load(PERIODS, allow_pickle=True) as z:
            cache = z["results"].item()
    for s in source_ids:
        if int(s) not in cache:
            print(f"period search: {s}", flush=True)
            t, y, sig = light[int(s)]
            cache[int(s)] = period_search(t, y, sig)
    PERIODS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PERIODS, results=np.array(cache, dtype=object))
    return {int(s): cache[int(s)] for s in source_ids}


def curves(source_id, sigma: bool = False) -> list[tuple]:
    """Each source's (t, y) on its clean G epochs, and its errors with ``sigma``."""
    with np.load(EPOCHS) as f:
        index = {int(s): i for i, s in enumerate(f["source_id"])}
        idx = np.array([index[int(s)] for s in source_id])
        order = np.argsort(idx)
        y, m, t, e = (f[k][idx[order]] for k in ("y", "mask", "t", "sigma"))
    inv = np.argsort(order)
    y, m, t, e = y[inv], m[inv].astype(bool), t[inv], e[inv]
    if sigma:
        return [(t[i][m[i]], y[i][m[i]], e[i][m[i]]) for i in range(len(source_id))]
    return [(t[i][m[i]], y[i][m[i]]) for i in range(len(source_id))]


def _dimmed_epochs(y, win):
    med = np.median(y[~win])
    mad = 1.4826 * np.median(np.abs(y[~win] - med))
    return med, mad, ~win & ((y - med) < -5 * mad)


def _flux_axis(a, yy, med, mad):
    a.axhline(med, color="0.5", lw=0.8)
    a.set_ylim(med + 1.08 * (yy.min() - med), med + 1.3 * max(yy.max() - med, 5 * mad, 2.0))


def _points(a, x, yy, win, red):
    a.plot(x[win], yy[win], "o", ms=3, color=ps.COLOURS[6])
    a.plot(x[~win & ~red], yy[~win & ~red], "o", ms=3, color=ps.COLOURS[0])
    a.plot(x[red], yy[red], "o", ms=5, color=ps.COLOURS[3], zorder=3)


def draw_light_curve(ax_full, ax_zoom, t, y):
    """The whole light curve and (``ax_zoom`` not None) the deepest dimming's three days; dimmed epochs red, the common
    windows grey."""
    import matplotlib.pyplot as plt
    win = in_common_windows(t)
    yy, tt = ps.PPT * y, ps.bjd(t)
    med, mad, red = _dimmed_epochs(yy, win)
    for a in (ax_full, ax_zoom) if ax_zoom is not None else (ax_full,):
        _points(a, tt, yy, win, red)
        _flux_axis(a, yy, med, mad)
    if ax_zoom is None:
        return
    deepest = tt[red][np.argmin(yy[red])] if red.any() else tt[np.argmin(yy)]
    ax_zoom.set_xlim(deepest - 1.5, deepest + 1.5)
    ax_zoom.xaxis.set_major_locator(plt.FixedLocator(deepest + np.array([-1.0, 0.0, 1.0])))
    ax_zoom.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{24 * (v - deepest):+.0f}"))


def _phase(t, y, period):
    win = in_common_windows(t)
    yy = ps.PPT * y
    med, mad, red = _dimmed_epochs(yy, win)
    t0 = t[red][np.argmin(yy[red])] if red.any() else t[np.argmin(yy)]
    return ((t - t0) / period + 0.5) % 1.0 - 0.5, yy, win, red, med, mad


def draw_fold(ax, t, y, period):
    """The light curve folded on ``period`` [d], phase 0 at the deepest dimming (module docstring)."""
    phase, yy, win, red, med, mad = _phase(t, y, period)
    _points(ax, phase, yy, win, red)
    _flux_axis(ax, yy, med, mad)
    ax.set_xlim(-0.5, 0.5)


def _label(s, i) -> str:
    """What the catalogues call a star, short: its name and the types they give."""
    if s is None:
        return ""
    name = s["vsx_name"][i] or s["simbad_name"][i] or ""
    name = "" if name.startswith("Gaia DR3") else name.replace("V* ", "")
    kinds = [v for v in (s["vsx_type"][i], s["simbad_type"][i] if s["simbad_type"][i] not in ("*", "PM*") else "",
                         s["dr3_nss"][i], s["dr3_class"][i]) if v]
    text = ", ".join(dict.fromkeys(k.replace("|", "/") for k in kinds))
    return " ".join(v for v in (name, f"({text})" if text else "") if v).replace("_", " ").replace("*", r"$\ast$")


def _rows(fig, axes, c, chunk, light, s=None, period=None):
    """Each star's row: light curve and zoom, or (with ``period``) light curve and fold."""
    for row, i in zip(axes, chunk, strict=True):
        t, y = light[i]
        if period is None:
            draw_light_curve(row[0], row[1], t, y)
        else:
            draw_light_curve(row[0], None, t, y)
            draw_fold(row[1], t, y, period[i])
            row[1].set_title(rf"$P$ = {period[i]:.4g} d", loc="left", fontsize=11)
        head = rf"\#{c['rank'][i]}  Gaia {c['source_id'][i]}, $G$ {c['G'][i]:.1f}"
        label = _label(s, i)
        row[0].set_title(head + ("\n" + label if label else ""), loc="left", fontsize=11)
    axes[-1, 0].set_xlabel(ps.TIME_LABEL)
    axes[-1, 1].set_xlabel("Phase" if period is not None else "Hours from the\ndeepest epoch")
    fig.supylabel(ps.FLUX_LABEL)


def target_figure(c, source_ids, light, s, name) -> None:
    """One of the book's target figures (``TARGETS``): each star's light curve and its deepest event."""
    import matplotlib.pyplot as plt
    at = {int(x): i for i, x in enumerate(c["source_id"])}
    chunk = [at[int(x)] for x in source_ids]
    with ps.style():
        fig, axes = plt.subplots(len(chunk), 2, figsize=(ps.WIDTH, 2.05 * len(chunk) + 0.7),
                                 gridspec_kw={"width_ratios": (3.0, 1.4)}, squeeze=False)
        _rows(fig, axes, c, chunk, light, s)
        ps.save(fig, f"{name}.pdf")


def pages(c, rows, light, name, s=None, period=None, per_page=PER_PAGE):
    """Pages of ``per_page`` stars (``_rows``), as PNG files to share."""
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    for k, p0 in enumerate(range(0, len(rows), per_page), start=1):
        chunk = rows[p0:p0 + per_page]
        with ps.style():
            fig, axes = plt.subplots(len(chunk), 2, figsize=(ps.WIDTH, 2.05 * len(chunk) + 0.7),
                                     gridspec_kw={"width_ratios": (3.0, 1.4)}, squeeze=False)
            _rows(fig, axes, c, chunk, light, s, period)
            fig.tight_layout()
            fig.savefig(OUT / f"{name}_{k}.png", dpi=110)
            plt.close("all")


def draw_coincidences(co: dict) -> None:
    """kv03: the shared-dimming count against its shuffled null; the times most candidates share."""
    import matplotlib.pyplot as plt
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), gridspec_kw={"width_ratios": (1, 1.3)})
        edges = np.arange(-0.5, max(co["null"].max(), co["shared"]) + 1.5)
        a.hist(co["null"], bins=edges, color=ps.COLOURS[6], label="Shuffled")
        a.axvline(co["shared"], color=ps.COLOURS[3], lw=2.5, label="Observed")
        a.set_xlabel("Pairs sharing a dimming")
        a.set_ylabel("Shuffles")
        a.legend(frameon=False, loc="upper center")
        tt = np.array([t for t, _ in co["shared_times"]])
        nn = np.array([n for _, n in co["shared_times"]])
        for k, (lo, hi) in enumerate(DR4_COMMON_DIMMING_WINDOWS):
            b.axvspan(lo, hi, color=ps.COLOURS[2], alpha=0.6, lw=0, label="Common windows" if k == 0 else None)
        b.vlines(tt, 0, nn, color=ps.COLOURS[0], lw=2)
        b.set_ylim(0, nn.max() + 1.5)
        b.legend(frameon=False, loc="upper left")
        b.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        b.set_xlabel(r"Time [BJD$_{\rm TCB}$ $-$ 2\,450\,000]")
        b.set_ylabel("Candidates dimming")
        ps.save(fig, "kv03_shared_dimming.pdf")


def draw_eclipse(t, y, period, title) -> None:
    """kv04: a known eclipsing binary's light curve and its fold near the deepest epoch, in hours."""
    import matplotlib.pyplot as plt
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), gridspec_kw={"width_ratios": (1.6, 1)})
        draw_light_curve(a, None, t, y)
        a.set_xlabel(ps.TIME_LABEL)
        a.set_ylabel(ps.FLUX_LABEL)
        a.set_title(title, loc="left", fontsize=12)
        phase, yy, win, red, med, mad = _phase(t, y, period)
        hours = 24 * period * phase
        _points(b, hours, yy, win, red)
        _flux_axis(b, yy, med, mad)
        b.set_xlim(-12, 12)
        b.xaxis.set_major_locator(plt.FixedLocator([-12, -6, 0, 6, 12]))
        b.set_xlabel("Hours from the deepest epoch")
        b.set_title(rf"folded on $P$ = {period:.5f} d", loc="left", fontsize=12)
        ps.save(fig, "kv04_hs_cet.pdf")


EB_TABLE = support.NOTES / "dr4_book" / "kv_eb_table.tex"
EB_PER_PAGE = 2                        # kv05's rows a page (four overflowed the book's page)
PHYSICS_TABLE = support.NOTES / "dr4_book" / "kv_eb_physics.tex"


def f_period(t, t0, period):
    """The time from the nearest mid-eclipse [d]: the phase (module docstring) times the period."""
    return (((t - t0) / period + 0.5) % 1.0 - 0.5) * period


def _by_source(table: dict | None, source_ids, column, fill=np.nan) -> list:
    """``column`` of a fetched DR3 table for each of ``source_ids`` (``fill`` where the table, column or row is missing)."""
    if not table or column not in table:
        return [fill] * len(source_ids)
    at = {int(x): k for k, x in enumerate(table["source_id"])}
    return [table[column][at[int(x)]] if int(x) in at else fill for x in source_ids]


def physics(c, tables, source_ids) -> dict:
    """What DR3 says of each star itself (module docstring, "What the stars are"): parallax, absolute magnitude,
    GSP-Phot's T_eff and log g, FLAME's radius and stage, and the radial velocity's scatter; NaN or "" where DR3 has
    none (or before ``dr3_rv``/``dr3_ap`` are fetched)."""
    rv, ap = tables.get("dr3_rv"), tables.get("dr3_ap")
    at = {int(x): i for i, x in enumerate(c["source_id"])}
    cols = {k: _by_source(rv, source_ids, k) for k in ("parallax", "parallax_error", "rv_nb_transits",
                                                       "rv_amplitude_robust", "rv_chisq_pvalue", "radial_velocity",
                                                       "grvs_mag")}
    cols |= {k: _by_source(ap, source_ids, k) for k in ("teff_gspphot", "logg_gspphot", "ag_gspphot", "radius_flame",
                                                        "mass_flame")}
    cols["evolstage_flame"] = _by_source(ap, source_ids, "evolstage_flame")
    out = {}
    for k, sid in enumerate(source_ids):
        row = {name: float(v[k]) for name, v in cols.items()}
        g = float(c["G"][at[int(sid)]])
        plx, a_g = row["parallax"], row["ag_gspphot"]
        row["M_G"] = g + 5 * np.log10(plx) - 10 - (a_g if np.isfinite(a_g) else 0.0) if plx > 0 else np.nan
        row["extinction_used"] = bool(np.isfinite(a_g))
        out[int(sid)] = row
    return out


def eb_facts(c, s, tables, found, light) -> list[dict]:
    """For each of ``ECLIPSING``: what it is, what DR3, VSX, SIMBAD and DR4 say, and the period folded on (a catalogue's
    where one is known, else the search's best, with its aliases)."""
    src = tables.get("dr3_source", {"source_id": np.zeros(0, np.int64)})
    ruwe = dict(zip(src["source_id"].tolist(), np.asarray(src.get("ruwe", [])).tolist(), strict=False))
    words = dr4_words(ECLIPSING)
    phys = physics(c, tables, ECLIPSING)
    at = {int(x): i for i, x in enumerate(c["source_id"])}
    out = []
    for sid in ECLIPSING:
        i, ps_ = at[sid], found[sid]
        known = bool(s["known_binary"][i] and np.isfinite(s["period"][i]))
        dr3_sb = s["dr3_nss"][i] in ("SB1", "SB2", "SB1C", "SB2C")
        dr4 = words[sid]
        dr4_sb = "spectroscopic" in dr4
        if dr3_sb or dr4_sb:
            sb = "yes (" + ", ".join(w for w, f in (("DR3", dr3_sb), ("DR4", dr4_sb)) if f) + ")"
        elif dr4.startswith("not"):
            sb = "no orbit in DR3; DR4 not matched"
        else:
            sb = "no (DR3, DR4)"
        name = s["vsx_name"][i] if known else ""
        what = f"known EB: {name}, VSX {s['vsx_type'][i]}" if known else "candidate, in no catalogue"
        period = float(s["period"][i]) if known else ps_["period"]
        in_box = n_dip = 0
        if not known:
            t, y = light[sid][:2]
            win = in_common_windows(t)
            _, _, red = _dimmed_epochs(ps.PPT * y, win)
            hours = 24 * f_period(t, ps_["t0"], ps_["period"])
            n_dip, in_box = int(red.sum()), int(np.sum(red & (np.abs(hours) <= 0.6 * 24 * ps_["duration"])))
        out.append({"in_box": in_box, "n_dip": n_dip,
                    "source_id": sid, "rank": int(c["rank"][i]), "G": float(c["G"][i]), "bp_rp": float(c["bp_rp"][i]),
                    "what": what, "known": known, "name": name, "dr4": dr4, "sb": sb, "ruwe": ruwe.get(sid, np.nan),
                    "events": int(c["n_events"][i]), "low": float(c["partner_low"][i]),
                    "period": period, "period_from": "VSX" if known else "search",
                    "aliases": ps_["aliases"], "p_low": ps_["p_low"], "p_high": ps_["p_high"],
                    "duration": ps_["duration"], "t0": None if known else ps_["t0"], "physics": phys[sid]})
    return out


def draw_eb_folds(facts, light) -> None:
    """kv05: each eclipsing binary (confirmed and candidates) folded on its period, phase 0 at mid-eclipse: the whole
    phase, and the hours around the eclipse; labelled with what it is, DR4's flags and whether it is a spectroscopic
    binary (the details in the book's Table kv)."""
    for page, p0 in enumerate(range(0, len(facts), EB_PER_PAGE), start=1):
        _eb_page(facts[p0:p0 + EB_PER_PAGE], light, f"kv05_eb_folds_{page}.pdf")


def _eb_page(facts, light, name) -> None:
    """One page of kv05 (``draw_eb_folds``)."""
    import matplotlib.pyplot as plt
    with ps.style():
        fig, axes = plt.subplots(len(facts), 2, figsize=(ps.WIDTH, 2.9 * len(facts) + 0.6),
                                 gridspec_kw={"width_ratios": (2.2, 1.0)}, squeeze=False)
        for (a, b), f in zip(axes, facts, strict=True):
            t, y = light[f["source_id"]][:2]
            win = in_common_windows(t)
            yy = ps.PPT * y
            med, mad, red = _dimmed_epochs(yy, win)
            t0 = f["t0"] if f["t0"] is not None else t[red][np.argmin(yy[red])]
            phase = ((t - t0) / f["period"] + 0.5) % 1.0 - 0.5
            hours = 24 * f["period"] * phase
            _points(a, phase, yy, win, red)
            _points(b, hours, yy, win, red)
            for ax in (a, b):
                _flux_axis(ax, yy, med, mad)
            a.set_xlim(-0.5, 0.5)
            half = max(12.0, 3 * 24 * f["duration"])
            b.set_xlim(-half, half)
            head = rf"\#{f['rank']}  Gaia {f['source_id']}, $G$ {f['G']:.1f}"
            lines = [head, f["what"], f"DR4: {f['dr4']}", f"Spectroscopic binary: {f['sb']}"]
            text = "\n".join(lines).replace("_", " ")             # the catalogues' words; the star line is LaTeX
            star = _star_words(f["physics"])
            a.set_title(text + ("\n" + star if star else ""), loc="left", fontsize=10)
            if f["known"]:
                ptext = rf"$P$ = {f['period']:.5g} d" + "\n(VSX; one eclipse caught)"
            else:
                ptext = (rf"$P$ = {f['period']:.4g} d (best of" + "\n"
                         + f"{f['aliases']}, {f['p_low']:.3g}--{f['p_high']:.3g} d)" + "\n"
                         + f"{f['in_box']} of {f['n_dip']} dimmings in eclipse")
            b.set_title(ptext, loc="left", fontsize=9)
        axes[-1, 0].set_xlabel("Phase")
        axes[-1, 1].set_xlabel("Hours from mid-eclipse")
        fig.supylabel(ps.FLUX_LABEL)
        ps.save(fig, name)


def eb_table(facts) -> None:
    """The eclipsing binaries' details as a LaTeX table (the book's Table kv)."""
    head = [r"\begin{tabular}{rllllrrl}", r"\toprule",
            r"\# & what & DR4's flags & spectroscopic binary & RUWE (DR3) & events & low & $P$ [d] \\", r"\midrule"]
    head[0] = r"\begin{tabular}{rllllrrll}"
    head[2] = head[2].replace(r"$P$ [d] \\", r"$P$ [d] & dimmings in eclipse \\")
    rows = []
    for f in facts:
        p = (f"{f['period']:.5f} (VSX)" if f["known"]
             else f"{f['period']:.4g}, {f['aliases']} fit, {f['p_low']:.3g}--{f['p_high']:.3g}")
        what = f["what"].replace("known EB: ", "") if f["known"] else "candidate"
        box = "one eclipse caught" if f["known"] else f"{f['in_box']} of {f['n_dip']}"
        cells = (str(f["rank"]), what, f["dr4"], f["sb"], f"{f['ruwe']:.1f}", str(f["events"]), f"{f['low']:.2f}", p, box)
        rows.append(" & ".join(cells) + r" \\")
    EB_TABLE.write_text("\n".join(["% generated by studies/113_eb_known.py -- do not edit", *head, *rows,
                                   r"\bottomrule", r"\end{tabular}"]) + "\n")


def _star_words(ph: dict) -> str:
    """One line for kv05's title: the absolute magnitude, FLAME's radius, the radial velocity's range (what is known)."""
    parts = []
    if np.isfinite(ph["M_G"]):
        parts.append(rf"$M_G$ {ph['M_G']:.1f}")
    if np.isfinite(ph["radius_flame"]):
        parts.append(rf"$R$ {ph['radius_flame']:.1f} $R_\odot$")
    if np.isfinite(ph["rv_amplitude_robust"]):
        parts.append(f"RV range {ph['rv_amplitude_robust']:.0f} km/s over {ph['rv_nb_transits']:.0f} transits")
    return ", ".join(parts)


def _cell(v, fmt) -> str:
    return "--" if not np.isfinite(v) else format(v, fmt)


def _chance(p) -> str:
    """DR3's ``rv_chisq_pvalue`` for a table: "--" where none, "0" where it underflowed (DR3 stores 0)."""
    if not np.isfinite(p):
        return "--"
    return "0" if p == 0 else support.sci(p)


def physics_table(facts) -> None:
    """What DR3 says of each eclipsing binary's star (the book's Table kv-physics): parallax, absolute magnitude,
    GSP-Phot's T_eff and log g, FLAME's radius, and the radial velocity's range and constancy."""
    head = [r"\begin{tabular}{rrrrrrrrr}", r"\toprule",
            r"\# & $\varpi$ [mas] & $M_G$ & $T_\mathrm{eff}$ [K] & $\log g$ & $R$ [$R_\odot$] & RV transits "
            r"& RV range [km/s] & constant-RV chance \\", r"\midrule"]
    rows = []
    for f in facts:
        ph = f["physics"]
        plx = ("--" if not np.isfinite(ph["parallax"])
               else f"{ph['parallax']:.2f} $\\pm$ {ph['parallax_error']:.2f}")
        mg = _cell(ph["M_G"], ".1f") + ("" if ph["extinction_used"] or not np.isfinite(ph["M_G"]) else "$^*$")
        chance = _chance(ph["rv_chisq_pvalue"])
        cells = (str(f["rank"]), plx, mg, _cell(ph["teff_gspphot"], ".0f"), _cell(ph["logg_gspphot"], ".2f"),
                 _cell(ph["radius_flame"], ".1f"), _cell(ph["rv_nb_transits"], ".0f"),
                 _cell(ph["rv_amplitude_robust"], ".0f"), chance)
        rows.append(" & ".join(cells) + r" \\")
    PHYSICS_TABLE.write_text("\n".join(["% generated by studies/113_eb_known.py -- do not edit", *head, *rows,
                                        r"\bottomrule", r"\end{tabular}"]) + "\n")


def _physics_numbers(facts) -> dict:
    """The named binaries' DR3 facts for the book (FiftyOneParallax, FiftyOneMG, ..., FifteenRvRange, HsTeff):
    "--" where DR3 has none."""
    names = {NAMED["FiftyOne"]: "FiftyOne", NAMED["Fifteen"]: "Fifteen", NAMED["Four"]: "Four", NAMED["Hs"]: "Hs"}
    out = {}
    for f in facts:
        n, ph = names[f["source_id"]], f["physics"]
        distance = 1000 / ph["parallax"] if ph["parallax"] > 0 else np.nan
        out.update({f"{n}Parallax": _cell(ph["parallax"], ".2f"), f"{n}ParallaxError": _cell(ph["parallax_error"], ".2f"),
                    f"{n}Distance": _cell(round(distance, -1), ".0f"), f"{n}MG": _cell(ph["M_G"], ".1f"),
                    f"{n}Teff": _cell(round(ph["teff_gspphot"], -1), ".0f"), f"{n}Logg": _cell(ph["logg_gspphot"], ".2f"),
                    f"{n}Radius": _cell(ph["radius_flame"], ".1f"), f"{n}Mass": _cell(ph["mass_flame"], ".2f"),
                    f"{n}AG": _cell(ph["ag_gspphot"], ".2f"), f"{n}Rv": _cell(ph["radial_velocity"], ".1f"),
                    f"{n}RvRange": _cell(ph["rv_amplitude_robust"], ".0f"),
                    f"{n}RvTransits": _cell(ph["rv_nb_transits"], ".0f"), f"{n}RvChance": _chance(ph["rv_chisq_pvalue"]),
                    f"{n}Grvs": _cell(ph["grvs_mag"], ".1f"), f"{n}BpRp": f"{f['bp_rp']:.2f}"})
    return out


GIANT_MG, DWARF_MG = 2.0, 3.5          # M_G below: a giant; above: a dwarf (between: subgiants, the turn-off)


def luminosity_split(c, pick, tables) -> dict:
    """The candidates' (and the shortlist's) absolute magnitudes (``physics``, every candidate with a parallax): how many
    giants, dwarfs and in between, and GSP-Phot's log g above 3.8 (a dwarf's)."""
    phys = physics(c, tables, c["source_id"])
    mg = np.array([phys[int(x)]["M_G"] for x in c["source_id"]])
    logg = np.array([phys[int(x)]["logg_gspphot"] for x in c["source_id"]])
    ok = np.isfinite(mg)
    return {"MgStars": int(ok.sum()), "MgGiants": int((mg < GIANT_MG).sum()), "MgDwarfs": int((mg >= DWARF_MG).sum()),
            "MgBetween": int(((mg >= GIANT_MG) & (mg < DWARF_MG)).sum()), "MgMedian": f"{np.nanmedian(mg):.1f}",
            "LoggDwarf": int((logg > 3.8).sum()), "LoggStars": int(np.isfinite(logg).sum()),
            "MgShortlistGiants": int((mg[pick] < GIANT_MG).sum()), "MgShortlistMedian": f"{np.nanmedian(mg[pick]):.1f}",
            "GiantMg": f"{GIANT_MG:.0f}", "DwarfMg": f"{DWARF_MG:.1f}"}


def _fits_at(search, period) -> bool:
    """Whether ``period`` fits as well as the search's best (within ``DLNL_ALIAS``)."""
    j = int(np.argmin(np.abs(search["grid"] - period)))
    return bool(search["log_likelihood"][j] >= search["log_likelihood"].max() - DLNL_ALIAS)


def _eb_numbers(facts) -> dict:
    """Each candidate's best period, its aliases and their range, by rank (FifteenP, FifteenAliases, ...)."""
    names = {15: "Fifteen", 51: "FiftyOne", 4: "Four"}
    out = {}
    for f in facts:
        if f["known"] or f["rank"] not in names:
            continue
        n = names[f["rank"]]
        out.update({f"{n}P": f"{f['period']:.4g}", f"{n}Aliases": f["aliases"], f"{n}Low": f"{f['p_low']:.3g}",
                    f"{n}High": f"{f['p_high']:.3g}", f"{n}Hours": f"{24 * f['duration']:.1f}",
                    f"{n}InBox": f["in_box"], f"{n}Dips": f["n_dip"]})
    return out


def surveys(c, tables, pick) -> dict:
    """Every survey match (``kv.SURVEYS``) with its class and period, in ``surveys.csv``; K2's light curves per
    shortlisted star; the named binaries' lines printed. Returns the book's numbers: the matches per survey (Atlas,
    Asassn, ...), ATLAS's "dubious" ones, ASAS-SN's detached eclipsing binaries (EA: the first's rank and period), the
    shortlisted stars K2 was asked about and those with light curves."""
    rank = dict(zip(c["source_id"].tolist(), c["rank"].tolist(), strict=True))
    rows = []
    for name in kv.SURVEYS:
        if name not in tables or tables[name]["source_id"].size == 0:
            continue
        t = kv.survey_summary(tables[name])
        for k in range(t["source_id"].size):
            sid = int(t["source_id"][k])
            rows.append((rank.get(sid, -1), sid, name, t["class"][k], t["period"][k], t["angDist"][k]))
    rows.sort()
    with open(OUT / "surveys.csv", "w") as fh:
        fh.write("rank,source_id,survey,class,period,arcsec\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.6f},{r[5]:.2f}\n")
    named = set(ECLIPSING)
    for r in rows:
        if r[1] in named:
            print(f"survey: #{r[0]} {r[2]} class {str(r[3])} period {r[4]:.6g} d at {r[5]:.1f}″")
    k2_counts = {int(f.name): int((f / "asked").read_text()) for f in K2_DIR.glob("*") if (f / "asked").exists()}
    with_k2 = [rank.get(s, -1) for s, n in k2_counts.items() if n]
    print(f"surveys: {len(rows)} matches over {len({r[1] for r in rows})} candidates; K2 light curves for the "
          f"shortlist's {sorted(with_k2)}")
    out = {f"Survey{name.capitalize()}": sum(r[2] == name for r in rows) for name in kv.SURVEYS}
    out["SurveyAtlasDubious"] = sum(r[2] == "atlas" and str(r[3]) == "dubious" for r in rows)
    ea = [r for r in rows if r[2] == "asassn" and str(r[3]) == "EA"]
    out.update({"SurveyAsassnEa": len(ea), "SurveyAsassnEaRank": ea[0][0] if ea else "--",
                "SurveyAsassnEaPeriod": f"{ea[0][4]:.2f}" if ea else "--",
                "SurveyEaShortlisted": "yes" if ea and pick[c["rank"] == ea[0][0]].any() else "no",
                "KTwoAsked": len(k2_counts), "KTwoWith": len(with_k2), "SurveyStars": len({r[1] for r in rows})})
    return out


def numbers(c, s, pick, rep, tables, co, fl, light_hs) -> dict:
    src = tables.get("dr3_source", {"source_id": np.zeros(0, np.int64)})
    sim = tables.get("simbad")
    neighbour = 0
    if sim:                                    # a SIMBAD match that is another Gaia DR3 source: a neighbour's entry
        for sid, name in zip(sim["source_id"], sim["main_id"], strict=True):
            if name.startswith("Gaia DR3 ") and int(name.split()[-1]) != int(sid):
                neighbour += 1
    n_dr3 = int(np.isin(c["source_id"], src["source_id"]).sum())
    var = int(np.sum(np.asarray(src.get("phot_variable_flag", [])) == "VARIABLE"))
    by = {int(x): i for i, x in enumerate(c["source_id"])}
    hs = by[2499270026780595968]
    t, y = light_hs
    phase, yy, win, red, med, mad = _phase(t, y, s["period"][hs])
    deep = np.sort(yy[np.abs(phase) < 0.03] - med)
    f15 = by[330070440016090368]
    d15 = _floats(c["event_depths"][f15])
    ruwe15 = float(src["ruwe"][list(src["source_id"]).index(330070440016090368)]) if "ruwe" in src else np.nan
    pct = lambda v: f"{100 * v:.0f}"                                             # noqa: E731
    r = fl["rates"]
    other = max(r[g][b] for g in r for b in r[g] if b != 4)
    top = [(t, n) for t, n in co["shared_times"] if n >= 3]
    def at_edge(windows):
        return [(t, n) for t, n in co["shared_times"]
                if any(0 < lo - t <= EDGE_DAYS or 0 <= t - hi < EDGE_DAYS for lo, hi in windows)]
    edge, first_edge = at_edge(DR4_COMMON_DIMMING_WINDOWS), at_edge(FIRST_WINDOWS)
    deep15 = d15[d15 >= 0.1]
    words = dr4_words(NAMED.values())
    return {
        **{f"kvDrFour{k}": words[v] for k, v in NAMED.items()},
        "kvShortlist": int(pick.sum()), "kvRepeating": int(rep.sum()), "kvOneEvent": int((pick & ~rep).sum()),
        "kvDrThreeRows": n_dr3, "kvDrThreeMissing": int(c["source_id"].size - n_dr3),
        "kvDrThreeEclipsing": int(s["dr3_eb"].sum()), "kvDrThreeClass": int((s["dr3_class"] != "").sum()),
        "kvDrThreePulsator": int(np.char.startswith(s["dr3_class"].astype(str), "DSCT").sum()),
        "kvDrThreeOrbit": int((s["dr3_nss"] != "").sum()), "kvDrThreeVariable": var,
        "kvVsx": int((s["vsx_name"] != "").sum()), "kvSimbad": int((s["simbad_name"] != "").sum()),
        "kvSimbadNamed": int(np.isin(s["simbad_type"], ("*", "PM*"), invert=True).sum() - (s["simbad_name"] == "").sum()),
        "kvKnown": int(s["known_binary"].sum()), "kvKnownShortlist": int((pick & s["known_binary"]).sum()),
        "kvKnownRepeating": int((rep & s["known_binary"]).sum()), "kvNeighbour": neighbour,
        "kvWithPeriod": int(np.isfinite(s["period"]).sum()),
        "kvNearDeg": f"{NEAR_DEG:g}", "kvSameDays": f"{SAME_DAYS:g}", "kvShuffles": SHUFFLES,
        "kvPairs": co["pairs"], "kvShared": co["shared"], "kvSharingStars": co["stars_sharing"],
        "kvNullMean": f"{co['null'].mean():.1f}", "kvNullMax": int(co["null"].max()),
        "kvTopTimes": ", ".join(f"{t:.1f} ({n})" for t, n in top), "kvTimes": len(co["shared_times"]),
        "kvEdgeTimes": ", ".join(f"{t:.1f} ({n})" for t, n in sorted(edge)), "kvEdgeDays": f"{EDGE_DAYS:g}",
        "kvFirstEdgeTimes": ", ".join(f"{t:.1f}" for t, n in sorted(first_edge)), "kvFirstEdgeCount": len(first_edge),
        "kvWindows": ", ".join(f"{lo:g}--{hi:g}" for lo, hi in DR4_COMMON_DIMMING_WINDOWS),
        "kvFlagStars": f"{fl['stars']:,}".replace(",", r"\,"),
        "kvFlagEpochs": f"{fl['n']['outside']:,}".replace(",", r"\,"),
        "kvFlagOutside": pct(r["outside"][4]), "kvFlagDips": pct(r["dips"][4]), "kvFlagBright": pct(r["bright"][4]),
        "kvFlagCandDip": pct(r["cand_dip"][4]), "kvFlagCandOther": pct(r["cand_other"][4]),
        "kvFlagCandDipN": fl["n"]["cand_dip"], "kvFlagOtherMax": f"{100 * other:.2f}",
        "kvHsPeriod": f"{s['period'][hs]:.5f}", "kvHsEpochs": int(t.size), "kvHsRank": int(c["rank"][hs]),
        "kvHsDeep": f"{-deep[0]:.0f}", "kvHsPartner": f"{-deep[1]:.0f}",
        "kvFifteenRuwe": f"{ruwe15:.1f}", "kvFifteenEvents": int(d15.size),
        "kvFifteenDeep": int(deep15.size), "kvFifteenShallow": f"{1e3 * d15[d15 < 0.1].min():.0f}" if (d15 < 0.1).any() else "",
        "kvFifteenDepthLow": f"{1e3 * deep15.min():.0f}", "kvFifteenDepthHigh": f"{1e3 * deep15.max():.0f}",
    }


def main(draw: bool = True) -> dict:
    c = candidates()
    tables = fetched()
    missing = [n for n in (*kv.DR3_QUERIES, *kv.CATALOGUES) if n not in tables]
    if missing:
        print(f"not fetched yet: {missing} (run with --fetch); reading the rest")
    s = kv.known_status(c["source_id"], tables)
    pick, rep = shortlist(c)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ("rank", "source_id", "G", "bp_rp", "n_events", "n_paired", "partner_low", "depth_max")
    known_cols = ("known_binary", "period", "dr3_eb", "dr3_eb_period", "dr3_class", "dr3_nss", "dr3_nss_period",
                  "vsx_name", "vsx_type", "vsx_period", "simbad_name", "simbad_type")
    with open(OUT / "known.csv", "w") as fh:
        fh.write(",".join((*cols, "shortlist", "repeating", *known_cols)) + "\n")
        for i in range(c["source_id"].size):
            vals = [str(c[k][i]) for k in cols] + [str(pick[i]), str(rep[i])] + [str(s[k][i]) for k in known_cols]
            fh.write(",".join(v.replace(",", ";") for v in vals) + "\n")
    survey_numbers = surveys(c, tables, pick)
    co = coincidences(c, *positions(c, tables))
    fl = flag_rates(c)
    has_p = np.isfinite(s["period"])
    rows = np.flatnonzero(pick | has_p)
    light = dict(zip(rows.tolist(), curves(c["source_id"][rows]), strict=True))
    hs = int(np.flatnonzero(c["source_id"] == 2499270026780595968)[0])
    nums = numbers(c, s, pick, rep, tables, co, fl, light[hs])
    eb_light = dict(zip(ECLIPSING, curves(np.array(ECLIPSING), sigma=True), strict=True))
    facts = eb_facts(c, s, tables, periods(ECLIPSING, eb_light), eb_light)
    hs_fit = [f for f in facts if f["known"]][0]
    hs_search = periods(ECLIPSING, eb_light)[2499270026780595968]
    nums.update({"kvEbConfirmed": sum(f["known"] for f in facts), "kvEbCandidates": sum(not f["known"] for f in facts),
                 "kvHsAliases": f"{hs_search['aliases']:,}".replace(",", r"\,"),
                 "kvHsAliasLow": f"{hs_search['p_low']:.2f}", "kvHsAliasHigh": f"{hs_search['p_high']:.0f}",
                 "kvHsVsxFits": "yes" if _fits_at(hs_search, hs_fit["period"]) else "no",
                 **{f"kvEb{k}": v for k, v in _eb_numbers(facts).items()},
                 **{f"kvDrThree{k}": v for k, v in _physics_numbers(facts).items()},
                 **{f"kv{k}": v for k, v in luminosity_split(c, pick, tables).items()},
                 **{f"kv{k}": v for k, v in survey_numbers.items()}})
    support.replace_numbers("kv", nums)
    eb_table(facts)
    physics_table(facts)
    for f in facts:
        print(f"#{f['rank']}:", {k: round(v, 3) if isinstance(v, float) else v for k, v in f["physics"].items()})
    print({k: nums[k] for k in ("kvShortlist", "kvRepeating", "kvKnown", "kvPairs", "kvShared", "kvNullMean",
                                "kvNullMax", "kvTopTimes", "kvFlagOutside", "kvFlagCandDip", "kvNeighbour")})
    if draw:
        order = lambda m: [i for i in rows if m[i]]                                  # noqa: E731 (rank order)
        for name, ids in TARGETS.items():
            target_figure(c, ids, light, s, name)
        draw_eb_folds(facts, eb_light)
        draw_coincidences(co)
        draw_eclipse(*light[hs], s["period"][hs], r"\#" + f"{c['rank'][hs]}, HS Cet: Gaia {c['source_id'][hs]}")
        pages(c, order(rep), light, "shortlist_repeating", s, per_page=4)
        pages(c, order(pick & ~rep), light, "shortlist_one_event", s)
        pages(c, order(has_p), light, "folds", s, period=s["period"])
    return nums


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch(again="--again" in sys.argv[1:])
    else:
        main(draw="--no-figures" not in sys.argv[1:])
