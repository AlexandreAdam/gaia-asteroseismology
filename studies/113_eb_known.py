"""
Study 113: what catalogues already know about study 110's eclipse candidates, and what else the candidates tell us
(2026-12-03).

Study 110 lists 380 quiet stars dipping on a few epochs, the five common windows of DR4 left out. Which of them are
known binaries, and with what period? Asked of the catalogues (``observations.known_variables``):

  Gaia DR3, by source_id    gaia_source (position, RUWE, flags), vari_eclipsing_binary (period, depths), the classifier's
                            best class, nss_two_body_orbit
  VSX and SIMBAD            by DR3's position, within 3″ (VizieR's and SIMBAD's services, Harvard's mirrors first)

DR4's own tables (its variability classes, ``AllSourceFlags``, its orbits) are study 111's, read on the mirror.

**The shortlist.** The candidates whose dips look most like the star's: at least two dip epochs with the other field of
view's transit (106 minutes away) measured, at least half of them low too, and at least two events. Split by whether
the dips repeat at a similar depth (at least two events at half the deepest one's depth or more: "repeating") or one
event dominates ("one event": an eclipse seen once, or a bad pass).

**The folds.** A candidate with a known period P has its G light curve folded on it, phase 0 at its deepest dip,

    φ = ((t − t_deepest)/P + ½) mod 1 − ½,

so that a real eclipse's other dips fall at φ = 0 (the primary) or near ±½ (the secondary), and dips from the data
fall anywhere.

**Dips shared by neighbours on the sky.** Two candidates within ``NEAR_DEG`` of each other on the sky whose events fall
within ``SAME_DAYS`` of each other: Gaia sees stars a few degrees apart in the same pass, so an event of the
instrument confined to part of the focal plane (or to one pass) dips both, as the five common windows dip thousands of
stars at once. Counted over all such pairs, against the same count with the candidates' event-time lists shuffled
among them (``SHUFFLES`` times): the count expected by chance from the stars' own number of events.

**DR4's epoch flags.** Gaia's reasons for each epoch, as our flag bits 1–7 (``observations.gaia_epochs.FLAG_MAP``), read
on every clean quiet star's G epochs (``dr4-campaign-v0/clean-quiet``): the share of epochs with each bit, outside the
common windows, in the five common dips, in the bright window, and on the candidates' dip and other epochs. A flag that
marked the dips would be set more often on them.

Usage:

    python studies/113_eb_known.py --fetch     # the queries (network; a few small ones), into data/eb_candidates/crossmatch/;
                                               # tables already there are kept (--fetch --again redoes them all)
    python studies/113_eb_known.py             # read them: known.csv, the pages and folds (PNG), the book's figures
                                               # (figures/kv*.pdf) and numbers (kv…)

Reads ``data/eb_candidates/eb_candidates.npz`` (study 110), ``data/runs/dr4-campaign-v0/quiet/epochs.npz`` and
``data/runs/dr4-campaign-v0/clean-quiet/clean_*.h5``; writes ``data/eb_candidates/crossmatch/*.npz`` (the catalogues'
rows), ``data/eb_candidates/known/{known.csv, shortlist_*.png, folds_*.png}`` (not in git: to share as files), the
figures ``kv01``–``kv05``, the numbers ``kv…`` and the book's table ``notes/dr4_book/kv_known_table.tex``.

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
from gaia_asteroseismology.observations.common_dips import (  # noqa: E402
    DR4_COMMON_DIP_WINDOWS,
    TIME_TO_BJD,
    in_common_dips,
    in_common_windows,
)
from gaia_asteroseismology.observations.gaia_epochs import FLAG_MAP  # noqa: E402

CANDIDATES = support.DATA / "eb_candidates" / "eb_candidates.npz"
EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
CLEAN = support.DATA / "runs" / "dr4-campaign-v0" / "clean-quiet"
FETCHED = support.DATA / "eb_candidates" / "crossmatch"
OUT = support.DATA / "eb_candidates" / "known"
PER_PAGE = 6
NEAR_DEG = 5.0          # two candidates "neighbours" on the sky [deg]
SAME_DAYS = 0.3         # two events "the same" [d]: one pass, its two fields of view
SHUFFLES = 200
SEED = 113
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
    for name in kv.CATALOGUES:
        if name in have:
            print(f"{name}: kept ({have[name]['source_id'].size} matches)", flush=True)
            continue
        out = kv.xmatch(src["source_id"], src["ra"], src["dec"], name)
        np.savez(FETCHED / f"{name}.npz", **out)
        print(f"{name}: {out['source_id'].size if out else 0} matches", flush=True)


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
    windows, dips = in_common_windows(t), in_common_dips(t)
    order = np.argsort(sid, kind="stable")
    ss = sid[order]
    is_dip, in_cand = np.zeros(sid.size, bool), np.zeros(sid.size, bool)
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
        is_dip[ok[(y - med) < -5 * mad]] = True
    groups = {"outside": ~windows, "dips": dips, "bright": windows & ~dips, "cand_dip": is_dip,
              "cand_other": in_cand & ~is_dip}
    rates = {name: {b: float(np.mean((flag[sel] >> b) & 1)) for b in range(1, 8)} for name, sel in groups.items()}
    return {"rates": rates, "n": {name: int(sel.sum()) for name, sel in groups.items()}, "stars": int(np.unique(sid).size),
            "bits": {b: n for n, b in FLAG_MAP.items()}}


def curves(source_id) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each source's (t, y) on its clean G epochs."""
    with np.load(EPOCHS) as f:
        index = {int(s): i for i, s in enumerate(f["source_id"])}
        idx = np.array([index[int(s)] for s in source_id])
        order = np.argsort(idx)
        y, m, t = (f[k][idx[order]] for k in ("y", "mask", "t"))
    inv = np.argsort(order)
    y, m, t = y[inv], m[inv].astype(bool), t[inv]
    return [(t[i][m[i]], y[i][m[i]]) for i in range(len(source_id))]


def _dips(y, win):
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
    """The whole light curve and (``ax_zoom`` not None) the deepest dip's three days; dip epochs red, the common
    windows grey."""
    import matplotlib.pyplot as plt
    win = in_common_windows(t)
    yy, tt = ps.PPT * y, ps.bjd(t)
    med, mad, red = _dips(yy, win)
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
    med, mad, red = _dips(yy, win)
    t0 = t[red][np.argmin(yy[red])] if red.any() else t[np.argmin(yy)]
    return ((t - t0) / period + 0.5) % 1.0 - 0.5, yy, win, red, med, mad


def draw_fold(ax, t, y, period):
    """The light curve folded on ``period`` [d], phase 0 at the deepest dip (module docstring)."""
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


def pages(c, rows, light, name, s=None, period=None, per_page=PER_PAGE, book=None):
    """Pages of ``per_page`` stars: light curve and zoom, or (with ``period``) light curve and fold; PNG pages to share
    and, with ``book``, the same pages as the book's figures ``{book}_{k}.pdf``."""
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    for k, p0 in enumerate(range(0, len(rows), per_page), start=1):
        chunk = rows[p0:p0 + per_page]
        with ps.style():
            fig, axes = plt.subplots(len(chunk), 2, figsize=(ps.WIDTH, 2.05 * len(chunk) + 0.7),
                                     gridspec_kw={"width_ratios": (3.0, 1.4)}, squeeze=False)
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
            fig.tight_layout()
            fig.savefig(OUT / f"{name}_{k}.png", dpi=110)
            if book:
                fig.savefig(support.FIGURES / f"{book}_{k}.pdf", bbox_inches="tight")
            plt.close("all")


def draw_coincidences(co: dict) -> None:
    """kv03: the shared-dip count against its shuffled null; the times most candidates share."""
    import matplotlib.pyplot as plt
    with ps.style():
        fig, (a, b) = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.0), gridspec_kw={"width_ratios": (1, 1.3)})
        edges = np.arange(-0.5, max(co["null"].max(), co["shared"]) + 1.5)
        a.hist(co["null"], bins=edges, color=ps.COLOURS[6], label="Shuffled")
        a.axvline(co["shared"], color=ps.COLOURS[3], lw=2.5, label="Observed")
        a.set_xlabel("Pairs sharing a dip")
        a.set_ylabel("Shuffles")
        a.legend(frameon=False, loc="upper center")
        tt = np.array([t for t, _ in co["shared_times"]])
        nn = np.array([n for _, n in co["shared_times"]])
        for k, (lo, hi) in enumerate(DR4_COMMON_DIP_WINDOWS):
            b.axvspan(lo, hi, color=ps.COLOURS[2], alpha=0.6, lw=0, label="Common windows" if k == 0 else None)
        b.vlines(tt, 0, nn, color=ps.COLOURS[0], lw=2)
        b.set_ylim(0, nn.max() + 1.5)
        b.legend(frameon=False, loc="upper left")
        b.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        b.set_xlabel(r"Time [BJD$_{\rm TCB}$ $-$ 2\,450\,000]")
        b.set_ylabel("Candidates dipping")
        ps.save(fig, "kv03_shared_dips.pdf")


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
    edge = [(t, n) for t, n in co["shared_times"]
            if any(0 < lo - t <= EDGE_DAYS or 0 <= t - hi < EDGE_DAYS for lo, hi in DR4_COMMON_DIP_WINDOWS)]
    deep15 = d15[d15 >= 0.1]
    return {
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
        "kvWindows": ", ".join(f"{lo:g}--{hi:g}" for lo, hi in DR4_COMMON_DIP_WINDOWS),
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


KNOWN_TABLE = support.NOTES / "dr4_book" / "kv_known_table.tex"


def _tex(text: str) -> str:
    return str(text).replace("_", r"\_").replace("*", r"$\ast$").replace("|", "/").replace("&", r"\&")


def known_table(c, s, pick, rep) -> None:
    """The candidates any catalogue says something about, beyond "a star", as rows of a LaTeX table (the book's
    Table kv): rank, Gaia DR3 source_id, G, the shortlist, the share of low partners, each catalogue's word, the period."""
    named = (s["known_binary"] | (s["vsx_name"] != "") | (s["dr3_class"] != "")
             | ~np.isin(s["simbad_type"], ("", "*", "PM*")))
    lines = []
    for i in sorted(np.flatnonzero(named), key=lambda k: c["rank"][k]):
        where = "repeating" if rep[i] else ("one event" if pick[i] else "")
        vsx = " ".join(v for v in (s["vsx_name"][i] if not s["vsx_name"][i].startswith("Gaia") else "",
                                   s["vsx_type"][i]) if v)
        sim = s["simbad_type"][i] if s["simbad_type"][i] not in ("*", "PM*") else ""
        dr3 = " ".join(v for v in (s["dr3_nss"][i], s["dr3_class"][i]) if v)
        period = f"{s['period'][i]:.5g}" if np.isfinite(s["period"][i]) else ""
        low = f"{c['partner_low'][i]:.2f}" if np.isfinite(c["partner_low"][i]) else ""
        cells = (str(c["rank"][i]), str(c["source_id"][i]), f"{c['G'][i]:.1f}", where, low, dr3, vsx, sim, period)
        lines.append(" & ".join(_tex(v) for v in cells) + r" \\")
    head = [r"\begin{tabular}{rlrlrllll}", r"\toprule",
            r"\# & Gaia DR3 & $G$ & shortlist & low & DR3 & VSX & SIMBAD & $P$ [d] \\", r"\midrule"]
    KNOWN_TABLE.write_text("\n".join(["% generated by studies/113_eb_known.py -- do not edit", *head, *lines,
                                      r"\bottomrule", r"\end{tabular}"]) + "\n")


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
    co = coincidences(c, *positions(c, tables))
    fl = flag_rates(c)
    has_p = np.isfinite(s["period"])
    rows = np.flatnonzero(pick | has_p)
    light = dict(zip(rows.tolist(), curves(c["source_id"][rows]), strict=True))
    hs = int(np.flatnonzero(c["source_id"] == 2499270026780595968)[0])
    nums = numbers(c, s, pick, rep, tables, co, fl, light[hs])
    support.replace_numbers("kv", nums)
    known_table(c, s, pick, rep)
    print({k: nums[k] for k in ("kvShortlist", "kvRepeating", "kvKnown", "kvPairs", "kvShared", "kvNullMean",
                                "kvNullMax", "kvTopTimes", "kvFlagOutside", "kvFlagCandDip", "kvNeighbour")})
    if draw:
        order = lambda m: [i for i in rows if m[i]]                                  # noqa: E731 (rank order)
        pages(c, order(rep), light, "shortlist_repeating", s, per_page=4, book="kv01_repeating")
        pages(c, order(pick & ~rep), light, "shortlist_one_event", s, book="kv02_one_event")
        draw_coincidences(co)
        draw_eclipse(*light[hs], s["period"][hs], r"\#" + f"{c['rank'][hs]}, HS Cet: Gaia {c['source_id'][hs]}")
        pages(c, order(has_p), light, "folds", s, period=s["period"], book="kv05_folds")
    return nums


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch(again="--again" in sys.argv[1:])
    else:
        main(draw="--no-figures" not in sys.argv[1:])
