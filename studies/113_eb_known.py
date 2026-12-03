"""
Study 113: what catalogues already know about study 110's eclipse candidates (2026-12-03).

Study 110 lists 380 quiet stars dipping on a few epochs, the five common windows of DR4 left out. Which of them are
known binaries, and with what period? Asked of the catalogues (``observations.known_variables``):

  Gaia DR3, by source_id    gaia_source (position, RUWE, flags), vari_eclipsing_binary (period, depths), the classifier's
                            best class, nss_two_body_orbit
  VSX and SIMBAD            by DR3's position, within 3″ (CDS XMatch)

DR4's own tables (its variability classes, ``AllSourceFlags``, its orbits) are study 111's, read on the mirror.

**The shortlist.** The candidates whose dips look most like the star's: at least two dip epochs with the other field of
view's transit (106 minutes away) measured, at least half of them low too, and at least two events. Split by whether
the dips repeat at a similar depth (at least two events at half the deepest one's depth or more: "repeating") or one
event dominates ("one event": an eclipse seen once, or a bad pass).

**The folds.** A candidate with a known period P has its G light curve folded on it, phase 0 at its deepest dip,

    φ = ((t − t_deepest)/P + ½) mod 1 − ½,

so that a real eclipse's other dips fall at φ = 0 (the primary) or near ±½ (the secondary), and dips from the data
fall anywhere.

Usage:

    python studies/113_eb_known.py --fetch     # the queries (network; a few small ones), into data/eb_candidates/crossmatch/
    python studies/113_eb_known.py             # read them: known.csv, the shortlist's pages and the folds (PNG)

Reads ``data/eb_candidates/eb_candidates.npz`` (study 110) and ``data/runs/dr4-campaign-v0/quiet/epochs.npz``; writes
``data/eb_candidates/crossmatch/*.npz`` (the catalogues' rows), ``data/eb_candidates/known/{known.csv, shortlist_*.png,
folds_*.png}``. Not in git: to share as files.

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import known_variables as kv  # noqa: E402
from gaia_asteroseismology.observations.common_dips import in_common_windows  # noqa: E402

CANDIDATES = support.DATA / "eb_candidates" / "eb_candidates.npz"
EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
FETCHED = support.DATA / "eb_candidates" / "crossmatch"
OUT = support.DATA / "eb_candidates" / "known"
PER_PAGE = 6


def candidates() -> dict:
    with np.load(CANDIDATES) as z:
        return {k: z[k] for k in z.files}


def fetch() -> None:
    """The catalogues' rows for the candidates (module docstring), one file each."""
    sid = candidates()["source_id"]
    FETCHED.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, query in kv.DR3_QUERIES.items():
        rows[name] = kv.dr3_rows(sid, query)
        np.savez(FETCHED / f"{name}.npz", **rows[name])
        print(f"{name}: {rows[name]['source_id'].size} rows", flush=True)
    src = rows["dr3_source"]
    for name, cat in kv.CATALOGUES.items():
        out = kv.xmatch(src["source_id"], src["ra"], src["dec"], cat)
        np.savez(FETCHED / f"{name}.npz", **out)
        print(f"{name}: {out['source_id'].size if out else 0} matches", flush=True)


def fetched() -> dict:
    out = {}
    for p in sorted(FETCHED.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            out[p.stem] = {k: z[k] for k in z.files}
    return out


def shortlist(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(in the shortlist, repeating) per candidate (module docstring)."""
    pick = (c["n_paired"] >= 2) & (np.nan_to_num(c["partner_low"]) >= 0.5) & (c["n_events"] >= 2)
    rep = np.zeros(pick.size, bool)
    for i in np.flatnonzero(pick):
        d = np.array([float(v) for v in str(c["event_depths"][i]).split(";") if v])
        rep[i] = np.sum(d >= 0.5 * d.max()) >= 2
    return pick, rep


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


def draw_light_curve(ax_full, ax_zoom, t, y):
    """The whole light curve and (``ax_zoom`` not None) the deepest dip's three days; dip epochs red, the common
    windows grey."""
    import matplotlib.pyplot as plt
    win = in_common_windows(t)
    yy, tt = ps.PPT * y, ps.bjd(t)
    med, mad, red = _dips(yy, win)
    for a in (ax_full, ax_zoom) if ax_zoom is not None else (ax_full,):
        a.plot(tt[win], yy[win], "o", ms=3, color=ps.COLOURS[6])
        a.plot(tt[~win & ~red], yy[~win & ~red], "o", ms=3, color=ps.COLOURS[0])
        a.plot(tt[red], yy[red], "o", ms=5, color=ps.COLOURS[3], zorder=3)
        _flux_axis(a, yy, med, mad)
    if ax_zoom is None:
        return
    deepest = tt[red][np.argmin(yy[red])] if red.any() else tt[np.argmin(yy)]
    ax_zoom.set_xlim(deepest - 1.5, deepest + 1.5)
    ax_zoom.xaxis.set_major_locator(plt.FixedLocator(deepest + np.array([-1.0, -0.5, 0.0, 0.5, 1.0])))
    ax_zoom.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{24 * (v - deepest):+.0f}"))


def draw_fold(ax, t, y, period):
    """The light curve folded on ``period`` [d], phase 0 at the deepest dip (module docstring)."""
    win = in_common_windows(t)
    yy = ps.PPT * y
    med, mad, red = _dips(yy, win)
    t0 = t[red][np.argmin(yy[red])] if red.any() else t[np.argmin(yy)]
    phase = ((t - t0) / period + 0.5) % 1.0 - 0.5
    ax.plot(phase[win], yy[win], "o", ms=3, color=ps.COLOURS[6])
    ax.plot(phase[~win & ~red], yy[~win & ~red], "o", ms=3, color=ps.COLOURS[0])
    ax.plot(phase[red], yy[red], "o", ms=5, color=ps.COLOURS[3], zorder=3)
    _flux_axis(ax, yy, med, mad)
    ax.set_xlim(-0.5, 0.5)


def _title(c, i, s=None):
    head = f"\\#{c['rank'][i]}  Gaia {c['source_id'][i]}   G {c['G'][i]:.1f}"
    if s is None:
        return head
    label = s["vsx_name"][i] or s["simbad_name"][i] or ""
    known = " ".join(v for v in (s["vsx_type"][i], s["dr3_class"][i], s["dr3_nss"][i]) if v)
    return f"{head}   {label.replace('_', ' ')}  {known.replace('_', ' ')}".rstrip()


def pages(c, rows, light, name, s=None, period=None):
    """Pages of ``PER_PAGE`` stars: light curve and zoom, or (with ``period``) light curve and fold."""
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    for p0 in range(0, len(rows), PER_PAGE):
        chunk = rows[p0:p0 + PER_PAGE]
        with ps.style():
            fig, axes = plt.subplots(len(chunk), 2, figsize=(ps.WIDTH * 1.4, 1.9 * len(chunk) + 0.6),
                                     gridspec_kw={"width_ratios": (3.2, 1.4 if period is not None else 1)},
                                     squeeze=False)
            for row, i in zip(axes, chunk, strict=True):
                t, y = light[i]
                if period is None:
                    draw_light_curve(row[0], row[1], t, y)
                    row[1].set_title("deepest event", loc="left")
                else:
                    draw_light_curve(row[0], None, t, y)
                    draw_fold(row[1], t, y, period[i])
                    row[1].set_title(f"folded, $P$ = {period[i]:.4g} d", loc="left")
                row[0].set_title(_title(c, i, s), loc="left")
            axes[-1, 0].set_xlabel(ps.TIME_LABEL)
            axes[-1, 1].set_xlabel("Phase" if period is not None else "Hours from the deepest epoch")
            fig.supylabel(ps.FLUX_LABEL)
            fig.tight_layout()
            fig.savefig(OUT / f"{name}_{p0 // PER_PAGE + 1}.png", dpi=110)
            plt.close("all")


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
    summary = {"candidates": int(c["source_id"].size), "known_binary": int(s["known_binary"].sum()),
               "with_period": int(np.isfinite(s["period"]).sum()), "shortlist": int(pick.sum()),
               "shortlist_known": int((pick & s["known_binary"]).sum()), "repeating": int(rep.sum()),
               "repeating_known": int((rep & s["known_binary"]).sum()),
               "dr3_eb": int(s["dr3_eb"].sum()), "vsx": int((s["vsx_name"] != "").sum()),
               "simbad": int((s["simbad_name"] != "").sum())}
    print(summary)
    if draw:
        has_p = np.isfinite(s["period"])
        rows = np.flatnonzero(pick | has_p)
        light = dict(zip(rows.tolist(), curves(c["source_id"][rows]), strict=True))
        order = lambda m: [i for i in rows if m[i]]                                  # noqa: E731 (rank order)
        pages(c, order(rep), light, "shortlist_repeating", s)
        pages(c, order(pick & ~rep), light, "shortlist_one_event", s)
        pages(c, order(has_p), light, "folds", s, period=s["period"])
    return summary


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch()
    else:
        main(draw="--no-figures" not in sys.argv[1:])
