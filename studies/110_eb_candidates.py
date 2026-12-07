"""
Study 110: the eclipsing-binary candidates among DR4's quiet stars (2026-12-03; study 108's kind "dips").

Study 108 found 8 775 of the instrument fit's 309 638 quiet stars not quiet; 1 412 of them are quiet but for a few
epochs, mostly fainter than the rest: eclipses, at first sight. This study writes them as a catalogue of their own and
draws each one for a by-eye look, to share.

Per star, from its G epochs (y = ΔF/F, the clean epochs; the median and the MAD as in study 108):

    a dimmed epoch:   y_i − median y < −5 MAD,         depth_i = −(y_i − median y)   (a fraction of the flux)
    an event:      dimmed epochs closer than ``EVENT_GAP`` days in time count as one (Gaia's transits come in passes of
                   two fields of view 106 min apart, and passes a few times a day for a few days)

    the partner:   the other field of view's transit of the same pass, 106 minutes later (or earlier): an eclipse
                   lasts hours, so it is low too, at least half as deep; a dimming in one transit alone is the data
                   (a truncated window, a bad calibration), not the star (``partner_low``: the share of a star's dimming
                   epochs with a partner that is low too, among those with a partner at all)

and the catalogue keeps the number of dimmed epochs and of events, the share with a low partner, the deepest and the median depth, the times of the
events, and whether the depths of different events agree (two events within 30 % of each other: a primary eclipse seen
twice; two depths that differ: a primary and a secondary, or not an eclipse). A score orders the list for the eye:
dimmings confirmed by their partner transit first (×2, up to five of them), then the events (an eclipse seen several
times), then depths that agree.

The figures: per star one PNG, the whole light curve (an axis linear near the median and logarithmic beyond, as study
108's qo01) and the deepest event's days, dimmed epochs in red; and contact sheets of ``PER_SHEET`` stars, in the score's
order, to scan. Not in git (``data/eb_candidates/``): to share as files.

The epochs in ``observations.common_dimming.DR4_COMMON_DIMMING_WINDOWS`` are left out first: five windows of the mission (the largest BJD 2 457 150–156, where up
to 46 % of the quiet stars' epochs dim, deeper for fainter stars) when many stars dim at once, which DR4's flags do not
mark; with them in, 882 of the first list's 1 412 candidates had a dimming in the same ten days.

What it cannot say: whether a candidate is a known binary. The quiet stars were chosen with RUWE < 1.4, so astrometric
binaries with a large RUWE are already out; DR4's ``Non-single_stars`` and ``Variability`` tables (on the mirror) are
the check, a task of its own on the cluster (``catalogue-match``, to build).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``depth``           δ           a dimmed epoch's depth below the median [fraction of the flux]
``n_dip``           —           a star's dimmed epochs
``n_events``        —           its events (dimmed epochs grouped within ``EVENT_GAP``)
``score``           —           the order for the eye
==================  ==========  ===============================================================

Reads ``data/dr4_quiet_outliers.npz`` (study 108) and ``data/runs/dr4-campaign-v0/quiet/epochs.npz``; writes
``data/eb_candidates/{eb_candidates.csv, eb_candidates.npz, png/, sheets/}`` and the numbers ``eb…``.

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations.common_dimming import in_common_dimming  # noqa: E402

EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
CATALOGUE = support.DATA / "dr4_quiet_outliers.npz"
OUT = support.DATA / "eb_candidates"
EVENT_GAP = 2.0        # days: dimmed epochs closer than this are one event
PARTNER = (0.03, 0.1)  # days: the other field of view's transit of the same pass (106 min = 0.074 d)

PER_SHEET = 24
GAIA_ID_SHIFT = 2**35


def position(source_id) -> tuple[np.ndarray, np.ndarray]:
    """(ra, dec) [deg] of each source_id's level-12 HEALPix pixel centre (to ~1′: for finding charts, not astrometry)."""
    import healpy as hp
    return hp.pix2ang(2**12, np.asarray(source_id, np.int64) // GAIA_ID_SHIFT, nest=True, lonlat=True)


def measure(t, y) -> dict:
    """A star's dimmings and events (module docstring); t in TCB days since 2010, y = ΔF/F."""
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    dimming = (y - med) < -5 * mad
    depth = -(y - med)
    td = np.sort(t[dimming])
    groups =np.split(td, np.flatnonzero(np.diff(td) > EVENT_GAP) + 1) if td.size else []
    ev_depth = [float(depth[dimming & (t >= g.min()) & (t <= g.max())].max()) for g in groups]
    agree = len(ev_depth) >= 2 and (sorted(ev_depth)[-2] / max(ev_depth)) > 0.7
    n_pair = n_pair_low = 0                                   # the other field of view's transit, 106 min away
    for j in np.flatnonzero(dimming):
        p = np.flatnonzero((np.abs(t - t[j]) > PARTNER[0]) & (np.abs(t - t[j]) < PARTNER[1]))
        if p.size:
            n_pair += 1
            n_pair_low += bool(np.any((y[p] - med) < -0.5 * depth[j]))
    return {"n_dip": int(dimming.sum()), "n_events": len(groups), "depth_max": float(depth[dimming].max()) if dimming.any() else 0.0,
            "depth_median": float(np.median(depth[dimming])) if dimming.any() else 0.0, "mad": float(mad),
            "event_times": [float(g.mean()) for g in groups], "event_depths": ev_depth, "depths_agree": bool(agree),
            "n_paired": n_pair, "partner_low": n_pair_low / n_pair if n_pair else np.nan}


def build() -> tuple[dict, tuple]:
    """The candidates' catalogue, ordered by score."""
    with np.load(CATALOGUE) as c:
        cat = {k: c[k] for k in c.files}
    pick = cat["kind"] == "dips"
    sid = cat["source_id"][pick]
    with np.load(EPOCHS) as f:
        index = {int(s): i for i, s in enumerate(f["source_id"])}
        rows = np.array([index[int(s)] for s in sid])
        order = np.argsort(rows)                              # read the rows in file order
        y, m, t = (f[k][rows[order]] for k in ("y", "mask", "t"))
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    y, m, t = y[inv], m[inv].astype(bool), t[inv]
    m &= ~in_common_dimming(t)                      # the instrument's common dimming, left out
    meas = [measure(t[i][m[i]], y[i][m[i]]) for i in range(sid.size)]
    ra, dec = position(sid)
    out = {"source_id": sid, "ra": ra, "dec": dec, "G": cat["G"][pick], "bp_rp": cat["bp_rp"][pick],
           "n_epochs": cat["n"][pick], **{k: np.array([d[k] for d in meas]) for k in
                                         ("n_dip", "n_events", "depth_max", "depth_median", "mad", "depths_agree",
                                          "n_paired", "partner_low")}}
    out["event_times"] = np.array([";".join(f"{v:.2f}" for v in d["event_times"]) for d in meas])
    out["event_depths"] = np.array([";".join(f"{v:.4f}" for v in d["event_depths"]) for d in meas])
    out["score"] = (2 * np.nan_to_num(out["partner_low"]) * np.minimum(out["n_paired"], 5) + np.minimum(out["n_events"], 5)
                    + 0.5 * out["depths_agree"])
    order = np.argsort(-out["score"])
    out = {k: v[order] for k, v in out.items()}
    out["rank"] = np.arange(1, sid.size + 1)
    return out, (y[order], m[order], t[order])


def draw(ax_full, ax_zoom, t, y):
    """One candidate: the whole light curve and its deepest event's days, dimmed epochs in red."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    yy, tt = 1e3 * y, ps.bjd(t)
    med = np.median(yy)
    mad = 1.4826 * np.median(np.abs(yy - med))
    red = (yy - med) < -5 * mad
    lin = max(10 * mad, 2.0)
    for a in (ax_full, ax_zoom):
        a.plot(tt[~red], yy[~red], "o", ms=2.5, color=ps.COLOURS[0])
        a.plot(tt[red], yy[red], "o", ms=4.5, color=ps.COLOURS[3], zorder=3)
        a.axhline(med, color="0.5", lw=0.8)
        a.set_yscale("symlog", linthresh=lin, linscale=1.5)
        lo, hi = a.get_ylim()
        ticks = [v for v in (-1e3, -1e2, -1e1, 0, 1e1, 1e2) if lo <= v <= hi and (v == 0 or abs(v) >= 0.5 * lin)]
        a.set_yticks(ticks, [f"{v:+,.0f}".replace("+0", "0") for v in ticks])
        a.yaxis.set_minor_locator(plt.NullLocator())
    deepest = tt[red][np.argmin(yy[red])] if red.any() else tt[np.argmin(yy)]
    ax_zoom.set_xlim(deepest - 4, deepest + 4)
    ax_full.set_ylabel(r"$\Delta F/F$ [ppt]")
    ax_full.set_xlabel(ps.TIME_LABEL)
    ax_zoom.set_xlabel("Days around the deepest event")
    ax_zoom.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v - deepest:+.0f}"))


def figures(out: dict, curves, png: bool = True, sheets: bool = True):
    """One PNG per candidate (``png/``) and contact sheets (``sheets/``), in the score's order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_style as ps
    y, m, t = curves
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    with ps.style():
        if png:
            for i in range(out["source_id"].size):
                fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [3, 1]})
                draw(ax[0], ax[1], t[i][m[i]], y[i][m[i]])
                fig.suptitle(f"\\#{out['rank'][i]}  Gaia DR4 {out['source_id'][i]}   G {out['G'][i]:.2f}, "
                             f"BP$-$RP {out['bp_rp'][i]:.2f}   {out['n_dip'][i]} dimmed epochs in "
                             f"{out['n_events'][i]} events, deepest {100 * out['depth_max'][i]:.1f}\\,\\%, "
                             f"partner transit low in {out['n_paired'][i] and round(100 * out['partner_low'][i])}\\,\\%",
                             fontsize=11, x=0.01, ha="left")
                fig.tight_layout()
                fig.savefig(OUT / "png" / f"eb_{out['rank'][i]:04d}_{out['source_id'][i]}.png", dpi=110)
                plt.close(fig)
        if sheets:
            n = out["source_id"].size
            for s0 in range(0, n, PER_SHEET):
                idx = range(s0, min(s0 + PER_SHEET, n))
                fig, axes = plt.subplots(len(idx) // 2 + len(idx) % 2, 2, figsize=(16, 1.7 * (len(idx) // 2 + 1)),
                                         squeeze=False)
                for a, i in zip(axes.flat, idx, strict=False):
                    tt, yy = ps.bjd(t[i][m[i]]), 1e3 * y[i][m[i]]
                    med = np.median(yy)
                    mad = 1.4826 * np.median(np.abs(yy - med))
                    red = (yy - med) < -5 * mad
                    a.plot(tt[~red], yy[~red], "o", ms=2, color=ps.COLOURS[0])
                    a.plot(tt[red], yy[red], "o", ms=3.5, color=ps.COLOURS[3])
                    a.set_yscale("symlog", linthresh=max(10 * mad, 2.0))
                    a.yaxis.set_minor_locator(plt.NullLocator())
                    a.set_title(f"#{out['rank'][i]} {out['source_id'][i]}  G {out['G'][i]:.1f}  "
                                f"{out['n_events'][i]} ev, {100 * out['depth_max'][i]:.0f}%", fontsize=9, loc="left",
                                usetex=False)
                    a.tick_params(labelsize=7)
                for a in list(axes.flat)[len(idx):]:
                    a.axis("off")
                fig.tight_layout()
                fig.savefig(OUT / "sheets" / f"sheet_{s0 // PER_SHEET + 1:03d}.png", dpi=90)
                plt.close(fig)


def main(png: bool = True):
    out, curves = build()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "eb_candidates.npz", **out)
    cols = ("rank", "source_id", "ra", "dec", "G", "bp_rp", "n_epochs", "n_dip", "n_events", "n_paired",
            "partner_low", "depth_max", "depth_median", "depths_agree", "event_times", "event_depths", "score")
    with open(OUT / "eb_candidates.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(out["source_id"].size):
            fh.write(",".join(f"{out[c][i]:.5f}" if c in ("ra", "dec") else str(out[c][i]) for c in cols) + "\n")
    ev = out["n_events"]
    nums = {"ebStars": str(out["source_id"].size), "ebMultiEvent": str(int((ev >= 2).sum())),
            "ebAgree": str(int(out["depths_agree"].sum())), "ebDeepTen": str(int((out["depth_max"] > 0.1).sum())),
            "ebPartnerLow": str(int(np.sum(out["partner_low"] > 0.5))),
            "ebPartnerNone": str(int(np.sum(out["partner_low"] == 0)))}
    print(nums, "events:", dict(zip(*np.unique(np.minimum(ev, 5), return_counts=True))))
    support.replace_numbers("eb", nums)
    figures(out, curves, png=png)
    return out


if __name__ == "__main__":
    main(png="--no-png" not in sys.argv[1:])
