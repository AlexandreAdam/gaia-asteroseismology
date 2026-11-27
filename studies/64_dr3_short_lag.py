"""
Study 64: the jitter at T1's giants from the giants themselves, on DR3's epochs, before the archive closes
(2026-11-25 12:00 CET; T1.16 (o); lab notebook A46, "The giants as their own calibrators").

The quiet stars calibrate the jitter where they are: blue to solar colours at every G. T1's giants are BP − RP 1.3–3
and many are bright, where quiet stars are few (M dwarfs, nearby and active) or none (study 63: past the quiet stars'
colours the jitter is extrapolated, 8–30 % low). Across the 106.5 minutes between Gaia's two fields of view a T1
giant's signal (days and longer) barely changes, so half the variance of the differences of such pairs is the white
noise σ² + j² at the giant's own G, colour and place (``instrument_fit.short_lag_pairs``, ``short_lag_jitter``: the
fields' offset per star, the outlier mixture of the likelihood with its Cauchy component). The next rotation's pairs,
4.2 h apart, measure what a changing signal adds (``zero_lag``); a large outlier share flags pairs that are not white.
Checked on simulated giants of the training stream (``tests/test_short_lag.py``): a planted jitter recovered to a few
percent through the calibrated preset's offsets, outliers and blends.

DR3 published epochs only for its variable candidates, but most luminous red giants are among them (study 41's sample:
120 593 giants with epochs, 90 % classified LPV). This study takes a small stratified subset of that sample, so that the
fetch fits before the archive closes:

  select   (laptop, from study 41's sample.npz) G 8–13 in five 1-mag bins × BP − RP 1.3–3.5 in four bins, ``PER_CELL``
           stars a cell by DR3's random_index, the large-amplitude variables left out (DR3's LPV amplitude above
           ``AMPLITUDE_MAX`` mag: their signal changes over hours) -> data/dr3_short_lag/selection.npz;
  fetch    their epoch photometry by DataLink (10 sources a call: the server's ~13 s a source on 2026-11-24 ran 50
           past any timeout; 50 a file, resumable; study 41's fetch)
           -> data/dr3_short_lag/epochs/ (a few MB in all);
  numbers  (laptop) per cell: j at 106.5 min and at 4.2 h, j extrapolated to zero lag, the outlier share, the reported
           error; against G and colour -> figure bd01, numbers ``slg…``.

What it decides: whether the giants' short-lag pairs give a usable jitter on real data (its precision per cell, the
lag dependence small, the outlier share low), and how the jitter runs with G and colour at the giants, where the quiet
stars cannot reach: the shape the DR4 fit's colour trend must allow (T1.16 (m), (o)).

Usage (Alexandre or the laptop: the archive, anonymously; DR3's archive closes 2026-11-25 12:00 CET):

    python studies/64_dr3_short_lag.py --select       # needs data/dr3_rehearsal/sample.npz (study 41's, on the laptop)
    python studies/64_dr3_short_lag.py --fetch        # resumable: rerun until done
    python studies/64_dr3_short_lag.py --numbers      # the analysis, the figure and the numbers
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.observations import gaia_archive as archive  # noqa: E402

OUT = support.ROOT / "data" / "dr3_short_lag"
SAMPLE = support.ROOT / "data" / "dr3_rehearsal" / "sample.npz"
G_EDGES = (8.0, 9.0, 10.0, 11.0, 12.0, 13.0)
COLOUR_EDGES = (1.3, 1.8, 2.3, 2.8, 3.5)
PER_CELL = 100
AMPLITUDE_MAX = 0.2
PER_FILE = 50             # sources a file: progress saved every few calls (the server is slow and failing)
PER_CALL = 10            # sources a DataLink call: 2026-11-24 the server took ~13 s a source, so 50 ran past any timeout
CALL_TIMEOUT = 600.0


def select(sample: dict, per_cell: int = PER_CELL) -> np.ndarray:
    """The subset of study 41's sample (module docstring): source_ids, stratified in G and colour."""
    G, c = np.asarray(sample["phot_g_mean_mag"], float), np.asarray(sample["bp_rp"], float)
    amp = np.asarray(sample["lpv_amplitude"], float)
    ok = np.isfinite(G) & np.isfinite(c) & ~(amp > AMPLITUDE_MAX)
    order = np.argsort(np.asarray(sample["random_index"]))
    ids = []
    for g0, g1 in zip(G_EDGES[:-1], G_EDGES[1:], strict=True):
        for c0, c1 in zip(COLOUR_EDGES[:-1], COLOUR_EDGES[1:], strict=True):
            cell = ok & (G >= g0) & (G < g1) & (c >= c0) & (c < c1)
            ids.append(np.asarray(sample["source_id"])[order][cell[order]][:per_cell])
    return np.concatenate(ids)


def stars_from_epochs(files) -> dict:
    """Each star's G rows (time, relative flux, its error, field of view) from the fetched files, by source_id."""
    from gaia_asteroseismology.observations.gaia_epochs import epoch_rows
    out = {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            rows = epoch_rows({k: z[k] for k in z.files}, release="DR3")
        g = (rows["band"] == 0) & ((rows["flag"] & 1) == 0)
        for sid in np.unique(rows["source_id"][g]):
            m = g & (rows["source_id"] == sid)
            flux = rows["value"][m]
            ref = np.median(flux)
            out[int(sid)] = (rows["time"][m], flux / ref - 1.0, rows["error"][m] / ref, rows["fov"][m])
    return out


def analyse(stars: dict, sample: dict) -> list[dict]:
    """Per (G, colour) cell: the jitter at the two lags and at zero lag, the outlier share, the reported error."""
    from gaia_asteroseismology.star_inference.instrument_fit import (
        LAGS,
        short_lag_jitter,
        short_lag_pairs,
        zero_lag,
    )
    index = {int(s): i for i, s in enumerate(sample["source_id"])}
    G = np.asarray(sample["phot_g_mean_mag"], float)
    c = np.asarray(sample["bp_rp"], float)
    rows = []
    for g0, g1 in zip(G_EDGES[:-1], G_EDGES[1:], strict=True):
        for c0, c1 in zip(COLOUR_EDGES[:-1], COLOUR_EDGES[1:], strict=True):
            ids = [s for s in stars if g0 <= G[index[s]] < g1 and c0 <= c[index[s]] < c1]
            if not ids:
                continue
            res = [short_lag_jitter([short_lag_pairs(*stars[s], lag) for s in ids]) for lag in LAGS]
            sigma = float(np.median(np.concatenate([stars[s][2] for s in ids])))
            rows.append({"g": (g0, g1), "colour": (c0, c1), "stars": len(ids), "sigma": sigma,
                         "short": res[0], "long": res[1], "zero": zero_lag(*res)})
    return rows


def figures(rows, write_numbers: bool = False):
    import json

    import matplotlib.pyplot as plt
    from misspecification_figures import style
    colours = ("tab:blue", "tab:green", "tab:orange", "tab:red")
    with style():
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
        for k, (c0, c1) in enumerate(zip(COLOUR_EDGES[:-1], COLOUR_EDGES[1:], strict=True)):
            sel = [r for r in rows if r["colour"] == (c0, c1) and r["stars"] >= 10]
            g = [np.mean(r["g"]) for r in sel]
            for ax, key in ((axes[0], "short"), (axes[1], "zero")):
                j = [1e3 * r[key]["j"] for r in sel]
                if key == "short":
                    err = [[1e3 * (r["short"]["j"] - r["short"]["lo"]) for r in sel],
                           [1e3 * (r["short"]["hi"] - r["short"]["j"]) for r in sel]]
                    ax.errorbar(g, j, err, fmt="o-", ms=6, color=colours[k], label=f"BP$-$RP {c0}--{c1}")
                else:
                    ax.plot(g, j, "o-", ms=6, color=colours[k])
            axes[0].plot(g, [1e3 * r["sigma"] for r in sel], ":", color=colours[k])
        axes[0].set(xlabel="$G$", ylabel=r"jitter $j$ [$10^{-3}$]", title="pairs 106 min apart")
        axes[1].set(xlabel="$G$", title="extrapolated to zero lag")
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bd01_short_lag_jitter.pdf", bbox_inches="tight")
        plt.close(fig)
    good = [r for r in rows if r["stars"] >= 10]
    numbers = {"slgStars": str(sum(r["stars"] for r in rows)), "slgCells": str(len(good)),
               "slgJitterMedian": f"{1e3 * np.median([r['short']['j'] for r in good]):.2f}",
               "slgZeroMedian": f"{1e3 * np.median([r['zero']['j'] for r in good]):.2f}",
               "slgSigmaMedian": f"{1e3 * np.median([r['sigma'] for r in good]):.2f}",
               "slgEpsMedian": f"{100 * np.median([r['short']['eps'] for r in good]):.1f}",
               "slgEpsMax": f"{100 * np.max([r['short']['eps'] for r in good]):.0f}",
               "slgRelErr": f"{100 * np.median([(r['short']['hi'] - r['short']['lo']) / 2 / r['short']['j'] for r in good]):.0f}"}
    if write_numbers:
        support.replace_numbers("slg", numbers)
    print(json.dumps(numbers, indent=1))
    return numbers


def main():
    args = set(sys.argv[1:])
    if "--select" in args:
        with np.load(SAMPLE, allow_pickle=False) as z:
            ids = select({k: z[k] for k in z.files})
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / "selection.npz", source_id=ids)
        print(f"{ids.size} giants selected -> {OUT / 'selection.npz'}")
    if "--fetch" in args:
        with np.load(OUT / "selection.npz") as z:
            ids = z["source_id"]
        archive.CALL_TIMEOUT = CALL_TIMEOUT
        archive.fetch_epochs(ids, OUT / "epochs", per_file=PER_FILE, per_call=PER_CALL)
    if "--numbers" in args:
        with np.load(SAMPLE, allow_pickle=False) as z:
            sample = {k: z[k] for k in ("source_id", "phot_g_mean_mag", "bp_rp")}
        stars = stars_from_epochs(sorted((OUT / "epochs").glob("batch_*.npz")))
        rows = analyse(stars, sample)
        figures(rows, write_numbers=True)
    if not args:
        print(__doc__)


if __name__ == "__main__":
    main()
