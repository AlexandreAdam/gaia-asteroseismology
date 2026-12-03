"""
Study 108: the "quiet" stars that are not quiet (DR4's instrument fit, 2026-12-03; the DR4 runbook's instrument
findings). The instrument fit (``dr4-campaign-v0/instrument``) ran without its star-excess model, and 176 of its 3 072
sky pixels came out with a jitter factor above 2: each driven by one star whose scatter is hundreds of times its
reported error. This study finds those stars among the 309 638 quiet stars and writes them as a catalogue, to be kept
out of the instrument fit and studied on their own (eclipsing binaries, large-amplitude variables the flags missed).

Per star, from its epochs in G (y_i = ΔF/F, centred on 0, reported error σ_i, the clean epochs only):

    MAD   = 1.4826 median |y_i − median y|      (the robust scatter: sustained variability raises it)
    s_sd  = std(y_i)                            (raised by a few large excursions too)
    q     = MAD / median σ_i,   r = s_sd / median σ_i
    f_out = share of epochs with |y_i − median y| > 5 MAD,   f_dip = share of those fainter than the median

A star enters the catalogue if r > ``R_MIN`` (its scatter far above the noise: ~1 % of the quiet stars), or it holds
most of a hot pixel's excess (``e^η > 2`` and the largest s_sd² − σ² of its pixel). Its kind, a first guess for the
separate study: ``two-state`` when 20–80 % of its epochs sit above 1.5× its median flux, spread over the five years
(not one episode, so not microlensing: a neighbour in the window on some scan directions, or a resolved pair),
``glitch`` when at most ``GLITCH_EPOCHS`` epochs are off and the rest is quiet-like (a bad epoch the
cleaning kept: a flux many times the star's, a transit of a neighbour), ``dips`` when the excursions are mostly fainter and the robust scatter is quiet-like (q < ``Q_QUIET``,
f_dip > 0.75: eclipses), ``variable`` when the robust scatter itself is high (q ≥ ``Q_QUIET``: pulsators, rotators),
``excursions`` otherwise. DR4's own variability classification is not read here (the mirror's variability tables are
to be checked); ``phot_variable_flag`` was already used to choose the quiet stars.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``mad``             MAD         robust scatter of a star's G epochs [relative flux]
``sd``              s_sd        standard deviation of a star's G epochs [relative flux]
``sigma``           σ̃           median reported error [relative flux]
``q``, ``r``        q, r        MAD / σ̃ and s_sd / σ̃
``f_out``           f_out       share of epochs beyond 5 MAD
``f_dip``           f_dip       share of those fainter than the median
``f_high``          f_high      share of epochs above 1.5× the median flux
``episode``         —           its bright epochs (≥ 2) all within ``EPISODE_DAYS``: one brightening
``eta``             η           the star's sky pixel's jitter factor (log), from the fit
==================  ==========  ===============================================================

Reads ``data/runs/dr4-campaign-v0/quiet/epochs.npz`` (2.8 GB, fetched) and ``…/instrument/instrument.npz``; writes
``data/dr4_quiet_outliers.npz`` and ``.csv`` and the numbers ``qo…``.

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "The instrument fitted on quiet stars"; the DR4 runbook,
the instrument fit's findings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

RUN = support.DATA / "runs" / "dr4-campaign-v0"
R_MIN = 20.0          # s_sd / σ̃ above which a star is not quiet (the hot pixels' stars: a median 212)
Q_QUIET = 3.0         # MAD / σ̃ below which the star's bulk is quiet-like (the quiet stars' median: 1.9)
EPISODE_DAYS = 150.0  # a star's bright epochs (> 1.5× its flux) all within this: one episode, a candidate event
GLITCH_EPOCHS = 2     # at most this many epochs beyond 5 MAD, the rest quiet: bad epochs, not the star
LEVEL = 4             # the instrument fit's sky pixels (HEALPix, nested)


def per_star(path=RUN / "quiet" / "epochs.npz") -> dict:
    """Each quiet star's scatter statistics (module docstring)."""
    with np.load(path) as f:
        sid, G, c = f["source_id"], f["G"], f["bp_rp"]
        y, m, s = f["y"], f["mask"].astype(bool), f["sigma"]
    m &= np.isfinite(y) & np.isfinite(s)
    yz = np.where(m, y, np.nan)
    med = np.nanmedian(yz, 1)
    dev = yz - med[:, None]
    mad = 1.4826 * np.nanmedian(np.abs(dev), 1)
    sd = np.nanstd(yz, 1)
    sigma = np.nanmedian(np.where(m, s, np.nan), 1)
    big = np.abs(dev) > 5 * mad[:, None]
    n = m.sum(1)
    high = (dev > 0.5).sum(1)                            # epochs at more than 1.5× the star's median flux (y = ΔF/F)
    n_big = big.sum(1)
    episode = np.zeros(y.shape[0], bool)                     # all epochs above 1.5× within 150 days, ≥ 2 of them:
    with np.load(path) as f:                                 # one brightening (a microlensing event, an outburst)
        times = f["t"]
    for i in np.flatnonzero(high >= 2):
        th = times[i][(dev[i] > 0.5) & m[i]]
        episode[i] = th.max() - th.min() < EPISODE_DAYS
    with np.errstate(invalid="ignore", divide="ignore"):
        f_dip = np.where(n_big > 0, (big & (dev < 0)).sum(1) / n_big, np.nan)
        return {"source_id": np.asarray(sid, np.int64), "G": G, "bp_rp": c, "n": n, "mad": mad, "sd": sd,
                "sigma": sigma, "q": mad / sigma, "r": sd / sigma, "f_out": n_big / n, "f_dip": f_dip,
                "max_dev": np.nanmax(np.abs(dev), 1), "f_high": high / n, "episode": episode}


def catalogue(st: dict, instrument=RUN / "instrument" / "instrument.npz") -> dict:
    """The stars that are not quiet, with their pixel's η and a first guess at their kind (module docstring)."""
    with np.load(instrument) as f:
        eta = f["eta"]
    pix = (st["source_id"] // 2**35) >> (2 * (12 - LEVEL))
    st = {**st, "pixel": pix, "eta": eta[pix]}
    excess = np.clip(st["sd"] ** 2 - st["sigma"] ** 2, 0, None)
    top = np.zeros(pix.size, bool)                       # each hot pixel's largest excess
    for p in np.flatnonzero(np.exp(eta) > 2):
        k = np.flatnonzero(pix == p)
        if k.size:
            top[k[np.argmax(excess[k])]] = True
    pick = (st["r"] > R_MIN) | top
    n_big = np.rint(st["f_out"] * st["n"]).astype(int)
    kind = np.where((st["f_high"] >= 0.2) & (st["f_high"] <= 0.8), "two-state",
                    np.where((n_big <= GLITCH_EPOCHS) & (st["q"] < Q_QUIET), "glitch",
                    np.where(st["q"] >= Q_QUIET, "variable",
                             np.where(np.nan_to_num(st["f_dip"]) > 0.75, "dips", "excursions"))))
    out = {k: np.asarray(v)[pick] for k, v in st.items()}
    out["kind"] = kind[pick]
    out["hot_pixel_top"] = top[pick]
    return out


def noise_numbers(st: dict) -> dict:
    """The quiet stars' noise against the reported errors and the simulator's, and the G ≈ 11 feature (the DR4 book's
    instrument chapter; the runbook's findings): numbers ``qo…``."""
    from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
    from gaia_asteroseismology.simulation.star_data import relative_error
    G, c, ok = st["G"], st["bp_rp"], st["n"] >= 30

    def band(lo, hi, extra=True):
        return ok & (G >= lo) & (G < hi) & extra
    nums = {}
    for g, word in ((10, "Ten"), (11, "Eleven"), (12, "Twelve"), (13, "Thirteen")):
        k = band(g - 0.25, g + 0.25)
        nums[f"qoScatter{word}"] = f"{1e3 * np.median(st['mad'][k]):.2f}"
        nums[f"qoReported{word}"] = f"{1e3 * np.median(st['sigma'][k]):.2f}"
    sim = float(relative_error(per_transit_error(11.0)))
    nums["qoSimulatorEleven"] = f"{1e3 * sim:.2f}"
    nums["qoSimulatorJitterEleven"] = f"{1e3 * np.hypot(sim, 1.2e-3):.2f}"
    outside = band(7.5, 10.7) | band(11.8, 13.5)
    nums["qoOutlierOutside"] = f"{100 * np.mean(st['f_out'][outside]):.1f}"
    nums["qoOutlierFeature"] = f"{100 * np.mean(st['f_out'][band(11.0, 11.5)]):.1f}"
    nums["qoOutlierFeatureRed"] = f"{100 * np.mean(st['f_out'][band(11.0, 11.5, c >= 1.3)]):.1f}"
    red = band(7.5, 10.5, c >= 1.3)
    nums["qoRedBrightStars"] = str(int(red.sum()))
    nums["qoRedBrightOutlier"] = f"{100 * np.mean(st['f_out'][red]):.1f}"
    with np.errstate(invalid="ignore", divide="ignore"):
        tail = st["sd"] / st["mad"]
    nums["qoTailOutside"] = f"{np.median(tail[outside]):.1f}"
    nums["qoTailFeature"] = f"{np.median(tail[band(11.0, 11.5)]):.1f}"
    return nums


def main():
    st = per_star()
    cat = catalogue(st)
    order = np.argsort(-cat["r"])
    cat = {k: v[order] for k, v in cat.items()}
    support.DATA.mkdir(parents=True, exist_ok=True)
    np.savez(support.DATA / "dr4_quiet_outliers.npz", **cat)
    cols = ("source_id", "G", "bp_rp", "n", "q", "r", "f_out", "f_dip", "f_high", "max_dev", "eta", "hot_pixel_top",
            "episode", "kind")
    with open(support.DATA / "dr4_quiet_outliers.csv", "w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(cat["source_id"].size):
            fh.write(",".join(str(cat[c][i]) for c in cols) + "\n")
    kinds, counts = np.unique(cat["kind"], return_counts=True)
    n = cat["source_id"].size
    print(f"{n} of {st['source_id'].size} quiet stars are not quiet:", dict(zip(kinds.tolist(), counts.tolist())))
    print(f"hot pixels' top stars: {int(cat['hot_pixel_top'].sum())}, of which r > {R_MIN:g}: "
          f"{int((cat['hot_pixel_top'] & (cat['r'] > R_MIN)).sum())}")
    nums = {"qoStars": f"{n:,}".replace(",", r"\,"), "qoShare": f"{100 * n / st['source_id'].size:.2f}",
            "qoHotTop": str(int(cat["hot_pixel_top"].sum())), "qoRmin": f"{R_MIN:g}",
            "qoEpisodes": str(int(cat["episode"].sum())), "qoAboveTwice": str(int((cat["max_dev"] > 1).sum())),
            **{f"qo{k.replace('-', ' ').title().replace(' ', '')}": str(int(c)) for k, c in zip(kinds, counts, strict=True)}}
    nums.update(noise_numbers(st))
    for k in sorted(nums):
        print(k, nums[k])
    support.replace_numbers("qo", nums)
    return cat


if __name__ == "__main__":
    main()
