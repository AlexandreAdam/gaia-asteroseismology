"""
Study 114: why the refit's sky factor follows the scanning law (2026-12-03). In the instrument refit (star excess on),
a pixel's e^η falls as its stars' number of epochs rises (rank correlation −0.32 over the sky, −0.27 to −0.55 at fixed
density); in the first fit (star excess off) it did not (−0.06). Two readings:

    (a) the fit: a star's own excess is told apart from its pixel's jitter better the more epochs it has, so where
        epochs are many less of the stars' excess is left in η;
    (b) the noise: the noise per epoch depends on the scanning geometry (the spread of scan directions changes with
        ecliptic latitude), and the refit, rid of the not-quiet stars, now sees it.

The test: every quiet star cut to the same number of epochs, ``N_EPOCHS``, drawn at random over its own (stars with
fewer dropped), and the refit's fit run on that. If (a), the dependence on the pixel's original epochs goes; if (b),
it stays (each epoch's noise is unchanged by the cut). As a control, the same cut fitted with the star excess off (the
first fit's model). The rank correlation ρ(η, epochs) is taken against each pixel's median number of epochs of its
quiet stars before the cut, at fixed density (terciles of the pre-cut stars per pixel).

    star k: n_k epochs → N_EPOCHS of them, uniformly at random without replacement (n_k ≥ N_EPOCHS)

Inputs: the campaign's quiet epochs (``data/runs/dr4-campaign-v0/quiet/epochs.npz``, as the refit read them), the refit
(``data/runs/dr4-bright-grid-v0/instrument``) and the first fit, the pre-cut file for the density. Outputs:
``data/sky_factor_epochs/{cut_excess,cut_plain}.npz`` (``InstrumentFit``), numbers ``skf``.

Usage: ``python studies/114_sky_factor_epochs.py [--sample F]`` (F: a share of the stars, to time it).

Reference: the DR4 book, the instrument chapter, "Crowding, blends and the jitter"; the DR4 runbook.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

N_EPOCHS = 50
G_EDGES = (7.5, 8.5, 9.5, 10.5, 10.8, 11.6, 12.5, 13.5)      # the refit's (study 83's INSTRUMENT_G_EDGES)
EPOCHS = support.DATA / "runs" / "dr4-campaign-v0" / "quiet" / "epochs.npz"
FITS = {"first": support.DATA / "runs" / "dr4-campaign-v0" / "instrument" / "instrument.npz",
        "refit": support.DATA / "runs" / "dr4-bright-grid-v0" / "instrument" / "instrument.npz"}
PRECUT = support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz"
OUT = support.DATA / "sky_factor_epochs"
SHIFT4 = 51                                                   # source_id >> 51: the level-4 nested pixel


def cut(stars, n_keep: int, rng):
    """Each star's epochs cut to ``n_keep`` drawn at random from its own; stars with fewer dropped. Returns the cut
    stars (arrays of width ``n_keep``) and the kept stars' original epoch counts."""
    from gaia_asteroseismology.star_inference.instrument_fit import QuietStars
    n = stars.mask.sum(1)
    keep = np.flatnonzero(n >= n_keep)
    y, s, t = (np.zeros((keep.size, n_keep)) for _ in range(3))
    for r, k in enumerate(keep):
        idx = np.flatnonzero(stars.mask[k])
        pick = np.sort(rng.choice(idx, n_keep, replace=False))
        y[r], s[r], t[r] = stars.y[k, pick], stars.sigma[k, pick], stars.t[k, pick]
    out = QuietStars(stars.source_id[keep], stars.G[keep], stars.colour[keep], y, s, np.ones_like(y, bool), t)
    return out, n[keep]


def pixel_epochs(source_id, n_epochs) -> np.ndarray:
    """Each level-4 pixel's median number of epochs of its quiet stars (NaN where none)."""
    pix = np.asarray(source_id, np.int64) >> SHIFT4
    out = np.full(12 * 4**4, np.nan)
    order = np.argsort(pix)
    bounds = np.cumsum(np.bincount(pix, minlength=out.size))[:-1]
    for p, v in enumerate(np.split(np.asarray(n_epochs)[order], bounds)):
        if v.size:
            out[p] = np.median(v)
    return out


def compare(etas: dict, n_pixel, epochs, density) -> dict:
    """ρ(η, epochs) over the sky and in each density tercile, pixels with ≥ 30 quiet stars."""
    from scipy.stats import spearmanr
    ok = (n_pixel >= 30) & np.isfinite(epochs)
    q = np.quantile(density[ok], [1 / 3, 2 / 3])
    t = np.digitize(density, q)
    out = {}
    for name, eta in etas.items():
        out[name] = {"all": float(spearmanr(epochs[ok], eta[ok]).statistic),
                     "terciles": [float(spearmanr(epochs[ok & (t == k)], eta[ok & (t == k)]).statistic)
                                  for k in range(3)],
                     "eta_rms": float(np.std(eta[ok]))}
    return out


def main():
    from gaia_asteroseismology.star_inference import instrument_fit as fit
    share = float(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else 1.0
    rng = np.random.default_rng(114)
    with np.load(EPOCHS) as f:
        n_all = f["source_id"].size
        sel = np.sort(rng.choice(n_all, int(share * n_all), replace=False)) if share < 1 else slice(None)
        stars = fit.QuietStars(f["source_id"][sel], f["G"][sel], f["bp_rp"][sel], f["y"][sel], f["sigma"][sel],
                               f["mask"][sel].astype(bool), f["t"][sel])
    epochs_before = pixel_epochs(stars.source_id, stars.mask.sum(1))
    t0 = time.time()
    short, _ = cut(stars, N_EPOCHS, rng)
    print(f"{short.source_id.size} of {stars.source_id.size} stars cut to {N_EPOCHS} epochs "
          f"({time.time() - t0:.0f} s)", flush=True)
    del stars
    OUT.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for name, excess in (("cut_excess", True), ("cut_plain", False)):
        t0 = time.time()
        m = fit.fit_instrument(short, g_edges=G_EDGES, iterations=4, tau=0.5, sky=True, min_stars=20,
                               drift_bin=30.0, star_excess=excess, log=lambda s: print(s, flush=True))
        m.to_npz(OUT / f"{name}{'' if share == 1 else '_sample'}.npz")
        fitted[name] = m
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    with np.load(PRECUT) as z:
        density = np.bincount(np.asarray(z["source_id"], np.int64) >> SHIFT4, minlength=12 * 4**4).astype(float)
    etas = {"cut_excess": fitted["cut_excess"].eta, "cut_plain": fitted["cut_plain"].eta}
    n_pixel = fitted["cut_excess"].n_pixel
    for name, path in FITS.items():
        with np.load(path) as z:
            etas[name] = z["eta"]
    res = compare(etas, n_pixel, epochs_before, density)
    for name, v in res.items():
        print(f"{name:11s} rho(eta, epochs) {v['all']:+.2f}, by density tercile "
              f"{', '.join(f'{x:+.2f}' for x in v['terciles'])}; eta rms {v['eta_rms']:.2f}")
    if share == 1:
        words = {"first": "First", "refit": "Refit", "cut_excess": "CutExcess", "cut_plain": "CutPlain"}
        nums = {}
        for name, v in res.items():
            nums[f"skf{words[name]}Rho"] = f"{v['all']:.2f}"
            nums[f"skf{words[name]}RhoFixed"] = f"{min(v['terciles']):.2f} to {max(v['terciles']):.2f}"
            nums[f"skf{words[name]}EtaRms"] = f"{v['eta_rms']:.2f}"
        nums["skfEpochs"] = str(N_EPOCHS)
        nums["skfStars"] = f"{short.source_id.size:,}".replace(",", r"\,")
        support.replace_numbers("skf", nums)
    return res


if __name__ == "__main__":
    main()
