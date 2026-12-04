"""
Study 121: the RVS and XP spectra's labels as measurements: what error their T_eff and [M/H] deserve (PLAN T1.23;
``stars.spectral_labels``; thermometer v4).

The labels (Andy Casey's χ² fits of model spectra, ``dr4-rvsxp-labels-v0``) become T1's temperature and metallicity.
Their reported errors must be tested before the thermometer carries them into every star's (ℓ, τ, φ). Against APOGEE
DR17 (its quality cuts: STAR_BAD clear, S/N > 70), in T1's band by thermometer v3, on the labels without spikes or
contamination:

* the robust scatter of T_eff (RVS/XP − APOGEE) in bins of APOGEE's T_eff, beside the median reported error and
  APOGEE's own, and the error the labels imply, (MAD² − σ_APOGEE²)^½;
* the same scatter in bins of the **reported** error, with the robust pull: if the reported errors were right the
  scatter would follow them and the pull be 1 in every bin;
* [M/H]'s robust pull;
* the flags (spikes, contamination, two modes): the offset and scatter of the stars they mark.

Found (2026-12-03): the T_eff scatter is 24–34 K in every temperature bin and does not follow the reported error
(pulls from ~2.9 at 12 K reported to ~0.7 at 46 K): one error for every star, 30 K (``spectral_labels.TEFF_SD``);
[M/H]'s pull 1.2 (``MH_INFLATION``); spiked stars read ~100 K low (cut); "two modes" marks 91 % of the band and
behaves as the rest (kept). Reads local copies only (``data/``); writes the numbers ``rxe``.

Usage: ``python studies/121_rvsxp_error_model.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

LABELS = support.DATA / "runs" / "dr4-rvsxp-labels-v0" / "cut" / "labels.npz"
PRECUT = support.DATA / "runs" / "dr4-mirror-slim-v0" / "slim" / "precut.npz"
THERMO = support.DATA / "runs" / "dr4-thermometer-v3" / "slim" / "thermometer.npz"
APOGEE = support.DATA / "reference_surveys" / "allStarLite-dr17-synspec_rev1.fits"
T_BINS = ((3300, 3600), (3600, 3800), (3800, 4000), (4000, 4300), (4300, 4700), (4700, 5300))
ERR_BINS = ((0, 15), (15, 25), (25, 40), (40, 200))
WORDS = ("One", "Two", "Three", "Four", "Five", "Six")


def _by_id(a, b):
    o = np.argsort(b)
    p = np.clip(np.searchsorted(b[o], a), 0, b.size - 1)
    return np.where(b[o][p] == a, o[p], -1)


def mad(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def matched():
    """The labels, APOGEE's values and T1's band, star by star."""
    from astropy.io import fits
    with np.load(LABELS) as z:
        lab = {k: z[k] for k in z.files}
    with np.load(PRECUT) as z:
        pre = {k: z[k] for k in ("source_id", "dr3_source_id")}
    with np.load(THERMO) as z:
        th = {k: z[k] for k in ("source_id", "ell", "teff")}
    sid = lab["source_id"]
    r = _by_id(sid, pre["source_id"])
    dr3 = np.where(r >= 0, pre["dr3_source_id"][np.maximum(r, 0)], -1)
    rt = _by_id(sid, th["source_id"])
    ell = np.where(rt >= 0, th["ell"][np.maximum(rt, 0)], np.nan)
    band = ps.t1_inside(np.where(rt >= 0, th["teff"][np.maximum(rt, 0)], np.nan), ell)
    with fits.open(APOGEE, memmap=True) as f:
        d = f[1].data
        a = {k: np.asarray(d[k]) for k in ("GAIAEDR3_SOURCE_ID", "TEFF", "TEFF_ERR", "M_H", "M_H_ERR", "ASPCAPFLAG",
                                           "SNR")}
    good = (((a["ASPCAPFLAG"].astype(np.int64) & (1 << 23)) == 0) & (a["SNR"] > 70) & np.isfinite(a["TEFF"])
            & (a["TEFF"] > 0))
    ra = _by_id(dr3, np.where(good, a["GAIAEDR3_SOURCE_ID"].astype(np.int64), -7))
    pick = {k: np.where(ra >= 0, a[k][np.maximum(ra, 0)].astype(float), np.nan)
            for k in ("TEFF", "TEFF_ERR", "M_H", "M_H_ERR")}
    return lab, pick, band & (ra >= 0)


def main(write: bool = True) -> dict:
    lab, apo, m = matched()
    t, te = lab["rvsxp_teff"].astype(float), lab["rvsxp_teff_err"].astype(float)
    spikes = lab["rvsxp_has_spikes"].astype(bool)
    clean = m & ~lab["rvsxp_is_contaminated"].astype(bool) & ~spikes & np.isfinite(t) & np.isfinite(te)
    d = t - apo["TEFF"]
    nums = {"rxeN": f"{int(clean.sum()):,}".replace(",", r"\,"), "rxeOffset": f"{np.median(d[clean]):+.0f}",
            "rxeScatter": f"{mad(d[clean]):.0f}"}
    print(f"{clean.sum()} clean labels with APOGEE in T1's band: offset {nums['rxeOffset']} K, scatter "
          f"{nums['rxeScatter']} K")
    print("APOGEE T_eff bin   n     MAD  reported  APOGEE  implied  implied/reported")
    for w, (lo, hi) in zip(WORDS, T_BINS, strict=True):
        s = clean & (apo["TEFF"] >= lo) & (apo["TEFF"] < hi)
        md, er, ea = mad(d[s]), float(np.median(te[s])), float(np.median(apo["TEFF_ERR"][s]))
        implied = float(np.sqrt(max(md**2 - ea**2, 0.0)))
        nums.update({f"rxeBin{w}Mad": f"{md:.0f}", f"rxeBin{w}Rep": f"{er:.0f}", f"rxeBin{w}Implied": f"{implied:.0f}"})
        print(f"  {lo}-{hi} K  {s.sum():6d}  {md:5.1f}  {er:6.1f}  {ea:6.1f}  {implied:6.1f}  {implied / er:5.2f}")
    pull = (d - np.median(d[clean])) / np.sqrt(te**2 + apo["TEFF_ERR"] ** 2)
    print("reported error bin   n     MAD   pull")
    for w, (lo, hi) in zip(WORDS[:len(ERR_BINS)], ERR_BINS, strict=True):
        s = clean & (te >= lo) & (te < hi)
        nums.update({f"rxeErr{w}Mad": f"{mad(d[s]):.0f}", f"rxeErr{w}Pull": f"{mad(pull[s]):.2f}"})
        print(f"  {lo}-{hi} K  {s.sum():6d}  {mad(d[s]):5.1f}  {mad(pull[s]):5.2f}")
    dm = lab["rvsxp_m_h"].astype(float) - apo["M_H"]
    sm = clean & np.isfinite(dm) & np.isfinite(lab["rvsxp_m_h_err"])
    pm = (dm - np.median(dm[sm])) / np.sqrt(lab["rvsxp_m_h_err"].astype(float) ** 2 + apo["M_H_ERR"] ** 2)
    nums.update({"rxeMhScatter": f"{mad(dm[sm]):.3f}", "rxeMhPull": f"{mad(pm[sm]):.2f}",
                 "rxeSpikeShare": f"{100 * spikes[m].mean():.2f}",
                 "rxeSpikeOffset": f"{np.median(d[m & spikes]):+.0f}" if (m & spikes).sum() else "--",
                 "rxeTwoModeShare": f"{100 * (lab['rvsxp_n_modes'][m] > 1).mean():.0f}"})
    print(f"[M/H]: scatter {nums['rxeMhScatter']} dex, pull {nums['rxeMhPull']}; spikes {nums['rxeSpikeShare']} % "
          f"({nums['rxeSpikeOffset']} K); two modes {nums['rxeTwoModeShare']} %")
    if write:
        support.replace_numbers("rxe", nums)
    return nums


if __name__ == "__main__":
    main()
