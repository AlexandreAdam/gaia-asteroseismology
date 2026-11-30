"""Each star's metallicity: a catalogue's values validated against spectroscopic surveys, the same code for DR3's sources
now and DR4's on the release day (T1.17; lab notebook A47).

**The comparison.** For stars in both a candidate catalogue (values m_c, errors σ_c) and a reference survey (m_r, σ_r),
matched by Gaia source_id, the differences Δ = m_c − m_r are summarised in bins of the reference's T_eff (where every
source is weakest at the cool end):

    offset   median(Δ),
    scatter  1.4826 · median(|Δ − offset|)                     (robust: the outliers do not set it),
    outliers the share with |Δ − offset| > 5 × scatter,
    pull     the robust spread of (Δ − offset) / √(σ_c² + σ_r²)   (1: the stated errors are honest; > 1: too small).

The pull's excess sets the candidate's error inflation and the offset its shift in the error model (A47).

**The surveys**, read with their own quality cuts (``read_apogee``, ``read_galah``): APOGEE DR17 (``allStarLite``:
[M/H] from ASPCAP, the duplicates removed by EXTRATARG's bit 4, ASPCAPFLAG's STAR_BAD (bit 23) refused, S/N ≥ 70) and
GALAH DR4 (``allstar``: [Fe/H], ``flag_sp`` and ``flag_fe_h`` zero, S/N per pixel of CCD 3 ≥ 30). A candidate is any
catalogue with source_id, values and either errors or their 16th and 84th percentiles (``candidate``: DR3's GSP-Spec and
GSP-Phot from study 60, DR4's the same way).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``m``, ``sigma``    m, σ        a catalogue's metallicity and its error [dex]
``delta``           Δ           candidate less reference [dex]
``teff``            T_eff       the reference's effective temperature [K], for the bins
``pull``            —           the robust spread of the normalised differences
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "Validating the metallicity"; the lab notebook
(notes/lab_notebook), Chapter A47, "How the source is chosen"; PLAN T1.17.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TEFF_BINS = (3300.0, 4000.0, 4500.0, 5200.0)
APOGEE_STAR_BAD = 1 << 23
APOGEE_DUPLICATE = 1 << 4


@dataclass(frozen=True)
class Catalogue:
    """Metallicities by source_id: (N,) arrays, NaN where missing."""

    source_id: np.ndarray
    m: np.ndarray
    sigma: np.ndarray
    teff: np.ndarray | None = None
    name: str = ""

    def usable(self) -> Catalogue:
        ok = np.isfinite(self.m) & np.isfinite(self.sigma) & (self.sigma > 0)
        return Catalogue(self.source_id[ok], self.m[ok], self.sigma[ok],
                         None if self.teff is None else self.teff[ok], self.name)


def candidate(source_id, m, lower=None, upper=None, sigma=None, name: str = "") -> Catalogue:
    """A candidate from its values and either errors or 16th–84th percentiles (σ = half their distance)."""
    m = np.asarray(m, float)
    if sigma is None:
        if lower is None or upper is None:
            raise ValueError("a candidate needs sigma or both percentiles")
        sigma = (np.asarray(upper, float) - np.asarray(lower, float)) / 2
    return Catalogue(np.asarray(source_id, np.int64), m, np.asarray(sigma, float), None, name)


def read_apogee(path, snr_min: float = 70.0) -> Catalogue:
    """APOGEE DR17's ``allStarLite`` with its quality cuts (module docstring)."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as f:
        d = f[1].data
        sid = np.asarray(d["GAIAEDR3_SOURCE_ID"], np.int64)
        ok = ((sid > 0) & ((np.asarray(d["EXTRATARG"]) & APOGEE_DUPLICATE) == 0)
              & ((np.asarray(d["ASPCAPFLAG"]).astype(np.int64) & APOGEE_STAR_BAD) == 0)
              & (np.asarray(d["SNR"], float) >= snr_min))
        return Catalogue(sid[ok], np.asarray(d["M_H"], float)[ok], np.asarray(d["M_H_ERR"], float)[ok],
                         np.asarray(d["TEFF"], float)[ok], "APOGEE DR17").usable()


def read_galah(path, snr_min: float = 30.0) -> Catalogue:
    """GALAH DR4's ``allstar`` with its quality cuts (module docstring)."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as f:
        d = f[1].data
        sid = np.asarray(d["gaiadr3_source_id"], np.int64)
        ok = ((sid > 0) & (np.asarray(d["flag_sp"]) == 0) & (np.asarray(d["flag_fe_h"]) == 0)
              & (np.asarray(d["snr_px_ccd3"], float) >= snr_min))
        return Catalogue(sid[ok], np.asarray(d["fe_h"], float)[ok], np.asarray(d["e_fe_h"], float)[ok],
                         np.asarray(d["teff"], float)[ok], "GALAH DR4").usable()


def match(cand: Catalogue, ref: Catalogue, keep=None):
    """The stars in both (and in ``keep``, a list of source_ids, if given): (m_c, σ_c, m_r, σ_r, T_eff,r)."""
    cand, ref = cand.usable(), ref.usable()
    if keep is not None:
        keep = np.asarray(keep, np.int64)
        cand = Catalogue(*(v[np.isin(cand.source_id, keep)] if v is not None else None
                           for v in (cand.source_id, cand.m, cand.sigma, cand.teff)), cand.name)
    _, ic, ir = np.intersect1d(cand.source_id, ref.source_id, return_indices=True)
    return cand.m[ic], cand.sigma[ic], ref.m[ir], ref.sigma[ir], ref.teff[ir]


def summarise(delta, sigma) -> dict:
    """Offset, robust scatter, outlier share and pull of differences ``delta`` with combined errors ``sigma``."""
    delta, sigma = np.asarray(delta, float), np.asarray(sigma, float)
    if delta.size < 5:
        return {"n": int(delta.size), "offset": np.nan, "scatter": np.nan, "outliers": np.nan, "pull": np.nan}
    offset = float(np.median(delta))
    scatter = float(1.4826 * np.median(np.abs(delta - offset)))
    z = (delta - offset) / sigma
    return {"n": int(delta.size), "offset": offset, "scatter": scatter,
            "outliers": float(np.mean(np.abs(delta - offset) > 5 * scatter)) if scatter > 0 else 0.0,
            "pull": float(1.4826 * np.median(np.abs(z - np.median(z))))}


def compare(cand: Catalogue, ref: Catalogue, keep=None, bins=TEFF_BINS) -> dict:
    """The comparison per bin of the reference's T_eff, and over all (module docstring)."""
    mc, sc, mr, sr, teff = match(cand, ref, keep)
    delta, sigma = mc - mr, np.sqrt(sc**2 + sr**2)
    out = {"all": summarise(delta, sigma)}
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        s = (teff >= lo) & (teff < hi)
        out[f"{lo:.0f}-{hi:.0f}"] = summarise(delta[s], sigma[s])
    return out
