"""Infrared photometry for Gaia stars: AllWISE (with its 2MASS associations) cut to bright stars, and the cross-match
(T1.7; lab notebook A34).

**The catalogue.** The AllWISE source catalogue (Cutri et al. 2013; DOI 10.26131/IRSA1) carries, besides W1–W4, the J, H and K_s of the
2MASS source associated with each WISE source (Skrutskie et al. 2006). IRSA serves it as Parquet partitioned by
HEALPix pixel (nested, order 5: ``healpix_k5``, 12 288 pixels), also on a public AWS S3 bucket. We read ``COLUMNS``
only (Parquet stores each column apart, so only their bytes travel: nothing of the full catalogue is stored), and only sources bright enough to be T1's giants (``bright``: W1 or K_s brighter than ``MAG_MAX``; T1's giants have
G ≤ 13 and are red, so K_s ≲ 11), read block by block of contiguous order-5 pixels (``block_pixels``).

**The cross-match.** Gaia's positions (epoch J2016.0) are carried back to AllWISE's mean epoch (``EPOCH_ALLWISE``,
≈ 2010.56) with the proper motions,

    α(t) = α₀ + μ_α* (t − t₀) / cos δ₀,     δ(t) = δ₀ + μ_δ (t − t₀),

(μ in mas/yr; a star without one is kept at its position, the offset at most ~0.1″ for our distant giants), and each
star takes the nearest AllWISE source within ``RADIUS`` (1.5″), by a k-d tree on unit vectors. The separation and the
number of sources within the radius are kept: two or more flag a crowded match.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``MAG_MAX``         —           the faintest W1 or K_s kept [mag]
``RADIUS``          r           the match radius [arcsec]
``EPOCH_GAIA``      t₀          Gaia DR3's reference epoch, 2016.0 (a table's ``ref_epoch`` wins)
``EPOCH_ALLWISE``   t           AllWISE's mean epoch
``n_blocks``        —           blocks of contiguous order-5 HEALPix pixels (the download's tasks)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "Luminosities and temperatures: the design".
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

N_PIXELS_K5 = 12 * 4**5
MAG_MAX = 12.0
RADIUS = 1.5
EPOCH_GAIA, EPOCH_ALLWISE = 2016.0, 2010.5589
MAS = 1.0 / 3.6e6                      # degrees
COLUMNS = ("ra", "dec", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "w1sat", "w2sat", "cc_flags", "ext_flg",
           "ph_qual", "j_m_2mass", "j_msig_2mass", "h_m_2mass", "h_msig_2mass", "k_m_2mass", "k_msig_2mass",
           "healpix_k5")             # 17 of AllWISE's 298 columns (and the partition): what T1.7 needs, nothing more


def block_pixels(index: int, n_blocks: int) -> tuple[int, int]:
    """The order-5 pixels [lo, hi) of block ``index`` of ``n_blocks`` (contiguous in nested order: a compact patch)."""
    edges = np.linspace(0, N_PIXELS_K5, n_blocks + 1).astype(int)
    return int(edges[index]), int(edges[index + 1])


def bright(columns: Mapping, mag_max: float = MAG_MAX) -> np.ndarray:
    """Rows with W1 or K_s brighter than ``mag_max`` (a missing magnitude is not bright)."""
    w1 = np.asarray(columns["w1mpro"], float)
    k = np.asarray(columns["k_m_2mass"], float)
    return (np.nan_to_num(w1, nan=99.0) < mag_max) | (np.nan_to_num(k, nan=99.0) < mag_max)


def propagate(ra, dec, pmra, pmdec, years: float):
    """Positions [deg] moved by the proper motions [mas/yr] over ``years`` (module docstring); NaN motions → none."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    dec_t = dec + pmdec * years * MAS
    ra_t = (ra + pmra * years * MAS / np.cos(np.radians(dec))) % 360.0
    return ra_t, dec_t


def _unit(ra, dec) -> np.ndarray:
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def crossmatch(gaia: Mapping, catalogue: Mapping, radius: float = RADIUS, epoch: float = EPOCH_ALLWISE) -> dict:
    """For each Gaia star (``ra``, ``dec``, and ``pmra``, ``pmdec`` if given, at its ``ref_epoch`` if the table has
    one, as DR4's will; else ``EPOCH_GAIA``, DR3's 2016.0: design/dr4_assumptions.md C4), the index of the
    nearest catalogue source within ``radius`` arcsec at the catalogue's epoch (−1 if none), the separation [arcsec]
    and the number of sources within the radius (module docstring)."""
    from scipy.spatial import cKDTree
    n = len(np.asarray(gaia["ra"]))
    pmra = gaia.get("pmra", np.zeros(n))
    pmdec = gaia.get("pmdec", np.zeros(n))
    t0 = np.asarray(gaia["ref_epoch"], float) if "ref_epoch" in gaia else EPOCH_GAIA
    ra, dec = propagate(gaia["ra"], gaia["dec"], pmra, pmdec, epoch - t0)
    tree = cKDTree(_unit(np.asarray(catalogue["ra"], float), np.asarray(catalogue["dec"], float)))
    chord = 2 * np.sin(np.radians(radius / 3600.0) / 2)
    q = _unit(ra, dec)
    dist, idx = tree.query(q, k=1, distance_upper_bound=chord)
    found = np.isfinite(dist)
    sep = np.where(found, np.degrees(2 * np.arcsin(np.minimum(dist, 2.0) / 2)) * 3600.0, np.nan)
    within = np.array([len(x) for x in tree.query_ball_point(q, chord)], int)
    return {"index": np.where(found, idx, -1).astype(np.int64), "separation": sep, "n_within": within}
