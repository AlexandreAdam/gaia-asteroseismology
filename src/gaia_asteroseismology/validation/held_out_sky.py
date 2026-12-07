"""DR4's held-out sky and the cross-validation folds (the DR4 runbook's D2 rule; Alexandre, 2026-12-02 and 03).

Nothing that varies across the sky (the scanning law, the jitter's map, crowding, extinction) may be shared between
the stars that test the model and their neighbours in the fit, so the held-out stars are regions of the sky, pole to
pole, read from each source's position. A Gaia source_id holds its level-12 HEALPix nested pixel p,

    p = ⌊source_id / 2³⁵⌋,

whose centre (α, δ) gives the ecliptic longitude λ. The held-out sky "test" is the union of two patches of λ,

    the lune   λ ∈ [λ_w, λ_w + W),  W = 72°  (96°–168°: the network's 36° test lune grown west),
    the wedge  λ ∈ [λ_GC − w/2, λ_GC + w/2),  w = 9°, λ_GC = 266.84°  (262.3°–271.3°, on the Galactic centre),

10.0 % and 8.5 % of T1's band; fold −1. The cross-validation folds deal the rest of the sky's level-3 patches P (54
deg², the most crowded cut into their four level-4 pixels) to K folds within environment strata (Alexandre,
2026-12-06), each patch's stratum

    s = 2 (3 e + t) + d,   e ∈ {inner Galaxy, |b| < 10°, 10°–20°, 20°–40°, > 40°},  t ∈ {|β| < 25°, 25°–50°, > 50°},
                           d = [most of its stars where the sky holds > 100 giants per deg²],

each stratum's patches, largest first, to the fold with the fewest of that stratum's stars n_k,s so far, so that

    n_k,s ≈ n_s / K   for every stratum s and fold k,

from a frozen table of the patches (T1's band giants, study 130); a patch the table lacks takes a hash of its pixel. Before the sky split, a fixed
share of the stars by a hash of their source_id (h = (2654435761 · id) mod 2³², held out if h/2³² < share).

**The policy** (design/single_source_of_truth.md, R1): every task that reads DR4 stars leaves ``HELD_OUT`` out unless
told otherwise; taking it in is said in words (``TAKE_ALL``, for the unveil's own run or a simulation's whole sky),
never left blank (``leave_out``). The predictive check scores the held-out sky only when it is named (the unveil).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``HEALPIX_LEVEL``   12          the source_id's pixel level
``HELD_OUT_WIDTH``  W           the lune's width [deg]
``held_out_lune``   λ_w, W      the lune's western edge and width [deg]
``BULGE_WEDGE``     λ_GC, w     the wedge's centre and width [deg]
``SKY_SPLIT_SEED``  —           the epoch library's seed (the network's lunes)
``fold_by_sky``     k           a star's fold, 0 … K − 1, or −1 in the held-out sky
``FOLD_LEVEL``      —           the folds' patches' HEALPix level (3)
``fold_strata``     P, n, s     the patches, their stars and strata
``FOLD_SPLIT_ABOVE`` —          the stars above which a patch is cut in four (4000)
``deal_folds``      n_k,s       the deal of the patches to the folds
``DENSE_SKY``       —           the dense sky's giants per deg² (100)
``share``           —           the hashed held-out share (before the sky split)
``HELD_OUT``        —           the region every task leaves out by default ("test")
``TAKE_ALL``        —           the word that takes the whole sky in ("none")
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The held-out sets"; design/dr4_runbook.md, D2;
design/single_source_of_truth.md, R1.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

HELD_OUT = "test"            # DR4's held-out sky: left out by every task that reads DR4 stars, unless taken in
TAKE_ALL = "none"            # the word for taking it in: the unveil's own run, a simulation's whole sky


def held_out_by_id(source_id, share: float) -> np.ndarray:
    """The held-out stars on real data (no truth to mark them): a fixed ``share`` of the stars by a hash of their
    source_id (Knuth's multiplicative hash, its low 32 bits), the same stars for the fit and for the predictive check,
    whatever their order, and spread over the sky. Superseded on DR4 by ``held_out_by_sky`` (2026-12-02): a share spread
    over the sky shares with its neighbours everything that varies across it."""
    return _id_hash(source_id) < share


def _id_hash(source_id) -> np.ndarray:
    """Each source_id's hash in [0, 1) (Knuth's multiplicative hash, its low 32 bits): the held-out split and the folds."""
    h = (np.asarray(source_id, np.int64).astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return h.astype(np.float64) / 2.0**32


_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7])
HEALPIX_LEVEL = 12                                  # Gaia's source_id holds the level-12 nested pixel
SKY_SPLIT_SEED = 2026                               # the epoch library's, so the network's lunes (every study's)


def _compress_bits(v):
    """The even bits of v packed together (the nested scheme's x from an interleaved index)."""
    v = np.asarray(v, np.int64) & 0x5555555555555555
    for shift, mask in ((1, 0x3333333333333333), (2, 0x0F0F0F0F0F0F0F0F), (4, 0x00FF00FF00FF00FF),
                        (8, 0x0000FFFF0000FFFF), (16, 0x00000000FFFFFFFF)):
        v = (v | (v >> shift)) & mask
    return v


def healpix_nested_radec(pixel, level: int = HEALPIX_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """The centre (ra, dec) [deg] of each HEALPix nested pixel at ``level`` (Górski et al. 2005's pix2ang; no healpy
    needed on the cluster)."""
    nside = 2**level
    npface = nside * nside
    pix = np.asarray(pixel, np.int64)
    face, ipf = pix // npface, pix % npface
    ix, iy = _compress_bits(ipf), _compress_bits(ipf >> 1)
    jr = _JRLL[face] * nside - ix - iy - 1
    north, south = jr < nside, jr > 3 * nside
    nr = np.where(north, jr, np.where(south, 4 * nside - jr, nside))
    z = np.where(north, 1 - nr**2 / (3.0 * npface),
                 np.where(south, -1 + nr**2 / (3.0 * npface), (2 * nside - jr) * 2.0 / (3 * nside)))
    kshift = np.where(north | south, 0, (jr - nside) & 1)
    jp = (_JPLL[face] * nr + ix - iy + 1 + kshift) // 2
    jp = np.where(jp > 4 * nside, jp - 4 * nside, np.where(jp < 1, jp + 4 * nside, jp))
    phi = (jp - (kshift + 1) * 0.5) * (np.pi / 2 / nr)
    return np.rad2deg(phi) % 360.0, np.rad2deg(np.arcsin(np.clip(z, -1, 1)))


def _ecliptic_unit_vector_of(source_id) -> np.ndarray:
    from ..coordinates import radec_to_ecliptic_unit_vector
    from ..star_inference.instrument_fit import pixel_of
    ra, dec = healpix_nested_radec(pixel_of(source_id, HEALPIX_LEVEL))
    return np.atleast_2d(radec_to_ecliptic_unit_vector(ra, dec))


def ecliptic_longitude_of(source_id) -> np.ndarray:
    """Each Gaia source's ecliptic longitude [deg], from its source_id's level-12 pixel (its centre: 0.01°)."""
    u = _ecliptic_unit_vector_of(source_id)
    return np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360.0


def ecliptic_latitude_of(source_id) -> np.ndarray:
    """Each Gaia source's ecliptic latitude β [deg], from its source_id's level-12 pixel (its centre: 0.01°)."""
    u = _ecliptic_unit_vector_of(source_id)
    return np.rad2deg(np.arcsin(np.clip(u[:, 2], -1.0, 1.0)))


HELD_OUT_WIDTH = 72.0                               # DR4's held-out lune [deg] (Alexandre, 2026-12-02; module docstring)
BULGE_WEDGE = (266.84, 9.0)                         # DR4's held-out bulge wedge: centre (the Galactic centre's ecliptic
#                                                     longitude) and width [deg] (Alexandre, 2026-12-03)


def held_out_lune() -> tuple[float, float]:
    """DR4's held-out lune, (western edge, width) [deg] of ecliptic longitude: the network's test lune grown west to
    ``HELD_OUT_WIDTH`` (96°–168°), which keeps the network's own test lune inside it. At 36° (the network's lune alone)
    it held 3.7 % of T1's band, the giants piling up towards the Galactic centre on the other side of the sky; at 72°
    grown west, 10.0 % (868 485 band stars, 2026-12-02)."""
    from ..simulation.epoch_library import WIDTH, lune_edges
    return (lune_edges(SKY_SPLIT_SEED)["test"] - (HELD_OUT_WIDTH - WIDTH)) % 360.0, HELD_OUT_WIDTH


def bulge_wedge() -> tuple[float, float]:
    """DR4's held-out bulge wedge, (western edge, width) [deg] of ecliptic longitude, pole to pole: 9° centred on the
    Galactic centre's longitude (262.3°–271.3°), 8.5 % of T1's band (73 656 of 868 485 stars; with the lune, 18.4 %). The lune lies wholly on the anticentre side;
    the wedge seals a test where most of the stars are and where crowding and blends, extinction, sparse sampling near
    the ecliptic and a metal-rich, old population would show a law's or a likelihood's failure."""
    centre, width = BULGE_WEDGE
    return (centre - width / 2) % 360.0, width


def held_out_by_sky(source_id, region: str = "test") -> np.ndarray:
    """The held-out stars on real data as regions of the sky (Alexandre, 2026-12-02 and 03): ``region`` "test", DR4's
    held-out sky, the lune (``held_out_lune``: ecliptic longitude 96°–168° pole to pole, the network's test lune inside
    it) and the bulge wedge (``bulge_wedge``: 262.3°–271.3°), so that nothing that varies across the sky (the scanning
    law, the jitter's map, crowding) is shared between the held-out stars and their neighbours in the fit; "lune" and
    "bulge", each patch alone (to read their scores apart); "network-test" and "validation", the network's own 36° lunes
    (``epoch_library.sky_split``, seed ``SKY_SPLIT_SEED``)."""
    from ..simulation.epoch_library import SPLITS, in_lune, sky_split
    lon = ecliptic_longitude_of(source_id)
    if region == "lune":
        return in_lune(lon, *held_out_lune())
    if region == "bulge":
        return in_lune(lon, *bulge_wedge())
    if region == "test":
        return in_lune(lon, *held_out_lune()) | in_lune(lon, *bulge_wedge())
    if region in ("network-test", "validation"):
        return sky_split(lon, SKY_SPLIT_SEED) == SPLITS["test" if region == "network-test" else region]
    raise ValueError(f"--hold-out-sky is 'test', 'lune', 'bulge', 'network-test' or 'validation', not {region!r}")


FOLD_LEVEL = 3                                      # the folds' patches: level-3 HEALPix pixels, 53.7 deg²,
FOLD_SPLIT_ABOVE = 4000                             # the crowded ones (more giants) cut into their four level-4 pixels
FOLD_TABLE = Path(__file__).with_name("fold_patches.npz")   # frozen (study 130, 2026-12-06)
GALACTIC_LATITUDE_EDGES = (10.0, 20.0, 40.0)        # the strata's |b| bands [deg] (inside 10°: the plane)
ECLIPTIC_LATITUDE_EDGES = (25.0, 50.0)              # the strata's |β| terciles [deg]
DENSE_SKY = 100.0                                   # giants per deg² (level-6 pixels) above which the sky is dense
INNER_GALAXY = (30.0, 10.0)                         # |l| < 30°, |b| < 10°


def fold_strata(source_id) -> dict:
    """The folds' patches from a sample of stars (T1's band giants, study 130), the held-out sky left out: level-3
    pixels, those holding more than ``FOLD_SPLIT_ABOVE`` stars cut into their four level-4 pixels (else a few crowded
    patches unbalance the folds' dense sky). Returns, per level-4 pixel with stars (``pixel``, sorted), its ``patch``;
    per patch, its stars n and environment stratum s = 2(3e + t) + d, with e the inner Galaxy (0, a patch whose stars
    are more than 30 % inside |l| < 30°, |b| < 10°) or the band of its stars' mean |b| (1 the plane, 2 10°–20°, 3
    20°–40°, 4 beyond), t the tercile of their mean |β| (0–25°, 25°–50°, beyond), d whether most of its stars sit where
    the sky holds more than ``DENSE_SKY`` giants per deg². Uses astropy: run where the table is built, not in tasks."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    from ..star_inference.instrument_fit import pixel_of
    sid = np.asarray(source_id, np.int64)
    sid = sid[~held_out_by_sky(sid, "test")]
    ra, dec = healpix_nested_radec(pixel_of(sid, HEALPIX_LEVEL))
    g = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = (g.l.deg + 180.0) % 360.0 - 180.0, g.b.deg
    beta = np.abs(ecliptic_latitude_of(sid))
    p6 = pixel_of(sid, 6)
    dense = np.bincount(p6)[p6] / (4 * np.pi * (180 / np.pi) ** 2 / (12 * 4**6)) > DENSE_SKY
    inner = (np.abs(l) < INNER_GALAXY[0]) & (np.abs(b) < INNER_GALAXY[1])
    p3, p4 = pixel_of(sid, FOLD_LEVEL), pixel_of(sid, FOLD_LEVEL + 1)
    crowded = np.bincount(p3)[p3] > FOLD_SPLIT_ABOVE
    key = np.where(crowded, p4, 4 * p3)                         # a patch's name: its level-4 pixel, or its first child
    _names, first_star, patch_of_star = np.unique(key, return_index=True, return_inverse=True)
    n = np.bincount(patch_of_star)

    def mean(v):
        return np.bincount(patch_of_star, v) / n
    env = np.where(mean(inner) > 0.3, 0, np.digitize(mean(np.abs(b)), GALACTIC_LATITUDE_EDGES) + 1)
    stratum = 2 * (3 * env + np.digitize(mean(beta), ECLIPTIC_LATITUDE_EDGES)) + (mean(dense) > 0.5)
    pixel, first = np.unique(p4, return_index=True)
    return {"pixel": pixel.astype(np.int64), "patch": patch_of_star[first].astype(np.int64),
            "stars": n.astype(np.int64), "stratum": stratum.astype(np.int64), "whole": ~crowded[first_star]}


def deal_folds(stars, stratum, folds: int) -> np.ndarray:
    """Each patch's fold, 0 … K − 1: the patches dealt like cards, stratum by stratum (the largest first), each
    stratum's patches by size (the largest first, then by index), each to the fold with the fewest of that stratum's
    stars so far, a tie to the fold with the fewest stars in all, then the lowest. Every fold gets about 1/K of each
    environment's stars, and so of the sky's."""
    stars, stratum = np.asarray(stars, np.int64), np.asarray(stratum, np.int64)
    fold = np.empty(stars.size, int)
    load = np.zeros(folds)
    strata = np.unique(stratum)
    for s in strata[np.argsort(-np.array([stars[stratum == s].sum() for s in strata]), kind="stable")]:
        idx = np.flatnonzero(stratum == s)
        idx = idx[np.argsort(-stars[idx], kind="stable")]
        within = np.zeros(folds)
        for i in idx:
            k = int(np.lexsort((np.arange(folds), load, within))[0])
            fold[i] = k
            within[k] += stars[i]
            load[k] += stars[i]
    return fold


@functools.lru_cache(maxsize=1)
def _fold_table() -> dict:
    with np.load(FOLD_TABLE) as z:
        return {k: z[k] for k in ("pixel", "patch", "stars", "stratum", "whole")}


def fold_by_sky(source_id, folds: int) -> np.ndarray:
    """Each star's cross-validation fold, 0 … K − 1, or −1 in DR4's held-out sky (the lune and the bulge wedge), which
    no fold touches. The folds are patches of the sky (level-3 HEALPix pixels, 54 deg², the most crowded cut in four),
    not sectors: the frozen table
    ``FOLD_TABLE`` (``fold_strata`` on T1's band giants, study 130) dealt by ``deal_folds``, so each fold holds about 1/K
    of the stars and the same mix of the inner Galaxy, the plane, the high latitudes, the ecliptic and the dense sky
    (Alexandre, 2026-12-06: the folds should test the model, not the physics their sky holds). A level-4 pixel the
    table lacks (no band giant there) takes its whole level-3 patch's fold, or, in a crowded or unknown patch, a hash of
    its level-3 pixel."""
    from ..star_inference.instrument_fit import pixel_of
    if folds < 2:
        raise ValueError(f"folds ≥ 2, not {folds}")
    sid = np.asarray(source_id, np.int64)
    t = _fold_table()
    fold_of_patch = deal_folds(t["stars"], t["stratum"], folds)
    p4 = pixel_of(sid, FOLD_LEVEL + 1)

    def look_up(pix):
        at = np.clip(np.searchsorted(t["pixel"], pix), 0, t["pixel"].size - 1)
        return t["pixel"][at] == pix, t["patch"][at]
    k = np.floor(_id_hash(p4 // 4) * folds).astype(int)
    for child in range(4):                         # a whole patch: any of the parent's level-4 pixels names it
        hit, patch = look_up(4 * (p4 // 4) + child)
        k = np.where(hit & t["whole"][patch], fold_of_patch[patch], k)
    hit, patch = look_up(p4)
    k = np.where(hit, fold_of_patch[patch], k)
    return np.where(held_out_by_sky(sid, "test"), -1, k)


def parse_fold(fold: str) -> tuple[int, int]:
    """"k/K" (1 ≤ k ≤ K, K ≥ 2) as (k − 1, K): the fold ``fold_by_sky`` numbers from 0."""
    try:
        k, n = (int(v) for v in fold.split("/"))
    except ValueError:
        raise ValueError(f"--fold is 'k/K', not {fold!r}") from None
    if not (n >= 2 and 1 <= k <= n):
        raise ValueError(f"--fold is 'k/K' with 1 <= k <= K and K >= 2, not {fold!r}")
    return k - 1, n


def leave_out(source_id, hold_out_sky: str) -> np.ndarray:
    """The stars a task leaves out under its ``--hold-out-sky`` (``HELD_OUT`` by default): that region's
    (``held_out_by_sky``), or none for ``TAKE_ALL``. A blank raises: taking the held-out sky in is said, not implied."""
    sid = np.asarray(source_id, np.int64)
    if hold_out_sky == TAKE_ALL:
        return np.zeros(sid.shape, bool)
    if not hold_out_sky:
        raise ValueError(f"--hold-out-sky is a region ({HELD_OUT!r} by default) or {TAKE_ALL!r} to take the whole sky "
                         f"in (the unveil), not blank")
    return held_out_by_sky(sid, hold_out_sky)
