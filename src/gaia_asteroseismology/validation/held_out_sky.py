"""DR4's held-out sky and the cross-validation folds (the DR4 runbook's D2 rule; Alexandre, 2026-12-02 and 03).

Nothing that varies across the sky (the scanning law, the jitter's map, crowding, extinction) may be shared between
the stars that test the model and their neighbours in the fit, so the held-out stars are regions of the sky, pole to
pole, read from each source's position. A Gaia source_id holds its level-12 HEALPix nested pixel p,

    p = ⌊source_id / 2³⁵⌋,

whose centre (α, δ) gives the ecliptic longitude λ. The held-out sky "test" is the union of two patches of λ,

    the lune   λ ∈ [λ_w, λ_w + W),  W = 72°  (96°–168°: the network's 36° test lune grown west),
    the wedge  λ ∈ [λ_GC − w/2, λ_GC + w/2),  w = 9°, λ_GC = 266.84°  (262.3°–271.3°, on the Galactic centre),

10.0 % and 8.5 % of T1's band. The cross-validation folds cut the rest of the sky, from the lune's eastern edge, into
K sectors of (360° − W)/K, the wedge cut out of its sector; fold −1 is the held-out sky. Before the sky split, a fixed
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
``share``           —           the hashed held-out share (before the sky split)
``HELD_OUT``        —           the region every task leaves out by default ("test")
``TAKE_ALL``        —           the word that takes the whole sky in ("none")
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The held-out sets"; design/dr4_runbook.md, D2;
design/single_source_of_truth.md, R1.
"""
from __future__ import annotations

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


def fold_by_sky(source_id, folds: int) -> np.ndarray:
    """Each star's cross-validation fold as a sector of the sky: the ecliptic longitude outside DR4's held-out lune
    (288°) cut into ``folds`` contiguous sectors, pole to pole, from the lune's eastern edge (with 8, sectors of 36°,
    one of them the network's validation lune); −1 for the stars of the held-out sky (the lune and the bulge wedge, which
    lies inside one sector and is cut out of it), which no fold touches."""
    from ..simulation.epoch_library import in_lune
    if folds < 2:
        raise ValueError(f"folds ≥ 2, not {folds}")
    west, width = held_out_lune()
    lon = ecliptic_longitude_of(source_id)
    off = (lon - (west + width)) % 360.0
    k = np.minimum(np.floor(off / ((360.0 - width) / folds)), folds - 1).astype(int)
    return np.where((off >= 360.0 - width) | in_lune(lon, *bulge_wedge()), -1, k)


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
