"""DR4's per-CCD G photometry (EPOCH_PHOTOMETRY_CCD): the transit's flux from its CCDs, the gate read off each CCD,
and the saturation correction.

**The transit from its CCDs.** A transit's G flux is the inverse-variance weighted mean of its AF CCDs' fluxes, and its
reported error is their scatter (the per-CCD pilot: Gaia's G equals the weighted mean in every transit, its error the
scatter over √n),

    F = Σ_k w_k F_k / Σ_k w_k,   w_k = σ_k⁻²,        σ_F = sd_k(F_k) / √n,

over the n AF CCDs kept (AF1–AF9, or a subset: those not saturated, say).

**The gate, read off the CCDs.** DR4's photometry tables do not record the TDI gate (only ``epoch_image.gates`` does).
A gate cuts the integration from 4500 TDI lines to fewer, so the flux, in e⁻ s⁻¹, is measured with fewer photons: at a
given flux the CCD's relative error is larger. The exposure index

    q_k = (σ_k / F_k) √F_k

is flat in F where the photon noise dominates and steps up by √(T_long / T_short) where a gate switches on. The gate is
chosen on board from the Sky Mapper's magnitude, so q's median against ``sm_mag`` steps at each threshold
(``gate_steps``), and a transit near one is gated where its q is nearer the level below the step than the level above
(``gate_state``).

**Flags, by the DR4 data model** (§25.12.2, ``epoch_photometry_ccd``), the bits this module reads:

==========================  ====  ======================================================================
field                        bit  meaning
==========================  ====  ======================================================================
``ccd_proc_flags`` set 1      8   saturation removed (saturated samples dropped, the flux fitted to the rest)
``ccd_proc_flags`` set 2    3–5   number of saturated samples discarded (coded)
``ccd_acq_flags``             2   the window affected by more than one gate (a gate change within it)
``phot_ccd_proc_flags``       0   saturation correction applied
``phot_ccd_proc_flags``       7   rejected as an outlier in the source's mean (kept in the transit's G)
==========================  ====  ======================================================================

Arrays of 10 are SM, AF1–AF9; ``ccd_proc_flags`` has 20 (set 1 then set 2); ``phot_ccd_proc_flags`` 12 (SM, AF1–9,
BP, RP).

Symbols
-------
==================  ==========  ==================================================================================
code                math        meaning
==================  ==========  ==================================================================================
``af``              F_k         an AF CCD's flux [e⁻ s⁻¹]
``afe``             σ_k         its error [e⁻ s⁻¹]
``flux``            F           the transit's G flux, the weighted mean
``error``           σ_F         the transit's error, the CCDs' scatter over √n
``q``               q_k         a CCD's exposure index, (σ_k/F_k)√F_k [(e⁻ s⁻¹)^½]
``steps``           —           the ``sm_mag`` where q's median steps down (gate thresholds)
``gated``           —           the transit read with the shorter integration of its nearest step
``saturated``       —           AF CCDs with saturation removed (``ccd_proc_flags`` set 1 bit 8)
==================  ==========  ==================================================================================

Reference: the DR4 book (notes/dr4_book), "The gate and the saturation correction, read from the CCDs"; PLAN T1.30.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

AF = slice(1, 10)                 # AF1–AF9 in the 10-element (SM, AF1–9) arrays
AF29 = slice(2, 10)               # AF2–AF9 (AF1 has its own gate thresholds)
SATURATION_REMOVED = 8            # ccd_proc_flags, set 1
MULTI_GATE = 2                    # ccd_acq_flags
SATURATION_CORRECTION = 0         # phot_ccd_proc_flags
OUTLIER = 7                       # phot_ccd_proc_flags


def bit(flags, k: int) -> np.ndarray:
    """Whether bit k is set, elementwise."""
    return ((np.asarray(flags).astype(np.int64) >> k) & 1) == 1


def _cells(col, n: int, fill, dtype) -> np.ndarray:
    """A column of variable-length array cells as an (rows, n) array, padded with ``fill``."""
    out = np.full((len(col), n), fill, dtype)
    for i, x in enumerate(col):
        if x is np.ma.masked or x is None:
            continue
        a = np.ma.asarray(x)
        out[i, :min(n, a.size)] = np.ma.filled(a[:n].astype(dtype), fill)
    return out


def _plain(col) -> np.ndarray:
    return np.ma.filled(np.ma.asarray(col).astype(float), np.nan)


def _table(raw: bytes) -> dict:
    """One EPOCH_PHOTOMETRY_CCD VOTable as plain arrays."""
    from astropy.io.votable import parse
    t = parse(io.BytesIO(raw)).get_first_table().to_table()
    return {"source_id": np.asarray(t["source_id"]).astype(np.int64),
            "transit_id": np.asarray(t["transit_id"]).astype(np.int64),
            "t": _cells(t["af_obs_time"], 9, np.nan, float),
            "af": _cells(t["af_flux"], 9, np.nan, float), "afe": _cells(t["af_flux_error"], 9, np.nan, float),
            "sm_mag": _plain(t["sm_mag"]),
            "transit_acq": np.ma.filled(np.ma.asarray(t["transit_acq_flags"]).astype(int), 0),
            "ccd_acq": _cells(t["ccd_acq_flags"], 10, 0, int) & 0xFF,
            "ccd_proc": _cells(t["ccd_proc_flags"], 20, 0, int),
            "phot_proc": _cells(t["phot_ccd_proc_flags"], 12, 0, int)}


def read_zip(path) -> dict:
    """The CCD rows of a DataLink zip as plain arrays, concatenated: a zip of VOTables as served, or a zip of such
    zips (``ccd-sample-fetch``'s batches, one per call; other members such as ``manifest.json`` skipped). Keys:
    ``source_id``, ``transit_id``, ``t`` (n, 9) the AF times, ``af``, ``afe`` (n, 9), ``sm_mag``, ``transit_acq``,
    ``ccd_acq`` (n, 10), ``ccd_proc`` (n, 20), ``phot_proc`` (n, 12)."""
    parts = []

    def walk(z):
        for name in z.namelist():
            raw = z.read(name)
            if name.endswith(".zip"):
                walk(zipfile.ZipFile(io.BytesIO(raw)))
            elif name.endswith((".xml", ".vot")):
                parts.append(_table(raw))
    walk(zipfile.ZipFile(Path(path)))
    if not parts:
        raise ValueError(f"{path}: no VOTable found")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def transit_flux(af, afe, keep=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each transit's flux F (the weighted mean of its kept AF CCDs), error σ_F (their scatter over √n; NaN below 3
    CCDs) and n. ``keep`` (n, 9) selects CCDs (all finite ones by default)."""
    af, afe = np.asarray(af, float), np.asarray(afe, float)
    ok = np.isfinite(af) & np.isfinite(afe) & (afe > 0)
    if keep is not None:
        ok &= np.asarray(keep, bool)
    w = np.where(ok, 1 / np.where(ok, afe, 1) ** 2, 0.0)
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        flux = np.sum(w * np.where(ok, af, 0.0), 1) / w.sum(1)
        a = np.where(ok, af, np.nan)
        mean = np.nanmean(np.where(n[:, None] > 0, a, 0.0), 1)
        sd = np.sqrt(np.nansum((a - mean[:, None]) ** 2, 1) / np.maximum(n - 1, 1))
    error = np.where(n >= 3, sd / np.sqrt(np.maximum(n, 1)), np.nan)
    return flux, error, n


def exposure_index(af, afe) -> np.ndarray:
    """q = (σ/F)√F for each CCD (NaN where F ≤ 0 or missing)."""
    af, afe = np.asarray(af, float), np.asarray(afe, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(af > 0, afe / np.sqrt(np.where(af > 0, af, 1.0)), np.nan)


def transit_index(af, afe) -> np.ndarray:
    """A transit's exposure index: the median q of its AF2–AF9 CCDs (columns 1–8 of the AF arrays)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(exposure_index(af, afe)[:, 1:9], 1)


def q_profile(sm, q, lo: float = 9.5, hi: float = 13.0, width: float = 0.05, min_n: int = 30):
    """q's median in ``sm_mag`` bins: the bins' centres and medians (NaN where fewer than ``min_n`` transits)."""
    edges = np.arange(lo, hi + width / 2, width)
    centre = 0.5 * (edges[1:] + edges[:-1])
    med = np.full(centre.size, np.nan)
    k = np.digitize(sm, edges) - 1
    for i in range(centre.size):
        x = q[(k == i) & np.isfinite(q)]
        if x.size >= min_n:
            med[i] = np.median(x)
    return centre, med


def gate_steps(sm, q, drop: float = 0.12, span: float = 0.15, **kw) -> list[float]:
    """The ``sm_mag`` thresholds where q's median falls by more than ``drop`` (relative) from ``span`` mag before to
    ``span`` mag after, one per step: the gates switching off as stars get fainter. Each step is placed at the bin of
    the largest fall within its run."""
    c, med = q_profile(sm, q, **kw)
    width = c[1] - c[0]
    s = max(1, int(round(span / width)))
    fall = np.full(c.size, np.nan)
    for i in range(s, c.size - s):
        a, b = np.nanmedian(med[i - s:i]), np.nanmedian(med[i + 1:i + 1 + s])
        fall[i] = 1 - b / a if np.isfinite(a) and np.isfinite(b) else np.nan
    steps, i = [], 0
    while i < c.size:
        if np.isfinite(fall[i]) and fall[i] > drop:
            j = i
            while j + 1 < c.size and np.isfinite(fall[j + 1]) and fall[j + 1] > drop:
                j += 1
            steps.append(float(c[i + int(np.nanargmax(fall[i:j + 1]))]))
            i = j + 1
        else:
            i += 1
    return steps


def gate_state(sm, q, steps, span: float = 0.15, reach: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """For transits within ``reach`` mag of their nearest step: the step's index and whether the transit was gated,
    read with the shorter integration (its q nearer the level of the ``span`` mag on the step's bright side, where the
    gate is on, than of the ``span`` on its faint side; the levels are q's medians there). −1 and False elsewhere."""
    sm, q = np.asarray(sm, float), np.asarray(q, float)
    which = np.full(sm.size, -1)
    gated = np.zeros(sm.size, bool)
    if not len(steps):
        return which, gated
    st = np.asarray(steps, float)
    nearest = np.argmin(np.abs(sm[:, None] - st[None, :]), 1)
    for i, s in enumerate(st):
        mine = (nearest == i) & (np.abs(sm - s) <= reach)
        on = np.nanmedian(q[(sm > s - span) & (sm < s) & np.isfinite(q)])        # bright side: gated
        off = np.nanmedian(q[(sm > s) & (sm < s + span) & np.isfinite(q)])       # faint side: full integration
        which[mine] = i
        gated[mine] = q[mine] > 0.5 * (on + off)
    return which, gated


def saturated(ccd_proc) -> np.ndarray:
    """AF1–AF9 CCDs with saturation removed (``ccd_proc_flags`` set 1, bit 8), (n, 9)."""
    return bit(np.asarray(ccd_proc)[:, AF], SATURATION_REMOVED)


def saturated_samples(ccd_proc) -> np.ndarray:
    """The coded number of saturated samples discarded on AF1–AF9 (``ccd_proc_flags`` set 2, bits 3–5), (n, 9)."""
    return (np.asarray(ccd_proc)[:, 11:20].astype(np.int64) >> 3) & 7
