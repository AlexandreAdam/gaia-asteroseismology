"""Per-star quality flags for DR4's T1 stars: no colour, unconstrained extinction, and the signs of a blend (PLAN T1.29;
study 129; the DR4 book's "A star that dims at one scan angle", 2026-12-06).

A star's (ℓ̂, τ̂) come from the thermometer: T_eff from the RVS/XP spectral fit, A₀ from that fit's E(B−V), L from K_s
and the parallax. Two kinds of star break this.

* **No colour.** When the spectral fit used neither XP spectra nor Gaia's colours (DR4 gives no BP − RP), T_eff rests on
  the RVS spectrum alone (errors near 100 K, sometimes two solutions) and E(B−V) is unconstrained. A thermometer
  σ(A₀) above ``A0_SD_MAX`` says the same of the extinction. Such a star has no usable (ℓ̂, τ̂): left out of the catalogue.
* **A blend.** A close neighbour adds light that 2MASS does not resolve, so L is too high (up to log 2 = 0.3 dex for an
  equal pair); the parallax and the spectrum can be affected; and Gaia's image fit fails at some scan angles, which
  makes one-transit flux losses. Signs: RUWE > ``RUWE_MAX``; two peaks in more than ``MULTI_PEAK_MAX`` per cent of the
  image fits. Such a star is fitted but left out of the law by default (the law with them in is an arm). The cut uses no
  seismic quantity, so it does not select on (log ν_max, log Δν).
* **A resolved pair** in DR4's multiplicity table is recorded but does not leave the law: the table lists 18 % of T1
  (126 049 stars, 2026-12-06), mostly neighbours too far or too faint to change the photometry. Whether a neighbour
  contaminates L (2MASS's K_s, ~2" resolution) needs its separation and magnitude, not read yet; until then RUWE and
  the double peaks catch the close blends (the dusty star had both).

**The instrument's quiet stars** use a stricter rule (``binary_or_blend``; study 124, design ``giants_noise_v2.md``,
"The giants' own sky map"): a quiet star is left out of the instrument fit if any of RUWE > ``RUWE_MAX``, two peaks in
more than ``MULTI_PEAK_MAX`` per cent of image fits, ``non_single_star`` > 0, or a row of ``NssMultiplicity``. A
companion's light or motion read as the instrument's white noise would put the stars' own pairs into the jitter and
its sky map, so here a resolved pair counts.

A third kind breaks the radial velocities, not (ℓ̂, τ̂):

* **RVs from the combined spectrum** (DR4's ``rv_single_method_used = 2``): for faint RVS spectra DR4 measures one
  velocity on the co-added spectra, not one per transit, so the RV scatter, its χ² and amplitude say nothing about
  binarity, and the velocity itself can be poor (Alexandre, 2026-12-06: "we can't rely on the RVs … don't use method
  2"). Such a star stays in the catalogue and the law; every RV-based label leaves it out (``RV_EXCLUDE``).

Each star gets an integer of bits ``BITS``:

    flags = Σ_b 2^b [condition b],     catalogue: flags & CATALOGUE_EXCLUDE = 0,     law: flags & LAW_EXCLUDE = 0,
    RV labels: flags & RV_EXCLUDE = 0.

A star without a row in a source table gets none of that table's bits (``evaluated`` says which tables were read).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``flags``           —           the bits of ``BITS`` set for a star
``A0_SD_MAX``       —           the thermometer's σ(A₀) above which A₀ is unconstrained [mag]
``RUWE_MAX``        —           the astrometric fit's renormalised unit weight error above which a star is suspect
``MULTI_PEAK_MAX``  —           the share of image fits with two peaks above which a star is suspect [per cent]
``RV_EXCLUDE``      —           the bits that make a star's RVs unusable for RV-based labels
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together"; the
design note design/binarity_and_modes.md.
"""
from __future__ import annotations

import numpy as np

BITS = {"no_colour": 0, "extinction_unconstrained": 1, "ruwe": 2, "multi_peak": 3, "resolved_pair": 4,
        "rv_method_2": 5}
A0_SD_MAX = 1.0
RUWE_MAX = 1.4
MULTI_PEAK_MAX = 10.0
CATALOGUE_EXCLUDE = (1 << BITS["no_colour"]) | (1 << BITS["extinction_unconstrained"])
LAW_EXCLUDE = CATALOGUE_EXCLUDE | (1 << BITS["ruwe"]) | (1 << BITS["multi_peak"])   # not resolved_pair: module docstring
RV_EXCLUDE = 1 << BITS["rv_method_2"]


def _as_float(a) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind in "fiu":
        return a.astype(float)
    if a.dtype.kind == "b":
        return a.astype(float)
    return np.array([float(x) if str(x) not in ("", "nan", "None") else np.nan for x in a])


def _as_bool(a) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind == "b":
        return a
    return np.array([str(x).strip().lower() in ("true", "1") for x in a])


def row_of(source_id, table_ids) -> np.ndarray:
    """Each star's row in a table (−1: none)."""
    sid = np.asarray(source_id, np.int64)
    table_ids = np.asarray(table_ids, np.int64)
    if table_ids.size == 0:
        return np.full(sid.size, -1, np.int64)
    order = np.argsort(table_ids, kind="stable")
    pos = np.clip(np.searchsorted(table_ids[order], sid), 0, table_ids.size - 1)
    return np.where(table_ids[order][pos] == sid, order[pos], -1).astype(np.int64)


def quality_flags(source_id, thermometer: dict, labels: dict | None = None, gaia: dict | None = None,
                  multiplicity: dict | None = None, rvs: dict | None = None) -> dict:
    """The flags of ``source_id`` (module docstring). ``thermometer``: source_id and a0_sd; ``labels``: the RVS/XP
    labels (source_id, rvsxp_has_xp, rvsxp_gaia_colours_used); ``gaia``: source_id, ruwe, ipd_frac_multi_peak
    (``GaiaSourceWithRv``); ``multiplicity``: DR4's ``NssMultiplicity`` (source_id); ``rvs``: ``AllSourceRvs``'s
    source_id and rv_single_method_used. Returns source_id, flags and ``evaluated`` (the tables read)."""
    sid = np.asarray(source_id, np.int64)
    flags = np.zeros(sid.size, np.int64)
    evaluated = ["thermometer"]

    def setbit(name, cond):
        flags[:] |= np.where(cond, 1 << BITS[name], 0)

    r = row_of(sid, thermometer["source_id"])
    a0sd = np.where(r >= 0, _as_float(thermometer["a0_sd"])[np.maximum(r, 0)], np.nan)
    setbit("extinction_unconstrained", np.isfinite(a0sd) & (a0sd > A0_SD_MAX))
    if labels is not None:
        evaluated.append("labels")
        r = row_of(sid, labels["source_id"])
        xp = _as_bool(labels["rvsxp_has_xp"])[np.maximum(r, 0)]
        col = _as_bool(labels["rvsxp_gaia_colours_used"])[np.maximum(r, 0)]
        setbit("no_colour", (r >= 0) & ~xp & ~col)
    if gaia is not None:
        evaluated.append("gaia")
        r = row_of(sid, gaia["source_id"])
        ruwe = np.where(r >= 0, _as_float(gaia["ruwe"])[np.maximum(r, 0)], np.nan)
        mp = np.where(r >= 0, _as_float(gaia["ipd_frac_multi_peak"])[np.maximum(r, 0)], np.nan)
        setbit("ruwe", np.isfinite(ruwe) & (ruwe > RUWE_MAX))
        setbit("multi_peak", np.isfinite(mp) & (mp > MULTI_PEAK_MAX))
    if multiplicity is not None:
        evaluated.append("multiplicity")
        setbit("resolved_pair", np.isin(sid, np.asarray(multiplicity["source_id"], np.int64)))
    if rvs is not None:
        evaluated.append("rvs")
        r = row_of(sid, rvs["source_id"])
        method = np.where(r >= 0, _as_float(rvs["rv_single_method_used"])[np.maximum(r, 0)], np.nan)
        setbit("rv_method_2", method == 2)
    return {"source_id": sid, "flags": flags, "evaluated": evaluated}


def counts(flags) -> dict:
    """Stars with each bit, and with the catalogue's and the law's exclusions."""
    flags = np.asarray(flags, np.int64)
    out = {name: int(np.sum((flags >> b) & 1)) for name, b in BITS.items()}
    out["catalogue_excluded"] = int(np.sum((flags & CATALOGUE_EXCLUDE) > 0))
    out["law_excluded"] = int(np.sum((flags & LAW_EXCLUDE) > 0))
    out["rv_excluded"] = int(np.sum((flags & RV_EXCLUDE) > 0))
    return out


def excluded(source_id, quality: dict, mask: int = LAW_EXCLUDE) -> np.ndarray:
    """True for each star of ``source_id`` whose flags in ``quality`` (source_id, flags) meet ``mask``; a star with no
    row is not excluded."""
    sid = np.asarray(source_id, np.int64)
    r = row_of(sid, quality["source_id"])
    f = np.where(r >= 0, np.asarray(quality["flags"], np.int64)[np.maximum(r, 0)], 0)
    return (f & int(mask)) > 0


QUIET_FLAG_FILES = ("AllSourceAstrometry", "AllSourceFlags", "NssMultiplicity")    # ``mirror-match-merge``'s files


def _numeric(a) -> np.ndarray:
    """A merged column as floats; text cells that are not numbers become NaN."""
    a = np.asarray(a)
    if a.dtype.kind in "fiub":
        return a.astype(float)
    out = np.full(a.shape, np.nan)
    for i, x in enumerate(a.astype(str)):
        try:
            out[i] = float(x)
        except ValueError:
            pass
    return out


def binary_or_blend(source_id, merge_dir) -> dict:
    """The instrument's quiet-star rule (module docstring) on ``mirror-match-merge``'s files in ``merge_dir``
    (``QUIET_FLAG_FILES``, each ``<name>.npz`` with ``source_id`` and its columns; a star a file lacks gets none of its
    signs). Returns, for ``source_id`` in its order, ``flagged``, each sign (``ruwe``, ``multi_peak``,
    ``non_single_star``, ``resolved_pair``) and ``matched`` (any file holds the star)."""
    from pathlib import Path
    sid = np.asarray(source_id, np.int64)
    cols = {c: np.full(sid.size, np.nan) for c in ("ruwe", "ipd_frac_multi_peak", "non_single_star")}
    matched, pair = np.zeros(sid.size, bool), np.zeros(sid.size, bool)
    for name in QUIET_FLAG_FILES:
        with np.load(Path(merge_dir) / f"{name}.npz", allow_pickle=False) as z:
            r = row_of(sid, z["source_id"])
            hit = r >= 0
            matched |= hit
            if name == "NssMultiplicity":
                pair |= hit
            for c, v in cols.items():
                if c in z.files:
                    fill = hit & np.isnan(v)
                    v[fill] = _numeric(z[c])[r[fill]]
    signs = {"ruwe": cols["ruwe"] > RUWE_MAX, "multi_peak": cols["ipd_frac_multi_peak"] > MULTI_PEAK_MAX,
             "non_single_star": cols["non_single_star"] > 0, "resolved_pair": pair}
    return {"source_id": sid, "flagged": np.logical_or.reduce(list(signs.values())), "matched": matched, **signs}
