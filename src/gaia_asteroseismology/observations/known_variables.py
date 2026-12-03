"""What catalogues already know about a list of Gaia sources: Gaia DR3's variability and binary tables, by source_id,
and VSX and SIMBAD, by position. Used for study 110's eclipse candidates (study 113).

**Gaia DR3, by source_id** (the archive's TAP, ``gaia_archive.fetch_table``): one query per table and per ``CHUNK``
source_ids (an ``IN`` list; most DR4 source_ids are DR3's, a source DR4 split or merged has none):

    dr3_source   gaia_source: the position at ref_epoch 2016.0, RUWE, phot_variable_flag, non_single_star
    dr3_eb       vari_eclipsing_binary: the period P = 1/f, the two eclipses' depths, the model type, the ranking
    dr3_class    vari_classifier_result: the best class and its score
    dr3_nss      nss_two_body_orbit: the solution type (EclipsingBinary, SB1, Orbital, ...) and its period

A chunk that keeps failing raises: a missing chunk would read as "not known".

**VSX and SIMBAD, by position** (CDS XMatch, astroquery): DR3's positions (``dr3_source``) within ``RADIUS`` arcsec,
the nearest match kept,

    angDist < RADIUS,        RADIUS = 3″      (DR3's epoch 2016.0 against the catalogues' own; proper motions of these
                                               stars move them by well under an arcsecond in 16 years)

**Known as a binary** (``known_status``): any of a DR3 eclipsing-binary row, a DR3 best class ``ECL``, a DR3 orbit, a
VSX type in ``VSX_BINARY`` (eclipsing E, EA, EB, EW; ellipsoidal ELL; reflection R; RS CVn; read in parts split at
``|``, ``+``, ``/``, ``:``, so that EA/DM or EW: count), a SIMBAD type in ``SIMBAD_BINARY``. The period, where a
catalogue gives one, is the DR3 eclipsing-binary model's, else the DR3 orbit's, else VSX's.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``frequency``       f           DR3's eclipsing-binary model frequency [d⁻¹]
``period``          P           1/f, or the orbit's or VSX's period [d]
``RADIUS``          —           the positional match radius [arcsec]
``CHUNK``           —           source_ids per archive query
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet".
"""
from __future__ import annotations

import numpy as np

from . import gaia_archive

CHUNK = 500
RADIUS = 3.0
DR3_QUERIES = {
    "dr3_source": "SELECT source_id, ra, dec, ref_epoch, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe, phot_variable_flag, "
                  "non_single_star FROM gaiadr3.gaia_source",
    "dr3_eb": "SELECT source_id, global_ranking, frequency, frequency_error, model_type, derived_primary_ecl_depth, "
              "derived_secondary_ecl_depth FROM gaiadr3.vari_eclipsing_binary",
    "dr3_class": "SELECT source_id, classifier_name, best_class_name, best_class_score FROM gaiadr3.vari_classifier_result",
    "dr3_nss": "SELECT source_id, nss_solution_type, period, period_error, eccentricity, significance "
               "FROM gaiadr3.nss_two_body_orbit",
}
CATALOGUES = {"vsx": "vizier:B/vsx/vsx", "simbad": "simbad"}
VSX_BINARY = ("E", "EA", "EB", "EW", "ELL", "R", "RS")          # eclipsing, ellipsoidal, reflection, RS CVn
SIMBAD_BINARY = ("EB*", "EclBin", "EB?", "EllipVar", "Ell*", "SB*", "SB?", "RSCVnV*", "RSCVn", "**", "**?")


def dr3_rows(source_id, query: str, chunk: int = CHUNK, tries: int = 5, run=gaia_archive.launch,
             wait: float = 10.0) -> dict:
    """``query`` (a SELECT ... FROM ... with no WHERE) for these source_ids, chunk by chunk, as plain arrays."""
    ids = np.unique(np.asarray(source_id, np.int64))
    parts = []
    for k in range(0, ids.size, chunk):
        part = ids[k:k + chunk]
        table = gaia_archive.fetch_table(f"{query} WHERE source_id IN ({','.join(map(str, part))})", tries, run, wait)
        if table is None:
            raise RuntimeError(f"the archive kept failing on source_ids {part[0]}…{part[-1]}: rerun")
        parts.append(gaia_archive.as_arrays(table))
    keys = parts[0].keys() if parts else ()
    return {c: np.concatenate([p[c] for p in parts]) for c in keys}


def xmatch(source_id, ra, dec, catalogue: str, radius: float = RADIUS, query=None) -> dict:
    """CDS XMatch of (source_id, ra, dec) against ``catalogue`` within ``radius`` arcsec, the nearest match per source
    kept, as plain arrays (columns as the catalogue names them, plus ``angDist`` [arcsec])."""
    import astropy.units as u
    from astropy.table import Table
    if query is None:
        from astroquery.xmatch import XMatch
        query = XMatch.query
    cat1 = Table({"source_id": np.asarray(source_id, np.int64), "ra": np.asarray(ra, float),
                  "dec": np.asarray(dec, float)})
    return nearest(gaia_archive.as_arrays(query(cat1=cat1, cat2=catalogue, max_distance=radius * u.arcsec,
                                                colRA1="ra", colDec1="dec")))


def nearest(match: dict) -> dict:
    """One row per source_id: its smallest ``angDist``."""
    if not match or match["source_id"].size == 0:
        return match
    order = np.lexsort((match["angDist"], match["source_id"]))
    sid = match["source_id"][order]
    first = np.r_[True, sid[1:] != sid[:-1]]
    return {c: v[order][first] for c, v in match.items()}


def _column(table: dict, *names):
    """The first of ``names`` among ``table``'s columns, case-insensitive."""
    lower = {c.lower(): c for c in table}
    for n in names:
        if n.lower() in lower:
            return table[lower[n.lower()]]
    raise KeyError(f"none of {names} in {sorted(table)}")


def _lookup(source_id, table: dict | None, fill, *names) -> np.ndarray:
    """``table``'s column (the first of ``names`` it has) for each source_id; ``fill`` where it has no row."""
    sid = np.asarray(source_id, np.int64)
    out = np.full(sid.size, fill, dtype=object)
    if not table or table["source_id"].size == 0:
        return out
    values = np.asarray(_column(table, *names))
    tid = table["source_id"]
    order = np.argsort(tid, kind="stable")
    pos = np.clip(np.searchsorted(tid[order], sid), 0, tid.size - 1)
    hit = tid[order][pos] == sid
    out[hit] = values[order][pos[hit]]
    return out


def vsx_is_binary(vsx_type: str) -> bool:
    """A VSX type names a binary if any of its parts (split at ``|``, ``+``, ``/``, ``:``) is in ``VSX_BINARY``."""
    parts = str(vsx_type).replace("|", " ").replace("+", " ").replace("/", " ").replace(":", " ").split()
    return any(p in VSX_BINARY for p in parts)


def known_status(source_id, tables: dict) -> dict:
    """Per source: what each catalogue says, whether any calls it a binary, and the best period known [d].

    ``tables``: any of ``dr3_eb``, ``dr3_class``, ``dr3_nss``, ``vsx``, ``simbad`` (``dr3_rows``/``xmatch`` outputs);
    a missing one counts as "says nothing"."""
    sid = np.asarray(source_id, np.int64)
    t = tables
    eb_f = _lookup(sid, t.get("dr3_eb"), np.nan, "frequency").astype(float)
    cls = _lookup(sid, t.get("dr3_class"), "", "best_class_name").astype(str)
    nss = _lookup(sid, t.get("dr3_nss"), "", "nss_solution_type").astype(str)
    nss_p = _lookup(sid, t.get("dr3_nss"), np.nan, "period").astype(float)
    vsx_name = _lookup(sid, t.get("vsx"), "", "Name").astype(str)
    vsx_type = _lookup(sid, t.get("vsx"), "", "Type").astype(str)
    vsx_p = _lookup(sid, t.get("vsx"), np.nan, "Period").astype(float)
    sim_name = _lookup(sid, t.get("simbad"), "", "main_id").astype(str)
    sim_type = _lookup(sid, t.get("simbad"), "", "main_type", "otype").astype(str)
    in_eb = np.isfinite(eb_f)
    eb_p = np.where(in_eb, 1.0 / np.where(in_eb, eb_f, 1.0), np.nan)
    vsx_bin = np.array([vsx_is_binary(v) for v in vsx_type], bool)
    known = in_eb | (cls == "ECL") | (nss != "") | vsx_bin | np.isin(sim_type, SIMBAD_BINARY)
    period = np.where(in_eb, eb_p, np.where(np.isfinite(nss_p), nss_p, vsx_p))
    return {"source_id": sid, "dr3_eb": in_eb, "dr3_eb_period": eb_p, "dr3_class": cls, "dr3_nss": nss,
            "dr3_nss_period": nss_p, "vsx_name": vsx_name, "vsx_type": vsx_type, "vsx_period": vsx_p,
            "simbad_name": sim_name, "simbad_type": sim_type, "known_binary": known, "period": period}
