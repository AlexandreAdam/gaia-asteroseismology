"""What catalogues already know about a list of Gaia sources: Gaia DR3's variability and binary tables, by source_id,
and VSX and SIMBAD, by position. Used for study 110's eclipse candidates (study 113).

**Gaia DR3, by source_id** (the archive's TAP, ``gaia_archive.fetch_table``): one query per table and per ``CHUNK``
source_ids (an ``IN`` list; most DR4 source_ids are DR3's, a source DR4 split or merged has none):

    dr3_source   gaia_source: the position at ref_epoch 2016.0, RUWE, phot_variable_flag, non_single_star
    dr3_eb       vari_eclipsing_binary: the period P = 1/f, the two eclipses' depths, the model type, the ranking
    dr3_class    vari_classifier_result: the best class and its score
    dr3_nss      nss_two_body_orbit: the solution type (EclipsingBinary, SB1, Orbital, ...) and its period
    dr3_rv       gaia_source: the parallax ϖ [mas], G_RVS, the mean radial velocity and its scatter over the RVS
                 transits (rv_amplitude_robust, the range after outliers [km/s]; rv_chisq_pvalue, the chance of a
                 constant velocity: below 0.01 reads as variable), the number of transits
    dr3_ap       astrophysical_parameters: GSP-Phot's T_eff, log g, [M/H] and extinction A_G; FLAME's radius,
                 luminosity, mass and evolutionary stage

A chunk that keeps failing raises: a missing chunk would read as "not known".

**VSX and SIMBAD, by position**: DR3's positions (``dr3_source``) within ``RADIUS`` arcsec, the nearest match kept,

    angDist < RADIUS,        RADIUS = 3″      (DR3's epoch 2016.0 against the catalogues' own; proper motions of these
                                               stars move them by well under an arcsecond in 16 years)

each from its own service, Harvard's mirror first and Strasbourg's second (``SERVERS``; on 2026-12-03 CDS's XMatch at
Strasbourg did not answer from Flatiron, over HTTP or HTTPS): VSX (VizieR's ``B/vsx/vsx``) by VizieR's multi-position
cone search, each row pointing back to its position (``_q``); SIMBAD by a TAP query that uploads the positions and
joins them to SIMBAD's ``basic`` table within the radius (``SIMBAD_ADQL``). A catalogue no server answers for raises.

**Variability surveys, by position** (``SURVEYS``, VizieR's multi-position cone search at ``SERVERS["vsx"]``,
``vizier_cone``): ATLAS's variable stars (Heinze et al. 2018), ASAS-SN's (Jayasinghe et al.), ZTF's periodic variables
(Chen et al. 2020), Catalina's periodic variables (Drake et al. 2014) and WISE's (Chen et al. 2018), every column kept;
``survey_summary`` reads each match's class and period from whichever columns the catalogue names them in.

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
``angDist``         —           a match's distance from the DR3 position [arcsec]
``CHUNK``           —           source_ids per archive query
``TIMEOUT``         —           a request's time limit [s]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A71, "The quiet stars that are not quiet".
"""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np

from . import gaia_archive

CHUNK = 500
RADIUS = 3.0
TIMEOUT = 300
DR3_QUERIES = {
    "dr3_source": "SELECT source_id, ra, dec, ref_epoch, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe, phot_variable_flag, "
                  "non_single_star FROM gaiadr3.gaia_source",
    "dr3_eb": "SELECT source_id, global_ranking, frequency, frequency_error, model_type, derived_primary_ecl_depth, "
              "derived_secondary_ecl_depth FROM gaiadr3.vari_eclipsing_binary",
    "dr3_class": "SELECT source_id, classifier_name, best_class_name, best_class_score FROM gaiadr3.vari_classifier_result",
    "dr3_nss": "SELECT source_id, nss_solution_type, period, period_error, eccentricity, significance "
               "FROM gaiadr3.nss_two_body_orbit",
    "dr3_rv": "SELECT source_id, parallax, parallax_error, grvs_mag, radial_velocity, radial_velocity_error, "
              "rv_nb_transits, rv_amplitude_robust, rv_chisq_pvalue, rv_renormalised_gof FROM gaiadr3.gaia_source",
    "dr3_ap": "SELECT source_id, teff_gspphot, logg_gspphot, mh_gspphot, ag_gspphot, radius_flame, lum_flame, "
              "mass_flame, evolstage_flame FROM gaiadr3.astrophysical_parameters",
}
CATALOGUES = ("vsx", "simbad")
SERVERS = {"vsx": ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"),
           "simbad": ("https://simbad.harvard.edu/simbad/sim-tap", "https://simbad.cds.unistra.fr/simbad/sim-tap")}
SURVEYS = {"atlas": "J/AJ/156/241", "asassn": "II/366", "ztf": "J/ApJS/249/18", "catalina": "J/ApJS/213/9",
           "wise": "J/ApJS/237/28"}
PERIOD_COLUMNS = ("Per", "Period", "P", "Pfin", "fp-period", "Prd")      # a catalogue's period column, the first found
CLASS_COLUMNS = ("Type", "Class", "VarType", "Var", "Cl", "class")     # its class column
SIMBAD_ADQL = ("SELECT u.source_id, b.main_id, b.otype AS main_type, "
               "DISTANCE(POINT('ICRS', b.ra, b.dec), POINT('ICRS', u.ra, u.dec)) * 3600.0 AS angDist "
               "FROM TAP_UPLOAD.cand AS u JOIN basic AS b "
               "ON 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', u.ra, u.dec, {radius_deg}))")
VSX_BINARY = ("E", "EA", "EB", "EW", "ELL", "R", "RS")          # eclipsing, ellipsoidal, reflection, RS CVn
SIMBAD_BINARY = ("EB*", "EclBin", "EB?", "EllipVar", "Ell*", "SB*", "SB?", "RS*", "RSCVnV*", "RSCVn", "**", "**?")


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


def xmatch(source_id, ra, dec, catalogue: str, radius: float = RADIUS, servers=None, query=None) -> dict:
    """``catalogue``'s matches (``vsx``, ``simbad`` or one of ``SURVEYS``) to (source_id, ra, dec) within ``radius`` arcsec, the nearest per
    source kept, as plain arrays with ``source_id`` and ``angDist`` [arcsec]. Each of ``servers`` (default
    ``SERVERS[catalogue]``) is tried in turn; none answering raises."""
    from astropy.table import Table
    cat1 = Table({"source_id": np.asarray(source_id, np.int64), "ra": np.asarray(ra, float),
                  "dec": np.asarray(dec, float)})
    if query is None and catalogue in SURVEYS:
        def query(c, server, r):
            return vizier_cone(c, server, r, SURVEYS[catalogue])
    query = query or {"vsx": vsx_query, "simbad": simbad_query}[catalogue]
    errors = []
    for server in servers or SERVERS["vsx" if catalogue in SURVEYS else catalogue]:
        try:
            return nearest(query(cat1, server, radius))
        except Exception as error:                     # noqa: BLE001 (timeouts, refusals: try the next server)
            where = traceback.extract_tb(error.__traceback__)[-1]
            print(f"  {catalogue} at {server}: {error!r:.120} ({Path(where.filename).name}:{where.lineno})", flush=True)
            errors.append(f"{server}: {error!r:.200}")
    raise RuntimeError(f"no server answered for {catalogue}: " + "; ".join(errors))


def vsx_query(cat1, server: str, radius: float) -> dict:
    """VSX at a VizieR ``server``: every star within ``radius`` arcsec of each position (``xmatch``)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier
    viz = Vizier(columns=["Name", "Type", "Period", "RAJ2000", "DEJ2000"], row_limit=-1, timeout=TIMEOUT,
                 vizier_server=server)
    centres = SkyCoord(np.asarray(cat1["ra"]), np.asarray(cat1["dec"]), unit="deg")
    found = viz.query_region(centres, radius=radius * u.arcsec, catalog="B/vsx/vsx")
    if len(found) == 0 or len(found[0]) == 0:
        return {"source_id": np.zeros(0, np.int64), "Name": np.zeros(0, str), "Type": np.zeros(0, str),
                "Period": np.zeros(0), "angDist": np.zeros(0)}
    rows = gaia_archive.as_arrays(_scalar_columns(found[0]))
    at = np.asarray(rows.pop("_q"), int) - 1                    # VizieR counts the positions from 1
    star = SkyCoord(rows["RAJ2000"], rows["DEJ2000"], unit="deg")
    return {"source_id": np.asarray(cat1["source_id"], np.int64)[at], **rows,
            "angDist": star.separation(centres[at]).arcsec}


def vizier_cone(cat1, server: str, radius: float, catalogue: str) -> dict:
    """Every row of VizieR ``catalogue`` within ``radius`` arcsec of each position in ``cat1`` (source_id, ra, dec), at a
    VizieR ``server``, every column with one value per row (ATLAS's has columns holding an array per row; they are
    dropped), each row with its source (``source_id``) and distance (``angDist``, arcsec); the first table the catalogue
    returns."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier
    centres = SkyCoord(np.asarray(cat1["ra"]), np.asarray(cat1["dec"]), unit="deg")
    found = Vizier(columns=["**"], row_limit=-1, timeout=TIMEOUT, vizier_server=server).query_region(
        centres, radius=radius * u.arcsec, catalog=catalogue)
    if len(found) == 0 or len(found[0]) == 0:
        return {"source_id": np.zeros(0, np.int64), "angDist": np.zeros(0)}
    rows = gaia_archive.as_arrays(_scalar_columns(found[0]))
    at = np.asarray(rows.pop("_q"), int) - 1
    ra_col = next(k for k in rows if k.upper() in ("RAJ2000", "_RAJ2000", "RA_ICRS", "RADEG", "RAJ2000DEG"))
    de_col = next(k for k in rows if k.upper() in ("DEJ2000", "_DEJ2000", "DE_ICRS", "DEDEG", "DEJ2000DEG"))
    star = SkyCoord(rows[ra_col], rows[de_col], unit="deg")
    return {"source_id": np.asarray(cat1["source_id"], np.int64)[at], **rows,
            "angDist": star.separation(centres[at]).arcsec}


def _scalar_columns(table):
    """``table`` without its columns that hold more than one value per row (variable-length arrays, as object
    columns of arrays, or fixed-shape ones)."""
    def scalar(col):
        if col.ndim > 1:
            return False
        return col.dtype.kind != "O" or not any(np.ndim(v) > 0 for v in np.ma.filled(col, None))
    return table[[c for c in table.colnames if scalar(table[c])]]


def survey_summary(table: dict) -> dict:
    """A survey match's class and period [d] per row, from the first of ``CLASS_COLUMNS`` and ``PERIOD_COLUMNS`` the
    catalogue has (empty and NaN where it has none)."""
    n = table["source_id"].size
    lower = {k.lower(): k for k in table}
    cls = next((table[lower[c.lower()]] for c in CLASS_COLUMNS if c.lower() in lower), np.full(n, ""))
    per = next((table[lower[c.lower()]] for c in PERIOD_COLUMNS if c.lower() in lower), np.full(n, np.nan))
    return {"source_id": table["source_id"], "class": np.asarray(cls, str), "period": np.asarray(per, float),
            "angDist": np.asarray(table["angDist"], float)}


def simbad_query(cat1, server: str, radius: float) -> dict:
    """SIMBAD at a TAP ``server``: the positions uploaded and joined to ``basic`` within ``radius`` arcsec
    (``SIMBAD_ADQL``)."""
    import pyvo
    adql = SIMBAD_ADQL.format(radius_deg=radius / 3600.0)
    rows = gaia_archive.as_arrays(pyvo.dal.TAPService(server).run_sync(adql, uploads={"cand": cat1}).to_table())
    return {("angDist" if k.lower() == "angdist" else k): v for k, v in rows.items()}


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
