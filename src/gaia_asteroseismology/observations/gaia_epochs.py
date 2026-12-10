"""Gaia's epoch photometry into our light-curve files: the DR4 reader (M8.0, T1.9), tested on DR3.

**What Gaia serves.** The archive's DataLink product EPOCH_PHOTOMETRY, serialisation ``DATAMODEL_GAIA``, holds per
field-of-view transit the three bands side by side: one row per transit (DR4, draft data model of June 2026, §11.1;
and DR3's per-source arrays once flattened, ``gaia_archive.flatten_per_source``). Times are
barycentric JD in TCB minus 2 455 197.5, which is our convention exactly (TCB days since 2010.0); fluxes are in e⁻/s,
NaN where a band was rejected or not acquired. The releases differ in names and flags only (``RELEASES``):

    =====================  ==========================  ==========================
    quantity               DR3                         DR4 (draft)
    =====================  ==========================  ==========================
    G time, flux, error    g_transit_time, _flux, …    g_obs_time, g_flux, …
    G CCD count            g_transit_n_obs             g_n_obs
    BP, RP                 bp_obs_time, bp_flux, …     the same
    flags                  photometry_flag_* (25),     transit_acq_flags,
                           variability_flag_*_reject   transit_proc_flags,
                                                       phot_ccd_proc_flags[12],
                                                       xp_ccd_info_flags[2]
    =====================  ==========================  ==========================

**Into exchange rows.** Each transit gives up to three rows (G, BP, RP), each with its own time, ``value`` the flux
(unit ``gaia_flux``), ``error``, ``band``, ``transit_id``, the field of view decoded from it,

    fov = 1 + ((transit_id >> 15) & 3),

and ``flag``, whose bit 0 marks a row unusable (the clean-up drops it) and bits 1–7 carry Gaia's own reasons
(``FLAG_MAP``). A band missing from a transit (NaN time) gives no row. Unusable (bit 0): a flux or error that is NaN
or not positive; G with no CCD observation kept (``g_n_obs = 0``); DR4: BP (RP) not acquired (``transit_acq_flags``
bits 3, 2), or its CCD with no calibration, a failed calibration or an unrecoverable truncation
(``phot_ccd_proc_flags`` bits 3, 5, 13); DR3: the band unavailable or rejected by photometry. The other bits:

    ===  ======================================  ==========================================================
    bit  meaning                                 from
    ===  ======================================  ==========================================================
    1    rejected by Gaia's variability          DR3 variability_flag_<band>_reject (DR4: none)
         processing
    2    window truncated or trimmed             DR4 acq bits 1, 0 (BP, RP), CCD bit 14 (treated)
    3    several sources in the window           DR4 transit_proc_flags bits 0–3 ∈ {1, 2, 3}
    4    cosmetic or attitude problem            DR4 proc bits 11, 12, 13, 15
    5    saturation                              DR4 CCD bit 0 (any CCD of the band), XP info bit 0
    6    satellite event / noisy data            DR4 CCD bit 8; DR3 photometry_flag_noisy_data
    7    colour problem in the image processing  DR4 proc bit 10
    ===  ======================================  ==========================================================

DR4's four flag columns are required, of their documented widths, with no masked value (``dr4_flag_columns``): a
renamed or masked flag column raises rather than reading as "no problem". The file records its release
(``gaia_release``) and photometric system ("Gaia DR4" for DR4, whose zero points are not yet filled in, so that any
conversion to magnitudes or janskys raises until they are; ``photometric_systems.GAIA_DR4``).

**The astrometric field's window** (2026-12-10). DR4 rows also carry ``af_window``, the transit's AF window field,

    af_window = (transit_acq_flags >> 4) & 7        (bits 4–6: the window's type and size),

the same on the transit's G, BP and RP rows (an extra row column: the clean-up and the clean files keep it, and
``LightCurveFile.extra_columns`` returns it). Bit 4 is set for the fainter window class, which takes over across
G ≈ 12.7–13.1, where transits read in it are 1.0–1.7 ppt fainter than the star's others (study 124, DR4 book
"What the hot cut leaves"); the noise model takes it as a known regressor. DR3 rows have no such column.

These bits are kept, not acted on: the clean-up drops bit 0 only, and the likelihood's outlier component absorbs the
rest. Which of them to cut is a choice for the purity study (T1.6), on real data.

**The scan angle.** DR4's epoch photometry has no ψ; ``attach_scan_angles`` joins each transit (time, field of view)
to DR4's ``commanded_scan_law`` (``observations.scan_law``) and adds ``psi``, east of ecliptic north as the simulator
draws it. A DR4 exchange file is refused without it (``write_exchange_file``), since the blend columns and the
encoder's inputs need it.

**Sources.** ``sources_from_gaia`` takes gaia_source's (and the astrophysical parameters') columns to the /sources
table: position, mean G, BP − RP, parallax, and, where given, L and T_eff with their errors.

**A raw batch to a clean file.** ``clean_file_from_batch`` chains the above for one batch of
``gaia_archive.fetch_raw_epochs`` (task ``epochs-to-clean``): the batch's columns, its rows, the listed stars, ψ, an
exchange file (node-local, validated), the clean-up, a clean file with all three bands and the batch's provenance.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``release``         —           "DR3" or "DR4": which names and flags (``RELEASES``)
``transit_id``      —           Gaia's transit identifier: OBMT, field of view, CCD row, AF1 pixel
``FLAG_MAP``        —           Gaia's reasons onto our flag bits 1–7 (table above)
``CCD``             —           the 12 entries of phot_ccd_proc_flags: SM, AF1–AF9, BP, RP
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; the DR4 draft data
model (June 2026), §11.1 ``epoch_photometry``; the DR3 documentation, §20.7.1.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import file_schema as fs

BANDS = ("G", "BP", "RP")
CCD = {"SM": 0, **{f"AF{i}": i for i in range(1, 10)}, "BP": 10, "RP": 11}
CCD_OF_BAND = {"G": list(range(0, 10)), "BP": [10], "RP": [11]}
RELEASES = {
    "DR3": {"G": ("g_transit_time", "g_transit_flux", "g_transit_flux_error"), "g_n_obs": "g_transit_n_obs",
            "BP": ("bp_obs_time", "bp_flux", "bp_flux_error"), "RP": ("rp_obs_time", "rp_flux", "rp_flux_error")},
    "DR4": {"G": ("g_obs_time", "g_flux", "g_flux_error"), "g_n_obs": "g_n_obs",
            "BP": ("bp_obs_time", "bp_flux", "bp_flux_error"), "RP": ("rp_obs_time", "rp_flux", "rp_flux_error")},
}
DR4_FLAG_COLUMNS = {"transit_acq_flags": 1, "transit_proc_flags": 1, "phot_ccd_proc_flags": 12, "xp_ccd_info_flags": 2}
MASKED = -1                          # ``as_columns``' fill for a masked integer: a flag of unknown state
AF_WINDOW_SHIFT, AF_WINDOW_MASK = 4, 0b111   # transit_acq_flags bits 4–6: the AF window's type and size (``af_window``)
FLAG_MAP = {"variability": 1, "truncated": 2, "multiple_source": 3, "cosmetic_or_attitude": 4, "saturated": 5,
            "satellite_or_noisy": 6, "colour": 7}
PHOTOMETRIC_SYSTEMS = {"DR3": "Gaia DR3", "DR4": "Gaia DR4"}    # DR4's zero points not yet filled in: conversions raise
PRODUCER = "gaia_asteroseismology.observations.gaia_epochs"


def fov_of(transit_id) -> np.ndarray:
    """The field of view (1 preceding, 2 following) encoded in Gaia's transit_id."""
    return (1 + ((np.asarray(transit_id, np.int64) >> 15) & 3)).astype(np.int8)


def _bit(x, k) -> np.ndarray:
    return ((np.asarray(x, np.int64) >> k) & 1).astype(bool)


def _ccd_any(ccd, band: str, k: int) -> np.ndarray:
    """phot_ccd_proc_flags (n, 12): bit k set on any CCD of the band."""
    ccd = np.asarray(ccd, np.int64)
    return np.any((ccd[:, CCD_OF_BAND[band]] >> k) & 1, axis=1).astype(bool)


def dr4_flag_columns(cols: Mapping, n: int) -> dict:
    """The four DR4 flag columns, each required, of its expected width and with no masked value: a missing, misshapen
    or masked flag column raises (a flag read as zero would pass bad rows as good; register row A1)."""
    out = {}
    for name, width in DR4_FLAG_COLUMNS.items():
        if name not in cols:
            raise KeyError(f"DR4 epoch photometry without {name!r}: the data model changed? (the reader needs every "
                           f"flag column; design/dr4_assumptions.md A1)")
        a = np.asarray(cols[name], np.int64)
        if a.size != n * width:
            raise ValueError(f"{name} has {a.size} values for {n} transits, expected {width} each")
        a = a.reshape(n, width) if width > 1 else a.reshape(n)
        if np.any(a == MASKED):
            raise ValueError(f"{name}: {int(np.sum(np.any(a.reshape(n, -1) == MASKED, axis=1)))} transits with a "
                             f"masked flag (state unknown; design/dr4_assumptions.md A2)")
        out[name] = a
    return out


def _flags_dr4(cols: Mapping, band: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(unusable, reasons) of one band's rows, DR4 (module docstring)."""
    zero = np.zeros(n, bool)
    f = dr4_flag_columns(cols, n)
    acq, proc, ccd, xp = (f[k] for k in ("transit_acq_flags", "transit_proc_flags", "phot_ccd_proc_flags",
                                         "xp_ccd_info_flags"))
    unusable = zero.copy()
    if band == "G":
        unusable |= np.asarray(cols[RELEASES["DR4"]["g_n_obs"]], float) == 0
    else:
        unusable |= _bit(acq, 3 if band == "BP" else 2)
        unusable |= _ccd_any(ccd, band, 3) | _ccd_any(ccd, band, 5) | _ccd_any(ccd, band, 13)
    reasons = np.zeros(n, np.uint16)
    ipd = proc & 0xF
    truncated = (_bit(acq, 1 if band == "BP" else 0) if band != "G" else zero) | _ccd_any(ccd, band, 14)
    saturated = _ccd_any(ccd, band, 0) | (((xp[:, 0 if band == "BP" else 1] & 1).astype(bool)) if band != "G" else zero)
    for key, hit in (("truncated", truncated), ("multiple_source", np.isin(ipd, (1, 2, 3))),
                     ("cosmetic_or_attitude", _bit(proc, 11) | _bit(proc, 12) | _bit(proc, 13) | _bit(proc, 15)),
                     ("saturated", saturated), ("satellite_or_noisy", _ccd_any(ccd, band, 8)),
                     ("colour", _bit(proc, 10))):
        reasons |= (hit.astype(np.uint16) << FLAG_MAP[key])
    return unusable, reasons


def _flags_dr3(cols: Mapping, band: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(unusable, reasons) of one band's rows, DR3 (module docstring)."""
    def flag(name):
        return np.asarray(cols.get(name, np.zeros(n)), bool)
    b = band.lower()
    unusable = np.zeros(n, bool)
    if band == "G":
        if RELEASES["DR3"]["g_n_obs"] in cols:
            unusable |= np.asarray(cols[RELEASES["DR3"]["g_n_obs"]], float) <= 0      # masked (MASKED, −1) as before: unusable
    else:
        unusable |= flag(f"photometry_flag_{b}_unavailable") | flag(f"photometry_flag_{b}_reject")
    reasons = (flag(f"variability_flag_{b}_reject").astype(np.uint16) << FLAG_MAP["variability"])
    reasons |= (flag("photometry_flag_noisy_data").astype(np.uint16) << FLAG_MAP["satellite_or_noisy"])
    return unusable, reasons


def epoch_rows(cols: Mapping, release: str = "DR4", source_id=None) -> dict:
    """Exchange rows (``file_schema``'s /lightcurves columns) from one-row-per-transit epoch photometry ``cols``
    (name → array; a 2-D array for the CCD flags). ``source_id``: a scalar for a table without the column (DR3's
    standard serialisation)."""
    if release not in RELEASES:
        raise ValueError(f"release must be one of {sorted(RELEASES)}")
    names = RELEASES[release]
    n = len(np.asarray(cols[names["G"][0]]))
    if "source_id" not in cols and source_id is None:
        raise ValueError("no source_id column: pass source_id")
    sid = np.asarray(cols["source_id"], np.int64) if "source_id" in cols else np.full(n, source_id, np.int64)
    tid = np.asarray(cols["transit_id"], np.int64)
    out = {k: [] for k in ("source_id", "time", "value", "error", "band", "transit_id", "fov", "flag")}
    flags = _flags_dr4 if release == "DR4" else _flags_dr3
    window = None
    if release == "DR4":                                       # the transit's AF window field, on all its rows
        acq = dr4_flag_columns(cols, n)["transit_acq_flags"]
        window = ((acq >> AF_WINDOW_SHIFT) & AF_WINDOW_MASK).astype(np.int8)
        out["af_window"] = []
    for band in BANDS:
        t, f, e = (np.asarray(cols[c], float) for c in names[band])
        present = np.isfinite(t)
        unusable, reasons = flags(cols, band, n)
        unusable = unusable | ~np.isfinite(f) | ~np.isfinite(e) | (f <= 0) | (e <= 0)
        flag = reasons | unusable.astype(np.uint16) * fs.FLAG_UNUSABLE
        for key, v in (("source_id", sid), ("time", t), ("value", np.where(np.isfinite(f), f, 0.0)),
                       ("error", np.where(np.isfinite(e), e, 0.0)), ("band", np.full(n, fs.BAND_CODES[band], np.int8)),
                       ("transit_id", tid), ("fov", fov_of(tid)), ("flag", flag.astype(np.uint16))):
            out[key].append(np.asarray(v)[present])
        if window is not None:
            out["af_window"].append(window[present])
    return {k: np.concatenate(v) for k, v in out.items()}


def sources_from_gaia(cols: Mapping) -> dict:
    """The /sources table from gaia_source's columns (and, if given, FLAME's L and GSP-Phot's T_eff): one row per
    star, in the order given."""
    out = {"source_id": np.asarray(cols["source_id"], np.int64), "ra": np.asarray(cols["ra"], float),
           "dec": np.asarray(cols["dec"], float)}
    for ours, theirs in (("G", "phot_g_mean_mag"), ("bp_rp", "bp_rp"), ("parallax", "parallax"),
                         ("parallax_error", "parallax_error"), ("L", "lum_flame"), ("Teff", "teff_gspphot")):
        if theirs in cols:
            out[ours] = np.asarray(cols[theirs], float)
    for ours, lo, hi in (("L_error", "lum_flame_lower", "lum_flame_upper"),
                         ("Teff_error", "teff_gspphot_lower", "teff_gspphot_upper")):
        if lo in cols and hi in cols:
            out[ours] = 0.5 * (np.asarray(cols[hi], float) - np.asarray(cols[lo], float))
    return out


def as_columns(table) -> dict:
    """An astropy table (read from VOTable, ECSV or FITS) as name → plain array, masked values to NaN (floats),
    ``MASKED`` (integers: a flag of unknown state, which the DR4 reader refuses) or False (booleans)."""
    out = {}
    for name in table.colnames:
        col = np.ma.asarray(table[name])
        if col.dtype.kind in "ui":
            if not np.ma.is_masked(col):
                out[name] = np.asarray(col.data)
                continue
            col = col.astype(np.int64)                    # room for MASKED in an unsigned flag column
        fill = np.nan if col.dtype.kind == "f" else (False if col.dtype.kind == "b" else MASKED)
        out[name] = np.asarray(np.ma.filled(col, fill))
    return out


def read_epoch_file(path, release: str = "DR4", source_id=None) -> dict:
    """One epoch-photometry file as DataLink serves it (VOTable, FITS or ECSV, by suffix) to exchange rows."""
    from astropy.table import Table
    path = Path(path)
    fmt = {".xml": "votable", ".vot": "votable", ".fits": "fits", ".ecsv": "ascii.ecsv"}.get(path.suffix.lower())
    table = Table.read(path, format=fmt) if fmt else Table.read(path)
    return epoch_rows(as_columns(table), release, source_id)


def attach_scan_angles(rows: Mapping, sources: Mapping, scan_law) -> dict:
    """The rows with ``psi``, each transit's scan angle from DR4's ``commanded_scan_law`` (``scan_law``, an
    ``observations.scan_law.ScanLaw``), at its star's position in ``sources`` (ra, dec): the simulator's convention, east
    of ecliptic north. Raises for a row whose star is missing from ``sources`` or off the scan circle."""
    from ..coordinates import radec_to_ecliptic_unit_vector
    sid = np.asarray(sources["source_id"], np.int64)
    order = np.argsort(sid)
    rsid = np.asarray(rows["source_id"], np.int64)
    pos = np.searchsorted(sid[order], rsid)
    found = (pos < sid.size) & (sid[order][np.minimum(pos, sid.size - 1)] == rsid)
    if not np.all(found):
        raise KeyError(f"{int(np.sum(~found))} rows of stars missing from the sources table")
    idx = order[pos]
    u = radec_to_ecliptic_unit_vector(np.asarray(sources["ra"], float)[idx], np.asarray(sources["dec"], float)[idx])
    return {**rows, "psi": scan_law.scan_angles(rows["time"], rows["fov"], u)}


def write_exchange_file(path, sources: Mapping, rows: Mapping, release: str = "DR4",
                        allow_no_scan_angle: bool = False) -> Path:
    """An exchange light-curve file (schema v1) of these sources and rows: time already TCB days since 2010.0, value
    and error in gaia_flux; stars without rows are kept in /sources (the clean-up reports them). DR4 rows need ``psi``
    (``attach_scan_angles``): without it the likelihood drops its blend columns and the encoder reads ψ = 0, so a DR4
    file without it raises unless ``allow_no_scan_angle`` (design/dr4_assumptions.md A9)."""
    from .hdf5_files import write_tables
    if release not in PHOTOMETRIC_SYSTEMS:
        raise ValueError(f"release must be one of {sorted(PHOTOMETRIC_SYSTEMS)}")
    if release == "DR4" and "psi" not in rows and not allow_no_scan_angle:
        raise ValueError("DR4 rows without psi: join DR4's commanded_scan_law first (attach_scan_angles), or pass "
                         "allow_no_scan_angle=True (no blend columns; design/dr4_assumptions.md A9)")
    attrs = {"file_kind": "lightcurves", "schema_version": fs.SCHEMA_VERSION, "unit": "gaia_flux",
             "photometric_system": PHOTOMETRIC_SYSTEMS[release], "gaia_release": release, "time_scale": "TCB",
             "time_reference_jd": fs.TIME_REFERENCE_JD, "producer": f"{PRODUCER} (Gaia {release})",
             "layout": "exchange"}
    return write_tables(path, attrs, {"/sources": dict(sources), "/lightcurves": dict(rows)})


def clean_file_from_batch(batch, sources: Mapping, scan_law, out, release: str = "DR4",
                          drop_common_windows: bool = True) -> dict:
    """One raw batch (``gaia_archive.fetch_raw_epochs``'s zip, or the Gaia mirror's ``.npz``: ``asked``, ``no_epochs``
    and the epoch columns under an ``e_`` prefix, ``tasks.dr4_mirror``) as a clean light-curve file ``out``: the batch's stars that
    are in ``sources`` (gaia_source's columns, e.g. the star list; a star asked for but not in it is left out), all
    three bands, ψ joined from ``scan_law`` (``attach_scan_angles``), written as an exchange file in a node-local
    temporary directory, read back (validated and cleaned: ``hdf5_files.read_lightcurves``) and written in the clean
    layout under a temporary name, then renamed. The header records the batch (name, sha256) and the scan law's
    metadata. DR4's transits inside the instrument's common windows (``common_dimming.in_common_windows``: times when many
stars dim, or scatter bright, at once, unmarked by DR4's flags; register row C7) are dropped and counted
(``in_common_windows``) unless ``drop_common_windows`` is False; the header records the version dropped
(``common_windows``: ``common_dimming.CURRENT_WINDOWS``, or ``kept``; T1.28 R5). A batch with no listed star that has epochs writes no file (``clean_file`` None). No cut: T1's domain needs the encoder's ŝ_G, which needs the fitted instrument (``amortized.domain``).
    Returns the counts."""
    import tempfile

    from .gaia_archive import batch_manifest, read_epoch_batch
    from .hdf5_files import read_lightcurves, sha256, write_clean
    batch, out = Path(batch), Path(out)
    if batch.suffix == ".npz":                                 # the Gaia mirror's batch (``tasks.dr4_mirror``)
        with np.load(batch, allow_pickle=False) as f:
            asked = np.asarray(f["asked"], np.int64)
            manifest = {"no_epochs": [int(i) for i in f["no_epochs"]]}
            epoch_cols = {k[2:]: f[k] for k in f.files if k.startswith("e_")}
    else:
        manifest = batch_manifest(batch)
        asked = np.asarray([i for call in manifest["calls"] for i in call], np.int64)
        epoch_cols = None
    sid = np.asarray(sources["source_id"], np.int64)
    keep = np.isin(sid, asked)
    src = sources_from_gaia({k: np.asarray(v)[keep] for k, v in sources.items()})
    counts = {"batch": batch.name, "asked": int(asked.size), "listed": int(keep.sum()),
              "no_epochs": len(manifest["no_epochs"])}
    cols = read_epoch_batch(batch) if epoch_cols is None else epoch_cols
    rows = epoch_rows(cols, release) if cols and len(cols.get("source_id", ())) else {"source_id": np.zeros(0, np.int64)}
    listed = np.isin(rows["source_id"], src["source_id"])
    if not listed.any():                                       # no listed star with epochs: no file (it would be empty)
        return {**counts, "stars": 0, "clean_file": None}
    # transits outside the scan law's sampled range (the mission's first and last minutes, between the law's
    # 10-minute samples, 2026-12-02): dropped and counted, never given an extrapolated angle
    in_law = np.asarray(scan_law.covers(rows["time"], rows["fov"]), bool) if hasattr(scan_law, "covers") else \
        np.ones(len(rows["source_id"]), bool)
    counts["outside_scan_law"] = int(np.sum(listed & ~in_law))
    listed &= in_law
    from .common_dimming import CURRENT_WINDOWS, KEPT
    windows = CURRENT_WINDOWS if release == "DR4" and drop_common_windows else KEPT
    if windows != KEPT:                                        # the instrument's common windows (2026-12-03)
        from .common_dimming import in_common_windows
        common = in_common_windows(rows["time"], windows)
        counts["in_common_windows"] = int(np.sum(listed & common))
        listed &= ~common
    if not listed.any():
        return {**counts, "stars": 0, "clean_file": None}
    rows = attach_scan_angles({k: v[listed] for k, v in rows.items()}, src, scan_law)
    with tempfile.TemporaryDirectory() as tmp:                 # node-local: never ceph for the intermediate
        lcf = read_lightcurves(write_exchange_file(Path(tmp) / "exchange.h5", src, rows, release))
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.h5")
    write_clean(part, lcf, producer=f"{PRODUCER} (Gaia {release}, raw batch)",
                provenance={"raw_batch": batch.name, "raw_batch_sha256": sha256(batch),
                            "scan_law": repr(sorted(getattr(scan_law, "meta", {}).items())),
                            "common_windows": windows})
    part.replace(out)
    band = lcf.lightcurves.band
    return {**counts, "stars": len(lcf.lightcurves), "clean_file": out.name, "common_windows": windows,
            "emptied": int(lcf.cleaning.emptied_source_id.size), "rows_dropped": int(lcf.cleaning.dropped_row.size),
            **{f"rows_{b}": int(np.sum(band == fs.BAND_CODES[b])) for b in BANDS}}

