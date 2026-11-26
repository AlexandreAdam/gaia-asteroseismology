"""Simulated stars written as Gaia DR4 will serve them: fake DR4 epoch photometry and gaia_source (T1.9, E7).

The DR4 reader (``observations.gaia_epochs``) and the dress rehearsal at DR4's scale (E7) need files with DR4's exact
layout before DR4 exists. This module writes our simulated stars in it: the DataLink product EPOCH_PHOTOMETRY in the
``DATAMODEL_GAIA`` serialisation of the draft data model (June 2026, §11.1), one row per field-of-view transit with
the three bands side by side, and a gaia_source-like table of the stars.

**The transits.** The simulator's exchange rows (``validation.self_challenge.draw_challenge``) carry, per star and
transit, a G, a BP and an RP row with their own times. Each (source_id, transit) becomes one row: ``g_obs_time``,
``g_flux``, ``g_flux_error``, ``g_flux_over_error``, ``g_mag`` and ``g_n_obs`` (9 AF CCDs), and the same for BP and RP
(``bp_obs_time`` …); magnitudes from the DR3 zero points (DR4's are not yet published); fluxes float32 and times
float64, as the draft's types. ``transit_id`` encodes, as Gaia's does,

    transit_id = (⌊OBMT / 204 800 ns⌋ << 17) | ((fov − 1) << 15) | (row << 12) | pixel,

OBMT from the time (a fixed offset: only its order and uniqueness matter), the field of view from the simulator, the
CCD row (1–7) and the AF1 pixel (1–1966) random, so that ``observations.gaia_epochs.fov_of`` recovers the field of view.

**The flags.** A row the simulator marks unusable (flag bit 0), or whose flux or error is not positive (Gaia rejects
those as unphysical), becomes what DR4 would show: G with ``g_n_obs = 0`` and
a NaN flux; BP or RP with a NaN flux and "no window acquired" (``transit_acq_flags`` bit 3 for BP, 2 for RP).
``transit_acq_flags`` bit 13 is always set (the draft: "always set"); the other flags are zero (the simulator's
outliers are values, not flags: real data flag only some of theirs). ``phot_ccd_proc_flags`` (12 per row) and
``xp_ccd_info_flags`` (2 per row) are present, as arrays.

**The scan law.** ``commanded_scan_law_columns`` writes DR4's ``commanded_scan_law`` table (draft §5.2) from the
simulator's scanning law, so that the reader's join (``observations.gaia_epochs.attach_scan_angles``) gives simulated
DR4 files the ψ the simulator drew.

**The sources.** ``gaia_source_columns`` gives the gaia_source names: source_id, ra, dec, phot_g_mean_mag, bp_rp, and
FLAME's lum_flame and GSP-Phot's teff_gspphot for L and T_eff.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``OBMT_OFFSET``     —           days added to the time before encoding OBMT (keeps it positive)
``G_N_OBS``         —           AF CCDs in a nominal G transit (9)
``SOLUTION_ID``     —           a fixed solution identifier marking the files as simulated
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; the DR4 draft data
model (June 2026), §11.1 ``epoch_photometry``.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..observations.file_schema import BAND_CODES, FLAG_UNUSABLE
from ..observations.photometric_systems import GAIA_DR3, Band

OBMT_OFFSET = 1000.0          # days
G_N_OBS = 9
SOLUTION_ID = 4_999_999_999_999_999   # marks simulated files
NS_PER_UNIT = 204_800


def encode_transit_id(time, fov, rng) -> np.ndarray:
    """Gaia-like transit_id from the time [TCB d since 2010.0] and the field of view (module docstring)."""
    obmt = np.floor((np.asarray(time, float) + OBMT_OFFSET) * 86400e9 / NS_PER_UNIT).astype(np.int64)
    row = rng.integers(1, 8, len(obmt)).astype(np.int64)
    pixel = rng.integers(1, 1967, len(obmt)).astype(np.int64)
    return (obmt << 17) | ((np.asarray(fov, np.int64) - 1) << 15) | (row << 12) | pixel


def dr4_epoch_columns(rows: Mapping, rng) -> dict:
    """DR4's epoch_photometry columns (one row per transit) from simulated exchange rows (module docstring)."""
    sid = np.asarray(rows["source_id"], np.int64)
    tr = np.asarray(rows["transit_id"], np.int64)
    band = np.asarray(rows["band"], int)
    keys, transit = np.unique(np.stack([sid, tr], axis=1), axis=0, return_inverse=True)
    transit = transit.ravel()
    n = len(keys)
    out: dict = {"solution_id": np.full(n, SOLUTION_ID, np.int64), "source_id": keys[:, 0]}
    g_time = np.full(n, np.nan)
    fov = np.ones(n, np.int64)
    acq = np.full(n, 1 << 13, np.int16)
    for name, code in BAND_CODES.items():
        b = name.lower()
        sel = band == code
        time, flux, err = (np.full(n, np.nan) for _ in range(3))
        k = transit[sel]
        time[k] = np.asarray(rows["time"], float)[sel]
        value, error = np.asarray(rows["value"], float)[sel], np.asarray(rows["error"], float)[sel]
        unusable = (np.asarray(rows["flag"], int)[sel] & FLAG_UNUSABLE).astype(bool) | (value <= 0) | (error <= 0)
        flux[k] = np.where(unusable, np.nan, value)
        err[k] = np.where(unusable, np.nan, error)
        fov[k] = np.asarray(rows["fov"], np.int64)[sel]
        zp = GAIA_DR3.zero_point(Band(code))
        with np.errstate(invalid="ignore", divide="ignore"):
            mag = zp - 2.5 * np.log10(flux)
            over = flux / err
        prefix = "g" if name == "G" else b
        tcol = "g_obs_time" if name == "G" else f"{b}_obs_time"
        out[tcol] = time
        out[f"{prefix}_flux"] = flux.astype(np.float32)
        out[f"{prefix}_flux_error"] = err.astype(np.float32)
        out[f"{prefix}_flux_over_error"] = over.astype(np.float32)
        out[f"{prefix}_mag"] = mag.astype(np.float32)
        if name == "G":
            g_time = time
            n_obs = np.full(n, G_N_OBS, np.int32)
            n_obs[k[unusable]] = 0
            out["g_n_obs"] = n_obs
        else:
            missing = np.ones(n, bool)
            missing[k] = unusable
            acq |= (missing.astype(np.int16) << (3 if name == "BP" else 2))
    ref_time = np.where(np.isfinite(g_time), g_time, np.nanmin(np.stack([out["bp_obs_time"], out["rp_obs_time"]]), 0))
    out["transit_id"] = encode_transit_id(ref_time, fov, rng)
    out["transit_acq_flags"] = acq
    out["transit_proc_flags"] = np.zeros(n, np.int16)
    out["phot_ccd_proc_flags"] = np.zeros((n, 12), np.int16)
    out["xp_ccd_info_flags"] = np.zeros((n, 2), np.uint8)       # VOTable's byte is unsigned
    order = ["solution_id", "source_id", "transit_id", "g_n_obs", "g_obs_time", "g_flux", "g_flux_error",
             "g_flux_over_error", "g_mag", "bp_obs_time", "bp_flux", "bp_flux_error", "bp_flux_over_error", "bp_mag",
             "rp_obs_time", "rp_flux", "rp_flux_error", "rp_flux_over_error", "rp_mag", "transit_acq_flags",
             "transit_proc_flags", "phot_ccd_proc_flags", "xp_ccd_info_flags"]
    return {name: out[name] for name in order}


def gaia_source_columns(sources: Mapping) -> dict:
    """gaia_source's names for the simulated stars' table (module docstring)."""
    out = {"source_id": np.asarray(sources["source_id"], np.int64), "ra": np.asarray(sources["ra"], float),
           "dec": np.asarray(sources["dec"], float)}
    for theirs, ours in (("phot_g_mean_mag", "G"), ("bp_rp", "bp_rp"), ("lum_flame", "L"), ("teff_gspphot", "Teff"),
                         ("parallax", "parallax"), ("parallax_error", "parallax_error")):
        if ours in sources:
            out[theirs] = np.asarray(sources[ours], float)
    return out


def commanded_scan_law_columns(scanning_law, times) -> dict:
    """DR4's ``commanded_scan_law`` columns (draft §5.2) at ``times`` from the simulator's scanning law (a
    ``nominal_scanning_law.NominalScanningLaw``), so that simulated DR4 files carry ψ the way DR4 will
    (``observations.scan_law``). Field f's centre at spin phase Ω ± Γ/2 in the scan plane (f = 1: +, as the law's
    transits), moving along ẑ × f̂; its scan angle east of equatorial north; light time ignored, as the law does
    (``bjd_fov1 = bjd_fov2 = jd_time``)."""
    from ..coordinates import OBLIQUITY_DEG
    from ..observations.scan_law import EQUATORIAL_POLE, _north_east
    t = np.asarray(times, float)
    sl = scanning_law

    def at(v):
        return np.stack([np.interp(t, sl.t, v[:, k]) for k in range(3)], -1)
    z = at(sl.z)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    a = at(sl.a)
    a -= np.sum(a * z, -1, keepdims=True) * z
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.cross(z, a)
    omega = np.interp(t, sl.t, sl.Omega)
    half = np.deg2rad(sl.basic_angle_deg) / 2
    eps = np.deg2rad(OBLIQUITY_DEG)
    out = {"solution_id": np.full(t.size, SOLUTION_ID, np.int64), "jd_time": t}
    for f, phase in ((1, omega + half), (2, omega - half)):
        fhat = np.cos(phase)[:, None] * a + np.sin(phase)[:, None] * b
        d = np.cross(z, fhat)
        north, east = _north_east(fhat, EQUATORIAL_POLE)
        x, y, w = fhat[:, 0], np.cos(eps) * fhat[:, 1] - np.sin(eps) * fhat[:, 2], \
            np.sin(eps) * fhat[:, 1] + np.cos(eps) * fhat[:, 2]
        out[f"bjd_fov{f}"] = t
        out[f"ra_fov{f}"] = np.rad2deg(np.arctan2(y, x)) % 360.0
        out[f"dec_fov{f}"] = np.rad2deg(np.arcsin(np.clip(w, -1, 1)))
        out[f"scan_angle_fov{f}"] = np.rad2deg(np.arctan2(np.sum(d * east, -1), np.sum(d * north, -1))) % 360.0
    return out


def write_votable(path, columns: Mapping) -> Path:
    """A VOTable (DataLink's default serialisation), array columns kept as arrays."""
    from astropy.table import Table
    path = Path(path)
    Table({k: np.asarray(v) for k, v in columns.items()}).write(path, format="votable", overwrite=True)
    return path
