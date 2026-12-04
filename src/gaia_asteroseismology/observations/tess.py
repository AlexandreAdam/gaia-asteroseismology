"""TESS for a list of Gaia sources: their TESS Input Catalog entries, the TESS eclipsing-binary catalogue, their
full-frame-image light curves, and an eclipse period from them. Used for study 110's shortlisted eclipse candidates
(study 116).

**The TIC by position** (MAST's catalogue service, ``astroquery.mast.Catalogs``): the TIC v8.2 within ``TIC_RADIUS``
of each source's DR3 position (epoch 2016.0; the TIC's positions are at 2000.0, so the radius covers 16 years of proper
motion), the nearest kept, with its TESS magnitude, its Gaia DR2 identifier (``GAIA``; the match is ``confirmed`` when it
is the source's own, as for most sources DR2, DR3 and DR4 share) and ``contratio``, the flux of neighbours inside a
TESS aperture over the star's own (an eclipse's depth reads 1 + contratio times shallower where a light curve is not
corrected for it).

**The TESS eclipsing-binary catalogue** (Prša et al. 2022, VizieR ``J/ApJS/258/16``: the EBs in TESS's first two years
of 2-minute data, with periods), by position at VizieR, Harvard's mirror first, as ``known_variables.vsx_query``.

**The light curves** (MAST, ``astroquery.mast.Observations``): by TIC id, every sector's light curve from the SPOC
2-minute pipeline, TESS-SPOC's or QLP's full-frame-image pipelines, one per sector, in that order of preference
(``PROVENANCE``). Each read (``read_light_curve``) as

    t      TIME, BTJD = BJD_TDB − 2 457 000 [d]
    y      flux / median − 1, the flux PDCSAP_FLUX (SPOC, TESS-SPOC) or KSPSAP_FLUX (QLP), QUALITY = 0 and finite only,
           less its running median over ``DETREND_DAYS`` (slow trends out; eclipses of hours kept)

**K2** (``k2_light_curves``): the K2 mission's long-cadence light curves (30 minutes, a campaign of ~80 days) within
``TIC_RADIUS`` of a position, from MAST, for the stars that fell on K2's detectors.

Gaia's times are TCB, TESS's TDB: they differ by ~20 s in these years, nothing at the scale of an eclipse.

**The period** (``tess_period``): each sector binned to ``BIN_DAYS`` (10 minutes: eclipses of hours kept), the
box-shaped eclipse search (BLS, astropy) on each sector alone over a common grid of periods, ``P_MIN``–``P_MAX``; the sectors' log-likelihood gains summed at each period, each sector keeping its own
phase (sectors months or years apart cannot fix a common phase without their own aliases), the best summed period
kept; then one search over all sectors at once within ``REFINE`` of it, on a grid fine enough for their whole span
(a box drifting by a third of itself a step), for a phase common to all. The eclipse's
signal-to-noise is its depth over the depth's error; ``DETECTED`` or more is a detection. An eclipsing binary whose two
eclipses are alike is found at half its period: the comparison with Gaia's allowed periods tries P, 2P and P/2.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t           TESS time, BTJD = BJD_TDB − 2 457 000 [d]
``y``               y           relative flux, detrended
``contratio``       —           neighbours' flux over the star's in a TESS aperture (TIC)
``period``          P           the eclipse period [d]
``snr``             —           the eclipse depth over its error
``TIC_RADIUS``      —           the TIC cone's radius [arcsec]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A72, "The eclipse candidates".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import gaia_archive

TIC_RADIUS = 5.0
TIC_COLUMNS = ("ID", "ra", "dec", "Tmag", "GAIA", "contratio", "dstArcSec")
EB_CATALOGUE = "J/ApJS/258/16"
PROVENANCE = ("SPOC", "TESS-SPOC", "QLP")           # preferred first, one light curve a sector
FLUX = {"SPOC": "PDCSAP_FLUX", "TESS-SPOC": "PDCSAP_FLUX", "QLP": "KSPSAP_FLUX"}
DETREND_DAYS = 2.0
P_MIN, P_MAX = 0.5, 15.0                             # d: a period TESS sees twice in a sector, at most ~13.5 d
DURATIONS = (0.04, 0.08, 0.16, 0.3, 0.45)            # trial eclipse durations [d]
REFINE = 0.01                                        # the refining search's half-width, a fraction of P
BIN_DAYS = 10 / 1440                                 # the light curves binned to 10 minutes before the search
DETECTED = 10.0                                      # eclipse depth over its error


def tic_match(source_id, ra, dec, radius: float = TIC_RADIUS, query=None) -> dict:
    """The nearest TIC entry within ``radius`` arcsec of each (ra, dec), as plain arrays with the source's id
    (``source_id``) and ``confirmed`` (the TIC's Gaia DR2 id is the source's own); sources with none are left out."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    if query is None:
        from astroquery.mast import Catalogs

        def query(coord, r):
            return Catalogs.query_region(coord, radius=r, catalog="TIC")
    rows = []
    for sid, a, d in zip(np.asarray(source_id, np.int64), np.asarray(ra, float), np.asarray(dec, float),
                         strict=True):
        table = query(SkyCoord(a, d, unit="deg"), radius * u.arcsec)
        if table is None or len(table) == 0:
            continue
        found = gaia_archive.as_arrays(table)
        i = int(np.argmin(found["dstArcSec"]))
        row = {k: found[k][i] for k in TIC_COLUMNS if k in found and k not in ("ID", "GAIA")}
        row["ID"] = _integer(table["ID"][i])                     # identifiers as integers, never through a float
        row["GAIA"] = _integer(table["GAIA"][i]) if "GAIA" in table.colnames else -1
        row["source_id"] = int(sid)
        row["confirmed"] = row["GAIA"] == int(sid)
        rows.append(row)
    if not rows:
        return {"source_id": np.zeros(0, np.int64)}
    out = {k: np.array([r.get(k, np.nan) for r in rows]) for k in rows[0]}
    for k in ("source_id", "ID", "GAIA"):
        out[k] = out[k].astype(np.int64)
    return out


def _integer(value) -> int:
    """An identifier (an integer, or its digits as text) as an int; −1 if masked or empty."""
    text = str(value).strip()
    if text in ("", "--", "nan", "None"):
        return -1
    return int(text.split(".")[0])


def eb_catalogue(source_id, ra, dec, server: str, radius: float = TIC_RADIUS) -> dict:
    """The TESS eclipsing-binary catalogue's entries within ``radius`` arcsec (VizieR's multi-position cone search at
    ``server``), each with the source it lies near (``source_id``) and its distance (``angDist``, arcsec)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier
    centres = SkyCoord(np.asarray(ra, float), np.asarray(dec, float), unit="deg")
    found = Vizier(columns=["**"], row_limit=-1, vizier_server=server, timeout=300).query_region(
        centres, radius=radius * u.arcsec, catalog=EB_CATALOGUE)
    if len(found) == 0 or len(found[0]) == 0:
        return {"source_id": np.zeros(0, np.int64), "angDist": np.zeros(0)}
    rows = gaia_archive.as_arrays(found[0])
    at = np.asarray(rows.pop("_q"), int) - 1
    ra_col = next(k for k in rows if k.upper() in ("RAJ2000", "_RAJ2000", "RA_ICRS", "RADEG"))
    de_col = next(k for k in rows if k.upper() in ("DEJ2000", "_DEJ2000", "DE_ICRS", "DEDEG"))
    star = SkyCoord(rows[ra_col], rows[de_col], unit="deg")
    return {"source_id": np.asarray(source_id, np.int64)[at], **rows, "angDist": star.separation(centres[at]).arcsec}


def choose_products(observations: dict) -> dict:
    """One observation a sector, the most preferred ``PROVENANCE`` among those offered: ``observations`` as plain
    arrays with ``provenance_name`` and ``sequence_number`` (the sector), its rows kept and the rest dropped."""
    prov, sector = np.asarray(observations["provenance_name"], str), np.asarray(observations["sequence_number"])
    rank = np.array([PROVENANCE.index(p) if p in PROVENANCE else len(PROVENANCE) for p in prov])
    keep = []
    for s in np.unique(sector):
        rows = np.flatnonzero((sector == s) & (rank < len(PROVENANCE)))
        if rows.size:
            keep.append(rows[np.argmin(rank[rows])])
    keep = np.sort(np.array(keep, int))
    return {k: np.asarray(v)[keep] for k, v in observations.items()}


def download_light_curves(tic: int, directory: Path) -> list[Path]:
    """Every sector's light curve of TIC ``tic`` (``choose_products``) into ``directory``; the files' paths."""
    from astroquery.mast import Observations
    obs = Observations.query_criteria(target_name=str(int(tic)), provenance_name=list(PROVENANCE),
                                      dataproduct_type="timeseries")
    if len(obs) == 0:
        return []
    chosen = choose_products({k: np.asarray(obs[k]) for k in ("obsid", "provenance_name", "sequence_number")})
    products = Observations.get_product_list([str(o) for o in chosen["obsid"]])
    names = np.asarray(products["productFilename"], str)
    light = np.char.endswith(names, "_lc.fits") | np.char.endswith(names, "_llc.fits")
    if not light.any():
        return []
    directory.mkdir(parents=True, exist_ok=True)
    got = Observations.download_products(products[light], download_dir=str(directory), flat=True, verbose=False)
    return [Path(p) for p in np.asarray(got["Local Path"], str)]


def k2_light_curves(ra: float, dec: float, directory: Path, radius: float = TIC_RADIUS) -> list[Path]:
    """K2's long-cadence light curves within ``radius`` arcsec of (ra, dec) into ``directory`` (module docstring); the
    files' paths, none if K2 did not observe there."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Observations
    obs = Observations.query_criteria(coordinates=SkyCoord(ra, dec, unit="deg"), radius=radius * u.arcsec,
                                      obs_collection="K2", dataproduct_type="timeseries")
    if len(obs) == 0:
        return []
    products = Observations.get_product_list(obs)
    names = np.asarray(products["productFilename"], str)
    light = np.char.endswith(names, "llc.fits")
    if not light.any():
        return []
    directory.mkdir(parents=True, exist_ok=True)
    got = Observations.download_products(products[light], download_dir=str(directory), flat=True, verbose=False)
    return [Path(p) for p in np.asarray(got["Local Path"], str)]


def provenance_of(path: Path) -> str:
    """The pipeline that made a light-curve file, from its name."""
    name = Path(path).name.lower()
    if "_qlp_" in name:
        return "QLP"
    if "tess-spoc" in name:
        return "TESS-SPOC"
    return "SPOC"


def running_median(t, y, width: float) -> np.ndarray:
    """y's median within ±width/2 of each t (``t`` sorted)."""
    lo = np.searchsorted(t, t - width / 2)
    hi = np.searchsorted(t, t + width / 2, side="right")
    return np.array([np.median(y[a:b]) for a, b in zip(lo, hi, strict=True)])


def read_light_curve(path: Path, detrend: float = DETREND_DAYS) -> dict:
    """One sector's light curve (module docstring): t [BTJD], y, its error, the sector and the pipeline."""
    from astropy.io import fits
    with fits.open(path) as h:
        d, head = h[1].data, h[0].header
        prov = provenance_of(path)
        col = FLUX[prov] if FLUX[prov] in d.columns.names else "SAP_FLUX"
        err_col = col + "_ERR" if col + "_ERR" in d.columns.names else None
        t, f = np.asarray(d["TIME"], float), np.asarray(d[col], float)
        e = np.asarray(d[err_col], float) if err_col else np.full(t.size, np.nan)
        q = np.asarray(d["QUALITY"], int) if "QUALITY" in d.columns.names else np.zeros(t.size, int)
        sector = int(head.get("SECTOR", -1))
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f, e = t[ok], f[ok], e[ok]
    order = np.argsort(t)
    t, f, e = t[order], f[order], e[order]
    med = np.median(f)
    y, err = f / med - 1, e / med
    if detrend and t.size:
        y = y - running_median(t, y, detrend)
    if not (np.isfinite(err) & (err > 0)).any():
        err = np.full(t.size, max(1.4826 * np.median(np.abs(y - np.median(y))), 1e-6))
    return {"t": t, "y": y, "err": np.where(np.isfinite(err) & (err > 0), err, np.nanmedian(err)), "sector": sector,
            "provenance": prov}


def period_grid(span: float, p_min: float = P_MIN, p_max: float = P_MAX) -> np.ndarray:
    """Trial periods for a light curve ``span`` days long: steps in ln f small enough that the shortest box drifts by a
    third of itself over the span."""
    step = min(DURATIONS) / span / 3
    freq = np.exp(np.arange(np.log(1 / p_max), np.log(1 / p_min), step))
    return np.sort(1 / freq)


def binned(sector: dict, width: float = BIN_DAYS) -> dict:
    """A sector's light curve in bins of ``width`` days: the mean time and flux, the error over √n."""
    t, y, e = sector["t"], sector["y"], sector["err"]
    if t.size == 0:
        return sector
    k = np.floor((t - t[0]) / width).astype(int)
    _, start, n = np.unique(k, return_index=True, return_counts=True)
    w = 1 / e**2
    sw = np.add.reduceat(w, start)
    return {**sector, "t": np.add.reduceat(t * w, start) / sw, "y": np.add.reduceat(y * w, start) / sw,
            "err": 1 / np.sqrt(sw)}


def tess_period(sectors: list[dict]) -> dict:
    """The eclipse period from TESS's sectors (module docstring): each sector binned to ``BIN_DAYS``, the summed
    search, and its refinement over all sectors at once on a grid as fine as their span resolves."""
    from astropy.timeseries import BoxLeastSquares
    sectors = [binned(s) for s in sectors if s["t"].size > 100]
    if not sectors:
        return {"detected": False, "sectors": 0}
    grid = period_grid(max(s["t"].max() - s["t"].min() for s in sectors))
    total = np.zeros(grid.size)
    for s in sectors:
        r = BoxLeastSquares(s["t"], s["y"], s["err"]).power(grid, np.array(DURATIONS), objective="likelihood")
        total += np.asarray(r.log_likelihood)
    p0 = grid[int(np.argmax(total))]
    t = np.concatenate([s["t"] for s in sectors])
    y = np.concatenate([s["y"] for s in sectors])
    e = np.concatenate([s["err"] for s in sectors])
    span = t.max() - t.min()
    n_fine = int(np.clip(6 * REFINE * span / (min(DURATIONS) * p0), 201, 20001))   # a third of a box's drift a step
    fine = np.linspace(p0 * (1 - REFINE), p0 * (1 + REFINE), n_fine)
    bls = BoxLeastSquares(t, y, e)
    r = bls.power(fine, np.array(DURATIONS), objective="likelihood")
    j = int(np.argmax(r.log_likelihood))
    depth, depth_err = float(r.depth[j]), float(r.depth_err[j])
    snr = depth / depth_err if depth_err > 0 else 0.0
    return {"detected": bool(snr >= DETECTED), "period": float(fine[j]), "t0": float(r.transit_time[j]),
            "duration": float(r.duration[j]), "depth": depth, "snr": float(snr), "sectors": len(sectors),
            "grid": grid, "summed_log_likelihood": total}
