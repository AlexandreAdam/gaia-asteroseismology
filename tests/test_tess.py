"""TESS for a list of Gaia sources (``observations.tess``; study 116), offline: the archives replaced by fakes, light
curves written to temporary FITS files, a synthetic eclipsing binary for the period."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from gaia_asteroseismology.observations import tess


def test_the_tic_match_keeps_the_nearest_and_checks_the_gaia_id():
    def query(coord, radius):
        assert abs(radius.value - tess.TIC_RADIUS) < 1e-12
        if coord.ra.deg > 50:
            return Table({"ID": [], "dstArcSec": []})
        return Table({"ID": ["11", "12"], "ra": [10.0, 10.0], "dec": [0.0, 0.0], "Tmag": [11.0, 15.0],
                      "GAIA": ["4000000000000000123", "99"], "contratio": [0.05, 0.0], "dstArcSec": [0.3, 3.0]})
    out = tess.tic_match([4000000000000000123, 7], [10.0, 60.0], [0.0, 0.0], query=query)
    assert out["source_id"].tolist() == [4000000000000000123]               # the second has no TIC entry
    assert out["ID"].tolist() == [11] and out["confirmed"].tolist() == [True] and out["contratio"][0] == 0.05


def test_one_light_curve_a_sector_the_preferred_pipeline():
    obs = {"obsid": np.array([1, 2, 3, 4, 5]), "provenance_name": np.array(["QLP", "TESS-SPOC", "QLP", "SPOC", "X"]),
           "sequence_number": np.array([12, 12, 13, 14, 15])}
    kept = tess.choose_products(obs)
    assert kept["obsid"].tolist() == [2, 3, 4]                              # S12 TESS-SPOC, S13 QLP, S14 SPOC; X dropped


def _write(path, t, flux, quality, sector, flux_col):
    cols = [fits.Column(name="TIME", format="D", array=t), fits.Column(name=flux_col, format="E", array=flux),
            fits.Column(name=flux_col + "_ERR", format="E", array=np.full(t.size, 1e-3 * np.nanmedian(flux))),
            fits.Column(name="QUALITY", format="J", array=quality)]
    head = fits.Header({"SECTOR": sector})
    fits.HDUList([fits.PrimaryHDU(header=head), fits.BinTableHDU.from_columns(cols)]).writeto(path)


def test_a_light_curve_is_read_normalised_detrended_and_its_bad_points_dropped(tmp_path):
    t = np.linspace(1500.0, 1527.0, 2000)
    flux = 1e4 * (1 + 0.01 * (t - t[0]) / 27)                               # a slow 1 % trend
    flux[100] = np.nan
    quality = np.zeros(t.size, int)
    quality[200] = 128
    path = tmp_path / "hlsp_qlp_tess_ffi_s0012-0000000000000011_tess_v01_llc.fits"
    _write(path, t, flux, quality, 12, "KSPSAP_FLUX")
    lc = tess.read_light_curve(path)
    assert lc["provenance"] == "QLP" and lc["sector"] == 12 and lc["t"].size == t.size - 2
    assert np.max(np.abs(lc["y"])) < 1e-3                                   # the trend gone
    assert np.allclose(lc["err"], 1e-3, rtol=0.05)


def _eclipsing(period, t0, duration, depth, sector_starts, rng):
    sectors = []
    for k, s in enumerate(sector_starts):
        t = np.arange(s, s + 25.0, 10 / 1440)                               # 10-minute cadence
        phase = ((t - t0) / period + 0.5) % 1 - 0.5
        y = np.where(np.abs(phase * period) < duration / 2, -depth, 0.0) + 1e-3 * rng.standard_normal(t.size)
        sectors.append({"t": t, "y": y, "err": np.full(t.size, 1e-3), "sector": k, "provenance": "QLP"})
    return sectors


@pytest.mark.parametrize("period", [2.37, 8.14])
def test_the_period_is_found_from_sectors_years_apart(period):
    sectors = _eclipsing(period, 1501.3, 0.2, 0.05, (1500.0, 1850.0, 2600.0), np.random.default_rng(1))
    r = tess.tess_period(sectors)
    assert r["detected"] and r["sectors"] == 3
    assert abs(r["period"] - period) / period < 1e-3


def test_no_eclipse_no_detection():
    rng = np.random.default_rng(2)
    t = np.arange(1500.0, 1525.0, 10 / 1440)
    sectors = [{"t": t, "y": 1e-3 * rng.standard_normal(t.size), "err": np.full(t.size, 1e-3)}]
    assert not tess.tess_period(sectors)["detected"]
