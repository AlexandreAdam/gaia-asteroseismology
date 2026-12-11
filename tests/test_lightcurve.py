"""Tests for lightcurve.py: validation, unit conversion, band selection, flags."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import Band, Epochs, Unit
from gaia_asteroseismology.observations.lightcurve import LightCurve

RNG = np.random.default_rng(5)
N_TRANSIT = 30
MEAN_FLUX = {Band.G: 1.0e5, Band.BP: 4.0e4, Band.RP: 7.0e4}


def make_lc(unit=Unit.gaia_flux):
    """30 transits × 3 bands; BP/RP a few seconds after G; one shared transit id per transit."""
    t0 = np.sort(RNG.uniform(1700, 2700, N_TRANSIT))
    t = np.concatenate([t0, t0 + 3e-5, t0 + 6e-5])
    band = np.repeat([0, 1, 2], N_TRANSIT)
    tid = np.tile(np.arange(N_TRANSIT) * 1000 + 17, 3)
    mean = np.array([MEAN_FLUX[Band(b)] for b in band])
    flux = mean * (1 + 0.05 * np.sin(2 * np.pi * t / 120.0)) + RNG.normal(0, 0.002, t.size) * mean
    err = 0.002 * mean
    flag = np.zeros(t.size, np.uint16)
    flag[[3, 40]] = 0b01
    flag[70] = 0b10
    lc = LightCurve.from_arrays(4295806720, t, flux, err, band, Unit.gaia_flux,
                                fov=np.tile(RNG.integers(1, 3, N_TRANSIT), 3), transit_id=tid, flag=flag)
    return lc if unit is Unit.gaia_flux else lc.to(unit)


# ---------------------------------------------------------------- construction and validation
def test_from_arrays_sorts_rows_by_time():
    lc = make_lc()
    assert lc.n == 3 * N_TRANSIT and np.all(np.diff(lc.t) >= 0)
    assert lc.bands == (Band.G, Band.BP, Band.RP)
    # identity survives sorting: each transit id appears once per band
    for b in Band:
        assert np.unique(lc.in_band(b).transit_id).size == N_TRANSIT


def test_single_band_shortcut_and_default_ids():
    lc = LightCurve.from_arrays(1, [3.0, 1.0, 2.0], [10.0, 11.0, 12.0], [1.0, 1.0, 1.0], band="RP")
    assert lc.bands == (Band.RP,) and lc.unit is Unit.gaia_flux
    assert lc.transit_id.tolist() == [0, 1, 2]
    assert lc.value.tolist() == [11.0, 12.0, 10.0]


def test_immutable():
    lc = make_lc()
    with pytest.raises(ValueError):
        lc.value[0] = 0.0
    with pytest.raises(AttributeError):
        lc.unit = Unit.vega_mag
    with pytest.raises(TypeError):
        lc.to(Unit.relative_flux).f_ref[Band.G] = 1.0


def _base(**over):
    kw = dict(source_id=1, epochs=Epochs([0.0, 1.0]), value=[1.0, 2.0], error=[0.1, 0.1],
              band=[0, 0], unit=Unit.gaia_flux)
    kw.update(over)
    return kw


@pytest.mark.parametrize("over, err, msg", [
    (dict(source_id=1.0), TypeError, "integer"),
    (dict(epochs=[0.0, 1.0]), TypeError, "Epochs"),
    (dict(value=[1.0]), ValueError, "value has shape"),
    (dict(error=[0.1, -0.1]), ValueError, "non-negative"),
    (dict(band=[0, 3]), ValueError, "band codes"),
    (dict(transit_id=[5, 5]), ValueError, "unique"),
    (dict(flag=[0]), ValueError, "flag has shape"),
    (dict(unit="furlongs"), ValueError, "furlongs"),
    (dict(unit=Unit.relative_flux), ValueError, "needs f_ref"),
    (dict(f_ref={"G": -1.0}), ValueError, "positive"),
])
def test_validation(over, err, msg):
    with pytest.raises(err, match=msg):
        LightCurve(**_base(**over))


def test_same_transit_in_two_bands_is_allowed():
    lc = LightCurve(**_base(band=[0, 1], transit_id=[5, 5]))
    assert lc.bands == (Band.G, Band.BP)


def test_nan_values_are_kept():
    # a magnitude of a negative-flux transit is NaN; the row must survive
    lc = LightCurve(**_base(value=[np.nan, 15.0], unit=Unit.vega_mag))
    assert np.isnan(lc.value[0])


# ---------------------------------------------------------------- units
@pytest.mark.parametrize("unit", list(Unit))
def test_round_trip_through_every_unit(unit):
    lc = make_lc()
    back = lc.to(unit).to(Unit.gaia_flux)
    assert np.allclose(back.value, lc.value, rtol=1e-12)
    assert np.allclose(back.error, lc.error, rtol=1e-12)
    assert np.array_equal(back.transit_id, lc.transit_id) and back.source_id == lc.source_id


def test_relative_flux_defaults_to_weighted_median_per_band():
    rel = make_lc().to(Unit.relative_flux)
    assert set(rel.f_ref) == {Band.G, Band.BP, Band.RP}
    for b in Band:
        assert rel.f_ref[b] == pytest.approx(MEAN_FLUX[b], rel=0.05)
        assert abs(np.median(rel.in_band(b).value)) < 0.01


def test_relative_flux_keeps_reference_through_other_units():
    rel = make_lc().to(Unit.relative_flux, f_ref={"G": 1e5, "BP": 4e4, "RP": 7e4})
    again = rel.to(Unit.ab_mag).to(Unit.relative_flux)
    assert dict(again.f_ref) == {Band.G: 1e5, Band.BP: 4e4, Band.RP: 7e4}
    assert np.allclose(again.value, rel.value, rtol=1e-10, atol=1e-12)


def test_magnitudes_use_each_rows_band():
    lc = make_lc()
    mag = lc.to(Unit.vega_mag)
    # A G and an RP row with equal flux differ by ZP_G − ZP_RP.
    g, rp = mag.in_band("G"), mag.in_band("RP")
    from gaia_asteroseismology.observations import GAIA_DR3
    fg, frp = lc.in_band("G").value[0], lc.in_band("RP").value[0]
    assert g.value[0] == pytest.approx(-2.5 * np.log10(fg) + GAIA_DR3.zero_point_vega[Band.G])
    assert rp.value[0] == pytest.approx(-2.5 * np.log10(frp) + GAIA_DR3.zero_point_vega[Band.RP])


def test_flux_from_any_stored_unit():
    lc = make_lc()
    f, fe = lc.to(Unit.flux_density_jy).flux()
    assert np.allclose(f, lc.value, rtol=1e-12) and np.allclose(fe, lc.error, rtol=1e-12)


# ---------------------------------------------------------------- selections
def test_in_band_view():
    lc = make_lc()
    bp = lc.in_band("bp")
    assert bp.n == N_TRANSIT and bp.bands == (Band.BP,)
    assert np.all(np.diff(bp.t) >= 0) and bp.epochs.fov.shape == (N_TRANSIT,)
    assert bp.in_band(Band.G).n == 0


def test_without_flags():
    lc = make_lc()
    assert lc.without_flags().n == lc.n - 3
    assert lc.without_flags(0b10).n == lc.n - 1
    assert lc.without_flags(0b01).n == lc.n - 2
    # flagged rows are still in the original: nothing is deleted
    assert np.count_nonzero(lc.flag) == 3


def test_the_af_window_follows_the_rows():
    """``Epochs.window`` (DR4's AF window field per row) survives sorting, band selection and the unit change, and a
    set of light curves keeps it."""
    from dataclasses import replace

    from gaia_asteroseismology.observations.lightcurve import LightCurve
    from gaia_asteroseismology.observations.lightcurve_set import LightCurveSet
    lc = LightCurve.from_arrays(5, [3.0, 1.0, 2.0, 4.0], [100.0, 101.0, 99.0, 100.0], [1.0] * 4, band=[0, 1, 0, 0],
                                window=[1, 0, 0, -1], transit_id=[0, 1, 2, 3])
    assert lc.epochs.window.tolist() == [0, 0, 1, -1]
    assert lc.in_band("G").epochs.window.tolist() == [0, 1, -1]
    assert lc.to("relative_flux").epochs.window.tolist() == [0, 0, 1, -1]
    s = LightCurveSet.from_lightcurves([lc, replace(lc.in_band("G"), source_id=7)])
    assert s[1].epochs.window.tolist() == [0, 1, -1] and s.take([1, 0])[1].epochs.window.tolist() == [0, 0, 1, -1]
    plain = LightCurve.from_arrays(6, [1.0, 2.0], [1.0, 1.0], [0.1, 0.1])
    assert plain.epochs.window is None and LightCurveSet.from_lightcurves([lc, plain]).window is None
