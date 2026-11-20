"""Tests for observations/ photometry: bands, the Gaia DR3 system, and every unit conversion."""
import itertools

import numpy as np
import pytest

from gaia_asteroseismology.observations import GAIA_DR3, Band, PhotometricSystem, Unit, convert
from gaia_asteroseismology.observations import unit_conversions as uc

RNG = np.random.default_rng(2026)
N = 500
BANDS = RNG.integers(0, 3, N)                       # mixed G / BP / RP codes
FLUX = 10 ** RNG.uniform(1, 7, N)                   # 10 to 10⁷ e⁻/s (G ≈ 25 to 8)
FLUX_ERR = FLUX * 10 ** RNG.uniform(-4, -1.5, N)    # 0.01% to 3%
F_REF = 0.9 * FLUX                                  # any per-row reference works


# ---------------------------------------------------------------- bands and systems
@pytest.mark.parametrize("value", [Band.BP, 1, np.int8(1), "BP", "bp", " Bp "])
def test_band_parse(value):
    assert Band.parse(value) is Band.BP


def test_band_parse_rejects_unknown():
    with pytest.raises(ValueError):
        Band.parse("V")
    with pytest.raises(ValueError):
        Band.parse(5)


def test_dr3_zero_points_match_documentation():
    # Gaia DR3 documentation §5.4.1, Table 5.4
    assert dict(GAIA_DR3.zero_point_vega) == {Band.G: 25.6874, Band.BP: 25.3385, Band.RP: 24.7479}
    assert dict(GAIA_DR3.zero_point_ab) == {Band.G: 25.8010, Band.BP: 25.3540, Band.RP: 25.1040}


def test_zero_point_lookup_scalar_and_array():
    assert GAIA_DR3.zero_point("RP", "ab") == 25.1040
    zp = GAIA_DR3.zero_point(np.array([0, 2, 1, 0]))
    assert np.array_equal(zp, [25.6874, 24.7479, 25.3385, 25.6874])
    with pytest.raises(ValueError):
        GAIA_DR3.zero_point(Band.G, "johnson")


def test_system_requires_every_band():
    with pytest.raises(ValueError, match="every band"):
        PhotometricSystem("bad", {Band.G: 1.0}, {Band.G: 0.0}, {Band.G: 1.0}, {Band.G: 0.0},
                          {Band.G: 600.0}, "test")


def test_system_is_read_only():
    with pytest.raises(TypeError):
        GAIA_DR3.zero_point_vega[Band.G] = 0.0


# ---------------------------------------------------------------- round trips
@pytest.mark.parametrize("a, b", list(itertools.permutations(Unit, 2)))
def test_round_trip_every_pair_of_units(a, b):
    v, e = convert(FLUX, FLUX_ERR, Unit.gaia_flux, a, BANDS, f_ref=F_REF)
    v2, e2 = convert(v, e, a, b, BANDS, f_ref=F_REF)
    v3, e3 = convert(v2, e2, b, a, BANDS, f_ref=F_REF)
    assert np.allclose(v3, v, rtol=1e-12, atol=1e-12)
    assert np.allclose(e3, e, rtol=1e-12, atol=1e-15)


def test_round_trip_back_to_flux_is_exact_for_values():
    for unit in Unit:
        v, e = convert(FLUX, FLUX_ERR, Unit.gaia_flux, unit, BANDS, f_ref=F_REF)
        f, fe = convert(v, e, unit, Unit.gaia_flux, BANDS, f_ref=F_REF)
        assert np.allclose(f, FLUX, rtol=1e-12) and np.allclose(fe, FLUX_ERR, rtol=1e-12)


def test_errors_may_be_omitted():
    v, e = convert(FLUX, None, Unit.gaia_flux, Unit.vega_mag, BANDS)
    assert e is None and np.all(np.isfinite(v))


def test_relative_flux_needs_reference():
    with pytest.raises(ValueError, match="f_ref"):
        convert(FLUX, None, Unit.gaia_flux, Unit.relative_flux, Band.G)


@pytest.mark.parametrize("unit", list(Unit))
def test_unit_accepts_file_strings(unit):
    v, _ = convert(FLUX[:3], None, "gaia_flux", unit.value, Band.G, f_ref=1.0)
    assert v.shape == (3,)


# ---------------------------------------------------------------- physics of each conversion
def test_vega_to_ab_offset_is_zero_point_difference():
    for band in Band:
        m_vega, _ = convert(FLUX, None, Unit.gaia_flux, Unit.vega_mag, band)
        m_ab, _ = convert(FLUX, None, Unit.gaia_flux, Unit.ab_mag, band)
        expected = GAIA_DR3.zero_point_ab[band] - GAIA_DR3.zero_point_vega[band]
        assert np.allclose(m_ab - m_vega, expected, rtol=0, atol=1e-12)


def test_unit_flux_has_zero_point_magnitude():
    assert uc.flux_to_magnitude(1.0, 25.6874) == pytest.approx(25.6874)


def test_jansky_against_astropy():
    import astropy.units as u
    m_ab = np.array([0.0, 8.9, 15.0, 21.3])
    ours = uc.ab_magnitude_to_jansky(m_ab)
    theirs = (m_ab * u.ABmag).to(u.Jy).value
    assert np.allclose(ours, theirs, rtol=1e-12)
    assert uc.ab_magnitude_to_jansky(0.0) == pytest.approx(3630.78, abs=0.01)   # not 3631


def test_jansky_path_agrees_with_ab_magnitude_path():
    for band in Band:
        f_nu, _ = convert(FLUX, None, Unit.gaia_flux, Unit.flux_density_jy, band)
        m_ab, _ = convert(FLUX, None, Unit.gaia_flux, Unit.ab_mag, band)
        assert np.allclose(f_nu, uc.ab_magnitude_to_jansky(m_ab), rtol=1e-12)


def test_non_positive_flux():
    flux = np.array([-50.0, 0.0, 100.0])
    m, me = convert(flux, np.full(3, 10.0), Unit.gaia_flux, Unit.vega_mag, Band.G)
    assert np.isnan(m[:2]).all() and np.isnan(me[:2]).all() and np.isfinite(m[2])
    f_nu, _ = convert(flux, None, Unit.gaia_flux, Unit.flux_density_jy, Band.G)
    assert np.all(np.isfinite(f_nu)) and f_nu[0] < 0      # linear units stay defined
    y, _ = convert(flux, None, Unit.gaia_flux, Unit.relative_flux, Band.G, f_ref=100.0)
    assert np.allclose(y, [-1.5, -1.0, 0.0])


def test_magnitude_error_is_first_order():
    flux, sig = 1e4, 10.0                                  # σ_F / F = 1e-3
    me = uc.flux_error_to_magnitude_error(flux, sig)
    finite_diff = 0.5 * (uc.flux_to_magnitude(flux - sig, 0) - uc.flux_to_magnitude(flux + sig, 0))
    assert me == pytest.approx(finite_diff, rel=1e-5)


def test_magnitude_error_accuracy_flag():
    ok = uc.magnitude_error_is_accurate(np.array([100.0, 100.0, -5.0]), np.array([5.0, 20.0, 1.0]))
    assert ok.tolist() == [True, False, False]


def test_reference_flux_is_weighted_median():
    assert uc.reference_flux([1.0, 2.0, 100.0]) == 2.0
    # A very precise point dominates the weighted median.
    assert uc.reference_flux([1.0, 2.0, 100.0], [10.0, 10.0, 0.01]) == pytest.approx(100.0, rel=1e-5)
    assert uc.reference_flux([1.0, np.nan, 3.0, 2.0]) == 2.0


def test_reference_flux_with_equal_errors_is_the_median():
    rng = np.random.default_rng(3)
    for n in (5, 6, 51, 52):
        f = rng.normal(1000.0, 5.0, n)
        assert uc.reference_flux(f, np.full(n, 2.0)) == pytest.approx(np.median(f), rel=1e-14)


def test_reference_flux_is_continuous_at_a_near_tie():
    """E1 (2026-11-13): errors 1e-15 apart must not move F_ref by the gap between two rows."""
    f = np.array([990.0, 1000.0, 1000.26, 1010.0])
    e = np.array([1.0, 1.0, 1.0, 1.0])
    base = uc.reference_flux(f, e)
    for k in range(4):
        for s in (-1, 1):
            nudged = e.copy()
            nudged[k] *= 1 + s * 1e-15
            assert abs(uc.reference_flux(f, nudged) - base) < 1e-9


def test_reference_flux_ignores_one_wild_outlier():
    f = np.r_[np.full(49, 1000.0) + np.linspace(-1, 1, 49), 10_000.0]
    assert uc.reference_flux(f, np.ones(50)) == pytest.approx(1000.0, abs=0.1)


# ---------------------------------------------------------------- real Gaia DR3 epoch photometry
DR3_SAMPLE = __import__("pathlib").Path(__file__).parent / "data" / "dr3_epoch_photometry_sample.ecsv"


@pytest.mark.skipif(not DR3_SAMPLE.exists(),
                    reason="fixture missing: run tests/data/fetch_dr3_epoch_sample.py")
def test_reproduces_dr3_archive_magnitudes():
    """Our flux → Vega magnitude must match the magnitudes the Gaia archive publishes."""
    from astropy.table import Table
    tab = Table.read(DR3_SAMPLE, format="ascii.ecsv")        # DATAMODEL_STANDARD: one row per transit, three bands
    n_checked = 0
    for band, flux_col, mag_col in ((Band.G, "g_transit_flux", "g_transit_mag"), (Band.BP, "bp_flux", "bp_mag"),
                                    (Band.RP, "rp_flux", "rp_mag")):
        flux, mag = np.asarray(tab[flux_col], float), np.asarray(tab[mag_col], float)
        ok = np.isfinite(flux) & (flux > 0) & np.isfinite(mag)
        ours, _ = convert(flux[ok], None, Unit.gaia_flux, Unit.vega_mag, np.full(ok.sum(), int(band)))
        assert np.max(np.abs(ours - mag[ok])) < 1e-4
        n_checked += int(ok.sum())
    assert n_checked > 100


DR3_MEAN = __import__("pathlib").Path(__file__).parent / "data" / "dr3_mean_photometry_sample.ecsv"


@pytest.mark.parametrize("band, flux_col, mag_col", [
    (Band.G, "phot_g_mean_flux", "phot_g_mean_mag"),
    (Band.BP, "phot_bp_mean_flux", "phot_bp_mean_mag"),
    (Band.RP, "phot_rp_mean_flux", "phot_rp_mean_mag"),
])
def test_reproduces_dr3_archive_mean_magnitudes(band, flux_col, mag_col):
    """Flux → Vega magnitude matches gaia_source to < 1e-4 mag (M1.4b).

    The residual is a constant offset per band (|offset| ≤ 5e-5): the archive uses
    full-precision zero points, the documentation table rounds them to 4 decimals.
    """
    from astropy.table import Table
    tab = Table.read(DR3_MEAN, format="ascii.ecsv")
    flux = np.ma.filled(tab[flux_col].astype(float), np.nan)
    mag = np.ma.filled(tab[mag_col].astype(float), np.nan)
    ok = np.isfinite(flux) & (flux > 0) & np.isfinite(mag)
    assert ok.sum() >= 15
    ours, _ = convert(flux[ok], None, Unit.gaia_flux, Unit.vega_mag, band)
    diff = ours - mag[ok]
    assert np.max(np.abs(diff)) < 1e-4
    assert np.std(diff) < 5e-6          # constant offset: zero-point rounding, not the formula
