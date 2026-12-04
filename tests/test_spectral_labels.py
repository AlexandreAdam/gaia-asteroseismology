"""The spectra's labels as measurements (``stars.spectral_labels``) and the thermometer's T_eff from them
(``thermometer.fit_star(teff_obs=)``): one 30 K error, [M/H]'s inflated with a floor, flagged stars out; T_eff from the
spectra alone (the photometry cannot pull it: a cut), A₀ and ℓ given it, ∂τ/∂φ zero."""
import numpy as np
import pytest

from gaia_asteroseismology.stars import spectral_labels as sl
from gaia_asteroseismology.stars import thermometer as th


def test_measurements_cut_and_calibrate():
    lab = {"rvsxp_teff": np.array([4000.0, 4100.0, np.nan, 4300.0]), "rvsxp_m_h": np.array([-0.1, 0.0, 0.1, 0.2]),
           "rvsxp_m_h_err": np.array([0.01, 0.1, 0.05, 0.05]), "rvsxp_is_contaminated": np.zeros(4, bool),
           "rvsxp_has_spikes": np.array([False, False, False, True])}
    m = sl.measurements(lab)
    assert list(m["usable"]) == [True, True, False, False]
    assert np.allclose(m["teff_sd"][:2], 30.0) and np.allclose(m["mh_sd"][:2], [0.03, 0.12])
    assert np.isnan(m["teff"][3])


@pytest.fixture(scope="module")
def model():
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    return th.PhotometricModel(SyntheticPhotometry())


def test_the_spectra_s_t_eff_is_not_pulled_by_the_photometry(model):
    """Photometry of a 4 100 K star with the spectra saying 4 500 K: v4 reports 4 500 K (the colours are the
    spectra's already); without the labels the colours give ~4 100 K."""
    errs = {b: 0.02 for b in th.BANDS}
    mags = th.synthetic_star(model, 4100.0, 0.6, 2.8, 0.5)
    common = dict(photometric_system="Gaia DR3", zero_point_applied=True)
    v3 = th.fit_star(model, mags, errs, 0.5, 0.01, **common)
    v4 = th.fit_star(model, mags, errs, 0.5, 0.01, teff_obs=4500.0, teff_obs_sd=30.0, **common)
    assert abs(v3.teff - 4100.0) < 200 and abs(v4.teff - 4500.0) < 3 and abs(v4.teff_sd - 30.0) < 2
    assert "teff_from_spectra" in v4.flags
    with pytest.raises(th.OffGrid):
        th.fit_star(model, mags, errs, 0.5, 0.01, teff_obs=6500.0, teff_obs_sd=30.0, **common)


def test_with_the_spectra_s_t_eff_only_l_follows_the_metallicity(model):
    errs = {b: 0.02 for b in th.BANDS}
    mags = th.synthetic_star(model, 3900.0, 0.8, 3.0, 0.4, feh=-0.2)
    r = th.fit_star_metallicity(model, mags, errs, 0.4, 0.01, -0.2, 0.05, photometric_system="Gaia DR3",
                                zero_point_applied=True, teff_obs=3900.0, teff_obs_sd=30.0)
    assert abs(r.jacobian[1]) < 1e-12 and abs(r.cov[1, 2]) < 1e-12 and np.isfinite(r.jacobian[0])
