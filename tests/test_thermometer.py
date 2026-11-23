"""``stars.thermometer`` on the staged MARCS grid (skipped without it): injection and recovery with the model's own
noise (photometry, floors, the parallax) gives unit pulls and an honest (ℓ, τ) covariance; a map's prior tightens T_eff;
a missing band is left out; the empirical scale moves MARCS's BP − K_s onto Mucciarelli et al.'s where calibrated."""
import numpy as np
import pytest

from gaia_asteroseismology.stars import synthetic_photometry as sp_mod

DR3 = {"photometric_system": "Gaia DR3", "zero_point_applied": True}

GRID = sp_mod.default_grid_dir()
pytestmark = pytest.mark.skipif(not (GRID.exists() and any(GRID.glob("STcolors_*Rv3.1*.dat"))),
                                reason="the MARCS grid is not staged in data/bc_marcs")
ERRS = {"G": 0.003, "BP": 0.005, "RP": 0.004, "J": 0.025, "H": 0.03, "Ks": 0.025}


@pytest.fixture(scope="module")
def model():
    from gaia_asteroseismology.stars import thermometer as th
    return th.PhotometricModel(sp_mod.SyntheticPhotometry())


def draw(th, model, rng, prior_sd=None):
    T, A, ell, plx, s_plx = rng.uniform(3500, 5000), rng.uniform(0, 2.5), rng.uniform(2.5, 3.6), 0.4, 0.02
    floors = th.FLOORS_COOL if T < th.COOL else th.FLOORS
    mags = th.synthetic_star(model, T, A, ell, plx, errs={b: np.hypot(ERRS[b], floors[b]) for b in ERRS}, rng=rng)
    prior = th.ExtinctionPrior() if prior_sd is None else th.ExtinctionPrior(max(0.0, A + prior_sd * rng.normal()),
                                                                             prior_sd)
    return T, A, ell, th.fit_star(model, mags, ERRS, plx + s_plx * rng.normal(), s_plx, prior=prior, **DR3)


@pytest.mark.slow
def test_injection_and_recovery_is_calibrated(model):
    from gaia_asteroseismology.stars import thermometer as th
    rng = np.random.default_rng(3)
    pulls, maha = [], []
    for _ in range(60):
        T, A, ell, f = draw(th, model, rng, prior_sd=0.15)
        z = np.array([f.ell - ell, f.tau - np.log10(T)])
        maha.append(z @ np.linalg.solve(f.cov, z))
        pulls.append(((f.teff - T) / f.teff_sd, (f.a0 - A) / f.a0_sd))
        assert np.all(np.isfinite(f.cov)) and f.n_bands == 6
    pulls = np.array(pulls)
    assert np.all(np.abs(pulls.mean(axis=0)) < 0.35) and np.all(np.abs(pulls.std(axis=0) - 1) < 0.3)
    assert 1.5 < np.mean(maha) < 2.7


def test_a_map_prior_tightens_the_temperature(model):
    from gaia_asteroseismology.stars import thermometer as th
    mags = th.synthetic_star(model, 4500, 1.0, 3.0, 0.4)
    flat = th.fit_star(model, mags, ERRS, 0.4, 0.02, **DR3)
    mapped = th.fit_star(model, mags, ERRS, 0.4, 0.02, prior=th.ExtinctionPrior(1.0, 0.1), **DR3)
    assert mapped.teff_sd < 0.6 * flat.teff_sd and abs(mapped.teff - 4500) < 3 * mapped.teff_sd


def test_a_missing_band_is_left_out(model):
    from gaia_asteroseismology.stars import thermometer as th
    mags = th.synthetic_star(model, 4000, 0.5, 3.2, 0.4)
    mags["H"] = np.nan
    f = th.fit_star(model, mags, ERRS, 0.4, 0.02, **DR3)
    assert f.n_bands == 5 and np.isfinite(f.ell)


def test_the_empirical_scale_is_applied_where_calibrated(model):
    from gaia_asteroseismology.stars import colour_temperature as ct
    from gaia_asteroseismology.stars import thermometer as th
    i = int(np.argmin(np.abs(model.teff - 4500)))
    t = model.tables(1.25, 0.0)
    marcs_free = t["BP"][i, 0] - t["Ks"][i, 0]                               # BC_BP − δ_BP − BC_Ks, A₀ = 0
    target = ct.colour_of_teff(ct.GIANTS["BP-Ks"], 4500.0, 0.0)
    assert abs(-marcs_free - target) < 1e-6                                 # (BP − K_s)₀ = BC_Ks − BC_BP + δ_BP
    assert np.all(model.delta("BP", 1.25, 0.0)[model.teff < 3500] == 0.0) and np.all(th.VARIABILITY["G"] == 0.0)



def test_the_thermometer_refuses_other_passbands_and_an_unstated_zero_point():
    from gaia_asteroseismology.stars import thermometer as th
    with pytest.raises(ValueError, match="Gaia DR4"):
        th.check_inputs("Gaia DR4", True)
    with pytest.raises(ValueError, match="zero point"):
        th.check_inputs("Gaia DR3", False)
    th.check_inputs("Gaia DR3", True)
