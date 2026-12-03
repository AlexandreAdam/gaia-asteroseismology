"""``stars.thermometer`` on the staged MARCS grid (skipped without it): injection and recovery with the model's own
noise (photometry, floors, the parallax) gives unit pulls and an honest (ℓ, τ) covariance; a map's prior tightens T_eff;
a missing band is left out; a giant above the grid's lowest log g raises ``OffGrid``; the empirical scale moves MARCS's BP − K_s onto Mucciarelli et al.'s where calibrated."""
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
    floors = {b: float(v) for b, v in th.floors(T).items()}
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


def test_the_metallicity_is_propagated_to_first_order(model):
    """(ℓ, τ, [Fe/H]) with the measured metallicity: unbiased at the true [Fe/H]; the 3 × 3 covariance agrees with the
    slow route (fits on Gauss–Hermite nodes of the measurement, their moments) to 10 %; a wrong solar assumption cools
    a metal-poor giant, by J times the offset to within a third over 0.6 dex."""
    from gaia_asteroseismology.stars import thermometer as th
    T, A, ell, plx, feh = 4100.0, 0.8, 3.0, 0.4, -0.6
    mags = th.synthetic_star(model, T, A, ell, plx, feh=feh)
    f = th.fit_star_metallicity(model, mags, ERRS, plx, 0.02, feh=feh, feh_err=0.15, **DR3)
    assert np.allclose(f.cov, f.cov.T) and np.all(np.linalg.eigvalsh(f.cov) > 0)
    assert np.isclose(f.cov[2, 2], 0.15**2) and abs(f.mean[1] - np.log10(T)) < 3 * np.sqrt(f.cov[1, 1])
    x, w = np.polynomial.hermite_e.hermegauss(7)
    w = w / w.sum()
    pts = []
    for xi in x:
        g = th.fit_star(model, mags, ERRS, plx, 0.02, feh=feh + 0.15 * xi, **DR3)
        pts.append((g.ell, g.tau, feh + 0.15 * xi, g.cov))
    mu = np.sum([wi * np.array(p[:3]) for wi, p in zip(w, pts, strict=True)], axis=0)
    slow = np.sum([wi * (np.outer(np.array(p[:3]) - mu, np.array(p[:3]) - mu)) for wi, p in zip(w, pts, strict=True)],
                  axis=0)
    slow[:2, :2] += np.sum([wi * p[3] for wi, p in zip(w, pts, strict=True)], axis=0)
    assert np.allclose(f.mean, mu, atol=2e-3)
    assert np.allclose(np.sqrt(np.diag(f.cov)), np.sqrt(np.diag(slow)), rtol=0.1)
    solar = th.fit_star(model, mags, ERRS, plx, 0.02, feh=0.0, **DR3)
    shift = solar.tau - f.fit.tau                      # the linear estimate holds within an error, not across 0.6 dex
    assert shift < 0 and abs(shift - f.jacobian[1] * (0.0 - feh)) < 0.35 * abs(shift)
    with pytest.raises(ValueError):
        th.fit_star_metallicity(model, mags, ERRS, plx, 0.02, feh=np.nan, feh_err=0.1, **DR3)
    print("J (ell, tau) per dex:", f.jacobian, "dT/d[Fe/H] [K/dex]:", T * np.log(10) * f.jacobian[1])


def test_a_giant_beyond_the_grid_is_off_grid_not_nan(model):
    from gaia_asteroseismology.stars import thermometer as th
    mags = {"G": 11.5, "BP": 13.6, "RP": 10.2, "J": 7.8, "H": 6.9, "Ks": 6.5}     # red, at 20 kpc: log L ≈ 5
    assert th.fit_star(model, mags, ERRS, 0.05, 0.01, feh=0.0, **DR3).logg == -0.5   # solar: a few models remain
    with pytest.raises(th.OffGrid):                                                   # [Fe/H] = −1: none (2026-12-02)
        th.fit_star(model, mags, ERRS, 0.05, 0.01, feh=-1.0, **DR3)


def test_the_table_cache_drops_the_least_recently_used(model, monkeypatch):
    from gaia_asteroseismology.stars import thermometer as th
    monkeypatch.setattr(th, "TABLE_CACHE", 3)
    model._cache.clear()
    first = model.tables(1.0, 0.0)
    model.tables(1.25, 0.0)
    model.tables(1.5, 0.0)
    assert model.tables(1.0, 0.0) is first                 # used again: now the most recent
    model.tables(1.75, 0.0)                                # drops (1.25, 0), not (1.0, 0)
    assert len(model._cache) == 3 and (1.25, 0.0) not in model._cache and model.tables(1.0, 0.0) is first
    model._cache.clear()


def test_the_floors_change_continuously_with_temperature():
    """The floors (``floors``) go from FLOORS_COOL to FLOORS over FLOOR_RAMP with no jump: a jump makes every posterior
    jump at that temperature (study 117: the old step at 3 800 K)."""
    from gaia_asteroseismology.stars import thermometer as th
    t = np.arange(3000.0, 5600.0, 1.0)
    f = th.floors(t)
    for b in th.BANDS:
        assert np.max(np.abs(np.diff(f[b]))) < 1e-3
        assert f[b][0] == th.FLOORS_COOL[b] and f[b][-1] == th.FLOORS[b]


def test_the_restored_term_is_a_constant_when_the_widths_are(model):
    """With the same σ_x at every T (floors held fixed), −Σ log σ_x only shifts the log posterior by a constant: the
    old code was right there and wrong only where the floors depend on T."""
    from gaia_asteroseismology.stars import thermometer as th
    tables = model.tables(1.0, 0.0)
    mags = {b: 10.0 - tables[b][80, 30] for b in th.BANDS}
    errs = {b: 0.01 for b in th.BANDS}
    flat = {b: np.full(model.teff.size, th.FLOORS[b]) for b in th.BANDS}
    var2 = {b: 0.0 for b in th.BANDS}
    a, _, _ = th._posterior(model, tables, mags, errs, flat, var2, th.ExtinctionPrior())
    b, _, _ = th._posterior(model, tables, mags, errs, flat, var2, th.ExtinctionPrior(), normalise=False)
    d = (a - b)[np.isfinite(a)]
    assert np.ptp(d) < 1e-9


def test_no_temperature_collects_stars(model):
    """Simulated giants spread evenly over 3 650–3 950 K, scattered at the model's own floors, come back spread evenly:
    the share fitted below 3 800 K is the true one within the noise, and no star truly above 3 830 K is fitted below
    3 790 K (the old code took one in eight across; study 117)."""
    from gaia_asteroseismology.stars import thermometer as th
    rng = np.random.default_rng(17)
    tab = model.tables(1.0, -0.2)
    ia = int(np.argmin(abs(model.a0 - 0.3)))
    c, plx = th.MBOL_SUN - 2.5 * 2.6 + 10.0, 1.0
    t_true = rng.uniform(3650, 3950, 200)
    fitted = []
    for t in t_true:
        i = int(np.argmin(abs(model.teff - t)))
        f = {b: float(v) for b, v in th.floors(t).items()}
        mags = {b: c - tab[b][i, ia] + rng.normal(0, f[b]) for b in th.BANDS}
        fit = th.fit_star(model, mags, {b: 0.005 for b in th.BANDS}, plx, 0.02 * plx, th.ExtinctionPrior(0.3, 0.1),
                          feh=-0.2, **DR3)
        fitted.append(fit.teff)
    fitted = np.array(fitted)
    assert abs(np.mean(fitted < 3800) - np.mean(t_true < 3800)) < 0.08
    assert not np.any((t_true > 3830) & (fitted < 3790))
