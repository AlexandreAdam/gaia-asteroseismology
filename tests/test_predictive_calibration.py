"""The held-out check's calibration on real data (``predictive.calibration_pit``) and the cross-validation folds
and the held-out sky (``held_out_sky.held_out_by_sky``, ``fold_by_sky``): the DR4 runbook's D2 rule, added 2026-12-02."""
import json

import numpy as np
import pytest


def _synthetic(n, seed):
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.population_model import default_population
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True)
    s = pop.sample(n, np.random.default_rng(seed))
    truth = ef.truth_theta(pop.hyper, population=pop)
    return pop, s, np.array([truth[k] for k in ef.NAMES])


def _gaussian_cells(mean, cov, half=0.25, n=41):
    """Pieces (x_lo, x_hi, u_lo, u_hi, log mass) of a Gaussian in y = (x, x − u) on a fine (x, u) grid."""
    xs = np.linspace(mean[0] - half, mean[0] + half, n + 1)
    u0 = mean[0] - mean[1]
    us = np.linspace(u0 - half, u0 + half, n + 1)
    xc, uc = np.meshgrid((xs[:-1] + xs[1:]) / 2, (us[:-1] + us[1:]) / 2, indexing="ij")
    d = np.stack([xc - mean[0], (xc - uc) - mean[1]], -1)
    lm = -0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d)
    xi, ui = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.stack([xs[xi], xs[xi + 1], us[ui], us[ui + 1], lm], -1).reshape(-1, 5)


def test_the_likelihood_s_moments_in_each_form():
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    mean = np.array([-1.0, -2.2])
    cov = np.array([[0.02**2, 0.6 * 0.02 * 0.03], [0.6 * 0.02 * 0.03, 0.03**2]])
    rng = np.random.default_rng(0)
    draws = np.concatenate([rng.multivariate_normal(mean, cov, 20_000), np.zeros((20_000, 1))], 1)
    lik = [("cells", _gaussian_cells(mean, cov)), ("draws", draws),
           ("mixture", (np.zeros(2), np.stack([mean - 0.01, mean + 0.01]), np.stack([cov, cov])))]
    data = ef.Survey.from_stars(lik, np.zeros(3), np.zeros(3), np.full(3, np.nan))
    m, c = pr.likelihood_moments(data)
    mix_cov = cov + np.full((2, 2), 1e-4)
    for i, want in enumerate((cov, cov, mix_cov)):
        np.testing.assert_allclose(m[i], mean, atol=1e-3)
        np.testing.assert_allclose(c[i], want, rtol=0.05, atol=2e-6)


@pytest.mark.parametrize("sigma", [0.01, 0.05])
def test_the_measured_numax_s_pit_is_calibrated_under_the_true_law_and_leans_under_a_wrong_one(sigma):
    """No truth: each star's likelihood is its noisy measurement ŷ = y + N(0, σ²). Under the true law PIT^obs is uniform;
    a law offset by 0.1 dex leans; a scatter halved over-disperses it."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    pop, s, th = _synthetic(3000, seed=5)
    rng = np.random.default_rng(6)
    y_hat = s["logy"] + rng.normal(0, sigma, s["logy"].shape)
    comps = [ef.components_from_truth(y, sigma) for y in y_hat]
    data = ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"], s["feh_obs"], pop.feh_error)
    m, c = pr.likelihood_moments(data)
    cov = pr.coverage(pr.calibration_pit(th, data, m, c))
    for level, key in ((0.5, "central50"), (0.9, "central90")):
        np.testing.assert_allclose(cov[key], level, atol=0.035)
    assert max(cov["ks"]) < 0.04
    wrong = th.copy()
    wrong[ef.NAMES.index("f_nu")] += 0.1
    assert pr.coverage(pr.calibration_pit(wrong, data, m, c))["ks"][0] > 0.15


def test_an_overconfident_likelihood_under_covers():
    """The measurement scattered by 0.15 dex, its likelihood claiming 0.05: against the law's ~0.12 dex prediction
    from (ℓ̂, τ̂) the 90 % interval holds about 73 % (the check sees a likelihood's error only where it is comparable to
    the prediction's width)."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    pop, s, th = _synthetic(3000, seed=5)
    y_hat = s["logy"] + np.random.default_rng(6).normal(0, 0.15, s["logy"].shape)
    data = ef.Survey.build([ef.components_from_truth(y, 0.05) for y in y_hat], s["L_obs"], s["T_obs"], s["M_obs"],
                           s["feh_obs"], pop.feh_error)
    m, c = pr.likelihood_moments(data)
    assert pr.coverage(pr.calibration_pit(th, data, m, c))["central90"][0] < 0.8


def test_posterior_predictive_reports_the_calibration_without_a_truth():
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference import predictive as pr
    from gaia_asteroseismology.tasks.rehearsal import calibration_groups
    pop, s, th = _synthetic(60, seed=7)
    comps = [ef.components_from_truth(y, 0.02) for y in s["logy"]]
    data = ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"], s["feh_obs"], pop.feh_error)
    res = pr.posterior_predictive(th, np.full((th.size, th.size), np.nan), data, None, n_theta=0)
    assert "pit" not in res and res["pit_obs"].shape == (60, 2)
    assert np.all(res["informativeness"][:, 0] < 1)                  # 0.02 dex against the law's scatter
    groups = calibration_groups(res, np.linspace(10, 15, 60), s["L_obs"])
    assert {"informative", "all", "g1", "g2", "g3", "ell1", "ell2", "ell3", "sharp"} <= set(groups)
    assert groups["informative"]["n"] == groups["all"]["n"] == 60 and "weak" not in groups
    assert groups["informative_share"] == 1.0 and res["theta_draws_dropped"] == 0
    patch = np.zeros(60, bool)
    patch[:20] = True
    groups = calibration_groups(res, np.linspace(10, 15, 60), s["L_obs"], extra={"bulge": patch, "lune": ~patch})
    assert groups["bulge"]["n"] == 20 and groups["lune"]["n"] == 40


def _gaia_ids(lon, lat):
    """Gaia-like source_ids at ecliptic (lon, lat) [deg]: their level-12 pixel × 2³⁵."""
    from gaia_asteroseismology.simulation.quiet_stars import ecliptic_to_icrs_unit, level12_pixel
    from gaia_asteroseismology.star_inference.instrument_fit import SOURCE_ID_PER_LEVEL12
    return level12_pixel(ecliptic_to_icrs_unit(lon, lat)) * SOURCE_ID_PER_LEVEL12 + 7


def test_the_pixel_centres_match_healpix():
    pytest.importorskip("astropy_healpix")
    import astropy.units as u
    from astropy_healpix import HEALPix

    from gaia_asteroseismology.validation.held_out_sky import healpix_nested_radec
    pix = np.random.default_rng(0).integers(0, 12 * 4**12, 50_000)
    ra, dec = healpix_nested_radec(pix)
    lon, lat = HEALPix(nside=4096, order="nested").healpix_to_lonlat(pix)
    np.testing.assert_allclose(((ra - lon.to_value(u.deg)) + 180) % 360 - 180, 0, atol=1e-9)
    np.testing.assert_allclose(dec, lat.to_value(u.deg), atol=1e-9)


def test_the_folds_share_out_every_environment_alike():
    """The frozen table dealt to 8 folds (study 130): each fold about 1/8 of the stars and of each stratum's stars;
    the deal is the same whatever the stars a task reads."""
    from gaia_asteroseismology.validation.held_out_sky import _fold_table, deal_folds
    t = _fold_table()
    fold = deal_folds(t["stars"], t["stratum"], 8)
    share = np.bincount(fold, t["stars"], 8) / t["stars"].sum()
    assert np.all(np.abs(share - 1 / 8) < 0.005)
    for s in np.unique(t["stratum"]):
        m = t["stratum"] == s
        if t["stars"][m].sum() > 40_000:                     # the large strata: within a fifth of their 1/8
            per = np.bincount(fold[m], t["stars"][m], 8) / t["stars"][m].sum()
            assert np.all(np.abs(per - 1 / 8) < 0.025)
    np.testing.assert_array_equal(fold, deal_folds(t["stars"], t["stratum"], 8))


def test_the_deal_balances_a_stratum_s_patches():
    from gaia_asteroseismology.validation.held_out_sky import deal_folds
    stars = np.r_[np.full(8, 100), np.full(40, 10), np.full(16, 50)]
    stratum = np.r_[np.zeros(8, int), np.ones(40, int), np.full(16, 2)]
    fold = deal_folds(stars, stratum, 4)
    for s in range(3):
        per = np.bincount(fold[stratum == s], stars[stratum == s], 4)
        assert per.max() == per.min()


def test_the_held_out_sky_is_the_lune_and_the_bulge_wedge_and_the_folds_are_patches_of_the_rest():
    from gaia_asteroseismology.validation.held_out_sky import (
        bulge_wedge,
        ecliptic_longitude_of,
        fold_by_sky,
        held_out_by_sky,
        held_out_lune,
        parse_fold,
    )
    rng = np.random.default_rng(0)
    lon = rng.uniform(0, 360, 20_000)
    lat = np.rad2deg(np.arcsin(rng.uniform(-0.98, 0.98, lon.size)))
    sid = _gaia_ids(lon, lat)
    lon_back = ecliptic_longitude_of(sid)
    np.testing.assert_allclose(((lon_back - lon) + 180) % 360 - 180, 0, atol=0.05)
    west, width = held_out_lune()
    assert width == 72 and abs(west - 96.09) < 0.01
    lune, bulge = held_out_by_sky(sid, "lune"), held_out_by_sky(sid, "bulge")
    np.testing.assert_array_equal(lune, (lon_back - west) % 360 < width)
    b_west, b_width = bulge_wedge()
    assert b_width == 9 and abs(b_west + b_width / 2 - 266.84) < 1e-9
    np.testing.assert_array_equal(bulge, (lon_back - b_west) % 360 < b_width)
    held = held_out_by_sky(sid)
    np.testing.assert_array_equal(held, lune | bulge)
    assert not (lune & bulge).any() and abs(held.mean() - 81 / 360) < 0.01
    network = held_out_by_sky(sid, "network-test")
    assert network.any() and np.all(lune[network])           # the network's test lune lies inside
    fold = fold_by_sky(sid, 8)
    np.testing.assert_array_equal(fold == -1, held)
    assert set(np.unique(fold[~held])) == set(range(8))
    p4, f = sid[~held] // 2**35 >> 16, fold[~held]          # the folds are patches: one fold per level-4 pixel
    order = np.argsort(p4)
    same = p4[order][1:] == p4[order][:-1]
    assert np.all(f[order][1:][same] == f[order][:-1][same])
    with pytest.raises(ValueError):
        held_out_by_sky(sid, "north")
    assert parse_fold("3/8") == (2, 8)
    for bad in ("0/8", "9/8", "1/1", "x"):
        with pytest.raises(ValueError):
            parse_fold(bad)


def _study(name):
    import importlib
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studies"))
    return importlib.import_module(name)


@pytest.mark.parametrize("name", ["106_dr4_cross_validation", "107_dr4_star_checks"])
def test_the_dr4_check_runs_plan_within_the_cluster_s_limits(name):
    from gaia_asteroseismology.tasks import validate_run
    run = _study(name).run()
    validate_run(run)
    assert len(run.stages) <= 50 and sum(st.count for st in run.stages) <= 500
    for st in run.stages:
        assert st.resources["cpus_per_task"] == 1 and st.resources["partition"] in ("genx", "gpu")
    assert _study(name).run(dry=True).name.endswith("-dry")


def test_cross_validation_scores_each_fold_with_the_fit_that_left_it_out():
    s = _study("106_dr4_cross_validation")
    law = _study("84_dr4_law")
    run = s.run()
    stages = {st.name: st for st in run.stages}
    for suffix, model in s.MODELS:
        for k in range(1, s.FOLDS + 1):
            fit, pred = stages[f"fit-f{k}{suffix}"], stages[f"pred-f{k}{suffix}"]
            assert fit.config["fold"] == pred.config["fold"] == f"{k}/{s.FOLDS}"
            assert "hold_out_share" not in fit.config and "hold_out_share" not in pred.config
            assert pred.config["fit"] == f"{run.name}/fit-f{k}{suffix}/fit.npz" and pred.depends_on == (fit.name,)
            assert fit.config.get("model", "") == model and fit.config["stars"] == law.SOURCE["stars"]
        assert len(stages[f"cv{suffix}"].depends_on) == s.FOLDS


def test_the_held_out_sky_is_left_out_unless_taken_in_by_name():
    """The policy (T1.28 R1): ``leave_out`` drops ``HELD_OUT``'s stars by default, none with ``TAKE_ALL``, and refuses a
    blank, so taking the held-out sky in is always said."""
    from gaia_asteroseismology.validation.held_out_sky import (
        HELD_OUT,
        TAKE_ALL,
        held_out_by_sky,
        leave_out,
    )
    rng = np.random.default_rng(1)
    sid = (rng.integers(0, 12 * 4**12, 5000) * 2**35).astype(np.int64)
    np.testing.assert_array_equal(leave_out(sid, HELD_OUT), held_out_by_sky(sid, "test"))
    assert 0 < leave_out(sid, HELD_OUT).mean() < 0.3 and not leave_out(sid, TAKE_ALL).any()
    with pytest.raises(ValueError, match="not blank"):
        leave_out(sid, "")


def test_on_real_data_the_predictive_check_never_scores_the_held_out_sky_unasked(monkeypatch, tmp_path):
    """``population-predictive`` without ``--hold-out-sky``: the stars the fit left out that lie in DR4's held-out sky
    are not scored (only the unveil, which names it, scores them)."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks import rehearsal
    from gaia_asteroseismology.tasks.runner import execute
    sid = np.arange(1, 6, dtype=np.int64)
    monkeypatch.setattr(ss, "read", lambda path: {"stars": {"source_id": sid, "status": np.array([b"ok"] * 5, "S8")},
                                                  "attrs": {}})
    monkeypatch.setattr(rehearsal, "held_out_by_sky", lambda s, region: np.isin(s, [4, 5]))   # the unfitted two
    np.savez(tmp_path / "fit.npz", source_id=sid[:3])
    np.savez(tmp_path / "th.npz", source_id=sid, status=np.zeros(5, int))
    (tmp_path / "stars.h5").write_text("")
    execute("population-predictive", run="r", stage="pred", index=0, count=1, output_root=tmp_path / "run",
            options={"stars": str(tmp_path / "stars.h5"), "fit": str(tmp_path / "fit.npz"),
                     "measurements": str(tmp_path / "th.npz")})
    (out,) = (tmp_path / "run").rglob("predictive.json")
    assert json.loads(out.read_text())["stars"] == 0
