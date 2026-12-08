"""The giants' noise with the error scale fitted within stars (``star_inference.pair_noise``, ``tasks.noise_scale``;
design ``giants_noise_v2.md``): the visit split keeps an epoch's pairs together, the cross-fitted offsets carry the
shared epochs' covariance, the marginal fit recovers a known scale and its slope in σ, the noise curve is the fitted
v(σ), the C6 comparison reads both check files, and study 124's campaign is wired as planned."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import pair_noise as pn

SHORT, NEXT, _ = pn.LAGS


def synthetic_table(n_stars=300, visits=20, seed=0):
    """Stars seen in visits weeks apart; each visit FoV 1 at t, FoV 2 at t + 106.5 min, FoV 1 again at t + 6 h: a short
    pair (FoV 1, FoV 2) and a next pair (the later FoV 1, the same FoV 2), so the FoV 2 epoch is shared."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("star", "lag", "d", "sigma1", "sigma2", "t1", "t2", "psi1", "psi2", "transit1",
                            "transit2")}
    transit = 0
    for i in range(n_stars):
        base = rng.uniform(4e-4, 6e-4)
        for v in range(visits):
            t = 30.0 * v + rng.uniform(0, 5)
            s = base * np.exp(rng.normal(0, 0.4, 3))
            psi = rng.uniform(0, 2 * np.pi)
            e = (transit, transit + 1, transit + 2)
            transit += 3
            for lag, (a, b), (ta, tb) in ((0, (0, 1), (t, t + SHORT)), (1, (2, 1), (t + SHORT + NEXT, t + SHORT))):
                cols["star"].append(i)
                cols["lag"].append(lag)
                cols["d"].append(0.0)
                cols["sigma1"].append(s[a])
                cols["sigma2"].append(s[b])
                cols["t1"].append(ta)
                cols["t2"].append(tb)
                cols["psi1"].append(psi)
                cols["psi2"].append(psi)
                cols["transit1"].append(e[a])
                cols["transit2"].append(e[b])
    table = {k: np.asarray(v) for k, v in cols.items()}
    table["lag"] = table["lag"].astype(np.int8)
    table["n_stars"] = n_stars
    table["source_id"] = np.arange(n_stars, dtype=np.int64) + 10**15
    table["G"], table["bp_rp"] = np.full(n_stars, 11.0), np.full(n_stars, 1.8)
    table["ell"] = np.zeros(n_stars)
    return table


@pytest.fixture(scope="module")
def table():
    t = synthetic_table()
    t["d"], _ = pn.simulate(t, {"s_ref": 2.0, "c": 0.3, "j": 0.6, "eps": 0.0, "signal": 0.0}, seed=1)
    return t


def test_the_visit_split_keeps_each_visit_s_pairs_in_one_half(table):
    half = pn.split_by_visit(table, seed=3)
    visit = np.floor(table["t1"] / 30.0).astype(int)
    key = table["star"] * 100 + visit
    for k in np.unique(key)[:200]:
        assert np.unique(half[key == k]).size == 1
    assert 0.4 < half.mean() < 0.6


def test_the_offsets_variance_counts_the_shared_epoch(table):
    fit = {"form": "M1", "a": np.log(2.0), "c": 0.0, "mj": np.log(0.6), "mb": -20.0, "le": -20.0,
           "sigma_ref": float(np.median(np.r_[table["sigma1"], table["sigma2"]]))}
    o, var_o = pn.offsets(table, fit, np.ones(table["d"].size, bool))
    sr = fit["sigma_ref"]
    star = table["star"]
    V = pn._population_variance(table, fit, np.arange(table["d"].size))
    naive = 1.0 / np.bincount(star, 1.0 / V)
    # the shared FoV 2 epoch sits second in both pairs: a positive covariance, so the offset's variance grows
    assert np.all(var_o > naive)
    assert np.all(np.isfinite(o)) and np.median(np.abs(o)) < 5 * np.sqrt(np.median(naive)) + 3 * 2.0 * sr / sr


def test_the_crossed_fit_recovers_the_scale_and_its_slope(table):
    half = pn.split_by_visit(table, seed=0)
    fit = pn.fit_crossed(table, "M2", half == 0, half == 1, max_iter=1500)
    sig = np.quantile(np.r_[table["sigma1"], table["sigma2"]], [0.1, 0.5, 0.9])
    sr = float(np.median(np.r_[table["sigma1"], table["sigma2"]]))
    truth = np.log(2.0 * (sig / sr) ** 0.3 * sig ** 2 + (0.6 * sr) ** 2)
    assert np.allclose(pn.log_v(fit, sig), truth, atol=0.1)
    assert abs(float(fit["c"]) - 0.3) < 0.25


def test_m5_recovers_a_scale_that_differs_between_the_fields():
    t = synthetic_table(seed=4)
    t["d"], _ = pn.simulate(t, {"s_ref": 2.0, "c": 0.0, "j": 0.6, "eps": 0.0, "signal": 0.0, "f": 0.4}, seed=5)
    half = pn.split_by_visit(t, seed=0)
    fit = pn.fit_crossed(t, "M5", half == 0, half == 1, max_iter=1500)
    assert abs(float(fit["f"]) - 0.4) < 0.15
    # the fields' scales and their mean, the one the noise curve uses
    s1, s2, mean = (pn.scale_at(fit, fit["sigma_ref"], f) for f in (1, 2, None))
    assert s2 / s1 == pytest.approx(np.exp(float(fit["f"]))) and mean == pytest.approx(0.5 * (s1 + s2))


def test_the_fov_check_fails_only_a_large_and_significant_ratio():
    from gaia_asteroseismology.tasks.noise_scale import fov_check

    def rec(f, e):
        return {"fit": {"fov_ln_ratio": f}, "errors": {"fov_ln_ratio": e}}
    assert fov_check(rec(0.03, 0.001))["ok"]          # small
    assert fov_check(rec(0.2, 0.15))["ok"]            # large but not significant
    assert not fov_check(rec(0.2, 0.02))["ok"]        # large and significant


def test_ecliptic_bands_follow_the_stars_latitude():
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    from gaia_asteroseismology.tasks.noise_scale import ECLIPTIC_BANDS, ecliptic_band
    from gaia_asteroseismology.validation.held_out_sky import (
        ecliptic_latitude_of,
        healpix_nested_radec,
    )
    rng = np.random.default_rng(0)
    pix = rng.integers(0, 12 * 4**12, 2000)
    sid = pix.astype(np.int64) * 2**35 + 7
    ra, dec = healpix_nested_radec(pix, 12)
    beta = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).barycentrictrueecliptic.lat.deg
    assert np.allclose(ecliptic_latitude_of(sid), beta, atol=0.01)
    band = ecliptic_band(sid)
    lo, hi = np.asarray(ECLIPTIC_BANDS)[band], np.asarray(ECLIPTIC_BANDS)[band + 1]
    assert np.all((np.abs(beta) >= lo - 0.01) & (np.abs(beta) < hi + 0.01))


def test_c1_has_a_cell_per_ecliptic_band(table):
    z = np.random.default_rng(0).standard_normal(table["d"].size)
    band = np.arange(table["n_stars"]) % 3
    c1 = pn.cells(table, z, np.ones(z.size, bool), np.zeros(table["n_stars"], int), band)
    assert len(c1["ecliptic_band"]) == 3 and all(abs(v - 1) < 0.1 for v, _e, _n in c1["ecliptic_band"])


def test_the_noise_curve_is_the_fitted_variance(table):
    fit = {"form": "M2", "a": np.log(1.5), "c": 0.4, "mj": np.log(0.5), "lj": np.log(0.5), "sigma_ref": 5e-4}
    grid = np.log(np.geomspace(1e-4, 1e-2, 7))
    assert np.allclose(pn.noise_curve(fit, grid), np.log(pn.epoch_variance(fit, np.exp(grid))))
    assert pn.scale_at(fit, 5e-4) == pytest.approx(1.5)


def test_c6_compares_the_stars_checked_under_both_noises():
    from gaia_asteroseismology.tasks.noise_scale import compare_checks
    sid = np.arange(10)
    old = {"source_id": sid, "ppc_p": np.r_[np.full(5, 0.001), np.full(5, 0.5)], "ppc_chi2": np.full(10, 1.6),
           "held_out": np.zeros(10, bool)}
    new = {"source_id": sid[::-1], "ppc_p": np.r_[np.full(8, 0.5), np.full(2, 0.001)], "ppc_chi2": np.full(10, 1.1),
           "held_out": np.zeros(10, bool)}
    out = compare_checks(new, old)
    assert out["stars"] == 10 and out["better"]
    assert out["old_fail_01"] == pytest.approx(0.5) and out["new_fail_01"] == pytest.approx(0.2)


def test_study_124_noise_scale_campaign_is_wired_as_planned(monkeypatch):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-scale")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-scale-v0"
    assert st["fit"].count == 25 and st["inject"].count == 50 and st["inject"].config["inject"]
    assert st["fit"].config["pairs"] == "dr4-short-lag-v2/short-lag" and st["fit"].config["hold_out_sky"] == "test"
    assert st["fit"].config["instrument"] == st["instrument"].config["instrument"]     # the sky term's η: the base's
    assert set(st["summary"].depends_on) == {"fit", "inject"}
    assert st["instrument"].config["errors"] == "dr4-noise-scale-v0/summary/noise_table.npz"
    assert st["stars"].config["instrument"] == "dr4-noise-scale-v0/instrument/instrument.npz"
    assert st["stars"].config["head"] == "network-dr4-v0/unguided/model_00.eqx" and st["stars"].count == 20
    assert st["checks-old"].config["stars"] == "dr4-npe-pilot-v1/merge1/stars.h5"
    assert set(st["verdict"].depends_on) == {"checks-new-merge", "checks-old-merge"}
    for s in run.stages:                                  # CPU stages on genx with one core; the GPU stage one core
        assert s.resources["cpus_per_task"] == 1


def test_study_124_noise_scale_v1_reuses_v0_s_old_checks(monkeypatch):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-scale-v1")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-scale-v1" and "checks-old" not in st and "checks-old-merge" not in st
    assert st["instrument"].config["errors"] == "dr4-noise-scale-v1/summary/noise_table.npz"
    assert st["stars"].config["instrument"] == "dr4-noise-scale-v1/instrument/instrument.npz"
    assert st["verdict"].config["checks_old"] == "dr4-noise-scale-v0/checks-old-merge/checks.npz"
    assert st["verdict"].depends_on == ("checks-new-merge",)
    for s in run.stages:
        assert s.resources["cpus_per_task"] == 1


@pytest.mark.parametrize("which", ["quiet-flags", "quiet-flags-check"])
def test_study_124_quiet_flags_run_is_wired_as_planned(monkeypatch, which):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", which)
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    check = which.endswith("check")
    assert run.name == ("dr4-quiet-flags-check" if check else "dr4-quiet-flags-v0")
    assert st["match"].config["ids"] == "dr4-campaign-v0/quiet/epochs.npz"
    assert "ipd_frac_multi_peak" in st["match"].config["columns"] and "NssMultiplicity" in st["match"].config["tables"]
    assert st["match"].count == (1 if check else s124.QUIET_FLAG_TASKS)
    assert (st["match"].config.get("max_cells") == 2) == check
    assert st["merge"].depends_on == ("match",) and st["merge"].config["from_count"] == st["match"].count
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1


def test_held_out_z_has_unit_variance_when_the_stars_white_noise_differs():
    """z with V averaged over each star's posterior (E[j_i²], not e^{2⟨ln j_i⟩}) is calibrated when j_i spreads."""
    t = synthetic_table(seed=6)
    t["d"], _ = pn.simulate(t, {"s_ref": 2.0, "c": 0.0, "j": 1.0, "j_spread": 1.0, "eps": 0.0, "signal": 0.0}, seed=7)
    half = pn.split_by_visit(t, seed=0)
    train, test = half == 0, half == 1
    fit = pn.fit_crossed(t, "M2", train, test, max_iter=1500)
    ev = pn.evaluate(t, fit, test, train=train, offsets=pn.offsets(t, fit, train))
    assert np.var(ev["z"]) == pytest.approx(1.0, abs=0.04)
    assert np.all(ev["j2_star"] >= np.exp(2 * ev["lnj_star"]) * (1 - 1e-9))        # Jensen


def test_m3_s_scan_angle_factor_enters_the_held_out_variance(table):
    half = pn.split_by_visit(table, seed=0)
    fit = pn.fit_crossed(table, "M2", half == 0, half == 1, max_iter=1500)
    psi = table["psi1"][:5]
    assert np.allclose(pn._j_factor(fit, psi, psi), 2.0)
    m3 = {**fit, "form": "M3", "h": np.array([0.5, 0.0, 0.0, 0.0])}
    assert np.allclose(pn._j_factor(m3, psi, psi), 2 * np.exp(0.5 * np.cos(psi)))


def test_the_fit_stops_only_once_the_likelihood_stops_falling(table):
    """From M2's optimum, M3 runs at least the window, and a restart from where it stopped gains under the tolerance's
    order."""
    half = pn.split_by_visit(table, seed=0)
    m2 = pn.fit_form(table, "M2", half == 0, max_iter=1500)
    assert m2["converged"]
    m3 = pn.fit_form(table, "M3", half == 0, start=pn._params(m2), max_iter=1500)
    assert m3["iterations"] > pn.WINDOW and m3["nll"] <= m2["nll"] + 1e-6
    again = pn.fit_form(table, "M3", half == 0, start=pn._params(m3), max_iter=1500)
    assert m3["nll"] - again["nll"] < 1.0


def four_epoch_table(n_stars=300, visits=15, seed=0):
    """Visits of two spins: FoV 1 at t, FoV 2 at t + 106.5 min, FoV 1 at t + 6 h, FoV 2 at t + 6 h + 106.5 min, as
    three pairs (short, next, short), so both fields have a 6 h pair."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("star", "lag", "d", "sigma1", "sigma2", "t1", "t2", "psi1", "psi2", "transit1",
                            "transit2")}
    transit = 0
    for i in range(n_stars):
        base = rng.uniform(4e-4, 6e-4)
        for v in range(visits):
            t = 30.0 * v + rng.uniform(0, 5)
            s = base * np.exp(rng.normal(0, 0.4, 4))
            times = (t, t + SHORT, t + 0.25, t + 0.25 + SHORT)
            for lag, a, b in ((0, 0, 1), (1, 2, 1), (0, 2, 3)):
                for k, val in (("star", i), ("lag", lag), ("d", 0.0), ("sigma1", s[a]), ("sigma2", s[b]),
                               ("t1", times[a]), ("t2", times[b]), ("psi1", 0.0), ("psi2", 0.0),
                               ("transit1", transit + a), ("transit2", transit + b)):
                    cols[k].append(val)
            transit += 4
    table = {k: np.asarray(v) for k, v in cols.items()}
    table["lag"] = table["lag"].astype(np.int8)
    table["n_stars"] = n_stars
    return table


@pytest.mark.parametrize("f", [0.0, 0.4])
def test_the_6h_pairs_measure_each_field_s_scale(f):
    """The 6 h pairs cancel the offset; M5 on them recovers the fields' ratio with the stars' signal on."""
    t = four_epoch_table()
    t["d"], _ = pn.simulate(t, {"s_ref": 2.0, "c": 0.0, "j": 0.6, "eps": 0.0, "signal": 1.0, "f": f}, seed=3)
    same = pn.six_hour_pairs(t)
    assert np.sum(same["field1"] == 1) == np.sum(same["field1"] == 2) == 300 * 15     # one of each per visit
    assert np.all(same["field1"] == same["field2"]) and np.all(same["lag"] == pn.SPIN)
    sr = float(np.median(np.r_[t["sigma1"], t["sigma2"]]))
    r = pn.six_hour_fit(same, sr, n_boot=4)
    assert abs(float(r["f"]) - f) < max(0.1, 3 * r["f_err"])


@pytest.mark.parametrize("truth", [{"s_ref": 2.0, "c": 0.3, "j": 0.6}, {"s_ref": 3.5, "c": 0.0, "j": 0.0}])
def test_the_free_form_recovers_a_floor_and_a_pure_scale(truth):
    """MW's W(σ) follows v(σ) whether the noise has a floor (j > 0) or is ∝ σ (j = 0, where M2's c–j ridge drove j to
    zero in v1), and its held-out z is calibrated."""
    t = synthetic_table(seed=8)
    t["d"], _ = pn.simulate(t, {**truth, "eps": 0.0, "signal": 0.0}, seed=9)
    half = pn.split_by_visit(t, seed=0)
    train, test = half == 0, half == 1
    fit = pn.fit_crossed(t, "MW", train, test, max_iter=1500)
    sig = np.quantile(np.r_[t["sigma1"], t["sigma2"]], [0.1, 0.5, 0.9])
    sr = float(np.median(np.r_[t["sigma1"], t["sigma2"]]))
    v = truth["s_ref"] * (sig / sr) ** truth["c"] * sig ** 2 + (truth["j"] * sr) ** 2
    assert np.allclose(pn.log_v(fit, sig), np.log(v), atol=0.15)     # M2 itself is off by 0.10 on this draw
    ev = pn.evaluate(t, fit, test, train=train, offsets=pn.offsets(t, fit, train))
    assert np.var(ev["z"]) == pytest.approx(1.0, abs=0.04)


def test_the_reported_errors_are_calibrated_when_they_are_the_whole_noise():
    """``noise_scale.error_model_checks``: pairs whose noise is Gaia's σ alone (s = 1, j = 0) give var z ≈ 1 under the
    reported errors and less under the renormalised ones, which add 2 a(G)²."""
    from gaia_asteroseismology.tasks.noise_scale import error_model_checks
    t = synthetic_table(seed=10)
    t["d"], _ = pn.simulate(t, {"s_ref": 1.0, "c": 0.0, "j": 0.0, "eps": 0.0, "signal": 0.0}, seed=11)
    half = pn.split_by_visit(t, seed=0)
    fit = pn.fit_crossed(t, "M2", half == 0, half == 1, max_iter=800)
    out = error_model_checks(t, fit, half == 0, half == 1, np.zeros(t["n_stars"], int), np.zeros(t["n_stars"], int))
    assert out["reported"]["var_z"] == pytest.approx(1.0, abs=0.05)
    assert out["renormalised"]["var_z"] < 0.6


@pytest.mark.parametrize("local", [False, True])
def test_study_124_noise_parts_run_is_wired_as_planned(monkeypatch, local):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-parts")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run(local)
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-parts-proto-v0"
    for name in ("giants", "giants-inject"):
        assert st[name].task == "noise-scale-fit" and st[name].config["forms"] == "M2,MW"
        assert st[name].config["bins"] == "6,11" and st[name].config["hold_out_sky"] == "test"
    assert st["giants-inject"].config["inject"] and st["giants-inject"].count == 4
    assert st["quiet"].task == "quiet-noise-parts"
    assert st["quiet"].count == (1 if local else len(s124.NOISE_PARTS_G.split(",")) - 1)
    assert st["quiet"].config["flags"] == "dr4-quiet-flags-v0/merge"
    if not local:
        for s in run.stages:
            assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1


def test_study_124_noise_parts_rerun_takes_only_the_timed_out_bins(monkeypatch):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-parts-rerun")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run(False)
    (st,) = run.stages
    assert run.name == "dr4-noise-parts-proto-v0-rerun" and st.task == "quiet-noise-parts"
    assert st.config["bins"] == "0,2,3,4" and st.count == 4 and st.config["g_edges"] == s124.NOISE_PARTS_G
    assert st.resources["partition"] == "genx" and st.resources["cpus_per_task"] == 1
    assert st.resources["time"] != "TIME"


def test_study_124_quiet_v1_drops_the_common_windows(monkeypatch):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-parts-quiet")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run(False)
    (st,) = run.stages
    assert run.name == "dr4-noise-parts-quiet-v1" and st.config["windows"] == "dr4-w1"
    assert st.count == len(s124.NOISE_PARTS_G.split(",")) - 1 and "bins" not in st.config
    assert st.resources["partition"] == "genx" and st.resources["cpus_per_task"] == 1


def test_study_124_quiet_refit_v1_drops_the_windows_and_floors(monkeypatch):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "quiet-refit-v1")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run(False)
    fit, floor = run.stages
    assert run.name == "dr4-quiet-refit-v1" and fit.task == "instrument-fit" and floor.task == "instrument-giants"
    assert "keep_common_windows" not in fit.config and fit.config["leave_out_flagged"].endswith("/merge")
    assert floor.config["instrument"] == "dr4-quiet-refit-v1/unflagged/instrument.npz"
    assert floor.depends_on == ("unflagged",)
    assert all(st.resources["partition"] == "genx" and st.resources["cpus_per_task"] == 1 for st in run.stages)


def test_study_124_quiet_refit_v2_is_v1_with_a_daily_drift(monkeypatch):
    """dr4-quiet-refit-v2: v1's two stages, stars and resources, the drift in 1-day bins (v1's read: the first year's
    common mode moves from day to day)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    monkeypatch.setenv("STUDY124_RUN", "quiet-refit-v1")
    v1 = s124.run(False)
    monkeypatch.setenv("STUDY124_RUN", "quiet-refit-v2")
    v2 = s124.run(False)
    assert v1.stages[0].config["drift_bin"] == 30.0 and v2.stages[0].config["drift_bin"] == 1.0
    assert v2.name == "dr4-quiet-refit-v2" and v2.stages[1].config["instrument"] == "dr4-quiet-refit-v2/unflagged/instrument.npz"
    assert {k: v for k, v in v2.stages[0].config.items() if k != "drift_bin"} == \
        {k: v for k, v in v1.stages[0].config.items() if k != "drift_bin"}
    assert [s.resources for s in v2.stages] == [s.resources for s in v1.stages]


def test_study_124_noise_refit_takes_each_part_from_the_stars_that_measure_it(monkeypatch):
    """dr4-noise-refit-v1: the giants' white part (M2, MW) in all 25 bins with injections, the quiet stars' parts by G
    and by colour, every fit on the windows-free, unflagged quiet refit's drift."""
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", "noise-refit")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run(False)
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-v1"
    assert list(st) == ["giants", "giants-inject", "quiet", "quiet-blue", "quiet-mid", "quiet-red"]
    g, inj = st["giants"], st["giants-inject"]
    assert g.task == inj.task == "noise-scale-fit" and g.config["forms"] == "M2,MW" and "bins" not in g.config
    assert g.count == 25 and inj.count == 50 and inj.config["inject"] and not g.config.get("inject")
    assert g.config["instrument"] == "dr4-quiet-refit-v2/unflagged/instrument.npz" == st["quiet"].config["instrument"]
    assert st["quiet"].count == 8 and st["quiet"].config["windows"] == "dr4-w1"
    edges = [(st[f"quiet-{t}"].config["min_colour"], st[f"quiet-{t}"].config["max_colour"]) for t in ("blue", "mid", "red")]
    assert edges == [(-10.0, 1.0), (1.0, 1.3), (1.3, 1.8)]
    assert all(st[f"quiet-{t}"].count == 3 for t in ("blue", "mid", "red"))
    assert all(s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1 for s in run.stages)
    assert all(s.depends_on == () for s in run.stages)
