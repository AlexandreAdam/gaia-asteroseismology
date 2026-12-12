"""The noise model's v3 parts (``star_inference.noise_parts``: a weeks term, a drift, the G ≈ 11 term) and their tasks
(``tasks.noise_v3``)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from gaia_asteroseismology.star_inference import noise_parts as npt
from gaia_asteroseismology.tasks import TaskContext
from gaia_asteroseismology.tasks import noise_v3 as task

TRUTH = {"s": 1.1, "j": 3e-4, "kappa_w": 6e-4, "ell_w": 25.0, "drift": 2e-10, "tau_o": 2e-4, "nu": 1e9,
         "white_big": 1e-3, "kappa_r": 1.5e-3, "ell_r": 3.0}


def gaia_times(rng, n=80):
    v = np.sort(rng.uniform(1700, 3600, n // 2))
    return np.sort(np.r_[v, v + 106.5 / 1440])                  # Gaia's visits: two fields 106.5 min apart


def test_simulated_pairs_have_the_model_variance():
    """``simulate_v3`` and ``pair_variance`` agree pair by pair, the large-error epochs' shared part included."""
    rng = np.random.default_rng(1)
    t = gaia_times(rng, 40)
    sigma = np.full(t.size, 8e-4)
    sigma[[3, 4, 5, 20]] = 4e-3                                  # large-error epochs, two of them one visit apart
    draws = np.array([npt.simulate_v3(t, sigma, TRUTH, rng) for _ in range(6000)])
    f = npt.fields(t)
    big = (sigma > npt.LARGE * np.median(sigma)).astype(float)
    a, b = np.array([3, 4, 3, 0, 0, 10]), np.array([4, 5, 20, 1, 39, 30])
    known = (f[a] > 0) & (f[b] > 0)
    P = {"v0": sigma[a] ** 2 + sigma[b] ** 2, "lag": t[b] - t[a],
         "p": np.where(known, (f[a] != f[b]).astype(float), 0.5), "bi": big[a], "bj": big[b]}
    emp = np.var(draws[:, b] - draws[:, a], axis=0)
    model = npt.pair_variance(TRUTH, P)
    sure = known                                                 # unknown fields are drawn at random: p = ½ on average
    assert emp[sure] == pytest.approx(model[sure], rel=0.08)


def test_fit_v3_recovers_a_known_truth():
    rng = np.random.default_rng(2)
    rows, star, sims = [], [], []
    for k in range(150):
        t = gaia_times(rng, 70)
        sigma = np.full(t.size, 8e-4) * rng.uniform(0.9, 1.1, t.size)
        for c in rng.uniform(1700, 3600, 6):                    # large-error epochs come in runs, as at G ≈ 11
            sigma[np.abs(t - c) < 25] *= 4
        y = npt.simulate_v3(t, sigma, TRUTH, rng)
        rows.append(npt.star_pairs_v3(t, y, sigma, rng, per_bin=25))
        star.append(k)
        sims.append((t, sigma))
    P = task._stack(rows, star)
    th = npt.fit_v3(P, with_r=True)
    assert th["kappa_w"] == pytest.approx(TRUTH["kappa_w"], rel=0.25)
    assert th["ell_w"] == pytest.approx(TRUTH["ell_w"], rel=0.6)
    assert th["drift"] == pytest.approx(TRUTH["drift"], rel=0.6)
    assert th["kappa_r"] == pytest.approx(TRUTH["kappa_r"], rel=0.3)
    assert th["s"] == pytest.approx(TRUTH["s"], rel=0.1)
    nothing = npt.fit_v3(task._stack([npt.star_pairs_v3(r_t, npt.simulate_v3(r_t, r_s, {**TRUTH, "kappa_r": 0.0}, rng),
                                                         r_s, rng, per_bin=25) for r_t, r_s in sims], star), with_r=True)
    assert nothing["kappa_r"] < 0.5 * TRUTH["kappa_r"]          # a white excess of the large epochs is not κ_r
    z = npt.z_by_lag_v3(P, {"v3r": th})
    var_u = [v for v in z["v3r"]["gaussianised"]["var_z"] if v is not None]
    assert np.allclose(var_u, 1, atol=0.25) and abs(np.mean(var_u) - 1) < 0.05     # bins of a few hundred pairs


def test_min_lag_keeps_only_long_pairs():
    rng = np.random.default_rng(3)
    t = gaia_times(rng)
    P = npt.star_pairs_v3(t, rng.standard_normal(t.size), np.ones(t.size), rng, min_lag=3.0)
    assert P["lag"].min() >= 3.0 and P["d"].size > 0


def test_evolved_stars_sit_a_magnitude_above_the_main_sequence():
    G, c = np.array([12.0, 12.0, 12.0]), np.array([1.0, 1.0, 1.0])
    ms = task.main_sequence(1.0)
    plx = 100 * 10 ** ((np.array([ms - 2.0, ms - 0.5, ms - 2.0]) - G) / 5)    # M_G = G + 5 log10(ϖ / 100)
    ev = task.evolved(G, c, plx, np.array([plx[0] / 20, plx[1] / 20, plx[2] / 2]))
    assert ev.tolist() == [True, False, False]                  # the last: ϖ/σ_ϖ = 2


def test_giant_cells_and_latitude():
    from gaia_asteroseismology.coordinates import galactic_latitude
    assert abs(galactic_latitude(266.405, -28.936)) < 0.1       # the Galactic centre
    assert galactic_latitude(192.85948, 27.12825) == pytest.approx(90.0)
    inside = task.giant_cells(np.array([12.2, 12.95]), np.array([1.8, 1.3]), np.array([5.0, 40.0]))
    cells = [task.GIANT_CELLS[i] for i in np.flatnonzero(inside[0])]
    assert cells == [(11.6, 12.9, 1.6, 2.0, 0, 10)]
    assert [task.GIANT_CELLS[i][:2] for i in np.flatnonzero(inside[1])] == [(12.9, 13.0)]


def test_giant_pairs_and_fit_tasks(tmp_path):
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    rng = np.random.default_rng(4)
    cols = {k: [] for k in ("source_id", "g_obs_time", "g_flux", "g_flux_error")}
    n_stars = 60
    for s in range(n_stars):
        t = gaia_times(rng, 70)
        sigma = np.full(t.size, 8e-4)
        y = npt.simulate_v3(t, sigma, {**TRUTH, "kappa_r": 0.0}, rng)
        for k, v in (("source_id", np.full(t.size, 10 ** 15 + 7919 * s)), ("g_obs_time", t),
                     ("g_flux", 1e5 * (1 + y)), ("g_flux_error", 1e5 * sigma)):
            cols[k].append(v)
    (tmp_path / "list").mkdir()
    np.savez(tmp_path / "list" / "batch_0000.npz", **{f"e_{k}": np.concatenate(v) for k, v in cols.items()})
    ids = 10 ** 15 + 7919 * np.arange(n_stars)
    np.savez(tmp_path / "precut.npz", source_id=ids, phot_g_mean_mag=np.full(n_stars, 12.2),
             bp_rp=np.full(n_stars, 1.3), lum_flame=np.r_[np.full(n_stars - 5, 45.0), np.full(5, 400.0)],
             ra=np.full(n_stars, 266.405), dec=np.full(n_stars, -28.936))
    InstrumentFit(g_edges=np.array([8.0, 13.0]), colour_edges=np.array([0.5, 6.0]), j0=np.full((1, 1), 7e-4),
                  j0_error=np.full((1, 1), 0.1), eps=np.full((1, 1), 0.01),
                  n_bin=np.full((1, 1), 100)).to_npz(tmp_path / "instrument.npz")
    out = tmp_path / "run"
    s = task.noise_v3_giant_pairs(TaskContext("r", "giant-pairs", 0, 1, out), batches=str(tmp_path / "list"),
                                  n_batches=1, per_task=1, sources=str(tmp_path / "precut.npz"),
                                  instrument=str(tmp_path / "instrument.npz"), windows="kept")
    assert s["stars"] == n_stars - 5                             # the five above 120 L☉ left out
    cell = task.GIANT_CELLS.index((12.0, 12.5, 1.0, 1.6, 0, 90))
    assert sum(s["taken"][cell]) == n_stars - 5
    with np.load(out / "giant-pairs" / "pairs_0000.npz") as f:
        assert f["lag"].min() >= 3.0
    r = task.noise_v3_giants(TaskContext("r", "giants", cell, 1, out), from_stage="giant-pairs", from_count=1,
                             n_boot=1)
    assert r["stars"] > 15
    res = json.loads((out / "giants" / f"cell_{cell:04d}.json").read_text())
    assert res["main"] == "v3" and res["boot_draws"] == 1
    assert res["parts"]["v3"]["kappa_w"] == pytest.approx(TRUTH["kappa_w"], rel=0.5)


def test_study_124_refit_v3_run_is_wired_as_planned(monkeypatch):
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-refit-v3")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-v2"
    assert list(st) == ["quiet", "quiet-blue", "quiet-mid", "quiet-red", "quiet-inject", "giant-pairs", "giants"]
    assert st["quiet"].count == 10 and st["quiet-inject"].count == 20 and st["giants"].count == len(task.GIANT_CELLS)
    assert st["giant-pairs"].count * st["giant-pairs"].config["per_task"] == 256
    assert st["giants"].depends_on == ("giant-pairs",)
    assert st["giants"].config["from_count"] == st["giant-pairs"].count
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    assert sum(s.count for s in run.stages) == 84 and len(run.stages) <= 50
    validate_run(run)


def test_known_fields_take_precedence_over_the_timing_guess():
    """``epoch_fields`` keeps DR4's field where known and guesses only the rest; with every field known, no pair is at
    p_× = ½."""
    t = np.array([0.0, 106.5 / 1440, 5.0, 9.0])
    assert npt.fields(t).tolist() == [1, 2, 0, 0]
    assert npt.epoch_fields(t, np.array([2, 1, 1, -1])).tolist() == [2, 1, 1, 0]
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(1700, 3600, 60))
    fov = rng.integers(1, 3, t.size)
    P = npt.star_pairs_v3(t, np.zeros(t.size), np.full(t.size, 1e-3), rng, fov=fov)
    assert np.isin(P["p"], (0.0, 1.0)).all()
    assert (npt.star_pairs_v3(t, np.zeros(t.size), np.full(t.size, 1e-3), rng)["p"] == 0.5).mean() > 0.5


def test_quiet_stars_keep_their_fields():
    """``QuietStars`` pads, writes and subsets each epoch's field of view."""
    from gaia_asteroseismology.star_inference.instrument_fit import QuietStars
    q = QuietStars.from_lists([1, 2], [11.0, 12.0], [1.0, 1.1], [np.zeros(3), np.zeros(2)], [np.ones(3), np.ones(2)],
                              [np.arange(3.0), np.arange(2.0)], [np.array([1, 2, 1]), np.array([2, -1])])
    assert q.arrays()["fov"].tolist() == [[1, 2, 1], [2, 0, 0]]
    assert q.subset(np.array([False, True])).fov.tolist() == [[2, 0, 0]]


def test_field_offset_years_tells_a_fixed_offset_from_a_wandering_one():
    """A fixed offset per star gives the same covariance at every year separation (2τ_o² = Var(o₂ − o₁)); an offset
    redrawn each year gives none across years."""
    rng = np.random.default_rng(3)
    tau, sigma = 1e-3, 1e-3
    out = {}
    for kind in ("fixed", "wandering"):
        stars = []
        for _ in range(600):
            t = np.sort(rng.uniform(0, 5 * 365.25, 120))
            fov = rng.integers(1, 3, t.size)
            year = np.floor(t / 365.25).astype(int)
            o = rng.normal(0, tau, (5, 2)) if kind == "wandering" else np.repeat(rng.normal(0, tau, (1, 2)), 5, 0)
            y = o[year, fov - 1] + rng.normal(0, sigma, t.size)
            stars.append((t, y, np.full(t.size, sigma), fov))
        out[kind] = npt.field_offset_years(stars, t_start=0.0)
    fixed = [c for c in out["fixed"]["cov_by_separation"] if c["separation"] > 0]
    wand = [c for c in out["wandering"]["cov_by_separation"] if c["separation"] > 0]
    assert len(fixed) == 4 and out["fixed"]["stars"] == 600
    for c in fixed:
        assert abs(c["cov"] - 2 * tau**2) < 4 * c["error"] + 0.25 * 2 * tau**2
    for c in wand:
        assert abs(c["cov"]) < 4 * c["error"]


def test_study_124_field_refit_run_reads_its_own_epochs(monkeypatch):
    """The known-field refit rebuilds the quiet epochs first and every quiet stage reads them."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-refit-fov")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-fov-v0"
    assert list(st) == ["quiet-epochs", "quiet", "quiet-blue", "quiet-mid", "quiet-red", "quiet-inject", "quiet-cut",
                        "quiet-excess"]
    assert st["quiet-excess"].task == "noise-v3-quiet-excess" and st["quiet-excess"].count == 10
    assert st["quiet-cut"].config["drop_large"] is True and st["quiet-cut"].count == 5
    assert "drop_large" not in st["quiet"].config
    assert st["quiet-epochs"].config == {"clean": "dr4-campaign-v0/clean-quiet", "batches": 256}
    for s in run.stages[1:]:
        assert s.depends_on == ("quiet-epochs",)
        assert s.config["epochs"] == "dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz"
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    assert sum(s.count for s in run.stages) == 52
    validate_run(run)


def test_period_mask():
    """A period keeps its own epochs and drops the settling days after each decontamination."""
    from gaia_asteroseismology.tasks.noise_v3 import DECONTAMINATION_DAYS, period_mask
    t = np.array([1700.0, 1726.5, 1730.0, 1978.9, 1980.0, 2426.0, 2500.0])
    assert period_mask(t).all()
    assert period_mask(t, "0,1979").tolist() == [True, True, True, True, False, False, False]
    assert period_mask(t, "0,1979", 3.0).tolist() == [True, False, True, True, False, False, False]
    assert period_mask(t, "", 3.0).tolist() == [True, False, True, True, False, False, True]
    assert DECONTAMINATION_DAYS == (1726.0, 1979.0, 2425.0)


def test_periods_run(monkeypatch):
    """The periods refit: three periods of quiet fits and excess curves, and injections in the first."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-refit-periods")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-periods-v0"
    assert list(st) == ["quiet-p1", "quiet-p2", "quiet-p3", "excess-p1", "excess-p2", "excess-p3", "inject-p1"]
    for s in run.stages:
        assert s.config["epochs"] == "dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz"
        assert s.config["settle"] == 3.0 and s.config["min_epochs"] == 8 and s.config["t_range"]
        assert s.depends_on == ()
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    assert st["inject-p1"].config["inject"] is True and st["inject-p1"].config["replicas"] == 1
    assert sum(s.count for s in run.stages) == 70
    validate_run(run)


TRUTH_V4 = {"s": 1.1, "j": 3e-4, "kappa_w": 6e-4, "ell_w": 25.0, "kappa_l": 8e-4, "ell_l": 600.0, "tau_o": 2e-4,
            "nu": 1e9, "white_big": 1e-3, "early_1": 2e-3, "early_2": 1e-3, "kappa_r": 0.0, "ell_r": 1.0}


def mission_times(rng, n=80):
    v = np.sort(rng.uniform(1670, 3600, n // 2))                 # from the mission's start, before the decontaminations
    return np.sort(np.r_[v, v + 106.5 / 1440])


def test_v4_simulated_pairs_have_the_model_variance():
    """``simulate_v3`` and ``pair_variance`` agree under a v4 θ, the early levels and the long-memory term included."""
    rng = np.random.default_rng(11)
    t = mission_times(rng, 40)
    sigma = np.full(t.size, 8e-4)
    draws = np.array([npt.simulate_v3(t, sigma, TRUTH_V4, rng) for _ in range(6000)])
    f, per = npt.fields(t), npt.period_of(t)
    a, b = np.array([0, 0, 1, 5, 10, 30]), np.array([1, 39, 30, 25, 35, 38])
    known = (f[a] > 0) & (f[b] > 0)
    P = {"v0": sigma[a] ** 2 + sigma[b] ** 2, "lag": t[b] - t[a], "p": np.where(known, (f[a] != f[b]).astype(float), 0.5),
         "bi": np.zeros(a.size), "bj": np.zeros(a.size), "pi": per[a], "pj": per[b]}
    emp = np.var(draws[:, b] - draws[:, a], axis=0)
    assert per.min() == 0 and emp[known] == pytest.approx(npt.pair_variance(TRUTH_V4, P)[known], rel=0.08)


def test_v4_without_its_new_terms_is_v3_without_the_drift():
    rng = np.random.default_rng(12)
    t = mission_times(rng)
    P = npt.star_pairs_v3(t, rng.standard_normal(t.size) * 1e-3, np.full(t.size, 1e-3), rng)
    v3 = {k: v for k, v in TRUTH.items()} | {"drift": 0.0, "kappa_r": 0.0}
    v4 = TRUTH_V4 | {"kappa_l": 0.0, "early_1": 0.0, "early_2": 0.0, "white_big": TRUTH["white_big"]}
    assert np.allclose(npt.pair_variance(v3, P), npt.pair_variance(v4, P))


def _v4_pairs(rng, truth, n_stars=200, t0=1670.0):
    rows = []
    for _ in range(n_stars):
        v = np.sort(rng.uniform(t0, 3600, 35))
        t = np.sort(np.r_[v, v + 106.5 / 1440])
        sigma = np.full(t.size, 8e-4) * rng.uniform(0.9, 1.1, t.size)
        rows.append(npt.star_pairs_v3(t, npt.simulate_v3(t, sigma, truth, rng), sigma, rng, per_bin=25))
    return task._stack(rows, list(range(n_stars)))


def test_fit_v4_recovers_the_early_levels_and_the_long_memory():
    rng = np.random.default_rng(13)
    P = _v4_pairs(rng, TRUTH_V4)
    th = npt.fit_v4(P)
    assert th["early_1"] == pytest.approx(TRUTH_V4["early_1"], rel=0.25)
    assert th["early_2"] == pytest.approx(TRUTH_V4["early_2"], rel=0.5)
    assert th["kappa_l"] == pytest.approx(TRUTH_V4["kappa_l"], rel=0.3)
    assert th["ell_l"] == pytest.approx(TRUTH_V4["ell_l"], rel=0.7)
    assert th["s"] == pytest.approx(TRUTH_V4["s"], rel=0.1) and th["model"] == "v4"
    z = npt.z_by_period(P, {"v4": th})["v4"]
    for span in ("early", "late"):
        var_u = [c["var_z"] for c in z[span] if c is not None]
        assert abs(np.mean(var_u) - 1) < 0.08
    late = npt.fit_v4(_v4_pairs(rng, TRUTH_V4, t0=1985.0), early=False)   # the cut: no early epochs, no E
    assert late["early_1"] == 0.0 and late["kappa_l"] == pytest.approx(TRUTH_V4["kappa_l"], rel=0.35)
    d = npt.bootstrap_v3(P, P["star"], th, rng)
    assert d["model"] == "v4" and set(npt.spread_v3([d, th])) == set(npt.NAMES_V4)


def test_v4_run(monkeypatch):
    """The refit v4: v4 on every epoch, v4 without E on the cut, injections, the excess on the cut."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-refit-v4")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-v4-v0"
    assert list(st) == ["quiet-v4", "quiet-v4-cut", "inject-v4", "excess-cut"]
    assert st["quiet-v4"].config["model"] == "v4" and "t_range" not in st["quiet-v4"].config
    assert st["quiet-v4-cut"].config["no_early"] is True and st["quiet-v4-cut"].config["t_range"] == "1979,4000"
    assert st["inject-v4"].config["inject"] is True and st["inject-v4"].config["model"] == "v4"
    assert st["excess-cut"].config["t_range"] == "1979,4000" and "model" not in st["excess-cut"].config
    for s in run.stages:
        assert s.config["epochs"] == "dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz" and s.depends_on == ()
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    assert len(run.stages) == 4 and sum(s.count for s in run.stages) == 40
    validate_run(run)


def test_slow_part_scaled_and_scored_on_held_out_stars():
    """``scaled_slow`` scales the slow part only; ``heldout_score`` prefers the true amplitude to a halved one."""
    tau = np.array([0.05, 30.0, 1450.0])
    half = npt.scaled_slow(TRUTH_V4, 0.5)
    assert np.allclose(npt.slow_part(half, tau), 0.5 * npt.slow_part(TRUTH_V4, tau))
    assert half["j"] == TRUTH_V4["j"] and half["tau_o"] == TRUTH_V4["tau_o"]
    rng = np.random.default_rng(21)
    P = _v4_pairs(rng, TRUTH_V4 | {"early_1": 0.0, "early_2": 0.0}, n_stars=150, t0=1985.0)
    truth = TRUTH_V4 | {"early_1": 0.0, "early_2": 0.0, "nu": 50.0}
    a, b = npt.heldout_score(P, truth), npt.heldout_score(P, npt.scaled_slow(truth, 0.5))
    assert a["nll"] < b["nll"]
    assert b["var_u"][-1] > a["var_u"][-1] and abs(a["var_u"][-1] - 1) < 0.1


TRUTH_V5 = {"s": 1.1, "j": 3e-4, "kappa_w": 6e-4, "ell_w": 25.0, "drift": 2e-10, "tau_o": 2e-4, "nu": 1e9,
            "white_big": 1e-3, "kappa_e1": 2e-3, "kappa_e2": 1e-3, "ell_e": 60.0, "kappa_r": 0.0, "ell_r": 1.0}


def test_v5_simulated_pairs_have_the_model_variance():
    """``simulate_v3`` and ``pair_variance`` agree under a v5 θ: the early term is shared by close early epochs."""
    rng = np.random.default_rng(31)
    t = mission_times(rng, 40)
    sigma = np.full(t.size, 8e-4)
    draws = np.array([npt.simulate_v3(t, sigma, TRUTH_V5, rng) for _ in range(6000)])
    f, per = npt.fields(t), npt.period_of(t)
    a, b = np.array([0, 0, 1, 5, 10, 30, 2]), np.array([1, 39, 30, 25, 35, 38, 4])
    known = (f[a] > 0) & (f[b] > 0)
    P = {"v0": sigma[a] ** 2 + sigma[b] ** 2, "lag": t[b] - t[a], "p": np.where(known, (f[a] != f[b]).astype(float), 0.5),
         "bi": np.zeros(a.size), "bj": np.zeros(a.size), "pi": per[a], "pj": per[b]}
    emp = np.var(draws[:, b] - draws[:, a], axis=0)
    assert per.min() == 0 and emp[known] == pytest.approx(npt.pair_variance(TRUTH_V5, P)[known], rel=0.08)
    # two early epochs 106.5 min apart share the term: no early variance in their difference
    both = {**P, "lag": np.array([0.07]), "pi": np.array([0.0]), "pj": np.array([0.0]), "p": np.array([1.0]),
            "v0": P["v0"][:1], "bi": np.zeros(1), "bj": np.zeros(1)}
    v3 = TRUTH_V5 | {"kappa_e1": 0.0, "kappa_e2": 0.0}
    assert npt.pair_variance(TRUTH_V5, both)[0] - npt.pair_variance(v3, both)[0] < 0.01 * TRUTH_V5["kappa_e1"] ** 2


def test_fit_v5_recovers_the_early_term_beside_the_drift():
    rng = np.random.default_rng(32)
    P = _v4_pairs(rng, TRUTH_V5)
    th = npt.fit_v5(P)
    assert th["kappa_e1"] == pytest.approx(TRUTH_V5["kappa_e1"], rel=0.25)
    assert th["kappa_e2"] == pytest.approx(TRUTH_V5["kappa_e2"], rel=0.5)
    assert th["ell_e"] == pytest.approx(TRUTH_V5["ell_e"], rel=0.6)
    assert th["s"] == pytest.approx(TRUTH_V5["s"], rel=0.1) and th["model"] == "v5"
    z = npt.z_by_period(P, {"v5": th})["v5"]
    for span in ("early", "late"):
        var_u = [c["var_z"] for c in z[span] if c is not None]
        assert abs(np.mean(var_u) - 1) < 0.08
    d = npt.bootstrap_v3(P, P["star"], th, rng)
    assert d["model"] == "v5" and set(npt.spread_v3([d, th])) == set(npt.NAMES_V5)


def test_v5_run(monkeypatch):
    """The refit v5: v5 on every epoch and injections, 2 genx jobs of 10 tasks."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-refit-v5")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-refit-v5-v0" and list(st) == ["quiet-v5", "inject-v5"]
    assert st["quiet-v5"].config["model"] == "v5" and "t_range" not in st["quiet-v5"].config
    assert st["inject-v5"].config["inject"] is True and st["inject-v5"].config["replicas"] == 1
    for s in run.stages:
        assert s.config["epochs"] == "dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz" and s.depends_on == ()
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    assert st["quiet-v5"].resources["time"] == "05:00:00" and st["inject-v5"].resources["time"] == "03:00:00"
    assert sum(s.count for s in run.stages) == 20
    validate_run(run)


def test_v5_calibrate_task_runs_on_a_small_bin(tmp_path, monkeypatch):
    """``noise-v5-calibrate`` reads a bin's v5 θ and judges the held-out half's stars by their own likelihood."""
    import json

    from gaia_asteroseismology.star_inference import instrument_fit
    rng = np.random.default_rng(41)
    n_star, n_ep = 40, 80
    t = np.zeros((n_star, n_ep))
    fov = np.zeros((n_star, n_ep), int)
    for k in range(n_star):
        v = np.sort(rng.uniform(1670, 3600, n_ep // 2))
        t[k] = np.sort(np.r_[v, v + 106.5 / 1440])
        fov[k] = np.where(np.isin(t[k], v), 1, 2)
    sigma = np.full((n_star, n_ep), 8e-4)
    theta = TRUTH_V5 | {"nu": 5.0, "model": "v5", "with_r": False}
    y = np.array([npt.simulate_v3(t[k], sigma[k], theta, rng, fov=fov[k]) for k in range(n_star)])
    np.savez(tmp_path / "epochs.npz", source_id=np.arange(n_star) * 7919 + 11, y=y, sigma=sigma,
             mask=np.ones_like(y, bool), t=t, fov=fov, G=np.full(n_star, 12.2), bp_rp=np.full(n_star, 1.2))
    (tmp_path / "fit").mkdir()
    (tmp_path / "fit" / "bin_0000.json").write_text(json.dumps({"main": "v5", "parts": {"v5": theta}}))
    for name in ("flags", "sources", "instrument"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(task, "quiet_rows", lambda f, *a, **k: np.arange(len(f["source_id"])))

    class NoDrift:
        @staticmethod
        def from_npz(path):
            return type("M", (), {"drift_curve": lambda self: None})()
    monkeypatch.setattr(instrument_fit, "InstrumentFit", NoDrift)
    out = tmp_path / "out"
    r = task.noise_v5_calibrate(TaskContext("r", "calibrate", 0, 1, out), epochs=str(tmp_path / "epochs.npz"),
                                flags=str(tmp_path / "flags"), sources=str(tmp_path / "sources"),
                                instrument=str(tmp_path / "instrument"), g_edges="12.0,12.5",
                                theta_run=str(tmp_path / "fit"), windows="")
    res = json.loads((out / "calibrate" / "calibrate_0000.json").read_text())
    assert r["stars"] == res["stars"] > 5 and len(res["star_q"]) == res["stars"]
    assert res["ll_mixture"] < res["ll_one"] + 5          # drawn at λ = 1: the mixture gains nothing
    v = [x for x in res["by_lag"]["one"]["var_z"] if x is not None]
    assert abs(np.median(v) - 1) < 0.15


def test_v5_calibrate_run(monkeypatch):
    """v5 per star: one genx job of 10 tasks reading the v5 run's fits and the fov run's epochs."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-calibrate")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    (s,) = run.stages
    assert run.name == "dr4-noise-v5-calibrate-v0" and s.task == "noise-v5-calibrate" and s.count == 10
    assert s.config["theta_run"] == "dr4-noise-refit-v5-v0/quiet-v5" and s.depends_on == ()
    assert s.config["epochs"] == "dr4-noise-refit-fov-v0/quiet-epochs/epochs.npz"
    assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1 and s.resources["time"] == "01:00:00"
    validate_run(run)


def _v5_small_bin(tmp_path, monkeypatch, n_star=60, n_ep=60, seed=43):
    """A tiny quiet-epochs file drawn under v5, a pair fit's θ for it, and the loaders stubbed."""
    import json

    from gaia_asteroseismology.star_inference import instrument_fit
    rng = np.random.default_rng(seed)
    t = np.zeros((n_star, n_ep))
    fov = np.zeros((n_star, n_ep), int)
    for k in range(n_star):
        v = np.sort(rng.uniform(1670, 3600, n_ep // 2))
        t[k] = np.sort(np.r_[v, v + 106.5 / 1440])
        fov[k] = np.where(np.isin(t[k], v), 1, 2)
    sigma = np.full((n_star, n_ep), 8e-4)
    theta = TRUTH_V5 | {"nu": 5.0, "model": "v5", "with_r": False}
    y = np.array([npt.simulate_v3(t[k], sigma[k], theta, rng, fov=fov[k]) for k in range(n_star)])
    np.savez(tmp_path / "epochs.npz", source_id=np.arange(n_star) * 7919 + 11, y=y, sigma=sigma,
             mask=np.ones_like(y, bool), t=t, fov=fov, G=np.full(n_star, 12.2), bp_rp=np.full(n_star, 1.2))
    (tmp_path / "fit").mkdir()
    (tmp_path / "fit" / "bin_0000.json").write_text(json.dumps({"main": "v5", "parts": {"v5": theta}}))
    for name in ("flags", "sources", "instrument"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(task, "quiet_rows", lambda f, *a, **k: np.arange(len(f["source_id"])))

    class NoDrift:
        @staticmethod
        def from_npz(path):
            return type("M", (), {"drift_curve": lambda self: None})()
    monkeypatch.setattr(instrument_fit, "InstrumentFit", NoDrift)
    return {"epochs": str(tmp_path / "epochs.npz"), "flags": str(tmp_path / "flags"),
            "sources": str(tmp_path / "sources"), "instrument": str(tmp_path / "instrument"), "g_edges": "12.0,12.5",
            "theta_run": str(tmp_path / "fit"), "windows": ""}


@pytest.mark.parametrize("inject", [False, True])
def test_v5_star_fit_task_runs_on_a_small_bin(tmp_path, monkeypatch, inject):
    """``noise-v5-star-fit`` fits half 0 by each star's likelihood from the pair fit's θ and judges half 1, beside the
    pair fit's θ; with ``inject`` on draws carrying their truth."""
    import json
    opts = _v5_small_bin(tmp_path, monkeypatch)
    out = tmp_path / "out"
    stage = "star-inject" if inject else "star-fit"
    r = task.noise_v5_star_fit(TaskContext("r", stage, 0, 1, out), **opts, inject=inject)
    res = json.loads((out / stage / f"{'star_inject' if inject else 'star_fit'}_0000.json").read_text())
    assert r["stars"] == res["stars"] and min(res["stars"]) > 15
    assert {"theta", "nu", "w", "c_out", "errors"} <= set(res["fit"])
    assert res["held_out"]["stars"] == res["stars"][1] and len(res["held_out"]["pit_deciles"]) == 10
    assert res["held_out_pairs_theta"]["stars"] == res["stars"][1]
    assert ("truth" in res) == inject and ("star_pit" in res) == (not inject)


def test_v5_star_run(monkeypatch):
    """The per-star fit: two genx jobs of 10 tasks (fit, injections) on the calibration's stars, 6 GB, 45 min."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-star")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    fit, inj = run.stages
    assert run.name == "dr4-noise-v5-star-v0" and fit.task == inj.task == "noise-v5-star-fit"
    assert fit.count == inj.count == 10 and inj.config["inject"] is True and "inject" not in fit.config
    assert fit.config["theta_run"] == "dr4-noise-refit-v5-v0/quiet-v5" and fit.depends_on == inj.depends_on == ()
    for s in (fit, inj):
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
        assert s.resources["mem"] == "6G" and s.resources["time"] == "00:45:00"
    validate_run(run)


@pytest.mark.parametrize("inject", [False, True])
def test_v5_star_fit_task_with_white_spread(tmp_path, monkeypatch, inject):
    """``--white-spread --start-run`` starts at a v0 fit of the bin, fits τ_W and each star's ω̄_k, and judges the
    held-out half beside the v0 fit; injections carry τ_W's truth and each star's true ω."""
    import json
    opts = _v5_small_bin(tmp_path, monkeypatch)
    v0 = tmp_path / "v0"
    task.noise_v5_star_fit(TaskContext("r0", "star-fit", 0, 1, v0), **opts)
    out = tmp_path / "out"
    stage = "star-inject" if inject else "star-fit"
    task.noise_v5_star_fit(TaskContext("r", stage, 0, 1, out), **opts, inject=inject, white_spread=True,
                           start_run=str(v0 / "star-fit"))
    res = json.loads((out / stage / f"{'star_inject' if inject else 'star_fit'}_0000.json").read_text())
    assert res["white_spread"] and res["fit"]["white_spread"] and "tau_w" in res["fit"]["errors"]
    assert res["held_out_start"]["stars"] == res["stars"][1]
    assert len(res["fit_star_omega"]) == res["stars"][0]
    if inject:
        assert res["truth"]["tau_w"] == task.INJECT_SCALE["tau_w"] and len(res["true_star_omega"]) == res["stars"][0]
    else:
        assert len(res["star_omega"]) == len(res["source_id"]) == res["stars"][1]
        assert len(res["fit_source_id"]) == res["stars"][0]


def test_v5_star_v1_run(monkeypatch):
    """v1: the v0 run's two stages with ``white_spread`` and v0's fit as the start, 6 GB, 3 h 30, genx."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-star-v1")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    fit, inj = run.stages
    assert run.name == "dr4-noise-v5-star-v1" and fit.count == inj.count == 10
    assert inj.config["inject"] is True and "inject" not in fit.config
    for s in (fit, inj):
        assert s.config["white_spread"] is True and s.config["start_run"] == "dr4-noise-v5-star-v0/star-fit"
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
        assert s.resources["mem"] == "6G" and s.resources["time"] == "03:30:00"
    validate_run(run)


def test_v5_star_fit_task_v2_cool_stars_and_the_window(tmp_path, monkeypatch):
    """v2: ``--labels`` keeps the stars below the hot-star cut (unlabelled stars out), ``--window-column`` reads each
    epoch's AF window (bit 4) and integrates its offset; an epochs file without ``window`` is refused."""
    import json
    opts = _v5_small_bin(tmp_path, monkeypatch, n_star=80)
    with np.load(opts["epochs"]) as z:
        arrays = dict(z)
    rng = np.random.default_rng(3)
    sid = arrays["source_id"]
    win = np.where(rng.random(arrays["y"].shape) < 0.3, 1, 0).astype(np.int8) | (2 * rng.integers(0, 2, arrays["y"].shape)).astype(np.int8)
    arrays["y"] = arrays["y"] + 2e-3 * (win & 1)                      # the fainter window reads off
    plain = dict(opts, epochs=str(tmp_path / "plain.npz"))
    np.savez(tmp_path / "plain.npz", **arrays)
    np.savez(opts["epochs"], **arrays, window=win)
    teff = np.where(np.arange(sid.size) % 4 == 0, 6500.0, 5200.0)       # a quarter hot
    teff[1] = np.nan                                                    # one without a label
    np.savez(tmp_path / "labels.npz", source_id=sid, rvsxp_teff=teff, rvsxp_logg=np.full(sid.size, 3.7))
    keep = task.cool_stars(sid, str(tmp_path / "labels.npz"))
    assert keep.sum() == sid.size - sid.size // 4 - 1
    out = tmp_path / "out"
    task.noise_v5_star_fit(TaskContext("r", "star-fit", 0, 1, out), **opts, labels=str(tmp_path / "labels.npz"),
                           window_column=True)
    res = json.loads((out / "star-fit" / "star_fit_0000.json").read_text())
    assert sum(res["stars"]) == keep.sum() and res["window_column"] and res["max_teff"] == task.HOT_CUT_TEFF
    assert min(res["window_stars"]) > 0 and set(res["source_id"]) <= set(sid[keep].tolist())
    with pytest.raises(ValueError, match="no per-epoch window"):
        task.noise_v5_star_fit(TaskContext("r", "star-fit", 0, 1, tmp_path / "o2"), **plain, window_column=True)


def test_v5_star_v2_run(monkeypatch):
    """v2: three genx stages (one white level, the spread, injections) on the re-cleaned epochs, cool stars only,
    the window column, the bins split at 12.85."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-star-v2")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    fit, spread, inj = run.stages
    assert run.name == "dr4-noise-v5-star-v2" and fit.count == spread.count == inj.count == 10
    assert [s.name for s in run.stages] == ["star-fit", "star-fit-spread", "star-inject"]
    for s in run.stages:
        c = s.config
        assert c["epochs"] == "dr4-quiet-window-v1/quiet-epochs/epochs.npz" and c["window_column"] is True
        assert c["labels"] == "dr4-quiet-labels-v0/cut/labels.npz" and c["max_teff"] == 6200.0
        assert c["g_edges"].split(",")[7] == "12.85" and len(c["g_edges"].split(",")) == 11
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1 and s.resources["mem"] == "6G"
    assert spread.config["white_spread"] is True and spread.config["start_run"] == "dr4-noise-v5-star-v1/star-fit"
    assert fit.config["start_run"] == inj.config["start_run"] == "dr4-noise-v5-star-v0/star-fit"
    assert inj.config["inject"] is True and "white_spread" not in fit.config
    validate_run(run)


@pytest.mark.slow
def test_v5_star_v1_read_runs_on_the_task_s_own_files(tmp_path, monkeypatch):
    """Study 124's v1 read (``noise_v5_star_v1_figures``) on files the task writes: v0's fit, v1's fit started from it
    and v1's injections for one small bin, the quiet stars' sources and a scan law; the verdict's four tests, each
    star's ω̄ against G, M_G and the scan directions, the figures and numbers; then the scan-angle reads on the same
    stars (``noise_v1_scan_figures``)."""
    import importlib.util
    import sys
    from pathlib import Path

    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import commanded_scan_law_columns
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    root = tmp_path / "root"
    for sub in ("notes", "figures", "data/runs"):
        (root / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(root))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    opts = _v5_small_bin(tmp_path, monkeypatch, n_star=80)
    runs = root / "data" / "runs"
    task.noise_v5_star_fit(TaskContext("v0", "star-fit", 0, 1, runs / "dr4-noise-v5-star-v0"), **opts)
    v1 = {"white_spread": True, "start_run": str(runs / "dr4-noise-v5-star-v0" / "star-fit")}
    task.noise_v5_star_fit(TaskContext("v1", "star-fit", 0, 1, runs / "dr4-noise-v5-star-v1"), **opts, **v1)
    task.noise_v5_star_fit(TaskContext("v1", "star-inject", 0, 1, runs / "dr4-noise-v5-star-v1"), **opts, **v1,
                           inject=True)
    rng = np.random.default_rng(0)
    n = 80
    src = runs / "dr4-mirror-quiet-v0" / "merge"
    src.mkdir(parents=True)
    np.savez(src / "quiet_sources.npz", source_id=np.arange(n) * 7919 + 11, phot_g_mean_mag=rng.uniform(12.0, 12.5, n),
             parallax=rng.uniform(0.5, 3.0, n), ra=rng.uniform(0, 360, n), dec=rng.uniform(-60, 60, n))
    law = NominalScanningLaw()
    (runs / "dr4-mirror-late-v0" / "scan-law").mkdir(parents=True)
    ScanLaw.from_table(commanded_scan_law_columns(law, law.t), every=1).write(
        runs / "dr4-mirror-late-v0" / "scan-law" / "scan_law.npz")
    (root / "data" / "numbers.json").write_text("{}")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    out = s124.noise_v5_star_v1_figures(write=True)
    ver = out["verdict"]
    assert set(ver["tests"]) == {"1_injections", "2_pit", "3_var_z", "4_beats_v0"} and len(ver["bins"]) == 1
    assert ver["pulls"]["n"] > 10 and "tau_w" in json.loads(
        next((runs / "dr4-noise-v5-star-v1" / "star-inject").glob("*.json")).read_text())["fit"]["errors"]
    reads = out["reads"]
    assert {"m_g", "scan", "second_group"} <= set(reads) and reads["scan"]["stars"] == n
    for f in ("vso01_white_spread_and_outliers", "vso02_pit_and_loglike", "vso03_heldout_var_z",
              "vso04_white_level_reads"):
        assert (root / "figures" / f"{f}.pdf").exists()
    assert out["numbers"]["vsoBins"] == "1" and "vsoRhoScan" in out["numbers"]
    # the scan-angle reads on the same stars (their times are not real transits: ψ drawn at random)
    from gaia_asteroseismology.tasks import slow_excess
    monkeypatch.setattr(slow_excess, "scan_angles", lambda law, t, u: rng.uniform(-np.pi, np.pi, len(t)))
    inputs = {k: opts[k] for k in ("epochs", "flags", "sources", "instrument", "windows")}
    scan = s124.noise_v1_scan_figures(write=True, inputs=inputs, examples=2)
    used = scan["stars_used"]["two"] + scan["stars_used"]["rest"]
    assert used == len(scan["stars"]) > 20 and len(scan["pair_corr"]["rest"]) == 9
    p = np.array([r["p"] for r in scan["stars"]])
    assert 0.0 <= p.min() and p.max() <= 1.0 and abs(np.median(p) - 0.5) < 0.25   # no scan signal planted
    assert abs(np.mean(scan["pair_corr"]["rest"])) < 0.1
    assert (root / "figures" / "vsp01_scan_angle_correlation.pdf").exists()


def _s124(monkeypatch, which):
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("STUDY124_RUN", which)
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    return s124


def test_instrument_v2_run(monkeypatch):
    """``STUDY124_RUN=instrument-v2`` (T1.35 (2) (a), (b)): the error table with the sky term from bright-v0, then
    giants-v1 with its curves and the quiet refit's 1-day drift; 2 genx jobs of 1 core."""
    s124 = _s124(monkeypatch, "instrument-v2")
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-instrument-giants-v2" and list(st) == ["errors", "instrument"]
    assert st["errors"].config["instrument"] == s124.INSTRUMENT and st["errors"].config["folds"] == 8
    assert st["instrument"].config["drift"] == "dr4-quiet-refit-v2/unflagged/instrument.npz"
    assert st["instrument"].config["instrument"] == "dr4-instrument-giants-v1/instrument/instrument.npz"
    assert st["instrument"].depends_on == ("errors",)
    for s in run.stages:
        assert s.count == 1 and s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1


def test_quiet_window_run(monkeypatch):
    """``STUDY124_RUN=quiet-window``: the 256 quiet raw batches re-cleaned, 6 a task, then the quiet epochs."""
    run = _s124(monkeypatch, "quiet-window").run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-quiet-window-v1" and list(st) == ["clean-quiet", "quiet-epochs"]
    assert st["clean-quiet"].count == 43 and st["clean-quiet"].config["per_task"] == 6
    assert st["quiet-epochs"].config == {"clean": "dr4-quiet-window-v1/clean-quiet", "batches": 256}
    assert st["quiet-epochs"].depends_on == ("clean-quiet",)


@pytest.mark.parametrize("inject", [False, True])
def test_v5_star_fit_task_v3_periods_saturation_and_the_ratio_cut(tmp_path, monkeypatch, inject):
    """v3: ``noise-v5-periods`` finds the stars with a planted 3 d sinusoid against the noise model of a per-star fit;
    ``noise-v5-star-fit --periods-run`` leaves them out (and, injecting, cuts the draws by the same threshold),
    ``--max-ratio`` drops the epochs of large error ratio and ``--saturation-column`` gives the stars whose shape rises
    their column."""
    import json
    opts = _v5_small_bin(tmp_path, monkeypatch, n_star=60, n_ep=70)
    with np.load(opts["epochs"]) as z:
        arrays = dict(z)
    rng = np.random.default_rng(5)
    planted = np.arange(arrays["y"].shape[0]) % 6 == 0
    arrays["y"] = arrays["y"] + planted[:, None] * 6e-3 * np.sin(2 * np.pi * arrays["t"] / 3.0)
    big = rng.random(arrays["y"].shape) < 0.1
    arrays["sigma"] = np.where(big, arrays["sigma"] * rng.choice([2.0, 4.0], arrays["y"].shape), arrays["sigma"])
    arrays["y"] = arrays["y"] + big * 1e-3
    np.savez(opts["epochs"], **arrays)
    v0 = tmp_path / "v0"
    task.noise_v5_star_fit(TaskContext("r0", "star-fit", 0, 1, v0), **opts)
    star_opts = {**opts, "saturation_column": True, "max_ratio": 3.0}
    per = tmp_path / "per"
    res = task.noise_v5_periods(TaskContext("p", "periods", 0, 1, per), **{**star_opts, "theta_run": str(v0 / "star-fit")})
    with np.load(per / "periods" / "periods_0000.npz") as P:
        found = dict(zip(P["source_id"].tolist(), P["periodic"].tolist(), strict=True))
        assert np.mean(P["f_null"] > P["f_cut"]) == pytest.approx(0.01, abs=0.02)
    sid = arrays["source_id"]
    assert all(found[s] for s in sid[planted].tolist())
    assert sum(found[s] for s in sid[~planted].tolist()) <= 3 and res["periodic"] == sum(found.values())
    out = tmp_path / "out"
    stage = "star-inject" if inject else "star-fit"
    task.noise_v5_star_fit(TaskContext("r", stage, 0, 1, out), **star_opts, inject=inject,
                           periods_run=str(per / "periods"))
    out_json = json.loads((out / stage / f"{'star_inject' if inject else 'star_fit'}_0000.json").read_text())
    kept = ~np.array([found[s] for s in sid.tolist()])
    assert out_json["periodic"] == sum(found.values())
    assert out_json["ratio_dropped"] == int((arrays["sigma"][kept] > 3 * 8e-4).sum())
    assert min(out_json["saturation_stars"]) > 0 and out_json["saturation_column"] and out_json["max_ratio"] == 3.0
    if inject:
        assert "inject_periodic_dropped" in out_json
    else:
        assert not set(out_json["source_id"]) & {s for s, v in found.items() if v}


def test_v5_star_v3_run(monkeypatch):
    """v3: the periods stage on v2's stars and fit, then v2's three fits with the periodic stars out, the saturation
    column and the ratio cut, each after the periods; genx, 1 core."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-star-v3")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    assert run.name == "dr4-noise-v5-star-v3"
    assert [s.name for s in run.stages] == ["periods", "star-fit", "star-fit-spread", "star-inject"]
    per, fit, spread, inj = run.stages
    assert per.task == "noise-v5-periods" and per.depends_on == () and per.resources["time"] == "00:45:00"
    assert per.config["theta_run"] == "dr4-noise-v5-star-v2/star-fit" and "start_run" not in per.config
    for s in run.stages:
        c = s.config
        assert s.count == 10 and c["saturation_column"] is True and c["max_ratio"] == 3.0 and c["window_column"]
        assert c["epochs"] == "dr4-quiet-window-v1/quiet-epochs/epochs.npz" and c["max_teff"] == 6200.0
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1 and s.resources["mem"] == "6G"
    for s in (fit, spread, inj):
        assert s.depends_on == ("periods",) and s.config["periods_run"] == "dr4-noise-v5-star-v3/periods"
    assert spread.config["start_run"] == "dr4-noise-v5-star-v2/star-fit-spread" and spread.config["white_spread"]
    assert inj.config["inject"] is True and fit.config["start_run"] == "dr4-noise-v5-star-v2/star-fit"
    validate_run(run)


def test_v5_star_v3_r1_run(monkeypatch):
    """v3-r1: v3's four stages on bins 6 and 9 only, 2 tasks each, the fits reading this run's periods."""
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "noise-v5-star-v3-r1")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    assert run.name == "dr4-noise-v5-star-v3-r1"
    assert [s.name for s in run.stages] == ["periods", "star-fit", "star-fit-spread", "star-inject"]
    for s in run.stages:
        assert s.count == 2 and s.config["bins"] == "6,9" and s.resources["partition"] == "genx"
    for s in run.stages[1:]:
        assert s.config["periods_run"] == "dr4-noise-v5-star-v3-r1/periods" and s.depends_on == ("periods",)
    validate_run(run)


def test_star_fit_files_are_named_by_bin(tmp_path, monkeypatch):
    """With ``--bins``, index 0 takes the chosen bin: it starts from the start run's file for that bin and writes its
    own under the bin's number."""
    import json
    opts = _v5_small_bin(tmp_path, monkeypatch)
    opts["g_edges"] = "11.0,12.0,12.5"                 # the fixture's stars (G 12.2) in bin 1
    fit = tmp_path / "fit"
    (fit / "bin_0001.json").write_text((fit / "bin_0000.json").read_text())
    v0 = tmp_path / "v0"
    task.noise_v5_star_fit(TaskContext("r0", "star-fit", 1, 2, v0), **opts)
    assert (v0 / "star-fit" / "star_fit_0001.json").exists()
    out = tmp_path / "out"
    task.noise_v5_star_fit(TaskContext("r", "star-fit", 0, 1, out), **opts, bins="1", start_run=str(v0 / "star-fit"))
    res = json.loads((out / "star-fit" / "star_fit_0001.json").read_text())
    assert res["bin"] == 1 and res["start_run"].endswith("star-fit")


def test_evolved_band_is_between_the_two_margins():
    """v4's margin band: MS − HI ≤ M_G < MS − LO, with the parallax cut; the band and ``evolved(HI)`` split
    ``evolved(LO)``."""
    colour = np.full(5, 1.0)
    ms = task.main_sequence(1.0)
    mg = ms - np.array([0.2, 0.6, 0.9, 1.2, 0.7])
    plx = 100 * 10 ** ((mg - 10.0) / 5)                 # G = 10 throughout
    err = plx / 10
    err[4] = plx[4]                                    # ϖ/σ = 1: out
    band = task.evolved_band(np.full(5, 10.0), colour, plx, err, (0.5, 1.0))
    assert band.tolist() == [False, True, True, False, False]
    lo, hi = (task.evolved(np.full(5, 10.0), colour, plx, err, m) for m in (0.5, 1.0))
    assert np.array_equal(lo, band | hi) and not np.any(band & hi)


def test_v5_star_fit_task_v4_kernel_r0_colour_thirds_and_margin(tmp_path, monkeypatch):
    """v4: ``--sat-kernel`` fits κ_s, ℓ_s; ``--r0 a,b`` gives index i bin i // 2 and r₀ i mod 2 (its own file);
    ``--colour-thirds`` index i the bin's colour third i mod 3, κ_W and ℓ_W refitted and the rest held at the start
    run's fit, found as the last of a comma list that has the bin; ``--margin-band`` fits in full and then the thirds."""
    opts = _v5_small_bin(tmp_path, monkeypatch, n_star=90, n_ep=60)
    with np.load(opts["epochs"]) as z:
        arrays = dict(z)
    rng = np.random.default_rng(8)
    big = rng.random(arrays["y"].shape) < 0.25
    arrays["sigma"] = np.where(big, arrays["sigma"] * rng.uniform(1.6, 2.3, arrays["y"].shape), arrays["sigma"])
    arrays["bp_rp"] = rng.uniform(0.9, 1.6, arrays["y"].shape[0])
    np.savez(opts["epochs"], **arrays)
    sat = {**opts, "saturation_column": True}
    v4 = tmp_path / "v4"
    task.noise_v5_star_fit(TaskContext("v4", "star-fit", 0, 1, v4), **sat, sat_kernel=True)
    fit = json.loads((v4 / "star-fit" / "star_fit_0000.json").read_text())
    assert fit["sat_kernel"] and {"kappa_s", "ell_s"} <= set(fit["fit"]["theta"])
    assert 0.1 <= fit["fit"]["theta"]["ell_s"] <= 10 and fit["fit"]["errors"]["kappa_s"] is not None
    assert fit["r0"] == pytest.approx(1.465)

    r0 = tmp_path / "r0"
    task.noise_v5_star_fit(TaskContext("r0", "star-fit-r0", 1, 2, r0), **sat, r0="1.2,2.4")
    res = json.loads((r0 / "star-fit-r0" / "star_fit_0000_r0240.json").read_text())
    assert res["r0"] == 2.4 and not res["sat_kernel"] and "kappa_s" not in res["fit"]["theta"]
    assert min(fit["saturation_stars"]) > 0 and res["saturation_stars"] == [0, 0]   # r < 2.3: none rise past 2.4

    col = tmp_path / "col"
    start = f"{tmp_path / 'nowhere'},{v4 / 'star-fit'}"
    task.noise_v5_star_fit(TaskContext("c", "star-fit-colour", 2, 3, col), **sat, sat_kernel=True,
                           colour_thirds=True, start_run=start)
    res = json.loads((col / "star-fit-colour" / "star_fit_0000_colour2.json").read_text())
    assert res["colour_third"] == 2 and res["start_file"].endswith("v4/star-fit/star_fit_0000.json")
    edges = res["colour_edges"]
    assert sum(res["stars"]) == int(np.sum(arrays["bp_rp"] >= edges[1]))
    th, th0 = res["fit"]["theta"], fit["fit"]["theta"]
    for k in ("s", "j", "tau_o", "kappa_s", "ell_s"):
        assert th[k] == pytest.approx(th0[k], rel=1e-9), k
    assert res["fit"]["nu"] == pytest.approx(fit["fit"]["nu"]) and set(res["fit"]["held"]) >= {"s", "nu", "kappa_s"}
    assert "kappa_w" not in res["fit"]["held"] and res["fit"]["errors"]["kappa_w"] is not None

    mar = tmp_path / "mar"
    task.noise_v5_star_fit(TaskContext("m", "star-fit-margin", 0, 1, mar), **sat, sat_kernel=True,
                           margin_band="0.5,1.0", start_run=str(v4 / "star-fit"))
    res = json.loads((mar / "star-fit-margin" / "star_fit_0000.json").read_text())
    assert res["margin_band"] == [0.5, 1.0] and len(res["colour_third_fits"]) == 3
    assert all(set(t["fit"]["held"]) >= {"s", "nu"} for t in res["colour_third_fits"])
    with pytest.raises(ValueError):
        task.noise_v5_star_fit(TaskContext("x", "x", 0, 3, tmp_path / "x"), **sat, colour_thirds=True)


def test_v5_star_v4_run(monkeypatch):
    """v4: 5 genx jobs of 1 core: star-fit (K_sat) and star-fit-r0 (15: three r₀ at bins 1–5) from v3's fits, bins 6
    and 9 from v3's rerun; star-inject, star-fit-colour (30) and star-fit-margin (5, bins 0–4) after star-fit, from it."""
    from gaia_asteroseismology.tasks import validate_run
    run = _s124(monkeypatch, "noise-v5-star-v4").run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-v5-star-v4" and len(run.stages) == 5
    assert {k: s.count for k, s in st.items()} == {"star-fit": 10, "star-fit-r0": 15, "star-inject": 10,
                                                    "star-fit-colour": 30, "star-fit-margin": 5}
    v3 = "dr4-noise-v5-star-v3/star-fit,dr4-noise-v5-star-v3-r1/star-fit"
    for s in run.stages:
        c = s.config
        assert s.task == "noise-v5-star-fit" and s.resources["partition"] == "genx"
        assert s.resources["cpus_per_task"] == 1 and s.resources["mem"] == "6G"
        assert c["periods_run"] == "dr4-noise-v5-star-v3/periods,dr4-noise-v5-star-v3-r1/periods"
        assert c["saturation_column"] is True and c["max_ratio"] == 3.0 and c["window_column"]
        assert c["epochs"] == "dr4-quiet-window-v1/quiet-epochs/epochs.npz" and c["max_teff"] == 6200.0
    assert st["star-fit"].config["sat_kernel"] and st["star-fit"].config["start_run"] == v3
    assert st["star-fit"].depends_on == () and st["star-fit-r0"].depends_on == ()
    r0 = st["star-fit-r0"].config
    assert r0["r0"] == "1.2,1.8,2.4" and r0["bins"] == "1,2,3,4,5" and not r0.get("sat_kernel")
    assert r0["start_run"] == v3
    for k in ("star-inject", "star-fit-colour", "star-fit-margin"):
        assert st[k].depends_on == ("star-fit",) and st[k].config["sat_kernel"]
        assert st[k].config["start_run"] == "dr4-noise-v5-star-v4/star-fit"
    assert st["star-inject"].config["inject"] is True and st["star-fit-colour"].config["colour_thirds"] is True
    assert st["star-fit-margin"].config["margin_band"] == "0.5,1.0"
    assert st["star-fit-margin"].config["bins"] == "0,1,2,3,4"
    validate_run(run)


def test_v5_star_fit_task_arms(tmp_path, monkeypatch):
    """v5: ``--arms a,b`` gives index i bin i // 2 and arm i mod 2 (its own file, its terms free); the inject stage
    starts from the "all"-like arm's file through ``--start-arm``; the ψ arms refuse to run without a scan law."""
    opts = _v5_small_bin(tmp_path, monkeypatch, n_star=60, n_ep=60)
    with np.load(opts["epochs"]) as z:
        arrays = dict(z)
    arrays["bp_rp"] = np.random.default_rng(9).uniform(0.9, 1.4, arrays["y"].shape[0])
    np.savez(opts["epochs"], **arrays)
    out = tmp_path / "v5"
    task.noise_v5_star_fit(TaskContext("v5", "star-fit", 0, 2, out), **opts, arms="visit,colour")
    task.noise_v5_star_fit(TaskContext("v5", "star-fit", 1, 2, out), **opts, arms="visit,colour")
    vis = json.loads((out / "star-fit" / "star_fit_0000_visit.json").read_text())
    col = json.loads((out / "star-fit" / "star_fit_0000_colour.json").read_text())
    assert vis["arm"] == "visit" and "kappa_v" in vis["fit"]["free"] and "slope_w" not in vis["fit"]["free"]
    assert col["arm"] == "colour" and 0.2 <= col["fit"]["theta"]["slope_w"] <= 5.0
    inj = tmp_path / "inj"
    task.noise_v5_star_fit(TaskContext("i", "star-inject", 0, 1, inj), **opts, inject=True, arms="colour",
                           start_run=str(out / "star-fit"), start_arm="colour")
    res = json.loads((inj / "star-inject" / "star_inject_0000_colour.json").read_text())
    assert res["start_file"].endswith("star_fit_0000_colour.json")
    assert res["truth"]["slope_w"] == pytest.approx(col["fit"]["theta"]["slope_w"])
    with pytest.raises(ValueError, match="scan-law"):
        task.noise_v5_star_fit(TaskContext("x", "x", 0, 1, tmp_path / "x"), **opts, arms="psi")
    with pytest.raises(ValueError, match="arms"):
        task.noise_v5_star_fit(TaskContext("x", "x", 0, 1, tmp_path / "x"), **opts, arms="weeks")


def test_v5_star_v5_run(monkeypatch):
    """v5: 2 genx jobs of 1 core: star-fit (50: 10 bins × 5 arms) from v3's fits with the scan law; star-inject (10)
    after it, from its "all" arm."""
    from gaia_asteroseismology.tasks import validate_run
    run = _s124(monkeypatch, "noise-v5-star-v5").run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-noise-v5-star-v5" and {k: s.count for k, s in st.items()} == {"star-fit": 50,
                                                                                          "star-inject": 10}
    for s in run.stages:
        c = s.config
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
        assert c["scan_law"] == "dr4-mirror-late-v0/scan-law/scan_law.npz" and c["saturation_column"] is True
        assert c["periods_run"] == "dr4-noise-v5-star-v3/periods,dr4-noise-v5-star-v3-r1/periods"
        assert not c.get("sat_kernel")
    assert st["star-fit"].config["arms"] == "visit,day,psi,colour,all"
    assert st["star-fit"].config["start_run"] == "dr4-noise-v5-star-v3/star-fit,dr4-noise-v5-star-v3-r1/star-fit"
    inj = st["star-inject"]
    assert inj.depends_on == ("star-fit",) and inj.config["inject"] is True and inj.config["arms"] == "all"
    assert inj.config["start_run"] == "dr4-noise-v5-star-v5/star-fit" and inj.config["start_arm"] == "all"
    validate_run(run)
