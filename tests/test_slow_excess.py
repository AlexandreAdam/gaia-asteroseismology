"""The slow-term measurement (``observations.slow_excess``, ``tasks.slow_excess``): white noise gives no rise, a slow term
of variance κ² gives 2κ², a star's own signal does not push its pairs out as outliers, the scan-angle bins are filled,
the cells follow G, colour and luminosity, and study 124's run is wired as planned."""
import json

import numpy as np
import pytest

from gaia_asteroseismology.observations import slow_excess as slow
from gaia_asteroseismology.tasks import TaskContext
from gaia_asteroseismology.tasks import slow_excess as task


def _ou(rng, t, kappa, ell):
    x = np.zeros(t.size)
    x[0] = rng.normal(0, kappa)
    for j in range(1, t.size):
        r = np.exp(-(t[j] - t[j - 1]) / ell)
        x[j] = r * x[j - 1] + np.sqrt(1 - r * r) * rng.normal(0, kappa)
    return x


def test_white_noise_has_no_rise_and_a_slow_term_has_two_kappa_squared():
    rng = np.random.default_rng(1)
    n, k = 600, 90
    t = np.sort(rng.uniform(1700, 3700, (n, k)), 1)
    s = np.full((n, k), 5e-4)
    s[:, ::7] = 2e-3
    y = s * rng.standard_normal((n, k))
    cell = np.repeat([0, 1], n // 2)
    for i in range(n // 2, n):
        y[i] += _ou(rng, t[i], 6e-4, 50.0)
    acc = slow.empty(2)
    slow.pair_sums(acc, t, y, s, np.ones((n, k), bool), cell, np.arange(n) % slow.SUBSETS)
    r = slow.excess(acc)
    assert abs(r["rise"][0, 0]) < 3 * r["rise_err"][0, 0] + 0.02
    assert r["rise"][1, 0] == pytest.approx(2 * 0.6 ** 2, rel=0.15)
    assert 10 < slow.half_lag(r["e"][1, 0]) < 200


def test_subsets_spread_gaia_like_source_ids():
    sid = (np.arange(5000, dtype=np.int64) << 35) + 4 * np.arange(5000)        # Gaia's low bits are not random
    counts = np.bincount(task.subsets(sid), minlength=slow.SUBSETS)
    assert counts.min() > 0.5 * counts.mean()


def test_cells_by_g_colour_and_luminosity():
    ge, ce, le = np.array([12.0, 13.0, 14.0]), np.array([1.0, 2.0]), np.array([0.0, 50.0, 500.0])
    c = task.cells(np.array([12.5, 13.5, 13.5, 15.0]), np.array([1.5, 1.5, 1.5, 1.5]),
                   np.array([10.0, 100.0, np.nan, 10.0]), ge, ce, le)
    assert c.tolist() == [0, 3 + 1, 3 + 2, -1]                  # 3 luminosity cells a (G, colour): 2 bins and no FLAME


class StubLaw:
    """A spin axis always perpendicular to the stars at (ra, dec) = (0, 0), turning with time so that ψ changes."""

    def covers(self, t, fov):
        return np.ones(np.shape(t), bool)

    def axis_at(self, t, fov):
        from gaia_asteroseismology.coordinates import radec_to_ecliptic_unit_vector
        u = radec_to_ecliptic_unit_vector(0.0, 0.0)
        a = np.cross(u, [0.0, 0.0, 1.0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        ph = 2 * np.pi * np.asarray(t) / 63.0
        return np.cos(ph)[:, None] * a + np.sin(ph)[:, None] * b


def fake_inputs(tmp_path, n_stars=40, n=80, seed=0):
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("source_id", "g_obs_time", "g_flux", "g_flux_error")}
    for s in range(n_stars):
        v = np.sort(rng.uniform(1700, 3600, n // 2))
        t = np.sort(np.r_[v, v + 106.5 / 1440])                  # Gaia's visits: two fields 106.5 min apart
        y = 5e-4 * rng.standard_normal(n) + _ou(rng, t, 7e-4, 30.0) + 3e-3 * rng.standard_normal(n)   # own signal
        for k, v in (("source_id", np.full(n, 1000 + s)), ("g_obs_time", t), ("g_flux", 1e5 * (1 + y)),
                     ("g_flux_error", np.full(n, 50.0))):
            cols[k].append(v)
    (tmp_path / "list").mkdir()
    np.savez(tmp_path / "list" / "batch_0000.npz", **{f"e_{k}": np.concatenate(v) for k, v in cols.items()})
    ids = np.arange(1000, 1000 + n_stars)
    np.savez(tmp_path / "precut.npz", source_id=ids, phot_g_mean_mag=np.full(n_stars, 12.2),
             bp_rp=np.full(n_stars, 1.3), lum_flame=np.full(n_stars, 45.0), ra=np.zeros(n_stars),
             dec=np.zeros(n_stars))


def test_the_task_measures_the_slow_term_under_a_giant_signal(tmp_path, monkeypatch):
    from gaia_asteroseismology.observations import scan_law
    fake_inputs(tmp_path)
    monkeypatch.setattr(scan_law.ScanLaw, "read", classmethod(lambda cls, path, **k: StubLaw()))
    out = tmp_path / "run"
    s = task.slow_excess(TaskContext("r", "giants", 0, 1, out), batches=str(tmp_path / "list"), n_batches=1,
                         per_task=1, sources=str(tmp_path / "precut.npz"), scan_law="x", windows="kept")
    assert s["stars"] == 40 and s["pairs"] > 0
    m = task.slow_excess_merge(TaskContext("r", "giants-merge", 0, 1, out), from_stage="giants", from_count=1)
    assert m["stars"] == 40
    with np.load(out / "giants-merge" / "excess.npz") as f:
        ge, ce, le = f["g_edges"], f["colour_edges"], f["lum_edges"]
        c = int(task.cells(np.array([12.2]), np.array([1.3]), np.array([45.0]), ge, ce, le)[0])
        assert f["stars"][c] == 40
        assert f["rise_all"][c] == pytest.approx(2 * 0.7 ** 2, rel=0.35)     # a 3 ppt signal is not clipped away
        assert (f["pairs"][c, 1:].sum(-1) > 0).all()                         # pairs at Δψ 20–90° and > 90°
    assert json.loads((out / "giants" / "summary_0000.json").read_text())["batches"] == ["batch_0000.npz"]


def test_study_124_slow_excess_run_is_wired_as_planned(monkeypatch):
    import importlib.util
    from pathlib import Path

    from gaia_asteroseismology.tasks import validate_run
    monkeypatch.setenv("STUDY124_RUN", "slow-excess")
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    run = s124.run()
    st = {s.name: s for s in run.stages}
    assert run.name == "dr4-slow-excess-v0" and list(st) == ["giants", "giants-merge"]
    assert st["giants"].count * st["giants"].config["per_task"] == st["giants"].config["n_batches"] == 256
    assert st["giants"].config["sources"] == "dr4-mirror-late-v0/ap-merge/precut.npz"
    assert st["giants-merge"].config == {"from_stage": "giants", "from_count": st["giants"].count}
    for s in run.stages:
        assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    validate_run(run)


def test_slow_two_terms_leaves_out_empty_lag_bins():
    """An excess run on part of the mission reads 0 in its empty long-lag bins: with ``pairs`` they are left out, and
    the drift and weeks terms come back from the filled bins (dr4-noise-refit-periods-v0, 2026-12-09)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s124", Path(__file__).parent.parent / "studies" /
                                                  "124_giants_white_noise.py")
    s124 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s124)
    lag = np.sqrt(slow.LAG_EDGES[1:] * slow.LAG_EDGES[:-1])
    e = 0.3 + 2 * 2e-4 * lag + 2 * 0.3 ** 2 * (1 - np.exp(-lag / 20.0))
    pairs = np.full(lag.size, 5e4)
    e[-2:], pairs[-2:] = 0.0, 0.0                   # no pairs past 1000 d
    f = s124.slow_two_terms(e, np.full(lag.size, 0.01), pairs)
    assert f["D"] == pytest.approx(2e-4, rel=0.05) and f["kappa_w"] == pytest.approx(0.3, rel=0.05)
    assert f["errors"] is None                      # 4 filled bins for 4 parameters: no errors
    assert s124.slow_two_terms(e, np.full(lag.size, 0.01))["D"] < 1e-4    # the zeros pull it down without them


def test_stars_excess_is_pair_sums_over_quiet_stars():
    """``stars_excess``: the estimator on padded per-star arrays, with each star's median taken out."""
    rng = np.random.default_rng(2)
    n, k = 300, 80
    t = np.sort(rng.uniform(1700, 3700, (n, k)), 1)
    s = np.full((n, k), 5e-4)
    y = 0.01 * rng.standard_normal((n, 1)) + s * rng.standard_normal((n, k))     # a different median per star
    for i in range(n):
        y[i] += _ou(rng, t[i], 6e-4, 50.0)
    mask = np.ones((n, k), bool)
    mask[:, -10:] = False                                                         # padding
    r = slow.stars_excess(t, y, s, mask, task.subsets(np.arange(n) + 10 ** 15))
    assert r["rise"][0, 0] == pytest.approx(2 * 0.6 ** 2, rel=0.2)
