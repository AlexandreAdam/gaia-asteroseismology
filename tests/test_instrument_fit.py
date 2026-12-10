"""The instrument fit (``star_inference.instrument_fit``): a planted jitter per G bin, sky factors per pixel, an outlier
rate and a drift in time recovered from simulated quiet stars; the error scale as a check; the lookup and the file."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import instrument_fit as fit

PIXELS = np.array([5, 100, 700, 1500, 2300, 3000])
ETA = np.array([-0.3, -0.1, 0.0, 0.1, 0.2, 0.4])
EDGES = (8.0, 10.0, 12.0, 13.5)
J0 = np.array([0.0012, 0.0009, 0.0007])
GAUSS = {"outlier_floor": 0.0, "outlier_dof": np.inf}   # the shape ``simulate`` plants: Gaussian, 10 σ, no floor


def drift(t):
    return 1e-3 * np.sin(2 * np.pi * t / 400.0) + 5e-4 * (t > 1200)


def simulate(per_pixel=300, n=70, eps=0.02, scale=1.0, seed=0, with_drift=False, cauchy=False):
    rng = np.random.default_rng(seed)
    K = per_pixel * PIXELS.size
    p = np.repeat(np.arange(PIXELS.size), per_pixel)
    sid = PIXELS[p] * 4**8 * 2**35 + rng.integers(1, 2**30, K)
    G = rng.uniform(8.0, 13.5, K)
    gbin = np.searchsorted(EDGES, G, side="right") - 1
    sig = 1e-4 * 10 ** (0.2 * (G - 10))[:, None] * rng.uniform(0.5, 2.0, (K, n))
    j = J0[gbin] * np.exp(ETA[p] - np.average(ETA, weights=np.bincount(p)))
    e = rng.standard_normal((K, n)) * np.sqrt((scale * sig) ** 2 + j[:, None] ** 2)
    bad = rng.random((K, n)) < eps
    if cauchy:                                # the likelihood's: a Cauchy of scale (v + max(10 σ, 0.1)²)^½
        v = (scale * sig) ** 2 + j[:, None] ** 2
        e[bad] = rng.standard_cauchy(bad.sum()) * np.sqrt(v + np.maximum(10 * sig, 0.1) ** 2)[bad]
    else:
        e[bad] += rng.standard_normal(bad.sum()) * 10 * sig[bad]
    t = np.sort(rng.uniform(0, 2000, (K, n)), axis=1)
    y = 1 + rng.normal(0, 0.01, K)[:, None] + e + (drift(t) if with_drift else 0.0)
    stars = fit.QuietStars(sid, G, np.full(K, 1.0), y, sig, np.ones((K, n), bool), t)
    return stars, ETA - np.average(ETA, weights=np.bincount(p))


def test_recovers_planted_jitter_sky_and_outliers():
    stars, eta = simulate()
    m = fit.fit_instrument(stars, EDGES, (0.0, 2.0), iterations=3, log=lambda *_: None, **GAUSS)
    np.testing.assert_allclose(m.j0[:, 0], J0, rtol=0.03)
    np.testing.assert_allclose(m.eta[PIXELS], eta, atol=0.04)
    assert np.all(np.abs(m.eta[PIXELS] - eta) < 4 * m.eta_error[PIXELS])
    np.testing.assert_allclose(m.eps[:, 0], 0.02, atol=0.006)
    assert m.eta[0] == 0 and not np.isfinite(m.eta_error[0])      # an empty pixel: η = 0, no error
    assert np.all(m.j0_error[:, 0] < 0.02)



def test_the_default_fit_is_the_likelihoods_outlier_component():
    """Decision 1 (2026-12-05): by default the fit's outlier component is the per-star likelihood's (a Cauchy of width
    max(10 σ, 0.1)), so the ε it fits is the one the likelihood applies; outliers drawn from it are recovered."""
    from gaia_asteroseismology.star_inference.instrument_model import likelihood_instrument
    stars, eta = simulate(cauchy=True, seed=1)
    m = fit.fit_instrument(stars, EDGES, (0.0, 2.0), iterations=3, log=lambda *_: None)
    np.testing.assert_allclose(m.j0[:, 0], J0, rtol=0.03)
    np.testing.assert_allclose(m.eps[:, 0], 0.02, atol=0.006)
    inst = m.instrument_for(int(stars.source_id[0]), 11.0, 1.0, likelihood_instrument())
    assert inst.outlier_dof == 1.0 and inst.outlier_floor == 0.1

def test_recovers_a_planted_drift_and_the_jitter_beside_it():
    stars, _ = simulate(per_pixel=200, with_drift=True, seed=3)
    m = fit.fit_instrument(stars, EDGES, (0.0, 2.0), iterations=3, drift_bin=40.0, log=lambda *_: None, **GAUSS)
    curve = m.drift_curve()
    centres = 0.5 * (curve.edges[1:] + curve.edges[:-1])
    # the truth averaged over each bin, less its mean over the epochs (the stars' means absorb a constant)
    tt = stars.t.ravel()
    k = np.clip(np.searchsorted(curve.edges, tt, side="right") - 1, 0, curve.values.size - 1)
    truth = np.bincount(k, weights=drift(tt)) / np.bincount(k)
    truth -= np.average(truth, weights=np.bincount(k))
    pull = (curve.values - truth) / curve.errors
    assert np.sqrt(np.mean(pull**2)) < 1.5 and np.max(np.abs(pull)) < 4.5
    np.testing.assert_allclose(m.j0[:, 0], J0, rtol=0.03)
    # without the drift step the jitter swallows it
    plain = fit.fit_instrument(stars, EDGES, (0.0, 2.0), iterations=2, log=lambda *_: None, **GAUSS)
    assert plain.j0[0, 0] > 1.1 * J0[0] and plain.drift_curve() is None
    assert curve(np.array([-10.0, 5000.0]), [0, 0]).tolist() == [curve.values[0], curve.values[-1]]
    with pytest.raises(ValueError, match="G only"):
        curve([1.0], [1])
    inst = m.instrument_for(stars.source_id[0], 10.0, 1.0)
    np.testing.assert_allclose(inst.correct(centres[:3], [0, 0, 0], np.zeros(3)), -curve.values[:3])


def test_error_scale_check_recovers_a_scale_where_the_errors_vary():
    stars, _ = simulate(per_pixel=150, scale=1.3, seed=1)
    m = fit.fit_instrument(stars, EDGES, (0.0, 2.0), iterations=2, fit_scale=True, log=lambda *_: None, **GAUSS)
    # where σ matters (the faint bins) s is recovered; at the bright end, where the floor dominates, it is degenerate
    # with j₀ (A46, "No error scale"): its error in log s is large, whatever value it lands on
    for g in (1, 2):
        assert abs(np.log(m.scale[g, 0] / 1.3)) < 4 * m.scale_error[g, 0] + 0.02
    assert m.scale_error[2, 0] < 0.05 and m.scale_error[0, 0] > 0.3


def test_map_lookup_instrument_and_file(tmp_path):
    m = fit.InstrumentFit(np.array(EDGES), np.array([-np.inf, 1.0, np.inf]),
                      np.array([[1e-3, 2e-3], [np.nan, 2e-3], [5e-4, 1e-3]]), np.zeros((3, 2)),
                      np.full((3, 2), 0.01), np.ones((3, 2), np.int64))
    m.eta[7] = np.log(2.0)
    centres = [9.0, 11.0, 12.75]
    assert m.base(9.0, 0.5)[0] == pytest.approx(1e-3)
    assert m.base(11.0, 0.5)[0] == pytest.approx(np.exp(np.interp(11.0, [9.0, 12.75], np.log([1e-3, 5e-4]))))
    assert m.base(14.0, 1.5)[0] == pytest.approx(1e-3) and m.base(7.0, 1.5)[0] == pytest.approx(2e-3)
    sid = 7 * 4**8 * 2**35 + 12345
    assert fit.pixel_of(sid) == 7
    assert m.jitter(sid, centres[0], 0.5)[0] == pytest.approx(2e-3)
    inst = m.instrument_for(sid, 9.0, 0.5)
    assert inst.jitter == pytest.approx(2e-3) and inst.jitter_map is None and inst.outlier_rate == 0.01
    m.to_npz(tmp_path / "map.npz")
    back = fit.InstrumentFit.from_npz(tmp_path / "map.npz")
    np.testing.assert_array_equal(back.eta, m.eta)
    assert back.scale is None and back.jitter(sid, 9.0, 0.5)[0] == pytest.approx(2e-3)


def test_an_empty_bin_never_turns_the_outliers_off():
    """Audit D3: a bin with too few quiet stars has ε = NaN; the star takes its colour bin's nearest fitted G bin, else
    the median of the fitted bins, never the base's ε of zero; a star without G or colour is refused."""
    eps = np.array([[0.01, np.nan], [np.nan, np.nan], [0.03, np.nan]])
    m = fit.InstrumentFit(np.array(EDGES), np.array([-np.inf, 1.0, np.inf]),
                          np.full((3, 2), 1e-3), np.zeros((3, 2)), eps, np.ones((3, 2), np.int64))
    from gaia_asteroseismology.star_inference.instrument_model import likelihood_instrument
    assert m.instrument_for(1, 12.75, 0.5, likelihood_instrument()).outlier_rate == 0.03         # its own bin
    assert m.outlier_rate(11.0, 0.5) in (0.01, 0.03)                                        # the nearest fitted
    assert m.instrument_for(1, 11.0, 1.5, likelihood_instrument()).outlier_rate == pytest.approx(0.02)   # the median
    with pytest.raises(ValueError, match="bin is unknown"):
        m.instrument_for(1, np.nan, 0.5)
    none = fit.InstrumentFit(np.array(EDGES), np.array([-np.inf, np.inf]), np.full((3, 1), 1e-3), np.zeros((3, 1)),
                             np.full((3, 1), np.nan), np.ones((3, 1), np.int64))
    with pytest.raises(ValueError, match="no fitted outlier rate"):
        none.outlier_rate(11.0, 0.5)


def test_quiet_sample_cuts():
    ok = fit.quiet_sample(G=[10, 10, 10, 10, 14, 10], bp_rp=[0.8] * 6, parallax=[20, 2, 20, 20, 20, 20],
                          parallax_error=[0.1] * 6, ruwe=[1.0, 1.0, 2.0, 1.0, 1.0, 1.0], n_epochs=[70] * 6,
                          variable=[False, False, False, True, False, False])
    # 1: M_G = 10 + 5 log10(0.02) ≈ 1.5, a giant; 2: RUWE; 3: variable; 4: too faint
    assert list(ok) == [True, False, False, False, False, True]


def test_the_task_writes_the_map_and_the_check(tmp_path, monkeypatch):
    import json

    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    stars, _ = simulate(per_pixel=60, seed=2)
    np.savez(tmp_path / "epochs.npz", source_id=stars.source_id, G=stars.G, bp_rp=stars.colour, y=stars.y,
             sigma=stars.sigma, mask=stars.mask, t=stars.t)
    ctx = TaskContext("r", "fit", 0, 1, tmp_path / "out")
    get_task("instrument-fit").function(ctx, epochs=str(tmp_path / "epochs.npz"), iterations=2)
    m = fit.InstrumentFit.from_npz(tmp_path / "out" / "fit" / "instrument.npz")
    s = json.loads((tmp_path / "out" / "fit" / "summary.json").read_text())
    assert s["stars"] == stars.source_id.size and s["pixels_with_stars"] == PIXELS.size and "scale_check" in s
    assert s["drift_bins"] == m.drift.size and m.drift_curve() is not None
    assert np.isfinite(m.jitter(stars.source_id[:3], 10.0, 1.0)).all()
    assert s["held_out"] == 0 and s["hold_out_sky"] == "none"            # the base fit takes the whole sky (decision 4)
    from gaia_asteroseismology.validation import held_out_sky
    first = stars.source_id[:5]
    monkeypatch.setattr(held_out_sky, "held_out_by_sky", lambda sid, region: np.isin(np.asarray(sid), first))
    get_task("instrument-fit").function(TaskContext("r", "fit-held", 0, 1, tmp_path / "out"),
                                        epochs=str(tmp_path / "epochs.npz"), iterations=1, no_scale_check=True,
                                        hold_out_sky="test")
    s = json.loads((tmp_path / "out" / "fit-held" / "summary.json").read_text())
    assert s["held_out"] == 5 and s["stars"] == stars.source_id.size - 5


def test_the_task_drops_the_common_windows_a_file_kept(tmp_path):
    import json

    from gaia_asteroseismology.observations.common_dimming import (
        CURRENT_WINDOWS,
        TIME_TO_BJD,
        in_common_windows,
    )
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    stars, _ = simulate(per_pixel=20, seed=3)
    t = np.array(stars.t, float)
    t[:, 0] = 7153.0 - TIME_TO_BJD               # inside dr4-w0's and dr4-w1's May 2015 window: the file "kept" them
    np.savez(tmp_path / "epochs.npz", source_id=stars.source_id, G=stars.G, bp_rp=stars.colour, y=stars.y,
             sigma=stars.sigma, mask=stars.mask, t=t)
    for name, keep in (("drop", False), ("keep", True)):
        get_task("instrument-fit").function(TaskContext("r", name, 0, 1, tmp_path / "out"), iterations=1,
                                            epochs=str(tmp_path / "epochs.npz"), no_scale_check=True,
                                            keep_common_windows=keep)
    drop, keep = (json.loads((tmp_path / "out" / n / "summary.json").read_text()) for n in ("drop", "keep"))
    expected = int((np.asarray(stars.mask) & in_common_windows(t)).sum())
    assert drop["windows_dropped"] == expected >= int(np.asarray(stars.mask)[:, 0].sum()) > 0
    assert drop["common_windows"] == CURRENT_WINDOWS and keep["common_windows"] == "kept"
    assert keep["windows_dropped"] == 0


def test_quiet_stars_carry_the_af_window_class():
    ys = [np.ones(3), np.ones(2), np.ones(3)]
    stars = fit.QuietStars.from_lists([1, 2, 3], [12.9, 13.0, 12.8], [1.0, 1.1, 1.2], ys, [0.01 * y for y in ys],
                                      windows=[np.array([0, 1, 0]), None, np.array([1, 1, 0])])
    assert stars.window.tolist() == [[0, 1, 0], [-1, -1, -1], [1, 1, 0]]          # −1: padding or unknown
    assert stars.arrays()["window"] is stars.window
    assert stars.subset(np.array([True, False, True])).window.tolist() == [[0, 1, 0], [1, 1, 0]]
    assert "window" not in fit.QuietStars.from_lists([1], [12.0], [1.0], ys[:1], ys[:1]).arrays()


def test_quiet_stars_read_the_af_window_class_from_a_light_curve_file(tmp_path):
    from gaia_asteroseismology.observations import gaia_epochs as ge
    n, rng = 40, np.random.default_rng(0)
    cols = {"source_id": np.repeat([11, 22], n), "transit_id": np.tile(np.arange(n, dtype=np.int64), 2),
            "g_n_obs": np.full(2 * n, 9), "transit_acq_flags": (rng.random(2 * n) < 0.3).astype(int) << 4,
            "transit_proc_flags": np.zeros(2 * n, int), "phot_ccd_proc_flags": np.zeros((2 * n, 12), int),
            "xp_ccd_info_flags": np.zeros((2 * n, 2), int)}
    for b in ("g", "bp", "rp"):
        cols[f"{b}_obs_time"] = np.tile(np.arange(n, dtype=float), 2)
        cols[f"{b}_flux"], cols[f"{b}_flux_error"] = 100 + rng.normal(0, 1, 2 * n), np.ones(2 * n)
    src = {"source_id": np.array([11, 22]), "ra": np.zeros(2), "dec": np.zeros(2),
           "G": np.array([12.9, 13.0]), "bp_rp": np.array([1.1, 1.2])}
    path = ge.write_exchange_file(tmp_path / "x.h5", src, ge.epoch_rows(cols, "DR4"), release="DR4",
                                  allow_no_scan_angle=True)
    stars, counts = fit.QuietStars.from_lightcurve_files([path], min_epochs=30)
    assert counts["with_window"] == 2
    expected = (cols["transit_acq_flags"] >> 4).reshape(2, n)
    assert stars.window.tolist() == expected[np.argsort(np.argsort(stars.source_id))].tolist()
