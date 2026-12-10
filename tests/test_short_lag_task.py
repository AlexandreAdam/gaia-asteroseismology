"""The giants' own white noise from their short-lag pairs (``tasks.short_lag``, study 124): a planted white noise under a
signal that wanders over hours is recovered at zero lag between the linear and quadratic extrapolations, while the
pairs at either lag alone read it high; the tasks run on the simulated campaign's clean files."""
import json

import numpy as np
import pytest
from test_dr4_campaign import project, run_campaign  # noqa: F401  (the fixture and the campaign's driver)

from gaia_asteroseismology.tasks import short_lag as sl


def _star(rng, j, walk, sigma=5e-4, n=400):
    """Epochs in pairs at both lags (FoV 1 then FoV 2, 106.5 min; the next FoV 1 253.5 min later), with white noise
    σ and j and a random walk of ``walk`` rms per √day."""
    t, fov = [], []
    for k in range(n // 3):
        t0 = 10.0 * k
        t += [t0, t0 + sl.LAGS["short"], t0 + sl.LAGS["short"] + sl.LAGS["next"]]
        fov += [1, 2, 1]
    t, fov = np.array(t), np.array(fov)
    signal = np.zeros(t.size)
    for k in range(0, t.size, 3):                   # a walk within each visit (visits 10 days apart: independent)
        steps = np.diff(t[k:k + 3], prepend=t[k])
        signal[k:k + 3] = np.cumsum(rng.normal(0, walk * np.sqrt(np.maximum(steps, 1e-9))))
    y = signal + rng.normal(0, np.hypot(sigma, j), t.size)
    return t, y, np.full(t.size, sigma), fov


def test_zero_lag_recovers_the_white_noise_under_a_wandering_signal():
    rng = np.random.default_rng(1)
    j, walk = 8e-4, 3e-3
    stars = {"G": np.full(200, 11.0), "bp_rp": np.full(200, 2.0), "sigma": np.full(200, 5e-4),
             "j_applied": np.full(200, 7e-4), "short": [], "next": []}
    for _ in range(200):
        p = sl.star_pairs(*_star(rng, j, walk))
        stars["short"].append(p["short"])
        stars["next"].append(p["next"])
    table = sl.fit_bins(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 3.0))
    assert table["stars"][0] == 200
    assert table["j_short"][0] > j * 1.05 and table["j_next"][0] > table["j_short"][0]      # the walk adds with lag
    assert table["j0_linear"][0] <= j * 1.08 and table["j0_quadratic"][0] >= j * 0.92          # brackets the truth
    assert abs(table["j0_linear"][0] - j) / j < 0.1


def test_zero_lag_is_exact_for_a_linear_variance():
    l1, l2 = sl.LAGS["short"], sl.LAGS["next"]
    j0, slope = 1e-3, 4e-6
    lin, _ = sl.zero_lag(np.sqrt(j0**2 + slope * l1), np.sqrt(j0**2 + slope * l2))
    assert abs(lin - j0) < 1e-12


@pytest.mark.slow
def test_the_tasks_run_on_the_campaign_s_clean_files(project, tmp_path, monkeypatch):  # noqa: F811
    """Through the simulated campaign's clean-list and instrument: every giant inside the band (a thermometer file
    putting them all there) gives its pairs; the summary fits the bins that hold stars."""
    from gaia_asteroseismology.tasks.runner import execute
    out, _, _ = run_campaign(project, monkeypatch, through="instrument")
    sid = np.sort(project["giants"]["source_id"])
    np.savez(tmp_path / "thermometer.npz", source_id=sid, status=np.zeros(sid.size, int),
             ell=np.full(sid.size, 2.8), tau=np.full(sid.size, np.log10(4000.0)))
    opts = {"clean": str(out / "clean-list"), "batches": 1, "thermometer": str(tmp_path / "thermometer.npz"),
            "instrument": str(out / "instrument" / "instrument.npz"), "min_pairs": 1}
    r = execute("short-lag", run="s", stage="short-lag", index=0, count=1, output_root=tmp_path / "run", options=opts)
    r = r["result"]
    assert r["kept"] >= 1, r
    z = dict(np.load(tmp_path / "run" / "short-lag" / "short_lag_0000.npz"))
    assert z["short_count"].sum() == z["short_d"].size and np.all(np.isfinite(z["short_d"]))
    for name in sl.LAGS:                          # each pair keeps its two epochs' own columns (giants_noise_v2.md)
        assert np.allclose(z[f"{name}_sigma1"].astype(float) ** 2 + z[f"{name}_sigma2"].astype(float) ** 2, z[f"{name}_s2"],
                           rtol=1e-6)
        assert np.allclose(np.abs(z[f"{name}_t2"] - z[f"{name}_t1"]), sl.LAGS[name], atol=0.011)
        assert np.all(z[f"{name}_transit1"] != z[f"{name}_transit2"])
    rows = sl.read_pair_rows([tmp_path / "run" / "short-lag" / "short_lag_0000.npz"])
    assert rows["d"].size == z["short_d"].size and rows["star"].max() == z["source_id"].size - 1
    assert np.array_equal(rows["sigma1"], z["short_sigma1"])
    execute("short-lag-summary", run="s", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "short-lag", "from_count": 1})
    s = json.loads((tmp_path / "run" / "summary" / "summary.json").read_text())
    assert s["stars"] == r["kept"]


def test_the_giants_floor_raises_the_jitter_only_where_the_giants_need_it(tmp_path):
    """``InstrumentFit.with_giants`` and the task: j = max(j₀ e^η, j_g); a bin whose extrapolation reads 0 keeps the
    quiet stars' jitter; the floor survives the file."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks.runner import execute
    fit = InstrumentFit(g_edges=np.array([8.0, 10.0, 13.0]), colour_edges=np.array([0.5, 2.0, 6.0]),
                        j0=np.full((2, 2), 7e-4), j0_error=np.full((2, 2), 0.1), eps=np.full((2, 2), 0.01),
                        n_bin=np.full((2, 2), 100))
    fit.to_npz(tmp_path / "instrument.npz")
    table = {"G_lo": np.array([8.0, 8.0, 11.0, 11.0]), "G_hi": np.array([11.0, 11.0, 13.0, 13.0]),
             "c_lo": np.array([1.0, 2.5, 1.0, 2.5]), "c_hi": np.array([2.5, 6.0, 2.5, 6.0]),
             "j0_linear": np.array([0.0, 3e-3, 5e-4, 1.5e-3])}
    np.savez(tmp_path / "short_lag.npz", **table)
    execute("instrument-giants", run="g", stage="instrument", index=0, count=1, output_root=tmp_path / "run",
            options={"instrument": str(tmp_path / "instrument.npz"), "table": str(tmp_path / "short_lag.npz")})
    floored = InstrumentFit.from_npz(tmp_path / "run" / "instrument" / "instrument.npz")
    sid = np.array([0], np.int64)
    assert np.isclose(floored.jitter(sid, 9.0, 1.5)[0], 7e-4)          # the giants' 0 there: the quiet stars'
    assert np.isclose(floored.jitter(sid, 9.0, 3.0)[0], 3e-3)          # red: the giants' floor
    assert np.isclose(floored.jitter(sid, 12.0, 1.5)[0], 7e-4)         # the giants' 0.5 ppt is below: unchanged
    assert 1.5e-3 <= floored.jitter(sid, 12.0, 3.0)[0] <= 3e-3        # interpolated in G between the bins
    assert np.isclose(fit.jitter(sid, 9.0, 3.0)[0], 7e-4)              # without the floor, as before


def test_the_summary_drops_the_held_out_sky_and_refits_by_sky_fold(tmp_path):
    """``short-lag-summary --from-dir D --hold-out-sky test --folds 4``: another run's shards read, the held-out sky's
    stars dropped before anything is fitted (counted), and the table refitted with each sky sector left out."""
    from gaia_asteroseismology.tasks import provenance
    from gaia_asteroseismology.tasks.runner import execute
    from gaia_asteroseismology.validation.held_out_sky import fold_by_sky, held_out_by_sky
    rng = np.random.default_rng(5)
    sid = rng.integers(1, 2**59, 3000, dtype=np.int64) * 8          # spread over the sky (HEALPix from the id)
    held = held_out_by_sky(sid, "test")
    assert held.any() and (~held).any()
    stage = tmp_path / "other-run" / "short-lag"
    stage.mkdir(parents=True)
    for i, part in enumerate(np.array_split(np.arange(sid.size), 2)):
        out = {"source_id": sid[part], "G": np.full(part.size, 11.0), "bp_rp": np.full(part.size, 1.8),
               "sigma": np.full(part.size, 5e-4), "j_applied": np.full(part.size, 7e-4)}
        for name, scale in (("short", 1.0), ("next", 1.2)):
            n = 6
            out[f"{name}_count"] = np.full(part.size, n)
            out[f"{name}_start"] = np.arange(part.size) * n
            s2 = np.full(part.size * n, 2 * (5e-4) ** 2)
            out[f"{name}_s2"] = s2
            out[f"{name}_d"] = rng.normal(0, np.sqrt(s2 + 2 * (scale * 8e-4) ** 2))
        np.savez(stage / f"short_lag_{i:04d}.npz", **out)
        provenance.write_marker(stage, i, run="other-run", stage="short-lag", stage_hash="h", code="c", seconds=0.0,
                                result={})
    r = execute("short-lag-summary", run="v1", stage="summary", index=0, count=1, output_root=tmp_path / "v1",
                options={"from_dir": str(stage), "from_count": 2, "hold_out_sky": "test", "folds": 4})["result"]
    assert r["held_out_dropped"] == int(held.sum()) and r["stars"] == int((~held).sum())
    folds = dict(np.load(tmp_path / "v1" / "summary" / "short_lag_folds.npz"))
    assert folds["j0_linear"].shape[0] == 4
    assert folds["fold_stars"].sum() == int((fold_by_sky(sid, 4) >= 0).sum())
    assert r["fold_max_relative_departure"] < 0.5


def _error_stars(rng, n, colour, scale, floor, walk=4e-4):
    """Synthetic pairs: per epoch σ drawn over a factor ~3, true variance scale·σ² + floor², and a signal adding
    walk² × lag (days) to each pair's difference."""
    stars = {"source_id": rng.integers(1, 2**59, n, dtype=np.int64) * 8, "G": np.full(n, 11.0),
             "bp_rp": np.full(n, colour), "sigma": np.full(n, 6e-4), "j_applied": np.full(n, 7e-4),
             "short": [], "next": []}
    for _ in range(n):
        for name in ("short", "next"):
            m = 12
            s1, s2 = rng.uniform(3e-4, 1e-3, m), rng.uniform(3e-4, 1e-3, m)
            var = scale * (s1**2 + s2**2) + 2 * floor**2 + walk**2 * sl.LAGS[name] * 24
            stars[name].append((rng.normal(0, np.sqrt(var)), s1**2 + s2**2))
    return stars


def test_the_error_table_recovers_each_bin_s_scale_and_floor():
    """Two bins with different truths (blue: errors overstated, red: understated): the table's zero-lag line recovers
    each scale and floor; the cross-validated pulls have unit width."""
    rng = np.random.default_rng(7)
    blue = _error_stars(rng, 2000, 1.5, 0.6, 7e-4)
    red = _error_stars(rng, 2000, 3.0, 2.5, 1.5e-3)
    stars = {k: (np.concatenate([blue[k], red[k]]) if not isinstance(blue[k], list) else blue[k] + red[k])
             for k in blue}
    t = sl.error_table(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 2.0, 4.0), n_cells=4, min_pairs=100)
    # where the floor dominates (blue) the scale and the floor trade off: each loosely, their sum's variance tightly
    assert abs(t["scale"][0, 0] - 0.6) < 0.3 and abs(t["scale"][0, 1] - 2.5) < 0.5
    assert abs(t["floor"][0, 0] - 7e-4) < 2e-4 and abs(t["floor"][0, 1] - 1.5e-3) < 4e-4
    v_true = 0.6 * 5e-7 + 4.9e-7                                   # at σ̄² = 5e-7, the blue bin's middle
    assert abs(t["scale"][0, 0] * 5e-7 + t["floor"][0, 0] ** 2 - v_true) / v_true < 0.08
    half = np.arange(4000) % 2 == 0
    train = sl.error_table(sl.subset(stars, half), g_edges=(10.0, 12.0), colour_edges=(1.0, 2.0, 4.0), n_cells=4,
                           min_pairs=100, edges_from=t)
    width = sl.fold_pulls(sl.subset(stars, ~half), train, n_cells=4)
    assert np.isfinite(width).sum() == 8 and np.all(np.abs(width - 1.0) < 0.1)


def test_the_instrument_takes_the_error_model():
    """``with_error_model``: the star's InstrumentModel carries the scale, its jitter the floor (times the sky factor);
    the noise variance is s σ² + j²; a colour bin without a fit keeps the old rule."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    fit = InstrumentFit(g_edges=np.array([8.0, 13.0]), colour_edges=np.array([0.5, 6.0]), j0=np.full((1, 1), 7e-4),
                        j0_error=np.full((1, 1), 0.1), eps=np.full((1, 1), 0.01), n_bin=np.full((1, 1), 100))
    model = fit.with_error_model([8.0, 13.0], [1.0, 2.5, 6.0], [[0.6, 2.4]], [[5e-4, np.nan]])
    inst = model.instrument_for(0, 11.0, 1.8)
    assert np.isclose(inst.error_scale, 0.6) and np.isclose(inst.jitter, 5e-4)
    assert np.isclose(inst.noise_variance(np.array([1e-3]), 0)[0], 0.6 * 1e-6 + 2.5e-7)
    red = model.instrument_for(0, 11.0, 3.0)                       # no floor fitted there: the old jitter, scale 1
    assert np.isclose(red.error_scale, 1.0) and np.isclose(red.jitter, 7e-4)


def _tail_stars(rng, n, colour, k, tail_from=8e-4, tail_k=1.5, walk=4e-4):
    """Synthetic pairs whose truth is no line: per epoch variance (k σ)², times tail_k² above ``tail_from``."""
    stars = {"source_id": rng.integers(1, 2**59, n, dtype=np.int64) * 8, "G": np.full(n, 11.0),
             "bp_rp": np.full(n, colour), "sigma": np.full(n, 6e-4), "j_applied": np.full(n, 7e-4),
             "short": [], "next": []}

    def var(s):
        return (k * s) ** 2 * np.where(s > tail_from, tail_k**2, 1.0)
    for _ in range(n):
        for name in ("short", "next"):
            m = 12
            s1, s2 = rng.uniform(3e-4, 1.2e-3, m), rng.uniform(3e-4, 1.2e-3, m)
            tot = var(s1) + var(s2) + walk**2 * sl.LAGS[name] * 24
            stars[name].append((rng.normal(0, np.sqrt(tot)), s1**2 + s2**2))
    return stars


@pytest.mark.xfail(strict=True, reason="a pair's two epochs carry different reported errors (a factor ~1.7 on DR4): a "
                   "curve against the pair's mean error blurs the tail; the per-epoch curve needs each epoch's error "
                   "kept with the pairs (study 124, the DR4 book's 'What the next model needs')")
def test_the_noise_curve_follows_a_truth_no_line_fits():
    """A bin whose noise is proportional to σ (k = 2) and 1.5 times steeper in its tail: the zero-lag curve follows it
    where the cells are (within 10 % in σ), and the left-out half's pulls against the short-lag curve have unit width
    in every cell."""
    from gaia_asteroseismology.star_inference.instrument_model import error_curve_variance
    rng = np.random.default_rng(11)
    stars = _tail_stars(rng, 4000, 2.0, 2.0)
    t = sl.error_table(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 3.0), min_pairs=100)
    curve = (t["curve_log_sigma"], t["curve_v0"][0, 0])
    assert np.all(np.isfinite(curve[1]))
    for s, truth in ((4.5e-4, 2.0 * 4.5e-4), (6.5e-4, 2.0 * 6.5e-4)):
        assert abs(np.sqrt(error_curve_variance(curve, np.array([s]))[0]) / truth - 1) < 0.1
    half = np.arange(4000) % 2 == 0
    train = sl.error_table(sl.subset(stars, half), g_edges=(10.0, 12.0), colour_edges=(1.0, 3.0), min_pairs=50,
                           edges_from=t)
    width = sl.fold_pulls(sl.subset(stars, ~half), train)
    assert np.isfinite(width).sum() >= 6 and np.all(np.abs(width[np.isfinite(width)] - 1.0) < 0.12)


def test_the_instrument_takes_the_noise_curve():
    """``with_noise_curves``: the star's InstrumentModel carries its bin's curve (no jitter added) and its variance is
    v(σ); a colour bin without a curve keeps the old rule."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    fit = InstrumentFit(g_edges=np.array([8.0, 13.0]), colour_edges=np.array([0.5, 6.0]), j0=np.full((1, 1), 7e-4),
                        j0_error=np.full((1, 1), 0.1), eps=np.full((1, 1), 0.01), n_bin=np.full((1, 1), 100))
    grid = np.log(np.geomspace(1e-4, 1e-2, 5))
    lv = np.full((1, 2, 5), np.nan)
    lv[0, 0] = 2 * (grid + np.log(2.0))                            # v = (2σ)²
    model = fit.with_noise_curves([8.0, 13.0], [1.0, 2.5, 6.0], grid, lv)
    inst = model.instrument_for(0, 11.0, 1.8)
    assert inst.jitter == 0.0 and inst.error_curve is not None
    assert np.allclose(inst.noise_variance(np.array([5e-4, 2e-3]), 0), (2 * np.array([5e-4, 2e-3])) ** 2)
    red = model.instrument_for(0, 11.0, 3.0)
    assert red.error_curve is None and np.isclose(red.jitter, 7e-4)


def test_the_noise_curve_keeps_the_sky_term():
    """With ``sky_j2``, each star's variance is its curve's shifted by j_q² − ⟨j_q²⟩, j_q = j₀ e^{η} at its pixel: up
    where η is high, down where low, zero shift at the mean; floored at a tenth of the curve; a file without
    ``sky_j2`` keeps the sky average."""
    from gaia_asteroseismology.star_inference.instrument_fit import NPIX, InstrumentFit, pixel_of
    eta = np.zeros(NPIX)
    sid_hi, sid_lo = np.int64(5) * 2**35 * 4**8, np.int64(900) * 2**35 * 4**8
    eta[pixel_of(sid_hi)], eta[pixel_of(sid_lo)] = 0.3, -0.3
    fit = InstrumentFit(g_edges=np.array([8.0, 13.0]), colour_edges=np.array([0.5, 6.0]), j0=np.full((1, 1), 7e-4),
                        j0_error=np.full((1, 1), 0.1), eps=np.full((1, 1), 0.01), n_bin=np.full((1, 1), 100), eta=eta)
    grid = np.log(np.geomspace(1e-4, 1e-2, 5))
    lv = np.full((1, 1, 5), 0.0)
    lv[0, 0] = 2 * (grid + np.log(2.0))                            # v = (2σ)²
    mean = (7e-4) ** 2
    model = fit.with_noise_curves([8.0, 13.0], [0.5, 6.0], grid, lv, sky_j2=np.full((1, 1), mean))
    sig = np.array([5e-4, 2e-3])
    v = (2 * sig) ** 2
    hi, lo, mid = (model.instrument_for(s, 11.0, 1.8) for s in (sid_hi, sid_lo, np.int64(3) * 2**35 * 4**8))
    assert np.allclose(hi.noise_variance(sig, 0), v + mean * (np.exp(0.6) - 1))
    assert np.allclose(lo.noise_variance(sig, 0), np.maximum(v + mean * (np.exp(-0.6) - 1), 0.1 * v))
    assert abs(mid.curve_shift) < 1e-18 and np.allclose(mid.noise_variance(sig, 0), v)
    plain = fit.with_noise_curves([8.0, 13.0], [0.5, 6.0], grid, lv).instrument_for(sid_hi, 11.0, 1.8)
    assert plain.curve_shift == 0.0 and np.allclose(plain.noise_variance(sig, 0), v)


def _lum_stars(rng, n, j_of_ell, walk=4e-4, sigma=5e-4):
    """Synthetic giants of one G and colour, ℓ uniform over 2–3.4, each with white noise j(ℓ) beyond σ and a signal
    adding with lag."""
    ell = rng.uniform(2.0, 3.4, n)
    stars = {"source_id": rng.integers(1, 2**59, n, dtype=np.int64) * 8, "G": np.full(n, 11.0),
             "bp_rp": np.full(n, 2.0), "sigma": np.full(n, sigma), "j_applied": np.full(n, 7e-4),
             "short": [], "next": []}
    for e in ell:
        j = j_of_ell(e)
        for name in ("short", "next"):
            m = 12
            s2 = np.full(m, 2 * sigma**2)
            stars[name].append((rng.normal(0, np.sqrt(s2 + 2 * j**2 + walk**2 * sl.LAGS[name] * 24)), s2))
    return stars, ell


def test_experiment_one_finds_a_luminosity_trend_only_where_there_is_one():
    """At fixed G and colour: white noise the same at every ℓ (the instrument's) gives no trend within its error;
    white noise growing with ℓ (the stars') gives a clear one."""
    rng = np.random.default_rng(13)
    flat, ell_f = _lum_stars(rng, 1800, lambda e: 1e-3)
    steep, ell_s = _lum_stars(rng, 1800, lambda e: 7e-4 * 10 ** (0.5 * (e - 2.0)))
    kw = {"g_edges": (10.0, 12.0), "colour_edges": (1.5, 2.5), "min_stars": 100}
    tf = sl.fit_by_luminosity(flat, ell_f, **kw)
    ts = sl.fit_by_luminosity(steep, ell_s, **kw)
    assert abs(tf["trend"][0, 0]) < 3 * tf["trend_err"][0, 0]
    assert ts["trend"][0, 0] > 5 * ts["trend_err"][0, 0]
    assert abs(ts["trend"][0, 0] - 0.5 * np.log(10)) < 0.6          # d ln j / dℓ = 0.5 ln 10 ≈ 1.15


def test_galactic_latitude_from_source_id_matches_astropy():
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    from gaia_asteroseismology.star_inference.instrument_fit import pixel_of
    from gaia_asteroseismology.validation.held_out_sky import HEALPIX_LEVEL, healpix_nested_radec
    rng = np.random.default_rng(5)
    sid = rng.integers(0, 12 * 4**12, 200, dtype=np.int64) * 34359738368 + 7
    ra, dec = healpix_nested_radec(pixel_of(sid, HEALPIX_LEVEL))
    b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic.b.deg
    assert np.max(np.abs(sl.galactic_latitude_of(sid) - b)) < 1e-4      # deg; the pixel is 0.01°


def test_experiment_one_b_removes_a_trend_made_by_the_sky():
    """White noise set by latitude alone (crowding in the plane), and the luminous stars in the plane (farther): over
    the whole sky ℓ and j correlate, a trend; within latitude bins there is none."""
    rng = np.random.default_rng(17)
    n = 2400
    b = np.concatenate([rng.uniform(0, 10, n // 2), rng.uniform(30, 80, n // 2)]) * rng.choice([-1, 1], n)
    plane = np.abs(b) < 10
    ell = np.where(plane, rng.uniform(2.6, 3.4, n), rng.uniform(2.0, 2.8, n))
    stars, _ = _lum_stars(rng, n, lambda e: 0.0)
    for i in range(n):                                     # rebuild the pairs with j set by latitude only
        j = 1.6e-3 if plane[i] else 7e-4
        for name in ("short", "next"):
            s2 = stars[name][i][1]
            stars[name][i] = (rng.normal(0, np.sqrt(s2 + 2 * j**2 + 4e-4**2 * sl.LAGS[name] * 24)), s2)
    kw = {"g_edges": (10.0, 12.0), "colour_edges": (1.5, 2.5), "min_stars": 100}
    whole = sl.fit_by_luminosity(stars, ell, **kw)
    assert whole["trend"][0, 0] > 0.5                       # the sky's trend, read as luminosity's
    split = sl.fit_by_luminosity_and_latitude(stars, ell, b, (0.0, 10.0, 90.0), **kw)
    assert split["trend"].shape == (2, 1, 1)
    for k in range(2):
        assert abs(split["trend"][k, 0, 0]) < max(3 * split["trend_err"][k, 0, 0], 0.2)


def test_each_pair_keeps_its_two_epochs_oriented_by_field():
    """``star_pair_epochs``: the epochs of ``star_pairs``' pairs, FoV 1's first whichever came first, in the same
    order, so that d = y₁ − y₂ and s² = σ₁² + σ₂² epoch by epoch, with the scan angle, flag and transit carried along;
    unsorted input is handled."""
    lag = sl.LAGS["short"]
    t = np.array([0.0, lag, 1.0, 1.0 + lag, 2.0, 5.0, 5.0 + lag])
    fov = np.array([1, 2, 2, 1, 1, 2, 1])
    y = np.array([0.3, 0.1, -0.2, 0.4, 0.0, 0.5, -0.5])
    sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]) * 1e-3
    psi, flag, tid = np.linspace(-1, 1, 7), np.arange(7) * 4, np.arange(7) + 100
    o = np.array([3, 0, 6, 1, 5, 2, 4])                    # shuffled
    d, s2 = sl.star_pairs(t[o], y[o], sig[o], fov[o])["short"]
    e = sl.star_pair_epochs(t[o], fov[o], sig[o], psi[o], flag[o], tid[o])["short"]
    assert np.allclose(d, [0.3 - 0.1, 0.4 - (-0.2), -0.5 - 0.5])
    assert np.allclose(e["sigma1"].astype(float) ** 2 + e["sigma2"].astype(float) ** 2, s2, rtol=1e-6)
    assert np.array_equal(e["transit1"], [100, 103, 106]) and np.array_equal(e["transit2"], [101, 102, 105])
    assert np.allclose(e["psi1"], psi[[0, 3, 6]], atol=1e-6) and np.array_equal(e["flag2"], flag[[1, 2, 5]])
    none = sl.star_pair_epochs(t, fov, sig)["short"]
    assert np.all(np.isnan(none["psi1"])) and np.all(none["flag1"] == -1)


def test_old_shards_without_epochs_are_refused(tmp_path):
    """Shards from before the epochs were kept cannot feed the per-epoch fit: ``read_pair_rows`` says to rerun."""
    np.savez(tmp_path / "old.npz", source_id=np.array([1]), G=np.array([10.0]), bp_rp=np.array([2.0]),
             short_d=np.zeros(2), short_s2=np.ones(2), short_count=np.array([2]), short_start=np.array([0]))
    with pytest.raises(ValueError, match="rerun short-lag"):
        sl.read_pair_rows([tmp_path / "old.npz"])


def test_experiment_two_tells_the_stars_colour_from_the_instruments():
    """At fixed observed G and colour, thirds of A₀: a dustier star is intrinsically bluer by E(BP − RP). White noise
    set by the observed colour (the instrument) is the same in every third; set by the intrinsic colour (the stars), it
    falls with A₀. Each third carries its median E(BP − RP) and intrinsic colour."""
    rng = np.random.default_rng(23)
    n = 1800
    a0 = rng.uniform(0.0, 2.0, n)
    e_bprp = 0.45 * a0
    instrument, _ = _lum_stars(rng, n, lambda e: 1e-3)
    stars_by_c0, _ = _lum_stars(rng, n, lambda e: 0.0)
    c0 = 2.0 - e_bprp
    for i in range(n):                                     # j rising tenfold per magnitude of intrinsic colour
        j = 1e-3 * 10 ** (c0[i] - 1.55)
        for name in ("short", "next"):
            s2 = stars_by_c0[name][i][1]
            stars_by_c0[name][i] = (rng.normal(0, np.sqrt(s2 + 2 * j**2 + 4e-4**2 * sl.LAGS[name] * 24)), s2)
    kw = {"g_edges": (10.0, 12.0), "colour_edges": (1.5, 2.5), "min_stars": 100}
    ell = np.full(n, 2.5)
    ti = sl.fit_by_extinction(instrument, a0, e_bprp, ell, **kw)
    ts = sl.fit_by_extinction(stars_by_c0, a0, e_bprp, ell, **kw)
    d_inst = np.log(ti["j0"][0, 0, -1] / ti["j0"][0, 0, 0])
    d_star = np.log(ts["j0"][0, 0, -1] / ts["j0"][0, 0, 0])
    d_c0 = ts["c0"][0, 0, -1] - ts["c0"][0, 0, 0]
    assert abs(d_inst) < 0.15
    assert abs(d_c0 + 0.45 * (ts["a0"][0, 0, -1] - ts["a0"][0, 0, 0])) < 0.02
    assert abs(d_star - np.log(10) * d_c0) < 0.35                 # Δ ln j = ln 10 · Δ(BP − RP)₀ ≈ −1.4
    assert np.allclose(ts["colour"][0, 0], 2.0) and np.allclose(ts["e_bprp"][0, 0] + ts["c0"][0, 0], 2.0)


def _fit(**kw):
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    return InstrumentFit(g_edges=np.array([8.0, 13.0]), colour_edges=np.array([0.5, 6.0]), j0=np.full((1, 1), 7e-4),
                         j0_error=np.full((1, 1), 0.1), eps=np.full((1, 1), 0.01), n_bin=np.full((1, 1), 100), **kw)


def test_the_error_table_s_sky_term_is_the_pair_weighted_mean():
    """``error_table(jq2=…)``: each bin's ``sky_j2`` is its stars' j_q² weighted by their short-lag pairs; none without
    ``jq2``."""
    rng = np.random.default_rng(3)
    stars = _error_stars(rng, 400, 1.5, 1.0, 7e-4)
    stars["short"] = [(d[: 4 + k % 9], s2[: 4 + k % 9]) for k, (d, s2) in enumerate(stars["short"])]
    jq2 = rng.uniform(1e-7, 9e-7, 400)
    t = sl.error_table(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 2.0), n_cells=4, min_pairs=50, jq2=jq2)
    n = np.array([d.size for d, _ in stars["short"]], float)
    assert np.isclose(t["sky_j2"][0, 0], np.sum(n * jq2) / n.sum())
    assert "sky_j2" not in sl.error_table(stars, g_edges=(10.0, 12.0), colour_edges=(1.0, 2.0), n_cells=4,
                                          min_pairs=50)


def test_the_sky_term_uses_the_quiet_stars_jitter_not_the_floor():
    """On a file with the giants' floor, the curves' sky shift is (j₀ e^η)² − ⟨j_q²⟩: the floor, far above j₀, would
    otherwise shift every star by j_g² − ⟨j_q²⟩ (T1.35 (2) (b): one white form)."""
    from gaia_asteroseismology.star_inference.instrument_fit import NPIX, pixel_of
    eta = np.zeros(NPIX)
    sid = np.int64(5) * 2**35 * 4**8
    eta[pixel_of(sid)] = 0.3
    fit = _fit(eta=eta).with_giants([8.0, 13.0], [0.5, 6.0], [[3e-3]])
    grid = np.log(np.geomspace(1e-4, 1e-2, 5))
    model = fit.with_noise_curves([8.0, 13.0], [0.5, 6.0], grid, np.full((1, 1, 5), -14.0),
                                  sky_j2=np.full((1, 1), (7e-4) ** 2))
    assert np.isclose(model.instrument_for(sid, 11.0, 1.8).curve_shift, (7e-4) ** 2 * (np.exp(0.6) - 1))


def test_one_drift_is_handed_over_and_recorded(tmp_path):
    """``with_drift``: the file takes the other fit's drift (edges, values, errors) and records its source, through the
    file; a fit without a drift raises. ``instrument-errors --drift`` writes it."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks.registry import TaskContext
    own = _fit(drift_edges=np.array([0.0, 30.0, 60.0]), drift=np.array([1e-4, -1e-4]),
               drift_error=np.array([1e-5, 1e-5]))
    daily = _fit(drift_edges=np.arange(0.0, 61.0), drift=np.linspace(-2e-4, 2e-4, 60), drift_error=np.full(60, 1e-5))
    got = own.with_drift(daily, "refit/unflagged/instrument.npz")
    assert np.array_equal(got.drift, daily.drift) and np.array_equal(got.drift_edges, daily.drift_edges)
    assert got.drift_source == "refit/unflagged/instrument.npz" and own.drift_source is None
    with pytest.raises(ValueError, match="no drift"):
        own.with_drift(_fit(), "empty")
    for name, f in (("base.npz", own), ("daily.npz", daily)):
        f.to_npz(tmp_path / name)
    grid = np.log(np.geomspace(1e-4, 1e-2, 5))
    np.savez(tmp_path / "table.npz", g_edges=[8.0, 13.0], colour_edges=[0.5, 6.0], curve_log_sigma=grid,
             curve_v0=np.full((1, 1, 5), -14.0), scale=np.ones((1, 1)), sky_j2=np.full((1, 1), 4.9e-7))
    out = sl.instrument_errors(TaskContext("r", "instrument", 0, 1, tmp_path / "out"), instrument=str(tmp_path / "base.npz"),
                               errors=str(tmp_path / "table.npz"), drift=str(tmp_path / "daily.npz"))
    assert out["curves"] == 1 and out["sky_term"] and out["drift_source"].endswith("daily.npz")
    written = InstrumentFit.from_npz(tmp_path / "out" / "instrument" / "instrument.npz")
    assert np.array_equal(written.drift, daily.drift) and str(written.drift_source).endswith("daily.npz")
