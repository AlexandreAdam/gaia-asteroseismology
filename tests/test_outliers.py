"""Row outliers and heavy-tailed noise (design M4, D4)."""
import numpy as np
import pytest
from scipy import stats

from gaia_asteroseismology.observations.epochs import Epochs
from gaia_asteroseismology.simulation import outliers as ol
from gaia_asteroseismology.simulation.star_data import draw_star_data
from gaia_asteroseismology.simulation.systematics import ErrorModel
from gaia_asteroseismology.simulation.waveforms import ConstantSignal, SinusoidSignal


def rows(n_transit=2000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.sort(rng.uniform(1700, 3700, n_transit)), 3)
    return dict(time=t, value=rng.normal(0, 0.01, t.size), error=np.full(t.size, 0.003),
                band=np.tile([0, 1, 2], n_transit), transit_id=np.repeat(np.arange(n_transit), 3))


def test_rate_types_and_record():
    r = rows()
    out = ol.RowOutliers(rate=0.05).apply(r, np.random.default_rng(1))
    n = r["value"].size
    assert abs(out.rows.size / n - 0.05) < 0.01
    np.testing.assert_array_equal(np.flatnonzero(out.delta), out.rows)
    counts = {k: np.mean(out.types == k) for k in ("spike", "scaled", "foreign")}
    assert abs(counts["spike"] - 0.6) < 0.06 and abs(counts["scaled"] - 0.2) < 0.06


def test_each_type_follows_its_formula():
    r = rows(500)
    rng = np.random.default_rng(2)
    spikes = ol.RowOutliers(rate=1.0, weights=(1, 0, 0), positive=1.0).apply(r, rng)
    assert np.all(spikes.delta > 0)
    assert np.median(spikes.delta / r["error"]) > 5        # ~ s |t₃|, s = 10
    scaled = ol.RowOutliers(rate=1.0, weights=(0, 1, 0), scale_range=(1.2, 1.2)).apply(r, rng)
    np.testing.assert_allclose(r["value"] + scaled.delta, (1 + r["value"]) * 1.2 - 1)
    foreign = ol.RowOutliers(rate=1.0, weights=(0, 0, 1), foreign_mag_rms=1e-9).apply(r, rng)
    np.testing.assert_allclose(r["value"] + foreign.delta, 0.0, atol=1e-8)


def test_per_transit_hits_all_bands_together():
    r = rows()
    out = ol.RowOutliers(rate=0.05, per_transit=True).apply(r, np.random.default_rng(3))
    hit = np.zeros(r["value"].size, bool)
    hit[out.rows] = True
    assert np.all(hit.reshape(-1, 3).all(axis=1) == hit.reshape(-1, 3).any(axis=1))
    types = out.types.reshape(-1, 3) if out.rows.size % 3 == 0 else None
    assert types is not None and np.all(types == types[:, :1])


def test_epoch_clusters_hit_every_star_at_the_same_epochs():
    rng = np.random.default_rng(4)
    clusters = ol.EpochClusters.draw(rng, n_clusters=3, t_start=1700, t_end=3700,
                                     half_width=20.0, band_ratio=(1.0, 2.0, 0.5))
    a, b = rows(seed=5), rows(seed=6)
    oa, ob = clusters.apply(a, rng), clusters.apply(b, rng)
    for out, r in ((oa, a), (ob, b)):
        inside = np.any(np.abs(r["time"][:, None] - clusters.centers[None, :]) <= 20.0, axis=1)
        np.testing.assert_array_equal(np.flatnonzero(inside), out.rows)
        assert set(out.types) == {"cluster"}
        k = np.argmin(np.abs(r["time"][out.rows, None] - clusters.centers[None, :]), axis=1)
        np.testing.assert_allclose(out.delta[out.rows], clusters.shifts[k, r["band"][out.rows]])


def test_merge_keeps_both_sets():
    a = ol.Outliers(np.array([1, 4]), np.array(["spike", "scaled"], object), np.array([0, 1., 0, 0, 2.]))
    b = ol.Outliers(np.array([4, 2]), np.array(["cluster", "cluster"], object), np.array([0, 0, 3., 0, 1.]))
    m = a.merge(b)
    assert m.rows.tolist() == [1, 2, 4] and m.types.tolist() == ["spike", "cluster", "cluster"]
    np.testing.assert_allclose(m.delta, [0, 1, 3, 0, 3])


def test_invalid_parameters():
    with pytest.raises(ValueError):
        ol.RowOutliers(rate=1.5)
    with pytest.raises(ValueError):
        ol.EpochClusters([1.0, 2.0], 0.5, [[0.1, 0.1, 0.1]])


def test_student_t_noise_has_heavy_tails():
    rng = np.random.default_rng(7)
    sigma = np.full(200_000, 0.01)
    gauss = ErrorModel().draw_noise(sigma, rng) / sigma
    heavy = ErrorModel(dof=3.0).draw_noise(sigma, rng) / sigma
    assert abs(np.std(gauss) - 1) < 0.01
    assert abs(stats.kurtosis(gauss)) < 0.1 and stats.kurtosis(heavy) > 3
    assert np.median(np.abs(heavy)) == pytest.approx(stats.t(3).ppf(0.75), rel=0.02)


def test_star_data_records_outliers():
    epochs = Epochs(np.linspace(1700, 3700, 300))
    rng = np.random.default_rng(8)
    clusters = ol.EpochClusters([2000.0], 30.0, [[0.05, 0.05, 0.05]])
    data = draw_star_data(3, epochs, SinusoidSignal(0.02, 0.01, 0.0), sigma_g=0.003, rng=rng,
                          outliers=[ol.RowOutliers(rate=0.03), clusters],
                          error_model=ErrorModel(dof=5.0))
    o = data.outliers
    np.testing.assert_array_equal(np.flatnonzero(data.parts["outliers"]), o.rows)
    np.testing.assert_allclose(sum(data.parts.values()), data.rows["value"])
    assert "cluster" in set(o.types) and data.truth["n_outliers"] == o.rows.size
    assert data.truth["noise_dof"] == 5.0
    clean = draw_star_data(3, epochs, ConstantSignal(), sigma_g=0.003, rng=rng)
    assert clean.outliers.rows.size == 0 and not np.any(clean.parts["outliers"])
