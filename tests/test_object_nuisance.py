"""Object-level nuisance columns (M5.3)."""
import numpy as np
import pytest

from gaia_asteroseismology.simulation.systematics import ScanAngleSignal
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    DiagonalSolver,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.object_nuisance import (
    Columns,
    band_offsets,
    scan_harmonics,
)


def rows(n=60, seed=0):
    rng = np.random.default_rng(seed)
    band = np.tile([0, 1, 2], n)
    fov = np.repeat(rng.choice([1, 2], n), 3)
    psi = np.repeat(rng.uniform(0, 2 * np.pi, n), 3)
    return band, fov, psi, rng


def test_band_offsets_one_column_per_band():
    c = band_offsets([0, 2, 2, 0], offset_scale=0.1)
    np.testing.assert_array_equal(c.X, [[1, 0], [0, 1], [0, 1], [1, 0]])
    np.testing.assert_allclose(c.prior_var, 0.01)
    assert c.names == ("offset_band0", "offset_band2")


def test_scan_harmonics_shape_and_masks():
    band, fov, psi, _ = rows()
    c = scan_harmonics(band, fov, psi, blend_scale=0.01, n_harmonics=3)
    assert c.p == 2 * 3 * 3 * 2                    # 2 FoV x 3 bands x 3 harmonics x cos/sin
    j = c.names.index("cos2psi_fov2_band1")
    sel = (fov == 2) & (band == 1)
    np.testing.assert_allclose(c.X[sel, j], np.cos(2 * psi[sel]))
    assert not c.X[~sel, j].any()
    unknown = scan_harmonics(band, np.full(band.size, -1), psi, 0.01)
    assert unknown.p == 0


def test_blend_signal_is_in_the_column_space():
    """S2 of the simulator is exactly a combination of the K = 3 columns."""
    band, fov, psi, _ = rows()
    s2 = ScanAngleSignal.from_pair(0.3, (0.3, 0.4, 0.2), theta=0.7, fov_multiplier=(1.0, 1.2))
    y = s2.evaluate(None, band, fov, psi)
    X = scan_harmonics(band, fov, psi, 0.01).X
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    np.testing.assert_allclose(X @ beta, y, atol=1e-12)


def test_columns_absorb_a_blend_in_the_marginal_likelihood():
    band, fov, psi, rng = rows(n=80, seed=1)
    s2 = ScanAngleSignal.from_pair(0.3, 0.3, theta=0.2)
    sigma = np.full(band.size, 0.002)
    y = s2.evaluate(None, band, fov, psi) + rng.standard_normal(band.size) * sigma
    with_cols = band_offsets(band) + scan_harmonics(band, fov, psi, 0.03)
    plain = band_offsets(band)
    ll_with = marginal_loglike(DiagonalSolver(sigma**2), y, with_cols.X, with_cols.prior_var)
    ll_plain = marginal_loglike(DiagonalSolver(sigma**2), y, plain.X, plain.prior_var)
    assert ll_with.log_likelihood > ll_plain.log_likelihood + 100


def test_unused_columns_cost_an_occam_factor():
    band, fov, psi, rng = rows(n=80, seed=2)
    sigma = np.full(band.size, 0.002)
    y = rng.standard_normal(band.size) * sigma
    plain = band_offsets(band)
    narrow = plain + scan_harmonics(band, fov, psi, 0.0005)
    broad = plain + scan_harmonics(band, fov, psi, 0.05)
    lls = [marginal_loglike(DiagonalSolver(sigma**2), y, c.X, c.prior_var).log_likelihood
           for c in (plain, narrow, broad)]
    assert lls[0] > lls[1] > lls[2]


def test_empty_and_sum():
    e = Columns.empty(4)
    c = e + band_offsets([0, 1, 0, 1])
    assert c.p == 2 and c.prior_var.shape == (2,)


def test_blend_prior_scale_widens_with_the_ipd_amplitude():
    from gaia_asteroseismology.star_inference.object_nuisance import blend_prior_scale
    assert blend_prior_scale() == blend_prior_scale(np.nan) == 0.03
    assert blend_prior_scale(0.02) == 0.03
    assert blend_prior_scale(0.5) == pytest.approx(0.15)


def test_fov_offsets_per_band():
    from gaia_asteroseismology.star_inference.object_nuisance import fov_offsets
    c = fov_offsets(band=[0, 0, 1, 1, 2], fov=[1, 2, 1, 2, 2])
    assert c.names == ("fov2_band0", "fov2_band1")      # band 2 has no FoV-1 row: no column
    np.testing.assert_array_equal(c.X[:, 0], [0, 1, 0, 0, 0])


def test_drift_basis_represents_a_slow_drift():
    """A slow drift (600 d) is mostly captured; faster drifts are the population node's job (M5b)."""
    from gaia_asteroseismology.simulation.systematics import SharedDrift
    from gaia_asteroseismology.star_inference.object_nuisance import drift_basis
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(1700, 3700, 90))
    drift = SharedDrift.draw(rng, rms=1e-3, timescale=600.0)
    band = np.zeros(t.size, int)
    d = drift.evaluate(t, band)
    X = np.column_stack([np.ones(t.size), drift_basis(t, band, n_drift=8).X])
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    assert np.std(d - X @ beta) < 0.45 * np.std(d)


def test_standard_nuisance_column_count():
    from gaia_asteroseismology.star_inference.object_nuisance import standard_nuisance
    band, fov, psi, rng = rows()
    t = np.repeat(np.sort(rng.uniform(1700, 3700, band.size // 3)), 3)
    c = standard_nuisance(t, band, fov, psi)
    assert c.p == 3 + 3 + 36                      # object level only: no drift columns
    assert not any(n.startswith("drift") for n in c.names)
    assert standard_nuisance(t, band, fov, psi, n_drift=8).p == 3 + 3 + 36 + 24
    assert np.all(c.prior_var > 0)


def test_scan_dependence_is_chi2_without_a_blend_and_finds_one():
    """``scan_dependence``: under the star's own correlated noise, Δχ² of the cos/sin 2kψ columns is χ² (p uniform)
    without a scan-angle signal, and a 1 ppt cos 2(ψ − θ) at 1 ppt white noise is found."""
    import numpy as np

    from gaia_asteroseismology.star_inference.object_nuisance import scan_dependence
    rng = np.random.default_rng(0)
    n = 120
    psi, fov, t = rng.uniform(0, 2 * np.pi, n), rng.integers(1, 3, n), np.sort(rng.uniform(0, 2000, n))
    S = 1e-6 * np.exp(-np.abs(t[:, None] - t[None]) / 25) + 1e-6 * np.eye(n)
    L = np.linalg.cholesky(S)
    p = np.array([scan_dependence(L @ rng.standard_normal(n) + 0.01 * (fov == 2), S, psi, fov)["p"]
                  for _ in range(300)])
    assert 0.02 < np.mean(p < 0.05) < 0.09 and abs(np.mean(p) - 0.5) < 0.05
    out = scan_dependence(L @ rng.standard_normal(n) + 1e-3 * np.cos(2 * (psi - 0.7)), S, psi, fov)
    assert out["p"] < 1e-6 and out["dof"] == 8 and 0.5e-3 < out["amplitude"][0] < 2e-3


def test_window_offsets_need_both_classes_per_band():
    """The fainter AF window's column (bit 4 of the window field) per band with rows in both classes; unknown (−1)
    rows are in neither; its prior is ``WINDOW_SCALE``."""
    from gaia_asteroseismology.star_inference.object_nuisance import (
        WINDOW_SCALE,
        fainter_window,
        window_offsets,
    )
    band = np.array([0, 0, 0, 0, 1, 1, 1])
    window = np.array([0, 1, 3, -1, 1, 1, -1])          # band 1: fainter or unknown only, so no column
    assert fainter_window(window).tolist() == [False, True, True, False, True, True, False]
    cols = window_offsets(band, window)
    assert cols.names == ("window_band0",) and cols.X[:, 0].tolist() == [0, 1, 1, 0, 0, 0, 0]
    assert cols.prior_var.tolist() == [WINDOW_SCALE ** 2]
    assert window_offsets(band, np.zeros(7, int)).X.shape == (7, 0)
