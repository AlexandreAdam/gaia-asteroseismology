"""Nuisance columns (M5.3 groundwork)."""
import numpy as np

from gaia_asteroseismology.simulation.systematics import ScanAngleSignal
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    DiagonalSolver,
    marginal_loglike,
)
from gaia_asteroseismology.star_inference.nuisance_models import (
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
