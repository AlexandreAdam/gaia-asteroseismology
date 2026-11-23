"""``stars.synthetic_photometry`` on the staged MARCS grid (skipped without it): a tabulated node read back exactly,
colours as differences of BCs, extinction positive and growing with E(B − V), smaller in K_s than in G, and its linear
extrapolation continuous at the grid's edge."""
import numpy as np
import pytest

from gaia_asteroseismology.stars import synthetic_photometry as sp_mod

GRID = sp_mod.default_grid_dir()
pytestmark = pytest.mark.skipif(not any(GRID.glob("STcolors_*Rv3.1*.dat")) if GRID.exists() else True,
                                reason="the MARCS grid is not staged in data/bc_marcs")


@pytest.fixture(scope="module")
def sp():
    return sp_mod.SyntheticPhotometry()


def test_a_tabulated_node_is_read_back(sp):
    f = next(GRID.glob("STcolors_*Rv3.1_EBV_0.00.dat"))
    row = np.loadtxt(f, comments="#")
    row = row[(row[:, 0] == 4000) & (row[:, 1] == 0.0) & (row[:, 3] == 1.0)][0]
    assert np.isclose(sp.bc("Ks", 4000, 1.0, 0.0, 0.0), row[5] - row[14])
    assert np.isclose(sp.colour("G", "Ks", 4000, 1.0, 0.0), row[9] - row[14])        # G3 − Ks


def test_extinction_grows_and_is_smaller_in_the_infrared(sp):
    e = np.array([0.1, 0.3, 0.6])
    a_g, a_k = sp.extinction("G", 4200, 1.2, 0.0, e), sp.extinction("Ks", 4200, 1.2, 0.0, e)
    assert np.all(np.diff(a_g) > 0) and np.all(a_k > 0) and np.all(a_k < 0.2 * a_g)


def test_extrapolation_is_continuous_at_the_edge(sp):
    top = sp.ebv_axis[-1]
    inside = sp.extinction("G", 4200, 1.2, 0.0, top)
    just = sp.extinction("G", 4200, 1.2, 0.0, top + 1e-6, extrapolate=True)
    assert abs(just - inside) < 1e-4 and np.isnan(sp.extinction("G", 4200, 1.2, 0.0, top + 0.1))
