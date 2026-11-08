"""Step 04 regression: regenerated Monte Carlo stars equal the cached ones (design M2, D5).

The cache ``data/seismo_mc.pkl`` holds, for each (sky region, S/N) cell, the stars of the
single-star recovery experiment: their epochs, light curves and likelihood grids. Regenerating a
few stars per cell from their seeds must give the same epochs, light curves and grids, so any move
of the sampler, star models or likelihoods that changes the science shows up here.
"""
import pickle
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.validation import monte_carlo

CACHE = Path(__file__).resolve().parents[1] / "data" / "seismo_mc.pkl"
# (region key, ecliptic latitude [deg], S/N) as in step 04
CELLS = [("Ecl", 0.0, 4.0), ("Ridge", 45.0, 4.0), ("Cap", -85.0, 2.0), ("High", 70.0, 16.0)]
STARS_PER_CELL = 3


@pytest.fixture(scope="module")
def cached():
    if not CACHE.exists():
        pytest.skip("needs data/seismo_mc.pkl (hours to regenerate)")
    return pickle.loads(CACHE.read_bytes())


@pytest.mark.slow
@pytest.mark.parametrize("region, beta, snr", CELLS)
def test_regenerated_stars_match_cache(cached, region, beta, snr):
    monte_carlo.init_worker()
    seed = int(100 * snr + beta + 1000)          # step 04's seed for this cell
    for i in range(STARS_PER_CELL):
        new = monte_carlo.recovery_trial((seed * 1_000_003 + i, beta, snr, (5.0, 500.0), (5.0, 100.0), True))
        old = cached[(region, snr)][i]
        np.testing.assert_array_equal(new["t"], old["t"])
        # The GP draw goes through a Cholesky factorisation; its last digits depend on the BLAS
        # build and thread count, and the Δν change below moves the kernel slightly: the light curves
        # (values of order 1) agree to ~1e-7 absolute, so exact equality is too strict.
        np.testing.assert_allclose(new["y"], old["y"], rtol=0, atol=1e-6)
        # The cache predates M1.1, which replaced the rounded 1 µHz = 1/11.574074 d⁻¹ with the
        # exact 0.0864 d⁻¹: Δν (and what depends on it) moved by ~6e-9 relative.
        for key in ("numax", "Q", "dnu", "T", "n"):
            assert new[key] == pytest.approx(old[key], rel=1e-6), key
        for key in ("ls", "gp", "gps"):
            np.testing.assert_allclose(new[key], old[key], rtol=1e-5, atol=1e-3, err_msg=key)
