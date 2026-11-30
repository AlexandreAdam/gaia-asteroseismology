"""Study 93's coverage task (``tasks.injection_coverage``): the x posterior from a grid's cells and the truth's rank."""
from types import SimpleNamespace

import numpy as np

from gaia_asteroseismology.tasks.injection_coverage import hpd_rank, smooth_bins, x_posterior


def test_a_grid_s_cells_give_the_x_posterior_and_a_uniform_rank_when_calibrated():
    """Two cells, one twice the other's mass and half its width: the x posterior puts the mass where the cells say,
    and the truth's highest-density rank is the mass denser than its bin; truths drawn from the posterior itself give
    ranks uniform on [0, 1] (the calibrated case)."""
    grid = SimpleNamespace(x_lo=np.array([0.0, 0.5]), x_hi=np.array([0.5, 0.75]),
                           log_mass=np.log(np.array([1.0, 2.0])))
    edges = np.linspace(0.0, 1.0, 101)
    p = x_posterior(grid, edges)
    assert np.isclose(p.sum(), 1.0)
    assert np.isclose(p[:50].sum(), 1 / 3, atol=0.01) and np.isclose(p[50:75].sum(), 2 / 3, atol=0.01)
    assert p[80:].sum() == 0.0
    assert hpd_rank(p, 60) == 0.0 and np.isclose(hpd_rank(p, 10), 2 / 3, atol=0.01)
    assert np.isclose(hpd_rank(p, 60, 1.0), 2 / 3, atol=0.01)              # the tied mass, all of it at u = 1
    rng = np.random.default_rng(0)
    q = smooth_bins(np.exp(-0.5 * ((np.arange(100) - 50) / 8.0) ** 2), 1.0)
    truths = rng.choice(100, 4000, p=q)
    ranks = np.array([hpd_rank(q, b, u) for b, u in zip(truths, rng.random(truths.size), strict=True)])
    for a in (0.25, 0.5, 0.9):
        assert abs(np.mean(ranks < a) - a) < 0.04
