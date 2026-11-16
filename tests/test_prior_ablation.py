"""The νmax prior swapped on a stored solar-like grid (validation.prior_ablation, study 26)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

from gaia_asteroseismology.star_inference.class_priors import (
    AmplitudePrior,
    SolarLikePrior,
    solar_like_cells,
)
from gaia_asteroseismology.star_inference.likelihood_grid import LikelihoodGrid
from gaia_asteroseismology.validation import prior_ablation as pa

MU, S = np.log10(0.02), 0.1           # predicted νmax 0.02 d⁻¹, 0.1 dex


@pytest.fixture(scope="module")
def grid():
    prior = SolarLikePrior(log10_numax=(MU, S), amplitude=AmplitudePrior(-2.5))
    cells = solar_like_cells(prior)
    rng = np.random.default_rng(0)
    log_like = -0.5 * ((np.log10(cells.values[:, 0]) - (MU + 0.4)) / 0.05) ** 2 + rng.normal(0, 0.1, len(cells.values))
    return prior, LikelihoodGrid("solar_like", cells.parameters, cells.values, cells.log_mass, log_like)


def test_the_population_density_is_recovered(grid):
    prior, g = grid
    s = pa.structure(g)
    x = s["log10_numax"]
    inner = (x > x.min() + 0.05) & (x < x.max() - 0.05)
    offset = s["log_p"] - np.log(prior.log10_numax_density(x))
    assert np.std(offset[inner]) < 1e-6                           # log p recovered up to a constant
    assert pa.reweighted_log_mass(g, "population") == pytest.approx(g.log_mass - logsumexp(g.log_mass))


def test_broad_and_lognormal_priors(grid):
    prior, g = grid
    s = pa.structure(g)
    broad = pa.reweighted_log_mass(g, "broad")
    assert np.std((broad - s["log_rest"])) < 1e-9                 # flat in log νmax: only widths and the Δν factor
    lognormal = pa.reweighted_log_mass(g, "lognormal", width=0.3)
    expected = s["log_rest"] + norm.logpdf(s["log10_numax"], MU, 0.3)
    assert np.std(lognormal - expected) < 1e-6                    # centred on the population's mode
    with pytest.raises(ValueError):
        pa.reweighted_log_mass(g, "jeffreys")


def test_a_broad_prior_lets_the_likelihood_speak(grid):
    """The likelihood peaks 0.4 dex above the predicted νmax: the population prior holds the posterior back, the broad
    prior does not."""
    _, g = grid
    x = np.log10(g.values[:, 0])
    means = {p: float(pa.posterior(g, p) @ x) for p in pa.PRIORS}
    assert means["population"] < means["lognormal"] < means["broad"]
    assert means["broad"] == pytest.approx(MU + 0.4, abs=0.02)
