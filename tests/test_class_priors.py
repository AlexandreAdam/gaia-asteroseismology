"""Class priors and grids of the evidences (M5.4e; notes/evidence.tex, design D6)."""
import numpy as np
import pytest

from gaia_asteroseismology.population_inference.evidence_priors import class_priors
from gaia_asteroseismology.population_inference.population_model import default_population
from gaia_asteroseismology.star_inference.class_priors import (
    one_mode_cells,
    solar_like_cells,
)
from gaia_asteroseismology.stars.solar_like import large_separation


@pytest.fixture(scope="module")
def sample():
    pop = default_population()
    return pop, pop.sample(20000, np.random.default_rng(0))


def test_priors_are_calibrated_on_the_population(sample):
    """Standardised residuals of the true log νmax, log c and log amplitude are N(0, 1)."""
    pop, s = sample
    zs, zc, za = [], [], []
    for j in np.flatnonzero(~s["outlier"])[:3000]:
        solar, _ = class_priors(pop, 10 ** s["L_obs"][j], 10 ** s["T_obs"][j] * 5777.0)
        mu, sd = solar.log10_numax
        zs.append((np.log10(s["numax"][j]) - mu) / sd)
        mc, sc = solar.log10_dnu_factor
        c = s["dnu"][j] / large_separation(s["numax"][j])
        zc.append((np.log10(c) - mc) / sc)
        za.append((np.log10(s["amplitude"][j]) - float(solar.amplitude.mean_log10(s["numax"][j])))
                  / solar.amplitude.scatter)
    for z in (zs, zc, za):
        assert abs(np.mean(z)) < 0.06 and abs(np.std(z) - 1.0) < 0.06


def test_solar_like_cells():
    solar, _ = class_priors(default_population(), 300.0, 4300.0)
    cells = solar_like_cells(solar)
    assert cells.parameters == ("numax", "dnu_factor", "linewidth")
    assert np.exp(cells.log_mass).sum() == pytest.approx(1.0)
    numax, c, gamma = cells.values.T
    assert np.all(numax - c * large_separation(numax) > 0)
    ratio = gamma / numax
    assert ratio.min() > 0.01 and ratio.max() < 0.2
    mu, sd = solar.log10_numax
    w = np.exp(cells.log_mass)
    assert np.sum(w * np.log10(numax)) == pytest.approx(mu, abs=0.01)


def test_one_mode_cells_cover_the_quadrant():
    T = 1880.0
    cells = one_mode_cells(T)
    nu, gamma = cells.values.T
    assert cells.log_mass is None and cells.parameters == ("frequency", "linewidth")
    assert np.any(gamma == 0) and np.any(nu == 0) and not np.any((nu == 0) & (gamma == 0))
    assert cells.area.sum() == pytest.approx(0.2**2, rel=0.02)
    fnu, fg = cells.fisher_point.T
    assert np.all(fnu > 0) and np.all(fg > 0)                 # inside the quadrant
    coherent = gamma == 0
    assert np.diff(nu[coherent]).max() == pytest.approx(1 / (2 * T))
