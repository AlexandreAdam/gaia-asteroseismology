"""Class priors and grids of the evidences (M5.4e; the model and the code, Appendix BB; design D6)."""
import numpy as np
import pytest

from gaia_asteroseismology.population_inference.evidence_priors import class_priors
from gaia_asteroseismology.population_inference.population_model import default_population
from gaia_asteroseismology.star_inference.class_priors import (
    one_mode_cells,
    one_mode_log_mass,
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


def test_one_mode_masses_are_the_simulators_generator():
    """Cell masses summed over linewidth rows and frequency decades equal the fractions of draws
    from population_model.ModePopulation, the generator the simulator uses."""
    pop = default_population()
    _, one = class_priors(pop, 300.0, 4300.0)
    T = 1880.0
    cells = one_mode_cells(T)
    w = np.exp(one_mode_log_mass(cells, one))
    assert w.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    draws = [pop.mode.draw(-2.6, rng) for _ in range(40000)]
    nu = np.array([d.frequency for d in draws])
    gamma = np.array([d.linewidth for d in draws])
    nu_c, g_c = cells.values.T
    edges = np.unique(cells.lower[:, 1])
    for lo, hi in zip(edges, np.append(edges[1:], np.inf), strict=True):
        in_row = (cells.lower[:, 1] == lo)
        assert w[in_row].sum() == pytest.approx(np.mean((gamma >= lo) & (gamma < hi)), abs=0.006)
    for a, b in [(0.0, 0.0), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 0.2)]:
        cell_sel = (nu_c == 0) if b == 0 else (nu_c > 0) & (nu_c >= a) & (nu_c < b)
        draw_sel = (nu == 0) if b == 0 else (nu > 0) & (nu >= a) & (nu < b)
        assert w[cell_sel].sum() == pytest.approx(draw_sel.mean(), abs=0.008)


def test_numax_axis_covers_the_outlier_tail():
    """The core at ln_step, the tail coarser out to ±tail_width sd of the outlier component."""
    from gaia_asteroseismology.star_inference.class_priors import LN10, numax_axis
    solar, _ = class_priors(default_population(), 300.0, 4300.0)
    mu, s = solar.log10_numax
    ln_nu, width = numax_axis(solar)
    off = ln_nu - mu * LN10
    assert np.allclose(off, -off[::-1]) and np.isclose(off[off.size // 2], 0.0)
    assert off.max() >= 4 * np.hypot(s, solar.outlier_sd) * LN10 - 0.01
    core = np.abs(off) <= 4 * s * LN10
    assert np.allclose(width[core], 0.005)
    assert set(np.round(width[~core], 6)) == {0.0075, 0.01}   # the first tail node straddles both
    assert width.sum() == pytest.approx(off[-1] - off[0] + 0.01)   # the cells tile the axis
    w = solar.log10_numax_density(ln_nu / LN10) * width / LN10
    assert w.sum() == pytest.approx(1.0, abs=1e-3)       # the mixture's mass is all inside
