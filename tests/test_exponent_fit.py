"""The population fit with free exponents (``population_inference.exponent_fit``): a synthetic survey's textbook law
recovered, the dilution of flat latents, a parameter held fixed, and a star's stored cells as a mixture."""
import numpy as np
import pytest

from gaia_asteroseismology.population_inference import exponent_fit as ef
from gaia_asteroseismology.population_inference.population_model import default_population

pytest.importorskip("jax")


def survey(n, seed):
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05)
    s = pop.sample(n, np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in s["logy"]]
    return pop, ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"])


@pytest.mark.slow
def test_the_textbook_exponents_are_recovered_and_flat_latents_dilute_them():
    pop, data = survey(1500, 2)
    truth = ef.truth_theta(pop.hyper, population=pop)
    r = ef.fit(data, maxiter=1500)
    for k in ("a_g", "a_rho", "b_nu", "b_dnu"):
        assert abs(r["theta"][k] - truth[k]) < 3 * r["error"][k]
    flat = ef.fit(data, fixed=ef.FLAT_LATENTS, maxiter=1500)
    assert flat["theta"]["a_g"] < truth["a_g"] - 3 * flat["error"]["a_g"]          # diluted
    held = ef.fit(data, fixed={"a_g": 1.0}, maxiter=1500)
    assert held["theta"]["a_g"] == 1.0 and held["error"]["a_g"] == 0.0


def test_cells_become_a_mixture_with_column_cells_split_by_u_bin():
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    g = ag.refine(lambda x, u: -0.5 * ((x + 1.5) / 0.02) ** 2 - 0.5 * ((u - 0.6) / 0.3) ** 2, ss.X_RANGE, ss.U_RANGE)
    cells = ss._cells_of(g, np.arange(g.n_cells), 0.0)
    lw, mu, S = ef.components_from_cells(cells, g.u_edges, max_components=10_000)
    w = np.exp(lw - lw.max())
    assert abs(np.sum(w * mu[:, 0]) / w.sum() + 1.5) < 0.01                       # the peak in x
    assert np.all(np.linalg.eigvalsh(S) > 0)
    assert len(lw) >= np.sum(g.log_mass >= g.log_mass.max() - ef.KEEP)


@pytest.mark.slow
def test_the_metallicity_terms_and_the_mass_slope_are_recovered():
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True)
    s = pop.sample(2000, np.random.default_rng(5))
    rng = np.random.default_rng(6)
    comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in s["logy"]]
    r = ef.fit(ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"], s["feh_obs"], pop.feh_error), maxiter=1500)
    truth = ef.truth_theta(pop.hyper, population=pop)
    for k in ("a_g", "a_rho", "gamma_nu", "gamma_dnu", "k_feh"):
        assert abs(r["theta"][k] - truth[k]) < 3.5 * r["error"][k], k
