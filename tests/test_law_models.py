"""The population models' layer (population_inference.law_models): declared assumptions, composition, the model's own
priors and shares, and the model book's table kept in step."""
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.population_inference import law_models as lm
from gaia_asteroseismology.population_inference.exponent_fit import NAMES


def test_each_model_declares_what_it_changes_from_the_baseline():
    for name, m in lm.MODELS.items():
        assert set(lm.BASELINE_ASSUMPTIONS) <= set(m.all_assumptions())
        assert name == "baseline" or m.assumptions, name                  # every variant says what it changes
    c = lm.MODELS["baseline+contamination0.05+mass_prior"]               # study 76's test (c)
    assert c.contamination.share == 0.05 and c.contamination.width == 1.0 and c.mass_spread_prior == (0.1, 0.5)
    assert set(c.assumptions) == {"membership", "mass"}


def test_a_fitted_share_adds_one_parameter_with_its_prior():
    import jax.numpy as jnp
    fitted, fixed = lm.contaminated(lm.BASELINE), lm.contaminated(lm.BASELINE, share=0.05)
    assert fitted.extra_names == ("logit_eps",) and fixed.extra_names == () and lm.BASELINE.extra_names == ()
    assert lm.BASELINE.log_shares(None) is None
    th = jnp.zeros(len(NAMES) + 1).at[len(NAMES)].set(fitted.extra_start()[0])
    a, b = fitted.log_shares(th)
    assert np.isclose(np.exp(b), 0.05) and np.isclose(np.exp(a) + np.exp(b), 1.0)
    assert np.allclose(fixed.log_shares(th), (np.log(0.95), np.log(0.05)))
    assert float(fitted.log_prior(th)) == pytest.approx(0.0)              # at the prior's centre
    m = lm.with_mass_prior(lm.BASELINE)
    th = jnp.zeros(len(NAMES)).at[NAMES.index("log_sig_M")].set(np.log(0.1) + 0.5)
    assert float(m.log_prior(th)) == pytest.approx(-0.5)


def test_models_reject_what_they_cannot_mean():
    with pytest.raises(ValueError, match="unknown parameters"):
        lm.LawModel("bad", "", fixed={"not_a_parameter": 0.0})
    with pytest.raises(ValueError, match="share"):
        lm.Contamination(share=1.5)
    assert lm.dnu_textbook(lm.BASELINE).fixed["a_rho"] == 0.5


def test_the_model_book_table_is_up_to_date():
    table = Path(__file__).parent.parent / "notes" / "tables" / "population_models.tex"
    assert table.read_text() == lm.latex_table(), "run python docs/update_population_models.py"


def _survey(n, seed, shift=0.0, share=0.0):
    """A synthetic survey (as test_exponent_fit's), a ``share`` of its stars' log ν_max moved by ``shift`` dex (an
    LSP's captures: far off the law)."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.population_model import default_population
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05)
    s = pop.sample(n, np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    y = s["logy"] + rng.normal(0, 0.01, (n, 2))
    moved = rng.random(n) < share
    y[moved, 0] += shift
    comps = [ef.components_from_truth(v, 0.01) for v in y]
    return pop, comps, ef.Survey.build(comps, s["L_obs"], s["T_obs"], s["M_obs"])


def test_the_contamination_term_is_the_mixture_it_declares():
    """Mixtures: ε N(y; m, C + W²) (1 − ε) N(y; m, C) is the star's components doubled, the second set widened by W²
    (an independent closed form); cells: study 76's test (c) formula, wrapping cells_log_term."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.population_inference import exponent_fit as ef
    jax.config.update("jax_enable_x64", True)
    m = lm.MODELS["baseline+contamination0.05+mass_prior"]
    _, comps, data = _survey(40, 3)
    th = jnp.asarray(ef.start(data))
    doubled = [(np.concatenate([lw + np.log(0.95), lw + np.log(0.05)]), np.concatenate([mu, mu]),
                np.concatenate([S, S + np.eye(2) * 1.0])) for lw, mu, S in comps]
    ref = ef.Survey.build(doubled, data.L_obs, data.T_obs, data.M_obs)
    shift = 40 * np.log(0.95)                                  # Survey.build scales each star's top weight to 1
    assert float(ef.log_likelihood(th, data, m)) == pytest.approx(float(ef.log_likelihood(th, ref)) + shift, abs=1e-8)
    assert float(ef.log_likelihood(th, data, lm.BASELINE)) == pytest.approx(float(ef.log_likelihood(th, data)))

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    pieces = []
    for cx in np.linspace(-1.3, -0.7, 5):
        g = ag.refine(lambda x, u, cx=cx: -0.5 * ((x - cx) / 0.02) ** 2, ss.X_RANGE, ss.U_RANGE, max_cells=300)
        pieces.append(ef.pieces_from_cells(ss._cells_of(g, np.arange(g.n_cells), 0.0), g.u_edges))
    cells = ef.Survey.from_cells(pieces, np.linspace(2.6, 3.4, 5), np.full(5, -0.15), np.full(5, np.nan))
    th = jnp.asarray(ef.start(cells))
    mine = float(ef.log_likelihood(th, cells, m))
    base = ef.cells_log_term
    try:                                                       # study 76's patch, verbatim in effect
        ef.cells_log_term = lambda p, my, cy: jnp.logaddexp(jnp.log1p(-0.05) + base(p, my, cy),
                                                            jnp.log(0.05) + base(p, my, cy + jnp.eye(2)))
        theirs = float(ef.log_likelihood(th, cells))
    finally:
        ef.cells_log_term = base
    assert mine == pytest.approx(theirs, abs=1e-8)


@pytest.mark.slow
def test_the_contamination_component_keeps_the_law_where_captured_stars_would_pull_it():
    """5 % of the stars' ν_max moved 0.8 dex low (Δν kept): the baseline widens ν_max's intrinsic scatter tenfold to hold
    them (in the rehearsal, where both moved, it widened σ_M instead); with the component (its share fitted, no mass
    prior) the scatter, the law and σ_M come back and the share is found."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    pop, _, data = _survey(600, 5, shift=-0.8, share=0.05)
    truth = ef.truth_theta(pop.hyper, population=pop)
    base = ef.fit(data, maxiter=3000)
    cont = ef.fit(data, maxiter=3000, model=lm.contaminated(lm.BASELINE))
    assert cont["model"] == "baseline+contamination" and "logit_eps" in cont["theta"]
    assert base["theta"]["log_s_nu"] > truth["log_s_nu"] + 1.5                         # the baseline's widened scatter
    for k in ("a_g", "b_nu", "log_sig_M", "log_s_nu"):
        assert abs(cont["theta"][k] - truth[k]) < 3 * cont["error"][k] + 0.02, k
    eps = 1 / (1 + np.exp(-cont["theta"]["logit_eps"]))
    assert 0.02 < eps < 0.1
