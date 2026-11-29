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


def _gauss_logp(m, C):
    inv, ld = np.linalg.inv(C), np.log((2 * np.pi) ** 2 * np.linalg.det(C))

    def logp(x, u):
        d = np.stack([x - m[0], (x - u) - m[1]], -1)
        return -0.5 * (np.einsum("...i,ij,...j->...", d, inv, d) + ld)
    return logp


def _term(g, m, C):
    import jax
    jax.config.update("jax_enable_x64", True)
    from gaia_asteroseismology.star_inference import star_stage as ss
    pieces = ef.pieces_from_cells(ss._cells_of(g, np.arange(g.n_cells), 0.0), g.u_edges)
    return float(ef.cells_log_term(pieces[None], np.asarray(m)[None], np.asarray(C)[None])[0])


STARS = {
    "one-dimensional": lambda x, u: -0.5 * ((x + 1.0) / 0.05) ** 2,
    "two-dimensional": lambda x, u: -0.5 * ((x + 1.0) / 0.01) ** 2 - 0.5 * ((u - 0.6) / 0.05) ** 2,
    "alias pair": lambda x, u: np.logaddexp(-0.5 * ((x + 1.2) / 0.004) ** 2 - 0.5 * ((u - 0.5) / 0.05) ** 2,
                                            -0.5 * ((x + 0.9) / 0.004) ** 2 - 0.5 * ((u - 0.7) / 0.05) ** 2 - 1.0),
}


@pytest.mark.parametrize("name", list(STARS))
def test_the_cells_integral_is_adaptive_grids_where_the_density_is_smooth(name):
    """Audit B1: every stored cell, the population density integrated over it (A41's contract,
    ``adaptive_grid.integrate``), against which the old 400-component mixture erred by 0.5–8.5 nats near the peak."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    g = ag.refine(STARS[name], ss.X_RANGE, ss.U_RANGE)
    C = np.array([[0.1**2, 0.0], [0.0, 0.1**2]])
    for cx in (-1.15, -1.0, -0.85):
        m = np.array([cx, cx - 0.6])
        assert abs(_term(g, m, C) - ag.integrate(g, _gauss_logp(m, C))) < 2e-3


def test_the_cells_integral_is_exact_in_u_where_the_bins_are_wide():
    """A narrow population (0.015 dex) against a one-dimensional star's 0.11-dex bins of u: exact in u (normal CDFs),
    where four nodes in u are not; checked against a fine quadrature of the stored, piecewise-constant likelihood."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    g = ag.refine(STARS["one-dimensional"], ss.X_RANGE, ss.U_RANGE)
    C = np.array([[0.015**2, 0.0], [0.0, 0.015**2]])
    m = np.array([-1.0, -1.0 - 0.63])
    cells = ss._cells_of(g, np.arange(g.n_cells), 0.0)
    pieces = ef.pieces_from_cells(cells, g.u_edges)
    logp = _gauss_logp(m, C)
    fine = []
    for x_lo, x_hi, u_lo, u_hi, lm in pieces:                               # 40 × 400 midpoints per piece
        xs = x_lo + (np.arange(40) + 0.5) / 40 * (x_hi - x_lo)
        us = u_lo + (np.arange(400) + 0.5) / 400 * (u_hi - u_lo)
        X, U = np.meshgrid(xs, us, indexing="ij")
        with np.errstate(divide="ignore"):
            fine.append(lm + np.log(np.mean(np.exp(logp(X, U)))))
    fine = float(np.logaddexp.reduce(fine))
    assert abs(_term(g, m, C) - fine) < 1e-3
    assert abs(ag.integrate(g, logp) - fine) > 10 * abs(_term(g, m, C) - fine)  # four nodes in u miss it


def test_no_cell_is_dropped():
    """A ridge 40 nats below the star's peak decides the integral when the population sits on it (the old mixture
    kept only cells within 20 nats of the peak)."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    f = lambda x, u: 40 * np.exp(-0.5 * ((x + 1.0) / 0.01) ** 2) + 30 * np.exp(-0.5 * ((u - 0.6) / 0.03) ** 2) - 10  # noqa: E731
    g = ag.refine(f, ss.X_RANGE, ss.U_RANGE)
    C = np.array([[0.121**2, 0.97 * 0.121 * 0.078], [0.97 * 0.121 * 0.078, 0.078**2]])
    m = np.array([-1.8, -2.4])
    assert abs(_term(g, m, C) - ag.integrate(g, _gauss_logp(m, C))) < 0.05
    assert len(ef.pieces_from_cells(ss._cells_of(g, np.arange(g.n_cells), 0.0), g.u_edges)) >= g.n_cells


def test_a_survey_of_cells_fits():
    """The fit runs on cell stars (chunked over stars, a padded chunk included): its likelihood and gradient finite, and
    L-BFGS takes steps (2026-11-27: a NaN gradient stopped it at iteration 0)."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    pieces = []
    for cx in np.linspace(-1.3, -0.7, 11):
        g = ag.refine(lambda x, u, cx=cx: -0.5 * ((x - cx) / 0.02) ** 2, ss.X_RANGE, ss.U_RANGE, max_cells=600)
        pieces.append(ef.pieces_from_cells(ss._cells_of(g, np.arange(g.n_cells), 0.0), g.u_edges))
    n = len(pieces)
    data = ef.Survey.from_cells(pieces, np.linspace(2.6, 3.4, n), np.full(n, -0.15), np.full(n, np.nan))
    ll, grad = jax.value_and_grad(ef.log_likelihood)(jnp.asarray(ef.start(data)), data)
    assert np.isfinite(float(ll)) and np.all(np.isfinite(np.asarray(grad)))
    r = ef.fit(data, maxiter=20)
    assert r["iterations"] > 0 and np.isfinite(r["neg_log_post"])


def test_the_cells_integrals_gradient_is_finite_in_the_far_tails():
    """Both bounds deep in the same tail (Φ(b) − Φ(a) underflows in one ordering): value and gradient finite, the value
    the bounds-flipped one (2026-11-27: selecting between two evaluated branches gave NaN gradients, 0 · NaN)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    a = rng.uniform(-40, 40, 20_000)
    b = a + 10 ** rng.uniform(-8, np.log10(30), a.size)
    val = ef._log_diff_ndtr(jnp.asarray(a), jnp.asarray(b))
    ga, gb = jax.vmap(jax.grad(ef._log_diff_ndtr, argnums=(0, 1)))(jnp.asarray(a), jnp.asarray(b))
    assert np.all(np.isfinite(np.asarray(val))) and np.all(np.isfinite(np.asarray(ga))) and np.all(np.isfinite(np.asarray(gb)))
    from scipy.special import log_ndtr
    mid = (np.abs(a) < 5) & (b - a > 1e-3)                    # where the direct difference is accurate
    direct = np.log(np.exp(log_ndtr(b[mid])) - np.exp(log_ndtr(a[mid])))
    assert np.allclose(np.asarray(val)[mid], direct, atol=1e-9)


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


def test_per_star_covariances_undo_the_bias_of_one_luminosity_error():
    """Audit B2: luminosity errors that grow along the branch (0.03 → 0.18 dex, correlated with τ's as an extinction
    error makes them): the global σ_L biases the exponents (a_g 0.79, a_ρ 0.37 for 1 and ½ on this survey), each star's
    covariance recovers them."""
    from gaia_asteroseismology.population_inference.hierarchical_model import SIG_OUT
    pop = default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05)
    s = pop.sample(2000, np.random.default_rng(5))
    rng = np.random.default_rng(6)
    comps = [ef.components_from_truth(y + rng.normal(0, 0.01, 2), 0.01) for y in s["logy"]]
    n = len(s["l"])
    sl, st, rho = 0.03 + 0.15 * (s["l"] - 2.5) / 1.2, 0.006, 0.6
    R = np.zeros((n, 3, 3))
    R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = sl**2, st**2, 0.01
    R[:, 0, 1] = R[:, 1, 0] = rho * sl * st
    e = np.array([rng.multivariate_normal([0.0, 0.0], R[i, :2, :2]) for i in range(n)])
    L = s["l"] + e[:, 0] + s["outlier"] * rng.normal(0, SIG_OUT, n)
    T = s["tau"] + e[:, 1]
    truth = ef.truth_theta(pop.hyper, population=pop)
    own = ef.fit(ef.Survey.build(comps, L, T, s["M_obs"], R_obs=R), maxiter=1500)
    for k in ("a_g", "a_rho"):
        assert abs(own["theta"][k] - truth[k]) < 3 * own["error"][k], k
    one = ef.fit(ef.Survey.build(comps, L, T, s["M_obs"]), maxiter=1500)
    assert one["theta"]["a_g"] < truth["a_g"] - 0.1 and one["theta"]["a_rho"] < truth["a_rho"] - 0.05


def test_the_thermometers_results_become_the_fits_measurements():
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    cov = np.tile(np.array([[0.01, 0.001, 0.002], [0.001, 0.0004, 0.0001], [0.002, 0.0001, 0.04]]), (2, 1, 1))
    m = ef.measurements_from_thermometer([3.0, 3.2], [3.6, 3.62], cov, [-0.2, np.nan])
    np.testing.assert_allclose(m["T_obs"], np.array([3.6, 3.62]) - LOG_TEFF_SUN)
    np.testing.assert_allclose(m["R_obs"][0], cov[0])                         # a measured φ keeps its correlations
    assert m["R_obs"][1, 2, 0] == 0 and m["R_obs"][1, 2, 2] == ef.MISSING   # an unmeasured one informs nothing
    np.testing.assert_allclose(m["R_obs"][1, :2, :2], cov[1, :2, :2]) and np.testing.assert_allclose(m["F_err"][0], 0.2)
    with pytest.raises(ValueError, match="positive definite"):
        ef.Survey.build([ef.components_from_truth([1.5, 0.5])], [3.0], [0.0], [np.nan], R_obs=np.zeros((1, 3, 3)))
