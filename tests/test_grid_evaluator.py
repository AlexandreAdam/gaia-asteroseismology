"""``star_inference.grid_evaluator``: a cell's likelihood against brute-force quadrature over the amplitude at the same
nodes of Γ and s (the Laplace step's accuracy), its outputs' shapes, and one compiled function reused across calls."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import grid_evaluator as ge
from gaia_asteroseismology.star_inference.star_likelihood import StarData
from gaia_asteroseismology.stars.solar_like import large_separation


def a_star(seed=0, n=60, amplitude=0.02, nu=0.05):
    """A G-only star with an injected oscillation (no outliers: the brute force needs the plain likelihood)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 3000, n))
    y = amplitude * np.sin(2 * np.pi * nu * t + rng.uniform(0, 6.3)) + 0.003 * rng.normal(size=n)
    return StarData(t=t, band=np.zeros(n, int), y=y, sigma=np.full(n, 0.003))


def test_lobatto_nodes_include_the_ends_and_are_exact_to_degree_2n_minus_3():
    for n in (3, 5, 7):
        x, lw = ge.gauss_lobatto(n, 0.0, 1.0)
        assert x[0] == 0.0 and x[-1] == 1.0 and np.isclose(np.exp(lw).sum(), 1.0)
        for k in range(2 * n - 2):
            assert np.isclose(np.sum(np.exp(lw) * x**k), 1 / (k + 1))


@pytest.mark.slow
def test_a_cell_matches_quadrature_over_the_amplitude():
    star = a_star()
    priors = ge.GridPriors(n_q=2, n_s=2)
    ev = ge.CellEvaluator(star, priors)
    x, u = np.array([np.log10(0.05), np.log10(0.08)]), np.array([0.6, 0.9])
    out = ev(x, u)
    assert out["log_like_s"].shape == (2, 2) and np.all(np.isfinite(out["log_like"]))
    lnA = np.linspace(priors.mu_u - 7 * priors.s_u, priors.mu_u + 7 * priors.s_u, 1201)
    log_prior = -0.5 * ((lnA - priors.mu_u) / priors.s_u) ** 2 - np.log(priors.s_u * np.sqrt(2 * np.pi))
    brute = jax.jit(jax.vmap(lambda th, a: star.loglike(ge.MODEL, tuple(th), jnp.exp(a)), in_axes=(None, 0)))
    for i in range(2):
        nu_c = 10 ** x[i]
        c = nu_c / 10 ** u[i] / large_separation(nu_c)
        total = []
        for s, ws in zip(ev.s, ev.log_ws, strict=True):
            for q, wq in zip(ev.q, ev.log_wq, strict=True):
                ll = np.asarray(brute(np.array([nu_c, nu_c / q, s, c]), lnA))
                g = ll + log_prior
                total.append(ws + wq + np.log(np.trapezoid(np.exp(g - g.max()), lnA)) + g.max())
        assert abs(out["log_like"][i] - np.logaddexp.reduce(total)) < 0.05      # Laplace in ln A
    ev(x + 1e-3, u)                                                              # same shapes: no new compile
    assert len([k for k in ge._COMPILED if k[0] == id(star.noise)]) == 1
