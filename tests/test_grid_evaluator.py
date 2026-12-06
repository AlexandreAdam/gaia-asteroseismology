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
    lnA = np.linspace(*priors.u_range, 4001)                         # the amplitude's interim prior: flat in ln A
    log_prior = np.full(lnA.size, -np.log(priors.u_range[1] - priors.u_range[0]))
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


def test_the_node_sums_match_numpy_and_keep_an_empty_cell_at_minus_infinity():
    rng = np.random.default_rng(3)
    ll = rng.normal(-50, 5, (3, 4, 5))
    ll[1] = -np.inf                                                              # every node of cell 1 impossible
    ll[2, 0, :] = -np.inf                                                        # one node of s impossible in cell 2
    a_hat, a_sd = rng.uniform(0.01, 0.1, ll.shape), rng.uniform(0.001, 0.01, ll.shape)
    _, lwq = ge.gauss_legendre(5, 0.0, 1.0)
    _, lws = ge.gauss_lobatto(4, 0.0, 1.0)
    log_like, per_s, a_best, sd_best = (np.asarray(v) for v in ge.node_sums(*map(jnp.asarray, (ll, a_hat, a_sd, lwq,
                                                                                                   lws))))
    ref_s = np.logaddexp.reduce(ll + lwq[None, None, :], axis=2)
    ref = np.logaddexp.reduce(ref_s + lws[None, :], axis=1)
    assert np.allclose(log_like[[0, 2]], ref[[0, 2]]) and np.allclose(per_s[[0, 2]], ref_s[[0, 2]])
    assert log_like[1] == -np.inf and np.all(per_s[1] == -np.inf) and per_s[2, 0] == -np.inf
    best = np.argmax((ll + lwq[None, None, :] + lws[None, :, None]).reshape(3, -1), axis=1)
    assert np.allclose(a_best[[0, 2]], a_hat.reshape(3, -1)[[0, 2], best[[0, 2]]])
    assert np.allclose(sd_best[[0, 2]], a_sd.reshape(3, -1)[[0, 2], best[[0, 2]]])


@pytest.mark.slow
def test_the_cells_on_the_device_match_the_rows_summed_on_the_host():
    star = a_star(seed=1)
    ev = ge.CellEvaluator(star, ge.GridPriors(n_q=3, n_s=3))
    x, u = np.log10([0.03, 0.05, 0.08]), np.array([0.5, 0.7, 0.9])
    out = ev(x, u)
    nu_c = 10 ** x
    c = nu_c / 10 ** u / large_separation(nu_c)
    th = np.stack(np.broadcast_arrays(nu_c[:, None, None], nu_c[:, None, None] / ev.q[None, None, :],
                                      ev.s[None, :, None], c[:, None, None]), axis=-1).reshape(-1, 4)
    ll = ev.likelihoods(th)[0].reshape(3, 3, 3)
    ref_s = np.logaddexp.reduce(ll + ev.log_wq[None, None, :], axis=2)
    assert np.allclose(out["log_like_s"], ref_s, atol=1e-6)
    assert np.allclose(out["log_like"], np.logaddexp.reduce(ref_s + ev.log_ws[None, :], axis=1), atol=1e-6)
