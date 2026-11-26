"""Guided NPE-IS's draws (``amortized.population_guidance``) on a toy whose answer is known: a stand-in head whose
posterior under the training prior is a broad Gaussian in φ (its score exact at every noise level), a narrow population
in (log ν_c, log Δν). Unguided draws keep a few percent effective under the population; the matched guidance lands on
the target and keeps most; adding the population's score alone collapses the draws; the noisy form diverges."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized import population_guidance as pg
from gaia_asteroseismology.amortized import solvers
from gaia_asteroseismology.amortized.importance_terms import Kernels
from gaia_asteroseismology.amortized.parameters import ParameterSpace
from gaia_asteroseismology.amortized.score import STRAIGHT_EPSILON
from gaia_asteroseismology.amortized.sde import straight_matched


@pytest.fixture(scope="module")
def toy():
    space = ParameterSpace.from_prior(("frequency", "dnu_factor"))
    sde = straight_matched(STRAIGHT_EPSILON)
    coords = pg._coordinates(space)[2]
    x0 = -1.3
    pop_mean, pop_cov = np.array([x0, x0 - np.log10(5.0)]), np.diag([0.05**2, 0.02**2])
    m_phi, _ = pg.phi_gaussian(coords, pop_mean, pop_cov)
    m0, s0 = jnp.asarray(m_phi + np.array([0.25, -0.15])), jnp.diag(jnp.array([0.4**2, 0.4**2]))

    class Head:
        config = SimpleNamespace(parameters=("frequency", "dnu_factor"))

        def __init__(self):
            self.sde = sde

        def score(self, x, t, z):
            mu, s = sde.mu(t), sde.sigma(t)
            return -jnp.linalg.solve(mu**2 * s0 + s**2 * jnp.eye(2), x - mu * m0)

    def log_target(phi):
        d = phi - np.asarray(m0)
        lp = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(np.asarray(s0)), d)
        return lp + np.array(jax.vmap(lambda p: pg.log_ratio(p[0], p[1], coords, pop_mean, pop_cov))(jnp.asarray(phi)))

    def ess(draws, k=2048):
        q = Kernels.on(np.asarray(draws), 1.5)
        z = q.sample(k, np.random.default_rng(1))
        lw = log_target(z) - q.log_density(z)
        w = np.exp(lw - lw.max())
        return w.sum() ** 2 / np.sum(w**2) / k
    return SimpleNamespace(space=space, sde=sde, head=Head(), pop_mean=pop_mean, pop_cov=pop_cov, ess=ess)


def draws(toy, extra, seed=3):
    return np.asarray(solvers.sample_ode(toy.head, None, jax.random.PRNGKey(seed), 256, steps=32, extra_score=extra))


def test_matched_guidance_lands_on_the_population_weighted_target(toy):
    unguided = draws(toy, None, seed=0)
    matched = draws(toy, pg.extra_score(toy.space, toy.sde, toy.pop_mean, toy.pop_cov, "matched", post_pairs=unguided))
    noised = draws(toy, pg.extra_score(toy.space, toy.sde, toy.pop_mean, toy.pop_cov, "noised"))
    e_u, e_m, e_n = toy.ess(unguided), toy.ess(matched), toy.ess(noised)
    assert e_u < 0.03 and e_m > 0.6 and e_n > 3 * e_u          # matched: most draws effective; noised: better than none


def test_the_noisy_form_diverges_for_a_narrow_population(toy):
    out = draws(toy, pg.extra_score(toy.space, toy.sde, toy.pop_mean, toy.pop_cov, "noisy"))
    assert not np.all(np.isfinite(out))


def test_two_stars_guidance_share_one_compilation(toy):
    import equinox as eqx
    traces = []

    @eqx.filter_jit
    def at(g, x):
        traces.append(1)
        return g(x, 0.5)
    unguided = draws(toy, None, seed=0)
    for shift in (0.0, 0.1):
        g = pg.extra_score(toy.space, toy.sde, toy.pop_mean + shift, toy.pop_cov, "matched", post_pairs=unguided)
        at(g, jnp.zeros(2))
    assert len(traces) == 1


def test_the_pair_of_coordinates_from_z_agrees_with_the_parameter_space(toy):
    from gaia_asteroseismology.amortized.importance_terms import z_of_theta
    from gaia_asteroseismology.stars.solar_like import large_separation
    nu = np.array([0.02, 0.05, 0.2])
    c = np.array([0.9, 1.0, 1.1])
    z = z_of_theta(nu, nu / 20, np.full(3, 0.5), c)
    theta = np.zeros((3, 7))
    theta[:, 1], theta[:, 4] = nu, c
    phi = np.asarray(toy.space.forward(jnp.asarray(theta)))
    assert np.allclose(pg.phi_pair_of_z(toy.space, z), phi, atol=1e-5)
    assert np.allclose(10 ** z[:, 1], nu / (c * large_separation(nu)))
