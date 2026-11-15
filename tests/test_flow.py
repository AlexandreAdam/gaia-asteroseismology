"""The flow-matching head and the posterior model (M10.4): parameter space, head, loss, sampler, density."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import multivariate_normal

from gaia_asteroseismology.amortized.encoder import EncoderConfig
from gaia_asteroseismology.amortized.flow import (
    FlowHead,
    HeadConfig,
    flow_matching_loss,
    log_prob,
    sample,
)
from gaia_asteroseismology.amortized.parameters import ONE_MODE, TEMPLATE, ParameterSpace
from gaia_asteroseismology.amortized.posterior import build_posterior
from gaia_asteroseismology.amortized.stream import PARAMS, draw_stars, pack
from gaia_asteroseismology.simulation.template_prior import TemplatePrior


def prior_theta(n, seed=0):
    d = TemplatePrior().sample(n, np.random.default_rng(seed))
    return np.stack([d[k] for k in PARAMS], axis=1)


@pytest.mark.parametrize("names", [ONE_MODE, TEMPLATE])
def test_the_parameter_space_round_trips(names):
    space = ParameterSpace.from_prior(names)
    theta = prior_theta(500)
    back = space.inverse(space.forward(theta))
    for i, n in enumerate(PARAMS):
        if n in names:
            np.testing.assert_allclose(back[n], theta[:, i], rtol=1e-9)


def test_log_uniform_parameters_map_onto_minus_one_to_one():
    space = ParameterSpace.from_prior(TEMPLATE)
    phi = np.asarray(space.forward(prior_theta(5000)))
    for i, n in enumerate(space.names):
        if n != "shape":
            assert -1 - 1e-9 <= phi[:, i].min() and phi[:, i].max() <= 1 + 1e-9, n
    assert 0.5 < phi[:, space.names.index("shape")].std() < 1.5


@pytest.mark.parametrize("names", [ONE_MODE, TEMPLATE])
def test_the_log_jacobian_is_the_log_determinant(names):
    space = ParameterSpace.from_prior(names)
    idx = [PARAMS.index(n) for n in space.names]
    theta = prior_theta(5, seed=1)
    for th in theta:
        def f(x, th=th):
            return space.forward(jnp.asarray(th).at[jnp.array(idx)].set(x))
        jac = jax.jacfwd(f)(jnp.asarray(th[idx]))
        np.testing.assert_allclose(space.log_jacobian(th), np.linalg.slogdet(np.asarray(jac))[1], rtol=1e-8)


def test_bad_parameter_choices_are_refused():
    with pytest.raises(ValueError):
        HeadConfig(parameters=("amplitude", "linewidth"))
    with pytest.raises(ValueError):
        ParameterSpace.from_prior(("amplitude", "numax"))


def test_a_fresh_head_is_the_standard_normal():
    head = FlowHead(HeadConfig(width=32, blocks=2), 8, jax.random.PRNGKey(0))
    z = jnp.ones(8)
    assert np.all(np.asarray(head(jnp.ones(3), 0.3, z)) == 0)
    pts = jax.random.normal(jax.random.PRNGKey(1), (5, 3))
    np.testing.assert_allclose(log_prob(head, pts, z, steps=4),
                               multivariate_normal.logpdf(pts, jnp.zeros(3), jnp.eye(3)), atol=1e-5)


def _adam(head, grads, state, i, lr=2e-3, b1=0.9, b2=0.999):
    m, v = state
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, grads)
    update = jax.tree.map(lambda m, v: -lr * (m / (1 - b1**i)) / (jnp.sqrt(v / (1 - b2**i)) + 1e-8), m, v)
    return eqx.apply_updates(head, update), (m, v)


def test_the_head_learns_a_conditional_gaussian():
    """φ | z ~ N(M z, L Lᵀ): after training, its samples and its density match."""
    M = jnp.array([[0.8, 0.0], [0.3, -0.5]])
    L = jnp.array([[0.3, 0.0], [0.2, 0.15]])
    head = FlowHead(HeadConfig(parameters=("amplitude", "frequency"), width=64, blocks=2), 2, jax.random.PRNGKey(0))
    params = eqx.filter(head, eqx.is_inexact_array)
    state = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))

    @eqx.filter_jit
    def step(head, state, key, i):
        k1, k2, k3 = jax.random.split(key, 3)
        z = jax.random.normal(k1, (512, 2))
        phi = z @ M.T + jax.random.normal(k2, (512, 2)) @ L.T
        loss, grads = eqx.filter_value_and_grad(flow_matching_loss)(head, phi, z, k3)
        return (*_adam(head, grads, state, i), loss)

    key = jax.random.PRNGKey(1)
    for i in range(1, 1501):
        key, k = jax.random.split(key)
        head, state, _ = step(head, state, k, jnp.asarray(i, jnp.float32))
    z0 = jnp.array([0.7, -1.2])
    x = np.asarray(sample(head, z0, jax.random.PRNGKey(5), 20000))
    np.testing.assert_allclose(x.mean(0), M @ z0, atol=0.06)
    np.testing.assert_allclose(np.cov(x.T), L @ L.T, rtol=0.25, atol=0.01)
    pts = M @ z0 + jax.random.normal(jax.random.PRNGKey(7), (50, 2)) @ L.T
    diff = np.asarray(log_prob(head, pts, z0) - multivariate_normal.logpdf(pts, M @ z0, L @ L.T))
    assert abs(np.median(diff)) < 0.1


@pytest.fixture(scope="module")
def batch():
    return pack(draw_stars(6, np.random.default_rng(4))[0])


SMALL = EncoderConfig(width=32, depth=1, heads=4, n_frequencies=8, summary=16)


@pytest.mark.parametrize("names", [ONE_MODE, TEMPLATE])
def test_the_posterior_model_trains_samples_and_scores(batch, names):
    model = build_posterior(SMALL, HeadConfig(parameters=names, width=32, blocks=2), jax.random.PRNGKey(0))
    loss, grads = eqx.filter_value_and_grad(lambda m: m.loss(batch, jax.random.PRNGKey(1)))(model)
    assert np.isfinite(loss) and np.abs(np.asarray(grads.head.out.weight)).max() > 0
    # once the head's output is not zero, the gradient reaches the encoder
    moved = eqx.tree_at(lambda m: m.head.out.weight, model, 0.1 * jnp.ones_like(model.head.out.weight))
    g = eqx.filter_grad(lambda m: m.loss(batch, jax.random.PRNGKey(1)))(moved)
    assert np.abs(np.asarray(g.encoder.token_embedding.weight)).max() > 0
    draws = model.sample(batch, jax.random.PRNGKey(2), 7, steps=4)
    assert set(draws) == set(names) and all(v.shape == (6, 7) for v in draws.values())
    assert all(np.all(np.asarray(v) > 0) for v in draws.values())
    lq = model.log_prob(batch, np.repeat(batch["theta"][:, None], 3, 1), steps=4)
    assert lq.shape == (6, 3) and np.isfinite(lq).all()
