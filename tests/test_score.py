"""The diffusions, the score head and the posterior model (M10.4): SDEs, energy, loss, samplers, density."""
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import multivariate_normal

from gaia_asteroseismology.amortized.encoder import EncoderConfig
from gaia_asteroseismology.amortized.parameters import ONE_MODE, TEMPLATE
from gaia_asteroseismology.amortized.posterior import build_posterior
from gaia_asteroseismology.amortized.score import (
    EnergyHead,
    HeadConfig,
    build_head,
    score_matching_loss,
)
from gaia_asteroseismology.amortized.sde import SDES, VP
from gaia_asteroseismology.amortized.solvers import (
    log_prob,
    sample_ode,
    sample_sde,
    stiffness_flow,
    time_grid,
)
from gaia_asteroseismology.amortized.stream import draw_stars, pack


@pytest.mark.parametrize("name", sorted(SDES))
def test_drift_and_diffusion_follow_from_the_marginals(name):
    """d s²/dt = 2 f s² + g² for the reference marginal; the noise level falls monotonically."""
    sde = SDES[name]()
    ts = jnp.linspace(sde.epsilon + 1e-3, sde.T - 1e-3, 50)
    ds2 = jax.vmap(jax.grad(lambda t: sde.scale(t) ** 2))(ts)
    np.testing.assert_allclose(ds2, 2 * jax.vmap(sde.f)(ts) * jax.vmap(sde.scale)(ts) ** 2 + jax.vmap(sde.g2)(ts),
                               rtol=2e-3, atol=1e-5)
    assert np.all(np.asarray(jax.vmap(sde.g2)(ts)) > 0)
    assert np.all(np.diff(np.asarray(jax.vmap(sde.log_snr)(ts))) < 0)
    assert abs(float(sde.mu(sde.epsilon)) - 1) < 2e-3 and float(sde.sigma(sde.epsilon)) < 3e-3


@pytest.mark.parametrize("name", sorted(SDES))
def test_the_log_snr_inverts_even_close_to_the_data(name):
    sde = dataclasses.replace(SDES[name](), epsilon=1e-7) if name in ("vp", "cosine") else SDES[name]()
    ts = jnp.concatenate([jnp.geomspace(max(sde.epsilon, 1e-7) * 2, 1e-2, 10), jnp.linspace(0.05, sde.T - 1e-3, 10)])
    back = sde.time_at_log_snr(jax.vmap(sde.log_snr)(ts))
    np.testing.assert_allclose(back, ts, rtol=1e-3, atol=1e-6)


@pytest.mark.slow
def test_training_times_can_be_drawn_uniform_in_log_snr():
    head = EnergyHead(HeadConfig(width=16, blocks=1, time_sampling="log_snr"), 2, jax.random.PRNGKey(0))
    loss = score_matching_loss(head, jnp.zeros((8, 3)), jnp.zeros((8, 2)), jax.random.PRNGKey(1))
    assert np.isfinite(loss)
    with pytest.raises(ValueError):
        HeadConfig(time_sampling="edm")


@pytest.mark.parametrize("name", ["vp", "cosine", "straight"])
def test_the_head_sees_the_noise_level_not_the_time(name):
    """Conditioned on λ, the head tells apart the last two nats of noise before the data, a sliver of t for these SDEs;
    conditioned on t, the features there barely change."""
    sde = dataclasses.replace(SDES[name](), epsilon=1e-6)
    ts = sde.time_at_log_snr(jnp.linspace(float(sde.log_snr(sde.epsilon)), float(sde.log_snr(sde.epsilon)) - 2, 2))
    spread = {}
    for conditioning in ("log_snr", "time"):
        head = EnergyHead(HeadConfig(width=16, blocks=1, sde=sde, conditioning=conditioning), 2, jax.random.PRNGKey(0))
        a, b = (np.asarray(head.noise_features(t))[:-1] for t in ts)      # the Fourier part, without λ/8
        spread[conditioning] = np.abs(a - b).max()
        position = a[-1]
        assert 0 <= position <= 1
    assert spread["log_snr"] > 0.2 and spread["time"] < 0.05
    with pytest.raises(ValueError):
        HeadConfig(conditioning="sigma")


@pytest.mark.slow
@pytest.mark.parametrize("name", ["cosine", "ve"])
def test_a_fresh_score_network_is_the_reference_gaussian_too(name):
    """The score network shares the energy head's body and preconditioning: fresh, it is N(0, v I), samples and
    density; it has no energy."""
    sde = SDES[name]()
    head = build_head(HeadConfig(sde=sde, width=32, blocks=2, parameterization="score"), 8, jax.random.PRNGKey(0))
    z, v = jnp.ones(8), sde.data_scale**2
    x = jnp.array([0.3, -1.0, 2.0])
    np.testing.assert_allclose(head.score(x, 0.4, z), -x / sde.scale(0.4) ** 2, rtol=1e-5)
    pts = jnp.sqrt(v) * jax.random.normal(jax.random.PRNGKey(1), (5, 3))
    np.testing.assert_allclose(log_prob(head, pts, z, steps=64),
                               multivariate_normal.logpdf(pts, jnp.zeros(3), v * jnp.eye(3)), atol=0.05)
    with pytest.raises(TypeError):
        head.energy(x, 0.4, z)
    with pytest.raises(ValueError):
        HeadConfig(parameterization="flow")


@pytest.mark.slow
def test_the_tweedie_terms_of_the_loss():
    """The hinge is silent for the reference Gaussian (σ²/s_t² ≤ 1) and fires on an energy made too sharp; the
    second-order term adds a finite amount with finite gradients."""
    phi, z, key = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (16, 3)), jnp.ones((16, 2)), jax.random.PRNGKey(1)

    def loss(head):
        return score_matching_loss(head, phi, z, key)

    fresh = EnergyHead(HeadConfig(width=16, blocks=1), 2, jax.random.PRNGKey(2))
    hinged = EnergyHead(HeadConfig(width=16, blocks=1, tweedie_weight=1.0), 2, jax.random.PRNGKey(2))
    assert float(loss(hinged)) == pytest.approx(float(loss(fresh)), rel=1e-6)
    big = 30.0 * jax.random.normal(jax.random.PRNGKey(3), fresh.out.weight.shape)
    sharpen = lambda h: eqx.tree_at(lambda m: m.out.weight, h, big)  # noqa: E731
    assert float(loss(sharpen(hinged))) > float(loss(sharpen(fresh))) + 1e-3
    second = EnergyHead(HeadConfig(width=16, blocks=1, second_order_weight=1.0), 2, jax.random.PRNGKey(2))
    value, grads = eqx.filter_value_and_grad(loss)(second)
    assert np.isfinite(float(value)) and float(value) > float(loss(fresh))
    assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree.leaves(grads))


@pytest.mark.parametrize("name", sorted(SDES))
@pytest.mark.parametrize("grid", ["time", "log_snr"])
def test_the_time_grids_run_from_noise_to_data(name, grid):
    sde = SDES[name]()
    ts = np.asarray(time_grid(sde, 16, grid))
    assert ts.shape == (17,) and np.all(np.diff(ts) < 0)
    np.testing.assert_allclose([ts[0], ts[-1]], [sde.T, sde.epsilon], rtol=1e-4, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SDES))
def test_a_fresh_head_is_the_reference_gaussian(name):
    """Zero output layer: the score is −x/s_t², the samples and the density those of N(0, v I)."""
    sde = SDES[name]()
    head = EnergyHead(HeadConfig(sde=sde, width=32, blocks=2), 8, jax.random.PRNGKey(0))
    z, v = jnp.ones(8), sde.data_scale**2
    x = jnp.array([0.3, -1.0, 2.0])
    np.testing.assert_allclose(head.score(x, 0.4, z), -x / sde.scale(0.4) ** 2, rtol=1e-5)
    np.testing.assert_allclose(head.score(x, 0.4, z), -jax.grad(head.energy)(x, 0.4, z), rtol=1e-6)
    pts = jnp.sqrt(v) * jax.random.normal(jax.random.PRNGKey(1), (5, 3))
    np.testing.assert_allclose(log_prob(head, pts, z, steps=64),
                               multivariate_normal.logpdf(pts, jnp.zeros(3), v * jnp.eye(3)), atol=0.05)
    draws = np.asarray(sample_ode(head, z, jax.random.PRNGKey(2), 4000, 64))
    np.testing.assert_allclose(draws.std(0), np.sqrt(v), rtol=0.06)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SDES))
def test_the_stiffness_grid_reproduces_the_reference_gaussian(name):
    """Steps sized to the stiffness: a fresh head's samples and density are N(0, v I), as on the fixed grid."""
    sde = SDES[name]()
    head = EnergyHead(HeadConfig(sde=sde, width=32, blocks=2), 8, jax.random.PRNGKey(0))
    z, v = jnp.ones(8), sde.data_scale**2
    pts = jnp.sqrt(v) * jax.random.normal(jax.random.PRNGKey(1), (5, 3))
    np.testing.assert_allclose(log_prob(head, pts, z, grid="stiffness", c=0.05),
                               multivariate_normal.logpdf(pts, jnp.zeros(3), v * jnp.eye(3)), atol=0.05)
    draws = np.asarray(sample_ode(head, z, jax.random.PRNGKey(2), 4000, grid="stiffness", c=0.05))
    np.testing.assert_allclose(draws.std(0), np.sqrt(v), rtol=0.06)
    _, _, steps = stiffness_flow(head, z, sde.prior_sample(jax.random.PRNGKey(3), (4, 3)), c=0.25)
    assert np.all(np.asarray(steps) > 0) and np.all(np.asarray(steps) < 4000)


@pytest.mark.slow
def test_an_extra_score_moves_the_samples():
    head = EnergyHead(HeadConfig(width=32, blocks=2), 8, jax.random.PRNGKey(0))
    z = jnp.ones(8)
    plain = np.asarray(sample_ode(head, z, jax.random.PRNGKey(2), 2000, 16))
    zero = np.asarray(sample_ode(head, z, jax.random.PRNGKey(2), 2000, 16, extra_score=lambda x, t: 0 * x))
    np.testing.assert_allclose(plain, zero, atol=1e-6)
    pulled = np.asarray(sample_ode(head, z, jax.random.PRNGKey(2), 2000, 16,
                                   extra_score=lambda x, t: jnp.array([2.0, 0.0, 0.0])))
    assert pulled[:, 0].mean() > plain[:, 0].mean() + 0.3
    np.testing.assert_allclose(pulled[:, 1:].mean(0), plain[:, 1:].mean(0), atol=0.05)


def _adam(head, grads, state, i, lr=2e-3, b1=0.9, b2=0.999):
    m, v = state
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, grads)
    update = jax.tree.map(lambda m, v: -lr * (m / (1 - b1**i)) / (jnp.sqrt(v / (1 - b2**i)) + 1e-8), m, v)
    return eqx.apply_updates(head, update), (m, v)


@pytest.mark.slow
def test_the_head_learns_a_conditional_gaussian():
    """φ | z ~ N(M z, L Lᵀ), cosine SDE: after training, its samples (ODE and SDE) and its density match."""
    M = jnp.array([[0.8, 0.0], [0.3, -0.5]])
    L = jnp.array([[0.3, 0.0], [0.2, 0.15]])
    config = HeadConfig(parameters=("amplitude", "frequency"), sde=SDES["cosine"](), width=64, blocks=2)
    head = EnergyHead(config, 2, jax.random.PRNGKey(0))
    params = eqx.filter(head, eqx.is_inexact_array)
    state = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))

    @eqx.filter_jit
    def step(head, state, key, i):
        k1, k2, k3 = jax.random.split(key, 3)
        z = jax.random.normal(k1, (512, 2))
        phi = z @ M.T + jax.random.normal(k2, (512, 2)) @ L.T
        loss, grads = eqx.filter_value_and_grad(score_matching_loss)(head, phi, z, k3)
        return (*_adam(head, grads, state, i), loss)

    key = jax.random.PRNGKey(1)
    for i in range(1, 2001):
        key, k = jax.random.split(key)
        head, state, _ = step(head, state, k, jnp.asarray(i, jnp.float32))
    z0 = jnp.array([0.7, -1.2])
    for x in (sample_ode(head, z0, jax.random.PRNGKey(5), 20000, 32),
              sample_sde(head, z0, jax.random.PRNGKey(6), 20000, 256)):
        x = np.asarray(x)
        np.testing.assert_allclose(x.mean(0), M @ z0, atol=0.04)
        np.testing.assert_allclose(np.cov(x.T), L @ L.T, rtol=0.15, atol=0.01)
    pts = M @ z0 + jax.random.normal(jax.random.PRNGKey(7), (100, 2)) @ L.T
    diff = np.asarray(log_prob(head, pts, z0, 32) - multivariate_normal.logpdf(pts, M @ z0, L @ L.T))
    assert abs(np.median(diff)) < 0.1 and np.subtract(*np.percentile(diff, [75, 25])) < 0.3


@pytest.fixture(scope="module")
def batch():
    return pack(draw_stars(6, np.random.default_rng(4))[0])


SMALL = EncoderConfig(width=32, depth=1, heads=4, n_frequencies=8, summary=16)


@pytest.mark.slow
@pytest.mark.parametrize("names", [ONE_MODE, TEMPLATE])
def test_the_posterior_model_trains_samples_and_scores(batch, names):
    model = build_posterior(SMALL, HeadConfig(parameters=names, sde=VP(), width=32, blocks=2), jax.random.PRNGKey(0))
    loss, grads = eqx.filter_value_and_grad(lambda m: m.loss(batch, jax.random.PRNGKey(1)))(model)
    assert np.isfinite(loss) and np.abs(np.asarray(grads.head.out.weight)).max() > 0
    # once the head's output is not zero, the gradient reaches the encoder
    moved = eqx.tree_at(lambda m: m.head.out.weight, model, 0.1 * jnp.ones_like(model.head.out.weight))
    g = eqx.filter_grad(lambda m: m.loss(batch, jax.random.PRNGKey(1)))(moved)
    assert np.abs(np.asarray(g.encoder.token_embedding.weight)).max() > 0
    for method in ("euler", "heun", "rk4", "euler_maruyama"):
        draws = model.sample(batch, jax.random.PRNGKey(2), 7, steps=4, method=method)
        assert set(draws) == set(names) and all(v.shape == (6, 7) for v in draws.values())
        assert all(np.all(np.asarray(v) > 0) for v in draws.values())
    draws = model.sample(batch, jax.random.PRNGKey(2), 7, grid="stiffness", c=1.0)
    assert all(v.shape == (6, 7) and np.all(np.isfinite(np.asarray(v))) for v in draws.values())
    lq = model.log_prob(batch, np.repeat(batch["theta"][:, None], 3, 1), steps=4)
    assert lq.shape == (6, 3) and np.isfinite(lq).all()
    lq = model.log_prob(batch, np.repeat(batch["theta"][:, None], 3, 1), grid="stiffness", c=1.0)
    assert lq.shape == (6, 3) and np.isfinite(lq).all()
    with pytest.raises(ValueError):
        model.sample(batch, jax.random.PRNGKey(2), 7, method="langevin")
    with pytest.raises(ValueError):
        model.sample(batch, jax.random.PRNGKey(2), 7, method="euler_maruyama", grid="stiffness")
