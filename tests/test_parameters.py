"""The parameter space of the per-star posterior (M10.4): θ ↔ φ, its Jacobian, the choices refused."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized.parameters import ONE_MODE, TEMPLATE, ParameterSpace
from gaia_asteroseismology.amortized.score import HeadConfig
from gaia_asteroseismology.amortized.stream import PARAMS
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
