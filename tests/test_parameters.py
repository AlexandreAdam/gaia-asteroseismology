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
    """θ from the template prior, with band ratios about the law at 4000 K (15 % scatter)."""
    from gaia_asteroseismology.stars.band_ratios import draw_ratio
    rng = np.random.default_rng(seed)
    d = TemplatePrior().sample(n, rng)
    ratios = np.array([draw_ratio(4000.0, rng)[1:] for _ in range(n)])
    d["ratio_bp"], d["ratio_rp"] = ratios[:, 0], ratios[:, 1]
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
        if n not in ("shape", "ratio_bp", "ratio_rp"):
            assert -1 - 1e-9 <= phi[:, i].min() and phi[:, i].max() <= 1 + 1e-9, n
    assert 0.5 < phi[:, space.names.index("shape")].std() < 1.5
    for n in ("ratio_bp", "ratio_rp"):                       # the prior at 4000 K is N(0, 1) in φ
        r = phi[:, space.names.index(n)]
        assert abs(np.median(r)) < 0.1 and 0.9 < r.std() < 1.1


def test_the_ratios_are_standardized_by_each_stars_own_prior():
    """At any T_eff, ratios drawn from the star's prior are N(0, 1) in φ: the head's reference distribution (A27)."""
    from gaia_asteroseismology.amortized.parameters import ln_ratio_law
    from gaia_asteroseismology.stars.band_ratios import draw_ratio, ratio_law
    space = ParameterSpace.from_prior(ONE_MODE)
    rng = np.random.default_rng(2)
    teff = rng.uniform(3200.0, 5200.0, 4000)
    theta = prior_theta(4000)
    r = np.array([draw_ratio(t, rng)[1:] for t in teff])
    theta[:, PARAMS.index("ratio_bp")], theta[:, PARAMS.index("ratio_rp")] = r[:, 0], r[:, 1]
    phi = np.asarray(space.forward(theta, teff))[:, -2:]
    np.testing.assert_allclose(phi.mean(0), 0.0, atol=0.06) and np.testing.assert_allclose(phi.std(0), 1.0, atol=0.05)
    back = space.inverse(space.forward(theta, teff), teff)
    np.testing.assert_allclose(back["ratio_bp"], theta[:, PARAMS.index("ratio_bp")], rtol=1e-9)
    np.testing.assert_allclose(np.asarray(ln_ratio_law(jnp.asarray([4000.0]))), np.log(ratio_law(4000.0)[1:])[None],
                               rtol=1e-12)
    assert np.allclose(ln_ratio_law(jnp.asarray([np.nan])), ln_ratio_law(jnp.asarray([4000.0])))  # missing → 4000 K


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
