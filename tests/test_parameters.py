"""The parameter space of the per-star posterior (M10.4): θ ↔ φ, its Jacobian, the choices refused."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized.parameters import ONE_MODE, TEMPLATE, ParameterSpace
from gaia_asteroseismology.amortized.score import HeadConfig
from gaia_asteroseismology.amortized.stream import PARAMS
from gaia_asteroseismology.simulation.template_prior import TemplatePrior


def prior_theta(n, seed=0, edges="soft"):
    """θ from the template prior, with band ratios about the law at 4000 K (15 % scatter)."""
    from gaia_asteroseismology.stars.band_ratios import draw_ratio
    rng = np.random.default_rng(seed)
    d = TemplatePrior(edges=edges).sample(n, rng)
    ratios = np.array([draw_ratio(4000.0, rng)[1:] for _ in range(n)])
    d["ratio_bp"], d["ratio_rp"] = ratios[:, 0], ratios[:, 1]
    return np.stack([d[k] for k in TEMPLATE], axis=1)          # the template's seven columns, no LSP


@pytest.mark.parametrize("names", [ONE_MODE, TEMPLATE])
def test_the_parameter_space_round_trips(names):
    space = ParameterSpace.from_prior(names)
    theta = prior_theta(500)
    back = space.inverse(space.forward(theta))
    for i, n in enumerate(PARAMS):
        if n in names:
            np.testing.assert_allclose(back[n], theta[:, i], rtol=1e-9)


def test_log_uniform_parameters_map_onto_minus_one_to_one():
    """With the box prior (``edges="box"``), the log-uniform parameters fill [−1, 1] in the head's coordinates."""
    space = ParameterSpace.from_prior(TEMPLATE, TemplatePrior(edges="box"))
    phi = np.asarray(space.forward(prior_theta(5000, edges="box")))
    for i, n in enumerate(space.names):
        if n not in ("shape", "ratio_bp", "ratio_rp", "linewidth", "dnu_factor"):
            assert -1 - 1e-9 <= phi[:, i].min() and phi[:, i].max() <= 1 + 1e-9, n
    q = phi[:, space.names.index("linewidth")]               # Q's upper wall at 1; below −1 only Q < 1 (~7 %)
    assert q.max() <= 1 + 1e-9 and 0.05 < np.mean(q < -1) < 0.09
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


def test_no_coordinate_reaches_past_the_quality_factors_physical_limit():
    """Q = ½ is at φ = −∞ (A28): every φ, however far into a smooth prior's shoulder, maps to Q ≥ ½, and Q ≫ ½ keeps
    the log-uniform coordinate's scale."""
    from gaia_asteroseismology.amortized.parameters import Q_LIMIT
    space = ParameterSpace.from_prior(ONE_MODE)
    i = space.names.index("linewidth")
    phi = np.zeros((7, space.dim))
    phi[:, i] = [-30.0, -5.0, -2.0, -1.0, 0.0, 1.0, 3.0]
    out = space.inverse(jnp.asarray(phi))
    q = np.asarray(out["frequency"] / out["linewidth"])
    assert np.all(q >= Q_LIMIT) and np.all(np.diff(q) >= 0) and np.all(np.diff(q[2:]) > 0)   # ½ itself: rounding
    np.testing.assert_allclose(q[3], 1.0, rtol=1e-9)                        # the core's lower end
    np.testing.assert_allclose(q[5], TemplatePrior().q_range[1], rtol=1e-9)  # the upper wall unchanged


def test_the_orders_between_modes_follow_a_broad_super_gaussian():
    """n = ν_c/Δν (A30): its coordinate is drawn from e^{−|φ|⁴} (variance Γ(¾)/Γ(¼)), every draw has n > 1, and the
    prior follows no scaling relation (n is independent of ν_c)."""
    from math import gamma

    from gaia_asteroseismology.stars.solar_like import large_separation
    space = ParameterSpace.from_prior(TEMPLATE)
    theta = prior_theta(20000, seed=4)
    phi = np.asarray(space.forward(theta))[:, space.names.index("dnu_factor")]
    assert abs(phi.std() - np.sqrt(gamma(0.75) / gamma(0.25))) < 0.02 and abs(phi.mean()) < 0.02
    nu, c = theta[:, PARAMS.index("frequency")], theta[:, PARAMS.index("dnu_factor")]
    orders = nu / (c * large_separation(nu))
    assert orders.min() > 1.0
    assert abs(np.corrcoef(np.log(nu), np.log(orders - 1))[0, 1]) < 0.03


def test_the_exact_prior_of_the_dnu_factor_is_normalized():
    """At fixed ν_c, the training prior's density in c (``exact.log_prior``) integrates to one."""
    from gaia_asteroseismology.amortized.exact import log_prior
    from gaia_asteroseismology.stars.solar_like import large_separation
    for nu in (1 / 900.0, 1 / 30.0, 1 / 3.0):
        c_max = nu / large_separation(nu)
        c = np.geomspace(c_max * 1e-4, c_max * (1 - 1e-12), 400_001)
        theta = np.zeros((c.size, len(PARAMS)))
        theta[:, PARAMS.index("frequency")], theta[:, PARAMS.index("dnu_factor")] = nu, c
        density = np.exp(np.asarray(log_prior(theta, np.full(c.size, 4000.0), ("dnu_factor",))))
        np.testing.assert_allclose(np.trapezoid(density, c), 1.0, atol=2e-3)


def test_the_soft_prior_is_a_super_gaussian_in_the_heads_coordinates():
    """With soft edges (A28, A30) every bounded coordinate is drawn from e^{−|φ|⁴}, the amplitude truncated at its cap;
    Q > ½ and n > 1 always."""
    from math import gamma
    prior = TemplatePrior()
    space = ParameterSpace.from_prior(TEMPLATE, prior)
    theta = prior_theta(20000, seed=5)
    phi = np.asarray(space.forward(theta))
    sd = np.sqrt(gamma(0.75) / gamma(0.25))
    for n in ("frequency", "linewidth", "dnu_factor"):
        x = phi[:, space.names.index(n)]
        assert abs(x.std() - sd) < 0.02 and abs(x.mean()) < 0.02, n
    a = theta[:, PARAMS.index("amplitude")]
    assert a.max() <= prior.amplitude_cap and np.all(phi[:, space.names.index("amplitude")] <= prior.amplitude_upper())
    q = theta[:, PARAMS.index("frequency")] / theta[:, PARAMS.index("linewidth")]
    assert q.min() > 0.5 and np.mean(phi[:, space.names.index("amplitude")] > 1) > 0.01   # the shoulder past 0.3


@pytest.mark.parametrize("name", ["amplitude", "frequency", "linewidth"])
def test_the_exact_soft_prior_is_normalized(name):
    """The exact likelihood's prior density integrates to one along each soft coordinate (A, ν_c, and Γ at fixed ν_c)."""
    from gaia_asteroseismology.amortized.exact import log_prior
    nu = 1 / 30.0
    grids = {"amplitude": np.geomspace(1e-9, 0.5 * (1 - 1e-12), 400_001),
             "frequency": np.geomspace(1e-5, 30.0, 400_001),
             "linewidth": nu / (0.5 + np.geomspace(1e-9, 1e8, 400_001))}
    x = np.sort(grids[name])
    theta = np.zeros((x.size, len(PARAMS)))
    theta[:, PARAMS.index("frequency")] = nu
    theta[:, PARAMS.index(name)] = x
    names = ("frequency", "linewidth") if name == "linewidth" else (name,)
    lp = np.asarray(log_prior(theta, np.full(x.size, 4000.0), names))
    if name == "linewidth":                       # remove ν_c's own density, fixed here
        lp = lp - np.asarray(log_prior(theta, np.full(x.size, 4000.0), ("frequency",)))
    np.testing.assert_allclose(np.trapezoid(np.exp(lp), x), 1.0, atol=3e-3)
