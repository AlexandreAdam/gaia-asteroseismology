"""The solvers (amortized.solvers): each method's order, the density, and EDM's grid.

A fresh head is the SDE's reference Gaussian N(0, s_t² I) at every t, so its probability-flow ODE is linear and
isotropic, x_t ∝ s_t, and its density at ε is N(0, s_ε² I): exact answers for every solver.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from gaia_asteroseismology.amortized.score import HeadConfig, build_head  # noqa: E402
from gaia_asteroseismology.amortized.sde import VE, Cosine  # noqa: E402
from gaia_asteroseismology.amortized.solvers import (  # noqa: E402
    integrate_ode,
    log_prob,
    sample,
    time_grid,
)

PARAMS = ("amplitude", "frequency", "linewidth")


def fresh(sde):
    return build_head(HeadConfig(parameters=PARAMS, sde=sde, width=8, blocks=1), 4, jax.random.PRNGKey(0))


Z = jnp.zeros(4)


@pytest.mark.slow
@pytest.mark.parametrize(("method", "order"), [("euler", 1), ("heun", 2), ("rk4", 4)])
def test_each_method_has_its_order(method, order):
    head = fresh(Cosine(epsilon=1e-3))
    sde = head.sde
    x0 = jax.random.normal(jax.random.PRNGKey(1), (16, 3)) * sde.scale(sde.T)
    exact = x0 * sde.scale(sde.epsilon) / sde.scale(sde.T)
    err = [float(jnp.max(jnp.abs(integrate_ode(head, Z, x0, n, method=method) - exact) / sde.scale(sde.epsilon)))
           for n in (6, 12)]
    assert err[0] / err[1] > 0.7 * 2**order


@pytest.mark.slow
@pytest.mark.parametrize(("method", "order", "tol"), [("euler", 1, 2.0), ("heun", 2, 0.06), ("rk4", 4, 1e-3)])
@pytest.mark.parametrize("grid", ["log_snr", "edm"])
def test_the_density_of_the_reference_gaussian(method, order, tol, grid):
    head = fresh(VE(sigma_min=1e-3))
    sde = head.sde
    s = float(sde.scale(sde.epsilon))
    phi = jax.random.normal(jax.random.PRNGKey(2), (8, 3)) * s
    exact = -0.5 * jnp.sum(phi**2, -1) / s**2 - 3 * jnp.log(s) - 1.5 * jnp.log(2 * jnp.pi)
    err = [float(jnp.max(jnp.abs(log_prob(head, phi, Z, steps=n, grid=grid, method=method) - exact)))
           for n in (16, 64)]
    assert err[1] < tol and err[0] / err[1] > 0.5 * 4**min(order, 3)    # RK4 meets float32 rounding first


def test_edm_grid():
    sde = Cosine(epsilon=2.5e-9)
    ts = time_grid(sde, 32, "edm")
    assert float(ts[0]) == pytest.approx(sde.T) and float(ts[-1]) == pytest.approx(sde.epsilon)
    dlam = np.diff(np.asarray(jax.vmap(sde.log_snr)(ts), float))
    assert np.all(dlam > 0) and np.all(np.diff(dlam) > -1e-4)          # λ steps grow towards the data
    with pytest.raises(ValueError):
        time_grid(sde, 8, "karras")


@pytest.mark.slow
def test_sample_by_name():
    head = fresh(Cosine(epsilon=1e-3))
    for method in ("euler", "heun", "rk4", "euler_maruyama"):
        x = sample(head, Z, jax.random.PRNGKey(3), 5, method, steps=8)
        assert x.shape == (5, 3) and np.isfinite(np.asarray(x)).all()
    with pytest.raises(ValueError):
        sample(head, Z, jax.random.PRNGKey(3), 5, "midpoint", steps=8)
    with pytest.raises(ValueError):
        integrate_ode(head, Z, jnp.zeros((2, 3)), grid="stiffness", method="rk4")
