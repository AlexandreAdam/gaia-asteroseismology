"""Tests for population_inference/: the gradient is exact, EM increases the posterior, compression
keeps the weight, and the hyperparameter transforms invert."""
import numpy as np
import pytest

from gaia_asteroseismology.population_inference.expectation_maximization import (
    e_step,
    log_marginal_likelihood,
    run_em,
)
from gaia_asteroseismology.population_inference.gradient_optimization import value_and_grad
from gaia_asteroseismology.population_inference.hierarchical_model import (
    DEGENERATE_DIRECTION,
    Hyperparameters,
    from_theta,
    to_theta,
)
from gaia_asteroseismology.population_inference.likelihood_compression import compress, pad
from gaia_asteroseismology.population_inference.scaling_relations import B0, A

TRUTH = Hyperparameters(0.1, 0.12, np.array([0.03, -0.01]), np.array([0.02, 0.01]), 0.05)


def synthetic_data(n=150, k=3, seed=0):
    """Stars drawn from the model, each with a k-component likelihood around its true y."""
    rng = np.random.default_rng(seed)
    m = rng.normal(TRUTH.mu_M, TRUTH.sig_M, n)
    l = rng.normal(1.8, 0.3, n)
    tau = rng.normal(-0.15, 0.02, n)
    y = np.stack([m, l, tau], 1) @ A.T + B0 + TRUTH.f + rng.normal(0, TRUTH.s, (n, 2))
    comps = []
    for i in range(n):
        offsets = np.r_[0.0, rng.normal(0, 0.05, k - 1)]
        comps.append(dict(lw=np.log(np.r_[0.7, np.full(k - 1, 0.3 / (k - 1))]),
                          mu=y[i] + np.stack([offsets, 0.77 * offsets], 1),
                          S=np.tile([1e-4, 0.0, 1e-4], (k, 1))))
    lw, mu, S = pad(comps)
    anchors = rng.random(n) < 0.1
    return dict(lw=lw, mu=mu, S=S, L_obs=l + rng.normal(0, 0.08, n), T_obs=tau + rng.normal(0, 0.0085, n),
                M_obs=np.where(anchors, m + rng.normal(0, 0.04, n), np.nan))


DATA = synthetic_data()


def test_theta_round_trip():
    back = from_theta(to_theta(TRUTH))
    assert np.allclose(back.vec(), TRUTH.vec())


def test_gradient_matches_finite_differences():
    th = to_theta(TRUTH) + 0.05
    _, grad = value_and_grad(th, DATA)
    h = 1e-5
    numeric = np.array([(value_and_grad(th + h * e, DATA)[0] - value_and_grad(th - h * e, DATA)[0]) / (2 * h)
                        for e in np.eye(7)])
    assert np.allclose(grad, numeric, rtol=1e-4, atol=1e-3)


def test_em_never_decreases_the_posterior():
    start = Hyperparameters(0.0, 0.3, np.zeros(2), np.array([0.1, 0.1]), 0.2)
    hist = run_em(start, DATA, n_iter=15, tol=0.0)
    values = np.array([h["logL"] for h in hist[:-1]])
    assert np.all(np.diff(values) > -1e-8)


def test_marginal_likelihood_is_the_sum_of_per_star_terms():
    logZ, stats = e_step(TRUTH, DATA["lw"], DATA["mu"], DATA["S"], DATA["L_obs"], DATA["T_obs"], DATA["M_obs"])
    assert stats.shape == (logZ.size, 7)
    assert log_marginal_likelihood(TRUTH, DATA) == pytest.approx(logZ.sum())


def test_likelihood_is_flat_along_the_degeneracy_without_anchors():
    no_anchors = dict(DATA, M_obs=np.full(DATA["M_obs"].size, np.nan))
    shifted = Hyperparameters.from_vec(TRUTH.vec() + 0.05 * DEGENERATE_DIRECTION)
    assert log_marginal_likelihood(shifted, no_anchors) == pytest.approx(
        log_marginal_likelihood(TRUTH, no_anchors), abs=1e-8)


def test_compression_keeps_the_strongest_basins():
    nu = np.linspace(0, 1, 200)
    profile = np.logaddexp(-0.5 * ((nu - 0.3) / 0.02) ** 2, np.log(0.3) - 0.5 * ((nu - 0.7) / 0.02) ** 2)
    comp = dict(lw=profile, mu=np.stack([nu, 0.77 * nu], 1), S=np.tile([1e-6, 0.0, 1e-6], (nu.size, 1)),
                inu=np.arange(nu.size))
    c = compress(comp, 2)
    assert c["lw"].size == 2
    assert np.exp(np.logaddexp.reduce(c["lw"]) - np.logaddexp.reduce(profile)) == pytest.approx(1.0)
    assert np.allclose(np.sort(c["mu"][:, 0]), [0.3, 0.7], atol=0.01)
