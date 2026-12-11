"""The v5 noise model as one star's covariance (``star_inference.instrument_kernel``)."""
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.stats import multivariate_normal  # noqa: E402

from gaia_asteroseismology.star_inference import instrument_kernel as ik  # noqa: E402
from gaia_asteroseismology.star_inference import noise_parts as npt  # noqa: E402

THETA = {"s": 1.8, "j": 4e-4, "kappa_w": 5e-4, "ell_w": 25.0, "drift": 3e-10, "tau_o": 3e-4, "nu": 5.0,
         "white_big": 1e-3, "kappa_e1": 1.5e-3, "kappa_e2": 7e-4, "ell_e": 20.0, "kappa_r": 1.2e-3, "ell_r": 5.0,
         "model": "v5"}


def star(rng, n=60):
    v = np.sort(rng.uniform(1670, 3600, n // 2))
    t = np.sort(np.r_[v, v + 106.5 / 1440])
    fov = np.where(np.isin(t, v), 1, 2)
    sigma = 8e-4 * rng.uniform(0.8, 1.2, t.size)
    sigma[rng.choice(t.size, 6, replace=False)] *= 3.0                     # some large-error epochs
    return t, sigma, fov


def test_differences_give_back_the_pair_variance():
    """Var(y_j − y_i) from the star's covariance is ``noise_parts.pair_variance``'s v5 variance."""
    rng = np.random.default_rng(1)
    t, sigma, fov = star(rng)
    X = ik.epoch_inputs(t, sigma, fov)
    C = ik.dense_noise(THETA, X, sigma, fov)
    a, b = np.triu_indices(t.size, 1)
    var = C[a, a] + C[b, b] - 2 * C[a, b]
    P = {"v0": sigma[a] ** 2 + sigma[b] ** 2, "lag": t[b] - t[a], "p": (fov[a] != fov[b]).astype(float),
         "bi": X.big_1[a] + X.big_2[a], "bj": X.big_1[b] + X.big_2[b],
         "pi": npt.period_of(t)[a].astype(float), "pj": npt.period_of(t)[b].astype(float)}
    assert X.early_1.sum() > 0 and (X.big_1 + X.big_2).sum() > 0
    assert var == pytest.approx(npt.pair_variance(THETA, P), rel=2e-3)


@pytest.mark.parametrize("terms", [ik.TERMS, ("white", "fov"), ("white", "weeks", "early"), ("fov",)])
def test_the_fast_likelihood_is_the_dense_gaussian(terms):
    rng = np.random.default_rng(2)
    t, sigma, fov = star(rng, 40)
    X = ik.epoch_inputs(t, sigma, fov)
    C = ik.dense_noise(THETA, X, sigma, fov, terms)
    y = rng.multivariate_normal(np.zeros(t.size), C)
    assert float(ik.loglike(THETA, X, y, sigma, fov, terms)) == pytest.approx(
        multivariate_normal(np.zeros(t.size), C).logpdf(y), abs=1e-6)


def test_the_scale_mixture():
    """λ's nodes have mean 1 (the pair fit's V is a variance); a star drawn with λ = 3 prefers the mixture to
    λ = 1."""
    lam = ik.scale_nodes(5.0)
    assert lam.size == ik.N_SCALE and np.all(np.diff(lam) > 0)
    for nu in (4.2, 6.0, 20.0):                       # the nodes keep the prior's mean, 1
        assert ik.scale_nodes(nu).mean() == pytest.approx(1.0, rel=1e-9)
    assert np.mean(lam) == pytest.approx(1.0, rel=0.2)
    rng = np.random.default_rng(3)
    t, sigma, fov = star(rng, 80)
    X = ik.epoch_inputs(t, sigma, fov)
    C = ik.dense_noise(THETA, X, sigma, fov)
    y = rng.multivariate_normal(np.zeros(t.size), 3.0 * C)
    one = ik.scale_mixture_loglike(THETA, X, y, sigma, fov, None)
    mix = ik.scale_mixture_loglike(THETA, X, y, sigma, fov, 5.0)
    assert mix > one


def test_a_signal_kernel_adds():
    from tinygp.kernels import quasisep as qs
    rng = np.random.default_rng(4)
    t, sigma, fov = star(rng, 30)
    X = ik.epoch_inputs(t, sigma, fov)
    sig = ik.OnTime(qs.Exp(scale=10.0, sigma=2e-3))
    C = ik.dense_noise(THETA, X, sigma, fov) + 4e-6 * np.exp(-np.abs(t[:, None] - t[None, :]) / 10.0)
    y = rng.multivariate_normal(np.zeros(t.size), C)
    assert float(ik.loglike(THETA, X, y, sigma, fov, signal_kernel=sig)) == pytest.approx(
        multivariate_normal(np.zeros(t.size), C).logpdf(y), abs=1e-6)


def test_calibration_tells_a_per_star_scale_from_none():
    """Stars drawn with λ from its prior: the mixture beats λ = 1, ``q``'s spread follows the mixture's prediction, and
    var z by lag is 1 at each star's λ̂ (at λ = 1, more pairs beyond 3)."""
    from scipy.stats import invgamma
    rng = np.random.default_rng(5)
    stars = []
    for _ in range(120):
        t, sigma, fov = star(rng, 70)
        X = ik.epoch_inputs(t, sigma, fov)
        C, cols, prior = ik.dense_parts(THETA, X, sigma, fov)
        lam = 0.6 * invgamma.rvs(a=2.5, scale=2.5, random_state=rng)     # c Inv-Gamma, mean 1
        y = rng.multivariate_normal(np.zeros(t.size), lam * C + cols @ np.diag(prior) @ cols.T)
        stars.append(ik.star_calibration(THETA, t, y, sigma, fov, 5.0, rng))
    s = ik.calibration_summary(stars, 5.0, rng)
    assert s["ll_mixture"] > s["ll_one"] + 50
    assert s["q"][4] == pytest.approx(s["q_if_mixture"][4], rel=0.35) and s["q"][4] > 1.5 * s["q_if_one"][4]
    v = [x for x in s["by_lag"]["lam_hat"]["var_z"] if x is not None]
    assert abs(np.median(v) - 1) < 0.12
    a1 = [x for x in s["by_lag"]["one"]["above3"] if x is not None]
    ah = [x for x in s["by_lag"]["lam_hat"]["above3"] if x is not None]
    assert np.median(a1) > 1.5 * np.median(ah)
