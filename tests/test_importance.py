"""Importance weights (M10.4): efficiency, Pareto smoothing, and k̂ against the known tail of a Gaussian ratio."""
import numpy as np
import pytest
from scipy.stats import norm

from gaia_asteroseismology.amortized.importance import efficiency, generalized_pareto_fit, psis


def test_equal_weights_are_fully_efficient():
    assert efficiency(np.zeros(100)) == pytest.approx(1.0)
    assert efficiency(np.full(100, 7.3)) == pytest.approx(1.0)


def test_log_normal_weights_have_efficiency_exp_minus_s_squared():
    rng = np.random.default_rng(0)
    for s in (0.3, 0.6):
        assert efficiency(s * rng.standard_normal(200_000)) == pytest.approx(np.exp(-s**2), rel=0.03)


def _gaussian_ratio(sigma_q, n=20_000, seed=1):
    x = sigma_q * np.random.default_rng(seed).standard_normal(n)
    return norm.logpdf(x) - norm.logpdf(x, scale=sigma_q)


@pytest.mark.parametrize("sigma_q", [0.8, 0.6])
def test_k_hat_measures_how_much_too_narrow_the_proposal_is(sigma_q):
    """q = N(0, σ_q²) narrower than p = N(0, 1): Pareto tail with k = 1 − σ_q² (lab notebook A22)."""
    _, k_hat = psis(_gaussian_ratio(sigma_q))
    assert k_hat == pytest.approx(1 - sigma_q**2, abs=0.1)


def test_a_broader_proposal_has_bounded_weights():
    _, k_hat = psis(_gaussian_ratio(1.5))
    assert k_hat < 0.2


def test_smoothed_weights_are_normalized_and_never_above_the_largest():
    lw = _gaussian_ratio(0.7, n=2000)
    smoothed, _ = psis(lw)
    assert np.exp(smoothed).sum() == pytest.approx(1.0)
    raw = lw - lw.max() - np.log(np.exp(lw - lw.max()).sum())
    assert smoothed.max() <= raw.max() + 1e-9


def test_the_pareto_fit_recovers_a_known_shape():
    from scipy.stats import genpareto
    x = np.sort(genpareto.rvs(0.4, scale=2.0, size=5000, random_state=3))
    k, sigma = generalized_pareto_fit(x)
    assert k == pytest.approx(0.4, abs=0.07) and sigma == pytest.approx(2.0, rel=0.1)
