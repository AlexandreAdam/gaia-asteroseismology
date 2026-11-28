"""``validation.misspecification``: the KL is zero for the right model and positive otherwise; the pseudo-truth of a
correctly specified fit is the truth; the KL's Hessian there is the Fisher matrix; fitting a missing jitter lowers the
KL (these four slow: JAX compiles each); a light curve's maximum-likelihood fit recovers the truth, its mean profiled,
and an epoch with a huge error counts as dropped, and the numpy fit matches the JAX one (slow); and, fast, a sum of SHO terms reproduces the template's own covariance and
every parameter can be freed."""
import numpy as np
import pytest

from gaia_asteroseismology.validation import misspecification as ms

RNG = np.random.default_rng(4)
T = np.sort(RNG.uniform(0, 2000, 60))
SIG = np.full(T.size, 0.004)
THETA = (0.05, 0.004, 0.6, 1.0, 0.01)          # ν_c [d⁻¹], Γ, s, c, A
X = ms.x_of(THETA)
HOLD = dict(zip(ms.PARAMETERS, X, strict=True))
HOLD_LSP = {**HOLD, "log_lsp_amplitude": np.log10(0.01), "log_lsp_frequency": np.log10(1 / 800), "log_lsp_quality": 1.0}


def k_true(jitter=0.0, x=X):
    return ms.template_covariance(T, x) + ms.noise_covariance(SIG, 1.0, jitter)


@pytest.mark.slow
def test_kl_is_zero_for_the_truth_and_positive_otherwise():
    assert abs(float(ms.kl(k_true(), k_true()))) < 1e-9
    assert float(ms.kl(k_true(), k_true(0.003))) > 0


@pytest.mark.slow
def test_a_correct_model_s_pseudo_truth_is_the_truth():
    fit = ms.TemplateFit(T, SIG, free=("log_nu_c", "log_amplitude"))
    p, value = fit.pseudo_true(k_true(), HOLD, p0=[X[0] + 0.002, X[4] - 0.05])
    assert np.allclose(p, [X[0], X[4]], atol=2e-5) and value < 1e-8


@pytest.mark.slow
def test_the_kl_hessian_at_the_truth_is_the_fisher_matrix():
    import jax
    import jax.numpy as jnp
    fit = ms.TemplateFit(T, SIG, free=("log_nu_c", "log_amplitude"))
    p = jnp.array([X[0], X[4]])
    H = np.asarray(jax.hessian(lambda q: ms.kl(fit.covariance(q, HOLD), k_true()))(p))
    assert np.allclose(H, fit.fisher(p, HOLD), rtol=1e-6)


@pytest.mark.slow
def test_a_missing_jitter_is_absorbed_when_fitted():
    truth = k_true(0.003)
    held = ms.TemplateFit(T, SIG, free=("log_nu_c", "log_amplitude"))
    fitted = ms.TemplateFit(T, SIG, free=("log_nu_c", "log_amplitude", "jitter"))
    _, kl_held = held.pseudo_true(truth, HOLD)
    p, kl_fit = fitted.pseudo_true(truth, HOLD, p0=[X[0], X[4], 0.001], bounds=[(None, None), (None, None), (0, 0.1)])
    assert kl_fit < 1e-6 < kl_held and abs(p[2] - 0.003) < 1e-4


def test_sho_terms_reproduce_the_template():
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    nu_c, gamma, s, c, a = THETA
    terms = list(zip(*nested_template_modes(nu_c, gamma, a, s, c), strict=True))
    assert np.allclose(ms.sho_covariance(T, terms), ms.template_covariance(T, X), atol=1e-12)


@pytest.mark.parametrize("name", ms.PARAMETERS + ms.NOISE + ms.LSP)
def test_every_parameter_can_be_freed(name):
    fit = ms.TemplateFit(T, SIG, free=(name,), lsp=name in ms.LSP)
    assert fit.covariance(fit.start(HOLD_LSP), HOLD_LSP).shape == (T.size, T.size)


@pytest.mark.slow
def test_a_modelled_lsp_is_recovered_and_one_compilation_serves_two_truths():
    fit = ms.TemplateFit(T, SIG, free=("log_nu_c", "log_amplitude", "log_lsp_amplitude"), lsp=True)
    for amp in (0.01, 0.02):
        truth = k_true() + ms.sho_covariance(T, [(amp, 1 / 800, 10.0)])
        hold = {**HOLD_LSP, "log_lsp_amplitude": np.log10(amp) - 0.1}
        p, value = fit.pseudo_true(truth, hold)
        assert abs(p[2] - np.log10(amp)) < 1e-3 and value < 1e-7


T_DENSE = np.sort(np.random.default_rng(5).uniform(0, 2000, 300))   # dense enough that the truth is the global optimum
SIG_DENSE = np.full(T_DENSE.size, 0.004)                              # (on 60 epochs a draw's alias can beat it)


def _draw(seed=7):
    K = np.asarray(ms.template_covariance(T_DENSE, X) + ms.noise_covariance(SIG_DENSE))
    return np.linalg.cholesky(K) @ np.random.default_rng(seed).standard_normal(T_DENSE.size)


@pytest.mark.slow
def test_a_light_curve_fit_recovers_the_truth_and_ignores_the_mean():
    """A draw of the template fitted by maximum likelihood (study 77's fit): ν_c within 4σ of the truth, the best of
    two starts kept, and a constant added to the data changing neither the fit nor −log L (the mean is profiled)."""
    fit = ms.TemplateFit(T_DENSE, SIG_DENSE, free=("log_nu_c", "log_amplitude"))
    y = _draw()
    starts = [[X[0] - 0.3, X[4]], [X[0] + 0.05, X[4] - 0.1]]
    bounds = [(X[0] - 1, X[0] + 1), (-5, 0)]
    a = fit.fit_light_curve(y, HOLD, starts, bounds)
    b = fit.fit_light_curve(y + 0.37, HOLD, starts, bounds)
    assert a["starts_ok"] == 2 and abs(a["p"][0] - X[0]) < 4 * np.sqrt(a["cov"][0, 0])
    assert np.allclose(a["p"], b["p"], atol=1e-5) and abs(a["nll"] - b["nll"]) < 1e-6
    assert abs(b["mean"] - a["mean"] - 0.37) < 1e-8


@pytest.mark.slow
def test_an_epoch_with_a_huge_error_is_as_if_dropped():
    """The epoch errors given per call (one compilation for every noise level and mask): an epoch with error 10⁶
    leaves the fit where dropping it does."""
    y = _draw()
    keep = np.arange(T_DENSE.size) != 5
    starts, bounds = [[X[0], X[4]]], [(X[0] - 1, X[0] + 1), (-5, 0)]
    masked = ms.TemplateFit(T_DENSE, SIG_DENSE, free=("log_nu_c", "log_amplitude"))
    sig = SIG_DENSE.copy()
    sig[5] = 1e6
    a = masked.fit_light_curve(y, HOLD, starts, bounds, sigma=sig)
    b = ms.TemplateFit(T_DENSE[keep], SIG_DENSE[keep], free=("log_nu_c", "log_amplitude")).fit_light_curve(
        y[keep], HOLD, starts, bounds)
    assert np.allclose(a["p"], b["p"], atol=1e-5)


@pytest.mark.slow
def test_the_numpy_fit_matches_the_jax_fit():
    """``LightCurveFit`` (numpy, nothing compiled; studies 77 and 78 on the cluster) lands where ``TemplateFit`` does from
    the same start, with the same −log L and errors, and walls off the model's outside instead of failing."""
    y = _draw()
    free = ("log_nu_c", "log_linewidth", "log_amplitude", "jitter")
    starts = [[X[0] + 0.05, X[1], X[4] - 0.1, 1e-4]]
    bounds = [(X[0] - 1, X[0] + 1), (X[1] - 3, X[1] + 1), (-5, 0), (0, 0.05)]
    a = ms.TemplateFit(T_DENSE, SIG_DENSE, free=free).fit_light_curve(y, HOLD, starts, bounds)
    b = ms.LightCurveFit(T_DENSE, free=free).fit_light_curve(y, HOLD, starts, bounds, sigma=SIG_DENSE)
    assert np.allclose(a["p"][:3], b["p"][:3], atol=2e-3) and abs(a["nll"] - b["nll"]) < 1e-3
    assert np.sqrt(b["cov"][0, 0]) == pytest.approx(np.sqrt(a["cov"][0, 0]), rel=0.05)
    fit = ms.LightCurveFit(T_DENSE, free=("log_nu_c",))
    h = fit.vector({**HOLD, "log_dnu_factor": 0.9})                     # a side mode below zero frequency
    assert fit.neg_log_likelihood(np.array([np.log10(0.002)]), h, y, SIG_DENSE) == 1e10
