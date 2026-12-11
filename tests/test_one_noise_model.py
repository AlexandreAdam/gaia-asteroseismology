"""The one noise model in the stage's likelihood (PLAN T1.35 (2) (e)): v5's white part, correlated terms and field
offset in ``StarData``'s covariance, equal to the dense Gaussian with and without a signal; the refusals."""
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.stats import multivariate_normal  # noqa: E402

from gaia_asteroseismology.star_inference import instrument_kernel as ik  # noqa: E402
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel, v5_white  # noqa: E402
from gaia_asteroseismology.star_inference.signal_models import MODELS, kernel_values  # noqa: E402
from gaia_asteroseismology.star_inference.star_likelihood import StarData  # noqa: E402

THETA = {"s": 1.8, "j": 4e-4, "kappa_w": 5e-4, "ell_w": 25.0, "drift": 3e-10, "tau_o": 3e-4, "nu": 5.0,
         "white_big": 1e-3, "kappa_e1": 1.5e-3, "kappa_e2": 7e-4, "ell_e": 20.0, "kappa_r": 1.2e-3, "ell_r": 5.0,
         "model": "v5"}
MEAN = 0.05                     # the band offset's prior rms (``object_nuisance.band_offsets``)


def star(rng, n=60):
    v = np.sort(rng.uniform(1670, 3600, n // 2))
    t = np.sort(np.r_[v, v + 106.5 / 1440])
    fov = np.where(np.isin(t, v), 1, 2)
    sigma = 8e-4 * rng.uniform(0.8, 1.2, t.size)
    sigma[rng.choice(t.size, 6, replace=False)] *= 3.0                     # some large-error epochs
    return t, sigma, fov


def star_data(t, sigma, fov, y, terms=ik.TERMS, scale=False):
    X = np.column_stack([np.ones(t.size), (fov == 2).astype(float)])
    prior = np.array([MEAN ** 2, 2 * THETA["tau_o"] ** 2 if "fov" in terms else 4e-6])
    inst = InstrumentModel(noise_theta=THETA, noise_terms=terms, noise_scale=scale)
    return StarData(t, np.zeros(t.size, np.int64), y, sigma, X, prior, instrument=inst,
                    epochs=ik.epoch_inputs(t, sigma, fov))


def dense(t, sigma, fov, terms=ik.TERMS, signal=None, lam=1.0):
    """λ C_noise + XΛXᵀ (+ the signal's covariance)."""
    E = ik.epoch_inputs(t, sigma, fov)
    C, _, _ = ik.dense_parts(THETA, E, sigma, fov, terms)
    X = np.column_stack([np.ones(t.size), (fov == 2).astype(float)])
    prior = np.array([MEAN ** 2, 2 * THETA["tau_o"] ** 2 if "fov" in terms else 4e-6])
    C = lam * C + X @ np.diag(prior) @ X.T
    if signal is not None:
        C = C + np.asarray(kernel_values(signal, np.abs(t[:, None] - t[None, :]).ravel())).reshape(t.size, t.size)
    return C


@pytest.mark.parametrize("terms", [ik.TERMS, ("white", "fov", "weeks", "drift")])
def test_a_quiet_star_s_likelihood_is_v5_s_dense_gaussian(terms):
    rng = np.random.default_rng(4)
    t, sigma, fov = star(rng)
    C = dense(t, sigma, fov, terms)
    y = rng.multivariate_normal(np.zeros(t.size), C)
    got = star_data(t, sigma, fov, y, terms).constant_loglike()
    assert got == pytest.approx(multivariate_normal(np.zeros(t.size), C).logpdf(y), abs=1e-6)


def test_a_signal_beside_v5_is_the_dense_gaussian():
    """A mode's kernel and v5's correlated terms in one quasiseparable kernel: the sum's dense Gaussian."""
    rng = np.random.default_rng(5)
    t, sigma, fov = star(rng)
    model, theta, amp = MODELS["mode"], (0.3, 0.02), 2e-3
    C = dense(t, sigma, fov, signal=model.kernel(theta, amp))
    y = rng.multivariate_normal(np.zeros(t.size), C)
    got = float(star_data(t, sigma, fov, y).loglike(model, theta, amp))
    assert got == pytest.approx(multivariate_normal(np.zeros(t.size), C).logpdf(y), abs=1e-6)


def dense_mixture(y, t, sigma, fov, signal=None):
    """log (1/n) Σ_k N(y; 0, C(λ_k)) over the scale's nodes."""
    ll = [multivariate_normal(np.zeros(t.size), dense(t, sigma, fov, signal=signal, lam=lam)).logpdf(y)
          for lam in ik.scale_nodes(THETA["nu"])]
    return float(np.logaddexp.reduce(ll) - np.log(len(ll)))


def test_the_per_star_scale_is_mixed_over_its_prior():
    """With ``noise_scale`` on, λ scales the white and correlated parts and is averaged over its nodes, with and
    without a signal (the offset's prior is not scaled)."""
    rng = np.random.default_rng(8)
    t, sigma, fov = star(rng)
    y = rng.multivariate_normal(np.zeros(t.size), dense(t, sigma, fov, lam=1.7))
    got = star_data(t, sigma, fov, y, scale=True).constant_loglike()
    assert got == pytest.approx(dense_mixture(y, t, sigma, fov), abs=1e-6)
    model, theta, amp = MODELS["mode"], (0.3, 0.02), 2e-3
    got = float(star_data(t, sigma, fov, y, scale=True).loglike(model, theta, amp))
    assert got == pytest.approx(dense_mixture(y, t, sigma, fov, model.kernel(theta, amp)), abs=1e-6)
    assert InstrumentModel(noise_theta=THETA, noise_scale=False).scale_nodes() is None
    assert InstrumentModel(noise_theta=THETA).scale_nodes() == pytest.approx(ik.scale_nodes(THETA["nu"]))


def test_v5_s_correlated_terms_change_the_likelihood():
    """The same star with v5's white part alone reads differently: the correlated terms are really in."""
    rng = np.random.default_rng(6)
    t, sigma, fov = star(rng, 240)
    y = rng.multivariate_normal(np.zeros(t.size), dense(t, sigma, fov))
    full = star_data(t, sigma, fov, y).constant_loglike()
    white = star_data(t, sigma, fov, y, ("white", "fov")).constant_loglike()
    assert full - white > 5.0


def test_the_white_part_and_the_refusals():
    """``v5_white`` is ``instrument_kernel.noise_diagonal``; a star without epoch inputs, or with BP rows, is
    refused."""
    from gaia_asteroseismology.star_inference.evidence_pipeline import _v5_epochs
    rng = np.random.default_rng(7)
    t, sigma, fov = star(rng)
    E = ik.epoch_inputs(t, sigma, fov)
    assert v5_white(THETA, sigma, ik.TERMS) == pytest.approx(np.asarray(ik.noise_diagonal(THETA, E, sigma)))
    inst = InstrumentModel(noise_theta=THETA)
    assert InstrumentModel(noise_theta=THETA).noise_variance(sigma, 0) == pytest.approx(v5_white(THETA, sigma))
    with pytest.raises(ValueError, match="epoch inputs"):
        StarData(t, np.zeros(t.size, np.int64), np.zeros(t.size), sigma, instrument=inst)
    with pytest.raises(ValueError, match="G's"):
        _v5_epochs(t, np.r_[np.zeros(t.size - 1), 1], sigma, fov, inst)
    with pytest.raises(ValueError, match="field of view"):
        _v5_epochs(t, np.zeros(t.size), sigma, None, inst)
    assert _v5_epochs(t, np.zeros(t.size), sigma, fov, inst)[1] == pytest.approx(np.sqrt(2) * THETA["tau_o"])


def test_the_three_paths_agree():
    """``StarData`` (the per-star path), ``batched_evidence`` (the grid) and ``amortized.exact`` (NPE-IS) give one
    likelihood under v5, with the λ mixture and the outlier EM, for stars of different lengths in one padded batch."""
    from gaia_asteroseismology.amortized import exact
    from gaia_asteroseismology.amortized.stream import PARAMS
    from gaia_asteroseismology.star_inference import batched_evidence as bev
    from gaia_asteroseismology.star_inference.signal_models import NestedTemplate

    rng = np.random.default_rng(9)
    stars = []
    for n in (40, 70):
        t, sigma, fov = star(rng, n)
        y = rng.multivariate_normal(np.zeros(t.size), dense(t, sigma, fov, lam=1.3))
        y[3] += 0.02                                                       # one outlier epoch
        s = star_data(t, sigma, fov, y, scale=True)
        inst = InstrumentModel(noise_theta=THETA, outlier_rate=0.02)
        stars.append(StarData(s.t, s.band, s.y, s.sigma, s.X, s.prior_var, instrument=inst, epochs=s.epochs))
    const = bev.constant_grids(stars)
    for s, g in zip(stars, const, strict=True):
        assert float(g.log_likelihood[0]) == pytest.approx(s.constant_loglike(), abs=1e-6)
    th = {"frequency": 0.3, "linewidth": 0.03, "shape": 0.0, "dnu_factor": 1.0, "amplitude": 2e-3}
    theta = np.array([[[th.get(p, 1.0) for p in PARAMS]] for _ in stars])
    ll = exact.log_likelihood(stars, theta, chunk=1)
    for k, s in enumerate(stars):
        ref = float(s.loglike(NestedTemplate(), (0.3, 0.03, 0.0, 1.0), 2e-3))
        assert ll[k, 0] == pytest.approx(ref, abs=1e-6)
    with pytest.raises(ValueError, match="share"):
        bev.shared_noise([stars[0], StarData(stars[1].t, stars[1].band, stars[1].y, stars[1].sigma,
                                             instrument=InstrumentModel(noise_theta=dict(THETA, s=2.0)),
                                             epochs=stars[1].epochs)])
