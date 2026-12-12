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



@pytest.mark.parametrize("scale", [False, True])
def test_the_adaptive_grid_s_cells_carry_v5(scale):
    """``grid_evaluator.CellEvaluator`` (the adaptive grid, the ν_max profile): a cell's likelihood under v5 is the
    per-star path's, with v5's correlated terms (and the λ mixture), as its L₀ is. Before 2026-12-12 the cells dropped
    them (``_loglike`` without ``shared``) while L₀ kept them. The amplitude box is made tiny, so that the cell's
    Laplace integral over ln A is the likelihood at A."""
    from gaia_asteroseismology.star_inference import batched_evidence as bev
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    from gaia_asteroseismology.star_inference.signal_models import NestedTemplate

    rng = np.random.default_rng(12)
    t, sigma, fov = star(rng, 70)
    amp = 2e-3
    y = rng.multivariate_normal(np.zeros(t.size), dense(t, sigma, fov, signal=MODELS["mode"].kernel((0.3, 0.03), amp)))
    s = star_data(t, sigma, fov, y, scale=scale)
    ev = CellEvaluator(s, GridPriors(amplitude_range=(amp, amp * (1 + 1e-7))), chunk=4)
    got = float(ev.likelihoods(np.array([[0.3, 0.03, 0.0, 1.0]]))[0][0])
    ref = float(s.loglike(NestedTemplate(), (0.3, 0.03, 0.0, 1.0), amp))
    assert got == pytest.approx(ref, abs=1e-2)                  # the Laplace step at the box edge: ~2e-3
    assert float(bev.constant_grids([s])[0].log_likelihood[0]) == pytest.approx(s.constant_loglike(), abs=1e-6)
    no_v5 = StarData(s.t, s.band, s.y, s.sigma, s.X, s.prior_var)
    assert abs(float(CellEvaluator(no_v5, ev.priors, chunk=4).likelihoods(np.array([[0.3, 0.03, 0.0, 1.0]]))[0][0])
               - ref) > 1.0                                    # the terms matter here: the test can tell

def test_saturation_rows_drop_r_above_3_and_shape_the_rest():
    """The per-star fit v3's cut and shape (``object_nuisance.saturation_rows``): r against the star's median."""
    from gaia_asteroseismology.star_inference.noise_star_fit import SATURATION_R0
    from gaia_asteroseismology.star_inference.object_nuisance import (
        saturation_offsets,
        saturation_rows,
    )
    sigma = np.r_[np.full(10, 1e-3), 2e-3, 4e-3]
    keep, f = saturation_rows(np.zeros(12), sigma)
    assert keep.tolist() == [True] * 11 + [False]
    assert f[:10] == pytest.approx(0.0) and f[10] == pytest.approx(1 - (SATURATION_R0 / 2) ** 2)
    cols = saturation_offsets(np.zeros(11, np.int64), f)
    assert cols.names == ("saturation_band0",) and cols.X[:, 0] == pytest.approx(f)
    assert saturation_offsets(np.zeros(10, np.int64), np.zeros(10)).p == 0


def test_the_stage_s_star_carries_the_saturation_column_and_the_cut():
    """``evidence_pipeline.star_data`` with the one noise model: the r > 3 rows out, the saturation column in (prior
    10 ppt), and the likelihood the dense Gaussian with that column; refused with BP rows."""
    from gaia_asteroseismology.observations.lightcurve import LightCurve
    from gaia_asteroseismology.star_inference.evidence_pipeline import centred_rows
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data as stage_star
    from gaia_asteroseismology.star_inference.object_nuisance import (
        SATURATION_SCALE,
        saturation_rows,
    )
    rng = np.random.default_rng(11)
    t, _, fov = star(rng, 60)
    sigma = np.full(t.size, 8e-4)
    sigma[:4] *= np.array([1.6, 2.0, 2.6, 4.0])                            # three saturated rows, one cut
    y = 1e-3 * rng.standard_normal(t.size)
    lc = LightCurve.from_arrays(1, t, 1e5 * (1 + y), 1e5 * sigma, "G", fov=fov, psi=rng.uniform(0, np.pi, t.size))
    s = stage_star(lc, instrument=InstrumentModel(noise_theta=THETA, noise_terms=("white", "fov"), noise_scale=False),
                   bands=("G",))

    _, _, yc, sc, _, _ = centred_rows(lc)
    keep, f = saturation_rows(yc, sc)
    assert s.y.size == t.size - 1 == keep.sum()
    j = int(np.flatnonzero(np.isclose(s.prior_var, SATURATION_SCALE**2))[0])
    assert s.X[:, j] == pytest.approx(f) and np.count_nonzero(f) == 3
    fk = np.asarray(lc.epochs.fov)[keep]
    C, _, _ = ik.dense_parts(THETA, ik.epoch_inputs(s.t, s.sigma, fk), s.sigma, fk, ("white", "fov"))
    C = C + s.X @ np.diag(s.prior_var) @ s.X.T
    assert s.constant_loglike() == pytest.approx(multivariate_normal(np.zeros(s.y.size), C).logpdf(s.y), abs=1e-6)
    bp = LightCurve.from_arrays(1, np.r_[t, t[0] + 0.01], 1e5 * np.r_[1 + y, 1.0], 1e5 * np.r_[sigma, 1e-3],
                                np.r_[np.zeros(t.size, np.uint8), 1], fov=np.r_[fov, 1], psi=np.zeros(t.size + 1))
    with pytest.raises(ValueError, match="G's"):
        stage_star(bp, instrument=InstrumentModel(noise_theta=THETA))


def test_the_noise_drawn_is_the_stage_s_covariance():
    """``instrument_kernel.draw_noise``: the draws, less each star's mean, have the covariance the stage's likelihood
    takes (λ = 1), and λ has mean 1 under its prior."""
    rng = np.random.default_rng(13)
    t, sigma, fov = star(rng, 24)
    draws = np.array([ik.draw_noise(THETA, t, sigma, fov, rng, scale=False)[0] for _ in range(3000)])
    P = np.eye(t.size) - 1.0 / t.size
    S = P @ ik.dense_noise(THETA, ik.epoch_inputs(t, sigma, fov), sigma, fov) @ P
    got = np.cov((draws @ P).T)
    assert np.diag(got) / np.diag(S) == pytest.approx(np.ones(t.size), rel=0.15)
    lam = [ik.draw_noise(dict(THETA, nu=10.0), t, sigma, fov, rng)[1] for _ in range(3000)]
    assert np.mean(lam) == pytest.approx(1.0, abs=0.03)
    shuffled = rng.permutation(t.size)                                  # epochs in any order
    a = ik.draw_noise(THETA, t, sigma, fov, np.random.default_rng(1))[0]
    b = ik.draw_noise(THETA, t[shuffled], sigma[shuffled], fov[shuffled], np.random.default_rng(1))[0]
    assert b == pytest.approx(a[shuffled])


def _table():
    from gaia_asteroseismology.star_inference.noise_table import NoiseTable
    return NoiseTable((9.5, 12.0), (12.0, 13.5), (THETA, dict(THETA, s=2.5)), ("a", "b"), "")


def test_the_v5_stream_plants_the_table_s_noise_and_its_tokens_read_it():
    """``ChallengeConfig.calibrated_v5``: G only, no jitter, field offset or drift of its own; each star's λ and bin in
    the truth; the tokens' σ the white part at the star's bin (as the stage's)."""
    from gaia_asteroseismology.amortized.stream import draw_tokens
    from gaia_asteroseismology.star_inference.instrument_model import v5_white
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge
    with pytest.raises(ValueError, match="noise_table"):
        ChallengeConfig.calibrated_v5(n_stars=2)
    with pytest.raises(ValueError, match="bands"):
        ChallengeConfig(n_stars=2, noise_table=_table())
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    cfg = ChallengeConfig.calibrated_v5(n_stars=3, noise_table=_table(), signal_prior=TemplatePrior(), g_range=(10, 13))
    ch = draw_challenge(cfg, np.random.default_rng(3))
    assert set(np.unique(ch.rows["band"])) == {0}
    assert np.all(np.isfinite(ch.truth["noise_lambda"])) and set(ch.truth["noise_bin"]) <= {0, 1}
    assert "fov_offset_G" not in ch.truth and "truth_drift" not in ch.systematics
    stars, lcf = draw_tokens(ch, with_file=True)
    for s, lc, src in zip(stars, lcf.lightcurves, lcf.sources, strict=True):
        sigma = np.asarray(lc.to("relative_flux").error, float)
        theta = _table().for_star(src.G)
        assert s.values[:, 1] == pytest.approx(np.sqrt(v5_white(theta, sigma)).astype(np.float32), rel=1e-5)


def test_a_training_stream_with_the_table_needs_the_v5_preset_and_g_only(tmp_path):
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks.posterior_training import stream_overrides
    ctx = SimpleNamespace(output_root=str(tmp_path / "run" / "x"))
    assert stream_overrides(ctx, True, "calibrated_v4", "") == {"bands": (0,)}
    with pytest.raises(ValueError, match="calibrated_v5"):
        stream_overrides(ctx, True, "calibrated_v4", "t")
    with pytest.raises(ValueError, match="g-only"):
        stream_overrides(ctx, False, "calibrated_v5", "t")


def test_the_stage_takes_no_drift_on_a_survey_simulated_under_the_table(tmp_path):
    import json

    from gaia_asteroseismology.tasks import star_stage as task
    d = tmp_path / "v3" / "star-fit"
    d.mkdir(parents=True)
    (d / "star_fit_0000.json").write_text(json.dumps({"bin": 0, "g_range": [9.5, 13.5], "fit": {"theta": THETA}}))
    table, curve = task.one_noise_model(None, str(d), "none")
    assert curve is None and table.for_star(11.0) == THETA
