"""The guided sampler (``amortized.guided_flow``) on toys with exact answers: a stand-in network whose posterior is a
Gaussian mixture (its noised score exact at every t). The flow's density from the steps' Jacobians is the exact
density of an affine flow; it integrates a narrower normalized density to one under guidance; on two modes with the
population on one, Tweedie moment projection puts its draws there, keeps most effective, and estimates log Z without
bias, where the unguided flow keeps few."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized import guided_flow as gf
from gaia_asteroseismology.amortized import population_guidance as pg
from gaia_asteroseismology.amortized.parameters import ParameterSpace
from gaia_asteroseismology.amortized.score import STRAIGHT_EPSILON
from gaia_asteroseismology.amortized.sde import straight_matched

SPACE = ParameterSpace.from_prior(("frequency", "dnu_factor"))
SDE = straight_matched(STRAIGHT_EPSILON)
CFG = SimpleNamespace(parameters=("frequency", "dnu_factor"))


def Mixture(w, m, s, sde, cfg):
    return gf.mixture_score(w, m, s, sde, cfg.parameters)


def test_the_density_of_an_affine_flow_is_exact():
    head = Mixture(jnp.array([1.0]), jnp.array([[0.3, -0.2]]), jnp.array([[[0.16, 0.05], [0.05, 0.09]]]), SDE, CFG)
    phi, lq = gf.sample_with_density(head, None, gf.NoGuidance(), jax.random.PRNGKey(0), 64, 16)
    ts = gf.time_grid(SDE, 16)

    def total(x):
        def step(y, pair):
            t0, t1 = pair
            h = t1 - t0
            k1 = gf._velocity(head, None, gf.NoGuidance(), y, t0)
            k2 = gf._velocity(head, None, gf.NoGuidance(), y + h * k1, t1)
            return y + 0.5 * h * (k1 + k2), None
        return jax.lax.scan(step, x, (ts[:-1], ts[1:]))[0]
    b, a = total(jnp.zeros(2)), jax.jacfwd(total)(jnp.zeros(2))
    cov = np.asarray(SDE.scale(SDE.T) ** 2 * a @ a.T)
    d = np.asarray(phi) - np.asarray(b)
    exact = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d) - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1]
    assert np.max(np.abs(np.asarray(lq) - exact)) < 1e-4


@pytest.fixture(scope="module")
def bimodal():
    coords = pg._coordinates(SPACE)[2]
    x0 = -1.3
    pop_mean, pop_cov = np.array([x0, x0 - np.log10(5.0)]), np.diag([0.05**2, 0.02**2])
    m_phi, _ = pg.phi_gaussian(coords, pop_mean, pop_cov)
    modes = jnp.array([m_phi + np.array([-0.6, 0.4]), m_phi + np.array([0.02, -0.02])])
    head = Mixture(jnp.array([0.7, 0.3]), modes, jnp.stack([jnp.diag(jnp.array([0.05**2, 0.08**2]))] * 2), SDE, CFG)

    def log_target(p):
        lp = jax.vmap(lambda y: head.log_pt(y, SDE.epsilon))(jnp.asarray(p))
        lr = jax.vmap(lambda y: pg.log_ratio(y[0], y[1], coords, pop_mean, pop_cov))(jnp.asarray(p))
        return np.asarray(lp + lr)
    g1 = np.linspace(-3.0, 3.0, 1201)
    grid = np.stack(np.meshgrid(g1, g1, indexing="ij"), -1).reshape(-1, 2)
    lt = log_target(grid)
    log_z = lt.max() + np.log(np.sum(np.exp(lt - lt.max())) * (g1[1] - g1[0]) ** 2)
    return SimpleNamespace(head=head, modes=np.asarray(modes), pop_mean=pop_mean, pop_cov=pop_cov,
                           log_target=log_target, log_z=log_z)


def draws(b, form, n, seed):
    g = gf.guidance(form, SPACE, SDE, b.pop_mean, b.pop_cov)
    phi, lq = gf.sample_with_density(b.head, None, g, jax.random.PRNGKey(seed), n, 32)
    return np.asarray(phi), np.asarray(lq)


def test_tweedie_guidance_finds_the_population_s_mode_and_estimates_log_z(bimodal):
    for form, seed in (("tmpd", 5), ("none", 6)):
        phi, lq = draws(bimodal, form, 2048, seed)
        lw = bimodal.log_target(phi) - lq
        w = np.exp(lw - lw.max())
        ess = w.sum() ** 2 / np.sum(w**2) / len(w)
        if form == "tmpd":
            on_mode = np.mean(np.linalg.norm(phi - bimodal.modes[1], axis=1) < 0.3)
            est = lw.max() + np.log(w.mean())
            se = w.std(ddof=1) / np.sqrt(len(w)) / w.mean()
            assert on_mode > 0.95 and ess > 0.5 and abs(est - bimodal.log_z) < 4 * se + 0.01
            ess_tmpd = ess
        else:
            assert ess < ess_tmpd / 4


def test_the_guided_density_integrates_a_narrower_density_to_one(bimodal):
    phi, lq = draws(bimodal, "tmpd", 4096, 7)
    m, c = np.median(phi, 0), np.cov(phi, rowvar=False) * 0.25
    d = phi - m
    lf = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(c), d) - 0.5 * np.linalg.slogdet(2 * np.pi * c)[1]
    r = np.exp(lf - lq)
    assert abs(r.mean() - 1.0) < 4 * r.std(ddof=1) / np.sqrt(len(r)) + 0.01


def test_to_z_carries_the_density_and_divides_the_auxiliary_coordinates():
    """φ from a known Gaussian in all seven coordinates, carried to z = (log ν_c, log n, log Q, s), the amplitude and
    the band ratios divided out: a normalized density in z, narrower than the draws, integrates to one; and z agrees
    with the parameter space's own map."""
    from gaia_asteroseismology.amortized.importance_terms import z_of_theta
    from gaia_asteroseismology.amortized.parameters import TEMPLATE
    space = ParameterSpace.from_prior(TEMPLATE)
    rng = np.random.default_rng(0)
    d = space.dim
    mean = rng.normal(0, 0.2, d)
    a = rng.normal(0, 0.1, (d, d))
    cov = 0.05 * np.eye(d) + a @ a.T
    phi = rng.multivariate_normal(mean, cov, 200_000)
    diff = phi - mean
    log_q = -0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff) - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1]
    z, log_qz = gf.to_z(space, phi, log_q)
    th = space.inverse(jnp.asarray(phi[:5]))
    z_ref = z_of_theta(*(np.asarray(th[n]) for n in ("frequency", "linewidth", "shape", "dnu_factor")))
    assert np.allclose(z[:5], z_ref, atol=1e-6)
    m_z, c_z = np.median(z, axis=0), np.cov(z, rowvar=False) * 0.25
    dz = z - m_z
    lf = -0.5 * np.einsum("ij,jk,ik->i", dz, np.linalg.inv(c_z), dz) - 0.5 * np.linalg.slogdet(2 * np.pi * c_z)[1]
    r = np.exp(lf - log_qz)
    assert abs(r.mean() - 1.0) < 4 * r.std(ddof=1) / np.sqrt(len(r)) + 0.01


def test_the_stochastic_route_s_path_weights_are_unbiased():
    """A53's C4: the reverse SDE's paths weighted on the path-space target estimate a known log Z (the network's own
    normalized Gaussian: log Z = 0) within their error, with and without Langevin corrector steps."""
    head = gf.mixture_score([1.0], [[0.3, -0.2]], [[[0.16, 0.05], [0.05, 0.09]]], SDE, CFG.parameters)
    for corrector in (0, 2):
        x, lq = gf.sample_sde_with_weights(head, None, gf.NoGuidance(), jax.random.PRNGKey(0), 4096, 256, corrector)
        lt = np.asarray(jax.vmap(lambda y: head.log_pt(y, SDE.epsilon))(x))
        lw = lt - np.asarray(lq)
        w = np.exp(lw - lw.max())
        est = lw.max() + np.log(w.mean())
        se = w.std(ddof=1) / np.sqrt(len(w)) / w.mean()
        assert abs(est) < 4 * se + 0.02


def test_twisted_smc_estimates_the_tilted_normalizing_constant(bimodal):
    """A53's B1 without the likelihood: twisted SMC on the stand-in network's chain (exact score), the Tweedie twist,
    estimates log Z of the tilted mixture within its spread over repeated runs, its weighted particles of the target's
    width; and with no twist (plain SMC) too, more noisily."""
    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], pg._coordinates(SPACE)[2], bimodal.pop_mean, bimodal.pop_cov)
    for form in ("tmpd", "none"):
        g = gf.guidance(form, SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov)
        zs = [float(gf.smc(bimodal.head, None, g, log_tilt, jax.random.PRNGKey(10 + r), 512, 128)[2]) for r in range(6)]
        assert abs(np.mean(zs) - bimodal.log_z) < 4 * np.std(zs, ddof=1) / np.sqrt(len(zs)) + 0.03
    x, lw, _, _, _ = gf.smc(bimodal.head, None, gf.guidance("tmpd", SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov),
                         log_tilt, jax.random.PRNGKey(0), 1024, 128)
    w = np.exp(np.asarray(lw))
    assert np.all(np.linalg.norm(np.asarray(x)[w > 1e-6] - bimodal.modes[1], axis=1) < 0.3)


@pytest.mark.slow
def test_smc_with_the_likelihood_corrects_a_wrong_network(bimodal):
    """A53's S2–S4: the network's modes shifted and widened, the exact L π (the true mixture) as the oracle. With the
    path-space remainder (S2), the network's error in the twist at checkpoints (S3′) and Metropolis–Hastings moves there
    (S4), the mean of Ẑ/Z over repeated runs is one within its error; S3′ and S4 are more precise than S2."""
    truth = bimodal.head
    wrong = Mixture(truth.w, truth.m + 0.3, truth.s * 1.5**2, SDE, CFG)
    coords = pg._coordinates(SPACE)[2]

    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], coords, bimodal.pop_mean, bimodal.pop_cov)

    def log_lpi(x):
        return truth.log_pt(x, SDE.epsilon)
    g = gf.guidance("tmpd", SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov)
    lv, bt = gf.checkpoints(128, 8, 0.3, SDE)
    spread = {}
    for name, kw in (("S2", {}), ("S3", dict(log_net=wrong.log_pt, levels=lv, betas=bt)),
                     ("S4", dict(log_net=wrong.log_pt, levels=lv, betas=bt, mh_moves=2))):
        d = np.array([float(gf.smc(wrong, None, g, log_tilt, jax.random.PRNGKey(700 + r), 1024, 128, log_lpi=log_lpi,
                                   **kw)[2]) for r in range(40)]) - bimodal.log_z
        ratio = np.exp(d)
        spread[name] = d.std(ddof=1)
        if name != "S2":                     # S2's Ẑ is too heavy-tailed for a mean over 40 runs
            assert abs(ratio.mean() - 1) < 3 * ratio.std(ddof=1) / np.sqrt(len(d)) + 0.02
    assert spread["S3"] < spread["S2"] and spread["S4"] < spread["S3"]


def test_smc_survives_particles_that_leave_the_box_and_come_back(bimodal):
    """Study 94's overflow: with log Lπ at the ``OUTSIDE`` floor beyond a box that cuts through the network's draws,
    particles whose denoised point leaves the box and returns must not gain a weight of +10³⁰ (log Ẑ of 7.6 × 10²² on
    a gold star). With the twist's error floored, every run's log Ẑ is finite and near the boxed target's, every weight
    finite, and no particle outside the box carries weight."""
    truth = bimodal.head
    wrong = Mixture(truth.w, truth.m + 0.3, truth.s * 1.5**2, SDE, CFG)
    coords = pg._coordinates(SPACE)[2]
    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], coords, bimodal.pop_mean, bimodal.pop_cov)
    g = gf.guidance("tmpd", SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov)
    lv, bt = gf.checkpoints(128, 8, 0.3, SDE)
    x0, lw0, _, _, _ = gf.smc(wrong, None, g, log_tilt, jax.random.PRNGKey(899), 512, 128,
                              log_lpi=lambda x: truth.log_pt(x, SDE.epsilon), log_net=wrong.log_pt, levels=lv, betas=bt)
    centre = float(np.exp(np.asarray(lw0)) @ np.asarray(x0)[:, 0])     # where the tilted target's mass sits
    overall = float(np.asarray(wrong.w) @ np.asarray(wrong.m)[:, 0])  # where every denoised point sits at high noise
    sign = 1.0 if centre > overall else -1.0
    edge = 0.5 * (centre + overall)            # the box keeps the target and excludes the network's overall mean: at a
                                               # high-noise checkpoint every particle's denoised point leaves it at once

    def inside(x0_):
        return sign * (x0_ - edge) > 0                                  # the box keeps the target's side

    def log_lpi(x):
        return jnp.where(inside(x[0]), truth.log_pt(x, SDE.epsilon), gf.OUTSIDE)
    for r in range(6):
        x, lw, lz, _, _ = gf.smc(wrong, None, g, log_tilt, jax.random.PRNGKey(900 + r), 512, 128, log_lpi=log_lpi,
                                 log_net=wrong.log_pt, levels=lv, betas=bt, mh_moves=2)
        lw, x = np.asarray(lw), np.asarray(x)
        assert np.isfinite(float(lz)) and abs(float(lz) - bimodal.log_z) < 5      # the target's mass kept
        assert np.all(np.isfinite(lw))
        assert np.sum(np.exp(lw[~inside(x[:, 0])])) < 1e-12


def test_a_fitted_mixture_and_its_draws():
    """``fit_mixture`` recovers two well-separated Gaussians from their draws; ``mixture_sample``'s log densities are
    the mixture's own."""
    truth = Mixture(jnp.array([0.6, 0.4]), jnp.array([[-1.0, 0.0], [1.0, 0.5]]),
                    jnp.stack([jnp.diag(jnp.array([0.04, 0.09]))] * 2), SDE, CFG)
    x, lq = gf.mixture_sample(truth, jax.random.PRNGKey(0), 4000)
    assert np.allclose(np.asarray(lq), np.asarray(jax.vmap(lambda y: truth.log_pt(y, SDE.epsilon))(x)), atol=1e-4)
    fit = gf.fit_mixture(x, SDE, CFG.parameters, n_components=2)
    order = np.argsort(np.asarray(fit.m)[:, 0])
    assert np.allclose(np.asarray(fit.m)[order], np.asarray(truth.m), atol=0.05)
    assert np.allclose(np.asarray(fit.w)[order], [0.6, 0.4], atol=0.03)


def test_tempering_from_a_reference_estimates_log_z():
    """``tempered_smc`` from a broad Gaussian reference to a two-mode target (Z = 2 exactly): log Ẑ within its spread,
    and the weighted particles share the modes as the target does."""
    target = Mixture(jnp.array([0.7, 0.3]), jnp.array([[-0.6, 0.4], [0.3, -0.2]]),
                     jnp.stack([jnp.diag(jnp.array([0.05**2, 0.08**2]))] * 2), SDE, CFG)
    ref = Mixture(jnp.array([1.0]), jnp.array([[0.0, 0.0]]), jnp.array([0.5 * jnp.eye(2)]), SDE, CFG)

    def log_target(x):
        return target.log_pt(x, SDE.epsilon) + jnp.log(2.0)

    def log_ref(x):
        return ref.log_pt(x, SDE.epsilon)
    zs, share = [], []
    for r in range(6):
        x0, lq0 = gf.mixture_sample(ref, jax.random.PRNGKey(r), 1024)
        x, lw, lz, _, _ = gf.tempered_smc(x0, lq0, log_target, log_ref, jax.random.PRNGKey(10 + r))
        zs.append(lz)
        share.append(float(np.exp(np.asarray(lw)) @ (np.asarray(x)[:, 0] > -0.15)))
    assert abs(np.mean(zs) - np.log(2.0)) < 4 * np.std(zs, ddof=1) / np.sqrt(len(zs)) + 0.03
    assert abs(np.mean(share) - 0.3) < 0.06


@pytest.mark.slow
def test_smc_stays_exact_with_a_fitted_density_and_jacobian_free_high_noise_guidance(bimodal):
    """S4 with ``log_net`` a mixture fitted to the network's draws instead of its density, and with the convolved
    guidance (no score Jacobian) above σ = 0.3: Ẑ/Z one within its error on a wrong network."""
    truth = bimodal.head
    wrong = Mixture(truth.w, truth.m + 0.3, truth.s * 1.5**2, SDE, CFG)
    coords = pg._coordinates(SPACE)[2]

    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], coords, bimodal.pop_mean, bimodal.pop_cov)

    def log_lpi(x):
        return truth.log_pt(x, SDE.epsilon)
    un, _ = gf.sample_with_density(wrong, None, gf.NoGuidance(), jax.random.PRNGKey(3), 2048, 32)
    fit = gf.fit_mixture(un, SDE, CFG.parameters, n_components=3, inflate=1.2)
    g = gf.guidance("tmpd", SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov)
    gh = gf.guidance("noised", SPACE, SDE, bimodal.pop_mean, bimodal.pop_cov)
    lv, bt = gf.checkpoints(128, 8, 0.3, SDE)
    for kw in ({}, dict(guide_high=gh, sigma_switch=0.3)):
        d = np.array([float(gf.smc(wrong, None, g, log_tilt, jax.random.PRNGKey(700 + r), 1024, 128, log_lpi=log_lpi,
                                   log_net=fit.log_pt, levels=lv, betas=bt, mh_moves=2, **kw)[2])
                      for r in range(40)]) - bimodal.log_z
        ratio = np.exp(d)
        assert abs(ratio.mean() - 1) < 3 * ratio.std(ddof=1) / np.sqrt(len(d)) + 0.02


def test_tempered_weights_keep_a_fitted_reference_from_collapsing():
    """Weights dominated by one draw fit a point; with ``min_ess`` the weights are tempered until a tenth of the draws
    count, and the fit keeps a width of the draws' order."""
    x = np.asarray(jax.random.normal(jax.random.PRNGKey(0), (2000, 2)))
    lw = 30.0 * x[:, 0]                                      # one draw carries almost all the weight
    raw = gf.fit_mixture(x, SDE, CFG.parameters, log_w=lw, n_components=1)
    safe = gf.fit_mixture(x, SDE, CFG.parameters, log_w=lw, n_components=1, min_ess=0.1)
    assert np.sqrt(np.asarray(raw.s)[0, 0, 0]) < 0.01
    assert np.sqrt(np.asarray(safe.s)[0, 0, 0]) > 0.1


def test_independence_moves_balance_two_modes_the_random_walk_cannot():
    """Tempering a two-mode target from a reference covering both: with independence moves from the reference the
    particles' share of the light mode matches the target's (0.3) and log Ẑ is right."""
    target = Mixture(jnp.array([0.7, 0.3]), jnp.array([[-1.0, 0.0], [1.0, 0.0]]),
                     jnp.stack([0.01 * jnp.eye(2)] * 2), SDE, CFG)
    ref = Mixture(jnp.array([0.5, 0.5]), jnp.array([[-1.0, 0.0], [1.0, 0.0]]), jnp.stack([0.04 * jnp.eye(2)] * 2),
                  SDE, CFG)

    def log_ref(x):
        return ref.log_pt(x, SDE.epsilon)
    zs, share = [], []
    for r in range(4):
        x0, lq0 = gf.mixture_sample(ref, jax.random.PRNGKey(r), 1024)
        x, lw, lz, _, _ = gf.tempered_smc(x0, lq0, lambda y: target.log_pt(y, SDE.epsilon), log_ref,
                                          jax.random.PRNGKey(10 + r), mh_moves=2, independent_moves=5,
                                          sample_ref=lambda k, m: gf.mixture_sample(ref, k, m)[0])
        zs.append(lz)
        share.append(float(np.exp(np.asarray(lw)) @ (np.asarray(x)[:, 0] > 0)))
    assert abs(np.mean(zs)) < 0.05
    assert abs(np.mean(share) - 0.3) < 0.05


def test_to_z_with_the_lsp_carries_the_one_model_s_seven_coordinates():
    """The one model's G-band head (``TEMPLATE_G_LSP``): z gains (log σ_L, log ν_L, log Q_L), agreeing with the
    parameter space's own map, and the density carried to the seven z coordinates (the amplitude divided out) integrates
    to one under a narrower normalized density."""
    from gaia_asteroseismology.amortized.importance_terms import z_of_theta
    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    space = ParameterSpace.from_prior(TEMPLATE_G_LSP, TemplatePrior(lsp=True))
    rng = np.random.default_rng(1)
    d = space.dim
    mean = rng.normal(0, 0.2, d)
    a = rng.normal(0, 0.1, (d, d))
    cov = 0.05 * np.eye(d) + a @ a.T
    phi = rng.multivariate_normal(mean, cov, 400_000)
    diff = phi - mean
    log_q = -0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff) - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1]
    z, log_qz = gf.to_z(space, phi, log_q, lsp=True)
    assert z.shape[1] == 7
    th = space.inverse(jnp.asarray(phi[:5]))
    z_ref = np.column_stack([z_of_theta(*(np.asarray(th[n]) for n in ("frequency", "linewidth", "shape", "dnu_factor"))),
                             np.log10(np.stack([np.asarray(th[n]) for n in gf.LSP_CORE], axis=-1))])
    assert np.allclose(z[:5], z_ref, atol=1e-5)
    m_z, c_z = np.median(z, axis=0), np.cov(z, rowvar=False) * 0.25
    dz = z - m_z
    lf = -0.5 * np.einsum("ij,jk,ik->i", dz, np.linalg.inv(c_z), dz) - 0.5 * np.linalg.slogdet(2 * np.pi * c_z)[1]
    r = np.exp(lf - log_qz)
    assert abs(r.mean() - 1.0) < 4 * r.std(ddof=1) / np.sqrt(len(r)) + 0.02
    with pytest.raises(ValueError, match="lsp=True"):
        gf.to_z(ParameterSpace.from_prior(TEMPLATE_G_LSP[:5]), phi[:, :5], log_q, lsp=True)


def test_the_target_in_phi_is_to_z_s_map_in_jax():
    """``phi_log_target`` (SMC's log Lπ with a star's likelihood): with a flat likelihood and a box that holds every point,
    it is the interim prior plus the map's Jacobian and the auxiliary conditional, exactly what ``to_z`` divides out of
    a density in φ: log Lπ(φ) − log π = −log q_z for log q(φ) = 0."""
    from gaia_asteroseismology.amortized.parameters import TEMPLATE_G_LSP
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    space = ParameterSpace.from_prior(TEMPLATE_G_LSP, TemplatePrior(lsp=True))
    rng = np.random.default_rng(2)
    phi = rng.normal(0, 0.3, (2000, space.dim))
    z, log_qz = gf.to_z(space, phi, np.zeros(len(phi)), lsp=True)
    aux = gf.aux_conditional(space, phi, lsp=True)
    lo, hi = z.min(axis=0) - 1.0, z.max(axis=0) + 1.0
    f = gf.phi_log_target(space, lambda th: jnp.zeros((), jnp.float64), lo, hi, -1.5, aux, lsp=True)
    got = np.asarray(jax.vmap(f)(jnp.asarray(phi[:50])), float)
    assert np.allclose(got - (-1.5), -log_qz[:50], atol=2e-4)
    zz = np.asarray(jax.vmap(lambda p: gf.z_of_phi(space, p, lsp=True)[0])(jnp.asarray(phi[:50])), float)
    assert np.allclose(zz, z[:50], atol=1e-6)


@pytest.mark.parametrize("form", ["none", "tmpd"])
def test_the_density_at_given_points_matches_the_draws_own(bimodal, form):
    """``log_density`` (the reverse ODE with the exact divergence) at a flow's own draws gives the density the forward
    map carried along them, guided or not, to the integrator's error: what the defensive mixture needs at the other
    flow's draws."""
    b = bimodal
    guide = gf.guidance(form, SPACE, SDE, b.pop_mean, b.pop_cov)
    phi, lq = gf.sample_with_density(b.head, None, guide, jax.random.PRNGKey(3), 256, 128)
    back = gf.log_density(b.head, None, guide, phi, 128)
    ok = np.isfinite(np.asarray(lq))
    assert np.median(np.abs(np.asarray(back - lq)[ok])) < 0.02


def test_a_two_d_flow_is_a_normalized_proposal_in_x_and_u(bimodal):
    """``FlowPair`` (a 2-D head's flow as a proposal in (x, u), A67): its density at any point integrates to one over
    (x, u), and its draws' histogram follows it."""
    b = bimodal
    pair = gf.FlowPair(b.head, SPACE, None, gf.NoGuidance(), steps=64, batch=4096)
    xu = pair.sample(4000, np.random.default_rng(0))
    assert xu.shape == (4000, 2) and np.all(xu[:, 1] > 0)
    lo, hi = xu.min(0) - 0.3, xu.max(0) + 0.3
    gx, gu = np.linspace(lo[0], hi[0], 160), np.linspace(max(lo[1], 1e-3), hi[1], 160)
    grid = np.stack(np.meshgrid(gx, gu, indexing="ij"), -1).reshape(-1, 2)
    dens = np.exp(pair.log_density(grid))
    assert np.sum(dens) * (gx[1] - gx[0]) * (gu[1] - gu[0]) == pytest.approx(1.0, abs=0.03)
    at = pair.log_density(xu)                              # the draws sit where the density is
    assert np.median(at) > np.quantile(np.log(np.maximum(dens, 1e-300)), 0.9)
