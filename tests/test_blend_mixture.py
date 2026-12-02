"""Each star's blend prior in the likelihood (audit F6): the blend columns' prior a scale mixture, its nodes in closed
form (``marginal_likelihood.marginal_nodes``), the mixture through the outlier EM (``star_likelihood``), the grid
evaluator's per-node offsets, the stage's storage of them, and the reweighting to another blend prior."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.simulation.blend_prior import N_NODES
from gaia_asteroseismology.star_inference import grid_evaluator as ge
from gaia_asteroseismology.star_inference import star_stage as ss
from gaia_asteroseismology.star_inference.batched_evidence import BLEND_NODES
from gaia_asteroseismology.star_inference.marginal_likelihood import (
    DiagonalSolver,
    marginal_loglike,
    marginal_nodes,
)
from gaia_asteroseismology.star_inference.object_nuisance import standard_nuisance
from gaia_asteroseismology.star_inference.star_likelihood import BlendMixture, StarData, fit_arrays

jax.config.update("jax_enable_x64", True)
W = np.array([0.97, 0.02, 0.008, 0.002])
TAU = np.array([0.0, 5e-4, 3e-3, 3e-2])


def rows(seed=0, n=80, blend=3e-3, outlier=0.02):
    """G rows of a star seen by both fields of view at random scan angles, a blend's harmonic injected and one outlier;
    its nuisance columns (band offset, FoV offset, twelve blend harmonics)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    psi, fov, band = rng.uniform(0, np.pi, n), rng.integers(1, 3, n), np.zeros(n, int)
    cols = standard_nuisance(t, band, fov, psi)
    mask = np.array([c.startswith(("cos", "sin")) for c in cols.names])
    y = rng.normal(0, 1e-3, n) + blend * cols.X[:, np.flatnonzero(mask)[0]]
    y[5] += outlier
    return t, band, y, cols, mask


def test_constants_agree():
    assert BLEND_NODES == N_NODES == ss.N_BLEND


def test_each_node_is_the_marginal_at_its_prior():
    t, band, y, cols, mask = rows()
    solver = DiagonalSolver(np.full(t.size, 1e-6))
    lam = np.where(mask[None, :], TAU[:, None] ** 2, cols.prior_var[None, :])
    r = marginal_nodes(solver, y, cols.X, lam, diagonal=True)
    for m in range(4):
        X, pv = (cols.X[:, ~mask], cols.prior_var[~mask]) if TAU[m] == 0 else (cols.X, lam[m])   # τ = 0: columns out
        o = marginal_loglike(solver, y, X, pv, diagonal=True)
        assert abs(float(r.log_likelihood[m] - o.log_likelihood)) < 1e-8
        np.testing.assert_allclose(r.inverse_y[m], o.inverse_y, rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(r.inverse_diag[m], o.inverse_diag, rtol=1e-9)


def _fit(cols, y, blend=None, gamma=None, outliers=True, prior_var=None):
    n = y.size
    return fit_arrays(DiagonalSolver, y, np.full(n, 1e-6), np.full(n, 1e-3), np.full(n, 0.01), np.full(n, 0.01),
                      cols.X, cols.prior_var if prior_var is None else prior_var, gamma, outliers=outliers, blend=blend)


def test_the_mixture_through_the_outlier_em():
    t, band, y, cols, mask = rows()
    old = _fit(cols, y)
    one = _fit(cols, y, BlendMixture(mask, np.zeros(1), np.array([0.03**2])))
    assert float(one.log_likelihood) == pytest.approx(float(old.log_likelihood), abs=1e-9)   # one node: as before
    mix = BlendMixture(mask, np.log(W), TAU**2)
    m = _fit(cols, y, mix)
    nodes = np.asarray(m.node_log_likelihood)
    assert float(jax.scipy.special.logsumexp(np.log(W) + nodes)) == pytest.approx(float(m.log_likelihood), abs=1e-9)
    for k in range(4):                                                               # each node: its own EM
        alone = _fit(cols, y, BlendMixture(mask, np.zeros(1), TAU[k:k + 1] ** 2))
        assert nodes[k] == pytest.approx(float(alone.log_likelihood), abs=1e-9)
    assert nodes[0] < nodes[1:].min()                                                # the injected blend: not "none"
    g = np.asarray(old.gamma)
    fixed = np.asarray(_fit(cols, y, mix, gamma=g).node_log_likelihood)
    for k in (1, 2, 3):                                                              # each node at fixed γ
        pv = np.where(mask, TAU[k] ** 2, cols.prior_var)
        assert fixed[k] == pytest.approx(float(_fit(cols, y, gamma=g, prior_var=pv).log_likelihood), abs=1e-8)
    gauss = np.asarray(_fit(cols, y, mix, outliers=False).node_log_likelihood)
    alone = _fit(type(cols)(cols.X[:, ~mask], cols.prior_var[~mask], ()), y, outliers=False)
    assert gauss[0] == pytest.approx(float(alone.log_likelihood), abs=1e-8)          # "no blend": the columns out
    absent = BlendMixture(mask, np.array([0.0, -np.inf, -np.inf, -np.inf]), np.zeros(4))
    grad = jax.grad(lambda yy: _fit(cols, yy, absent, gamma=g).log_likelihood)(jnp.asarray(y))
    assert np.all(np.isfinite(grad))                                                 # absent nodes: no NaN


def test_star_data_puts_the_mixture_on_the_harmonics(tmp_path):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
    from gaia_asteroseismology.validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    ch = draw_challenge(ChallengeConfig(n_stars=1), np.random.default_rng(3))
    lcf = read_lightcurves(write_challenge_lightcurves(ch, tmp_path / "lc.h5"))
    lc, src = lcf.lightcurves[0], lcf.sources[0]
    star = star_data(lc, src, bands=("G",), blend=(W, TAU))
    assert star.blend is not None and int(np.sum(star.blend.mask)) == 12            # G, two FoVs, three harmonics
    assert star_data(lc, src, bands=("G",)).blend is None


def a_star(n=60, seed=0):
    t, band, y, cols, mask = rows(seed, n, blend=4e-3, outlier=0.0)
    rng = np.random.default_rng(seed + 1)
    y = y + 0.01 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6.3))
    return StarData(t=t, band=band, y=y, sigma=np.full(n, 1e-3), X=cols.X, prior_var=cols.prior_var), mask


def test_the_evaluator_with_one_node_is_the_evaluator_without_and_the_offsets_mix_to_zero():
    star, mask = a_star()
    priors = ge.GridPriors(n_q=2, n_s=2)
    x, u = np.array([np.log10(0.05), np.log10(0.08)]), np.array([0.6, 0.9])
    plain = ge.CellEvaluator(star, priors)(x, u)
    single = StarData(**{**star.__dict__, "blend": BlendMixture(mask, np.zeros(1), np.array([0.03**2]))})
    one = ge.CellEvaluator(single, priors)(x, u)
    np.testing.assert_allclose(one["log_like"], plain["log_like"], atol=1e-7)
    assert one["blend_delta"].shape == (2, BLEND_NODES)
    np.testing.assert_allclose(one["blend_delta"][:, 0], 0.0, atol=1e-7)
    assert np.all(np.isnan(one["blend_delta"][:, 1:]))                               # absent nodes: NaN
    mixed = StarData(**{**star.__dict__, "blend": BlendMixture(mask, np.log(W), TAU**2)})
    ev = ge.CellEvaluator(mixed, priors)
    out = ev(x, u)
    np.testing.assert_allclose(ss.blend_reweighted(out["log_like"], out["blend_delta"], W), out["log_like"], atol=1e-6)
    ll, a_hat, a_sd, delta = ev.likelihoods(np.array([[0.05, 0.005, 0.5, 1.0]]))
    assert delta.shape == (1, BLEND_NODES)
    assert float(np.logaddexp.reduce(np.log(W) + delta[0])) == pytest.approx(0.0, abs=1e-6)


def test_the_stage_stores_the_offsets_and_an_older_shard_takes_them(tmp_path):
    import h5py
    k, n = 5, 3
    old = ss.StarResult(1, "ok", {"log_z": 1.0}, draws={"z": np.zeros((k, ss.N_Z)), "log_l": np.zeros(k),
                                                        "log_q": np.zeros(k), "log_pi": np.zeros(k)})
    shard = tmp_path / "shard.h5"
    ss.append(shard, old)
    with h5py.File(shard, "a") as h5:                                  # a shard begun before the column existed
        del h5["draws"][ss.BLEND_DELTA], h5["cells"][ss.BLEND_DELTA]
    delta = np.log(W)[None, :] * np.ones((k, 1))
    cells = {"x_lo": np.zeros(n), "x_hi": np.ones(n), "u_lo": np.zeros(n), "u_hi": np.ones(n),
             "log_mass": np.zeros(n), "u_profile": np.full((n, ss.N_U_PROFILE), np.nan),
             ss.BLEND_DELTA: np.ones((n, 3))}
    new = ss.StarResult(2, "ok", {"log_z": 2.0, **ss.blend_row(W, TAU)}, cells=cells,
                        draws={**old.draws, ss.BLEND_DELTA: delta})
    ss.append(shard, new)
    stage = ss.read(shard)
    assert np.all(np.isnan(ss.star_draws(stage, 0)[ss.BLEND_DELTA]))
    np.testing.assert_allclose(ss.star_draws(stage, 1)[ss.BLEND_DELTA], delta, rtol=1e-6)
    c = ss.star_cells(stage, 1)[ss.BLEND_DELTA]
    assert c.shape == (n, ss.N_BLEND) and np.all(c[:, :3] == 1) and np.all(np.isnan(c[:, 3]))
    np.testing.assert_allclose([stage["stars"][f"blend_tau{m}"][1] for m in range(4)], TAU)
    merged = tmp_path / "stars.h5"
    ss.merge([shard], merged)
    m = ss.read(merged)
    np.testing.assert_allclose(ss.star_draws(m, 1)[ss.BLEND_DELTA], delta, rtol=1e-6)


def test_reweighting_to_another_blend_prior():
    log_l = np.array([-10.0, -3.0])
    delta = np.array([[-1.0, 0.5, 2.0, np.nan], [0.0, -np.inf, -1.0, np.nan]])
    w = np.array([0.5, 0.3, 0.2])
    delta = delta - np.logaddexp.reduce(np.log(w)[None, :] + np.nan_to_num(delta[:, :3], neginf=-np.inf), axis=1)[:, None]
    np.testing.assert_allclose(ss.blend_reweighted(log_l, delta, w), log_l, atol=1e-12)
    no_blend = ss.blend_reweighted(log_l, delta, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(no_blend, log_l + delta[:, 0], atol=1e-12)


def test_the_star_s_mixture_and_its_fallbacks():
    w, tau = ss.blend_mixture(3.0, 4200.0, 12.0, 266.4, -28.9)                       # toward the galactic centre
    w_far, _ = ss.blend_mixture(3.0, 4200.0, 12.0, 192.86, 27.13)                    # the north galactic pole
    assert abs(w.sum() - 1) < 1e-12 and tau[0] == 0 and w[0] < w_far[0]               # crowding: more blends
    w_nan, _ = ss.blend_mixture(np.nan, np.nan, np.nan, 192.86, 27.13)
    w_med, _ = ss.blend_mixture(*ss.T1_MEDIAN_STAR, 192.86, 27.13)
    np.testing.assert_array_equal(w_nan, w_med)
    from gaia_asteroseismology.observations.source import Source
    from gaia_asteroseismology.tasks.star_stage import star_blend
    src = Source(7, 192.86, 27.13, G=12.0, L=1000.0, Teff=4200.0)
    assert star_blend(src) is None and star_blend(src, blend_prior="fixed") is None          # the default, for now
    np.testing.assert_array_equal(star_blend(src, blend_prior="physical")[0],
                                  ss.blend_mixture(3.0, 4200.0, 12.0, 192.86, 27.13)[0])
    np.testing.assert_array_equal(star_blend(src, {7: (2.5, np.log10(4500.0))}, "physical")[0],
                                  ss.blend_mixture(2.5, 4500.0, 12.0, 192.86, 27.13)[0])
    with pytest.raises(ValueError):
        star_blend(src, blend_prior="wide")
