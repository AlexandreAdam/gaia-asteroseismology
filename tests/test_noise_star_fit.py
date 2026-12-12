"""The v5 noise model fitted by each star's own likelihood (``star_inference.noise_star_fit``)."""
import numpy as np
import pytest
from scipy.stats import multivariate_t

from gaia_asteroseismology.star_inference import instrument_kernel as ik
from gaia_asteroseismology.star_inference import noise_star_fit as nsf

THETA = {"s": 1.3, "j": 4e-4, "kappa_w": 5e-4, "ell_w": 25.0, "drift": 3e-10, "tau_o": 3e-4, "nu": 8.0,
         "white_big": 8e-4, "kappa_e1": 1.5e-3, "kappa_e2": 7e-4, "ell_e": 30.0, "kappa_r": 0.0, "ell_r": 1.0,
         "model": "v5"}


def stars(rng, k, n=40):
    out = []
    for _ in range(k):
        m = int(rng.integers(n - 8, n + 8))
        v = np.sort(rng.uniform(1670, 3600, m // 2))
        t = np.sort(np.r_[v, v + 106.5 / 1440])
        fov = np.where(np.isin(t, v), 1, 2)
        sigma = 8e-4 * rng.uniform(0.8, 1.2, t.size)
        sigma[rng.choice(t.size, 3, replace=False)] *= 3.0
        out.append({"t": t, "sigma": sigma, "fov": fov, "y": np.zeros(t.size)})
    return out


def test_star_loglike_is_the_contrasts_multivariate_t():
    """One star's log p (core class only) is scipy's multivariate t of its contrasts Kᵀy (Kᵀ1 = 0, KᵀK = I) with shape
    c KᵀSK, less ½ log n; and it is blind to a constant added to y or to S."""
    from scipy.linalg import null_space
    rng = np.random.default_rng(0)
    s = nsf.simulate(stars(rng, 1), THETA, 6.0, 1e-9, 100.0, rng)[0]
    nu, n = 6.0, len(s["t"])
    S = nsf._cov(THETA, nsf.Chunk([s], [0]), False)[0][0]
    K = null_space(np.ones((1, n)))
    want = (multivariate_t(loc=np.zeros(n - 1), shape=(nu - 2) / nu * K.T @ S @ K, df=nu).logpdf(K.T @ s["y"])
            - 0.5 * np.log(n))

    def ours(y, S):
        Si = np.linalg.inv(S)
        u = Si @ np.ones(n)
        Pi = Si - np.outer(u, u) / u.sum()
        return nsf.star_loglike(np.array([np.linalg.slogdet(S)[1] + np.log(u.sum())]), np.array([y @ Pi @ y]),
                                np.array([n - 1.0]), nu, 0.0, 100.0)[0][0]

    assert ours(s["y"], S) == pytest.approx(want, abs=1e-6)
    assert ours(s["y"] + 3e-3, S + 1e-6) == pytest.approx(want, abs=1e-5)


def test_covariance_is_instrument_kernels():
    """S is ``instrument_kernel``'s C_noise + the field column for each star (no mean column) less the drift's
    constant, the padding the identity."""
    rng = np.random.default_rng(1)
    ss = nsf.simulate(stars(rng, 3), THETA, 6.0, 1e-9, 100.0, rng)
    ch = nsf.Chunk(ss, [0, 1, 2])
    S, _ = nsf._cov(THETA, ch, False)
    for a, s in enumerate(ss):
        k = len(s["t"])
        X = ik.epoch_inputs(s["t"], s["sigma"], s["fov"])
        terms = tuple(x for x in ik.TERMS if x != "large")
        span = s["t"].max() - s["t"].min()                # the drift's constant taken out (module docstring)
        want = (ik.dense_noise(THETA, X, s["sigma"], s["fov"], terms) - ik.MEAN_PRIOR ** 2
                - THETA["drift"] * ik.DRIFT_MEMORY * np.exp(-span / ik.DRIFT_MEMORY))
        assert S[a, :k, :k] == pytest.approx(want, rel=1e-6, abs=1e-12)
        assert np.allclose(S[a, k:, k:], np.eye(S.shape[1] - k))


@pytest.mark.parametrize("with_r", [False, True])
def test_gradient_matches_differences(with_r):
    """The analytic gradient in θ (and the scale classes' numeric one) matches central differences."""
    rng = np.random.default_rng(2)
    th = {**THETA, "kappa_r": 9e-4, "ell_r": 4.0} if with_r else THETA
    ss = nsf.simulate(stars(rng, 12), th, 6.0, 0.1, 100.0, rng, with_r=with_r)
    names = nsf.FREE + (nsf.FREE_R if with_r else ())
    chs = nsf.chunks(ss, size=5)
    x = nsf._x_of(th, names, 6.0, 0.1, 100.0) + rng.normal(0, 0.05, len(names) + 3)
    f, g = nsf._pass(x, names, chs, with_r)
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, names, chs, with_r)[0] - nsf._pass(xm, names, chs, with_r)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (i, g[i], num)


def test_fit_recovers_the_terms_and_the_outliers():
    """On stars drawn under the model, with 3 % outliers, the fit recovers θ, ν and w within a few errors, and the
    held-out PIT is uniform."""
    rng = np.random.default_rng(3)
    truth = {**THETA}
    fitted = nsf.simulate(stars(rng, 300, n=60), truth, 8.0, 0.03, 300.0, rng)
    start = {**truth, "s": 1.0, "kappa_w": 3e-4, "ell_w": 15.0, "kappa_e1": 1e-3, "kappa_e2": 1e-3, "ell_e": 60.0}
    out = nsf.fit(fitted, start, nu0=5.0)
    assert out["converged"]
    for k in ("s", "j", "kappa_w", "kappa_e1", "tau_o"):
        e = out["errors"][k]
        assert e is not None and abs(out["theta"][k] - truth[k]) < 4 * e, (k, out["theta"][k], truth[k], e)
    assert abs(out["w"] - 0.03) < 4 * out["errors"]["w"]
    flagged = np.array(out["r_out"]) > 0.5
    assert flagged.sum() >= 3
    held = nsf.simulate(stars(rng, 300, n=60), truth, 8.0, 0.03, 300.0, rng)
    ev = nsf.evaluate(held, out["theta"], out["nu"], out["w"], out["c_out"], rng)
    assert ev["ks"] < ev["ks_critical_5pc"] * 1.5
    core = [v for v in ev["by_lag"]["lam_post"]["var_z"] if v is not None]
    assert 0.8 < np.median(core) < 1.2


def test_nodes_integrate_the_white_levels():
    """The Gauss–Hermite nodes give E[ω] = 1, E[ln ω] = −τ²/2 and Var ln ω = τ²; τ = 0 is one node at ω = 1."""
    om, lpi = nsf.nodes(0.4)
    p = np.exp(lpi)
    assert p.sum() == pytest.approx(1.0)
    assert p @ om == pytest.approx(1.0, rel=1e-6)
    assert p @ np.log(om) == pytest.approx(-0.08)
    assert p @ (np.log(om) + 0.08) ** 2 == pytest.approx(0.16)
    om, lpi = nsf.nodes(0.0)
    assert om.tolist() == [1.0] and lpi.tolist() == [0.0]


def test_gradient_with_white_spread_matches_differences():
    """With each star's own white level, the gradient in θ and in ln τ_W (analytic) and in the classes (numeric)
    matches central differences."""
    rng = np.random.default_rng(4)
    ss = nsf.simulate(stars(rng, 12), THETA, 6.0, 0.1, 100.0, rng, tau_w=0.4)
    names = nsf.FREE
    chs = nsf.chunks(ss, size=5)
    x = nsf._x_of(THETA, names, 6.0, 0.1, 100.0, 0.4) + rng.normal(0, 0.05, len(names) + 4)
    f, g = nsf._pass(x, names, chs, False)
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, names, chs, False)[0] - nsf._pass(xm, names, chs, False)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (i, g[i], num)


def test_log_density_pit_is_the_analytic_one_at_one_white_level():
    """With τ_W = 0 the Monte Carlo PIT of the log density equals the F-distribution PIT within its sampling error."""
    from scipy.stats import f as fdist
    rng = np.random.default_rng(5)
    ss = nsf.simulate(stars(rng, 20), THETA, 6.0, 0.1, 100.0, rng)
    names = nsf.FREE
    chs = nsf.chunks(ss)
    _, _, rows = nsf._pass(nsf._x_of(THETA, names, 6.0, 0.1, 100.0), names, chs, False, per_star=True)
    lp, m, n = np.empty(20), np.empty(20), np.empty(20)
    for row in rows:
        lp[row["index"]], m[row["index"]], n[row["index"]] = row["lp"], row["m"][0], row["n"]
    c, d = 4 / 6, n - 1
    want = 0.9 * fdist.cdf(m / (d * c), d, 6.0) + 0.1 * fdist.cdf(m / (d * 100.0), d, nsf.NU_OUT)
    got = nsf._mc_pit(chs, THETA, 6.0, 0.1, 100.0, 0.0, False, lp, rng, 4000)
    assert np.max(np.abs(got - want)) < 4 * 0.5 / np.sqrt(4000)


@pytest.mark.slow
def test_fit_recovers_the_white_spread():
    """On stars drawn with their own white levels (τ_W = 0.4), the fit with ``white_spread`` recovers τ_W within a
    few errors, each star's posterior ω follows its true one, and the held-out log-density PIT is uniform."""
    rng = np.random.default_rng(6)
    truth = {**THETA}
    fitted = nsf.simulate(stars(rng, 300, n=60), truth, 12.0, 0.02, 300.0, rng, tau_w=0.4)
    out = nsf.fit(fitted, truth, nu0=8.0, white_spread=True, tau0=0.2)
    assert out["converged"]
    assert abs(out["tau_w"] - 0.4) < 4 * out["errors"]["tau_w"], (out["tau_w"], out["errors"]["tau_w"])
    for k in ("s", "j", "kappa_w", "kappa_e1"):
        assert abs(out["theta"][k] - truth[k]) < 4 * out["errors"][k], k
    true_om = np.array([s["omega"] for s in fitted])
    assert np.corrcoef(np.log(out["star_omega"]), np.log(true_om))[0, 1] > 0.5
    held = nsf.simulate(stars(rng, 300, n=60), truth, 12.0, 0.02, 300.0, rng, tau_w=0.4)
    ev = nsf.evaluate(held, out["theta"], out["nu"], out["w"], out["c_out"], rng, tau_w=out["tau_w"], draws=300)
    assert ev["ks"] < ev["ks_critical_5pc"] * 1.5


def _with_window(rng, ss, share=0.3):
    """Each star's epochs marked in the fainter AF window at random (one star with none), y offset there."""
    out = []
    for i, s in enumerate(ss):
        win = (rng.random(len(s["t"])) < share).astype(np.int8) if i else np.zeros(len(s["t"]), np.int8)
        out.append({**s, "window": win})
    return out


def test_the_window_column_is_integrated_flat():
    """v2: a star's log p is blind to an offset on its fainter window's epochs, equals the dense restricted
    likelihood with X = [1, g] (d = n − 2), and is v1's for a star with one window class only."""
    from scipy.linalg import null_space
    rng = np.random.default_rng(10)
    ss = _with_window(rng, nsf.simulate(stars(rng, 3), THETA, 6.0, 1e-9, 100.0, rng))
    nu = 6.0
    x = nsf._x_of(THETA, nsf.FREE, nu, 1e-6, 100.0)

    def lp(stars_):
        _, _, rows = nsf._pass(x, nsf.FREE, nsf.chunks(stars_), False, per_star=True)
        out = np.empty(len(stars_))
        for row in rows:
            out[row["index"]] = row["lp"]
        return out
    base = lp(ss)
    shifted = [{**s, "y": s["y"] + 4e-3 * (s["window"] > 0)} for s in ss]
    assert lp(shifted) == pytest.approx(base, abs=1e-8)
    s = ss[1]
    n = len(s["t"])
    S = nsf._cov(THETA, nsf.Chunk([s], [0]), False)[0][0]
    X = np.column_stack([np.ones(n), (s["window"] > 0).astype(float)])
    K = null_space(X.T)                                   # the contrasts: KᵀX = 0, KᵀK = I
    want = (multivariate_t(loc=np.zeros(n - 2), shape=(nu - 2) / nu * K.T @ S @ K, df=nu).logpdf(K.T @ s["y"])
            - 0.5 * np.linalg.slogdet(X.T @ X)[1])
    assert base[1] == pytest.approx(want, abs=1e-5)
    plain = {k: v for k, v in ss[0].items() if k != "window"}
    assert lp([plain])[0] == pytest.approx(base[0], abs=1e-10)


def test_gradient_with_the_window_column_matches_differences():
    rng = np.random.default_rng(11)
    ss = _with_window(rng, nsf.simulate(stars(rng, 8), THETA, 6.0, 0.1, 100.0, rng))
    chs = nsf.chunks(ss, size=4)
    x = nsf._x_of(THETA, nsf.FREE, 6.0, 0.1, 100.0) + rng.normal(0, 0.05, len(nsf.FREE) + 3)
    f, g = nsf._pass(x, nsf.FREE, chs, False)
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, nsf.FREE, chs, False)[0] - nsf._pass(xm, nsf.FREE, chs, False)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (i, g[i], num)


def test_saturation_shape_is_zero_below_r0_and_rises_to_one():
    """v3: f = max(0, 1 − (r₀/r)²) with r the relative error over the star's median."""
    sigma = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.465, 2.93, 100.0]) * 1e-3
    f, r = nsf.saturation_shape(np.zeros(8), sigma)
    assert r[:5] == pytest.approx(1.0) and f[:6] == pytest.approx(0.0, abs=1e-12)
    assert f[6] == pytest.approx(0.75) and 0.99 < f[7] < 1


def test_the_saturation_column_is_integrated_flat_beside_the_window():
    """v3: a star's log p is blind to any amplitude of its saturation shape, equals the dense restricted likelihood
    with X = [1, g, f] (d = n − 3), and a star whose shape never rises has none."""
    from scipy.linalg import null_space
    rng = np.random.default_rng(12)
    ss = _with_window(rng, nsf.simulate(stars(rng, 3), THETA, 6.0, 1e-9, 100.0, rng))
    ss = [{**s, "saturation": nsf.saturation_shape(np.zeros(len(s["t"])), s["sigma"])[0] * (i > 0)}
          for i, s in enumerate(ss)]
    nu = 6.0
    x = nsf._x_of(THETA, nsf.FREE, nu, 1e-6, 100.0)

    def lp(stars_):
        _, _, rows = nsf._pass(x, nsf.FREE, nsf.chunks(stars_), False, per_star=True)
        out, p = np.empty(len(stars_)), np.empty(len(stars_))
        for row in rows:
            out[row["index"]], p[row["index"]] = row["lp"], row["p"]
        return out, p
    base, p = lp(ss)
    assert p.tolist() == [1.0, 3.0, 3.0]
    shifted = [{**s, "y": s["y"] + 5e-3 * s["saturation"]} for s in ss]
    assert lp(shifted)[0] == pytest.approx(base, abs=1e-8)
    s = ss[2]
    n = len(s["t"])
    S = nsf._cov(THETA, nsf.Chunk([s], [0]), False)[0][0]
    X = np.column_stack([np.ones(n), (s["window"] > 0).astype(float), s["saturation"]])
    K = null_space(X.T)
    want = (multivariate_t(loc=np.zeros(n - 3), shape=(nu - 2) / nu * K.T @ S @ K, df=nu).logpdf(K.T @ s["y"])
            - 0.5 * np.linalg.slogdet(X.T @ X)[1])
    assert base[2] == pytest.approx(want, abs=1e-5)
    assert nsf._columns_corrected(shifted[2]) == pytest.approx(nsf._columns_corrected(s), abs=1e-12)


def test_gradient_with_the_saturation_column_matches_differences():
    rng = np.random.default_rng(13)
    ss = _with_window(rng, nsf.simulate(stars(rng, 8), THETA, 6.0, 0.1, 100.0, rng))
    ss = [{**s, "saturation": nsf.saturation_shape(np.zeros(len(s["t"])), s["sigma"])[0]} for s in ss]
    chs = nsf.chunks(ss, size=4)
    x = nsf._x_of(THETA, nsf.FREE, 6.0, 0.1, 100.0) + rng.normal(0, 0.05, len(nsf.FREE) + 3)
    f, g = nsf._pass(x, nsf.FREE, chs, False)
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, nsf.FREE, chs, False)[0] - nsf._pass(xm, nsf.FREE, chs, False)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (i, g[i], num)


def test_the_drifts_constant_is_taken_out_and_log_p_is_unchanged():
    """Each star's drift kernel is centred on its span: S's largest entries fall to the correlated terms' scale, and
    every star's log p equals the uncentred covariance's (a constant drops out of the restricted likelihood)."""
    rng = np.random.default_rng(14)
    ss = nsf.simulate(stars(rng, 4), THETA, 6.0, 1e-9, 100.0, rng)
    big = {**THETA, "drift": 1e-7}                         # a drift constant of ~0.1 in relative flux²
    th = nsf._complete(big, False, 6.0)
    for ch in nsf.chunks(ss):
        S, _ = nsf._cov(th, ch, False)
        assert np.max(np.abs(S * ch.vv)) < 1e-3
        flat = np.exp(-ch.tau / ik.DRIFT_MEMORY)
        S0 = S + th["drift"] * ik.DRIFT_MEMORY * (flat - ch.ed) * ch.vv
        lp = [nsf.star_loglike(*nsf._restricted(M, ch.X, ch.y, ch.unused)[1::3][:1],
                               nsf._restricted(M, ch.X, ch.y, ch.unused)[4], ch.n - ch.p, 6.0, 0.0, 100.0)[0]
              for M in (S, S0)]
        assert lp[0] == pytest.approx(lp[1], rel=1e-7, abs=1e-6)


def test_a_column_that_adds_nothing_is_left_out():
    """v3: a star whose one fainter-window epoch is also its one saturated epoch (f ∝ g) keeps the window column
    only (p = 2), and its projection is finite."""
    rng = np.random.default_rng(15)
    s = nsf.simulate(stars(rng, 1), THETA, 6.0, 1e-9, 100.0, rng)[0]
    n = len(s["t"])
    win, sat = np.zeros(n, np.int8), np.zeros(n)
    win[5], sat[5] = 1, 0.4
    s = {**s, "window": win, "saturation": sat}
    ch = nsf.Chunk([s], [0])
    assert ch.p[0] == 2.0 and ch.unused[0].tolist() == [False, False, True]
    (_, Pi, beta, m, d), = nsf.projections([s], THETA, 6.0)
    assert np.isfinite(Pi).all() and np.isfinite(m) and d == n - 2


def _saturated(rng, k=8):
    """Stars with a window and a saturation shape, drawn under v4's θ (K_sat on)."""
    ss = stars(rng, k)
    for s in ss:
        s["sigma"] = s["sigma"] * np.where(rng.random(len(s["t"])) < 0.3, rng.uniform(1.5, 3.0, len(s["t"])), 1.0)
        s["saturation"] = nsf.saturation_shape(np.zeros(len(s["t"])), s["sigma"])[0]
    return _with_window(rng, nsf.simulate(ss, THETA_V4, 6.0, 0.1, 100.0, rng))


THETA_V4 = {**THETA, "kappa_s": 1.5e-3, "ell_s": 1.2}


def test_the_saturation_kernel_is_kappa_s_f_f_exp():
    """v4: S gains κ_s² f_i f_j e^{−|t_i − t_j|/ℓ_s} over v3's, and nothing with κ_s = 0."""
    rng = np.random.default_rng(21)
    s = _saturated(rng, 1)[0]
    ch = nsf.Chunk([s], [0])
    n = len(s["t"])
    v3 = nsf._cov(THETA, ch, False)[0][0, :n, :n]
    v4 = nsf._cov(THETA_V4, ch, False)[0][0, :n, :n]
    f, t = s["saturation"], s["t"]
    want = THETA_V4["kappa_s"] ** 2 * np.outer(f, f) * np.exp(-np.abs(t[:, None] - t[None, :]) / THETA_V4["ell_s"])
    assert np.abs(want).max() > 0 and v4 - v3 == pytest.approx(want, abs=1e-15)
    assert nsf._cov({**THETA_V4, "kappa_s": 0.0}, ch, False)[0] == pytest.approx(nsf._cov(THETA, ch, False)[0],
                                                                                 abs=0)


def test_v4_with_kappa_s_zero_is_v3():
    """κ_s = 0: every star's log p and v3's gradient are v3's, held-out reads too."""
    rng = np.random.default_rng(22)
    ss = _saturated(rng)
    names4 = nsf.FREE + nsf.FREE_S
    x3 = nsf._x_of(THETA, nsf.FREE, 6.0, 0.1, 100.0)
    x4 = nsf._x_of({**THETA, "kappa_s": 1e-300, "ell_s": 1.0}, names4, 6.0, 0.1, 100.0)
    f3, g3 = nsf._pass(x3, nsf.FREE, nsf.chunks(ss), False)
    f4, g4 = nsf._pass(x4, names4, nsf.chunks(ss), False)
    assert f4 == pytest.approx(f3, rel=1e-12)
    p = len(nsf.FREE)
    assert g4[:p] == pytest.approx(g3[:p], rel=1e-9) and g4[-3:] == pytest.approx(g3[-3:], rel=1e-6, abs=1e-8)
    e3 = nsf.evaluate(ss, THETA, 6.0, 0.1, 100.0, np.random.default_rng(1))
    e4 = nsf.evaluate(ss, {**THETA, "kappa_s": 0.0, "ell_s": 1.0}, 6.0, 0.1, 100.0, np.random.default_rng(1))
    assert e4["loglike"] == pytest.approx(e3["loglike"]) and e4["by_lag"] == e3["by_lag"]


def test_gradient_with_the_saturation_kernel_matches_differences():
    rng = np.random.default_rng(23)
    ss = _saturated(rng)
    names = nsf.FREE + nsf.FREE_S
    chs = nsf.chunks(ss, size=4)
    x = nsf._x_of(THETA_V4, names, 6.0, 0.1, 100.0) + rng.normal(0, 0.05, len(names) + 3)
    f, g = nsf._pass(x, names, chs, False)
    assert g[len(nsf.FREE)] != 0 and g[len(nsf.FREE) + 1] != 0
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, names, chs, False)[0] - nsf._pass(xm, names, chs, False)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (i, g[i], num)


def test_the_extra_pairs_variance_is_the_kernels():
    """The held-out pairs' extra part reads back each pair's epochs exactly (two epochs at one time included): it is
    K_ii + K_jj − 2 K_ij of S's K_sat, against the epochs found by brute force."""
    rng = np.random.default_rng(24)
    s = _saturated(rng, 1)[0]
    s["t"][5] = s["t"][4]
    a, b = nsf._pair_indices(s, np.random.default_rng(3), 40)
    Kx = nsf._extra_kernel(s, THETA_V4)
    V = Kx[a, a] + Kx[b, b] - 2 * Kx[a, b]
    f, t, k = s["saturation"], s["t"], THETA_V4
    K = k["kappa_s"] ** 2 * np.outer(f, f) * np.exp(-np.abs(t[:, None] - t[None, :]) / k["ell_s"])
    want = [K[i, i] + K[j, j] - 2 * K[i, j] for i, j in _pair_epochs(s, 3)]
    assert np.max(V) > 0 and V == pytest.approx(want, abs=1e-15)


def _pair_epochs(s, seed):
    """The epochs of the pairs ``star_pairs_v3`` draws from ``seed``, by brute force (y a one-hot of each epoch)."""
    from gaia_asteroseismology.star_inference import noise_parts as npt
    n = len(s["t"])
    D = np.array([npt.star_pairs_v3(s["t"], np.eye(n)[e], s["sigma"], np.random.default_rng(seed), per_bin=40,
                                    fov=s["fov"])["d"] for e in range(n)])
    return [(int(np.flatnonzero(c == -1)[0]), int(np.flatnonzero(c == 1)[0])) for c in D.T]


def test_held_quantities_stay_at_their_start():
    """``held``: every quantity but κ_W and ℓ_W kept at the start (no errors); those two move."""
    rng = np.random.default_rng(25)
    ss = _saturated(rng, 30)
    start = {**THETA_V4, "kappa_w": 2e-4, "ell_w": 8.0}
    labels = list(nsf.FREE + nsf.FREE_S) + ["nu", "w", "c_out"]
    held = tuple(k for k in labels if k not in ("kappa_w", "ell_w"))
    out = nsf.fit(ss, start, nu0=6.0, w0=0.1, c0=100.0, sat_kernel=True, held=held, maxiter=50)
    for k in nsf.FREE + nsf.FREE_S:
        if k not in ("kappa_w", "ell_w"):
            assert out["theta"][k] == pytest.approx(start[k], rel=1e-9), k
    assert out["nu"] == pytest.approx(6.0) and out["w"] == pytest.approx(0.1) and out["c_out"] == pytest.approx(100.0)
    assert out["theta"]["kappa_w"] != pytest.approx(2e-4, rel=1e-3) and out["errors"]["s"] is None
    assert out["errors"]["kappa_w"] is not None and out["held"] == list(held)


THETA_V5 = {**THETA, "kappa_v": 4e-4, "kappa_d": 3e-4, "kappa_df": 5e-4, "ell_d": 1.5, "tau_psi": 3e-4,
            "slope_w": 1.6}
NAMES_V5 = nsf.FREE + nsf.V5_TERMS


def _v5_stars(rng, k=8, theta=THETA_V5):
    """Stars with visits days apart (passages of 2–3 transits), scan angles and colours, drawn under ``theta``."""
    out = []
    for _ in range(k):
        groups = np.sort(rng.uniform(1670, 3600, int(rng.integers(12, 20))))
        t = np.concatenate([g + np.array([0.0, 0.074, 0.25])[: int(rng.integers(1, 4))] for g in groups])
        t = np.sort(np.r_[t, groups[:4] + 1.3])                         # some passages a day apart
        fov = np.where(rng.random(t.size) < 0.5, 1, 2)
        psi = np.mod(0.3 * t / 63.0 + rng.normal(0, 0.02, t.size), np.pi)
        out.append({"t": t, "sigma": 8e-4 * rng.uniform(0.8, 1.2, t.size), "fov": fov, "y": np.zeros(t.size),
                    "psi": psi, "bp_rp": float(rng.uniform(0.8, 1.3))})
    return nsf.simulate(out, theta, 6.0, 0.1, 100.0, rng)


def test_v5_terms_are_their_kernels():
    """v5: S gains κ_v² 1[same visit] + (κ_d² + κ_df² 1[same field]) e^{−τ/ℓ_d} + τ_ψ² ΦΦᵀ (Φ the cos/sin 2kψ columns
    per field, as the giants' stage's) over v3's, and the weeks term is scaled by γ^{2(c − c₀)}."""
    from gaia_asteroseismology.star_inference.object_nuisance import scan_harmonics
    rng = np.random.default_rng(31)
    s = _v5_stars(rng, 1)[0]
    ch = nsf.Chunk([s], [0])
    n = len(s["t"])
    t, fov = s["t"], s["fov"]
    tau = np.abs(t[:, None] - t[None, :])
    same = fov[:, None] == fov[None, :]
    vis = np.r_[0, np.cumsum(np.diff(t) >= nsf.VISIT_GAP)]
    Phi = scan_harmonics(np.zeros(n, np.int64), fov, s["psi"], 1.0, nsf.PSI_HARMONICS).X
    q = THETA_V5["slope_w"] ** (2 * (s["bp_rp"] - nsf.COLOUR_REF))
    want = (THETA_V5["kappa_v"] ** 2 * (vis[:, None] == vis[None, :])
            + (THETA_V5["kappa_d"] ** 2 + THETA_V5["kappa_df"] ** 2 * same) * np.exp(-tau / THETA_V5["ell_d"])
            + THETA_V5["tau_psi"] ** 2 * Phi @ Phi.T + (q - 1) * THETA["kappa_w"] ** 2 * np.exp(-tau / THETA["ell_w"]))
    got = nsf._cov(THETA_V5, ch, False)[0][0, :n, :n] - nsf._cov(THETA, ch, False)[0][0, :n, :n]
    assert got == pytest.approx(want, abs=1e-15)


def test_v5_at_its_floor_is_v3():
    """Every v5 term at zero (γ = 1): each star's log p and v3's gradient are v3's."""
    ss = _v5_stars(np.random.default_rng(32))
    x3 = nsf._x_of(THETA, nsf.FREE, 6.0, 0.1, 100.0)
    floor = {**THETA, **{k: 1e-300 for k in nsf.V5_TERMS}, "ell_d": 1.0, "slope_w": 1.0}
    x5 = nsf._x_of(floor, NAMES_V5, 6.0, 0.1, 100.0)
    f3, g3 = nsf._pass(x3, nsf.FREE, nsf.chunks(ss), False)
    f5, g5 = nsf._pass(x5, NAMES_V5, nsf.chunks(ss), False)
    p = len(nsf.FREE)
    assert f5 == pytest.approx(f3, rel=1e-12) and g5[:p] == pytest.approx(g3[:p], rel=1e-9)


def test_gradient_with_the_v5_terms_matches_differences():
    rng = np.random.default_rng(33)
    ss = _v5_stars(rng)
    chs = nsf.chunks(ss, size=4)
    x = nsf._x_of(THETA_V5, NAMES_V5, 6.0, 0.1, 100.0) + rng.normal(0, 0.05, len(NAMES_V5) + 3)
    f, g = nsf._pass(x, NAMES_V5, chs, False)
    for i in range(x.size):
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        num = (nsf._pass(xp, NAMES_V5, chs, False)[0] - nsf._pass(xm, NAMES_V5, chs, False)[0]) / (2 * h)
        assert g[i] == pytest.approx(num, rel=1e-3, abs=1e-3), (NAMES_V5 + ("nu", "w", "c"))[i]


def test_the_psi_term_needs_scan_angles_and_arms_are_checked():
    ss = _v5_stars(np.random.default_rng(34), 3)
    for s in ss:
        s.pop("psi")
    with pytest.raises(ValueError, match="scan angles"):
        nsf._pass(nsf._x_of(THETA_V5, NAMES_V5, 6.0, 0.1, 100.0), NAMES_V5, nsf.chunks(ss), False)
    with pytest.raises(ValueError, match="arm"):
        nsf.fit(ss, THETA, arm="weeks")


def test_v5_held_out_pairs_and_the_psi_split():
    """The held-out pairs' variance carries the v5 terms at the pairs' own epochs (the star's own κ_W(c)), and the ψ
    split counts pairs ≥ 60 d apart by |Δψ|."""
    from gaia_asteroseismology.star_inference import noise_parts as npt
    rng = np.random.default_rng(35)
    ss = _v5_stars(rng, 6)
    out = nsf.evaluate(ss, THETA_V5, 6.0, 0.1, 100.0, np.random.default_rng(4))
    sp = out["psi_split"]
    assert sp["matched_pairs"] + sp["crossed_pairs"] > 0 and sp["min_lag"] == 60.0
    s = ss[0]
    a, b = nsf._pair_indices(s, np.random.default_rng(3), 40)
    assert list(zip(a.tolist(), b.tolist(), strict=True)) == _pair_epochs(s, 3)
    Kx = nsf._extra_kernel(s, THETA_V5)
    full = {**nsf._complete(THETA_V5, False, 6.0), "drift": 0.0}    # the pairs' 2Dτ is the drift's limit only
    P = npt.star_pairs_v3(s["t"], s["y"], s["sigma"], np.random.default_rng(3), per_bin=40, fov=s["fov"])
    S = nsf._cov(full, nsf.Chunk([s], [0]), False)[0][0, :len(s["t"]), :len(s["t"])]
    dense = S[a, a] + S[b, b] - 2 * S[a, b]
    kw = THETA["kappa_w"] * THETA_V5["slope_w"] ** (s["bp_rp"] - nsf.COLOUR_REF)
    pairs = npt.pair_variance({**full, "kappa_w": kw}, P) + Kx[a, a] + Kx[b, b] - 2 * Kx[a, b]
    assert pairs == pytest.approx(dense, rel=1e-9)


def test_fit_with_an_arm_frees_its_terms():
    ss = _v5_stars(np.random.default_rng(36), 20)
    out = nsf.fit(ss, THETA, nu0=6.0, w0=0.1, c0=100.0, arm="visit", maxiter=30, errors=False)
    assert out["arm"] == "visit" and "kappa_v" in out["free"] and "kappa_d" not in out["free"]
    assert out["theta"]["kappa_v"] > 0 and "tau_psi" not in out["theta"]
    assert nsf.names_for(out["theta"], False) == nsf.FREE + ("kappa_v",)
