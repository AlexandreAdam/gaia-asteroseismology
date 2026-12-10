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
    """S is ``instrument_kernel``'s C_noise + the field column for each star (no mean column), the padding the
    identity."""
    rng = np.random.default_rng(1)
    ss = nsf.simulate(stars(rng, 3), THETA, 6.0, 1e-9, 100.0, rng)
    ch = nsf.Chunk(ss, [0, 1, 2])
    S, _ = nsf._cov(THETA, ch, False)
    for a, s in enumerate(ss):
        k = len(s["t"])
        X = ik.epoch_inputs(s["t"], s["sigma"], s["fov"])
        terms = tuple(x for x in ik.TERMS if x != "large")
        want = ik.dense_noise(THETA, X, s["sigma"], s["fov"], terms) - ik.MEAN_PRIOR ** 2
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
