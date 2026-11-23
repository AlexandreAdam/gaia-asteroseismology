"""``validation.population_budget``: padding adds no information; the budget model's Fisher matrix matches a numerical
second derivative of its log-likelihood; σ scales as 1/√N and the tolerance follows."""
import numpy as np
import pytest

from gaia_asteroseismology.validation import population_budget as pb


@pytest.mark.slow
def test_padding_adds_no_information():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 2000, 40))
    sig = np.full(40, 0.003)
    theta = (0.05, 0.004, 0.5, 1.0, 0.01)
    c1 = pb.star_c_y(t, sig, theta)
    c2 = pb.star_c_y(np.r_[t, t[-1] + 1e4], np.r_[sig, 1e6], theta)      # one more, useless row
    assert np.allclose(c1, c2, rtol=1e-6)


def test_budget_fisher_matches_a_numerical_hessian():
    m = pb.BudgetModel()
    c_y = np.array([[0.01, 0.002], [0.002, 0.004]])
    ell, tau, yhat = 3.2, np.log10(3900.0), np.array([0.3, -0.2])

    def loglike(lam):
        a1, b1, c1, a2, b2, c2, ls1, ls2 = lam
        mm = pb.BudgetModel(b=(b1, c1, b2, c2), scatter=(np.exp(ls1), np.exp(ls2)))
        B = np.array([[b1, c1], [b2, c2]])
        S = np.array([[mm.sigma_l**2, mm.rho_lt * mm.sigma_l * mm.sigma_t],
                      [mm.rho_lt * mm.sigma_l * mm.sigma_t, mm.sigma_t**2]])
        V = c_y + np.diag(np.exp(2 * np.array([ls1, ls2]))) + B @ S @ B.T
        mu = np.array([a1, a2]) + B @ np.array([ell - pb.ELL0, tau - pb.TAU0])
        r = yhat - mu
        return -0.5 * (r @ np.linalg.solve(V, r) + np.log(np.linalg.det(V)))

    lam0 = np.array([0.0, *m.b[:2], 0.0, *m.b[2:], np.log(m.scatter[0]), np.log(m.scatter[1])])
    lam0[[1, 2, 4, 5]] = m.b
    # the Fisher matrix is the expected negative Hessian: average it over draws of ŷ
    F = m.star_fisher(c_y, ell, tau)
    rng = np.random.default_rng(0)
    H = np.zeros((8, 8))
    h = 1e-4
    draws = 400
    B = np.array([[m.b[0], m.b[1]], [m.b[2], m.b[3]]])
    S = np.array([[m.sigma_l**2, m.rho_lt * m.sigma_l * m.sigma_t], [m.rho_lt * m.sigma_l * m.sigma_t, m.sigma_t**2]])
    V = c_y + np.diag(np.array(m.scatter) ** 2) + B @ S @ B.T
    mu = B @ np.array([ell - pb.ELL0, tau - pb.TAU0])
    for _ in range(draws):
        yhat = rng.multivariate_normal(mu, V)
        for i in range(8):
            for j in range(i, 8):
                e_i, e_j = np.eye(8)[i] * h, np.eye(8)[j] * h
                d = (loglike(lam0 + e_i + e_j) - loglike(lam0 + e_i - e_j) - loglike(lam0 - e_i + e_j)
                     + loglike(lam0 - e_i - e_j)) / (4 * h * h)
                H[i, j] = H[j, i] = H[i, j] - d / draws if i != j else H[i, j] - d / draws
    assert np.allclose(H, F, atol=0.15 * np.abs(F).max())


def test_sigma_scales_as_one_over_root_n():
    F = np.diag(np.arange(1.0, 9.0))
    a, b = pb.budget(F, 1e4), pb.budget(F, 1e6)
    assert np.isclose(a["b1"]["sigma"] / b["b1"]["sigma"], 10.0)
    assert np.isclose(b["b1"]["tolerance"], 0.1 * np.sqrt(2.0 / 1e6))
