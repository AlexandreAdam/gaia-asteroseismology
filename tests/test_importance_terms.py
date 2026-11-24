"""The importance-sampled term (``amortized.importance_terms``): exact on a Gaussian likelihood whose integral is known,
for both proposals, its standard error honest, and the z ↔ θ map the grid's."""
import numpy as np
from scipy.stats import multivariate_normal

from gaia_asteroseismology.amortized import importance_terms as it

BOX = it.Box.of((-2.5, -0.5), (0.1, 1.1), (1.0, 100.0))
MU = np.array([-1.5, 0.6, 1.0, 0.4])
COV = np.diag([0.02, 0.05, 0.1, 0.05]) ** 2


class FakeEvaluator:
    """log L(θ) a Gaussian in z (through the map), so ∫ L π p dz is a Gaussian integral."""

    def likelihoods(self, theta):
        z = it.z_of_theta(*theta.T)
        ll = multivariate_normal(MU, COV).logpdf(z)
        return ll, np.zeros(len(z)), np.zeros(len(z))


def density(ox):
    """A population density in (x, u): N(x; MU_x + ox, 0.05²) N(u; MU_u, 0.1²)."""
    return lambda x, u: (multivariate_normal(MU[0] + ox, 0.05**2).logpdf(x)
                         + multivariate_normal(MU[1], 0.1**2).logpdf(u))


def truth(ox):
    """∫ N(z; MU, COV) π(q, s) p(x, u) dz = π · N(MU_x; MU_x + ox, 0.02² + 0.05²) N(MU_u; MU_u, 0.05² + 0.1²)."""
    log_pi = -np.log((BOX.hi[2] - BOX.lo[2]) * (BOX.hi[3] - BOX.lo[3]))
    return (log_pi + multivariate_normal(MU[0] + ox, 0.02**2 + 0.05**2).logpdf(MU[0])
            + multivariate_normal(MU[1], 0.05**2 + 0.1**2).logpdf(MU[1]))


def test_z_and_theta_round_trip():
    z = np.array([[-1.5, 0.6, 1.2, 0.3], [-2.0, 0.9, 0.5, 1.0]])
    assert np.allclose(it.z_of_theta(*it.theta_of_z(z).T), z)


def test_head_proposal_recovers_the_integral():
    rng = np.random.default_rng(1)
    head = rng.multivariate_normal(MU + 0.01, COV * 1.5, 256)            # a slightly wrong, wider head
    prop = it.head_proposal(head, BOX)
    r = it.estimate(FakeEvaluator(), prop, BOX, 8192, [density(o) for o in (-0.05, 0.0, 0.05)], rng)
    exact = np.array([truth(o) for o in (-0.05, 0.0, 0.05)])
    assert np.all(np.abs(r.terms - exact) < 4 * r.se + 1e-3) and np.all(r.se < 0.05)
    assert r.ess > 500 and r.k_hat < 0.7


def test_hybrid_proposal_recovers_the_integral():
    rng = np.random.default_rng(2)

    class Grid:                                                           # 20 × 20 cells around the peak
        xe, ue = np.linspace(-1.62, -1.38, 21), np.linspace(0.3, 0.9, 21)
        X, U = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ue[:-1] + ue[1:]) / 2, indexing="ij")
        x_lo, x_hi = np.repeat(xe[:-1], 20), np.repeat(xe[1:], 20)
        u_lo, u_hi = np.tile(ue[:-1], 20), np.tile(ue[1:], 20)
        log_mass = multivariate_normal(MU[:2], COV[:2, :2]).logpdf(np.stack([X.ravel(), U.ravel()], -1))
    head = rng.multivariate_normal(MU, COV, 256)
    prop = it.hybrid_proposal(Grid, head, BOX)
    r = it.estimate(FakeEvaluator(), prop, BOX, 8192, [density(0.0)], rng)
    assert abs(r.terms[0] - truth(0.0)) < 4 * r.se[0] + 1e-3


def test_seeds_from_a_two_mode_head():
    rng = np.random.default_rng(3)
    z = np.concatenate([rng.normal([-1.5, 0.6, 1, 0.4], 0.01, (200, 4)), rng.normal([-1.2, 0.6, 1, 0.4], 0.01, (60, 4))])
    seeds = it.head_seeds(z, n_seeds=2, separation=0.1)
    assert np.allclose(sorted(seeds), [-1.5, -1.2], atol=0.03)

