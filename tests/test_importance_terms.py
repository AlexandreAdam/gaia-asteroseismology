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



def test_tilted_kernels_are_the_kernels_times_the_gaussian():
    rng = np.random.default_rng(4)
    k = it.Kernels.on(rng.multivariate_normal(MU, COV * 4, 50))
    mean, cov = np.array([-1.45, -2.1]), np.diag([0.01, 0.005]) ** 2
    t = k.tilted(it.XD, mean, cov)
    z = rng.multivariate_normal(MU, COV * 4, 200)
    target = k.log_density(z) + multivariate_normal(mean, cov).logpdf(z @ it.XD.T)
    diff = t.log_density(z) - target
    assert np.ptp(diff) < 1e-8                                     # equal up to the normalisation
    draws = t.sample(20000, rng) @ it.XD.T                         # and its draws sit near the population
    assert np.all(np.abs(np.median(draws, 0) - mean) < 3 * np.sqrt(np.diag(cov)))


def test_the_population_informed_proposal_is_exact_and_more_efficient_where_the_population_is_narrow():
    """A broad interim posterior (the head) and a narrow population density: both proposals estimate the same terms,
    the tilted one with a smaller standard error (Essick & Farr 2022's point)."""
    rng = np.random.default_rng(5)
    wide = np.diag([0.2, 0.2, 0.1, 0.05]) ** 2
    mu, sx, su = MU.copy(), 0.01, 0.01

    class Broad(FakeEvaluator):
        def likelihoods(self, theta):
            z = it.z_of_theta(*theta.T)
            return multivariate_normal(mu, wide).logpdf(z), np.zeros(len(z)), np.zeros(len(z))

    def narrow(x, u):
        return multivariate_normal(mu[0], sx**2).logpdf(x) + multivariate_normal(mu[1], su**2).logpdf(u)

    head = rng.multivariate_normal(mu, wide, 512)
    d_mean = np.array([mu[0], mu[0] - mu[1]])
    d_cov = np.array([[sx**2, sx**2], [sx**2, sx**2 + su**2]])      # (x, x − u) of independent x and u
    plain = it.estimate(Broad(), it.head_proposal(head, BOX), BOX, 4096, [narrow], rng)
    pop = it.estimate(Broad(), it.population_proposal(head, BOX, d_mean, d_cov), BOX, 4096, [narrow], rng)
    log_pi = -np.log((BOX.hi[2] - BOX.lo[2]) * (BOX.hi[3] - BOX.lo[3]))
    exact = (log_pi + multivariate_normal(mu[0], 0.2**2 + sx**2).logpdf(mu[0])
             + multivariate_normal(mu[1], 0.2**2 + su**2).logpdf(mu[1]))
    assert abs(pop.terms[0] - exact) < 4 * pop.se[0] + 1e-3
    assert pop.se[0] < plain.se[0] / 3
