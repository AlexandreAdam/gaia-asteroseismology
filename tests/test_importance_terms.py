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


def test_the_population_weighted_ess_is_one_over_se_squared_plus_one_over_k():
    """ESS_Λ, the weights times p_Λ (Talbot & Golomb 2023; A51), equals 1/(se² + 1/K), and a narrow population leaves
    far fewer effective draws than the interim ESS counts."""
    from gaia_asteroseismology.amortized import importance_terms as it

    class Flat:
        def likelihoods(self, theta):
            return np.zeros(len(theta)), None, None
    box = it.Box.of((-2.0, -1.0), (0.2, 1.2), (1.0, 100.0))
    dens = [lambda x, u, c=c: -0.5 * ((x - c) / 0.05) ** 2 for c in (-1.5, -1.3)]
    r = it.estimate(Flat(), it.Uniform(box), box, 4000, dens, np.random.default_rng(0))
    assert np.allclose(r.ess_population, 1 / (r.se**2 + 1 / 4000), rtol=1e-3)     # se: the variance over K − 1
    assert np.all(r.ess_population < r.ess / 4)


def test_tempering_from_seed_draws_recovers_the_terms():
    """``tempered_terms`` with a stand-in evaluator whose likelihood is a Gaussian in z (well inside the box): the
    pilot's term and a shifted density's are exact in closed form, N(m_xu; μ, C_xu + S) / (box width in q and s); the
    seed draws (a Gaussian off by several widths in x, as a missed network) are corrected."""
    from gaia_asteroseismology.star_inference.star_stage import U_RANGE
    box = it.Box.of((-3.0, np.log10(0.5)), U_RANGE, (2.0, 200.0))
    m = np.array([-1.3, 0.75, 1.3, 0.5])
    c = np.diag([0.03, 0.05, 0.1, 0.1]) ** 2

    class Stand:
        def likelihoods(self, theta):
            z = it.z_of_theta(theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3])
            d = z - m
            return (-0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(c), d)
                    - 0.5 * np.linalg.slogdet(2 * np.pi * c)[1],)

    def gauss2(mu, s):
        return lambda x, u: (-0.5 * (((x - mu[0]) / s[0]) ** 2 + ((u - mu[1]) / s[1]) ** 2)
                             - np.log(2 * np.pi * s[0] * s[1]))
    pilot_mu, s = np.array([-1.28, 0.74]), np.array([0.05, 0.05])
    shifted = np.array([-1.33, 0.78])
    log_w = -np.log((box.hi[2] - box.lo[2]) * (box.hi[3] - box.lo[3]))

    def exact(mu):
        v = c[:2, :2] + np.diag(s**2)
        d = m[:2] - mu
        return log_w - 0.5 * d @ np.linalg.inv(v) @ d - 0.5 * np.linalg.slogdet(2 * np.pi * v)[1]
    rng = np.random.default_rng(0)
    seed_mean = m + np.array([0.3, 0.0, 0.0, 0.0])                       # ten widths off in x
    zs = rng.multivariate_normal(seed_mean, 4 * c, 1024)
    lq = -0.5 * np.einsum("ij,jk,ik->i", zs - seed_mean, np.linalg.inv(4 * c), zs - seed_mean) \
        - 0.5 * np.linalg.slogdet(2 * np.pi * 4 * c)[1]
    out = [it.tempered_terms(Stand(), zs, lq, box, [gauss2(pilot_mu, s), gauss2(shifted, s)], gauss2(pilot_mu, s),
                             np.random.default_rng(r), n=512, rw_moves=10, independent_moves=5) for r in range(4)]
    terms = np.array([o.terms for o in out])
    for j, mu in enumerate((pilot_mu, shifted)):
        assert abs(terms[:, j].mean() - exact(mu)) < 4 * terms[:, j].std(ddof=1) / 2 + 0.05


def test_the_lsp_box_integrates_its_prior_to_one_in_seven_dimensions():
    """With the LSP's box, π is uniform over q, s and the LSP's three coordinates: a likelihood of 1 and a normalised
    p_Λ inside the box give Î = 1 (log 0), and θ carries (σ_L, ν_L, Q_L) = 10^z[4:7]."""
    from gaia_asteroseismology.amortized import importance_terms as it
    from gaia_asteroseismology.star_inference.lsp_marginal import LSPPrior

    class One:
        def likelihoods(self, theta):
            assert theta.shape[1] == 7
            return np.zeros(len(theta)), None

    box = it.Box.of((-2.0, -1.0), (0.5, 1.5), (2.0, 50.0), LSPPrior().box())
    assert box.lo.size == 7
    dens = [lambda x, u: -0.5 * ((x + 1.5) / 0.05) ** 2 - 0.5 * ((u - 1.0) / 0.05) ** 2 - np.log(2 * np.pi * 0.05**2)]
    r = it.estimate(One(), it.Uniform(box), box, 200_000, dens, np.random.default_rng(1))
    assert abs(r.terms[0]) < 4 * r.se[0] + 0.02
    z = it.Uniform(box).sample(5, np.random.default_rng(2))
    assert np.allclose(it.theta_of_z(z)[:, 4:], 10 ** z[:, 4:])
    assert np.allclose(it.theta_of_z(z[:, :4]), it.theta_of_z(z)[:, :4])


def test_k_hat_under_the_population_judges_a_proposal_aimed_at_it():
    """A proposal concentrated where the population is (a guided one) has heavy-tailed weights under the interim prior,
    which it does not aim at, and light ones under the population, which it does: ``k_hat_population`` is the k̂ that
    judges it."""
    from gaia_asteroseismology.amortized import importance_terms as it

    class Flat:
        def likelihoods(self, theta):
            return np.zeros(len(theta)), None, None
    box = it.Box.of((-2.0, -1.0), (0.2, 1.2), (1.0, 100.0))
    dens = [lambda x, u: -0.5 * ((x + 1.5) / 0.05) ** 2]
    rng = np.random.default_rng(1)
    n = 4000
    z = np.column_stack([-1.5 + 0.06 * rng.standard_normal(n)] +
                        [rng.uniform(lo, hi, n) for lo, hi in zip(box.lo[1:], box.hi[1:], strict=True)])
    log_q = (-0.5 * ((z[:, 0] + 1.5) / 0.06) ** 2 - np.log(0.06 * np.sqrt(2 * np.pi))
             - np.sum(np.log(np.asarray(box.hi[1:]) - np.asarray(box.lo[1:]))))
    aimed = it.estimate_from_draws(Flat(), z, log_q, box, dens)
    assert aimed.k_hat > 0.7 and aimed.k_hat_population.shape == (1,) and aimed.k_hat_population[0] < 0.5


def test_conditioned_flag_judges_weights_against_the_population():
    """A proposal as narrow as the population a conditioned head was given (s_d 0.03 dex) against a broad star
    posterior (0.5 dex): the weights L π / q alone are heavy-tailed (k̂ high) by design, while w N(θ; m, s), the
    population fit's integrand near that population, is well behaved (k̂ low) — the flag must read the latter."""
    rng = np.random.default_rng(3)
    m_x, m_d, s_x, s_d = 1.2, 0.5, 0.1, 0.03
    k = 4000
    x = rng.normal(m_x, s_x, k)
    d = rng.normal(m_d, s_d, k)
    z = np.stack([x, x - d], -1)
    log_q = -0.5 * (((x - m_x) / s_x) ** 2 + ((d - m_d) / s_d) ** 2) - np.log(2 * np.pi * s_x * s_d)
    log_l = -0.5 * (((x - m_x) / 0.3) ** 2 + ((d - m_d) / 0.5) ** 2)       # the star alone: broad
    log_w = log_l - log_q
    k_star, ess_star = it.weight_diagnostics(log_w)
    k_pop, ess_pop = it.weight_diagnostics(log_w + it.population_density(m_x, m_d, s_x, s_d)(z[:, 0], z[:, 1]))
    assert k_star > 0.7 > k_pop
    assert ess_pop > 10 * ess_star


def test_population_density_is_normalised_in_x_and_u():
    dens = it.population_density(1.0, 0.4, 0.1, 0.05)
    x, u = np.meshgrid(np.linspace(0.3, 1.7, 401), np.linspace(-0.2, 1.4, 801), indexing="ij")
    area = (1.4 / 400) * (1.6 / 800)
    assert abs(np.exp(dens(x, u)).sum() * area - 1) < 1e-3
