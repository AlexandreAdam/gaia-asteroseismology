"""``star_inference.adaptive_grid`` on analytic likelihoods whose integrals are known: a narrow peak between the coarse
nodes, one hidden behind a broader peak (found only with its seed), a 2-D peak, the 1-D/2-D choice column by column and
the columns' profiles, a peak just inside a column's edge (found by the balance), anisotropic cells, seeds stopped at the
frequency resolution, the carried outputs, one evaluator call per round, the cap (heaviest cells first), the time budget, and the
periodogram's seeds."""
import numpy as np

from gaia_asteroseismology.star_inference import adaptive_grid as ag

X_RANGE, U_RANGE = (-2.0, 0.0), (np.log10(1.2), np.log10(20.0))
DU = U_RANGE[1] - U_RANGE[0]
SQ2PI = np.sqrt(2 * np.pi)


def gauss(x, mu, s, height=0.0):
    return height - 0.5 * ((x - mu) / s) ** 2


def test_a_narrow_peak_between_the_nodes_is_integrated_exactly():
    mu, s = -1.0137, 3e-4                                     # far narrower than the 0.02 dex coarse step
    g = ag.refine(lambda x, u: gauss(x, mu, s), X_RANGE, U_RANGE)
    assert g.representation == "1d" and not g.hit_cap
    assert abs(g.log_evidence - np.log(s * SQ2PI * DU)) < 2e-3
    assert g.n_cells < 400


def test_a_hidden_peak_needs_its_seed():
    mu_n, s_n = -0.3013, 2e-4

    def f(x, u):
        return np.logaddexp(gauss(x, -1.5, 0.05), gauss(x, mu_n, s_n, 5.0))   # 24 broad widths away

    truth = np.log((0.05 * SQ2PI + np.exp(5.0) * s_n * SQ2PI) * DU)
    blind = ag.refine(f, X_RANGE, U_RANGE)
    seeded = ag.refine(f, X_RANGE, U_RANGE, seeds=[np.log10(10 ** mu_n * 1.0001)])
    assert blind.log_evidence < truth - 0.3                  # beyond the refinement's reach, invisible at the nodes
    assert abs(seeded.log_evidence - truth) < 2e-3


def test_a_two_dimensional_peak():
    mx, sx, mu_u, su = -0.7031, 1e-3, 0.613, 0.01

    def f(x, u):
        return gauss(x, mx, sx) + gauss(u, mu_u, su)

    g = ag.refine(f, X_RANGE, U_RANGE)
    assert g.representation == "2d"
    assert abs(g.log_evidence - np.log(2 * np.pi * sx * su)) < 2e-3


def test_a_weak_dependence_on_u_stays_one_dimensional():
    g = ag.refine(lambda x, u: gauss(x, -1.0, 0.01) + 0.1 * u, X_RANGE, U_RANGE)
    assert g.representation == "1d" and np.all(g.u_lo == U_RANGE[0]) and np.all(g.u_hi == U_RANGE[1])
    strong = ag.refine(lambda x, u: gauss(x, -1.0, 0.01) + gauss(u, 0.6, 0.05), X_RANGE, U_RANGE)
    assert strong.representation == "2d"


def test_outputs_are_carried_and_each_round_is_one_call():
    calls = []

    def f(x, u):
        calls.append(x.size)
        return {"log_like": gauss(x, -1.2345, 1e-3), "amplitude": 2 * x}

    g = ag.refine(f, X_RANGE, U_RANGE)
    np.testing.assert_allclose(g.extra["amplitude"], g.x_lo + g.x_hi)    # 2 × the centre, cell by cell
    assert len(calls) == g.n_rounds + 1 and sum(calls) == g.n_evaluations


def test_the_cap_is_reported_and_spent_on_the_heaviest_cells():
    mx, sx, mu_u, su = -0.7031, 1e-3, 0.613, 0.01

    def f(x, u):
        return gauss(x, mx, sx) + gauss(u, mu_u, su)

    g = ag.refine(f, X_RANGE, U_RANGE, max_cells=800)
    assert g.hit_cap and g.n_cells <= 800
    assert abs(g.log_evidence - np.log(2 * np.pi * sx * su)) < 0.05


def test_columns_are_decided_one_by_one_and_carry_their_profile():
    """u-structure only near x = −1 (a side-mode ridge), flat elsewhere: only those columns are refined in u; a column
    cell's profile has unit mean in e^g and travels to its children."""
    def f(x, u):
        return gauss(x, -1.0, 0.2) + 3.0 * np.exp(-0.5 * ((x + 1.0) / 0.02) ** 2) * np.sin(6 * u)

    g = ag.refine(f, X_RANGE, U_RANGE)
    assert g.representation == "2d" and 0 < g.columns_2d < 20
    col = g.spans_u
    assert col.any() and (~col).any()
    assert np.all(np.abs((g.x_lo[~col] + g.x_hi[~col]) / 2 + 1.0) < 0.2)       # u resolved only near the ridge
    np.testing.assert_allclose(np.mean(np.exp(g.extra["u_profile"][col]), axis=1), 1.0, rtol=1e-9)
    assert np.all(np.isnan(g.extra["u_profile"][~col]))


def test_a_peak_just_inside_a_column_edge_is_found():
    """The peak 1.6 σ inside a coarse column, its neighbour's centre 14 σ away: found through the balance."""
    mx, sx, mu_u, su = -1.4213699628343601, 8.14e-4, 0.726, 0.05

    def f(x, u):
        return gauss(x, mx, sx) + gauss(u, mu_u, su)

    g = ag.refine(f, X_RANGE, U_RANGE, seeds=[mx], seed_resolution=1 / 2000)
    assert abs(g.log_evidence - np.log(2 * np.pi * sx * su)) < 2e-3


def test_cells_follow_the_likelihood_s_anisotropy():
    """A peak 30 times narrower in x than in u (in units of the coarse cells): far finer cells in x, at a bearable
    count."""
    mx, sx, mu_u, su = -1.0137, 1e-3, 0.65, 0.03

    def f(x, u):
        return gauss(x, mx, sx) + gauss(u, mu_u, su)

    g = ag.refine(f, X_RANGE, U_RANGE, seeds=[mx], seed_resolution=1 / 2000)
    assert abs(g.log_evidence - np.log(2 * np.pi * sx * su)) < 2e-3 and g.n_cells < 6000
    top = g.log_mass > g.log_mass.max() - 5
    assert np.median(g.u_hi[top] - g.u_lo[top]) > 3 * np.median(g.x_hi[top] - g.x_lo[top])


def test_seeds_stop_at_the_frequency_resolution():
    """A seed in a flat likelihood: split until a quarter of 1/T wide in frequency, not to the floor."""
    seed = np.log10(0.05)
    g = ag.refine(lambda x, u: np.zeros_like(x), X_RANGE, U_RANGE, seeds=[seed], seed_resolution=1 / 2000)
    inside = (g.x_lo <= seed) & (g.x_hi > seed)
    width_in_frequency = (10 ** g.x_hi[inside] - 10 ** g.x_lo[inside])
    assert np.all(width_in_frequency <= 1 / 2000 / 4 * 1.01) and np.all(width_in_frequency > 1 / 2000 / 16)
    assert not g.hit_floor


def test_periodogram_seeds_find_an_injected_sinusoid():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 3000, 150))
    f0 = 0.0123
    y = np.sin(2 * np.pi * f0 * t) + 0.3 * rng.normal(size=t.size)
    seeds = ag.periodogram_seeds(t, y, (-3.0, -1.0), n_seeds=3)
    assert np.min(np.abs(10 ** seeds - f0)) < 1 / 3000


def test_an_undetected_star_costs_little():
    g = ag.refine(lambda x, u: np.zeros_like(x), X_RANGE, U_RANGE)
    assert g.representation == "1d" and g.n_cells <= 200 and g.n_rounds <= 1
    assert abs(g.log_evidence - np.log(2.0 * DU)) < 1e-9


def test_a_weak_star_is_right_where_the_population_weighs_it():
    """A weak, noisy likelihood (a 2-nat bump and 1-nat ripples on Gaia's frequency-resolution scales): what the
    population fit uses, the likelihood times a population density 0.05 dex wide, within 0.05 nat wherever it sits,
    at a bearable number of cells."""
    rng = np.random.default_rng(3)
    k = 10 ** rng.uniform(np.log10(2 * np.pi / 0.05), np.log10(2 * np.pi / 0.002), 40)
    phase = rng.uniform(0, 2 * np.pi, 40)

    def ell(x):
        return 2 * np.exp(-0.5 * ((x + 1.0) / 0.1) ** 2) + np.sum(np.sin(np.outer(x, k) + phase), axis=1) / np.sqrt(20)

    g = ag.refine(lambda x, u: ell(x), X_RANGE, U_RANGE)
    assert g.representation == "1d" and not g.hit_cap and g.n_cells < 4000
    xs = np.linspace(*X_RANGE, 200_001)
    lx = ell(xs)
    centre = (g.x_lo + g.x_hi) / 2
    for c in (-1.0, -0.6, -1.4):
        def pop(x, c=c):
            return gauss(x, c, 0.05) - np.log(0.05 * SQ2PI)
        dense = np.log(np.trapezoid(np.exp(lx + pop(xs)), xs)) + np.log(DU)
        assert abs(np.logaddexp.reduce(g.log_mass + pop(centre)) - dense) < 0.05


def test_integrate_against_a_population_density():
    """The star's term for a population density p: a constant density gives log Z + log p; a Gaussian density over a
    likelihood whose column cells carry a gentle profile in u, against dense quadrature."""
    def ell(x, u):
        return gauss(x, -1.0, 0.01) + 0.2 * u                     # flat enough in u: column cells with a profile

    g = ag.refine(ell, X_RANGE, U_RANGE)
    assert g.representation == "1d"
    assert abs(ag.integrate(g, lambda x, u: np.full_like(x, -1.0)) - (g.log_evidence - 1.0)) < 1e-9

    def logp(x, u):
        return gauss(x, -1.02, 0.03) + gauss(u, 0.5, 0.1) - np.log(2 * np.pi * 0.03 * 0.1)

    xs, us = np.linspace(-1.1, -0.9, 801), np.linspace(*U_RANGE, 801)
    X, U = np.meshgrid(xs, us, indexing="ij")
    dense = np.log(np.trapezoid(np.trapezoid(np.exp(ell(X, U) + logp(X, U)), us, axis=1), xs))
    assert abs(ag.integrate(g, logp) - dense) < 0.01      # the profile is resolved to the coarse bins of u


def test_the_time_budget_is_kept_by_prediction(monkeypatch):
    clock = [0.0]                                            # a fake clock: each evaluation costs a millisecond
    monkeypatch.setattr(ag.time, "monotonic", lambda: clock[0])

    def f(x, u):
        clock[0] += 1e-3 * np.size(x)
        return gauss(x, -1.0137, 3e-4) + gauss(u, 0.5, 0.05)

    free = ag.refine(f, X_RANGE, U_RANGE)
    clock[0], seen = 0.0, []
    budget = 0.5 * free.history[-1]["seconds"]
    g = ag.refine(f, X_RANGE, U_RANGE, max_seconds=budget, progress=seen.append)
    assert not free.hit_time and g.hit_time
    assert clock[0] <= budget                                # no batch started that would overrun it
    assert clock[0] > 0.5 * budget and g.n_cells < free.n_cells
    assert seen == g.history and all(abs(h["rate"] - 1e-3) < 1e-9 for h in seen)


def test_the_settled_rule_stops_once_log_z_stops_moving():
    def f(x, u):
        return gauss(x, -1.0137, 3e-4) + gauss(u, 0.5, 0.05)

    full = ag.refine(f, X_RANGE, U_RANGE)
    settled = ag.refine(f, X_RANGE, U_RANGE, settle_tol=1e-3, settle_rounds=2)
    assert settled.settled and not full.settled
    assert settled.n_evaluations < full.n_evaluations
    assert abs(settled.log_evidence - full.log_evidence) < 1e-2
    z = [h["log_z"] for h in settled.history[-3:]]
    assert max(z) - min(z) < 1e-3


def test_the_settled_rule_waits_for_a_seeded_peak():
    """Audit A2: a narrow seeded peak far from the bulk, 37 % of the mass, moves log Z little per round; the settled
    rule stopped after two rounds 0.47 nat short. Once settled, the seeds' cells go on down alone, and the peak they
    find restarts the refinement."""
    mu_n, s_n = -0.3013, 2e-4

    def f(x, u):
        return np.logaddexp(gauss(x, -1.5, 0.05), gauss(x, mu_n, s_n, 5.0))

    truth = np.log((0.05 * SQ2PI + np.exp(5.0) * s_n * SQ2PI) * DU)
    kw = {"seeds": [np.log10(10 ** mu_n * 1.0001)], "seed_resolution": 1 / 2000}
    settled = ag.refine(f, X_RANGE, U_RANGE, settle_tol=0.01, settle_rounds=2, **kw)
    assert abs(settled.log_evidence - truth) < 0.02
    full = ag.refine(f, X_RANGE, U_RANGE, **kw)
    seed = kw["seeds"][0]

    def seed_width(g):
        inside = (g.x_lo <= seed) & (g.x_hi > seed)
        return np.max(g.x_hi[inside] - g.x_lo[inside])
    assert seed_width(settled) == seed_width(full)                 # the seed taken as far down as the full rule takes it
    assert settled.n_evaluations <= full.n_evaluations
