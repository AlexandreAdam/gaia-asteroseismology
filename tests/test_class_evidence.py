"""Per-star class evidences: Laplace in the amplitude, grids, Jeffreys masses (M5.4e)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from gaia_asteroseismology.population_inference.evidence_priors import class_priors
from gaia_asteroseismology.population_inference.population_model import default_population
from gaia_asteroseismology.simulation.waveforms import ModeSignal
from gaia_asteroseismology.star_inference.class_evidence import (
    _laplace,
    class_grid,
    constant_grid,
    evidences,
    jeffreys_log_mass,
    laplace_in_box,
)
from gaia_asteroseismology.star_inference.class_priors import (
    LN10,
    AmplitudePrior,
    Cells,
    one_mode_cells,
    solar_like_cells,
)
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.likelihood_grid import class_probabilities
from gaia_asteroseismology.star_inference.object_nuisance import band_offsets
from gaia_asteroseismology.star_inference.signal_models import MODELS
from gaia_asteroseismology.star_inference.star_likelihood import StarData


def make_star(signal=None, n=30, seed=0, instrument=None, spike=False):
    rng = np.random.default_rng(seed)
    tj = np.sort(rng.uniform(1700, 3580, n))
    t, band = np.repeat(tj, 3), np.tile([0, 1, 2], n)
    sigma = np.full(t.size, 3e-3)
    y = rng.normal(0, 1, t.size) * sigma
    if signal is not None:
        y = y + signal.draw(t, band, rng)
    if spike:
        y[7] += 0.05
    cols = band_offsets(band)
    return StarData(t, band, y, sigma, cols.X, cols.prior_var,
                    instrument=InstrumentModel() if instrument is None else instrument)


def quadrature(star, theta, amp: AmplitudePrior, mean_numax=None):
    """∫ p(y | θ, e^u) N(u; μ, s²) du on a dense grid: the reference for Laplace."""
    mu = float(amp.mean_log10(mean_numax)) * LN10
    s = amp.scatter * LN10
    u = np.linspace(mu - 7 * s, mu + 7 * s, 301)
    ll = np.asarray(jax.jit(jax.vmap(lambda v: star.loglike(MODELS["mode"], theta, jnp.exp(v))))(u))
    lp = ll - 0.5 * ((u - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))
    return float(logsumexp(lp) + np.log(u[1] - u[0]))


@pytest.mark.parametrize("theta", [(0.02, 0.0), (0.02, 3e-4), (0.07, 0.01), (0.0, 0.002)],
                         ids=["at the signal", "near", "far", "red noise"])
@pytest.mark.slow
def test_laplace_matches_dense_quadrature(theta):
    star = make_star(ModeSignal(5e-3, 0.02, 0.0), seed=1)
    amp = AmplitudePrior(np.log10(2e-3), 0.0, 0.3)
    ll, s_hat, s_sd = _laplace(star, MODELS["mode"], theta, amp, lambda th: None, 6)
    assert float(ll) == pytest.approx(quadrature(star, theta, amp), abs=0.05)
    assert float(s_hat) > 0 and 0 < float(s_sd) <= 2 * amp.scatter * LN10 + 1e-12


@pytest.mark.slow
def test_evidence_picks_a_coherent_signal_and_its_cell():
    star = make_star(ModeSignal(6e-3, 0.0106, 0.0), seed=2)
    T = star.T
    solar, one = class_priors(default_population(), 300.0, 4300.0)
    grids = evidences(star, solar, solar_like_cells(solar, width=2.0, ln_step=0.05, n_linewidth=3),
                      one, one_mode_cells(T, ln_step=0.6))
    assert grids["mode"].log_evidence - grids["constant"].log_evidence > 50
    best = grids["mode"].best()
    assert best["frequency"] == pytest.approx(0.0106, abs=1 / T) and best["linewidth"] < 1 / T
    p = class_probabilities(grids)
    assert sum(p.values()) == pytest.approx(1.0) and p["mode"] > 0.99


@pytest.mark.slow
def test_a_quiet_star_is_not_given_a_signal():
    star = make_star(None, seed=3)
    solar, one = class_priors(default_population(), 300.0, 4300.0)
    grids = evidences(star, solar, solar_like_cells(solar, width=2.0, ln_step=0.05, n_linewidth=3),
                      one, one_mode_cells(star.T, ln_step=0.6))
    for k in ("mode", "solar_like"):
        assert grids[k].log_evidence - grids["constant"].log_evidence < 1.0


@pytest.mark.slow
def test_grid_evidence_is_the_weighted_sum_and_reweights():
    star = make_star(ModeSignal(5e-3, 0.02, 0.0), seed=4)
    cells = one_mode_cells(star.T, ln_step=0.9, oversample=0.5)
    flat = np.full(cells.n, -np.log(cells.n))
    grid = class_grid(star, "mode", Cells(cells.parameters, cells.values, flat), AmplitudePrior(
        np.log10(2e-3), 0.0, 0.3))
    assert grid.log_evidence == pytest.approx(float(logsumexp(flat + grid.log_likelihood)))
    assert grid.reweighted(flat + 3.0) == pytest.approx(grid.log_evidence)
    values, mass = grid.marginal("frequency")
    assert mass.sum() == pytest.approx(1.0) and values[np.argmax(mass)] == pytest.approx(0.02, abs=2 / star.T)
    assert constant_grid(star).log_evidence == pytest.approx(star.constant_loglike())


@pytest.mark.slow
def test_outliers_are_handled_inside_each_cell():
    inst = InstrumentModel(outlier_rate=0.02, outlier_scale=10.0, outlier_floor=0.3)
    star = make_star(ModeSignal(5e-3, 0.02, 0.0), seed=5, instrument=inst, spike=True)
    plain = make_star(ModeSignal(5e-3, 0.02, 0.0), seed=5, spike=True)
    amp = AmplitudePrior(np.log10(2e-3), 0.0, 0.3)
    with_mixture = float(_laplace(star, MODELS["mode"], (0.02, 0.0), amp, lambda th: None, 6)[0])
    gaussian = float(_laplace(plain, MODELS["mode"], (0.02, 0.0), amp, lambda th: None, 6)[0])
    assert np.isfinite(with_mixture) and with_mixture > gaussian + 20     # the spike is discounted


def test_jeffreys_density_matches_a_dense_numpy_computation():
    """√det F at a point, against analytic kernel derivatives in numpy (as in study 12)."""
    star = make_star(None, n=20, seed=6)
    sigma = 2.4e-3
    pts = np.array([[0.02, 1e-4], [0.005, 0.003], [0.001, 0.004]])
    cells = Cells(("frequency", "linewidth"), pts, None, np.ones(3), pts)
    lm = jeffreys_log_mass(star, cells, sigma)
    t, band = star.t, star.band
    r = np.asarray(star.ratio)[band]
    tau = np.abs(t[:, None] - t[None, :])
    N = np.diag(star.sigma**2) + (star.X * star.prior_var) @ star.X.T

    def lsd(nu, g):
        a, b = np.pi * g, 2 * np.pi * nu
        e, cos, sinc = np.exp(-a * tau), np.cos(b * tau), tau * np.sinc(b * tau / np.pi)
        k = sigma**2 * e * (cos + a * sinc)
        dg = np.pi * sigma**2 * e * (-tau * cos + (1 - a * tau) * sinc)
        dn = 2 * np.pi * sigma**2 * e * (-tau * np.sin(b * tau) + (a / b) * (tau * cos - sinc))
        Ci = np.linalg.inv(N + np.outer(r, r) * k)
        A = [Ci @ (np.outer(r, r) * d) for d in (dn, dg)]
        F = 0.5 * np.array([[np.trace(A[i] @ A[j]) for j in range(2)] for i in range(2)])
        return 0.5 * np.log(np.linalg.det(F))

    ref = np.array([lsd(*p) for p in pts])
    np.testing.assert_allclose(lm - lm[0], ref - ref[0], atol=1e-6)


@pytest.mark.slow
def test_jeffreys_masses_remain_an_option():
    star = make_star(ModeSignal(6e-3, 0.0106, 0.0), seed=2)
    solar, one = class_priors(default_population(), 300.0, 4300.0)
    cells = one_mode_cells(star.T, ln_step=0.9, oversample=0.5)
    sc = solar_like_cells(solar, width=1.0, ln_step=0.1, n_linewidth=2)
    gen = evidences(star, solar, sc, one, cells)
    jef = evidences(star, solar, sc, one, cells, mode_mass="jeffreys")
    assert not np.allclose(gen["mode"].log_mass, jef["mode"].log_mass)
    np.testing.assert_allclose(gen["mode"].log_likelihood, jef["mode"].log_likelihood)
    with pytest.raises(ValueError):
        evidences(star, solar, sc, one, cells, mode_mass="flat")


def test_the_box_laplace_step_matches_quadrature_inside_at_the_edge_and_flat():
    lo, hi = float(np.log(1e-5)), float(np.log(0.3))
    u = np.linspace(lo, hi, 200_001)

    def quadrature(f):
        g = f(u)
        return float(np.log(np.trapezoid(np.exp(g - g.max()), u)) + g.max() - np.log(hi - lo))

    cases = {"peaked inside": lambda v: -0.5 * ((v - np.log(0.02)) / 0.05) ** 2,
             "near the top edge": lambda v: -0.5 * ((v - (hi - 0.02)) / 0.1) ** 2,
             "flat": lambda v: 0.0 * v - 3.0}
    for name, f in cases.items():
        log_l, a_hat, _ = laplace_in_box(lambda v, f=f: f(v), lo, hi, 8, float(np.log(0.01)))
        assert abs(float(log_l) - quadrature(f)) < 0.01, name
        assert lo <= np.log(float(a_hat)) <= hi
