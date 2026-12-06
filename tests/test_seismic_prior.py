"""T1's prior in one place (``stars.seismic_prior``): ``t1-v1`` reproduces every reader's earlier constants exactly;
``t1-dr4``'s LSP edge tied to ν_c is the same in training (draws), in the grid's LSP integral (``log_k_at``) and in
NPE-IS's box, its density normalized at each ν_c."""
import numpy as np
import pytest

from gaia_asteroseismology.amortized import importance_terms as it
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.star_inference import lsp_marginal as lm
from gaia_asteroseismology.star_inference import star_stage as ss
from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
from gaia_asteroseismology.stars.seismic_prior import (
    PRIORS,
    T1_DR4,
    T1_V1,
    SeismicPrior,
    seismic_prior,
)


def test_t1_v1_is_every_reader_s_earlier_prior():
    for lsp in (False, True):
        assert TemplatePrior.from_seismic(T1_V1, lsp) == TemplatePrior(lsp=lsp)
    assert lm.LSPPrior.from_seismic(T1_V1) == lm.LSPPrior()
    assert ss.X_RANGE == (-3.6, 0.3) and np.allclose(ss.U_RANGE, (np.log10(1.2), np.log10(15.0)))
    assert tuple(GridPriors().q_range) == T1_V1.q_core
    # the readers' defaults are t1-v1's own fields now (R4's move): its numbers are the ones they used to retype
    assert (T1_V1.amplitude_core, T1_V1.period_core, T1_V1.q_core, T1_V1.orders_core) == (
        (1e-5, 0.3), (2.0, 1000.0), (0.5, 1e4), (1.2, 15.0))
    assert (T1_V1.lsp_sigma_core, T1_V1.lsp_period_core, T1_V1.lsp_q_core) == ((1e-4, 0.5), (300.0, 2000.0), (1.0, 30.0))
    assert T1_V1.core_x == (-3.0, float(np.log10(0.5)))       # the grid studies' x (grid_refinement's own before)


def test_versions_and_their_checks():
    assert set(PRIORS) == {"t1-v1", "t1-dr4"} and seismic_prior("t1-dr4") is T1_DR4
    with pytest.raises(ValueError, match="one of"):
        seismic_prior("t1-v9")
    with pytest.raises(ValueError, match="contain"):
        SeismicPrior("bad", period_core=(0.1, 1000.0))                    # ν_c's core beyond the stage's support
    assert 10 ** T1_DR4.stage_x[1] >= 1 / T1_DR4.period_core[0]


def test_the_edge_is_ten_cycles_clipped():
    nu_c = np.array([1e-4, 5e-3, 0.02, 0.1, 1.0, 2.0])                    # d⁻¹
    p_min = 1 / 10 ** T1_DR4.lsp_log_frequency_top(np.log10(nu_c))
    assert np.allclose(p_min, np.clip(10 / nu_c, 30.0, 1000.0))
    assert np.allclose(T1_V1.lsp_log_frequency_top(np.log10(nu_c)), np.log10(1 / 300))     # no edge in t1-v1


def test_training_draws_respect_the_edge_and_keep_nu_c_s_marginal():
    prior = TemplatePrior.from_seismic(T1_DR4, lsp=True)
    d = prior.sample(30_000, np.random.default_rng(1))
    assert np.all(d["lsp_period"] >= np.clip(10 / d["frequency"], 30.0, 1000.0) * (1 - 1e-9))
    assert np.all(d["lsp_period"] >= 30.0 * (1 - 1e-9))
    alone = TemplatePrior.from_seismic(T1_DR4, lsp=False).sample(30_000, np.random.default_rng(1))
    np.testing.assert_array_equal(alone["frequency"], d["frequency"])     # the LSP drawn after: ν_c untouched
    assert np.mean(d["lsp_period"] < 300.0) > 0.1                         # the old edge's region is now reached


def test_the_stage_s_lsp_prior_is_normalized_at_every_nu_c():
    prior = lm.LSPPrior.from_seismic(T1_DR4)
    box = prior.box()
    rng = np.random.default_rng(2)
    z = box[:, 0] + (box[:, 1] - box[:, 0]) * rng.random((400_000, 3))
    volume = np.prod(box[:, 1] - box[:, 0])
    for x in (-3.0, -2.0, -1.0, 0.0, 0.3):
        mass = volume * np.mean(np.exp(prior.log_density(z, x)))
        assert abs(mass - 1) < 0.01, (x, mass)
    with pytest.raises(ValueError, match="x"):
        prior.log_density(z[:3])


class Peaked:
    """A likelihood of the LSP alone, peaked at P_L = 100 d (it does not depend on the cell)."""

    def at_lsp(self, x, u, phi):
        z = np.log10(np.atleast_2d(phi))
        return -0.5 * ((z[:, 0] + 2.0) / 0.3) ** 2 - 0.5 * ((z[:, 1] - np.log10(1 / 100)) / 0.15) ** 2


def test_log_k_at_reweights_the_points_as_a_direct_integral_would():
    """K(x) from the reference's points equals the integral computed at x itself: the edge excludes the 100-day LSP at
    a low ν_c (x = −2: P_L ≥ 1000 d) and admits it at a high one (x = 0: P_L ≥ 30 d)."""
    prior = lm.LSPPrior.from_seismic(T1_DR4)
    ev = Peaked()
    ref = lm.marginal(ev, (-1.0, 0.5), prior, n_prior=4096, n_mode=1024)
    assert np.isclose(ref.log_k_at(-1.0)[0], ref.log_k)                   # the reference's own x: its log K
    for x in (-2.0, 0.0):
        direct = lm.marginal(ev, (x, 0.5), prior, n_prior=4096, n_mode=1024)
        k_direct = direct.log_z_ref - ref.log_like_bar
        assert abs(ref.log_k_at(x)[0] - k_direct) < 0.1, (x, ref.log_k_at(x), k_direct)
    assert ref.log_k_at(0.0)[0] > ref.log_k_at(-2.0)[0] + 3                 # the LSP allowed: far more evidence
    plain = lm.marginal(ev, (-1.0, 0.5), lm.LSPPrior(), n_prior=64, n_mode=64)
    assert np.all(plain.log_k_at([-2.0, 0.0]) == plain.log_k)              # no edge: one factor a star


def test_npe_is_box_applies_the_edge_and_its_normalization():
    lsp = lm.LSPPrior.from_seismic(T1_DR4)
    box = it.Box.of(T1_DR4.stage_x, T1_DR4.stage_u, T1_DR4.q_core, lsp.box(), lsp_edge=lsp)
    plain = it.Box.of(T1_DR4.stage_x, T1_DR4.stage_u, T1_DR4.q_core, lsp.box())
    z = np.array([[-2.0, 0.5, 2.0, 0.5, -2.0, np.log10(1 / 100), 0.5],     # a 100-day LSP at x = −2: excluded
                  [0.0, 0.5, 2.0, 0.5, -2.0, np.log10(1 / 100), 0.5],      # … at x = 0: allowed
                  [-2.0, 0.5, 2.0, 0.5, -2.0, np.log10(1 / 1500), 0.5]])   # a 1500-day LSP at x = −2: allowed
    assert list(box.inside(z)) == [False, True, True] and box.in_box(z).all() and plain.inside(z).all()
    lp, flat = box.log_prior(z), plain.log_prior(z)
    assert lp[0] == -np.inf and np.isclose(lp[1] - flat[1], lsp.log_volume_ratio(0.0))
    assert lp[2] > lp[1]                                                  # less LSP room at x = −2: higher density
    assert np.isfinite(it.Uniform(box).log_density(z)).all()             # the uniform proposal covers the whole box


@pytest.mark.slow
def test_the_stage_runs_with_the_dr4_prior():
    """A star with a 150-day LSP (below t1-v1's 300-day edge) and an oscillation at 1 d⁻¹ through ``analyse`` with the
    default eight bands of LSP references: under t1-dr4 the LSP is found near its own period (138 d, 2026-12-03),
    where t1-v1 can only put it beyond 300 d (668 d); x reaches beyond t1-v1's support."""
    from gaia_asteroseismology.star_inference.star_likelihood import StarData
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 2000, 120))
    y = 0.003 * np.sin(2 * np.pi * 1.0 * t + 1.0) + 0.004 * np.sin(2 * np.pi * t / 150 + 0.4)
    star = StarData(t=t, band=np.zeros(t.size, int), y=y + 0.001 * rng.normal(size=t.size), sigma=np.full(t.size, 0.001))
    r = ss.analyse(star, 1, priors=GridPriors(n_q=3, n_s=3), lsp_points=64, lsp_bands=8, max_cells=600, prior=T1_DR4)
    assert r.status == "ok" and np.isfinite(r.row["log_z"])
    x = (r.cells["x_lo"] + r.cells["x_hi"]) / 2
    assert x.max() > 0.3                                                  # the support beyond t1-v1's top
    period = 1 / np.sum(np.exp(r.lsp_log_weights) * 10 ** r.lsp_z[:, 1])
    assert 100 < period < 250, period                                     # the 150-day LSP, below t1-v1's 300 d
