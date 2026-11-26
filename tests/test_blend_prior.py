"""The physical blend prior (``simulation.blend_prior``; PLAN T1.19 (f)): bound companions fainter the more luminous the
giant, chance alignments by magnitude and crowding, the simulator's draws, and the likelihood's scale mixture matching
the simulator's own blend mechanism."""
import numpy as np
import pytest

from gaia_asteroseismology.simulation.blend_prior import (
    TAU_EDGES,
    BlendPrior,
    bc_g,
    galactic_latitude,
    harmonic_power,
)
from gaia_asteroseismology.simulation.systematics import ScanAngleSignal

PRIOR = BlendPrior()


def test_the_bolometric_correction_is_andraes():
    assert abs(float(bc_g(5772.0)) - 0.060) < 1e-9                                   # its value at the Sun's T_eff
    assert abs(float(bc_g(3999.999)) - float(bc_g(4000.0))) < 0.01                  # the two ranges meet at 4000 K
    assert float(bc_g(3500.0)) < float(bc_g(4500.0)) < 0                            # cool giants: more negative


def test_galactic_latitude_of_known_directions():
    assert abs(float(galactic_latitude(192.85948, 27.12825)) - 90.0) < 1e-6          # the north galactic pole
    assert abs(float(galactic_latitude(266.405, -28.936))) < 0.1                     # the galactic centre


def test_bound_companions_are_fainter_the_more_luminous_the_giant():
    rng = np.random.default_rng(0)
    q25 = PRIOR.bound_flux_ratio(2.5, 4300.0, 1.3, rng, 40_000)
    q37 = PRIOR.bound_flux_ratio(3.7, 3400.0, 1.3, rng, 40_000)
    assert np.median(q37) < np.median(q25) / 5
    assert np.mean(q37 > 0.01) < np.mean(q25 > 0.01) < 0.1                          # 1 % of the light: rare, rarer
    p_window = float(PRIOR.bound_probability(2.5, 4300.0, 11.0))                     # in the window's ρ range
    assert p_window * np.mean(q25 > 0.01) < 0.01                                     # under 1 % of stars
    twins = np.mean(q25 > 0.1)                                                       # only near-twins reach 10 %
    assert 0.005 < twins < 0.04


def test_chance_alignments_grow_with_crowding_and_magnitude():
    assert PRIOR.chance_rate(11.0, 2.0) > 10 * PRIOR.chance_rate(11.0, 60.0)
    assert PRIOR.chance_rate(13.0, 30.0) > PRIOR.chance_rate(9.0, 30.0)
    q = PRIOR.chance_flux_ratio(np.random.default_rng(1), 20_000)
    assert q.min() >= PRIOR.q_min and q.max() <= 1.0 and np.median(q) < 10 * PRIOR.q_min


def test_draws_follow_the_stated_probability():
    rng = np.random.default_rng(2)
    star = (2.5, 4300.0, 1.3, 13.0, 3.0)
    hits = np.mean([PRIOR.draw(*star, rng) is not None for _ in range(20_000)])
    p = float(PRIOR.blend_probability(2.5, 4300.0, 13.0, 3.0))
    assert abs(hits - p) < 4 * np.sqrt(p * (1 - p) / 20_000) + 0.01                 # the bright-share estimate's error


def test_the_mixtures_variance_is_the_simulators():
    """τ² = q² ⟨a_k²⟩ / 2: the blend columns' coefficients a_k q (cos 2kθ, sin 2kθ) of ``ScanAngleSignal.from_pair``,
    θ uniform, have this variance, a column's mean."""
    for rho in (0.4, 0.7, 1.0):
        a = ScanAngleSignal.from_pair(rho, 0.1, 0.0).coefficients[0]                # a_k q, k = 1..3
        theta = np.linspace(0.0, np.pi, 2000, endpoint=False)
        k = np.arange(1, 4)
        cols = np.concatenate([a * np.cos(2 * k * th) for th in theta] + [a * np.sin(2 * k * th) for th in theta])
        np.testing.assert_allclose(np.mean(cols**2), 0.1**2 * harmonic_power(rho)[0] / 2, rtol=0.02)


def test_the_scale_mixture_is_a_distribution_with_its_tail():
    w, tau = PRIOR.scale_mixture(2.5, 4300.0, 1.3, 13.0, 3.0, n_draws=6000)
    assert abs(w.sum() - 1.0) < 1e-12 and tau[0] == 0.0 and np.all(np.diff(tau) > 0)
    assert w[0] > 0.9                                                                 # most stars: no blend
    draws = PRIOR.tau_draws(2.5, 4300.0, 1.3, 13.0, 3.0, n_draws=6000)
    kept = draws >= TAU_EDGES[0]
    np.testing.assert_allclose(np.sum(w[1:] * tau[1:] ** 2), np.mean(np.where(kept, draws, 0) ** 2), rtol=1e-9)


@pytest.mark.slow
def test_the_v2_simulator_draws_physical_blends():
    from gaia_asteroseismology.amortized.stream import G_ONLY, challenge_config, stream_rng
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    ch = draw_challenge(challenge_config(300, prior=TemplatePrior(lsp=True), preset="calibrated_v2",
                                         overrides=G_ONLY), stream_rng(4, "validation", 0))
    blended = np.asarray(ch.truth["blended"], bool)
    q = np.asarray(ch.truth["pair_flux_ratio"], float)[blended]
    assert blended.mean() < 0.15                                                      # not 5 % at 5–50 %: weak, rare
    assert np.median(q) < 0.01 and np.all(q >= PRIOR.q_min)
