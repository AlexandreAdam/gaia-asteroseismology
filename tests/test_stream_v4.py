"""The v4 training stream (PLAN T1.30 (e)): each star's jitter and error-curve factor drawn log-normal, truncated to
0.1–30 ppt, in place of v3's log-uniform ranges; v3's draws unchanged."""
import numpy as np
import pytest

from gaia_asteroseismology.amortized.stream import G_ONLY, PRESETS, draw_stars, stream_rng
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, truncated_lognormal

V4 = ChallengeConfig.calibrated_v4()


def test_the_truncated_log_normal_keeps_its_median_and_bounds():
    rng = np.random.default_rng(1)
    x = np.array([truncated_lognormal(rng, 8e-4, 0.9, 1e-4, 3e-2) for _ in range(20_000)])
    assert x.min() >= 1e-4 and x.max() <= 3e-2
    assert abs(np.median(x) / 8e-4 - 1) < 0.03                       # the bounds sit 2.3σ and 4.1σ away
    assert abs(np.std(np.log(x)) - 0.9) < 0.1                        # trimmed a little by the lower bound


def test_v4_is_v3_with_log_normal_noise():
    v3 = ChallengeConfig.calibrated_v3()
    assert V4.jitter_range is None and V4.error_factor_range is None
    assert V4.jitter_lognormal == (8e-4, 0.9) and V4.error_factor_lognormal == (0.30, 0.35)
    assert V4.noise_bounds == (1e-4, 3e-2) and V4.scan_floor is not None
    assert v3.jitter_lognormal is None and v3.error_factor_lognormal is None
    assert PRESETS["calibrated_v4"] == ChallengeConfig.calibrated_v4


@pytest.fixture(scope="module")
def drawn():
    return draw_stars(24, stream_rng(9, "validation", 0), prior=TemplatePrior(lsp=True), preset="calibrated_v4",
                      overrides=G_ONLY)


def test_v4_draws_each_stars_noise_inside_the_bounds(drawn):
    _, _, ch = drawn
    j = np.asarray(ch.truth["error_jitter"])
    f = np.asarray(ch.truth["error_factor"])
    assert np.all((j >= 1e-4) & (j <= 3e-2)) and np.std(np.log(j)) > 0.4
    assert np.all(f > 0) and 0.1 < np.median(f) < 0.6
    assert "jitter_fit" in ch.truth


def test_v3_draws_are_unchanged():
    """network-dr4-v1 trains on v3: its stream must not move (values from the code before v4, 2026-12-07)."""
    a = draw_stars(6, stream_rng(3, "validation", 0), prior=TemplatePrior(lsp=True), preset="calibrated_v3",
                   overrides=G_ONLY)[2].truth
    np.testing.assert_allclose(np.asarray(a["error_factor"])[:3], [0.25856337687401354, 0.9840692438459862,
                                                                   0.21704758548863115], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(a["error_jitter"])[:3], [0.0011059688046894777, 0.0006090739151995131,
                                                                   0.0023756205454584602], rtol=1e-12)
