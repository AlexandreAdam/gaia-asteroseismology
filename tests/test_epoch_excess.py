"""The excess by when an epoch was taken: offsets carried by one period show in both measures; a stationary noise in
neither."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import epoch_excess as ee


def _stars(rng, n_stars=300, offset_early=0.0):
    """Quiet stars observed over the mission, σ 1 ppt, white; each star's epochs before the first decontamination
    shifted by its own offset of rms ``offset_early`` [relative flux]."""
    T = np.sort(rng.uniform(1666, 3670, (n_stars, 120)), 1)
    S = np.full(T.shape, 1e-3)
    Y = S * rng.normal(size=T.shape)
    Y += (T < 1726) * offset_early * rng.normal(size=(n_stars, 1))
    return T, Y, S, np.ones(T.shape, bool)


def test_period_of_drops_the_settling_days():
    p = ee.period_of(np.array([1700.0, 1727.0, 1730.0, 2000.0, 2426.0, 3000.0]))
    assert p.tolist() == [0, -1, 1, 2, -1, 3]


@pytest.mark.parametrize("offset", [0.0, 2e-3])
def test_an_early_offset_shows_and_a_stationary_noise_does_not(offset):
    rng = np.random.default_rng(3)
    T, Y, S, M = _stars(rng, offset_early=offset)
    prof = ee.epoch_profile(T, Y, S, M, np.array([1666, 1726, 2425, 3670.0]))
    e = prof["sum"] / prof["n"]
    pc = ee.pair_classes(T, Y, S, M, np.array([300, 1000, 2100.0]))
    early, late = pc["sum"][0, 3, :] / pc["n"][0, 3, :], pc["sum"][3, 3, :] / pc["n"][3, 3, :]
    if offset == 0:
        assert abs(e[0]) < 0.25 and np.allclose(e[1:], 0, atol=0.06) and abs(early[0] - late[0]) < 0.25   # 5σ
    else:                                           # 2 ppt rms: 4 ppt² more in the early epochs and their pairs
        assert e[0] == pytest.approx(4.0, rel=0.25) and abs(e[2]) < 0.15
        assert early[0] - late[0] == pytest.approx(4.0, rel=0.25)
