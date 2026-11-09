"""Instrumental systematics and the star half of the generative model (design M4, D3, D5)."""
import numpy as np
import pytest
from astropy.timeseries import LombScargle

from gaia_asteroseismology.observations.epochs import Epochs
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.simulation import systematics as sy
from gaia_asteroseismology.simulation.gaia_dr4 import GaiaDR4Sampler
from gaia_asteroseismology.simulation.star_data import draw_star_data, relative_error
from gaia_asteroseismology.simulation.waveforms import ConstantSignal, SinusoidSignal

YEAR_FREQUENCY = 1 / 365.25


@pytest.fixture(scope="module")
def sampler():
    return GaiaDR4Sampler()


def test_fov_offset_by_fov_and_band():
    s1 = sy.FieldOfViewOffset([[0.01, 0.02, 0.03], [-0.01, -0.02, -0.03]])
    y = s1.evaluate(None, band=[0, 1, 2, 2, 0], fov=[1, 1, 2, -1, 2], psi=None)
    np.testing.assert_allclose(y, [0.01, 0.02, -0.03, 0.0, -0.01])
    assert s1.truth()["fov_offset_fov2_RP"] == -0.03
    with pytest.raises(ValueError):
        sy.FieldOfViewOffset(np.zeros((3, 3)))


def test_window_fraction_limits():
    assert sy.window_fraction(0.0, 0.0) == pytest.approx(1.0, abs=1e-6)
    assert sy.window_fraction(0.0, 5.0) == pytest.approx(0.0, abs=1e-12)
    # along scan the window is narrower than across, so a 0.6″ companion is out AL, in AC
    assert sy.window_fraction(0.0, 0.6) < 0.01 < 0.99 < sy.window_fraction(np.pi / 2, 0.6)


def test_scan_angle_signal_from_pair_matches_the_mechanism():
    s2 = sy.ScanAngleSignal.from_pair(0.4, (0.5, 0.6, 0.4), theta=0.3, n_harmonics=8)
    psi = np.linspace(0, 2 * np.pi, 400)
    band = np.zeros(psi.size, int)
    direct = 0.5 * sy.window_fraction(psi - 0.3, 0.4)
    model = s2.evaluate(None, band, np.ones(psi.size, int), psi)
    # the harmonic series is the mechanism minus its mean (k = 0)
    np.testing.assert_allclose(model, direct - direct.mean(), atol=2e-3)
    # π-periodic, even about θ
    np.testing.assert_allclose(s2.evaluate(None, band, band + 1, psi + np.pi), model, atol=1e-12)
    np.testing.assert_allclose(s2.evaluate(None, band, band + 1, 0.6 - psi), model, atol=1e-12)
    assert s2.truth()["blended"] and s2.truth()["pair_separation"] == 0.4


def test_scan_angle_signal_per_fov_and_band():
    s2 = sy.ScanAngleSignal(0.0, [[0.01], [0.02], [0.0]], fov_multiplier=(1.0, 2.0))
    y = s2.evaluate(None, band=[0, 0, 1, 2], fov=[1, 2, 1, 1], psi=[0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(y, [0.01, 0.02, 0.02, 0.0])
    with pytest.raises(ValueError, match="scan angle"):
        s2.evaluate(None, [0], [1], [np.nan])


@pytest.mark.parametrize("latitude", [0.0, 30.0, 60.0, 85.0])
def test_scan_angle_signal_peaks_at_the_scanning_law_frequencies(sampler, latitude):
    """No frequency is put in by hand: the scanning law turns ψ(t) into the precession frequency
    ± multiples of 1/yr (ψ turns with the precession, relative to the Sun)."""
    rng = np.random.default_rng(0)
    epochs = sampler.epochs(Source.from_ecliptic(1, 40.0, latitude), rng, scan_angle=True)
    s2 = sy.ScanAngleSignal.from_pair(0.3, 0.5, theta=0.7)
    y = s2.evaluate(epochs.t, np.zeros(epochs.n, int), epochs.fov, epochs.psi)
    f = np.linspace(0.5 / epochs.T, 0.2, 20000)
    peak = f[np.argmax(LombScargle(epochs.t, y).power(f))]
    predicted = sampler.precession_frequency + YEAR_FREQUENCY * np.arange(-2, 3)
    assert np.min(np.abs(peak - predicted)) < 1.0 / epochs.T, (peak, predicted)


def test_shared_drift_is_the_same_for_every_star():
    rng = np.random.default_rng(1)
    s3 = sy.SharedDrift.draw(rng, rms=0.002, timescale=300.0, step_rms=0.001,
                             step_epochs=[2500.0], band_ratio=(1.0, 1.5, 0.8))
    t = np.array([1800.0, 2499.0, 2501.0, 3000.0])
    a = s3.evaluate(t, np.zeros(4, int))
    np.testing.assert_allclose(s3.evaluate(t, np.ones(4, int)), 1.5 * a)
    np.testing.assert_array_equal(s3.evaluate(t[::-1], np.zeros(4, int)), a[::-1])
    assert 0.0 < np.std(s3.values[0]) < 0.02


def test_calibration_steps_come_from_long_gaps():
    steps = sy.calibration_step_epochs()
    assert steps.size >= 1 and np.all(np.diff(steps) > 0)


def test_error_model():
    m = sy.ErrorModel(scale=1.5, jitter=0.003)
    np.testing.assert_allclose(m.true_sigma([0.004]), [np.hypot(0.006, 0.003)])
    with pytest.raises(ValueError):
        sy.ErrorModel(scale=0.0)


# ---------------------------------------------------------------- star half
def test_star_data_rows_parts_and_truth(sampler):
    rng = np.random.default_rng(2)
    epochs = sampler.epochs(Source.from_ecliptic(7, 10.0, 45.0), rng, scan_angle=True)
    signal = SinusoidSignal(frequencies=0.02, amplitudes=0.01, phases=0.0)
    systematics = [sy.FieldOfViewOffset.draw(rng, 0.002),
                   sy.ScanAngleSignal.from_pair(0.3, 0.5, theta=0.2),
                   sy.SharedDrift.draw(rng, rms=0.001, timescale=200.0)]
    data = draw_star_data(7, epochs, signal, sigma_g=0.003, rng=rng, systematics=systematics,
                          error_model=sy.ErrorModel(scale=1.2))
    r = data.rows
    assert data.n_rows == 3 * epochs.n
    np.testing.assert_array_equal(r["transit_id"].reshape(-1, 3),
                                  np.repeat(np.arange(epochs.n)[:, None], 3, axis=1))
    np.testing.assert_allclose(sum(data.parts.values()), r["value"])
    assert set(data.parts) == {"signal", "fov_offset", "scan_angle", "shared_drift", "noise",
                              "outliers"}
    np.testing.assert_allclose(r["error"], 0.003 * np.array([1, 2, 2])[r["band"]])
    noise_ratio = data.parts["noise"] / (1.2 * r["error"])
    assert 0.8 < np.std(noise_ratio) < 1.2
    t = data.truth
    assert t["source_id"] == 7 and t["blended"] and t["error_scale"] == 1.2
    assert t["variability_class"] == "sinusoid"


def test_star_data_without_scan_angle():
    epochs = Epochs(np.linspace(0, 100, 20))
    data = draw_star_data(1, epochs, ConstantSignal(), sigma_g=0.01,
                          rng=np.random.default_rng(3), bands=(0,))
    assert data.n_rows == 20 and np.all(np.isnan(data.rows["psi"]))
    assert not data.truth["blended"]
    with pytest.raises(ValueError, match="scan angle"):
        draw_star_data(1, epochs, ConstantSignal(), sigma_g=0.01, rng=np.random.default_rng(3),
                       systematics=[sy.ScanAngleSignal(0.0, [[0.01], [0.01], [0.01]])])


def test_relative_error():
    assert relative_error(1.0) == pytest.approx(0.921034, rel=1e-6)


def test_sky_jitter_is_smooth_positive_and_has_the_requested_mean():
    rng = np.random.default_rng(9)
    sj = sy.SkyJitter.draw(rng, mean=0.002, amplitude=0.5)
    v = rng.standard_normal((50000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    j = sj(v)
    assert np.all(j > 0) and abs(np.mean(j) / 0.002 - 1) < 0.02
    assert np.std(np.log(j)) > 0.1
    u = np.array([0.0, 0.0, 1.0])
    assert sj(u) == pytest.approx(sj(u + [1e-6, 0, 0]), rel=1e-4)


def test_self_challenge_uses_the_sky_jitter():
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge
    sj = sy.SkyJitter.draw(np.random.default_rng(1), mean=0.003)
    ch = draw_challenge(ChallengeConfig.matching_inference(n_stars=6, sky_jitter=sj),
                        np.random.default_rng(2))
    jit = ch.truth["error_jitter"]
    assert np.all(jit > 0) and np.unique(jit).size == 6
