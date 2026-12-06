"""Instrument-level terms as inputs to one star's likelihood (M5.3)."""
import numpy as np
import pytest

from gaia_asteroseismology.simulation.systematics import SharedDrift
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel


def test_subtracts_the_shared_drift():
    rng = np.random.default_rng(4)
    drift = SharedDrift.draw(rng, rms=1e-3, timescale=200.0, band_ratio=(1.0, 1.3, 0.8))
    t = np.sort(rng.uniform(1700, 3700, 30))
    band = rng.integers(0, 3, 30)
    y = drift.evaluate(t, band) + 0.5
    np.testing.assert_allclose(InstrumentModel(drift=drift).correct(t, band, y), 0.5)
    np.testing.assert_allclose(InstrumentModel().correct(t, band, y), y)
    assert InstrumentModel(drift=drift).needs_time and not InstrumentModel().needs_time


def test_outlier_width():
    inst = InstrumentModel(outlier_scale=10.0, outlier_floor=0.3)
    np.testing.assert_allclose(inst.outlier_variance([0.002, 0.05]), [0.09, 0.25])


def test_bad_epochs_raise_the_outlier_prior_of_rows_inside():
    inst = InstrumentModel(outlier_rate=0.01, bad_epochs=[[10.0, 12.0], [30.0, 30.5]],
                           bad_epoch_outlier_rate=0.4)
    rates = inst.outlier_rates(5, t=[5.0, 11.0, 20.0, 30.2, 31.0])
    np.testing.assert_allclose(rates, [0.01, 0.4, 0.01, 0.4, 0.01])
    with pytest.raises(ValueError):
        inst.outlier_rates(5)


@pytest.mark.parametrize("kw", [dict(outlier_scale=0.0), dict(outlier_rate=1.0),
                                dict(bad_epochs=[[2.0, 1.0]])])
def test_invalid(kw):
    with pytest.raises(ValueError):
        InstrumentModel(**kw)


def test_instrument_jitter_constant_and_map():
    from gaia_asteroseismology.simulation.systematics import SkyJitter
    const = InstrumentModel(jitter=0.5)
    np.testing.assert_allclose(const.noise_variance([2.0, 1.0], [0, 1]), [4.25, 1.25])
    sky = SkyJitter.draw(np.random.default_rng(0), mean=0.003)
    mapped = InstrumentModel(jitter_map=sky)
    u = np.array([0.0, 0.6, 0.8])
    assert mapped.needs_star and mapped.jitter_at(u) == pytest.approx(sky(u))
    np.testing.assert_allclose(mapped.noise_variance([0.002], [0], position=u), 0.002**2 + sky(u) ** 2)
    with pytest.raises(ValueError, match="direction"):
        mapped.jitter_at()
    with pytest.raises(ValueError):
        InstrumentModel(jitter=-1.0)


def test_jitter_map_may_use_the_magnitude():
    inst = InstrumentModel(jitter_map=lambda u, G: 0.001 * (G - 10.0))
    assert inst.jitter_at(np.array([1.0, 0.0, 0.0]), G=12.0) == pytest.approx(0.002)


def test_the_outlier_density_is_the_likelihoods():
    """Decision 1 (design/single_source_of_truth.md, R3): the numpy outlier density and weight that the instrument
    fits use are the per-star likelihood's (JAX) for a Cauchy, a Student-t and a Gaussian."""
    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference import star_likelihood as sl
    from gaia_asteroseismology.star_inference.instrument_model import log_outlier, outlier_weight
    x = np.array([-0.3, -0.01, 0.0, 2e-3, 0.05, 1.2])
    var = np.array([1e-6, 1e-2, 4e-4, 1e-2, 2.5e-3, 1e-2])
    for nu in (1.0, 4.0, np.inf):
        np.testing.assert_allclose(log_outlier(x, var, nu), np.asarray(sl._log_outlier(jnp.asarray(x), jnp.asarray(var),
                                                                                         jnp.full(6, nu))), rtol=1e-6)
        np.testing.assert_allclose(outlier_weight(x, var, nu),
                                   np.asarray(sl._outlier_weight(jnp.asarray(x), jnp.asarray(var), jnp.full(6, nu))),
                                   rtol=1e-6)


def test_a_pairs_outlier_rate_is_two_epochs():
    """ε per epoch from a pair fit's ε: a pair is an outlier when either epoch is."""
    from gaia_asteroseismology.star_inference.instrument_fit import epoch_outlier_rate
    eps = np.array([0.0, 0.01, 0.05])
    np.testing.assert_allclose(epoch_outlier_rate(1 - (1 - eps) ** 2), eps, atol=1e-12)
