"""The star encoder (M10.4): shapes, invariances, float64 phases, the size handles."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized.encoder import (
    EncoderConfig,
    StarEncoder,
    fourier_features,
    n_parameters,
)
from gaia_asteroseismology.amortized.stream import draw_stars, pack

SMALL = EncoderConfig(width=32, depth=2, heads=4, n_frequencies=16, summary=8)


@pytest.fixture(scope="module")
def stars():
    return draw_stars(6, np.random.default_rng(3))[0]


@pytest.fixture(scope="module")
def model():
    return StarEncoder(SMALL, jax.random.PRNGKey(0))


@pytest.mark.slow
def test_a_batch_gives_one_finite_float32_summary_per_star(model, stars):
    z = model.encode(pack(stars))
    assert z.shape == (len(stars), SMALL.summary) and z.dtype == jnp.float32 and np.isfinite(z).all()


@pytest.mark.slow
def test_padding_does_not_change_the_summary(model, stars):
    a = model.encode(pack(stars, ladder=(16,)))
    b = model.encode(pack(stars, ladder=(256,)))
    np.testing.assert_allclose(a, b, atol=2e-5)


@pytest.mark.slow
def test_the_order_of_the_rows_does_not_matter(model, stars):
    b = pack(stars[:1])
    n = int(b["n_rows"][0])
    perm = np.random.default_rng(0).permutation(n)
    c = {k: v.copy() for k, v in b.items()}
    c["dt"][0, :n], c["values"][0, :n] = b["dt"][0, perm], b["values"][0, perm]
    np.testing.assert_allclose(model.encode(b), model.encode(c), atol=2e-5)


def test_the_context_reaches_the_summary(model, stars):
    from gaia_asteroseismology.amortized.stream import CONTEXT
    assert "t0" not in CONTEXT                     # time enters only as intervals (A27)
    b = pack(stars[:1])
    c = {k: v.copy() for k, v in b.items()}
    c["context"][0, CONTEXT.index("G")] += 2.0     # the magnitude
    assert np.abs(np.asarray(model.encode(b) - model.encode(c))).max() > 1e-4


def test_missing_luminosity_and_temperature_are_handled(model, stars):
    b = pack(stars[:1])
    from gaia_asteroseismology.amortized.stream import CONTEXT
    b["context"][0, [CONTEXT.index("L"), CONTEXT.index("Teff")]] = np.nan
    assert np.isfinite(model.encode(b)).all()


def test_fourier_phases_are_computed_in_float64():
    dt = np.array([1987.654321])
    f = np.array([15.9])
    phi = np.asarray(fourier_features(dt, f))
    np.testing.assert_allclose(phi[0], [np.sin(2 * np.pi * f[0] * dt[0]), np.cos(2 * np.pi * f[0] * dt[0])],
                               atol=1e-6)


@pytest.mark.slow
def test_frequencies_are_fixed_log_uniform_and_not_trained(model, stars):
    f = np.asarray(model.frequencies)
    assert f.size == SMALL.n_frequencies and np.all(np.diff(f) > 0)
    assert SMALL.f_min <= f.min() and f.max() <= SMALL.f_max
    b = pack(stars[:2])
    grads = eqx.filter_grad(lambda m: jnp.sum(m.encode(b) ** 2))(model)
    assert np.all(np.asarray(grads.frequencies) == 0)
    assert np.abs(np.asarray(grads.token_embedding.weight)).max() > 0


def test_the_size_handles_change_the_parameter_count():
    base = n_parameters(StarEncoder(SMALL, jax.random.PRNGKey(0)))
    wider = n_parameters(StarEncoder(EncoderConfig(width=64, depth=2, heads=4, n_frequencies=16, summary=8),
                                     jax.random.PRNGKey(0)))
    deeper = n_parameters(StarEncoder(EncoderConfig(width=32, depth=4, heads=4, n_frequencies=16, summary=8),
                                      jax.random.PRNGKey(0)))
    assert wider > 3 * base / 2 and deeper > base


def test_stars_longer_than_max_rows_are_refused(stars):
    model = StarEncoder(EncoderConfig(width=32, depth=1, heads=4, n_frequencies=8, summary=8, max_rows=64),
                        jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="at most 64"):
        model.encode(pack(stars))


def test_width_must_divide_into_heads():
    with pytest.raises(ValueError):
        EncoderConfig(width=30, heads=4)
