"""The encoder's rows through a per-star outlier mixture (T1.3b; lab notebook A29): the scale from the data, outliers
brought in and flagged, a strictly increasing map, padding ignored; the encoder's mixture inputs and its skip."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaia_asteroseismology.amortized.encoder import EncoderConfig, StarEncoder
from gaia_asteroseismology.amortized.input_mixture import fit_band, star_inputs, z_score
from gaia_asteroseismology.amortized.stream import draw_stars, pack


def band_rows(n=200, scale=0.05, sigma=1e-3, outliers=(), seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, np.hypot(scale, sigma), n)
    for k, value in outliers:
        y[k] = value
    return y, np.full(n, sigma)


def test_the_scale_comes_from_the_data_not_the_noise():
    """A bright star whose signal is 50 noise widths: the fitted scale is the signal's, and no row is an outlier."""
    y, sigma = band_rows(scale=0.05, sigma=1e-3)
    centre, scale, present = fit_band(y, sigma, np.ones(y.size, bool))
    assert bool(present) and abs(float(scale) / 0.05 - 1) < 0.15 and abs(float(centre)) < 0.01
    z, gamma = z_score(y, sigma, centre, scale)
    assert float(jnp.max(gamma)) < 0.5 and 0.85 < float(jnp.std(z)) < 1.15


def test_outliers_are_brought_in_and_flagged():
    y, sigma = band_rows(scale=0.0, sigma=2e-3, outliers=[(5, 0.3), (17, -0.25), (40, 3.0)])
    centre, scale, _ = fit_band(y, sigma, np.ones(y.size, bool))
    assert float(scale) < 1e-3                       # the outliers do not inflate the star's scale
    z, gamma = z_score(y, sigma, centre, scale)
    flagged = np.asarray(gamma) > 0.5
    assert set(np.flatnonzero(flagged)) == {5, 17, 40}
    assert np.all(np.abs(np.asarray(z)) < 8.0)        # where raw they were 150, 125 and 1500 noise widths
    core = np.ones(y.size, bool)
    core[[5, 17, 40]] = False
    plain = (y[core] - float(centre)) / np.hypot(float(scale), sigma[core])
    # a core row's Z score is the plain one, a little inside it in the tails, where the mixture's ε mass sits
    np.testing.assert_allclose(np.asarray(z)[core], plain, rtol=0.1, atol=0.02)
    assert np.all(np.abs(np.asarray(z)[core]) <= np.abs(plain) + 1e-9)


def test_the_map_is_strictly_increasing():
    """For given (μ, s) the Z score is strictly increasing in y: nothing is lost (the scales enter the context)."""
    y = np.linspace(-0.5, 0.5, 4001)
    z, _ = z_score(y, np.full(y.size, 2e-3), 0.0, 0.01)
    assert np.all(np.diff(np.asarray(z)) > 0)


@pytest.mark.slow
def test_padded_rows_and_absent_bands_are_ignored():
    y, sigma = band_rows(n=60, scale=0.02, sigma=1e-3, seed=1)
    flags = np.zeros((70, 3))
    flags[:60, 0] = 1                                      # G only; BP and RP absent
    mask = np.arange(70) < 60
    yy, ss = np.concatenate([y, np.full(10, 9.0)]), np.concatenate([sigma, np.ones(10)])
    z, gamma, band = star_inputs(yy, ss, flags, mask)
    assert list(np.asarray(band["present"])) == [True, False, False]
    assert np.all(np.asarray(z)[60:] == 0) and np.all(np.asarray(gamma)[60:] == 0)
    z0, _, _ = star_inputs(y, sigma, flags[:60], np.ones(60, bool))
    np.testing.assert_allclose(np.asarray(z)[:60], np.asarray(z0), atol=1e-9)


@pytest.fixture(scope="module")
def stars():
    return draw_stars(5, np.random.default_rng(3))[0]


@pytest.mark.slow
@pytest.mark.parametrize("skip", [0, 6])
def test_the_encoder_with_mixture_inputs_and_a_skip(stars, skip):
    config = EncoderConfig(width=32, depth=2, heads=4, n_frequencies=8, summary=8, inputs="mixture", skip=skip)
    model = StarEncoder(config, jax.random.PRNGKey(0))
    z = model.encode(pack(stars, ladder=(16,)))
    assert z.shape == (len(stars), config.output_size) and z.dtype == jnp.float32 and np.isfinite(z).all()
    np.testing.assert_allclose(z, model.encode(pack(stars, ladder=(1024,))), atol=2e-5)   # padding ignored
    b = pack(stars[:1])
    n = int(b["n_rows"][0])
    perm = np.random.default_rng(0).permutation(n)
    c = {k: v.copy() for k, v in b.items()}
    c["dt"][0, :n], c["values"][0, :n] = b["dt"][0, perm], b["values"][0, perm]
    np.testing.assert_allclose(model.encode(b), model.encode(c), atol=2e-5)               # row order ignored


def test_bad_input_options_are_refused():
    with pytest.raises(ValueError):
        EncoderConfig(inputs="magnitudes")
    with pytest.raises(ValueError):
        EncoderConfig(skip=-1)
