"""Tests for observations/epochs.py and the Gaia DR4 sampler's conformance to it."""
import numpy as np
import pytest

from gaia_asteroseismology.coordinates import ecliptic_to_unit_vector
from gaia_asteroseismology.observations import Epochs, Sampler
from gaia_asteroseismology.simulation import GaiaDR4Sampler


# ---------------------------------------------------------------- Epochs
def test_epochs_basic_properties():
    ep = Epochs(t=[1.0, 2.5, 4.0], fov=[1, 2, 1])
    assert ep.n == len(ep) == 3
    assert ep.T == 3.0
    assert ep.t.dtype == np.float64 and ep.fov.dtype == np.int8
    assert not ep.has_scan_angle


def test_epochs_defaults_fov_to_unknown():
    assert np.all(Epochs(t=[0.0, 1.0]).fov == -1)


def test_epochs_are_immutable_and_copied():
    t = np.array([0.0, 1.0, 2.0])
    ep = Epochs(t)
    t[0] = 99.0
    assert ep.t[0] == 0.0
    with pytest.raises(ValueError):
        ep.t[0] = 5.0
    with pytest.raises(AttributeError):
        ep.t = np.zeros(3)


@pytest.mark.parametrize("kwargs, msg", [
    (dict(t=[2.0, 1.0]), "sorted"),
    (dict(t=[0.0, np.nan]), "non-finite"),
    (dict(t=[[0.0, 1.0]]), "1-D"),
    (dict(t=[0.0, 1.0], fov=[1]), "fov has shape"),
    (dict(t=[0.0, 1.0], fov=[1, 3]), "fov values"),
    (dict(t=[0.0, 1.0], psi=[0.1]), "psi has shape"),
])
def test_epochs_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        Epochs(**kwargs)


def test_empty_epochs():
    ep = Epochs(np.empty(0))
    assert ep.n == 0 and ep.T == 0.0


# ---------------------------------------------------------------- Gaia DR4 sampler
@pytest.fixture(scope="module")
def gaia():
    return GaiaDR4Sampler()


U_RIDGE = ecliptic_to_unit_vector(240.0, 45.0)


def test_gaia_sampler_follows_protocol(gaia):
    assert isinstance(gaia, Sampler)
    ep = gaia.epochs(U_RIDGE, np.random.default_rng(0))
    assert isinstance(ep, Epochs) and ep.n > 50
    assert set(np.unique(ep.fov)) <= {1, 2}


def test_gaia_sampler_owns_no_generator(gaia):
    assert not any(isinstance(v, np.random.Generator) for v in vars(gaia).values())


def test_same_generator_same_epochs(gaia):
    a = gaia.epochs(U_RIDGE, np.random.default_rng(3))
    b = gaia.epochs(U_RIDGE, np.random.default_rng(3))
    assert np.array_equal(a.t, b.t) and np.array_equal(a.fov, b.fov)


def test_stream_matches_the_old_owned_generator(gaia):
    """Sharing one generator across calls reproduces the pre-M1.2 Sampler(seed) behaviour."""
    rng = np.random.default_rng(42)
    new = [gaia.epochs(U_RIDGE, rng).t for _ in range(3)]
    old_rng = np.random.default_rng(42)
    old = [gaia.scanning_law.transits(U_RIDGE, gaps=gaia.gaps, transit_loss=0.2, rng=old_rng)[0]
           for _ in range(3)]
    assert all(np.array_equal(a, b) for a, b in zip(new, old, strict=True))


def test_scan_angle_on_request(gaia):
    ep = gaia.epochs(U_RIDGE, np.random.default_rng(1), scan_angle=True)
    assert ep.has_scan_angle and ep.psi.shape == ep.t.shape


def test_transit_loss_is_a_parameter(gaia):
    assert gaia.transit_loss == 0.2
    none_lost = GaiaDR4Sampler(transit_loss=0.0)
    full = none_lost.epochs(U_RIDGE, np.random.default_rng(0))
    kept = gaia.epochs(U_RIDGE, np.random.default_rng(0))
    assert kept.n < full.n and set(kept.t) <= set(full.t)
    assert abs(kept.n / full.n - 0.8) < 0.1
    with pytest.raises(ValueError):
        GaiaDR4Sampler(transit_loss=1.0)
