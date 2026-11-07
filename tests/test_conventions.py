"""Tests for conventions.py: frequency units, time system, PSD normalisation."""
import numpy as np
import pytest

from gaia_asteroseismology import conventions as C
from gaia_asteroseismology.population import Star
from gaia_asteroseismology.seismo import SeismicStar


def test_microhertz_per_day_is_exact():
    # 1 µHz = 1e-6 cycles/s * 86400 s/d
    assert C.PER_DAY_PER_MICROHERTZ == pytest.approx(1e-6 * 86400, rel=1e-15)


@pytest.mark.parametrize("nu", [0.01, 1.0, 3090.0, np.array([0.1, 2.0, 135.1])])
def test_frequency_round_trip(nu):
    assert np.allclose(C.per_day_to_microhertz(C.microhertz_to_per_day(nu)), nu, rtol=1e-14)


def test_one_cycle_per_day_in_microhertz():
    assert C.per_day_to_microhertz(1.0) == pytest.approx(11.574074074, rel=1e-10)


def test_scalar_in_scalar_out():
    assert np.ndim(C.microhertz_to_per_day(1.0)) == 0


def test_time_reference_is_2010_tcb():
    from astropy.time import Time
    assert C.TIME_SYSTEM == "TCB"
    assert Time("2010-01-01T00:00:00", scale="tcb").jd == C.TIME_REFERENCE_JD


def _variance_from_psd(model):
    f = np.geomspace(1e-7, 20.0, 400_001)
    return np.trapezoid(model.psd(f), f)


def _kernel_variance(model):
    return float(model.kernel().get_value(np.zeros(1))[0])


STARS = {
    "multi-mode LPV": Star(periods=np.array([200.0, 104.0, 70.0]), Qs=np.array([5.0, 20.0, 60.0]),
                           amps=np.array([0.15, 0.06, 0.03])),
    "solar-like giant": SeismicStar(numax=C.microhertz_to_per_day(1.0), amp=1.0, Q=30.0),
    "low-Q solar-like": SeismicStar(numax=C.microhertz_to_per_day(0.2), amp=0.5, Q=5.0),
}


@pytest.mark.parametrize("name", STARS)
def test_one_sided_psd_integrates_to_variance(name):
    """k(0) = ∫₀^∞ P(f) df: checks P(f) = √(8π) S(2πf) for every star model."""
    model = STARS[name]
    assert _variance_from_psd(model) == pytest.approx(_kernel_variance(model), rel=1e-3)
