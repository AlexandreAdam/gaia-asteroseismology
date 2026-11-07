"""Tests for stars/star_model.py and the conformance of both star classes to StarModel."""
import numpy as np
import pytest
from celerite2 import terms

from gaia_asteroseismology.conventions import microhertz_to_per_day
from gaia_asteroseismology.population import Star
from gaia_asteroseismology.seismo import SeismicStar, seismic_kernel
from gaia_asteroseismology.stars import SHOMode, StarModel, kernel_from_modes, modes_as_arrays
from gaia_asteroseismology.stars.star_model import psd_of

MODELS = {
    "multi-mode LPV": Star(periods=np.array([200.0, 104.0, 70.0]), Qs=np.array([5.0, 20.0, 60.0]),
                           amps=np.array([0.15, 0.06, 0.03])),
    "solar-like giant": SeismicStar(numax=microhertz_to_per_day(1.0), amp=1.0, Q=30.0),
    "solar-like, 2 side modes, no granulation": SeismicStar(
        numax=microhertz_to_per_day(0.3), amp=0.5, Q=8.0, n_side=2, gran_amp=0.0, dnu_factor=1.04),
}
TAU = np.concatenate([[0.0], np.geomspace(1e-2, 2000.0, 60)])


@pytest.mark.parametrize("name", MODELS)
def test_conforms_to_protocol(name):
    assert isinstance(MODELS[name], StarModel)


@pytest.mark.parametrize("name", MODELS)
def test_kernel_object_equals_kernel_parameters(name):
    m = MODELS[name]
    rebuilt = kernel_from_modes(m.kernel_terms())
    assert np.array_equal(m.kernel().get_value(TAU), rebuilt.get_value(TAU))


@pytest.mark.parametrize("name", MODELS)
def test_variance_is_sum_of_mode_variances(name):
    """k(0) = Σ σ_m² and ∫ P(f) df = k(0): parameters, kernel and PSD agree."""
    m = MODELS[name]
    sigma, _, _ = modes_as_arrays(m.kernel_terms())
    k0 = m.kernel().get_value(np.zeros(1))[0]
    assert k0 == pytest.approx(np.sum(sigma**2), rel=1e-12)
    f = np.geomspace(1e-7, 20.0, 400_001)
    assert np.trapezoid(psd_of(m, f), f) == pytest.approx(k0, rel=1e-3)
    assert np.array_equal(psd_of(m, f[:100]), m.psd(f[:100]))


def test_star_kernel_unchanged_from_direct_construction():
    m = MODELS["multi-mode LPV"]
    k = None
    for P, Q, a in zip(m.periods, m.Qs, m.amps, strict=True):
        term = terms.SHOTerm(sigma=a, rho=P, Q=Q)
        k = term if k is None else k + term
    assert np.array_equal(m.kernel().get_value(TAU), k.get_value(TAU))


@pytest.mark.parametrize("kw", [dict(), dict(n_side=2, gran_amp=0.0, dnu_factor=1.04),
                                dict(side_amp=0.4, gran_amp=0.8)])
def test_seismic_template_matches_seismic_star(kw):
    """The likelihood template (seismo.seismic_kernel) and SolarLike star share one kernel."""
    f0, a, Q = microhertz_to_per_day(1.3), 0.8, 25.0
    star = SeismicStar(numax=f0, amp=a, Q=Q, **kw)
    assert np.allclose(star.kernel().get_value(TAU), seismic_kernel(f0, a, Q, **kw).get_value(TAU),
                       rtol=1e-12, atol=0)


def test_seismic_modes_sit_at_numax_plus_k_dnu():
    star = MODELS["solar-like giant"]
    modes = star.kernel_terms()
    freqs = [m.frequency for m in modes[:3]]
    assert np.allclose(freqs, star.mode_freqs, rtol=1e-14)
    assert modes[1].sigma == star.amp and modes[0].sigma == star.side_amp * star.amp
    assert modes[-1].Q == pytest.approx(1 / np.sqrt(2))      # granulation background


def test_params_round_trip():
    star = MODELS["solar-like, 2 side modes, no granulation"]
    p = star.params
    assert p["dnu"] == pytest.approx(star.dnu)
    clone = SeismicStar(**{k: v for k, v in p.items() if k != "dnu"})
    assert clone.kernel_terms() == star.kernel_terms()
    lpv = MODELS["multi-mode LPV"]
    assert Star(**lpv.params).kernel_terms() == lpv.kernel_terms()


def test_sho_mode():
    m = SHOMode(0.1, 20.0, 31.4159)
    assert m.frequency == 0.05 and m.lifetime == pytest.approx(200.0, rel=1e-5)
    with pytest.raises(ValueError):
        SHOMode(0.1, -1.0, 5.0)
    with pytest.raises(ValueError):
        SHOMode(0.1, 1.0, 0.0)
    with pytest.raises(ValueError):
        kernel_from_modes(())
    s, r, q = modes_as_arrays([m, SHOMode(0.2, 5.0, 2.0)])
    assert s.tolist() == [0.1, 0.2] and r.tolist() == [20.0, 5.0] and q.tolist() == [31.4159, 2.0]
