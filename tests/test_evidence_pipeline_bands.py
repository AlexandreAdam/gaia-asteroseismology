"""The single-band toggle (decided 2026-11-20: T1's first run on G alone): the likelihood sees only G's rows, and is
then the single-band likelihood of those rows."""
import numpy as np

from gaia_asteroseismology.observations import Band, LightCurve
from gaia_asteroseismology.star_inference.evidence_pipeline import star_data


def _lightcurve():
    rng = np.random.default_rng(0)
    n = 60
    t = np.sort(rng.uniform(0, 2000, n))
    t3 = np.repeat(t, 3)
    band = np.tile([Band.G, Band.BP, Band.RP], n)
    flux = 1e5 * (1 + 0.01 * np.sin(2 * np.pi * t3 / 30)) * np.where(band == Band.G, 1.0, 0.6)
    err = np.full(3 * n, 50.0)
    return LightCurve.from_arrays(1, t3, flux, err, band=band)


def test_single_band_keeps_only_g_rows_and_its_likelihood_is_finite():
    lc = _lightcurve()
    every, g_only = star_data(lc), star_data(lc, bands=("G",))
    assert set(np.unique(every.band)) == {0, 1, 2} and set(np.unique(g_only.band)) == {0}
    assert len(g_only.t) == len(lc.in_band(Band.G)) == len(every.t) // 3
    from gaia_asteroseismology.star_inference.signal_models import MODELS
    theta = (1 / 30.0, 0.002)                                  # a mode: frequency, linewidth [d⁻¹]
    ll_g, ll_all = (float(s.loglike(MODELS["mode"], theta, 0.01)) for s in (g_only, every))
    assert np.isfinite(ll_g) and np.isfinite(ll_all) and ll_g != ll_all


def test_in_bands_selects_a_set_of_bands():
    lc = _lightcurve()
    assert len(lc.in_bands(("G", "RP"))) == 2 * len(lc.in_band(Band.G))
    assert len(lc.in_bands((Band.G, Band.BP, Band.RP))) == len(lc)
