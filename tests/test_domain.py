"""T1's domain (T1.1; lab notebook A30): the cuts on observables, the robust scale tracks the signal's rms, and the
selection is a function of the data alone."""
import numpy as np
import pytest

from gaia_asteroseismology.amortized.domain import T1, Domain, in_domain, observables, select
from gaia_asteroseismology.amortized.stream import draw_stars
from gaia_asteroseismology.simulation.template_prior import TemplatePrior


@pytest.fixture(scope="module")
def stars():
    prior = TemplatePrior(amplitude_range=(1e-3, 0.3), shape_range=(0.0, 0.0))
    return draw_stars(40, np.random.default_rng(34), prior=prior)[0]


def test_the_scale_tracks_the_signals_rms(stars):
    obs = observables(stars)
    a = np.array([s.theta[0] for s in stars])
    big = a > 0.03                                   # far above the noise: ŝ_G is the rms within its sampling scatter
    ratio = obs["scale"][big] / a[big]
    assert big.sum() >= 5 and 0.6 < np.median(ratio) < 1.4
    assert obs["n_g"].min() > 0 and np.all(np.isfinite(obs["scale"]))


def test_each_cut_removes_what_it_should(stars):
    obs = observables(stars)
    keep = in_domain(obs)
    log_l = np.log10(obs["L"])
    assert not np.any(keep & (obs["scale"] > T1.max_scale))
    assert not np.any(keep & ((log_l < T1.log_l[0]) | (log_l > T1.log_l[1])))
    assert np.all(in_domain(obs, Domain(log_l=(0, 9), teff=(0, 1e5), g=(0, 30), min_rows=0, max_scale=1e9)))
    assert len(select(stars)) == int(keep.sum())
