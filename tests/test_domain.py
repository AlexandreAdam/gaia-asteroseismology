"""T1's domain (T1.1; lab notebook A30): the cuts on observables, the robust scale tracks the signal's rms, and the
selection is a function of the data alone."""
import numpy as np
import pytest

from gaia_asteroseismology.amortized.domain import in_domain, observables, select
from gaia_asteroseismology.amortized.stream import draw_stars
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.stars.selection import T1, Domain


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
    assert np.all(in_domain(obs, Domain(log_l=(0, 9), teff=(0, 1e5), g=(0, 30), min_rows=0, max_scale=1e9, hot=None)))
    assert len(select(stars)) == int(keep.sum())


def test_the_training_stream_can_be_filtered_to_the_domain():
    """The loader keeps only the stars of the domain (``domain=T1``), in its workers or in-process."""
    from gaia_asteroseismology.amortized.loader import TrainingLoader
    with TrainingLoader(None, seed=1, batch_size=8, n_workers=0, pool_batches=2, domain=T1) as loader:
        batch = next(iter(loader))
    from gaia_asteroseismology.amortized.stream import CONTEXT
    assert 1 <= batch["values"].shape[0] <= 8
    log_l = np.log10(batch["context"][:, CONTEXT.index("L")])
    teff = batch["context"][:, CONTEXT.index("Teff")]
    assert np.all((log_l >= T1.log_l[0]) & (log_l <= T1.log_l[1]))           # every star is inside the domain
    assert np.all(T1.inside(log_l, teff))


def test_t1s_cuts_are_the_decided_ones():
    """Audit C2: T1's domain as decided (lab notebook A30; PLAN T1.1, 2026-11-17; the band along the giant branch,
    2026-12-02, its top raised to ℓ 3.4 on 2026-12-03), not only self-consistent; the box before kept as "t1-box"."""
    from gaia_asteroseismology.stars.selection import DOMAINS, T1, T1_BOX
    assert T1.log_l == (2.0, 3.4) and T1.teff == (3300.0, 5200.0) and T1.g == (8.0, 13.0) and T1.hot == (3.6802, -0.0816)
    assert T1.min_rows == 30 and T1.max_scale == 0.1 and DOMAINS["t1"] is T1
    np.testing.assert_allclose(T1.hot_edge([2.0, 3.2, 3.4]), [4789, 3822, 3681], atol=2)          # dr29's edge, 300 K above the ridge
    assert T1.inside(2.5, 4200) and not T1.inside(2.5, 4500) and not T1.inside(1.9, 4000) and T1.inside(3.3, 3500) and not T1.inside(3.5, 3500)
    assert T1_BOX.log_l == (2.5, 3.7) and T1_BOX.hot is None and DOMAINS["t1-box"] is T1_BOX
    assert T1_BOX.inside(3.0, 5100) and np.all(T1_BOX.hot_edge([2.5, 3.7]) == 5200.0)


def test_the_band_is_the_population_fits_selection():
    """The band's sloped hot edge in ``exponent_fit``'s selection: a star on either side of it, and P matching a direct
    Monte Carlo of the cut."""
    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    from gaia_asteroseismology.stars.selection import T1
    box = T1.selection_box(LOG_TEFF_SUN)
    ef.Survey.build([ef.components_from_truth([1.5, 0.5])], [2.5], [np.log10(4200) - LOG_TEFF_SUN], [np.nan], box=box)
    with pytest.raises(ValueError, match="outside"):
        ef.Survey.build([ef.components_from_truth([1.5, 0.5])], [2.5], [np.log10(4500) - LOG_TEFF_SUN], [np.nan],
                        box=box)
    m = np.array([[2.9, np.log10(4100) - LOG_TEFF_SUN]])
    V = np.array([[[0.04, 0.003], [0.003, 0.0009]]])
    log_p = float(ef.selection_log_prob(m, V, np.asarray(box)[None])[0])
    x = np.random.default_rng(0).multivariate_normal(m[0], V[0], 400_000)
    mc = np.mean(T1.inside(x[:, 0], 10 ** (x[:, 1] + LOG_TEFF_SUN)))
    assert abs(np.exp(log_p) - mc) < 3e-3


def test_a_selection_is_named_and_none_is_explicit():
    from gaia_asteroseismology.stars.selection import DEFAULT, T1_BOX, domain
    assert DEFAULT == "t1" and domain("t1") is T1 and domain("t1-box") is T1_BOX
    assert domain("none") is None
    with pytest.raises(ValueError, match="name the selection"):
        domain("")
    with pytest.raises(ValueError, match="one of"):
        domain("t2")


def test_a_simulated_population_must_cover_the_cut():
    from gaia_asteroseismology.stars.selection import T1_BOX, require_covered
    require_covered(T1, (1.8, 3.6), "DR4's table")                 # covers the band
    require_covered(T1_BOX, (2.2, 4.0), "the December list")      # covers the box
    require_covered(None, (3.0, 3.1), "anything")                 # no cut, nothing to cover
    with pytest.raises(ValueError, match="does not cover"):
        require_covered(T1, (2.2, 4.0), "the December list")      # the band reaches ℓ 2.0
