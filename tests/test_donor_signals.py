"""The out-of-distribution gold sample's signals (``simulation.donor_signals``, study 104): a Kepler giant's light curve
read at Gaia's epochs, missing where Kepler has no point; model N's draws; the prior that scales them to the training
prior's amplitude; and the pool's missing rows dropped."""
import numpy as np

from gaia_asteroseismology.conventions import microhertz_to_per_day
from gaia_asteroseismology.simulation.donor_signals import (
    MAX_GAP,
    T_GAIA_START,
    DonorPrior,
    Donors,
    KeplerSignal,
)
from gaia_asteroseismology.tasks.grid_refinement import donor_rows


def _donors(n=3):
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 1400.0, 1 / 12)
    lc = [np.sin(2 * np.pi * 0.1 * t) + 0.1 * rng.standard_normal(t.size) for _ in range(n)]
    terms = np.array([[0.01, 0.1, 20.0], [0.005, 0.12, 20.0], [0.003, 0.01, 0.5]] * n)
    return Donors(kic=np.arange(n), numax_yu=np.full(n, 1.2), dnu_yu=np.full(n, 0.25), time=np.concatenate([t] * n),
                  flux=np.concatenate(lc), start=np.arange(n) * t.size, count=np.full(n, t.size), terms_n=terms,
                  start_n=np.arange(n) * 3, count_n=np.full(n, 3), nu_n=np.full(n, microhertz_to_per_day(1.2)),
                  has_n=np.ones(n, bool))


def test_a_kepler_signal_is_the_nearest_bin_and_missing_beyond_the_light_curve():
    d = _donors()
    sig = d.signal("kepler", 1, 0.004)
    assert isinstance(sig, KeplerSignal) and np.isclose(sig.flux.std(), 0.004)
    t = T_GAIA_START + np.array([10.0, 10.0 + 1 / 24, 1500.0])          # inside, inside, after Kepler's 1400 days
    y = sig.draw(t, np.zeros(3, int), np.random.default_rng(1))
    assert np.isfinite(y[:2]).all() and np.isnan(y[2])
    j = np.argmin(np.abs(sig.time - (sig.time[0] + 10.0)))
    assert np.isclose(y[0], sig.flux[j]) and MAX_GAP < 1
    assert np.allclose(sig.draw(t[:1], np.array([1]), None), 1.4 * y[0])     # BP at the pulsation band ratio
    tr = sig.truth()
    assert np.isclose(tr["numax"], microhertz_to_per_day(1.2)) and tr["nested_template_total_rms"] == 0.004
    assert 0.5 < tr["nested_template_dnu_factor"] < 2.0


def test_model_n_draws_have_the_giant_s_truth_and_the_prior_sets_the_amplitude():
    d = _donors()
    prior = DonorPrior(d, "N")
    sig = prior.draw(np.random.default_rng(2))
    assert np.isclose(sig.amplitude, np.sqrt(sum(s ** 2 for s, _, _ in sig.terms)))
    assert np.isclose(sig.truth()["numax"], microhertz_to_per_day(1.2)) and sig.truth()["Q"] == 10.0
    y = sig.draw(np.linspace(0, 1000, 80), np.zeros(80, int), np.random.default_rng(3))
    assert np.isfinite(y).all()


def test_the_pool_drops_the_rows_a_donor_cannot_give():
    rows = {"value": np.array([1.0, np.nan, 2.0]), "time": np.array([0.0, 1.0, 2.0]), "band": np.array([0, 0, 1])}
    out = donor_rows(rows)
    assert out["time"].tolist() == [0.0, 2.0] and out["band"].tolist() == [0, 1]
