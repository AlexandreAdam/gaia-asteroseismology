"""Eclipses against the star's own model (``star_inference.eclipse_test``): the closed-form leave-one-out residuals equal
the brute-force ones; the robust pass finds a planted dimming that the first pass's fit partly absorbs; a planted eclipse
seen in five or more visits is found at its period and passes the shuffles, random dimmings do not; dimmings in a single visit
are one event and no eclipse."""
import numpy as np

from gaia_asteroseismology.star_inference import eclipse_test as et


def _cov(t, scale=20.0, amp=1.0, noise=0.3):
    d = np.abs(t[:, None] - t[None, :])
    return amp**2 * np.exp(-d / scale) + noise**2 * np.eye(t.size)


def _times(rng, visits=55):
    """Gaia-like: visits 20–50 days apart (irregular, as the scanning law's), each a few transits over two days."""
    starts = np.cumsum(rng.uniform(20, 50, visits))
    return np.sort(np.concatenate([s + rng.uniform(0, 2, rng.integers(3, 6)) for s in starts]))


def test_the_closed_form_equals_leaving_each_epoch_out():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 300, 40))
    c = _cov(t)
    y = rng.multivariate_normal(np.zeros(t.size), c)
    z = et.loo(c, y)
    for i in (0, 7, 23):
        k = np.arange(t.size) != i
        w = np.linalg.solve(c[np.ix_(k, k)], c[k, i])
        mu, var = w @ y[k], c[i, i] - c[i, k] @ w
        assert np.isclose(z[i], (y[i] - mu) / np.sqrt(var))


def test_a_whole_visit_in_eclipse_stands_out_against_the_other_visits():
    """Each epoch's own visit would predict it (strongly correlated within two days); the other visits do not."""
    rng = np.random.default_rng(1)
    t = _times(rng, 30)
    c = _cov(t)
    y = rng.multivariate_normal(np.zeros(t.size), c)
    v = et.visits(t)
    counts = np.bincount(v)
    dimming = np.flatnonzero(v == int(np.flatnonzero(counts >= 3)[len(counts) // 3]))     # a visit of 3+ epochs, all of it
    y[dimming] -= 6.0
    assert np.min(et.loo(c, y)[dimming]) > -et.K_DIMMING                       # a single epoch's: blind to it
    z = et.robust_residuals(c, y, t)
    assert np.all(z[dimming] < -et.K_DIMMING) and np.sum(np.abs(np.delete(z, dimming)) > et.K_DIMMING) <= 1


def test_a_planted_eclipse_is_found_and_random_dimming_is_not():
    rng = np.random.default_rng(2)
    t = _times(rng)
    z = rng.normal(0, 1, t.size)
    eclipse = ((t / 123.4) % 1) < 0.15                     # long enough for five or more visits to catch it
    z[eclipse] = -8.0
    assert len(set(et.visits(t)[eclipse])) >= 5
    r = et.eclipse_test(t, z, n_shuffles=99)
    assert r["eclipse"] and abs(r["period"] - 123.4) < 1.5 and r["score"] >= 5
    z2 = rng.normal(0, 1, t.size)
    z2[rng.choice(t.size, 6, replace=False)] = -6.0
    assert not et.eclipse_test(t, z2)["eclipse"]


def test_dimming_in_a_single_visit_is_no_eclipse():
    """Every dimming in one visit: one event, however many epochs show it (2026-12-04: two such stars passed when epochs were
    counted and shuffled one by one)."""
    rng = np.random.default_rng(3)
    t = _times(rng)
    z = rng.normal(0, 1, t.size)
    v = et.visits(t)
    z[v == v[t.size // 2]] = -6.0
    r = et.eclipse_test(t, z)
    assert r["events"] <= 2 and not r["eclipse"]          # the visit's event, and at most one chance dimming
