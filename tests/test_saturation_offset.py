"""The saturation offset from the error ratio: recovered on stars where saturation raises both flux and error and
lasts days, and removed from the day-scale covariance."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import saturation_offset as so


def _stars(rng, n_stars=200, n_tr=80):
    """Transits in visits of two 1.8-h-apart pairs every ~30 d; in a third of the visits the star saturates (share 1):
    its flux +4 ppt, its error ×3."""
    sid, t, share = [], [], []
    for s in range(n_stars):
        v = np.repeat(np.sort(rng.uniform(1700, 3600, n_tr // 4)), 4) + np.tile([0, 0.075, 1.0, 1.075], n_tr // 4)
        sat = np.repeat(rng.random(n_tr // 4) < 1 / 3, 4)
        sid.append(np.full(n_tr, s)), t.append(v), share.append(sat.astype(float))
    sid, t, share = np.concatenate(sid), np.concatenate(t), np.concatenate(share)
    rel_err = 1e-3 * np.where(share > 0.5, 3.0, 1.0)
    flux = 1 + 4e-3 * share + rel_err * rng.normal(size=t.size)
    return sid, t, share, flux, flux * rel_err


def test_the_relation_recovers_the_offset_and_removes_the_day_scale_covariance():
    rng = np.random.default_rng(5)
    sid, t, share, flux, err = _stars(rng)
    g = np.full(t.size, 11.2)
    rel, ratio, e = so.star_relative(sid, flux, err)
    ok = so.usable(rel, ratio, g)
    rel_fit = so.fit(g, ratio, rel, ok)
    b = so.apply(rel_fit, g, ratio)
    base = np.median(rel[ok & (share < 0.5)])
    assert np.median(b[ok & (share > 0.5)]) - np.median(b[ok & (share < 0.5)]) == pytest.approx(4.0, abs=0.6)
    assert abs(np.median(rel[ok & (share < 0.5)] - b[ok & (share < 0.5)])) < 0.3 + abs(base)
    cov = so.lag_covariance(sid, t, [rel, rel - b], e, ok, (0.3, 3.0))
    c = so.estimate(cov)
    assert c[0] > 0.5 and abs(c[1]) < 0.3 * c[0]
    boot = so.bootstrap(cov, draws=50)
    assert boot.shape == (50, 2) and np.all(np.isfinite(boot))


def test_apply_is_zero_outside_the_relation():
    r = so.fit(np.array([11.2] * 30), np.full(30, 2.2), np.full(30, 3.0), np.ones(30, bool))
    out = so.apply(r, np.array([11.2, 9.0, 12.5]), np.array([2.2, 2.2, 2.2]))
    assert out.tolist() == [3.0, 0.0, 0.0]


def test_fit_form_recovers_amplitude_and_threshold():
    rng = np.random.default_rng(3)
    x = rng.uniform(0.7, 5.0, 20000)
    err = np.full(x.size, 0.5)
    rel = so.form(x, 2.0, 1.4) + err * rng.normal(size=x.size)
    p = so.fit_form(x, rel, err, np.ones(x.size, bool))
    assert p["amplitude"] == pytest.approx(2.0, abs=0.08) and p["threshold"] == pytest.approx(1.4, abs=0.04)
    assert p["chi2_drop"] > 0 and p["n"] == x.size
    b = so.apply_form(p, np.array([1.0, np.nan, 100.0]))
    assert b[0] == 0 and b[1] == 0 and b[2] == pytest.approx(p["amplitude"], rel=1e-3)
