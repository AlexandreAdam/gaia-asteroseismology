"""The quiet stars' noise parts (``star_inference.noise_parts``): pairs at every lag recover a known white part,
fields' offset and slow part, and the held-out z by lag is calibrated under them and not under the white part alone."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import noise_parts as npt


def _stars(n_stars=300, seed=0, j=0.6e-3, kappa=0.8e-3, ell=40.0, tau_o=0.4e-3):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_stars):
        visits = np.sort(rng.uniform(0, 2000, 18))
        t = np.concatenate([[v, v + npt.FIELD_LAG, v + 0.25, v + 0.25 + npt.FIELD_LAG] for v in visits])
        field = np.tile([1, 2, 1, 2], visits.size)
        o_t = np.argsort(t)
        t, field = t[o_t], field[o_t]
        sigma = rng.uniform(0.4e-3, 0.8e-3, t.size)
        # the slow part: an Ornstein–Uhlenbeck process sampled at the epochs
        c = np.zeros(t.size)
        c[0] = rng.normal(0, kappa)
        for k in range(1, t.size):
            r = np.exp(-(t[k] - t[k - 1]) / ell)
            c[k] = r * c[k - 1] + rng.normal(0, kappa * np.sqrt(1 - r * r))
        o = rng.normal(0, tau_o, 2)
        y = rng.normal(0, sigma) + rng.normal(0, j, t.size) + o[field - 1] + c
        out.append((t, y, sigma))
    return out


def _pairs(stars, seed):
    rng = np.random.default_rng(seed)
    cols = [[], [], [], [], []]
    for i, (t, y, s) in enumerate(stars):
        d, v0, lag, p = npt.star_pairs(t, y, s, rng)
        for c, v in zip(cols, (d, v0, lag, p, np.full(d.size, i)), strict=True):
            c.append(v)
    return [np.concatenate(c) for c in cols]


def test_the_fields_come_from_the_106_minute_partner():
    t = np.array([0.0, npt.FIELD_LAG, 0.25, 3.0])
    assert npt.fields(t).tolist() == [1, 2, 0, 0]


@pytest.mark.slow      # about 80 s: two composite fits on synthetic stars
def test_the_parts_are_recovered_and_the_held_out_z_is_calibrated():
    d, v0, lag, p, _ = _pairs(_stars(seed=1), seed=2)
    th = npt.fit_parts(d, v0, lag, p, starts=(30.0,))
    assert abs(th["kappa"] / 0.8e-3 - 1) < 0.15
    assert abs(np.log(th["ell"] / 40.0)) < 0.4
    assert abs(th["tau_o"] / 0.4e-3 - 1) < 0.3
    assert abs(np.sqrt(th["s"] * 0.36e-6 + th["j"] ** 2) / np.sqrt(0.36e-6 + 0.36e-6) - 1) < 0.1
    ho = npt.z_by_lag(*_pairs(_stars(seed=3), seed=4)[:4], {"slow1": th})
    long = [v for v in ho["slow1"]["var_z"][-3:]]
    assert all(abs(v - 1) < 0.08 for v in long)
    assert all(v > 1.3 for v in ho["white"]["var_z"][-3:])


def test_gaussianised_z_is_standard_normal_under_its_own_model():
    rng = np.random.default_rng(3)
    nu = 4.0
    z = rng.standard_t(nu, 200_000) * np.sqrt((nu - 2) / nu)        # unit variance, heavy tails
    u = npt.gaussianised(z, nu)
    assert abs(np.var(z[np.abs(z) < 5]) - 1) > 0.05                # the clipped variance misleads
    assert abs(np.var(u) - 1) < 0.02 and abs(np.mean(np.abs(u) > 3) - 0.0027) < 0.001
    assert npt.gaussianised(z[:5]) is not None and np.allclose(npt.gaussianised(z[:5]), z[:5])
