"""Batched class grids (design M5d.3): padded stars give the evidences of one star at a time."""
import numpy as np
import pytest

from gaia_asteroseismology.observations.lightcurve import LightCurve
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.population_inference.evidence_priors import PopulationPriors
from gaia_asteroseismology.star_inference.batched_evidence import class_grids, constant_grids, pack
from gaia_asteroseismology.star_inference.class_evidence import class_grid, constant_grid
from gaia_asteroseismology.star_inference.class_priors import (
    one_mode_cells,
    one_mode_log_mass,
    solar_like_cells,
)
from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.marginal_likelihood import marginal_loglike
from gaia_asteroseismology.star_inference.multiband import MultibandSolver
from gaia_asteroseismology.star_inference.signal_models import mode_kernel

SOLAR = dict(width=2.0, ln_step=0.08, n_linewidth=2, n_dnu_factor=3, tail_step=0.3)
MODE = dict(ln_step=1.2, oversample=0.25)


def make(source_id, n, seed, instrument=None):
    rng = np.random.default_rng(seed)
    tj = np.sort(rng.uniform(1700, 3580, n))
    t, band = np.repeat(tj, 3), np.tile([0, 1, 2], n)
    keep = rng.uniform(size=t.size) > 0.1                       # some transits lack a band
    keep[::3] = True
    t, band = t[keep], band[keep]
    fov = rng.integers(1, 3, t.size)
    psi = rng.uniform(0, 2 * np.pi, t.size)
    rel = 3e-3 * rng.standard_normal(t.size) + 4e-3 * np.sin(2 * np.pi * 0.021 * t)
    f_ref = np.array([1e4, 6e3, 8e3])[band]
    lc = LightCurve.from_arrays(source_id, t, f_ref * (1 + rel), f_ref * 3e-3, band, fov=fov, psi=psi)
    src = Source(source_id, 10.0, 20.0, L=300.0, Teff=4300.0)
    return star_data(lc, src, instrument), src


@pytest.mark.slow
def test_padded_multiband_woodbury_equals_unpadded():
    star, _ = make(1, 25, 0)
    a = pack(star, 96, 40, 48)
    kernel = mode_kernel(4e-3, 0.02, 1e-3)
    var = star.instrument.noise_variance(star.sigma, star.band)
    ref = marginal_loglike(MultibandSolver(kernel, star.t, star.band, np.sqrt(var), star.ratio), star.y, star.X,
                           star.prior_var).log_likelihood
    solver = MultibandSolver(kernel, None, a.band, np.sqrt(a.base), a.ratio, transit=a.transit, times=a.times,
                             row_mask=a.row_mask, transit_mask=a.transit_mask)
    got = marginal_loglike(solver, a.y, a.X, a.prior_var).log_likelihood
    assert float(got) == pytest.approx(float(ref), abs=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("outliers", [False, True])
def test_batched_grids_equal_one_star_at_a_time(outliers):
    inst = InstrumentModel(outlier_rate=0.02, outlier_scale=10.0, outlier_floor=0.3) if outliers else None
    pairs = [make(k, n, k, inst) for k, n in ((1, 20), (2, 27), (3, 33))]
    stars, sources = [p[0] for p in pairs], [p[1] for p in pairs]
    priors = [PopulationPriors()(s) for s in sources]
    solar = [solar_like_cells(sp, **SOLAR) for sp, _ in priors]
    mode = []
    for st, (_, op) in zip(stars, priors, strict=True):
        c = one_mode_cells(st.T, **MODE)
        mode.append(type(c)(c.parameters, c.values, one_mode_log_mass(c, op), c.area, c.fisher_point, c.lower,
                            c.upper))
    for name, cells, amps in (("solar_like", solar, [sp.amplitude for sp, _ in priors]),
                              ("mode", mode, [op.amplitude for _, op in priors])):
        batch = class_grids(stars, name, cells, amps, chunk=16)
        for st, c, a, b in zip(stars, cells, amps, batch, strict=True):
            one = class_grid(st, name, c, a)
            np.testing.assert_allclose(b.log_likelihood, one.log_likelihood, rtol=0, atol=1e-8)
            np.testing.assert_allclose(b.sigma_hat, one.sigma_hat, rtol=1e-8)
            assert b.log_evidence == pytest.approx(one.log_evidence, abs=1e-8)
    for st, b in zip(stars, constant_grids(stars), strict=True):
        assert b.log_evidence == pytest.approx(constant_grid(st).log_evidence, abs=1e-8)


@pytest.mark.slow
def test_analyse_set_in_batches_equals_one_star_at_a_time():
    from gaia_asteroseismology.star_inference.evidence_pipeline import analyse_set
    lcs, srcs = [], []
    for k, n in ((1, 18), (2, 26), (3, 22)):
        rng = np.random.default_rng(k)
        tj = np.sort(rng.uniform(1700, 3580, n))
        t, band = np.repeat(tj, 3), np.tile([0, 1, 2], n)
        f_ref = np.array([1e4, 6e3, 8e3])[band]
        rel = 3e-3 * rng.standard_normal(t.size)
        lcs.append(LightCurve.from_arrays(k, t, f_ref * (1 + rel), f_ref * 3e-3, band,
                                          fov=rng.integers(1, 3, t.size), psi=rng.uniform(0, 6.28, t.size)))
        srcs.append(Source(k, 10.0, 20.0, L=300.0, Teff=4300.0))
    srcs.append(Source(4, 10.0, 20.0))                                   # no L, Teff: constant class only
    rng = np.random.default_rng(4)
    t = np.repeat(np.sort(rng.uniform(1700, 3580, 15)), 3)
    lcs.append(LightCurve.from_arrays(4, t, 1e4 * (1 + 3e-3 * rng.standard_normal(t.size)), 30.0 * np.ones(t.size),
                                      np.tile([0, 1, 2], 15)))
    grid = {"solar": SOLAR, "mode": MODE}
    one = analyse_set(lcs, srcs, PopulationPriors(), grid=grid)
    batched = analyse_set(lcs, srcs, PopulationPriors(), grid=grid, batch=2)
    assert [r.source_id for r in batched] == [1, 2, 3, 4] and batched[3].status == "no_luminosity"
    for a, b in zip(one, batched, strict=True):
        assert a.status == b.status
        for k in a.grids:
            assert b.grids[k].log_evidence == pytest.approx(a.grids[k].log_evidence, abs=1e-8)
