"""The per-star step of the pipeline: light curves → class evidences (M5.5a)."""
import numpy as np
import pytest

from gaia_asteroseismology.observations.lightcurve import LightCurve
from gaia_asteroseismology.observations.source import Source
from gaia_asteroseismology.population_inference.evidence_priors import (
    PopulationPriors,
    class_priors,
)
from gaia_asteroseismology.population_inference.population_model import default_population
from gaia_asteroseismology.simulation.waveforms import ModeSignal
from gaia_asteroseismology.star_inference.evidence_pipeline import (
    analyse_set,
    analyse_star,
    centred_rows,
    evidence_table,
    star_data,
)
from gaia_asteroseismology.star_inference.likelihood_grid import class_probabilities

COARSE = dict(solar=dict(width=2.0, ln_step=0.05, n_linewidth=3, tail_step=0.2),
              mode=dict(ln_step=0.6))


def make(source_id=1, signal=None, n=30, seed=0, psi=True, L=300.0, Teff=4300.0):
    """A star in Gaia flux: three bands per transit, both FoVs, a scan angle per transit."""
    rng = np.random.default_rng(seed)
    tj = np.sort(rng.uniform(1700, 3580, n))
    t, band = np.repeat(tj, 3), np.tile([0, 1, 2], n)
    fov = np.repeat(rng.integers(1, 3, n), 3)
    ang = np.repeat(rng.uniform(0, 2 * np.pi, n), 3)
    rel = 3e-3 * rng.standard_normal(t.size) + (0 if signal is None else signal.draw(t, band, rng))
    f_ref = np.array([1e4, 6e3, 8e3])[band]
    lc = LightCurve.from_arrays(source_id, t, f_ref * (1 + rel), f_ref * 3e-3, band,
                                fov=fov, psi=ang if psi else None)
    return lc, Source(source_id, 10.0, 20.0, L=L, Teff=Teff)


def test_rows_are_centred_per_band():
    lc, _ = make()
    t, band, y, sigma, fov, psi = centred_rows(lc)
    for b in (0, 1, 2):
        assert abs(np.median(y[band == b])) < 1e-3
    assert np.allclose(sigma, 3e-3, rtol=0.05)


def test_nuisance_columns_follow_what_the_data_have():
    lc, src = make()
    assert star_data(lc, src).X.shape[1] == 42                # band and FoV offsets, blend harmonics
    lc, src = make(psi=False)
    assert star_data(lc, src).X.shape[1] < 42                 # no scan angle: no blend harmonics


@pytest.mark.slow
def test_one_star_gives_every_class_and_finds_its_mode():
    lc, src = make(signal=ModeSignal(0.02, 0.021, 0.0))
    res = analyse_star(lc, src, PopulationPriors(), grid=COARSE)
    assert res.status == "ok" and set(res.grids) == {"constant", "mode", "solar_like"}
    assert class_probabilities(res.grids)["mode"] > 0.99
    best = res.grids["mode"].best()
    assert best["frequency"] == pytest.approx(0.021, abs=1 / res.baseline)


def test_priors_are_the_population_models():
    _, src = make()
    solar, one = PopulationPriors()(src)
    ref_solar, ref_one = class_priors(default_population(), src.L, src.Teff)
    assert solar == ref_solar and one == ref_one


def test_a_star_without_luminosity_keeps_its_constant_class_only():
    lc, src = make(L=np.nan)
    res = analyse_star(lc, src, PopulationPriors(), grid=COARSE)
    assert res.status == "no_luminosity" and set(res.grids) == {"constant"}


class FailingPriors(PopulationPriors):
    def __call__(self, source):
        if source.source_id == 2:
            raise RuntimeError("no prior")
        return super().__call__(source)


@pytest.mark.slow
def test_a_set_keeps_order_and_isolates_failures():
    stars = [make(source_id=i, seed=i) for i in (1, 2, 3)]
    res = analyse_set([s[0] for s in stars], [s[1] for s in stars], FailingPriors(), grid=COARSE)
    assert [r.source_id for r in res] == [1, 2, 3]
    assert res[0].status == "ok" and res[2].status == "ok" and res[1].status.startswith("error")
    table = evidence_table(res)
    assert np.isnan(table["log_z_mode"][1]) and np.isfinite(table["log_z_mode"][0])


@pytest.mark.slow
def test_worker_processes_give_the_same_evidences():
    stars = [make(source_id=i, seed=i) for i in (1, 2)]
    lcs, srcs = [s[0] for s in stars], [s[1] for s in stars]
    one = evidence_table(analyse_set(lcs, srcs, PopulationPriors(), grid=COARSE))
    two = evidence_table(analyse_set(lcs, srcs, PopulationPriors(), grid=COARSE, workers=2))
    for k in ("log_z_constant", "log_z_mode", "log_z_solar_like"):
        assert np.allclose(one[k], two[k])


def test_the_fainter_window_s_offset_is_a_column():
    """A DR4 star whose epochs carry the AF window field gets the fainter window's offset as a column where it has
    both classes (``object_nuisance.window_offsets``); its step, planted, is taken by the column."""
    from dataclasses import replace

    from gaia_asteroseismology.observations.epochs import Epochs
    rng = np.random.default_rng(4)
    lc, src = make(psi=False, n=120)
    win = np.repeat((rng.random(lc.n // 3) < 0.3).astype(np.int8), 3)          # one class per transit
    step = replace(lc, value=lc.value * (1 - 4e-3 * win))                        # the fainter window reads 4 ppt low
    with_w = replace(step, epochs=Epochs(lc.t, lc.epochs.fov, None, win))
    plain, star = star_data(step, src, bands=("G",)), star_data(with_w, src, bands=("G",))
    assert star.X.shape[1] == plain.X.shape[1] + 1
    assert star.constant_loglike() - plain.constant_loglike() > 20.0
    one = replace(lc, epochs=Epochs(lc.t, lc.epochs.fov, None, np.zeros(lc.n, np.int8)))
    assert star_data(one, src, bands=("G",)).X.shape[1] == plain.X.shape[1]
