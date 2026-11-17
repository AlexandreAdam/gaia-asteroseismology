"""The pipeline's outputs: estimates and likelihood files (M5.5b)."""
import json

import h5py
import numpy as np
import pytest
from test_evidence_pipeline import COARSE, make

from gaia_asteroseismology.observations.hdf5_files import read_estimates
from gaia_asteroseismology.population_inference.evidence_priors import PopulationPriors
from gaia_asteroseismology.simulation.waveforms import ModeSignal
from gaia_asteroseismology.star_inference.evidence_pipeline import analyse_set
from gaia_asteroseismology.star_inference.pipeline_files import (
    estimates_columns,
    read_likelihoods,
    weighted_quantiles,
    write_likelihoods,
    write_star_estimates,
)


@pytest.fixture(scope="module")
def results():
    stars = [make(1, ModeSignal(0.02, 0.021, 0.0), seed=1), make(2, seed=2), make(3, seed=3, L=np.nan)]
    return analyse_set([s[0] for s in stars], [s[1] for s in stars], PopulationPriors(), grid=COARSE)


def test_weighted_quantiles():
    v = np.arange(1, 101, dtype=float)
    q = weighted_quantiles(v, np.ones_like(v))
    assert q == pytest.approx([50.5, 16.5, 84.5], abs=0.6)
    assert weighted_quantiles([1.0, 2.0], [1.0, 0.0])[0] == pytest.approx(1.0)


@pytest.mark.slow
def test_estimates_columns(results):
    col = estimates_columns(results)
    p = np.column_stack([col[f"p_{k}"] for k in ("constant", "mode", "solar_like")])
    assert np.allclose(np.nansum(p[:2], axis=1), 1.0)
    assert col["p_mode"][0] > 0.99 and not col["detected"][0]
    assert col["mode_frequency_best"][0] == pytest.approx(0.021, abs=1e-3)
    assert col["p_mode_coherent"][0] + col["p_mode_red_noise"][0] + col["p_mode_resolved"][0] == \
        pytest.approx(1.0)
    assert col["numax_lo"][1] <= col["numax"][1] <= col["numax_hi"][1]
    assert col["status"][2] == "no_luminosity" and np.isnan(col["numax"][2]) and col["p_constant"][2] == 1.0


@pytest.mark.slow                      # the module's `results` fixture runs the pipeline (~25 s)
def test_class_weights_move_the_probabilities(results):
    even = estimates_columns(results)
    tilted = estimates_columns(results, {"constant": np.log(0.98), "mode": np.log(0.01),
                                         "solar_like": np.log(0.01)})
    assert tilted["p_constant"][1] > even["p_constant"][1]


@pytest.mark.slow                      # the module's `results` fixture runs the pipeline (~25 s)
def test_estimates_file_round_trip(results, tmp_path):
    path = write_star_estimates(tmp_path / "est.h5", results, lightcurve_sha256="0" * 64, pipeline_version="test",
                                settings={"grid": COARSE})
    f = read_estimates(path)
    col = estimates_columns(results)
    for k in ("numax", "dnu_hi", "p_mode", "log_bayes_factor", "mode_frequency_best"):
        assert np.allclose(f["estimates"][k], col[k], equal_nan=True)
    assert json.loads(f.attrs["pipeline_settings"])["grid"]["mode"]["ln_step"] == 0.6
    with h5py.File(path) as h5:
        assert h5["estimates/mode_frequency_best"].attrs["units"] == "1/d"
        assert h5["estimates/numax"].attrs["units"] == "uHz"


@pytest.mark.slow                      # the module's `results` fixture runs the pipeline (~25 s)
def test_likelihood_file_round_trip_and_reweighting(results, tmp_path):
    path = write_likelihoods(tmp_path / "lik.h5", results, lightcurve_sha256="0" * 64, pipeline_version="test")
    f = read_likelihoods(path)
    assert len(f) == 3 and list(f.stars["status"]) == [r.status for r in results]
    for j, r in enumerate(results):
        got = f.grids(j)
        assert set(got) == set(r.grids)
        for k, g in r.grids.items():
            assert got[k].parameters == g.parameters
            assert np.array_equal(got[k].values, g.values)
            assert got[k].log_evidence == pytest.approx(g.log_evidence)
    g, h = results[0].grids["mode"], f.grid("mode", 0)
    new = -np.arange(g.values.shape[0]) * 1e-3                # any other prior on the same cells
    assert h.reweighted(new) == pytest.approx(g.reweighted(new))


@pytest.mark.slow
def test_run_pipeline_from_a_light_curve_file(tmp_path):
    from gaia_asteroseismology.observations.hdf5_files import sha256
    from gaia_asteroseismology.star_inference.pipeline_files import run_pipeline
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, make_self_challenge
    lc_path, _ = make_self_challenge(tmp_path / "set", ChallengeConfig.matching_inference(n_stars=3), seed=4)
    out = run_pipeline(lc_path, tmp_path / "out", PopulationPriors(), pipeline_version="test", grid=COARSE)
    est = read_estimates(out["estimates"])
    assert len(est["estimates"]["source_id"]) == 3 == len(read_likelihoods(out["likelihoods"]))
    assert est.attrs["lightcurve_sha256"] == sha256(lc_path)
    assert all(r.status == "ok" for r in out["results"]) and out["star_seconds"].shape == (3,)
