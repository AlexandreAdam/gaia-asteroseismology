"""The instrument rehearsal (study 63): quiet stars from a planted instrument (``simulation.quiet_stars``), their pixels
from their source_ids, the sky-halves check, and the rehearsal task end to end on a few stars."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
from gaia_asteroseismology.simulation.quiet_stars import (
    SCENARIOS,
    PlantedInstrument,
    draw_quiet_stars,
)
from gaia_asteroseismology.star_inference.instrument_fit import QuietStars, pixel_of, sky_halves

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def library():
    return build_epoch_library(300, np.random.default_rng(0), split_seed=2026)


def test_quiet_stars_carry_the_planted_instrument_and_gaias_pixels():
    from gaia_asteroseismology.simulation.quiet_stars import level12_pixel
    lib = library()
    arrays, truth = draw_quiet_stars(2000, lib, SCENARIOS["nominal"], np.random.default_rng(1))
    assert np.all(arrays["mask"].sum(1) >= 30) and arrays["y"].shape == arrays["t"].shape
    np.testing.assert_array_equal(pixel_of(arrays["source_id"], 12), level12_pixel(truth["u"]))
    # the scatter about each star's mean is the reported error and the jitter, the drift aside
    resid = np.where(arrays["mask"], arrays["y"] - 1.0, np.nan)
    rms = np.nanmedian(np.nanstd(resid, axis=1))
    expect = np.median(np.sqrt(arrays["sigma"][:, 0] ** 2 + truth["jitter"] ** 2))
    assert 0.9 < rms / expect < 1.3


def test_the_planted_sky_shared_or_changing_with_g():
    u = np.random.default_rng(2).standard_normal((50, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    shared, change = PlantedInstrument(), PlantedInstrument(sky_change=0.8)
    np.testing.assert_allclose(shared.eta(u, 8.0), shared.eta(u, 13.0))
    assert np.std(change.eta(u, 7.5) - change.eta(u, 13.5)) > 0.1
    red = PlantedInstrument(red_excess=0.5)
    assert red.jitter(u[:1], 10.0, 3.0)[0] / shared.jitter(u[:1], 10.0, 3.0)[0] == 1 + 0.5 * 1.4


@pytest.mark.slow
def test_the_sky_halves_check_sees_a_pattern_that_changes_with_g():
    lib = build_epoch_library(2000, np.random.default_rng(0), split_seed=2026)
    out = {}
    for name in ("nominal", "sky_by_g"):
        planted = PlantedInstrument(sky_amplitude=0.5, sky_change=0.0 if name == "nominal" else 1.0, drift_rms=0.0,
                                    drift_step_rms=0.0)
        a, _ = draw_quiet_stars(12000, lib, planted, np.random.default_rng(3))
        stars = QuietStars(a["source_id"], a["G"], a["bp_rp"], a["y"], a["sigma"], a["mask"], a["t"])
        out[name] = sky_halves(stars, iterations=2, g_edges=(7.5, 10.5, 13.5), colour_edges=(0.0, 2.0))
    assert out["sky_by_g"]["chi2_per_dof"] > 2 * out["nominal"]["chi2_per_dof"]
    assert out["nominal"]["correlation"] > out["sky_by_g"]["correlation"]


@pytest.mark.slow
def test_the_rehearsal_task_and_study_63(tmp_path):
    from gaia_asteroseismology.tasks import Run, Stage, run_index, validate_run
    run = Run("r", (Stage("rehearsal", "instrument-rehearsal", {"n_stars": 1500, "n_positions": 300, "iterations": 1,
                                                               "scenarios": "nominal"}),))
    run_index(run, "rehearsal", 0, tmp_path / "r", force=True)
    score = json.loads((tmp_path / "r" / "rehearsal" / "score_0.json").read_text())
    assert score["scenario"] == "nominal" and score["stars"] > 1000
    assert abs(score["eps"]["fitted_median"] - 0.01) < 0.01 and score["drift"]["rms_error"] < score["drift"]["rms_truth"]
    assert (tmp_path / "r" / "rehearsal" / "nominal" / "instrument.npz").exists()
    spec = importlib.util.spec_from_file_location("s63", STUDIES / "63_instrument_rehearsal.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    validate_run(study.run())
    assert study.run().stage("rehearsal").count == len(study.SCENARIOS) == 4     # one task a scenario


def test_contamination_is_planted_more_among_red_stars_and_in_the_plane():
    from gaia_asteroseismology.simulation.quiet_stars import GALACTIC_POLE
    planted = PlantedInstrument(variable_fraction=0.1)
    pole, plane = GALACTIC_POLE[None, :], np.cross(GALACTIC_POLE, [1.0, 0.0, 0.0])[None, :]
    plane /= np.linalg.norm(plane)
    assert planted.variable_probability(plane, 1.0)[0] == pytest.approx(0.2, rel=1e-6)
    assert planted.variable_probability(pole, 1.0)[0] == pytest.approx(0.1, rel=1e-3)
    assert planted.variable_probability(pole, 2.0)[0] == pytest.approx(0.2, rel=1e-3)
    arrays, truth = draw_quiet_stars(4000, library(), planted, np.random.default_rng(6))
    assert 0.08 < np.mean(truth["excess"] > 0) < 0.2 and np.all(truth["excess"][truth["excess"] > 0] >= 2e-4)


@pytest.mark.slow
def test_the_star_level_mixture_removes_the_contamination():
    from gaia_asteroseismology.star_inference.instrument_fit import fit_instrument
    lib = build_epoch_library(1500, np.random.default_rng(0), split_seed=2026)
    planted = PlantedInstrument(variable_fraction=0.15, sky_amplitude=0.0, drift_rms=0.0, drift_step_rms=0.0)
    a, truth = draw_quiet_stars(6000, lib, planted, np.random.default_rng(7))
    stars = QuietStars(a["source_id"], a["G"], a["bp_rp"], a["y"], a["sigma"], a["mask"], a["t"])
    # the planted outliers are 10 σ wide with no floor: the fit's Cauchy at that width (floor 0), so that the test
    # isolates the star-level mixture from the outlier shape (the likelihood's floor of 0.1 is 100 σ for a bright star)
    kw = {"g_edges": (7.5, 10.5, 13.5), "colour_edges": (0.0, 2.0), "iterations": 3, "sky": False,
          "outlier_floor": 0.0, "log": lambda *_: None}
    plain, mixed = fit_instrument(stars, **kw), fit_instrument(stars, star_excess=True, **kw)
    j_true = planted.jitter(truth["u"][:1], np.array([9.0, 12.0]), 1.0) / np.exp(planted.eta(truth["u"][:1], 9.0))
    err_plain = np.abs(np.log(plain.j0[:, 0] / j_true))
    err_mixed = np.abs(np.log(mixed.j0[:, 0] / j_true))
    assert np.all(err_mixed < err_plain) and np.all(err_mixed < 0.1)
    assert 0.02 < np.nanmedian(mixed.variable) < 0.3
