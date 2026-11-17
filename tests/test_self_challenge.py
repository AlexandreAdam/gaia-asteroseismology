"""The joint draw and self-challenge files, through check, clean and read (design M4, D5)."""
import h5py
import numpy as np
import pytest

from gaia_asteroseismology.observations.file_validation import validate
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth, sha256
from gaia_asteroseismology.simulation.waveforms import SIMULATED_CLASSES
from gaia_asteroseismology.validation.self_challenge import (
    ChallengeConfig,
    draw_challenge,
    make_self_challenge,
    write_challenge,
)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    config = ChallengeConfig(n_stars=25, blend_fraction=0.3, outlier_rate=0.02, noise_dof=5.0)
    challenge = draw_challenge(config, np.random.default_rng(0))
    paths = write_challenge(challenge, tmp_path_factory.mktemp("full"))
    return config, challenge, paths


def test_files_validate_and_read_like_an_outside_producers(full):
    config, challenge, (lc, truth) = full
    report = validate(lc)
    assert report.ok, report
    assert validate(truth).ok
    lcf = read_lightcurves(lc)
    assert len(lcf.lightcurves) == 25
    assert sorted(lcf.cleaning.dropped_reason.tolist()) == [1, 1, 2, 2, 4, 4]   # the unusable rows
    t = read_truth(truth)
    assert t.attrs["lightcurve_sha256"] == sha256(lc)
    assert set(t["truth"]["variability_class"]) <= set(SIMULATED_CLASSES)
    np.testing.assert_array_equal(np.sort(t["truth"]["source_id"]), lcf.lightcurves.source_id)


def test_outlier_rows_point_at_changed_rows_and_survive_the_clean_up(full):
    config, challenge, (lc, truth) = full
    out = read_truth(truth)["truth_rows"]
    assert out["row"].size > 0 and set(out["outlier_type"]) <= {"spike", "scaled", "foreign",
                                                                  "cluster"}
    lcf = read_lightcurves(lc)
    assert not np.isin(out["row"], lcf.cleaning.dropped_row).any()
    assert np.all(np.diff(out["row"]) > 0)


def test_truth_holds_physics_classes_and_population_level_systematics(full):
    config, challenge, (lc, truth) = full
    t = read_truth(truth)
    tr = t["truth"]
    solar = tr["variability_class"] == "solar_like"
    assert np.all(np.isfinite(tr["numax"][solar])) and np.all(np.isnan(tr["numax"][~solar]))
    assert {"log_mass", "luminosity_outlier", "amplitude", "Q", "blended", "error_scale"} <= set(tr)
    assert tr["blended"].dtype == bool and tr["blended"].any()
    assert "drift_G" in t["truth_drift"] and t["truth_bad_epochs"]["center"].size == 3
    assert t.attrs["psi_eta"] == config.population.hyper.eta
    with h5py.File(truth) as h5:
        assert h5["truth/frequency"].attrs["units"] == "uHz"


def test_rows_of_a_star_are_its_epochs_in_three_bands(full):
    config, challenge, (lc, truth) = full
    lcf = read_lightcurves(lc)
    lcs = lcf.lightcurves
    dropped_per_star = np.bincount(
        np.searchsorted(np.sort(challenge.sources["source_id"]),
                        challenge.rows["source_id"][lcf.cleaning.dropped_row]),
        minlength=len(lcs))
    assert np.all((lcs.count + dropped_per_star) % 3 == 0)
    assert np.all(lcs.value > 0) and lcs.has_scan_angle


def test_matching_inference_config_is_clean(tmp_path):
    lc, truth = make_self_challenge(tmp_path, ChallengeConfig.matching_inference(n_stars=5), seed=1)
    lcf = read_lightcurves(lc)
    assert lcf.cleaning.dropped_row.size == 0
    t = read_truth(truth)
    assert "truth_rows" in t.tables and t["truth_rows"]["row"].size == 0
    assert not t["truth"]["blended"].any()
    assert "truth_drift" not in t.tables


def test_same_seed_same_files(tmp_path):
    config = ChallengeConfig(n_stars=4)
    a = draw_challenge(config, np.random.default_rng(5))
    b = draw_challenge(config, np.random.default_rng(5))
    for k in a.rows:
        np.testing.assert_array_equal(a.rows[k], b.rows[k])


@pytest.mark.slow
def test_one_mode_stars_can_be_drawn_from_their_jeffreys_prior():
    """Calibration sets: (ν, Γ) from each star's own Jeffreys prior, inside the prior's domain."""
    from gaia_asteroseismology.population_inference.population_model import default_population
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    pop = default_population(class_weights={"mode": 1.0})
    config = ChallengeConfig.matching_inference(n_stars=2, population=pop, mode_prior="jeffreys")
    truth = draw_challenge(config, np.random.default_rng(7)).truth
    assert set(truth["variability_class"]) == {"mode"}
    nu = np.asarray(truth["frequency"]) * 0.0864              # µHz in files → d⁻¹
    gamma = np.asarray(truth["linewidth"]) * 0.0864
    assert np.all((nu >= 0) & (nu <= 0.2)) and np.all((gamma >= 0) & (gamma <= 0.2))
    with pytest.raises(ValueError):
        ChallengeConfig(mode_prior="flat")


def test_the_draw_keeps_each_stars_signal(full):
    """``Challenge.signals``: one signal object per star, in source order, its class the truth's (study 28)."""
    _, challenge, _ = full
    assert len(challenge.signals) == len(challenge.sources["source_id"]) == 25
    classes = [getattr(s, "variability_class", "constant") for s in challenge.signals]
    assert classes == list(challenge.truth["variability_class"])


def test_the_calibrated_preset_applies_the_instrument_to_the_input():
    """A27: the drift replaced by its residual, the bad epochs' rows cut, each star's band ratios about the law."""
    cfg = ChallengeConfig.calibrated(n_stars=30)
    assert cfg.drift_residual == 1e-4 and cfg.drop_bad_epoch_rows and cfg.band_ratio_scatter == 0.15
    raw = draw_challenge(ChallengeConfig(n_stars=30), np.random.default_rng(3))
    cal = draw_challenge(cfg, np.random.default_rng(3))
    rms = lambda c: float(np.std(c.systematics["truth_drift"]["drift_G"]))           # noqa: E731
    assert rms(cal) < 0.5 * rms(raw)
    bad = cal.systematics["truth_bad_epochs"]
    t = cal.rows["time"]
    for c, w in zip(bad["center"], bad["half_width"], strict=True):
        assert not np.any(np.abs(t - c) <= w)
    assert np.all(np.diff(cal.outlier_rows["row"]) > 0) and np.all(cal.outlier_rows["row"] < t.size)
    ratios = [s.band_ratio[1] for s in cal.signals if hasattr(s, "band_ratio")]
    assert np.std(np.log(ratios)) > 0.05 and abs(np.median(ratios) - 1.21) < 0.15
