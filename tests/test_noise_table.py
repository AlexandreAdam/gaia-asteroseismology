"""The one noise model's θ by G bin (``star_inference.noise_table``) and the stage's use of it."""
import json

import numpy as np
import pytest

from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.noise_table import NoiseTable
from gaia_asteroseismology.tasks import star_stage as task

DRIFT = "dr4-quiet-refit-v2/unflagged/instrument.npz"


def _stage(root, run, bins, drift=DRIFT):
    d = root / run / "star-fit"
    d.mkdir(parents=True)
    for b, g, s in bins:
        (d / f"star_fit_{b:04d}.json").write_text(json.dumps({"bin": b, "g_range": g, "fit": {"theta": {"s": s}}}))
    (root / run / "run.json").write_text(json.dumps({"stages": [{"name": "star-fit", "config": {"instrument": drift}}]}))
    return d


def test_a_star_takes_its_g_bin_s_theta_with_steps_and_the_nearest_beyond(tmp_path):
    d = _stage(tmp_path, "v3", [(0, (9.5, 10.8), 0), (1, (10.8, 11.0), 1), (2, (12.85, 13.0), 2)])
    t = NoiseTable.from_runs([d])
    assert t.for_star(10.9) == {"s": 1}
    assert t.bin_of(10.8) == (1, False)            # an edge belongs to the bin above
    assert t.bin_of(8.2) == (0, True)
    assert t.bin_of(13.4) == (2, True)
    assert t.drift == DRIFT


def test_a_rerun_replaces_its_bins_only(tmp_path):
    a = _stage(tmp_path, "v3", [(0, (9.5, 10.8), 0), (1, (10.8, 11.0), 1)])
    b = _stage(tmp_path, "v3-r1", [(1, (10.8, 11.0), 10)])
    t = NoiseTable.from_runs(f"{a},{b}")
    assert [th["s"] for th in t.theta] == [0, 10]
    assert t.source[1].startswith(str(b))


def test_runs_around_different_drifts_or_overlapping_bins_are_refused(tmp_path):
    a = _stage(tmp_path, "v3", [(0, (9.5, 10.8), 0)])
    b = _stage(tmp_path, "other", [(1, (10.8, 11.0), 1)], drift="dr4-bright-grid-v0/instrument/instrument.npz")
    with pytest.raises(ValueError, match="different drifts"):
        NoiseTable.from_runs([a, b])
    c = _stage(tmp_path, "bad", [(1, (10.5, 11.0), 1)])
    with pytest.raises(ValueError, match="overlapping"):
        NoiseTable.from_runs([a, c])


def test_the_drift_must_be_the_one_theta_was_fitted_around(tmp_path):
    t = NoiseTable.from_runs([_stage(tmp_path, "v3", [(0, (9.5, 10.8), 0)])])
    t.check_drift(DRIFT)
    t.check_drift(f"/ceph/gaia-seismo/{DRIFT}")
    with pytest.raises(ValueError, match="fitted around"):
        t.check_drift("dr4-bright-grid-v0/instrument/instrument.npz")


def test_the_stage_needs_both_options_and_sets_theta_and_drift(tmp_path):
    with pytest.raises(ValueError, match="--noise-drift"):
        task.one_noise_model(None, "x", "")
    with pytest.raises(ValueError, match="without --noise-table"):
        task.one_noise_model(None, "", DRIFT)
    assert task.one_noise_model(None, "", "") is None
    t = NoiseTable.from_runs([_stage(tmp_path, "v3", [(0, (9.5, 10.8), 0), (1, (10.8, 11.0), 1)])])
    curve = object()
    inst = task.with_noise(InstrumentModel(), 10.9, (t, curve))
    assert inst.noise_theta == {"s": 1} and inst.drift is curve
    assert task.with_noise(InstrumentModel(), 10.9, None).noise_theta is None


def _arm_files(d, arm, bins):
    for b, g, theta in bins:
        (d / f"star_fit_{b:04d}_{arm}.json").write_text(json.dumps({"bin": b, "g_range": g, "fit": {"theta": theta}}))


def test_an_arm_s_files_are_read_apart_from_the_plain_fit_s(tmp_path):
    d = _stage(tmp_path, "v5", [(0, (9.5, 10.8), 0)])
    _arm_files(d, "colour", [(0, (9.5, 10.8), {"s": 7, "kappa_w": 1e-3, "slope_w": 1.0})])
    _arm_files(d, "visit", [(0, (9.5, 10.8), {"s": 8})])
    assert NoiseTable.from_runs([d]).for_star(10.0) == {"s": 0}
    assert NoiseTable.from_runs(f"{d}:colour").for_star(10.0, 1.4)["s"] == 7
    with pytest.raises(FileNotFoundError):
        NoiseTable.from_runs(f"{d}:psi")


def test_the_colour_arm_s_slope_scales_kappa_w_by_the_star_s_colour(tmp_path):
    d = _stage(tmp_path, "v5", [(0, (9.5, 10.8), 0)])
    _arm_files(d, "colour", [(0, (9.5, 10.8), {"kappa_w": 1e-3, "slope_w": 2.0})])
    t = NoiseTable.from_runs(f"{d}:colour")
    assert t.for_star(10.0, 1.0) == {"kappa_w": 1e-3}                    # at the reference colour, κ_W itself
    assert t.for_star(10.0, 2.0)["kappa_w"] == pytest.approx(2e-3)        # γ^(c − c₀)
    assert t.for_star(10.0, 0.5)["kappa_w"] == pytest.approx(1e-3 / np.sqrt(2))
    with pytest.raises(ValueError, match="BP − RP"):
        t.for_star(10.0)
    assert "slope_w" in t.theta[0]                                        # the table keeps γ; the star's θ folds it


def test_theta_with_a_term_the_stage_lacks_is_refused(tmp_path):
    d = _stage(tmp_path, "v5", [(0, (9.5, 10.8), 0)])
    _arm_files(d, "visit", [(0, (9.5, 10.8), {"s": 1, "kappa_v": 3e-4})])
    with pytest.raises(ValueError, match="kappa_v"):
        NoiseTable.from_runs(f"{d}:visit")


def test_a_run_without_run_json_takes_its_files_or_the_declared_drift(tmp_path):
    d = _stage(tmp_path, "v3", [(0, (9.5, 10.8), 0)])
    (tmp_path / "v3" / "run.json").unlink()                       # as on the cluster's storage
    with pytest.raises(ValueError, match="no run.json"):
        NoiseTable.from_runs([d]).check_drift(DRIFT)
    NoiseTable.from_runs([d], declared_drift=DRIFT).check_drift(DRIFT)
    with pytest.raises(ValueError, match="fitted around"):
        NoiseTable.from_runs([d], declared_drift="other/instrument.npz").check_drift(DRIFT)
    f = d / "star_fit_0000.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "instrument": DRIFT}))
    assert NoiseTable.from_runs([d], declared_drift="ignored/instrument.npz").drift == DRIFT   # the files' own


def test_run_json_and_the_files_must_agree_and_run_drift_needs_run_json(tmp_path):
    from gaia_asteroseismology.star_inference.noise_table import run_drift
    d = _stage(tmp_path, "v3", [(0, (9.5, 10.8), 0)])
    assert run_drift(f"{d}:colour") == DRIFT
    f = d / "star_fit_0000.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "instrument": "other/instrument.npz"}))
    with pytest.raises(ValueError, match="different drifts"):
        NoiseTable.from_runs([d])
    (tmp_path / "v3" / "run.json").unlink()
    with pytest.raises(FileNotFoundError):
        run_drift(d)
