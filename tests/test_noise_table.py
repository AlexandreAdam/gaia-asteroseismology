"""The one noise model's θ by G bin (``star_inference.noise_table``) and the stage's use of it."""
import json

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
