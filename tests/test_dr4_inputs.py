"""The DR4 runs' inputs (``studies/dr4_inputs.py``, PLAN T1.28 R2): a run's frozen set over the current one, every input
named once, and the check that refuses to compare files read with different inputs."""
import importlib.util
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def _inputs():
    spec = importlib.util.spec_from_file_location("dr4_inputs", STUDIES / "dr4_inputs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_run_reads_its_frozen_set_over_the_current_one():
    m = _inputs()
    assert m.inputs_of("a-run-never-planned") == m.CURRENT
    v0 = m.inputs_of("dr4-short-lag-v0")
    assert v0["thermometer"] == m.THERMOMETERS["v4"] and v0["prior"] == m.CURRENT["prior"]


def test_every_input_is_one_of_the_named_versions():
    m = _inputs()
    named = {*m.THERMOMETERS.values(), *m.INSTRUMENTS.values(), *m.HEADS.values(), *m.CLEAN.values(), *m.PRIORS,
             *m.QUALITY.values(), *m.NOISE.values(), *m.NOISE_DRIFTS.values()}
    for name, frozen in {"CURRENT": m.CURRENT, **m.RUNS}.items():
        for key, value in frozen.items():
            if key != "stars":                                  # a run's own output, not a versioned input
                assert value in named, (name, key, value)


def test_files_read_with_different_inputs_are_refused_unless_allowed():
    m = _inputs()
    a = {"prior": "t1-dr4", "instrument": m.INSTRUMENTS["giants-v1"], "head": m.HEADS["dr4-v0-unguided"]}
    b = {"prior": b"t1-dr4", "instrument": m.INSTRUMENTS["bright-v0"], "method": "grid"}
    with pytest.raises(ValueError, match="instrument"):
        m.check_same(a, b)
    assert m.check_same(a, b, allow=("instrument",)) == [
        f"instrument: {m.INSTRUMENTS['giants-v1']} against {m.INSTRUMENTS['bright-v0']}"]
    assert m.check_same(a, dict(a)) == []
