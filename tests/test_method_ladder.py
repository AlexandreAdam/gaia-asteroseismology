"""Study 131, the method ladder: its runs are study 66 v1's chain and study 115's loop with network-dr4-v1 under
t1-dr4, rung 3 reading rung 1's files, rung 4 refused."""
import importlib.util
from pathlib import Path

import pytest

STUDIES = Path(__file__).parent.parent / "studies"


def _study(file: str):
    spec = importlib.util.spec_from_file_location(file.split("_")[0], STUDIES / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rungs_1_and_2_are_study_66_s_chain_with_the_dr4_network():
    s131, s66 = _study("131_method_ladder.py"), _study("66_rehearsal_v1.py")
    run = s131.sim_run()
    st = {s.name: s for s in run.stages}
    law = {s.name: s for s in s66.run(size="law").stages}
    assert run.name == "ladder-sim-v0" and list(st) == list(law)          # the same chain, stage for stage
    for name in ("stars", "rung1"):
        cfg = st[name].config
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["prior"] == "t1-dr4" and cfg["null_population"]
        assert cfg["lightcurves"] == "ladder-sim-v0/select/pilot.h5"
        assert cfg["is_draws"] == law[name].config["is_draws"]
    assert st["survey"].config == law["survey"].config                 # the same simulated survey (seed included)
    for name in ("fit", "fit-nosel", "fit-g1"):
        assert st[name].resources["partition"] == "genx" and st[name].config["stars"] == "ladder-sim-v0/merge1/stars.h5"
        assert {k: v for k, v in st[name].config.items() if k != "stars" and "survey" not in str(v)} == \
            {k: v for k, v in law[name].config.items() if k != "stars" and "survey" not in str(v)}


def test_rung_3_is_study_115_s_loop_on_rung_1_s_stars():
    s131 = _study("131_method_ladder.py")
    run = s131.em_run()
    st = {s.name: s for s in run.stages}
    sim = {s.name: s for s in s131.sim_run().stages}
    assert run.name == "ladder-em-v0" and list(st)[0] == "centres-1" and len(st) == 12
    assert st["centres-1"].config["fit"] == "ladder-sim-v0/fit/fit.npz"
    assert st["centres-1"].config["stars"] == "ladder-sim-v0/merge1/stars.h5"
    for k in (1, 2, 3):
        cfg = st[f"stars-{k}"].config
        assert cfg["population"] == f"ladder-em-v0/centres-{k}/centres.npz" and "null_population" not in cfg
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["prior"] == "t1-dr4"
        assert cfg["instrument"] == sim["stars"].config["instrument"]
        fit = st[f"fit-{k}"].config
        assert fit == {**sim["fit"].config, "stars": f"ladder-em-v0/merge-{k}/stars.h5"}    # rounds compare with rung 2
        assert st[f"fit-{k}"].resources["partition"] == "genx"


def test_rung_4_and_unknown_steps_are_refused(monkeypatch):
    s131 = _study("131_method_ladder.py")
    monkeypatch.setenv("LADDER_STEP", "ablation")
    with pytest.raises(NotImplementedError, match="T1.31"):
        s131.run()
    monkeypatch.setenv("LADDER_STEP", "nope")
    with pytest.raises(ValueError, match="LADDER_STEP"):
        s131.run()
