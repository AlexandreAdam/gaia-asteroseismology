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
    assert run.name == "ladder-sim-v1" and list(st) == list(law)          # the same chain, stage for stage
    for name in ("stars", "rung1"):
        cfg = st[name].config
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["prior"] == "t1-dr4" and cfg["null_population"]
        assert cfg["lightcurves"] == "ladder-sim-v1/select/pilot.h5"
        assert cfg["is_draws"] == law[name].config["is_draws"]
    assert st["survey"].config == {**law["survey"].config, "amplitude": "dr4", "lsp_fraction": 0.1}   # DR4's amplitudes
    for name in ("fit", "fit-nosel", "fit-g1"):
        assert st[name].resources["partition"] == "genx" and st[name].config["stars"] == "ladder-sim-v1/merge1/stars.h5"
        assert {k: v for k, v in st[name].config.items() if k != "stars" and "survey" not in str(v)} == \
            {k: v for k, v in law[name].config.items() if k != "stars" and "survey" not in str(v)}


def test_rung_3_is_study_115_s_loop_on_rung_1_s_stars():
    s131 = _study("131_method_ladder.py")
    run = s131.em_run()
    st = {s.name: s for s in run.stages}
    sim = {s.name: s for s in s131.sim_run().stages}
    assert run.name == "ladder-em-v0" and list(st)[0] == "centres-1" and len(st) == 12
    assert st["centres-1"].config["fit"] == "ladder-sim-v1/fit/fit.npz"
    assert st["centres-1"].config["stars"] == "ladder-sim-v1/merge1/stars.h5"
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


def test_the_survey_takes_dr4_s_amplitude_relation_by_name():
    import numpy as np

    from gaia_asteroseismology.population_inference.population_model import AMPLITUDES
    from gaia_asteroseismology.tasks.rehearsal import survey_population
    kepler, dr4 = AMPLITUDES["kepler"], AMPLITUDES["dr4"]
    assert np.isclose(10 ** dr4.log_a0, 5.0e-3) and dr4.slope == -0.69 and dr4.scatter == 0.09
    assert survey_population(0.1, True, amplitude="dr4").amplitude == dr4
    assert survey_population(0.4, True).amplitude == kepler                   # the default unchanged
    with pytest.raises(ValueError, match="amplitude"):
        survey_population(amplitude="loud")


def test_the_amplitude_model_reads_a_loud_star_s_amplitude_and_a_quiet_one_s_noise():
    import numpy as np
    s131 = _study("131_method_ladder.py")
    n = 4000
    nu, logt, ell = np.full(n, 1.0), np.full(n, np.log10(5934.0)), np.full(n, 2.0)     # ℓ 2: no large-amplitude star
    m = s131.AmplitudeModel(nu, logt, ell, np.full(n, 1e-12), np.full(n, 200), np.zeros(1), np.ones(1), seed=1)
    shat = m.shat(np.log10(5e-3), -0.69, 0.0, 0.0, 0.0)                        # A = 5 ppt, no noise, no LSP
    assert abs(np.median(shat) / 5e-3 - 1) < 0.02
    q = s131.quantile_table(nu, shat)
    assert np.isfinite(q[2]).all() and np.isnan(q[0]).all()                    # 1 µHz falls in the 0.6–1.2 bin
    quiet = s131.AmplitudeModel(nu, logt, ell, np.full(n, 1e-4), np.full(n, 70), np.zeros(1), np.ones(1), seed=2)
    assert np.mean(quiet.shat(np.log10(1e-5), -0.69, 0.0, 0.0, 0.0) == 0) > 0.3   # S/N ≪ 1: often no excess at all
