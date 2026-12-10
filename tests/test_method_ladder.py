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
    assert run.name == "ladder-sim-v2" and list(st) == list(law)          # the same chain, stage for stage
    for name in ("stars", "rung1"):
        cfg = st[name].config
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["prior"] == "t1-dr4" and cfg["null_population"]
        assert cfg["lightcurves"] == "ladder-sim-v2/select/pilot.h5"
        assert cfg["is_draws"] == law[name].config["is_draws"]
    assert st["survey"].config == {**law["survey"].config, "amplitude": "dr4", "lsp_fraction": 0.1,  # DR4's survey
                                   "instrument": "dr4-quiet-refit-v2/instrument/instrument.npz", "t1_table": "dr4",
                                   "lsp_prior": "t1-dr4", "ogle_share": 1.0}
    inst = st["instrument"]
    assert inst.config == {**law["instrument"].config, "epochs": "ladder-sim-v2/quiet/epochs.npz", "drift_bin": 1.0,
                           "star_excess": True, "g_edges": "7.5,8.5,9.5,10.5,10.8,11.6,12.5,13.5", "iterations": 4,
                           "no_scale_check": True}                     # fitted as DR4's quiet stars were
    assert inst.resources["partition"] == "genx" and inst.resources["cpus_per_task"] == 1
    assert st["fit"].config["domain"] == "t1" and st["fit-nosel"].config["domain"] == "none"  # the band, as DR4's
    for name in ("fit", "fit-nosel", "fit-g1"):
        assert st[name].resources["partition"] == "genx" and st[name].config["stars"] == "ladder-sim-v2/merge1/stars.h5"
        drop = ("stars", "domain")
        assert {k: v for k, v in st[name].config.items() if k not in drop and "survey" not in str(v)} == \
            {k: v for k, v in law[name].config.items() if k not in drop and "survey" not in str(v)}


def test_rung_3_is_study_115_s_loop_on_rung_1_s_stars():
    s131 = _study("131_method_ladder.py")
    run = s131.em_run()
    st = {s.name: s for s in run.stages}
    sim = {s.name: s for s in s131.sim_run().stages}
    assert run.name == "ladder-em-v0" and list(st)[0] == "centres-1" and len(st) == 12
    assert st["centres-1"].config["fit"] == "ladder-sim-v2/fit/fit.npz"
    assert st["centres-1"].config["stars"] == "ladder-sim-v2/merge1/stars.h5"
    for k in (1, 2, 3):
        cfg = st[f"stars-{k}"].config
        assert cfg["population"] == f"ladder-em-v0/centres-{k}/centres.npz" and "null_population" not in cfg
        assert cfg["head"] == "em-dr4-v1/head/model.eqx" and cfg["prior"] == "t1-dr4"
        assert cfg["instrument"] == sim["stars"].config["instrument"]
        fit = st[f"fit-{k}"].config
        assert fit == {**sim["fit"].config, "stars": f"ladder-em-v0/merge-{k}/stars.h5"}    # rounds compare with rung 2
        assert st[f"fit-{k}"].resources["partition"] == "genx"


def test_the_floor_check_runs_v2_s_stage_twice_on_the_sample_differing_only_in_the_instrument():
    s131 = _study("131_method_ladder.py")
    import ladder_floor_sample as sample
    run = s131.floor_run()
    st = {x.name: x for x in run.stages}
    assert run.name == "ladder-floor-v0" and len(run.stages) <= 50 and sum(x.count for x in run.stages) <= 500
    ids = st["select"].config["source_ids"].split(",")
    assert len(ids) == len(set(ids)) == len(sample.WRONG) + len(sample.FLAGGED) + len(sample.CONTROL)
    assert st["select"].config["domain"] == "none" and st["select"].config["clean"] == "ladder-sim-v2/clean-list"
    assert st["floor-instrument"].config["from_instrument"] == s131.DR4_INSTRUMENT
    for name in ("stars", "rung1"):
        base, floor = st[f"{name}-base"].config, st[f"{name}-floor"].config
        assert base["instrument"] == "ladder-sim-v2/instrument/instrument.npz"
        assert floor["instrument"] == "ladder-floor-v0/floor-instrument/instrument.npz"
        assert {k: v for k, v in base.items() if k not in ("instrument", "fallback_from")} == \
               {k: v for k, v in floor.items() if k not in ("instrument", "fallback_from")}
    assert "floor-instrument" in st["stars-floor"].depends_on
    for x in run.stages:
        if x.resources.get("partition") == "gpu":
            assert x.resources["cpus_per_task"] == 1
        else:
            assert x.resources["partition"] == "genx"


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


def test_rung_0_reads_noise_snr_colour_epochs_and_the_loud_tail():
    import numpy as np
    s131 = _study("131_method_ladder.py")
    rng = np.random.default_rng(3)
    n = 5000
    G = rng.uniform(7.5, 13.5, n)
    st = s131.survey_stats(G, np.full(n, 1e-3), np.full(n, 3.0), rng.normal(2.0, 0.3, n), np.full(n, 86),
                           np.where(np.arange(n) < 100, 0.08, 0.005))
    assert np.allclose(st["noise"], 1e-3) and np.allclose(st["snr"], 3.0) and len(st["noise"]) == 5
    assert st["n_g"] == [86.0, 86.0, 86.0] and abs(st["loud"] - 0.02) < 1e-12 and abs(st["bp_rp"][1] - 2.0) < 0.02


def test_the_dr4_population_draws_dr4_s_luminosities_branch_errors_reddening_and_tail():
    import numpy as np

    from gaia_asteroseismology.population_inference import t1_dr4_table as table
    from gaia_asteroseismology.population_inference.scaling_relations import LOG_TEFF_SUN
    from gaia_asteroseismology.tasks.rehearsal import survey_population
    pop = survey_population(0.1, True, amplitude="dr4", t1_table="dr4")
    s = pop.sample(20000, np.random.default_rng(4))
    assert table.LOG_L_EDGES[0] <= s["l"].min() and s["l"].max() <= table.LOG_L_EDGES[-1]
    at3 = (s["l"] > 3.0) & (s["l"] < 3.1)                          # the branch's ridge in that bin
    assert abs(np.median(s["tau"][at3]) + LOG_TEFF_SUN - table.TAU_RIDGE[12]) < 0.003
    assert np.all(s["reddening"] >= 0) and abs(np.median(s["reddening"]) / table.REDDENING_PER_A0 - 0.9) < 0.3
    assert 0.015 < np.median(np.sqrt(s["R_obs"][:, 0, 0])) < 0.035   # DR4's σ_ℓ̂ (0.024), not the list's 0.048
    big = s["large_amplitude"]
    assert abs(big.mean() - np.dot(table.DENSITY, table.LARGE)) < 0.004 and s["amplitude"][big].min() >= 0.05
    with pytest.raises(ValueError, match="t1_table"):
        survey_population(0.1, True, t1_table="dr5").sample(2, np.random.default_rng(0))


def test_the_floor_check_reads_its_three_tests_as_fixed():
    """``floor_verdict``: confirmed when base reproduces v2, the floor cuts the wrong share below a quarter and half of
    base's, and the controls stay calibrated; refuted when the floor leaves it within 10 points; void if base does not
    reproduce v2."""
    import numpy as np
    s131 = _study("131_method_ladder.py")
    rng = np.random.default_rng(0)
    groups = {"wrong": list(range(100)), "flagged": list(range(100, 150)), "control": list(range(150, 250))}

    def arm(wrong_share, flagged_share, control_shift=0.0):
        P = {}
        for i in groups["wrong"]:
            u = i / 100
            P[i] = (u >= flagged_share, 5.0 if u >= flagged_share + 0 and u < flagged_share + wrong_share else 0.1)
        for i in groups["flagged"]:
            P[i] = (False, 0.0)
        for i in groups["control"]:
            P[i] = (True, rng.normal(control_shift, 1.0))
        return P

    confirmed = s131.floor_verdict(arm(0.6, 0.3), arm(0.1, 0.3), groups)
    assert confirmed["verdict"] == "confirmed" and all(confirmed["tests"].values())
    assert confirmed["arms"]["base"]["wrong"]["wrong"] == pytest.approx(0.6)
    refuted = s131.floor_verdict(arm(0.6, 0.3), arm(0.55, 0.3), groups)
    assert refuted["verdict"].startswith("refuted")
    void = s131.floor_verdict(arm(0.3, 0.2), arm(0.05, 0.2), groups)
    assert void["verdict"].startswith("void")
    shifted = s131.floor_verdict(arm(0.6, 0.3), arm(0.1, 0.3, control_shift=1.0), groups)
    assert shifted["verdict"].startswith("neither") and not shifted["tests"]["iii_controls_calibrated"]
