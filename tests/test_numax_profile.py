"""The profile along ν_max (``star_inference.numax_profile``, ``tasks.numax_profile``; study 132): the lattice, the twin's refusal, the θ of a star's G bin, the LSP's mean, the study's runs, the arms' refusals."""
import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import numax_profile as npf
from gaia_asteroseismology.star_inference.star_likelihood import StarData
from gaia_asteroseismology.tasks import numax_profile as task

ROOT = Path(__file__).resolve().parents[1]


def test_the_lattice_spans_its_range_evenly_in_log():
    x, u = npf.lattice(0.01, 1.0, 5, (0.1, 1.1), 3)
    assert x == pytest.approx([-2, -1.5, -1, -0.5, 0])
    assert u == pytest.approx([0.1, 0.6, 1.1])
    with pytest.raises(ValueError):
        npf.lattice(1.0, 0.5, 5, (0, 1), 3)


def test_the_twin_needs_the_one_noise_model():
    t = np.linspace(0, 100, 10)
    star = StarData(t, np.zeros(10, np.int64), np.zeros(10), np.full(10, 1e-3), np.ones((10, 1)), np.ones(1))
    with pytest.raises(ValueError, match="one noise model"):
        npf.twin(star, np.ones(10, int), 0.3, 1e-3, (3.0, 30.0), np.random.default_rng(0))


def test_twin_amplitude_is_the_best_u_at_the_nearest_x():
    prof = {"x": np.array([-1.0, 0.0, 1.0]), "log_like": np.array([[0, 1], [5, 2], [0, 0]], float),
            "a_hat": np.array([[1, 2], [3, 4], [5, 6]], float)}
    assert npf.twin_amplitude(prof, 1.2) == 3.0


def test_the_lsp_mean_is_the_weighted_mean_of_its_draws(tmp_path):
    p = tmp_path / "stars.h5"
    with h5py.File(p, "w") as f:
        f["stars/source_id"] = np.array([7, 8])
        f["stars/lsp_start"] = np.array([0, 2])
        f["stars/lsp_count"] = np.array([2, 0])
        f["lsp/z"] = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        f["lsp/log_weights"] = np.log([3.0, 1.0])
    got = task.lsp_means(p, [7, 8])
    assert got[7] == pytest.approx(np.full(3, (3 * 1 + 10) / 4))
    assert got[8] is None


def test_the_study_s_run_is_one_gpu_stage_of_seven_stars_a_task():
    spec = importlib.util.spec_from_file_location("s132", ROOT / "studies" / "132_numax_profile.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    stars = {"source_id": np.arange(14), "numax": np.linspace(0.5, 18, 14)}
    run = m.run(stars=stars)
    (s,) = run.stages
    assert (s.name, s.task, s.count) == ("profile", "numax-profile", 2)
    assert s.resources["gres"] == "gpu:1" and s.resources["cpus_per_task"] == 1
    assert len(s.config["source_ids"].split(",")) == len(s.config["truths"].split(",")) == 14
    assert s.config["stage_file"].endswith("merge/stars.h5")


def test_v1_is_two_gpu_stages_one_per_noise_table_the_ablation_in_v3_s(monkeypatch):
    spec = importlib.util.spec_from_file_location("s132", ROOT / "studies" / "132_numax_profile.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    stars = {"source_id": np.arange(14), "numax": np.linspace(0.5, 18, 14)}
    monkeypatch.setenv("STUDY132_RUN", "v1")
    monkeypatch.setattr(m, "table_drift", lambda table: m.DRIFT)
    run = m.run(stars=stars)
    assert run.name == "numax-profile-v1-r1"
    assert [s.name for s in run.stages] == ["profile-v3", "profile-colour"]
    for s in run.stages:
        assert s.config["arms"] == m.V1_ARMS[s.name] and s.config["table_drift"] == m.DRIFT
        assert s.resources["gres"] == "gpu:1" and s.resources["cpus_per_task"] == 1
        assert s.resources["time"] == m.V1_TIME[s.name] and s.config["per_task"] == m.V1_PER_TASK[s.name]
    assert [s.count for s in run.stages] == [14, 7]
    assert "v5_no_weeks" in run.stages[0].config["arms"] and "old" not in run.stages[0].config["arms"].split(",")
    assert run.stages[0].config["noise_table"].endswith("-r1/star-fit")
    assert run.stages[1].config["noise_table"].endswith("star-fit:colour")
    monkeypatch.setenv("STUDY132_RUN", "v9")
    with pytest.raises(ValueError, match="v0 or v1"):
        m.run(stars=stars)


def test_the_task_refuses_unknown_arms_and_a_twin_without_v5():
    common = {"lightcurves": "l", "source_ids": "1", "truths": "1", "instrument": "i", "drift": "d", "noise_table": "n",
              "stage_file": "s"}
    with pytest.raises(ValueError, match="comma list"):
        task.numax_profile(None, arms="v5,v6", **common)
    with pytest.raises(ValueError, match="needs v5"):
        task.numax_profile(None, arms="twin", **common)


def test_the_ablation_arms_are_v5_less_its_terms():
    """v1-r1's ablation: ``v5_no_T`` is v5 less its term T, ``v5_white`` v5 without its correlated terms (the same
    rows and columns); each arm builds only the noises it needs."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from gaia_asteroseismology.observations.lightcurve import LightCurve
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    from gaia_asteroseismology.tasks import numax_profile as task
    theta = {"s": 1.8, "j": 4e-4, "kappa_w": 5e-4, "ell_w": 25.0, "drift": 3e-10, "tau_o": 3e-4, "nu": 5.0,
             "white_big": 1e-3, "kappa_e1": 1.5e-3, "kappa_e2": 7e-4, "ell_e": 20.0, "kappa_r": 1.2e-3, "ell_r": 5.0,
             "model": "v5"}
    rng = np.random.default_rng(3)
    v = np.sort(rng.uniform(1670, 3600, 40))
    t = np.sort(np.r_[v, v + 106.5 / 1440])
    f_ref = 1e5
    lc = LightCurve.from_arrays(1, t, f_ref * (1 + 1e-3 * rng.standard_normal(t.size)), np.full(t.size, f_ref * 8e-4),
                                "G", fov=np.where(np.isin(t, v), 1, 2), psi=rng.uniform(0, np.pi, t.size))
    old, v5 = InstrumentModel(), InstrumentModel(noise_theta=theta)
    from gaia_asteroseismology.star_inference.instrument_kernel import TERMS
    assert task.V5_TERMS == TERMS
    s = task.arm_stars(lc, None, old, v5, ["old", "v5", "v5_white", "v5_no_weeks", "v5_no_fov", "twin"])
    assert set(s) == {"old", "v5", "v5_white", "v5_no_weeks", "v5_no_fov"}
    assert s["v5_no_weeks"].instrument.noise_terms == ("white", "fov", "drift", "early", "large")
    assert s["v5_no_fov"].prior_var[1] != s["v5"].prior_var[1]                  # the field offset's prior: 2 ppt
    assert set(task.arm_stars(lc, None, old, v5, ["v5_white"])) == {"v5_white"}
    w, f = s["v5_white"], s["v5"]
    assert np.array_equal(w.y, f.y) and np.array_equal(w.X, f.X) and np.array_equal(w.prior_var, f.prior_var)
    assert w.instrument.noise_terms == task.WHITE_TERMS
    assert abs(w.constant_loglike() - f.constant_loglike()) > 1.0     # the correlated terms are off in one only
