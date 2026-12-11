"""The profile along ν_max (``star_inference.numax_profile``, ``tasks.numax_profile``; study 132): one row per transit,
the lattice, the twin's refusal, the θ of a star's G bin, the LSP's mean, the study's run."""
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from gaia_asteroseismology.observations.lightcurve import LightCurve
from gaia_asteroseismology.star_inference import numax_profile as npf
from gaia_asteroseismology.star_inference.star_likelihood import StarData
from gaia_asteroseismology.tasks import numax_profile as task

ROOT = Path(__file__).resolve().parents[1]


def test_a_transit_present_twice_is_kept_once_with_its_smaller_error():
    t = np.array([1.0, 2.0, 2.0, 3.0, 3.0])
    lc = LightCurve.from_arrays(1, t, [10.0, 11.0, 12.0, 13.0, 14.0], [1.0, 2.0, 0.5, 0.3, 0.4], band=[0, 0, 0, 0, 1],
                                fov=np.ones(5, int), psi=np.zeros(5))
    out, dropped = npf.one_row_per_transit(lc)
    assert dropped == 1
    assert sorted(zip(out.t, out.band, out.value, strict=True)) == [(1.0, 0, 10.0), (2.0, 0, 12.0), (3.0, 0, 13.0), (3.0, 1, 14.0)]
    same, none = npf.one_row_per_transit(out)
    assert none == 0 and same is out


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


def test_a_star_takes_its_g_bin_s_theta_or_the_nearest(tmp_path):
    for b, g in enumerate([(9.5, 10.8), (10.8, 11.0)]):
        (tmp_path / f"star_fit_{b:04d}.json").write_text(json.dumps({"bin": b, "g_range": g, "fit": {"theta": {"s": b}}}))
    assert task.theta_for(tmp_path, 10.9)[:2] == ({"s": 1}, 1)
    assert task.theta_for(tmp_path, 8.2)[:2] == ({"s": 0}, 0)
    assert task.theta_for(tmp_path, 12.0)[1:] == (1, [10.8, 11.0])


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
