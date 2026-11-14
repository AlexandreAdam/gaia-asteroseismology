"""Training sets for the amortized pipeline (M10.3): shards of simulated stars with known nested-template parameters."""
import numpy as np
import pytest

from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.star_inference.signal_models import NestedTemplate
from gaia_asteroseismology.tasks import Run, Stage, run_index
from gaia_asteroseismology.tasks.training import CONTEXT, PARAMS, read_params
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge


def test_the_signal_prior_replaces_the_class_draw():
    config = ChallengeConfig.matching_inference(n_stars=4, signal_prior=TemplatePrior())
    challenge = draw_challenge(config, np.random.default_rng(0))
    classes = {str(c) for c in challenge.truth["variability_class"]}
    assert classes == {"nested_template"} and "nested_template_shape" in challenge.truth


def make_run(preset="matching_inference", n_stars=5, count=2, seed=7):
    return Run("training-test", (Stage("train", "training-set", {"n_stars": n_stars, "seed": seed, "preset": preset},
                                       count=count),))


@pytest.mark.parametrize("preset", ["matching_inference", "default"])
def test_shards_hold_aligned_light_curves_and_parameters(tmp_path, preset):
    run = make_run(preset)
    for i in range(2):
        run_index(run, "train", i, tmp_path)
    ids = []
    model = NestedTemplate()
    for i in range(2):
        shard = tmp_path / "train" / f"shard_{i:04d}"
        lcf = read_lightcurves(shard / "lightcurves.h5")
        p = read_params(shard / "params.h5")
        c = p["columns"]
        assert [s.source_id for s in lcf.sources] == c["source_id"].tolist()
        assert c["n_rows"].tolist() == [lc.t.size for lc in lcf.lightcurves]
        assert np.allclose(c["t0"], [lc.t.min() for lc in lcf.lightcurves])
        assert all(model.valid((c["frequency"][j], c["linewidth"][j], c["shape"][j], c["dnu_factor"][j]))
                   for j in range(c["source_id"].size))
        assert set(PARAMS + CONTEXT) <= set(c) and p["attrs"]["preset"] == preset and p["attrs"]["index"] == i
        assert p["attrs"]["prior"]["period_range"] == [2.0, 1000.0]
        ids += c["source_id"].tolist()
    assert len(ids) == len(set(ids)) == 10                     # unique across shards


def test_shards_are_reproducible_and_differ_between_indices(tmp_path):
    run = make_run()
    for root in ("a", "b"):
        run_index(run, "train", 0, tmp_path / root)
    run_index(run, "train", 1, tmp_path / "a")
    a0 = read_params(tmp_path / "a" / "train" / "shard_0000" / "params.h5")["columns"]
    b0 = read_params(tmp_path / "b" / "train" / "shard_0000" / "params.h5")["columns"]
    a1 = read_params(tmp_path / "a" / "train" / "shard_0001" / "params.h5")["columns"]
    for k in PARAMS:
        np.testing.assert_array_equal(a0[k], b0[k])
    assert not np.allclose(a0["amplitude"], a1["amplitude"])


def test_one_mode_shards_sit_on_the_slice(tmp_path):
    run = Run("training-test", (Stage("train", "training-set", {"n_stars": 4, "seed": 3, "preset": "matching_inference",
                                                                 "one_mode": True}),))
    run_index(run, "train", 0, tmp_path)
    p = read_params(tmp_path / "train" / "shard_0000" / "params.h5")
    assert np.all(p["columns"]["shape"] == 0) and p["attrs"]["prior"]["shape_range"] == [0.0, 0.0]


def test_the_v0_study_plans_two_arrays_of_cpu_tasks():
    from pathlib import Path

    from gaia_asteroseismology.jobs.bundles import bundle
    from gaia_asteroseismology.jobs.commands import load_study
    study = load_study(Path(__file__).resolve().parents[1] / "studies" / "m10_training_v0.py")
    b = bundle(study.run(), "abc")
    assert set(b) == {"one-mode", "template"}
    assert b["one-mode"]["slurm"]["array"] == "0-99" and b["one-mode"]["script_args"]["one_mode"] is True
    assert "gres" not in b["template"]["slurm"] and b["template"]["script_args"]["n_stars"] == 10_000
    assert b["one-mode"]["script_args"]["seed"] != b["template"]["script_args"]["seed"]
