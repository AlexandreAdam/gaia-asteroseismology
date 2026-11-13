"""The pipeline as tasks (design M5d.1): a sharded run gives the files of one run_pipeline call."""
import json

import h5py
import numpy as np
import pytest

from gaia_asteroseismology.population_inference.evidence_priors import PopulationPriors
from gaia_asteroseismology.star_inference.pipeline_files import (
    merge_pipeline_outputs,
    read_likelihoods,
    run_pipeline,
)
from gaia_asteroseismology.tasks import Run, Stage, run_index
from gaia_asteroseismology.tasks.pipeline import star_slice

COARSE = dict(solar=dict(width=2.0, ln_step=0.05, n_linewidth=3, tail_step=0.2), mode=dict(ln_step=0.6))
COARSE_OPTIONS = {f"{cls}_{k}": v for cls, opts in COARSE.items() for k, v in opts.items()}   # as task options


def test_star_slices_cover_the_set_once():
    for n_stars, count in ((10, 3), (7, 7), (3, 5), (1000, 64)):
        covered = [i for k in range(count) for i in range(n_stars)[star_slice(k, count, n_stars)]]
        assert covered == list(range(n_stars))


def pipeline_run(n_stars=3, shards=2):
    return Run("pipe", (
        Stage("set", "self-challenge-set", {"preset": "matching_inference", "n_stars": n_stars, "seed": 5}),
        Stage("shards", "pipeline-shard", {"lightcurves_stage": "set", **COARSE_OPTIONS}, count=shards,
              depends_on=("set",)),
        Stage("merge", "pipeline-merge", {"shards_stage": "shards", "n_shards": shards}, depends_on=("shards",)),
        Stage("summary", "pipeline-summary", {"merge_stage": "merge", "set_stage": "set"},
              depends_on=("merge", "set")),
    ))


@pytest.mark.slow
def test_sharded_run_equals_one_pipeline_call(tmp_path):
    run = pipeline_run()
    root = tmp_path / "out"
    run_index(run, "set", 0, root)
    run_index(run, "shards", 1, root)                       # out of order on purpose
    with pytest.raises(RuntimeError, match=r"\[0\]"):        # the merge names the missing shard
        run_index(run, "merge", 0, root)
    run_index(run, "shards", 0, root)
    run_index(run, "merge", 0, root)
    run_index(run, "summary", 0, root)

    ref = run_pipeline(root / "set" / "lightcurves.h5", tmp_path / "ref", PopulationPriors(),
                       pipeline_version="x", grid=COARSE)
    merged, single = read_likelihoods(root / "merge" / "likelihoods.h5"), read_likelihoods(ref["likelihoods"])
    np.testing.assert_array_equal(merged.stars["source_id"], single.stars["source_id"])
    for k in single.classes:
        np.testing.assert_allclose(merged.classes[k]["log_evidence"], single.classes[k]["log_evidence"],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(merged.classes[k]["cells"]["log_likelihood"],
                                   single.classes[k]["cells"]["log_likelihood"], rtol=0, atol=1e-10)
    with h5py.File(root / "merge" / "estimates.h5") as a, h5py.File(ref["estimates"]) as b:
        np.testing.assert_allclose(a["estimates/log_z_solar_like"][()], b["estimates/log_z_solar_like"][()],
                                   rtol=0, atol=1e-10)

    summary = json.loads((root / "summary" / "summary.json").read_text())
    assert summary["n_stars"] == 3 and summary["status"] == {"ok": 3}
    assert (root / "summary" / "estimates.h5").exists() and (root / "summary" / "truth.h5").exists()

    # shards from another code version are merged and the versions recorded; other settings are refused
    other = tmp_path / "other"
    run_pipeline(root / "set" / "lightcurves.h5", other, PopulationPriors(), pipeline_version="y", grid=COARSE,
                 stars=slice(1, 3))                         # shard 1's stars, at another code version
    mixed = merge_pipeline_outputs([root / "shards" / "shard_0000", other], tmp_path / "mixed")
    assert mixed["pipeline_version"].startswith("mixed:") and mixed["pipeline_version"].endswith(",y")
    coarser = tmp_path / "coarser"
    run_pipeline(root / "set" / "lightcurves.h5", coarser, PopulationPriors(), pipeline_version="y",
                 grid={**COARSE, "mode": {"ln_step": 2.0}}, stars=slice(1, 3))
    with pytest.raises(ValueError, match="pipeline_settings"):
        merge_pipeline_outputs([root / "shards" / "shard_0000", coarser], tmp_path / "bad")
