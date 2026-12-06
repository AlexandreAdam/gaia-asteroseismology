"""The amortized pipeline's data (M10.3–M10.4): epoch library, training stream, loader, stored held-out sets."""

from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.amortized.loader import (
    TrainingLoader,
    benchmark,
    heldout_batches,
    heldout_stars,
)
from gaia_asteroseismology.amortized.stream import (
    CONTEXT,
    PARAMS,
    VALUE_FEATURES,
    buckets,
    draw_stars,
    pack,
    read_params,
    stream_rng,
)
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
from gaia_asteroseismology.simulation.epoch_library import (
    SPLITS,
    UNUSED,
    build_epoch_library,
    lune_edges,
    read_epoch_library,
    sky_split,
    write_epoch_library,
)
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.star_inference.signal_models import NestedTemplate
from gaia_asteroseismology.tasks import Run, Stage, run_index
from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, draw_challenge


@pytest.fixture(scope="module")
def library_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("library") / "library.h5"
    write_epoch_library(path, build_epoch_library(300, np.random.default_rng(0)))
    return path


@pytest.mark.slow
def test_each_held_out_set_is_one_contiguous_lune_spanning_every_latitude(library_path):
    lib = read_epoch_library(library_path)
    edges = lune_edges(lib.split_seed)
    for name in ("validation", "test"):
        idx = lib.positions(name)
        offset = (lib.lon[idx] - edges[name]) % 360.0
        assert np.all(offset < lib.width)                                   # one interval of longitude
        others = np.flatnonzero(lib.split != SPLITS[name])
        assert not np.any((lib.lon[others] - edges[name]) % 360.0 < lib.width)   # and all of it
        assert lib.lat[idx].min() < -50 and lib.lat[idx].max() > 50         # pole to pole
    assert abs((edges["test"] - edges["validation"]) % 360.0 - 180.0) < 1e-9
    frac = {k: lib.positions(k).size / len(lib) for k in SPLITS}
    assert abs(frac["train"] - 0.8) < 0.08 and abs(frac["test"] - 0.1) < 0.05
    assert np.all(lib.count > 20) and lib.t.size == lib.count.sum()


def test_the_guard_leaves_the_lunes_edges_unused():
    lon = np.linspace(0.0, 359.9, 3600)
    split = sky_split(lon, 3, width=36.0, guard=2.0)
    edges = lune_edges(3)
    unused = split == UNUSED
    assert unused.sum() == pytest.approx(4 * 2.0 * 10, abs=4)               # 2° on both sides of two lunes
    train = lon[split == SPLITS["train"]]
    for edge in edges.values():
        assert np.all(np.minimum((train - edge) % 360.0, (edge + 36.0 - train) % 360.0) >= 2.0 - 0.1)


def test_streams_of_different_splits_differ():
    a, b = stream_rng(5, "train", 0).random(4), stream_rng(5, "validation", 0).random(4)
    assert not np.allclose(a, b) and np.allclose(a, stream_rng(5, "train", 0).random(4))


@pytest.mark.slow
def test_the_signal_prior_and_the_library_replace_the_class_draw_and_the_scanning_law(library_path):
    lib = read_epoch_library(library_path)
    config = ChallengeConfig.matching_inference(n_stars=6, signal_prior=TemplatePrior(), epoch_library=lib,
                                                library_split="test")
    challenge = draw_challenge(config, np.random.default_rng(0))
    assert {str(c) for c in challenge.truth["variability_class"]} == {"nested_template"}


def test_drawn_stars_are_tokens_of_valid_parameters(library_path):
    lib = read_epoch_library(library_path)
    stars, lcf, _ = draw_stars(8, stream_rng(1, "train", 0), library=lib, split="train")
    assert len(stars) == len(lcf.sources) >= 7
    model = NestedTemplate()
    for s in stars:
        assert s.values.shape == (s.n_rows, len(VALUE_FEATURES)) and s.dt[0] >= 0 and s.dt.min() == 0
        assert s.context.shape == (len(CONTEXT),) and s.context[-1] == s.n_rows
        a, nu, gamma, shape, c, r_bp, r_rp, sig_l, _, _ = s.theta
        assert model.valid((nu, gamma, shape, c)) and 0.5 < r_bp < 3 and 0.3 < r_rp < 2 and sig_l == 0   # its own ratios; no LSP
        assert np.allclose(s.values[:, 2:5].sum(axis=1), 1)  # one band per row
    batch = pack(stars)
    assert batch["dt"].shape[1] % 16 == 0 and batch["mask"].sum() == sum(s.n_rows for s in stars)
    assert batch["theta"].shape == (len(stars), len(PARAMS)) and batch["dt"].dtype == np.float64


def test_buckets_group_similar_lengths(library_path):
    lib = read_epoch_library(library_path)
    stars, _, _ = draw_stars(24, stream_rng(2, "train", 0), library=lib)
    groups = buckets(stars, 6, np.random.default_rng(0))
    assert all(len(g) == 6 for g in groups)
    spreads = [max(s.n_rows for s in g) - min(s.n_rows for s in g) for g in groups]
    assert np.mean(spreads) < np.ptp([s.n_rows for s in stars])


def test_batches_keep_to_the_memory_budget():
    """B L² ≤ B₀ L_ref²: 256 stars up to 512 rows, 64 at 1024 (the smoke run's out-of-memory, 2026-11-16)."""
    from types import SimpleNamespace

    from gaia_asteroseismology.amortized.stream import batch_size_at, cut_by_length, padded_length
    assert batch_size_at(256, 512) == 256 and batch_size_at(256, 1024) == 64 and batch_size_at(256, 64) == 256
    rng = np.random.default_rng(0)
    stars = [SimpleNamespace(n_rows=int(n)) for n in rng.integers(30, 1000, 3000)]
    groups = cut_by_length(stars, 256)
    assert sum(len(g) for g in groups) == 3000
    for g in groups:
        length = padded_length(max(s.n_rows for s in g))
        assert len(g) * length**2 <= 256 * 512**2
    assert any(len(g) == 64 for g in groups) and any(len(g) == 256 for g in groups)


@pytest.mark.slow
def test_loader_in_process_is_deterministic(library_path):
    def first(seed):
        with TrainingLoader(library_path, seed=seed, batch_size=4, n_workers=0, pool_batches=2) as loader:
            return next(iter(loader))
    a, b, c = first(3), first(3), first(4)
    np.testing.assert_array_equal(a["theta"], b["theta"])
    assert not np.allclose(a["theta"][:, 0], c["theta"][:, 0])


@pytest.mark.slow
def test_loader_with_worker_processes_delivers_batches(library_path):
    result = benchmark(TrainingLoader(library_path, seed=1, batch_size=8, n_workers=2, pool_batches=2), n_batches=4)
    assert result["stars_per_second"] > 0 and result["batches"] == 4


def make_run(split="validation", n_stars=5, count=2, seed=7, one_mode=False):
    return Run("heldout-test", (
        Stage("library", "epoch-library", {"n_positions": 200, "seed": 0}),
        Stage("set", "training-set", {"prior": "t1-v1", "n_stars": n_stars, "seed": seed, "split": split, "library_stage": "library",
                                      "preset": "default", "one_mode": one_mode}, count=count, depends_on=("library",)),
    ))


@pytest.mark.slow
def test_stored_held_out_shards_read_back_as_the_streams_tokens(tmp_path):
    run = make_run()
    run_index(run, "library", 0, tmp_path)
    for i in range(2):
        run_index(run, "set", i, tmp_path)
    ids, model = [], NestedTemplate()
    lib = read_epoch_library(tmp_path / "library" / "library.h5")
    for i in range(2):
        shard = tmp_path / "set" / f"shard_{i:04d}"
        lcf = read_lightcurves(shard / "lightcurves.h5")
        p = read_params(shard / "params.h5")
        c = p["columns"]
        assert [s.source_id for s in lcf.sources] == c["source_id"].tolist()
        assert p["attrs"]["split"] == "validation" and p["attrs"]["prior"]["period_range"] == [2.0, 1000.0]
        assert all(model.valid((c["frequency"][j], c["linewidth"][j], c["shape"][j], c["dnu_factor"][j]))
                   for j in range(c["source_id"].size))
        stars = heldout_stars(shard)
        assert [s.source_id for s in stars] == c["source_id"].tolist()
        ids += c["source_id"].tolist()
    assert len(ids) == len(set(ids))
    from gaia_asteroseismology.coordinates import ecliptic_to_radec
    radec = np.array([ecliptic_to_radec(lib.lon[i], lib.lat[i]) for i in lib.positions("validation")])
    for s in read_lightcurves(tmp_path / "set" / "shard_0000" / "lightcurves.h5").sources:
        assert np.min(np.hypot(radec[:, 0] - s.ra, radec[:, 1] - s.dec)) < 1e-9   # only validation positions
    batches = list(heldout_batches([tmp_path / "set" / f"shard_{i:04d}" for i in range(2)], batch_size=4))
    assert sum(b["n_rows"].size for b in batches) == len(ids)


@pytest.mark.slow
def test_one_mode_held_out_shards_sit_on_the_slice(tmp_path):
    run = make_run(one_mode=True, count=1)
    run_index(run, "library", 0, tmp_path)
    run_index(run, "set", 0, tmp_path)
    p = read_params(tmp_path / "set" / "shard_0000" / "params.h5")
    assert np.all(p["columns"]["shape"] == 0) and p["attrs"]["prior"]["shape_range"] == [0.0, 0.0]


@pytest.mark.slow
def test_calibrated_shards_keep_their_instrument_and_ratios(tmp_path):
    from gaia_asteroseismology.amortized.stream import read_instrument
    run = Run("heldout-test", (
        Stage("library", "epoch-library", {"n_positions": 200, "seed": 0}),
        Stage("set", "training-set", {"prior": "t1-v1", "n_stars": 8, "seed": 3, "split": "validation", "library_stage": "library",
                                      "preset": "calibrated", "one_mode": True}, depends_on=("library",)),
    ))
    run_index(run, "library", 0, tmp_path)
    run_index(run, "set", 0, tmp_path)
    shard = tmp_path / "set" / "shard_0000"
    inst = read_instrument(shard / "instrument.h5")
    assert inst["attrs"]["drift_residual"] == 1e-4 and bool(inst["attrs"]["drop_bad_epoch_rows"])
    assert {"drift", "bad_epochs"} <= set(inst) and inst["bad_epochs"]["center"].size == 3
    p = read_params(shard / "params.h5")
    assert p["attrs"]["preset"] == "calibrated" and np.std(np.log(p["columns"]["ratio_bp"])) > 0.02
    assert len(heldout_stars(shard)) == p["columns"]["source_id"].size


def test_the_v1_study_plans_the_library_then_the_one_mode_sets():
    from gaia_asteroseismology.jobs.bundles import bundle
    from gaia_asteroseismology.jobs.commands import load_study
    study = load_study(Path(__file__).resolve().parents[1] / "studies" / "m10_heldout_v1.py")
    b = bundle(study.run(), "abc")
    assert set(b) == {"library", "validation-one-mode", "test-one-mode"}
    assert b["validation-one-mode"]["script_args"]["preset"] == "calibrated"
    assert b["test-one-mode"]["slurm"]["array"] == "0-9" and b["test-one-mode"]["slurm"]["cpus_per_task"] == 1


def test_the_v2_study_is_v1_under_a_new_name():
    from gaia_asteroseismology.jobs.bundles import bundle
    from gaia_asteroseismology.jobs.commands import load_study
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    root = Path(__file__).resolve().parents[1] / "studies"
    v1, v2 = (load_study(root / f"m10_heldout_v{k}.py").run() for k in (1, 2))
    assert v2.name == "m10-heldout-v2" and bundle(v1, "abc").keys() == bundle(v2, "abc").keys()
    assert TemplatePrior(shape_range=(0.0, 0.0)).edges == "soft"          # what the training-set task draws from


def test_the_v0_study_plans_the_library_then_four_held_out_sets():
    from gaia_asteroseismology.jobs.bundles import bundle
    from gaia_asteroseismology.jobs.commands import load_study
    study = load_study(Path(__file__).resolve().parents[1] / "studies" / "m10_heldout_v0.py")
    b = bundle(study.run(), "abc")
    assert set(b) == {"library", "validation-one-mode", "test-one-mode", "validation-template", "test-template"}
    assert b["library"]["script_args"]["n_positions"] == 100_000
    for name in set(b) - {"library"}:
        assert b[name]["dependencies"] == ["library"] and b[name]["slurm"]["array"] == "0-9"
        assert b[name]["script_args"]["split"] == name.split("-")[0]
    seeds = {b[n]["script_args"]["seed"] for n in set(b) - {"library"}}
    assert len(seeds) == 4

