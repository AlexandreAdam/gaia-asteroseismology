"""T1's per-star stage (``star_inference.star_stage``, tasks ``star-stage`` and ``star-merge``): a small simulated shard
written and read through the real files, each star's instrument from an instrument file, the stored likelihood per
star, a resubmit that skips the done stars, a task stopped by its time and continued, the merge, and the guard against
real epochs without a fitted instrument."""
import h5py
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import star_stage as ss
from gaia_asteroseismology.star_inference.instrument_fit import NPIX, InstrumentFit
from gaia_asteroseismology.tasks import Run, Stage, run_index

TINY = {"prior": "t1-v1", "max_cells": 150, "max_minutes": 0.15, "lsp_points": 8, "lsp_bands": 2, "n_q": 2, "n_s": 2, "chunk": 512}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, write_clean
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    d = tmp_path_factory.mktemp("stage")
    lib = build_epoch_library(100, np.random.default_rng(0), split_seed=2026)
    cfg = ChallengeConfig.calibrated(n_stars=3, epoch_library=lib, bands=(0,), error_jitter=1e-3,
                                     signal_prior=TemplatePrior(lsp=True, period_range=(5.0, 200.0)))
    ch = draw_challenge(cfg, np.random.default_rng(1))
    lcf = read_lightcurves(write_challenge_lightcurves(ch, d / "exchange.h5"))
    write_clean(d / "lightcurves.h5", lcf, producer="test")
    m = InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, np.inf]), np.array([[1e-3]]), np.zeros((1, 1)),
                      np.array([[0.005]]), np.array([[100]]), np.zeros(NPIX), np.zeros(NPIX), np.zeros(NPIX, np.int64),
                      drift_edges=np.array([0.0, 1e4]), drift=np.array([0.0]), drift_error=np.array([1e-5]))
    m.to_npz(d / "instrument.npz")
    return d


def run_stage(root, files, **extra):
    run = Run("t", (Stage("stars", "star-stage", {"lightcurves": str(files / "lightcurves.h5"),
                                                  "instrument": str(files / "instrument.npz"), **TINY, **extra}),
                    Stage("merge", "star-merge", {"from_stage": "stars", "from_count": 1}, depends_on=("stars",))))
    return run, run_index(run, "stars", 0, root, force=True)["result"]


@pytest.mark.slow
def test_a_shard_is_analysed_star_by_star_resumed_and_merged(files, tmp_path):
    run, first = run_stage(tmp_path, files)
    assert first["new"] == 3 and first["skipped_done"] == 0
    stage = ss.read(tmp_path / "stars" / "shard_0000.h5")
    st = stage["stars"]
    assert len(st["source_id"]) == 3 and np.allclose(st["jitter"], 1e-3) and np.allclose(st["eps"], 0.005)
    for i in range(3):
        cells = ss.star_cells(stage, i)
        assert len(cells["log_mass"]) == st["cells_count"][i] > 0
        assert st["numax_16"][i] <= st["numax_50"][i] <= st["numax_84"][i]
        assert np.isfinite(st["log_z"][i]) and np.isfinite(st["log_k"][i])
        assert np.all(np.isnan(st["ppc_chi2"]))                           # reserved for T1.15 (f)
    assert len(stage["lsp"]["log_weights"]) == int(np.sum(st["lsp_count"])) > 0
    _, again = run_stage(tmp_path, files)                                  # a resubmit: every star already done
    assert again["new"] == 0 and again["skipped_done"] == 3
    merged = run_index(run, "merge", 0, tmp_path, force=True)["result"]
    assert merged["stars"] == 3
    m = ss.read(tmp_path / "merge" / "stars.h5")
    np.testing.assert_array_equal(np.sort(m["stars"]["source_id"]), np.sort(st["source_id"]))
    for i in range(3):
        np.testing.assert_array_equal(ss.star_cells(m, i)["log_mass"], ss.star_cells(stage, i)["log_mass"])


@pytest.mark.slow
def test_a_task_out_of_time_stops_between_stars_and_continues(files, tmp_path):
    from gaia_asteroseismology.tasks.star_stage import ShardIncomplete
    with pytest.raises(ShardIncomplete):
        run_stage(tmp_path, files, task_minutes=1e-4, no_lsp=True)         # one star, then out of time
    assert len(ss.done(tmp_path / "stars" / "shard_0000.h5")) == 1
    _, rest = run_stage(tmp_path, files, no_lsp=True)
    assert rest["new"] == 2 and rest["skipped_done"] == 1


def test_a_star_the_instrument_cannot_serve_fails_alone(files, tmp_path):
    """Audit D3: a colour bin with no fitted G bin used to raise outside the star's try and fail the whole shard (and
    every resubmission); now each such star is recorded as failed and the shard completes."""
    from gaia_asteroseismology.star_inference.instrument_fit import NPIX, InstrumentFit
    empty = tmp_path / "instrument_empty.npz"
    InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, -10.0, np.inf]), np.array([[1e-3, np.nan]]),
                  np.zeros((1, 2)), np.array([[0.01, np.nan]]), np.ones((1, 2), np.int64), np.zeros(NPIX),
                  np.zeros(NPIX), np.zeros(NPIX, np.int64)).to_npz(empty)
    _, result = run_stage(tmp_path, files, instrument=str(empty), no_lsp=True)
    assert result["new"] == 3 and result.get("failed") == 3
    st = ss.read(tmp_path / "stars" / "shard_0000.h5")["stars"]
    assert np.all(np.isnan(st["jitter"]))                                       # no instrument was built


def test_real_epochs_need_a_fitted_instrument(files, tmp_path):
    import shutil
    real = tmp_path / "real.h5"
    shutil.copy(files / "lightcurves.h5", real)
    with h5py.File(real, "a") as h5:
        h5.attrs["gaia_release"] = "DR4"                              # the schema's value (file_schema)
    run = Run("t", (Stage("stars", "star-stage", {"lightcurves": str(real), **TINY}),))
    with pytest.raises(ValueError, match="A10"):                       # DR4 without the AF window field: refused
        run_index(run, "stars", 0, tmp_path, force=True)
    run = Run("t", (Stage("stars", "star-stage", {"lightcurves": str(real), "allow_no_window": True, **TINY}),))
    with pytest.raises(ValueError, match="F1"):
        run_index(run, "stars", 0, tmp_path, force=True)



def test_the_stage_records_its_light_curves_and_instruments_windows(files, tmp_path):
    """``stage_windows`` (T1.28 R5): a clean file's recorded version, else its times' reading; ``not-dr4`` for simulated
    epochs; the instrument's recorded version, ``unrecorded`` for a file from before R5, ``none`` without one."""
    import shutil
    from dataclasses import replace

    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    from gaia_asteroseismology.tasks.star_stage import stage_windows
    real = tmp_path / "real.h5"
    shutil.copy(files / "lightcurves.h5", real)
    assert stage_windows([files / "lightcurves.h5"], None) == {"common_windows": "not-dr4", "instrument_windows": "none"}
    with h5py.File(real, "a") as h5:
        h5.attrs["gaia_release"] = "DR4"
        h5.attrs["common_windows"] = "dr4-w1"
    legacy = InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, np.inf]), np.ones((1, 1)), np.zeros((1, 1)),
                           np.zeros((1, 1)), np.ones((1, 1), int))
    assert stage_windows([real], legacy) == {"common_windows": "dr4-w1", "instrument_windows": "unrecorded"}
    legacy.to_npz(tmp_path / "i.npz")
    fitted = replace(InstrumentFit.from_npz(tmp_path / "i.npz"), common_windows="dr4-w1")
    fitted.to_npz(tmp_path / "i.npz")
    assert stage_windows([real], InstrumentFit.from_npz(tmp_path / "i.npz"))["instrument_windows"] == "dr4-w1"


def test_append_and_merge_keep_the_ragged_tables_straight(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    def result(sid, n):
        cells = {k: np.full(n, float(sid)) for k in ss.CELL_COLUMNS if k != "u_profile"}
        cells["u_profile"] = np.full((n, ss.N_U_PROFILE), np.nan)
        return ss.StarResult(sid, "ok", {"log_z": 1.0, "cells": n}, cells, np.full((2, 3), sid), np.zeros(2))
    ss.append(a, result(1, 3))
    ss.append(a, result(2, 5))
    ss.append(b, result(3, 4))
    ss.append(b, result(2, 5))                                            # a star done in two shards: kept once
    assert ss.done(a) == {1, 2}
    assert ss.merge([a, b], tmp_path / "m.h5") == 3
    m = ss.read(tmp_path / "m.h5")
    for i, sid in enumerate(m["stars"]["source_id"]):
        assert np.all(ss.star_cells(m, i)["log_mass"] == sid)
    short = ss.analyse(type("S", (), {"y": np.zeros(5)})(), 9)            # too few rows: stored as "short"
    assert short.status == "short"
    c, d = tmp_path / "c.h5", tmp_path / "d.h5"                          # shards run under two priors: refused
    ss.append(c, result(4, 2), attrs={"prior": "t1-dr4"})
    ss.append(d, result(5, 2), attrs={"prior": "t1-v1"})
    with pytest.raises(ValueError, match="different priors"):
        ss.merge([c, d], tmp_path / "m2.h5")
    assert ss.merge([c, a], tmp_path / "m3.h5") == 3                     # a file without the attribute is not checked
    e, f = tmp_path / "e.h5", tmp_path / "f.h5"                          # light curves of two clean-ups: refused (R5)
    ss.append(e, result(6, 2), attrs={"prior": "t1-v1", "common_windows": "dr4-w1", "instrument_windows": "kept"})
    ss.append(f, result(7, 2), attrs={"prior": "t1-v1", "common_windows": "kept", "instrument_windows": "kept"})
    with pytest.raises(ValueError, match="light curves' common windows"):
        ss.merge([e, f], tmp_path / "m4.h5")


def _grid_result(sid, f):
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    g = ag.refine(f, ss.X_RANGE, ss.U_RANGE)
    cells = ss._cells_of(g, np.arange(g.n_cells), 0.0)
    return ss.StarResult(sid, "ok", {"log_z": g.log_evidence, "cells": g.n_cells, "u_edges": g.u_edges}, cells), cells


def _peaked(x, u):                                       # peaked in x, slow in u: column cells with profiles
    return -0.5 * ((x + 1.5) / 0.02) ** 2 - 0.5 * ((u - 0.6) / 0.3) ** 2


def _two_d(x, u):                                        # refined in both: most cells without a profile
    return -0.5 * ((x + 1.0) / 0.01) ** 2 - 0.5 * ((u - 0.6) / 0.05) ** 2


def test_a_new_shard_stores_its_cells_compactly_and_gives_them_back(tmp_path):
    """Format 2 (audit B1, DR4's scale): float32, compressed, profiles only for column cells; the same cells back."""
    import h5py
    for sid, f in ((1, _peaked), (2, _two_d)):
        r, cells = _grid_result(sid, f)
        ss.append(tmp_path / "s.h5", r)
    with h5py.File(tmp_path / "s.h5") as h5:
        assert h5.attrs["cells_format"] == 2 and "u_profile" not in h5["cells"] and "profiles" in h5["cells"]
    st = ss.read(tmp_path / "s.h5")
    for i, f in enumerate((_peaked, _two_d)):
        _, cells = _grid_result(i + 1, f)
        back = ss.star_cells(st, i)
        for k in ss.BOUNDS:
            np.testing.assert_allclose(back[k], cells[k], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.isnan(back["u_profile"]), np.isnan(cells["u_profile"]))
        np.testing.assert_allclose(back["u_profile"][~np.isnan(back["u_profile"])],
                                   cells["u_profile"][~np.isnan(cells["u_profile"])], rtol=1e-6, atol=1e-6)


def test_a_shard_begun_in_format_1_keeps_it_and_merges_into_2(tmp_path, monkeypatch):
    """A resubmitted task appends to its shard in the shard's own format (study 66's shards were begun in 1, with no
    format mark); merging shards of both formats writes 2, every star's cells intact; 2 is much smaller."""
    import h5py
    old = tmp_path / "old.h5"
    monkeypatch.setattr(ss, "CELLS_FORMAT", 1)
    r1, c1 = _grid_result(1, _two_d)
    ss.append(old, r1)
    with h5py.File(old, "a") as h5:
        del h5.attrs["cells_format"]                         # as the code before formats wrote it
    monkeypatch.setattr(ss, "CELLS_FORMAT", 2)
    r2, c2 = _grid_result(2, _peaked)
    ss.append(old, r2)                                      # the resubmission, with today's code
    with h5py.File(old) as h5:
        assert "u_profile" in h5["cells"] and "profiles" not in h5["cells"]
    new = tmp_path / "new.h5"
    r3, c3 = _grid_result(3, _two_d)
    ss.append(new, r3)
    assert ss.merge([old, new], tmp_path / "m.h5") == 3
    m = ss.read(tmp_path / "m.h5")
    with h5py.File(tmp_path / "m.h5") as h5:
        assert h5.attrs["cells_format"] == 2
    for i, cells in enumerate((c1, c2, c3)):
        np.testing.assert_allclose(ss.star_cells(m, i)["log_mass"], cells["log_mass"], rtol=1e-6, atol=1e-5)
    one = tmp_path / "one.h5"
    monkeypatch.setattr(ss, "CELLS_FORMAT", 1)
    ss.append(one, _grid_result(9, _two_d)[0])
    monkeypatch.setattr(ss, "CELLS_FORMAT", 2)
    two = tmp_path / "two.h5"
    ss.append(two, _grid_result(9, _two_d)[0])
    assert two.stat().st_size < one.stat().st_size / 4


def test_stored_cells_give_the_grids_own_terms(tmp_path):
    """A grid's cells, column cells and their profiles included, stored and read back: the same population terms."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag

    def f(x, u):                                        # a likelihood peaked in x, slowly varying in u: column cells
        return -0.5 * ((x + 1.5) / 0.02) ** 2 - 0.5 * ((u - 0.6) / 0.3) ** 2
    g = ag.refine(f, ss.X_RANGE, ss.U_RANGE)
    assert g.spans_u.any()
    cells = ss._cells_of(g, np.arange(g.n_cells), 0.0)
    r = ss.StarResult(7, "ok", {"log_z": g.log_evidence, "cells": g.n_cells, "u_edges": g.u_edges}, cells)
    ss.append(tmp_path / "s.h5", r)
    stage = ss.read(tmp_path / "s.h5")

    def dens(x, u):
        return -0.5 * ((x + 1.52) / 0.05) ** 2 - 0.5 * ((x - u - (-2.1)) / 0.1) ** 2
    assert ss.term(stage, 0, dens) == pytest.approx(ag.integrate(g, dens), abs=1e-6)   # float32 storage (format 2)


def test_a_task_starts_a_star_only_if_its_longest_so_far_fits():
    """The rehearsal's tasks (2 h, a 110-minute budget, stars of 23–45 minutes) were killed mid-star: a star is started
    only if the longest one done so far fits in what is left."""
    from gaia_asteroseismology.tasks.star_stage import stop_before
    budget = 110 * 60
    assert not stop_before(0.0, [], budget)                                  # the first star always starts
    assert not stop_before(60 * 70, [60 * 30, 60 * 40], budget)              # 70 + 40 ≤ 110
    assert stop_before(60 * 75, [60 * 30, 60 * 45], budget)                  # 75 + 45 > 110: stop between stars
    assert stop_before(60 * 111, [], budget)
    assert not stop_before(1e9, [1e9], 0)                                    # no budget: never stop


def test_the_dr4_paths_likelihood_is_the_decided_one():
    """Audit C2: the stage's outlier component is A37's Cauchy with width floor 0.1, the same as the exact likelihood's
    (NPE-IS); the cell's nodes are A40's (7 Gauss–Lobatto in s, 9 in log Q, the outlier EM re-run once at Â)."""
    from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
    from gaia_asteroseismology.star_inference.instrument_model import likelihood_instrument
    inst = likelihood_instrument()
    assert inst.outlier_dof == 1.0 and inst.outlier_floor == 0.1 and inst.outlier_scale == 10.0
    p = GridPriors()
    assert p.n_s == 7 and p.n_q == 9 and p.refits == 1


def test_the_stage_runs_over_a_set_of_clean_files(files, tmp_path):
    """Audit D2: ``--splits S`` reads ``epochs-to-clean``'s directory, index i taking split i mod S of clean_<⌊i/S⌋>.h5;
    a batch whose summary records no clean file gives empty tasks, and the merge skips their missing shards. Every star
    fails at once here (an instrument with no fitted bin, as in D3's test), which keeps the test fast and still checks
    which star each task reads."""
    import json

    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, write_clean
    from gaia_asteroseismology.star_inference.instrument_fit import NPIX, InstrumentFit
    clean = tmp_path / "clean"
    clean.mkdir()
    write_clean(clean / "clean_0000.h5", read_lightcurves(files / "lightcurves.h5", stars=slice(0, 2)), producer="test")
    write_clean(clean / "clean_0001.h5", read_lightcurves(files / "lightcurves.h5", stars=slice(2, 3)), producer="test")
    (clean / "summary_0002.json").write_text(json.dumps({"stars": 0, "clean_file": None}))
    empty = tmp_path / "instrument_empty.npz"
    InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, -10.0, np.inf]), np.array([[1e-3, np.nan]]),
                  np.zeros((1, 2)), np.array([[0.01, np.nan]]), np.ones((1, 2), np.int64), np.zeros(NPIX),
                  np.zeros(NPIX), np.zeros(NPIX, np.int64)).to_npz(empty)
    run = Run("t", (Stage("stars", "star-stage", {"lightcurves": str(clean), "splits": 2, "instrument": str(empty),
                                                  "no_lsp": True, **TINY}, count=6),
                    Stage("merge", "star-merge", {"from_stage": "stars", "from_count": 6}, depends_on=("stars",))))
    results = [run_index(run, "stars", i, tmp_path / "out", force=True)["result"] for i in range(6)]
    assert [r["stars"] for r in results] == [1, 1, 0, 1, 0, 0]     # file 1 has one star: its first split is empty
    ids = read_lightcurves(files / "lightcurves.h5").lightcurves.source_id
    for i, sid in ((0, ids[0]), (1, ids[1]), (3, ids[2])):
        assert ss.done(tmp_path / "out" / "stars" / f"shard_{i:04d}.h5") == {int(sid)}
    assert not (tmp_path / "out" / "stars" / "shard_0004.h5").exists()
    merged = run_index(run, "merge", 0, tmp_path / "out", force=True)["result"]
    assert merged["stars"] == 3 and merged.get("failed") == 3
    (clean / "summary_0002.json").unlink()                           # epochs-to-clean not done for batch 2: refused
    with pytest.raises(FileNotFoundError, match="epochs-to-clean 2"):
        run_index(run, "stars", 4, tmp_path / "out2", force=True)
