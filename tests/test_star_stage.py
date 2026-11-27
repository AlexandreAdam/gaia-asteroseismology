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

TINY = {"max_cells": 150, "max_minutes": 0.15, "lsp_points": 8, "lsp_bands": 2, "n_q": 2, "n_s": 2, "chunk": 512}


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
    with pytest.raises(ValueError, match="F1"):
        run_index(run, "stars", 0, tmp_path, force=True)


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
    assert ss.term(stage, 0, dens) == pytest.approx(ag.integrate(g, dens), abs=1e-9)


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
    from gaia_asteroseismology.amortized.exact import OUTLIER_DOF
    from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
    inst = ss.base_instrument()
    assert inst.outlier_dof == 1.0 == OUTLIER_DOF and inst.outlier_floor == 0.1
    assert ss.OUTLIER_DOF == OUTLIER_DOF and ss.OUTLIER_FLOOR == 0.1
    p = GridPriors()
    assert p.n_s == 7 and p.n_q == 9 and p.refits == 1
