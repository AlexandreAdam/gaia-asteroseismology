"""Audit A1: the per-star stage keeps each cell's amplitude estimate and its s profile, and each draw's amplitude, so that
the population fit can replace their interim priors without rerunning the grid (A30, A36); old shards read back NaN."""
import numpy as np

from gaia_asteroseismology.star_inference import adaptive_grid as ag
from gaia_asteroseismology.star_inference import star_stage as ss
from gaia_asteroseismology.star_inference.grid_evaluator import gauss_lobatto

S_NODES, LOG_WS = gauss_lobatto(5, 0.0, 1.0)


def _evaluator(x, u):
    """A cell evaluator's output: log L summed over five nodes of s, each node's log L, Â and σ_Â."""
    base = -0.5 * ((x + 1.5) / 0.02) ** 2 - 0.5 * ((u - 0.6) / 0.3) ** 2
    shape = -0.5 * ((S_NODES[None, :] - (0.3 + 0.2 * (x[:, None] + 1.5))) / 0.2) ** 2          # s prefers ~0.3
    per_s = base[:, None] + shape
    log_like = np.logaddexp.reduce(per_s + LOG_WS[None, :], axis=1)
    return {"log_like": log_like, "log_like_s": per_s, "A_hat": 0.01 * np.exp(x), "A_sd": 0.001 * np.ones_like(x)}


def _result(sid):
    g = ag.refine(_evaluator, ss.X_RANGE, ss.U_RANGE)
    cells = ss._cells_of(g, np.arange(g.n_cells), 0.0, LOG_WS)
    row = {"log_z": g.log_evidence, "cells": g.n_cells, "u_edges": g.u_edges, "s_nodes": S_NODES,
           "s_log_weights": LOG_WS}
    return ss.StarResult(sid, "ok", row, cells), cells, g


def test_each_cell_keeps_its_amplitude_and_its_s_profile(tmp_path):
    r, cells, g = _result(1)
    assert np.all(np.isfinite(cells["a_hat"])) and np.all(np.isfinite(cells["a_sd"]))
    prof = cells[ss.S_PROFILE]
    assert prof.shape == (g.n_cells, ss.N_S_MAX) and np.all(np.isnan(prof[:, 5:]))
    np.testing.assert_allclose(np.logaddexp.reduce(prof[:, :5] + LOG_WS[None, :], axis=1), 0.0, atol=1e-9)
    ss.append(tmp_path / "s.h5", r)
    st = ss.read(tmp_path / "s.h5")
    np.testing.assert_allclose(st["attrs"]["s_nodes"], S_NODES)
    np.testing.assert_allclose(st["attrs"]["s_log_weights"], LOG_WS)
    back = ss.star_cells(st, 0)
    for k in ss.AMPLITUDE:
        np.testing.assert_allclose(back[k], cells[k], rtol=1e-6)
    np.testing.assert_allclose(back[ss.S_PROFILE][:, :5], prof[:, :5], rtol=1e-5, atol=1e-5)
    m = tmp_path / "m.h5"                                          # the merge carries them
    ss.merge([tmp_path / "s.h5"], m)
    np.testing.assert_allclose(ss.star_cells(ss.read(m), 0)["a_hat"], cells["a_hat"], rtol=1e-6)


def test_another_prior_on_s_reweights_a_cell_s_mass():
    """With the profile, a prior p(s) other than the uniform reweights each cell's mass by Σ_j w_j e^{profile_j} p(s_j):
    the same as the evaluator's sum under that prior."""
    _, cells, g = _result(1)
    p = 1.5 - S_NODES                                              # a sloped prior on [0, 1], integrating to one
    prof = cells[ss.S_PROFILE][:, :5]
    reweighted = cells["log_mass"] + np.logaddexp.reduce(prof + LOG_WS[None, :] + np.log(p)[None, :], axis=1)
    xc, uc = (g.x_lo + g.x_hi) / 2, (g.u_lo + g.u_hi) / 2
    direct = np.logaddexp.reduce(_evaluator(xc, uc)["log_like_s"] + LOG_WS + np.log(p), axis=1)
    area = np.log((g.x_hi - g.x_lo) * (g.u_hi - g.u_lo))
    two_d = ~np.all(np.isfinite(cells["u_profile"]), axis=1)      # column cells carry the u offset; the rest exact
    np.testing.assert_allclose(reweighted[two_d], (direct + area)[two_d], atol=1e-9)


def test_a_shard_begun_before_the_columns_reads_them_as_nan(tmp_path):
    r, cells, _ = _result(1)
    old = {k: v for k, v in cells.items() if k not in (*ss.AMPLITUDE, ss.S_PROFILE)}
    ss.append(tmp_path / "s.h5", ss.StarResult(1, "ok", r.row, old))
    ss.append(tmp_path / "s.h5", ss.StarResult(2, "ok", r.row, cells))
    st = ss.read(tmp_path / "s.h5")
    assert np.all(np.isnan(ss.star_cells(st, 0)["a_hat"])) and np.all(np.isfinite(ss.star_cells(st, 1)["a_hat"]))
    assert np.all(np.isnan(ss.star_cells(st, 0)[ss.S_PROFILE]))


def test_each_draw_keeps_its_amplitude(tmp_path):
    k = 6
    draws = {"z": np.zeros((k, ss.N_Z)), "log_l": np.zeros(k), "log_q": np.zeros(k), "log_pi": np.zeros(k),
             "a_hat": np.linspace(0.01, 0.02, k), "a_sd": np.full(k, 0.002)}
    ss.append(tmp_path / "d.h5", ss.StarResult(5, "ok", {"log_z": 0.0}, draws=draws))
    ss.append(tmp_path / "d.h5", ss.StarResult(6, "ok", {"log_z": 0.0},
                                              draws={c: v for c, v in draws.items() if c not in ss.AMPLITUDE}))
    st = ss.read(tmp_path / "d.h5")
    np.testing.assert_allclose(ss.star_draws(st, 0)["a_hat"], draws["a_hat"], rtol=1e-6)
    assert np.all(np.isnan(ss.star_draws(st, 1)["a_hat"]))
