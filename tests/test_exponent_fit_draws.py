"""The population fit on NPE-IS's weighted draws (audit F5, design T1 §2b): each star's term from its draws against the
closed form, the draws thinned, and a survey mixing cells, draws and mixtures."""
import numpy as np
import pytest

from gaia_asteroseismology.population_inference import exponent_fit as ef

pytest.importorskip("jax")


def _gaussian_star(y0, S, k, rng, scale=0.05):
    """A star whose likelihood is N(y; y0, S) in y = (x, x − u), as NPE-IS stores it: draws of a broad Gaussian q in
    (x, u), log L, log q, and π = 1 (no nuisances)."""
    m = np.array([y0[0], y0[0] - y0[1]])
    z2 = m + scale * rng.standard_normal((k, 2))
    y = np.stack([z2[:, 0], z2[:, 0] - z2[:, 1]], -1)
    d = y - y0
    Si = np.linalg.inv(S)
    log_l = -0.5 * (np.einsum("ki,ij,kj->k", d, Si, d) + np.log((2 * np.pi) ** 2 * np.linalg.det(S)))
    log_q = -0.5 * np.sum(((z2 - m) / scale) ** 2, 1) - np.log(2 * np.pi * scale**2)
    z = np.concatenate([z2, np.zeros((k, 5))], 1)
    return {"z": z, "log_l": log_l, "log_q": log_q, "log_pi": np.zeros(k)}


def test_the_draws_term_matches_the_closed_form():
    import jax
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(1)
    y0, S = np.array([-1.0, -1.6]), np.array([[0.02**2, 0.0001], [0.0001, 0.015**2]])
    st = _gaussian_star(y0, S, 20000, rng)
    my, cy = np.array([[-1.02, -1.58], [-0.95, -1.65]]), np.array([np.diag([0.03**2, 0.02**2])] * 2)
    want = np.asarray(ef._mixture_log_term(np.zeros((2, 1)), np.tile(y0, (2, 1, 1)), np.tile(S, (2, 1, 1, 1)), my, cy))
    for max_draws in (0, 1024):                                        # all draws, and thinned
        d = ef.draws_from_stage(st, max_draws=max_draws, rng=np.random.default_rng(2))
        assert len(d) == (20000 if max_draws == 0 else 1024)
        got = np.asarray(ef.draws_log_term(np.tile(d, (2, 1, 1)), my, cy))
        np.testing.assert_allclose(got, want, atol=0.05 if max_draws else 0.02)   # importance sampling's error
    with pytest.raises(ValueError, match="no weight"):
        ef.draws_from_stage({**st, "log_l": np.full(20000, -np.inf)})


def test_a_survey_mixes_cells_draws_and_mixtures():
    """The same stars as Gaussian mixtures, and with some of them as draws or cells: the log likelihood's changes with
    θ agree (each star's own constant aside), its gradient finite."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(3)
    n = 9
    L, T = rng.uniform(2.6, 3.6, n), -0.15 + 0.01 * rng.standard_normal(n)
    y0 = np.stack([-1.0 - 0.6 * (L - 3), -1.6 - 0.45 * (L - 3)], -1)
    S = np.diag([0.02**2, 0.015**2])
    mixtures = [("mixture", (np.zeros(1), y[None], S[None])) for y in y0]
    mixed = []
    for i, y in enumerate(y0):
        if i % 3 == 0:
            mixed.append(("draws", ef.draws_from_stage(_gaussian_star(y, S, 20000, rng), max_draws=0)))
        elif i % 3 == 1:                                                   # a fine grid of cells, mass ∝ L over each
            xs = np.linspace(y[0] - 0.12, y[0] + 0.12, 49)
            us = np.linspace(y[0] - y[1] - 0.1, y[0] - y[1] + 0.1, 41)
            xc, uc = np.meshgrid((xs[1:] + xs[:-1]) / 2, (us[1:] + us[:-1]) / 2, indexing="ij")
            d = np.stack([xc - y[0], xc - uc - y[1]], -1)
            lm = -0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(S), d) + np.log(np.diff(xs)[0] * np.diff(us)[0])
            mixed.append(("cells", np.stack([np.repeat(xs[:-1], 40), np.repeat(xs[1:], 40),
                                             np.tile(us[:-1], 48), np.tile(us[1:], 48), lm.ravel()], -1)))
        else:
            mixed.append(mixtures[i])
    args = (L, T, np.full(n, np.nan))
    a = ef.Survey.from_stars(mixtures, *args)
    b = ef.Survey.from_stars(mixed, *args)
    assert list(b.kind) == [2, 1, 0] * 3 and b.draws.shape[0] == 3 and b.pieces.shape[0] == 3 and b.lw.shape[0] == 3
    th0 = ef.start(a)
    th1 = th0.copy()
    th1[ef.NAMES.index("a_g")] += 0.05
    th1[ef.NAMES.index("log_s_nu")] = np.log(0.03)

    def ll(data, th):
        conv = ef.Survey(*(jnp.asarray(v) for v in (data.lw, data.mu, data.S, data.L_obs, data.T_obs, data.M_obs,
                                                    data.F_obs, data.F_err)),
                         pieces=None if data.pieces is None else jnp.asarray(data.pieces),
                         draws=None if data.draws is None else jnp.asarray(data.draws), kind=data.kind)
        return ef.log_likelihood(jnp.asarray(th), conv)
    da = float(ll(a, th1) - ll(a, th0))
    db = float(ll(b, th1) - ll(b, th0))
    assert abs(da - db) < 0.05 * max(1.0, abs(da))
    g = jax.grad(lambda t: ll(b, t))(jnp.asarray(th0))
    assert np.all(np.isfinite(np.asarray(g)))


def test_population_fit_reads_a_stage_file_of_draws_and_cells(tmp_path):
    """``population-fit`` on a stage file mixing NPE-IS stars (draws) and grid stars (cells), a flagged star left out."""
    import json

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    execute("rehearsal-survey", run="r", stage="survey", index=0, count=1, output_root=tmp_path / "run",
            options={"n_stars": 30, "n_positions": 50, "seed": 7})
    with np.load(tmp_path / "run" / "survey" / "truth.npz") as f:
        sid, logy = f["source_id"], f["logy"]
    rng, S, shard = np.random.default_rng(4), np.diag([0.02**2, 0.015**2]), tmp_path / "stars.h5"
    for i, (s, y) in enumerate(zip(sid, logy, strict=True)):
        if i % 2:
            d = _gaussian_star(y, S, 4000, rng)
            ss.append(shard, ss.StarResult(int(s), "flagged" if i == 1 else "ok", {"log_z": 0.0}, draws=d))
        else:
            u = y[0] - y[1]
            cells = {"x_lo": np.array([y[0] - 0.02]), "x_hi": np.array([y[0] + 0.02]), "u_lo": np.array([u - 0.02]),
                     "u_hi": np.array([u + 0.02]), "log_mass": np.zeros(1), "u_profile": np.full((1, 10), np.nan)}
            ss.append(shard, ss.StarResult(int(s), "ok", {"log_z": 0.0, "u_edges": np.linspace(0, 1.1, 11)}, cells))
    execute("population-fit", run="r", stage="fit", index=0, count=1, output_root=tmp_path / "run",
            options={"domain": "none", "stars": str(shard), "truth": str(tmp_path / "run" / "survey" / "truth.npz"), "maxiter": 200,
                     "max_draws": 256})
    out = json.loads((tmp_path / "run" / "fit" / "fit.json").read_text())
    assert out["forms"] == {"cells": 15, "draws": 14} and out["left_out"] == {"stage_flagged": 1, "held_out": 0}
    assert out["rungs"] == {"0": 29}
    assert np.isfinite(out["fit_cells"]["theta"]["a_g"]) and out["max_draws"] == 256
