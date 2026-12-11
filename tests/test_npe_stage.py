"""NPE-IS as a method of the per-star stage (audit F5, PLAN T1.19 (d)): the head's tokens from the rows the likelihood
sees, the draws stored with their log L, log q and log π, a resubmitted shard, shards begun before the draws, and the
fallback ladder (part 2): the stars a merged file leaves, retried from their recorded light curves and laid over it."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gaia_asteroseismology.tasks.production_arms import HEAD_NAMES

IS = {"prior": "t1-v1", "method": "npe-is", "head": "/fake/model.eqx", "batch": 3, "head_draws": 64, "is_draws": 128, "chunk": 1024}


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    from gaia_asteroseismology.tasks.runner import execute
    root = tmp_path_factory.mktemp("npe")
    execute("rehearsal-survey", run="r", stage="survey", index=0, count=1, output_root=root / "run",
            options={"n_stars": 4, "n_positions": 50, "seed": 5})
    with np.load(root / "run" / "survey" / "truth.npz") as f:
        truth = {int(s): y for s, y in zip(f["source_id"], f["logy"], strict=True)}
    return root / "run" / "survey" / "lightcurves.h5", truth


class Head:
    """A stand-in head: draws near each star's true ν_max, broad in the rest (the weights do the work)."""

    space = SimpleNamespace(names=("amplitude", *HEAD_NAMES))

    def __init__(self, truth):
        self.truth, self.calls = truth, []

    def sample(self, batch, key, n, steps=32, method="heun"):
        rng = np.random.default_rng(0)
        b = len(batch["source_id"])
        self.calls.append(b)
        nu = 10 ** (np.array([self.truth[int(s)][0] for s in batch["source_id"]])[:, None]
                    + 0.05 * rng.standard_normal((b, n)))
        u = lambda lo, hi: rng.uniform(lo, hi, (b, n))                                  # noqa: E731
        return {"frequency": nu, "linewidth": nu / 10 ** u(0.5, 2), "shape": u(0, 1),
                "dnu_factor": 10 ** (0.02 * rng.standard_normal((b, n))), "lsp_sigma": 10 ** u(-4, -2.5),
                "lsp_frequency": 10 ** u(-3.2, -2.6), "lsp_quality": 10 ** u(0.2, 1.2)}


def _run(survey, tmp_path, monkeypatch, force=False, stage="stars", index=0, count=1, lightcurves=None, **options):
    from gaia_asteroseismology.tasks import star_stage as task
    from gaia_asteroseismology.tasks.runner import execute
    path, truth = survey
    head = Head(truth)
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: head)
    marker = execute("star-stage", run="r", stage=stage, index=index, count=count, output_root=tmp_path / "run",
                     options={"lightcurves": str(lightcurves or path), **IS, **options}, force=force)
    return marker["result"], head, tmp_path / "run" / stage / f"shard_{index:04d}.h5"


def test_npe_is_stores_each_star_s_draws(survey, tmp_path, monkeypatch):
    from gaia_asteroseismology.star_inference import star_stage as ss
    row, head, shard = _run(survey, tmp_path, monkeypatch, blend_prior="physical")
    assert row["new"] == 4 and head.calls == [3, 1]                                # batches of 3 stars
    stage = ss.read(shard)
    st = stage["stars"]
    status = np.char.decode(st["status"].astype("S8"))
    assert set(status) <= {"ok", "flagged"} and stage["attrs"]["method"] == "npe-is"
    assert (stage["attrs"]["common_windows"], stage["attrs"]["instrument_windows"]) == ("not-dr4", "none")   # R5
    assert np.all(st["draws_count"] == 128) and np.all(st["cells_count"] == 0)
    assert stage["draws"]["z"].shape == (4 * 128, 7) and stage["draws"]["z"].dtype == np.float32
    for i in range(4):
        d = ss.star_draws(stage, i)
        lw = ss.draw_log_weights(d)
        log_z = np.log(np.mean(np.exp(lw - lw.max()))) + lw.max()                 # the stored draws give log Z again
        assert abs(log_z - st["log_z"][i]) < 1e-3 * max(1.0, abs(log_z))
        assert np.all(np.isfinite(d["log_q"])) and not np.isnan(st["k_hat"][i]) and st["is_ess"][i] >= 1
        assert st["numax_16"][i] <= st["numax_50"][i] <= st["numax_84"][i]
        assert np.all(ss.star_cells(stage, i)["log_mass"].size == 0)
    assert (status == "flagged").sum() == np.sum(~(st["k_hat"] <= 0.7))
    assert set(np.char.decode(st["lightcurve_file"])) == {"lightcurves.h5"}                # where each was read
    np.testing.assert_array_equal(np.sort(st["lightcurve_row"]), np.arange(4))
    assert np.all(st["rung"] == 0)
    w = np.stack([st[f"blend_w{m}"] for m in range(ss.N_BLEND)], axis=1)                 # each star's blend mixture (F6)
    np.testing.assert_allclose(np.nansum(w, axis=1), 1.0, atol=1e-12)
    for i in range(4):                                                                  # the nodes' offsets mix to 0
        d = ss.star_draws(stage, i)
        ok = np.isfinite(d["log_l"])
        np.testing.assert_allclose(ss.blend_reweighted(d["log_l"][ok], d[ss.BLEND_DELTA][ok], w[i]),
                                   d["log_l"][ok], atol=2e-3)
    again, head2, _ = _run(survey, tmp_path, monkeypatch, force=True, blend_prior="physical")   # a resubmitted shard
    assert again["new"] == 0 and again["skipped_done"] == 4 and head2.calls == []
    merged = tmp_path / "stars.h5"
    assert ss.merge([shard], merged) == 4
    m = ss.read(merged)
    np.testing.assert_array_equal(ss.star_draws(m, 3)["log_l"], ss.star_draws(stage, 3)["log_l"])


def test_the_head_reads_the_rows_the_likelihood_sees(survey):
    from gaia_asteroseismology.amortized.stream import tokens
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    from gaia_asteroseismology.tasks.star_stage import stage_tokens
    lcf = read_lightcurves(survey[0])
    lc, src = lcf.lightcurves[0], lcf.sources[0]
    inst = InstrumentModel(jitter=0.01, drift=lambda t, band: np.full(len(t), 0.003))
    plain = tokens(lc.in_bands(("G",)), src, np.zeros(1))
    got = stage_tokens(lc, src, inst)
    assert np.all(got.values[:, 2] > 0.5) and got.context[-1] == got.n_rows == plain.n_rows    # G rows only
    np.testing.assert_allclose(got.values[:, 0], plain.values[:, 0] - 0.003, atol=1e-6)        # drift removed
    np.testing.assert_allclose(got.values[:, 1], np.hypot(plain.values[:, 1], 0.01), rtol=1e-6)  # jitter folded in
    th = stage_tokens(lc, src, inst, {int(src.source_id): (3.0, 3.6)})
    assert th.context[2] == pytest.approx(1e3) and th.context[3] == pytest.approx(10**3.6)    # the thermometer's
    with pytest.raises(ValueError, match="thermometer row"):
        stage_tokens(lc, src, inst, {})


def test_npe_is_refuses_what_it_cannot_run(survey, tmp_path, monkeypatch):
    from gaia_asteroseismology.tasks.runner import execute
    path, _ = survey
    with pytest.raises(ValueError, match="--head"):
        execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "a",
                options={"lightcurves": str(path), "method": "npe-is", "prior": "t1-v1"})
    real = tmp_path / "real.h5"
    real.write_bytes(path.read_bytes())
    with h5py.File(real, "a") as f:
        f.attrs["gaia_release"] = "DR4"
    with pytest.raises(ValueError, match="AF window"):                 # A10: DR4 epochs without af_window
        _run((real, survey[1]), tmp_path, monkeypatch, allow_neutral_instrument=True)
    with pytest.raises(ValueError, match="--thermometer"):
        _run((real, survey[1]), tmp_path, monkeypatch, allow_neutral_instrument=True, allow_no_window=True)


def test_a_shard_begun_before_the_draws_takes_new_stars(tmp_path):
    """A shard written before the draws' columns existed: appending fills them for its old stars, and merge too."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    old = tmp_path / "old.h5"
    cells = {"x_lo": np.zeros(2), "x_hi": np.ones(2), "u_lo": np.zeros(2), "u_hi": np.ones(2),
             "log_mass": np.zeros(2), "u_profile": np.full((2, ss.N_U_PROFILE), np.nan)}
    ss.append(old, ss.StarResult(1, "ok", {"log_z": 1.0}, cells))
    with h5py.File(old, "a") as f:                                                 # as an older shard was
        for k in ("draws_start", "draws_count", "k_hat", "is_ess", "head_seconds"):
            del f["stars"][k]
        del f["draws"]
    draws = {"z": np.zeros((3, 7)), "log_l": np.zeros(3), "log_q": np.zeros(3), "log_pi": np.zeros(3)}
    ss.append(old, ss.StarResult(2, "ok", {"log_z": 2.0, "k_hat": 0.1}, draws=draws))
    st = ss.read(old)["stars"]
    assert {len(v) for v in st.values()} == {2}
    np.testing.assert_array_equal(st["draws_count"], [0, 3])
    assert np.isnan(st["k_hat"][0]) and st["k_hat"][1] == pytest.approx(0.1)
    with h5py.File(old, "a") as f:                                                 # an interrupted append's row
        f["stars"]["log_z"].resize(3, axis=0)
    ss.append(old, ss.StarResult(3, "ok", {"log_z": 3.0}, draws=draws))
    st = ss.read(old)["stars"]
    np.testing.assert_array_equal(st["log_z"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(st["draws_start"], [0, 0, 3])


def test_rung_one_retries_what_the_first_pass_flagged(survey, tmp_path, monkeypatch):
    """Every star flagged by the first pass (k̂ above −1), retried with more draws across two tasks, each read from its
    recorded row of a directory of light-curve files, and laid over the first pass's merged file."""
    import shutil

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks.runner import execute
    run = tmp_path / "run"
    _run(survey, tmp_path, monkeypatch, k_hat_max=-1.0)
    execute("star-merge", run="r", stage="merge", index=0, count=1, output_root=run,
            options={"from_stage": "stars", "from_count": 1})
    first = ss.read(run / "merge" / "stars.h5")
    assert set(np.char.decode(first["stars"]["status"].astype("S8"))) == {"flagged"}
    directory = tmp_path / "clean"
    directory.mkdir()
    shutil.copy(survey[0], directory / "lightcurves.h5")
    rung = {"fallback_from": str(run / "merge" / "stars.h5"), "is_draws": 256, "k_hat_max": 10.0}
    for i in range(2):
        row, head, _ = _run(survey, tmp_path, monkeypatch, stage="rung1", index=i, count=2, lightcurves=directory,
                            **rung)
        assert row["stars"] == 2 and row["new"] == 2 and head.calls == [2]             # its half of the list
    merged = execute("star-merge", run="r", stage="merge1", index=0, count=1, output_root=run,
                     options={"from_stage": "rung1", "from_count": 2, "over_stage": "merge"})["result"]
    assert merged["stars"] == 4 and merged["rungs"] == {"1": 4}
    st = ss.read(run / "merge1" / "stars.h5")
    assert np.all(st["stars"]["draws_count"] == 256) and np.all(st["stars"]["rung"] == 1)
    order = np.argsort(first["stars"]["source_id"])
    again = np.argsort(st["stars"]["source_id"])
    np.testing.assert_array_equal(st["stars"]["lightcurve_row"][again], first["stars"]["lightcurve_row"][order])
    a, b = ss.star_draws(first, int(order[0])), ss.star_draws(st, int(again[0]))
    assert not np.allclose(a["z"][:128], b["z"][:128])                                  # fresh draws, not the base's
    other = tmp_path / "other.h5"
    shutil.copy(survey[0], other)
    with pytest.raises(ValueError, match="not other.h5"):                               # not the file it was read from
        _run(survey, tmp_path, monkeypatch, stage="rung1b", lightcurves=other, **rung)


def test_the_work_list_and_the_overlay(tmp_path):
    """Which stars the next rung retries (flagged, failed, or k̂ above a re-applied threshold), and the rung's rows laid
    over the base: a star the rung failed keeps the base's row."""
    from gaia_asteroseismology.star_inference import star_stage as ss

    def draws(k):
        return {"z": np.zeros((k, 7)), "log_l": np.zeros(k), "log_q": np.zeros(k), "log_pi": np.zeros(k)}
    cells = {"x_lo": np.zeros(1), "x_hi": np.ones(1), "u_lo": np.zeros(1), "u_hi": np.ones(1), "log_mass": np.zeros(1),
             "u_profile": np.full((1, ss.N_U_PROFILE), np.nan)}
    base = tmp_path / "base.h5"
    for sid, status, k_hat, kind in ((6, "ok", 0.5, "draws"), (1, "ok", 0.2, "draws"), (2, "flagged", 0.9, "draws"),
                                     (3, "failed", np.nan, None), (4, "ok", np.nan, "cells"), (5, "short", np.nan, None)):
        ss.append(base, ss.StarResult(sid, status, {"log_z": 0.0, "k_hat": k_hat}, cells if kind == "cells" else {},
                                      draws=draws(3) if kind == "draws" else {}),
                  {"lightcurve_file": "a.h5", "lightcurve_row": sid - 1})
    work = ss.fallback_work(ss.read(base))
    np.testing.assert_array_equal(work["source_id"], [2, 3])
    np.testing.assert_array_equal(work["lightcurve_row"], [1, 2])
    assert list(work["lightcurve_file"]) == ["a.h5", "a.h5"] and np.all(work["rung"] == 0)
    np.testing.assert_array_equal(ss.fallback_work(ss.read(base), k_hat_max=0.4)["source_id"], [2, 3, 6])
    rung = tmp_path / "rung.h5"
    ss.append(rung, ss.StarResult(2, "ok", {"log_z": 1.0, "k_hat": 0.3}, draws=draws(5)), {"rung": 1})
    ss.append(rung, ss.StarResult(3, "failed", {}), {"rung": 1})
    out = tmp_path / "over.h5"
    assert ss.overlay([rung], base, out) == 6
    st = ss.read(out)["stars"]
    by = {int(s): i for i, s in enumerate(st["source_id"])}
    status = np.char.decode(st["status"].astype("S8"))
    assert status[by[2]] == "ok" and st["rung"][by[2]] == 1 and st["draws_count"][by[2]] == 5
    assert status[by[3]] == "failed" and st["rung"][by[3]] == 0                       # the base's row kept
    assert status[by[1]] == "ok" and st["draws_count"][by[1]] == 3 and status[by[4]] == "ok"
    np.testing.assert_array_equal(ss.star_draws(ss.read(out), by[2])["log_l"], np.zeros(5))
    import h5py
    with h5py.File(base, "a") as f:                                                   # a shard begun before the columns
        del f["stars"]["lightcurve_row"], f["stars"]["lightcurve_file"]
    with pytest.raises(ValueError, match="no recorded light curve"):
        ss.fallback_work(ss.read(base))


class ConditionedHead(Head):
    """A population-conditioned stand-in (study 95's ``--population``): it records the populations its batches carry
    (the context's last four columns: m_x, m_d, s_x, s_d)."""

    encoder = SimpleNamespace(config=SimpleNamespace(population=True))

    def __init__(self, truth):
        super().__init__(truth)
        self.populations = []

    def sample(self, batch, key, n, steps=32, method="heun"):
        self.populations.append(np.asarray(batch["context"])[:, -4:])
        return super().sample(batch, key, n, steps, method)


def _centres(path, truth, widths=(0.05, 0.03)):
    """A centres file at each star's true (x, log Δν), with the given widths."""
    sid = np.array(sorted(truth), np.int64)
    y = np.array([truth[int(s)] for s in sid])
    np.savez(path, source_id=sid, m_x=y[:, 0], m_d=y[:, 1], s_x=np.full(sid.size, widths[0]),
             s_d=np.full(sid.size, widths[1]))
    return path


def test_a_conditioned_head_gets_each_star_s_population(survey, tmp_path, monkeypatch):
    """With --population, each star's centre and widths go into the conditioned head's context, the widths clipped to
    its training range (0.3 dex in x down to 0.2), and into the star's row; the draws are stored as any NPE-IS's."""
    from gaia_asteroseismology.amortized import importance_terms as it
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks import star_stage as task
    from gaia_asteroseismology.tasks.runner import execute
    path, truth = survey
    head = ConditionedHead(truth)
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: head)
    pops = _centres(tmp_path / "centres.npz", truth, widths=(0.3, 0.03))
    marker = execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "run",
                     options={"lightcurves": str(path), **IS, "population": str(pops)})
    assert marker["result"]["new"] == 4
    got = np.concatenate(head.populations)
    assert got.shape == (4, 4) and np.allclose(got[:, 2], 0.2) and np.allclose(got[:, 3], 0.03)
    stage = ss.read(tmp_path / "run" / "stars" / "shard_0000.h5")
    st = stage["stars"]
    for i, s in enumerate(st["source_id"]):
        assert st["pop_m_x"][i] == pytest.approx(truth[int(s)][0]) and st["pop_s_x"][i] == pytest.approx(0.2)
        # the flag's k̂ and ESS are those of w N(θ; m, s), the target the head was given; w alone's are kept apart
        d = ss.star_draws(stage, i)
        log_w = d["log_l"] + d["log_pi"] - d["log_q"]
        dens = it.population_density(*(st[c][i] for c in ss.POPULATION_ROW))
        k_pop, ess_pop = it.weight_diagnostics(log_w + dens(d["z"][:, 0], d["z"][:, 1]))
        assert st["k_hat"][i] == pytest.approx(k_pop, rel=1e-3, nan_ok=True) and st["is_ess"][i] == pytest.approx(ess_pop, rel=1e-3)
        assert (st["k_hat_star"][i], st["is_ess_star"][i]) == pytest.approx(it.weight_diagnostics(log_w), rel=1e-3, nan_ok=True)
    assert np.all(st["draws_count"] == 128)


def test_the_conditioned_route_refuses_a_mismatch(survey, tmp_path, monkeypatch):
    """A conditioned head without --population, --population with an unconditioned head: refused; a star missing from
    the centres fails alone."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.tasks import star_stage as task
    from gaia_asteroseismology.tasks.runner import execute
    path, truth = survey
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: ConditionedHead(truth))
    with pytest.raises(ValueError, match="--population"):
        execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "a",
                options={"lightcurves": str(path), **IS})
    pops = _centres(tmp_path / "centres.npz", truth)
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: Head(truth))
    with pytest.raises(ValueError, match="not population-conditioned"):
        execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "b",
                options={"lightcurves": str(path), **IS, "population": str(pops)})
    one_short = dict(list(truth.items())[1:])
    monkeypatch.setattr(task, "load_head", lambda p, prior=None: ConditionedHead(truth))
    execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "c",
            options={"lightcurves": str(path), **IS, "population": str(_centres(tmp_path / "c3.npz", one_short))})
    st = ss.read(tmp_path / "c" / "stars" / "shard_0000.h5")["stars"]
    status = dict(zip(st["source_id"].tolist(), np.char.decode(st["status"].astype("S8")).tolist(), strict=True))
    missing = set(truth) - set(one_short)
    assert {status[s] for s in missing} == {"failed"} and sum(v != "failed" for v in status.values()) == 3


def test_the_law_s_centres_sit_near_the_true_seismic_values(survey, tmp_path):
    """population-centres with the survey's own true law: each star's centre within a few of its widths of its true
    (log ν_c, log Δν), the widths those of the law's scatter and the measurements' (positive, under 0.3 dex)."""
    import json

    from gaia_asteroseismology.population_inference import exponent_fit as ef
    from gaia_asteroseismology.tasks.runner import execute
    path, truth = survey
    run = path.parent.parent
    theta = json.loads((run / "survey" / "survey.json").read_text())["truth"]
    np.savez(tmp_path / "fit.npz", names=np.array(ef.NAMES), theta=np.array([theta[k] for k in ef.NAMES]))
    stage = tmp_path / "stars.h5"
    from gaia_asteroseismology.star_inference import star_stage as ss
    for s in truth:
        ss.append(stage, ss.StarResult(int(s), "ok", {"log_z": 0.0}))
    execute("population-centres", run="r", stage="centres", index=0, count=1, output_root=tmp_path / "run",
            options={"stars": str(stage), "fit": str(tmp_path / "fit.npz"),
                     "truth": str(run / "survey" / "truth.npz")})
    with np.load(tmp_path / "run" / "centres" / "centres.npz") as f:
        c = {k: f[k] for k in f.files}
    assert sorted(c["source_id"].tolist()) == sorted(truth)
    for i, s in enumerate(c["source_id"]):
        y = truth[int(s)]
        assert 0 < c["s_x"][i] < 0.3 and 0 < c["s_d"][i] < 0.3
        assert abs(c["m_x"][i] - y[0]) < 4 * c["s_x"][i] and abs(c["m_d"][i] - y[1]) < 4 * c["s_d"][i]


def test_a_head_trained_under_another_prior_is_refused(monkeypatch):
    """``load_head(path, prior)``: the head's training prior from its header's settings (none recorded: ``t1-v1``, the
    training's default) must be the stage's ``--prior`` (audit, 2026-12-04)."""
    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.tasks import star_stage as task
    model = SimpleNamespace(space=SimpleNamespace(names=tuple(HEAD_NAMES)))
    for params, trained in (({"prior": "t1-dr4"}, "t1-dr4"), ({"seed": 0}, "t1-v1")):
        monkeypatch.setattr(ck, "load_portable", lambda p, params=params: (model, {"script_params": params}))
        assert task.load_head("h.eqx", prior=trained) is model and task.load_head("h.eqx") is model
        other = "t1-v1" if trained == "t1-dr4" else "t1-dr4"
        with pytest.raises(ValueError, match="trained under prior"):
            task.load_head("h.eqx", prior=other)
    monkeypatch.setattr(ck, "load_portable", lambda p: (model, {"script_params": None}))
    with pytest.raises(ValueError, match="no training settings"):
        task.load_head("h.eqx", prior="t1-dr4")
