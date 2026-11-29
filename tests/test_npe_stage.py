"""NPE-IS as a method of the per-star stage (audit F5, PLAN T1.19 (d)): the head's tokens from the rows the likelihood
sees, the draws stored with their log L, log q and log π, a resubmitted shard, and shards begun before the draws."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gaia_asteroseismology.tasks.production_arms import HEAD_NAMES

IS = {"method": "npe-is", "head": "/fake/model.eqx", "batch": 3, "head_draws": 64, "is_draws": 128, "chunk": 1024}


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


def _run(survey, tmp_path, monkeypatch, force=False, **options):
    from gaia_asteroseismology.tasks import star_stage as task
    from gaia_asteroseismology.tasks.runner import execute
    path, truth = survey
    head = Head(truth)
    monkeypatch.setattr(task, "load_head", lambda p: head)
    marker = execute("star-stage", run="r", stage="stars", index=0, count=1, output_root=tmp_path / "run",
                     options={"lightcurves": str(path), **IS, **options}, force=force)
    return marker["result"], head, tmp_path / "run" / "stars" / "shard_0000.h5"


def test_npe_is_stores_each_star_s_draws(survey, tmp_path, monkeypatch):
    from gaia_asteroseismology.star_inference import star_stage as ss
    row, head, shard = _run(survey, tmp_path, monkeypatch)
    assert row["new"] == 4 and head.calls == [3, 1]                                # batches of 3 stars
    stage = ss.read(shard)
    st = stage["stars"]
    status = np.char.decode(st["status"].astype("S8"))
    assert set(status) <= {"ok", "flagged"} and stage["attrs"]["method"] == "npe-is"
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
    again, head2, _ = _run(survey, tmp_path, monkeypatch, force=True)                           # a resubmitted shard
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
                options={"lightcurves": str(path), "method": "npe-is"})
    real = tmp_path / "real.h5"
    real.write_bytes(path.read_bytes())
    with h5py.File(real, "a") as f:
        f.attrs["gaia_release"] = "DR4"
    with pytest.raises(ValueError, match="--thermometer"):
        _run((real, survey[1]), tmp_path, monkeypatch, allow_neutral_instrument=True)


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
