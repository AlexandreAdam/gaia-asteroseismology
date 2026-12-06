"""Study 70 (the gold sample): the run validates offline; its references come first and the arms after them; the
selection is bright-weighted, and its first 12 stars of each stratum are studies 55 and 59's; and (slow) one star
through every arm with a tiny head."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run
from gaia_asteroseismology.tasks.grid_refinement import (
    OGLE_LOG_RATIO,
    lsp_order,
    lsp_role,
    stratum_slot,
    van_der_corput,
)

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_validates_and_orders_its_jobs():
    study = load("70_gold_sample.py")
    validate_run(study.run())
    validate_run(study.run(local=True, head="/tmp/model.eqx"))
    run = study.run()
    ref, arms = run.stage("reference"), run.stage("arms")
    assert ref.count == arms.count == 130 and arms.depends_on == ("reference",)
    assert run.stage("gold").depends_on == ("reference",) and run.stage("summary").depends_on == ("arms",)
    assert ref.config["stratum_counts"] == arms.config["stratum_counts"] == study.CELL_COUNTS     # v2: epoch cells
    assert ref.config["epoch_strata"] == arms.config["epoch_strata"] == "0,55,95,1e9"
    assert ref.config["reuse_counts"] == "20,20,24,32,32" and ref.resources["time"] == "08:00:00"   # v1's selection
    assert arms.config["arms"] == "grid,cap5k,settled" and arms.config["no_reference"] is True
    assert ref.resources["cpus_per_task"] == arms.resources["cpus_per_task"] == 1


def test_the_gold_selection_contains_the_old_sixty():
    counts = (20, 20, 24, 32, 32)
    starts = [0, 20, 40, 64, 96]
    for k in range(5):
        for j in range(12):
            assert stratum_slot(starts[k] + j, counts) == stratum_slot(12 * k + j, 12) == (k, j)


@pytest.mark.slow
def test_tiny_head_then_one_star_through_every_arm(tmp_path):
    """A tiny template head trained, then one star of the gold selection through the arms job: the grid, the kernel
    arms, the network's flow unguided and Tweedie-guided (S1) and the corrector T, into the summary."""
    head = load("58_template_head.py").run(local=True)
    for stage in head.stages:
        for i in range(stage.count):
            run_index(head, stage.name, i, tmp_path / "head", force=True)
    run = load("70_gold_sample.py").run(local=True, head=str(tmp_path / "head" / "train" / "model_00.eqx"))
    for name in ("arms", "summary"):
        run_index(run, name, 0, tmp_path / "gold", force=True)
    row = json.loads((tmp_path / "gold" / "summary" / "summary.json").read_text())[0]
    z = np.load(tmp_path / "gold" / "summary" / "grids.npz")
    for arm in ("grid", "tmpd64", "flow64", "is256", "pop256", "temper256"):
        assert np.isfinite(z[f"0/{arm}/terms"]).all(), arm
    assert row["temper256"]["stages"] >= 1 and 0 < row["temper256"]["acceptance"] <= 1


def fake_gold(tmp_path, rng, inject_ref=0.5):
    """A gold sample, this run's arms and studies 55 and 59's summaries, shaped like the real files: the gold terms a
    smooth function of the offsets; each arm the gold plus a known error."""
    from gaia_asteroseismology.tasks.grid_refinement import population_densities  # noqa: F401  (the offsets' layout)
    counts = (20, 20, 24, 32, 32)
    offsets = [[ox, od] for ox in (-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3) for od in (-0.04, 0, 0.04)]
    o = np.array(offsets)
    n = sum(counts)
    strata = np.repeat(np.arange(5), counts)
    position = np.concatenate([np.arange(c) for c in counts])
    gold = [10.0 - 40 * o[:, 0] ** 2 - 400 * o[:, 1] ** 2 + rng.normal() for _ in range(n)]
    gdir, adir, rdir, odir = (tmp_path / d for d in ("gold", "arms", "ref", "old"))
    for d in (gdir, adir, rdir, odir):
        d.mkdir()
    rows, arrays = [], {}
    for i in range(n):
        runs = np.stack([gold[i] + 0.01 * rng.normal(size=27) for _ in range(2)])
        arrays[f"{i}/terms"], arrays[f"{i}/terms_runs"] = gold[i], runs
        for k in range(2):
            arrays[f"{i}/run{k}/terms_sd"] = np.full(27, 0.01)
        rows.append({"index": i, "stratum": int(strata[i]), "position": int(position[i]), "offsets": offsets,
                     "spread_max": 0.02, "seconds": 600.0,
                     "runs": [{"converged": True, "ess": 900.0, "evaluations": 1e6}] * 2})
    np.savez(gdir / "gold.npz", **arrays)
    (gdir / "gold.json").write_text(json.dumps(rows))
    rows, arrays = [], {}
    for i in range(n):
        row = {"star": i, "stratum": int(strata[i]), "offsets": offsets}
        for arm in ("grid", "cap5k", "settled"):
            arrays[f"{i}/{arm}/terms"] = gold[i] + 2.0 * o[:, 0]           # a shared gradient: the grid's bias
            row[arm] = {"seconds": 500.0, "cells": 1000}
        for arm, err in (("tmpd16384", 0.05), ("temper1024", 0.05), ("is256", 0.3)):
            bad = arm == "tmpd16384" and strata[i] == 4                    # S1 fails on the bright stars
            se = np.full(27, err)
            arrays[f"{i}/{arm}/terms"] = gold[i] + err * rng.normal(size=27) + (3.0 * o[:, 0] if bad else 0)
            arrays[f"{i}/{arm}/se"] = se
            row[arm] = {"seconds": 30.0, "k_hat": 1.2 if bad else 0.2, "evaluations": 16384, "ess": 1000.0,
                        "head_seconds": 0.0}
        rows.append(row)
    np.savez(adir / "grids.npz", **arrays)
    (adir / "summary.json").write_text(json.dumps(rows))
    starts = [0, 20, 40, 64, 96]
    rref, aref, rarm, aarm = [], {}, [], {}
    for s in range(60):
        k, j = divmod(s, 12)
        g = gold[starts[k] + j]
        aref[f"{s}/reference/terms"] = g + inject_ref * o[:, 0]             # the old reference's own error
        for arm in ("grid", "cap5k", "settled"):
            aref[f"{s}/{arm}/terms"] = g + 2.0 * o[:, 0]
        rref.append({"star": s, "stratum": k, "offsets": offsets, **{a: {"seconds": 500.0} for a in
                                                                      ("grid", "cap5k", "settled")}})
        aarm[f"{s}/is256/terms"], aarm[f"{s}/is256/se"] = g + 0.3 * rng.normal(size=27), np.full(27, 0.3)
        rarm.append({"star": s, "stratum": k, "offsets": offsets,
                     "is256": {"seconds": 5.0, "k_hat": 0.3, "evaluations": 256, "ess": 100.0, "head_seconds": 1.0}})
    np.savez(rdir / "grids.npz", **aref)
    (rdir / "summary.json").write_text(json.dumps(rref))
    np.savez(odir / "grids.npz", **aarm)
    (odir / "summary.json").write_text(json.dumps(rarm))
    props = [{"ell": 3.2 + 0.5 * rng.uniform(), "tau": np.log10(4000) + 0.05 * rng.normal()} for _ in range(n)]
    return gdir, adir, odir, rdir, props


def test_the_analysis_on_fake_files(tmp_path):
    """The analysis end to end on fake files: the arms' known errors come back (the grid's shared gradient as a bias,
    the sampled arms' noise as a random part, S1's bright-star failure caught by its k̂ and corrected by the route),
    the old reference's injected error is seen, and the figures and numbers are written."""
    from gaia_asteroseismology.validation.population_budget import LAMBDA
    study = load("70_gold_sample.py")
    rng = np.random.default_rng(0)
    gdir, adir, odir, rdir, props = fake_gold(tmp_path, rng)
    v1_map = lambda s: [0, 20, 40, 64, 96][s // 12] + s % 12                      # noqa: E731 (v1's layout)
    res = study.analysis(adir, gdir, odir, rdir, np.eye(len(LAMBDA)), props=props, shares=np.full(5, 0.2),
                         old_map=v1_map)
    arms = res["arms"]
    assert set(arms) >= {"grid", "cap5k", "settled", "tmpd16384", "temper1024", "is256", "route"}
    assert arms["grid"]["worst_measured"] > 5 * arms["temper1024"]["worst_measured"]
    assert arms["is256"]["worst_random"] > arms["temper1024"]["worst_random"]
    assert res["flags"]["all"]["failures"] == res["flags"]["all"]["caught"] == 32 == res["flags"]["all"]["flags"]
    assert arms["route"]["worst_measured"] < arms["tmpd16384"]["worst_measured"]
    assert arms["route"]["k_hat_bad"] == 32
    assert res["old_reference"]["worst_measured"] > 0 and len(res["old_reference"]["per_star"]) == 60
    assert res["rescored"]["grid"]["gold"]["worst_measured"] > res["rescored"]["grid"]["grid_reference"]["worst_measured"]
    study.figures(res, tmp_path)
    for f in ("bd01_gold_vs_grid", "bd02_gold_pareto", "bd03_rescored"):
        assert (tmp_path / f"{f}.pdf").exists()
    nums = study.numbers_of(res)
    assert nums["gldStars"] == "128" and "gldRouteRandom" in nums and nums["gldFlagsAll"] == "32/32"


def _fake_nested(calls, fail_on=None):
    """A stand-in for ``nested_runs``: counts the runs it computes, returns 27 terms a run, and raises when the run
    numbered ``fail_on`` would be computed (a time limit: the runs stepped together are all lost)."""
    from gaia_asteroseismology.amortized.nested_reference import NestedTerms

    def fake(ev, box, densities, centres, widths, keys, rngs, **kw):
        if fail_on is not None and len(calls) + len(keys) >= fail_on:
            raise TimeoutError("the time limit")
        out = []
        for _ in keys:
            calls.append(1)
            m = len(densities)
            out.append(NestedTerms(terms=np.full(m, float(len(calls))), terms_sd=np.zeros(m), log_z_env=1.0,
                                   log_z_env_sd=0.01, log_c=0.0, z=np.zeros((3, 4)), log_l=np.zeros(3),
                                   log_w=np.zeros(3), n_evaluations=10, iterations=2, converged=True, ess=3.0,
                                   seconds=0.1))
        return out
    return fake


GOLD_TINY = {"prior": "t1-v1", "stratum_counts": "1,1,1,1,1", "n_draw": 600, "refits": 0, "offsets_x": "0,0.1", "offsets_d": "0",
             "chunk": 1024}


def test_a_stopped_reference_task_keeps_its_finished_runs(tmp_path, monkeypatch):
    """The runs a task lacks are computed together; a time limit loses them all, and the task run again computes only
    the runs no earlier attempt finished (here run 0, finished by a one-run attempt); the star's file holds both."""
    from gaia_asteroseismology.amortized import nested_reference
    from gaia_asteroseismology.tasks.gold_reference import gold_reference
    from gaia_asteroseismology.tasks.registry import TaskContext
    calls = []
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls, fail_on=1))
    ctx = TaskContext("gold-v1", "reference", 0, 1, tmp_path / "gold-v1")
    with pytest.raises(TimeoutError):
        gold_reference(ctx, **GOLD_TINY)
    assert not (ctx.output_dir / "star_000_run0.npz").exists()
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls))
    gold_reference(ctx, **GOLD_TINY, runs=1)
    (ctx.output_dir / "star_000.npz").unlink()
    calls.clear()
    gold_reference(ctx, **GOLD_TINY)
    assert len(calls) == 1                                  # only the run it lacked
    with np.load(ctx.output_dir / "star_000.npz") as z:
        assert z["terms_runs"].shape[0] == 2 and len(json.loads(str(z["meta"]))["runs"]) == 2


def test_a_reference_reuses_an_earlier_runs_finished_star(tmp_path, monkeypatch):
    """gold-v1 copies gold-v0's star when it was made with the same selection and settings, and recomputes it when
    the settings differ."""
    from gaia_asteroseismology.amortized import nested_reference
    from gaia_asteroseismology.tasks.gold_reference import gold_reference
    from gaia_asteroseismology.tasks.registry import TaskContext
    calls = []
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls))
    old = TaskContext("gold-v0", "reference", 0, 1, tmp_path / "gold-v0")
    gold_reference(old, **GOLD_TINY)
    assert len(calls) == 2
    calls.clear()
    new = TaskContext("gold-v1", "reference", 0, 1, tmp_path / "gold-v1")
    row = gold_reference(new, **GOLD_TINY, reuse_run="gold-v0")
    assert row["reused"] and not calls and (new.output_dir / "star_000.npz").exists()
    other = TaskContext("gold-v2", "reference", 0, 1, tmp_path / "gold-v2")
    row = gold_reference(other, **{**GOLD_TINY, "n_live": 500}, reuse_run="gold-v0")
    assert "reused" not in row and len(calls) == 2


def test_the_epoch_selection_fills_its_cells_and_finds_old_stars_by_identity():
    """Study 70 v2's selection: cell k = (epoch stratum, S/N stratum), each star in its cell's epoch and S/N range; and
    a star of the S/N-only selection is found in it by its identity in the shared pool."""
    from gaia_asteroseismology.tasks.gold_reference import _index_in_selection
    from gaia_asteroseismology.tasks.grid_refinement import selection_index, selection_pool
    edges, epochs = [0, 0.1, 0.3, 1, 3, 1e9], [0, 55, 95, 1e9]
    _, _, snr, ok, g = selection_pool(600, 55, prior="t1-v1")
    for i in range(15):
        q, k, j = selection_index(i, edges, 1, 600, 55, epochs, prior="t1-v1")
        e, s = divmod(k, 5)
        assert (k, j) == (i, 0) and ok[q] and epochs[e] <= g[q] < epochs[e + 1] and edges[s] <= snr[q] < edges[s + 1]
    q, _, _ = selection_index(3, edges, 1, 600, 55, epochs, prior="t1-v1")
    old = _index_in_selection(q, "0,0.1,0.3,1,3,1e9", "4,4,4,4,4", "", 600, 55, "t1-v1")
    assert old is None or selection_index(old, edges, (4, 4, 4, 4, 4), 600, 55, prior="t1-v1")[0] == q


def test_v2_reuses_v1_stars_and_runs_by_identity(tmp_path, monkeypatch):
    """gold-v2 (epoch strata) copies a gold-v1 star (S/N strata) found by identity, whatever its index, and a v1 star
    stopped after one run gives v2 that run, so that only the second is computed."""
    from gaia_asteroseismology.amortized import nested_reference
    from gaia_asteroseismology.tasks.gold_reference import _index_in_selection, gold_reference
    from gaia_asteroseismology.tasks.grid_refinement import selection_index
    from gaia_asteroseismology.tasks.registry import TaskContext
    edges, epochs = [0, 0.1, 0.3, 1, 3, 1e9], "0,55,95,1e9"
    edges_s = "0,0.1,0.3,1,3,1e9"
    v1 = {**GOLD_TINY, "stratum_counts": "6,6,6,6,6"}
    v2 = {**GOLD_TINY, "stratum_counts": ",".join(["1"] * 15), "epoch_strata": epochs}
    pairs = []
    for i in range(15):                                         # v2 stars that v1's selection also holds
        q, _, _ = selection_index(i, edges, 1, 600, 55, [0, 55, 95, 1e9], prior="t1-v1")
        o = _index_in_selection(q, "0,0.1,0.3,1,3,1e9", "6,6,6,6,6", "", 600, 55, "t1-v1")
        if o is not None:
            pairs.append((i, o))
    assert len(pairs) >= 2
    (i_full, o_full), (i_part, o_part) = pairs[0], pairs[1]
    calls = []
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls))
    gold_reference(TaskContext("gold-v1", "reference", o_full, 30, tmp_path / "gold-v1"), **v1)
    part = TaskContext("gold-v1", "reference", o_part, 30, tmp_path / "gold-v1")
    gold_reference(part, **v1, runs=1)                           # a star with one of its two runs finished
    (part.output_dir / f"star_{o_part:03d}.npz").unlink()
    calls.clear()
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls))
    reuse = {"reuse_run": "gold-v1", "reuse_strata": "0,0.1,0.3,1,3,1e9", "reuse_counts": "6,6,6,6,6"}
    new = TaskContext("gold-v2", "reference", i_full, 15, tmp_path / "gold-v2")
    row = gold_reference(new, **v2, **reuse)
    assert row["reused"] and not calls and row["star"] == i_full
    with np.load(new.output_dir / f"star_{i_full:03d}.npz") as z:
        meta = json.loads(str(z["meta"]))
        assert meta["index"] == i_full and meta["copied_from"]["index"] == o_full
    gold_reference(TaskContext("gold-v2", "reference", i_part, 15, tmp_path / "gold-v2"), **v2, **reuse)
    assert len(calls) == 1                                       # only the run gold-v1 lacked
    # gold-v3: v2's selection, reusing gold-v2 first, then gold-v1 for a star gold-v2 never reached
    (new.output_dir / f"star_{i_full:03d}.npz").unlink()
    calls.clear()
    chain = {"reuse_run": "gold-v2,gold-v1", "reuse_strata": f"{edges_s}/{edges_s}",
             "reuse_counts": f"{v2['stratum_counts']}/6,6,6,6,6", "reuse_epoch_strata": f"{epochs}/"}
    for i, source in ((i_full, "gold-v1"), (i_part, "gold-v2")):
        ctx = TaskContext("gold-v3", "reference", i, 15, tmp_path / "gold-v3")
        row = gold_reference(ctx, **v2, **chain)
        with np.load(ctx.output_dir / f"star_{i:03d}.npz") as z:
            assert row["reused"] and json.loads(str(z["meta"]))["copied_from"]["run"] == source
    assert not calls
    with pytest.raises(ValueError, match="each its strata"):
        gold_reference(TaskContext("gold-v3", "reference", 0, 15, tmp_path / "gold-v3"), **v2,
                       **{**chain, "reuse_counts": "6,6,6,6,6"})


def test_the_lsp_cells_follow_ogle_with_one_adversarial_star_in_six():
    """lsp_order: physical positions take OGLE's quantiles (1/2, 1/4, 3/4, ...), position 1 of every six a strong LSP,
    no star twice, and a larger count contains a smaller one."""
    assert [van_der_corput(m) for m in range(4)] == [0.5, 0.25, 0.75, 0.125]
    assert [lsp_role(j) for j in range(8)] == ["physical", "adversarial"] + ["physical"] * 5 + ["adversarial"]
    rng = np.random.default_rng(0)
    log_ratio = rng.uniform(-3, 3, 400)                    # the training prior's broad spread
    picks = lsp_order(log_ratio, 12)
    assert len(set(picks)) == 12 and lsp_order(log_ratio, 5) == picks[:5]
    adv = [p for j, p in enumerate(picks) if lsp_role(j) == "adversarial"]
    assert all(log_ratio[p] > np.log10(3) for p in adv)
    median = np.interp(0.5, np.linspace(0, 1, len(OGLE_LOG_RATIO)), OGLE_LOG_RATIO)
    assert abs(log_ratio[picks[0]] - median) < 0.05       # the first star sits at OGLE's median
    with pytest.raises(ValueError, match="above 3"):
        lsp_order(np.full(10, -1.0), 2)


def test_a_reference_task_computes_the_star_its_indices_name(tmp_path, monkeypatch):
    """indices: task k computes star indices[k], under that star's name and seeds (gold-v3 runs only unfinished stars)."""
    from gaia_asteroseismology.amortized import nested_reference
    from gaia_asteroseismology.tasks.gold_reference import gold_reference
    from gaia_asteroseismology.tasks.registry import TaskContext
    calls = []
    monkeypatch.setattr(nested_reference, "nested_runs", _fake_nested(calls))
    ctx = TaskContext("gold-v3", "reference", 1, 2, tmp_path / "gold-v3")
    row = gold_reference(ctx, **{**GOLD_TINY, "stratum_counts": "2,2,2,2,2"}, indices="0,3")
    assert row["star"] == 3 and (ctx.output_dir / "star_003.npz").exists()
    assert not (ctx.output_dir / "star_001.npz").exists()


def test_more_runs_of_a_referenced_star_take_new_seeds(tmp_path, monkeypatch):
    """``first_run`` (study 100: more nested-sampling runs of the gold stars): run r of star i is seeded 1000 i +
    first_run + r, so runs added later are independent of the references' own, and are not mistaken for them."""
    import jax

    from gaia_asteroseismology.amortized import nested_reference
    from gaia_asteroseismology.tasks.gold_reference import gold_reference
    from gaia_asteroseismology.tasks.registry import TaskContext
    seen = []

    def record(ev, box, densities, centres, widths, keys, rngs, **kw):
        seen.append([np.asarray(jax.random.key_data(k)).tolist() if hasattr(jax.random, "key_data") else
                     np.asarray(k).tolist() for k in keys])
        return _fake_nested([])(ev, box, densities, centres, widths, keys, rngs, **kw)
    monkeypatch.setattr(nested_reference, "nested_runs", record)
    gold_reference(TaskContext("g", "reference", 0, 1, tmp_path / "a"), **GOLD_TINY, runs=2)
    gold_reference(TaskContext("g", "more", 0, 1, tmp_path / "b"), **GOLD_TINY, runs=2, first_run=2)
    first, more = seen
    assert not any(k in first for k in more)                       # new seeds
    with np.load(tmp_path / "b" / "more" / "star_000.npz") as z:
        assert json.loads(str(z["meta"]))["runs"] and z["terms_runs"].shape[0] == 2
