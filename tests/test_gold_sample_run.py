"""Study 70 (the gold sample): the run validates offline; its references come first and the arms after them; the
selection is bright-weighted, and its first 12 stars of each stratum are studies 55 and 59's; and (slow) one star
through every arm with a tiny head."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run
from gaia_asteroseismology.tasks.grid_refinement import stratum_slot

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
    assert ref.count == arms.count == 128 and arms.depends_on == ("reference",)
    assert run.stage("gold").depends_on == ("reference",) and run.stage("summary").depends_on == ("arms",)
    assert ref.config["stratum_counts"] == arms.config["stratum_counts"] == "20,20,24,32,32"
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
    res = study.analysis(adir, gdir, odir, rdir, np.eye(len(LAMBDA)), props=props, shares=np.full(5, 0.2))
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
