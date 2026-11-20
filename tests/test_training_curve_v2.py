"""Study 39 v2 (the probe during training, the 200 stars, the averaging width): the star selection, the bundle, and
the graph end to end on the laptop with tiny sizes."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.head_probe import loguniform_pick, outcomes

STUDY = Path(__file__).resolve().parents[1] / "studies" / "39_training_curve_v2.py"


def test_loguniform_pick_spreads_over_log_snr_without_repeats():
    snr = np.geomspace(3, 60, 400)
    pick = loguniform_pick(snr, np.arange(400), 20)
    assert len(set(pick)) == 20
    np.testing.assert_allclose(np.diff(np.log(snr[np.sort(pick)])), np.log(20) / 19, rtol=0.1)


def test_outcomes_sort_stars_into_good_costly_and_uncovered():
    eff = np.array([0.3, 0.02, 0.4, 0.3, np.nan])
    khat = np.array([0.2, 0.5, 0.9, 0.3, 0.1])
    cov = np.array([0.8, 0.5, 0.6, 0.0, 0.9])         # star 3 misses the main mode; star 4 has no efficiency
    o = outcomes(eff, khat, cov)
    assert (o["good"], o["costly"], o["uncovered"]) == (0.25, 0.5, 0.25)
    assert outcomes(eff, khat, np.full(5, np.nan))["uncovered"] == 0          # coverage unknown: not counted


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert set(b) == {"chains", "train", "reference", "ema", "ema-v1", "summary"}
    assert b["chains"]["slurm"]["array"] == "0-49" and "gres" not in b["chains"]["slurm"]
    assert b["train"]["script_args"]["steps"] == 2_000_000 and b["train"]["script_args"]["probe_run"] == "training-curve-v2"
    assert b["train"]["dependencies"] == ["chains"] and b["ema-v1"]["dependencies"] == ["chains"]
    assert b["ema"]["slurm"]["array"] == "0-7" and b["reference"]["slurm"]["array"] == "0-3"
    assert b["ema-v1"]["script_args"]["source_run"] == "training-curve-v1"


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    for sub in ("notes/tables", "figures", "data"):
        (tmp_path / "root" / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDY)
    run = study.run(local=True)
    out = tmp_path / "runs" / "training-curve-v2"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    probes, history, num = study.figures(out / "summary", write_numbers=False)
    assert all(h["probe"] is not None for h in history) and len(history[-1]["probe"]["efficiency"]) == 2
    last = history[-1]["probe"]
    assert not np.isnan(last["khat"]).any() and np.isfinite(last["coverage"]).all()   # k̂ = ∞: weights on ≤ 4 draws
    assert abs(last["share_good"] + last["share_costly"] + last["share_uncovered"] - 1) < 1e-9
    cov = probes["reference"][0]["0/coverage"]
    assert np.isfinite(cov[:2]).all() and np.isnan(cov[2:]).all()          # coverage only where a chain exists
    assert len(probes["reference"]) == 2 and probes["reference"][0]["0/efficiency"].shape == (4,)
    assert {round(float(r["sigma_rel"]), 2) for r in probes["ema"]} == {0.05, 0.1}
    assert "tclProbeEffLast" in num and "tclEmaBest" in num and len(probes["chains"]) == 2
    for f in ("ai01_probe_training", "ai02_ema_sweep", "ai03_reference_solver", "ai04_efficiency_density",
              "ai05_posterior_stars"):
        assert (tmp_path / "root" / "figures" / f"{f}.pdf").exists()
