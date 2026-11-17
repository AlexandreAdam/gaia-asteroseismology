"""Study 26 (the model or the prior): its bundle, and its graph end to end on a local E3 run."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def test_bundle_is_one_cpu_array_and_a_summary():
    b = bundle(load_study(STUDIES / "26_prior_ablation.py").run(), "abc")
    assert set(b) == {"reweight", "summary"} and b["reweight"]["slurm"]["array"] == "0-99"
    assert b["reweight"]["slurm"]["cpus_per_task"] == 1 and "gres" not in b["reweight"]["slurm"]
    assert b["reweight"]["script_args"]["source_run"] == "e3-mixture-10k"


@pytest.mark.slow
def test_local_run_reads_a_local_e3(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)    # else a cached one writes into the working tree
    (tmp_path / "root" / "notes" / "tables").mkdir(parents=True)
    (tmp_path / "root" / "figures").mkdir(parents=True)
    e3 = load_study(STUDIES / "e3_mixture_10k.py").run(local=True)
    for stage in e3.stages:
        if stage.name in ("set", "shards"):
            for i in range(stage.count):
                run_index(e3, stage.name, i, tmp_path / "e3-mixture-10k")
    study = load_study(STUDIES / "26_prior_ablation.py")
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path / "e3-prior-ablation")
    with np.load(tmp_path / "e3-prior-ablation" / "summary" / "ablation.npz") as f:
        assert f["population_numax"].shape[1] == 3 and f["missing"].size == 0
        n = f["source_id"].size
    d = study.figures(tmp_path / "e3-prior-ablation" / "summary", write_numbers=False)
    assert d["snr"].size == n and "population" in capsys.readouterr().out
