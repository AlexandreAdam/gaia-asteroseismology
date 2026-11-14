"""E1 (design M5d): study 17's set as GPU shards; its bundle asks for A100s, and the graph runs on the laptop."""
import json
from pathlib import Path

import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index

STUDY = Path(__file__).resolve().parents[1] / "studies" / "e1_shard_round_trip.py"


def test_bundle_is_four_a100_shards_of_study_17s_set():
    run = load_study(STUDY).run()
    b = bundle(run, "abc")
    assert set(b) == {"set", "shards", "merge", "summary"}
    shards = b["shards"]
    assert shards["slurm"]["array"] == "0-3" and shards["slurm"]["constraint"] == "a100-80gb"
    assert shards["script_args"]["batch"] == 10 and "solar_ln_step" not in shards["script_args"]
    assert b["set"]["script_args"]["n_stars"] == 40 and b["set"]["script_args"]["seed"] == 1700
    assert b["summary"]["script_args"]["shards_stage"] == "shards"


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys):
    study = load_study(STUDY)
    run = study.run(local=True)
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, tmp_path)
    summary = json.loads((tmp_path / "summary" / "summary.json").read_text())
    assert summary["status"] == {"ok": 4} and [s["index"] for s in summary["shards"]] == [0, 1]
    assert all(s["compile_seconds"] > 0 and s["n_stars"] == 2 for s in summary["shards"])
    study.figures(tmp_path / "summary", write_numbers=False)
    assert "shard 1" in capsys.readouterr().out
