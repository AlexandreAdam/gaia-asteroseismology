"""Study 55 (T1.15 (b)): the run validates offline (one A100 a star, the stratified selection, three arms); and (slow) a
tiny star end to end, every arm's and the reference's terms in the light summary."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run

STUDY = Path(__file__).resolve().parents[1] / "studies" / "55_method_reference.py"


def load():
    spec = importlib.util.spec_from_file_location("study55", STUDY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_validates():
    study = load()
    for local in (False, True):
        validate_run(study.run(local=local))
    grid = study.run().stages[0]
    assert grid.count == 60 and grid.resources["gres"] == "gpu:1" and grid.config["arms"] == "grid,cap5k,settled"


@pytest.mark.slow
def test_a_tiny_star_end_to_end(tmp_path):
    run = load().run(local=True)
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path, force=True)
    z = np.load(tmp_path / "summary" / "grids.npz")
    for name in ("grid", "settled", "reference"):
        assert np.isfinite(z[f"0/{name}/terms"]).all()
    assert not any(k.endswith("/log_like") for k in z.files)                # terms only
    row = json.loads((tmp_path / "summary" / "summary.json").read_text())[0]
    assert row["stratum"] == 0 and "settled" in row["settled"]
