"""The full rehearsal's chain (study 66) on four stars, end to end on the laptop: the survey, the per-star stage, the
merge and the population fit, through the real files."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def test_the_runs_validate():
    from gaia_asteroseismology.tasks import validate_run
    spec = importlib.util.spec_from_file_location("s66", STUDIES / "66_full_rehearsal.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    validate_run(study.run())
    stars = study.run().stage("stars")
    assert stars.count == 100 and stars.config["lsp_bands"] == 8 and stars.depends_on == ("survey",)


@pytest.mark.slow
def test_the_chain_on_four_stars(tmp_path):
    from gaia_asteroseismology.tasks import run_index
    spec = importlib.util.spec_from_file_location("s66", STUDIES / "66_full_rehearsal.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    run = study.run(local=True, root=str(tmp_path))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path / study.NAME, force=True)
    with np.load(tmp_path / study.NAME / "survey" / "truth.npz") as f:
        assert len(f["source_id"]) == 4 and np.all(np.isfinite(f["F_obs"]))
    out = json.loads((tmp_path / study.NAME / "fit" / "fit.json").read_text())
    assert out["stars_used"] >= 3 and "a_g" in out["fit_cells"]["theta"] and out["truth"]["a_g"] == 1.0
