"""Study 57's run (``dust-prior`` on the December list) validates offline, with each star's own zero point."""
import importlib.util
from pathlib import Path

from gaia_asteroseismology.tasks import validate_run

STUDY = Path(__file__).resolve().parents[1] / "studies" / "57_dust_prior_list.py"


def test_the_run_validates():
    spec = importlib.util.spec_from_file_location("dust_prior_list", STUDY)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    for local in (False, True):
        validate_run(study.run(local=local))
    prior = study.run().stages[0]
    assert prior.count == 16 and prior.resources["cpus_per_task"] == 1
    assert prior.config["zero_point"] == "corrected" and prior.config["star_file"].endswith("summary/list.npz")
