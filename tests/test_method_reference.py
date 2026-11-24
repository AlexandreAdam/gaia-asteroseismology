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


@pytest.mark.slow
def test_the_analysis_recovers_an_injected_bias(tmp_path, monkeypatch):
    study = load()
    ox = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3)
    offsets = [[a, b] for a in ox for b in (-0.04, 0.0, 0.04)]
    o = np.array(offsets)
    rng = np.random.default_rng(0)
    rows, arrays, props = [], {}, []
    for i in range(10):
        stratum = i // 2
        ref = -0.5 * (o[:, 0] ** 2 / 0.003 + o[:, 1] ** 2 / 0.001)
        arrays[f"{i}/reference/terms"] = ref
        arrays[f"{i}/grid/terms"] = ref + 1e-3 * o[:, 0]                  # g_x = 1e-3 nat/dex for every star
        rows.append({"star": i, "stratum": stratum, "snr": 10.0 ** (stratum - 2), "offsets": offsets,
                     "grid": {"seconds": 100.0, "cells": 5000, "time": False, "log_z": 0.0},
                     "reference": {"seconds": 1000.0, "cells": 50000, "time": False, "log_z": 0.0}})
        t = np.sort(rng.uniform(0, 2000, 40))
        props.append({"ell": 3.5, "tau": np.log10(4000.0), "t": t, "sigma": np.full(40, 0.003),
                      "theta": (0.05, 0.004, 1.0, 1.0, 0.01)})
    (tmp_path / "summary.json").write_text(json.dumps(rows))
    np.savez(tmp_path / "grids.npz", **arrays)
    from gaia_asteroseismology.validation import population_budget as pb
    model = pb.BudgetModel()
    f_bar = np.mean([model.star_fisher(np.diag([1e-4, 1e-4]), ell, np.log10(teff))
                     for ell in (2.6, 3.0, 3.4) for teff in (3500.0, 4200.0, 5000.0)], axis=0)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path))
    res = study.figures(tmp_path, props=props, shares=np.full(5, 0.2), f_bar=f_bar)
    assert np.isclose(res["grid"]["b1"]["shared"], 1e-3 * (3.5 - pb.ELL0), rtol=1e-6)
    assert np.isclose(res["grid"]["gpu_hours"], 100.0 * 1e6 / 3600)
