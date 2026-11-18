"""Study 39 (the head along its training): PQMass, MIRA and the autocorrelation time on known cases, the bundle, and
the graph end to end on the laptop with a tiny model saved at two checkpoints."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.detected_weights import parse_solvers
from gaia_asteroseismology.validation.distribution_tests import (
    autocorrelation_time,
    mira,
    mira_expected,
    pqmass,
)

STUDY = Path(__file__).resolve().parents[1] / "studies" / "39_training_curve.py"


def test_pqmass_is_chi2_at_k_minus_one_for_one_distribution_and_large_for_two():
    rng = np.random.default_rng(0)
    same = [pqmass(rng.normal(size=(256, 5)), rng.normal(size=(256, 5)), n_refs=32, n_tessellations=10, rng=rng)
            for _ in range(20)]
    chi = np.array([c for c, _ in same])
    assert abs(chi.mean() - 31) < 4 and 0.35 < np.mean([p for _, p in same]) < 0.65
    broad, p = pqmass(1.6 * rng.normal(size=(256, 5)), rng.normal(size=(256, 5)), n_refs=32, rng=rng)
    assert broad > 60 and p < 0.01


def test_mira_is_two_thirds_for_a_calibrated_model_and_lower_when_overconfident():
    rng = np.random.default_rng(1)
    n_stars, n = 300, 128
    centre = rng.normal(size=(n_stars, 1, 3))
    truth = centre[:, 0] + rng.normal(size=(n_stars, 3))
    right, err = mira(truth, centre + rng.normal(size=(n_stars, n, 3)), n_balls=50, rng=rng)
    narrow, _ = mira(truth, centre + 0.5 * rng.normal(size=(n_stars, n, 3)), n_balls=50, rng=rng)
    broad, _ = mira(truth, centre + 1.6 * rng.normal(size=(n_stars, n, 3)), n_balls=50, rng=rng)
    assert abs(right - mira_expected(n)) < 4 * err + 0.005
    assert narrow < right - 0.04 and broad > right + 0.01


def test_autocorrelation_time_of_an_ar1_chain():
    rng = np.random.default_rng(2)
    phi = 0.8
    x = np.zeros((4000, 8, 1))
    for i in range(1, 4000):
        x[i] = phi * x[i - 1] + rng.normal(size=(8, 1))
    assert autocorrelation_time(x) == pytest.approx((1 + phi) / (1 - phi), rel=0.2)


def test_solvers_parse():
    assert parse_solvers("rk4:512, heun:32") == [("rk4", 512), ("heun", 32)]


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert b["stars"]["slurm"]["array"] == "0-23" and b["stars"]["slurm"]["cpus_per_task"] == 1
    assert b["stars"]["script_args"]["solvers"].startswith("rk4:512")


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    import jax

    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.amortized.encoder import EncoderConfig
    from gaia_asteroseismology.amortized.posterior import build_posterior
    from gaia_asteroseismology.amortized.score import HeadConfig
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior

    for sub in ("notes/tables", "figures", "data"):
        (tmp_path / "root" / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    model_dir = tmp_path / "runs" / "input-ablation-v0" / "raw" / "model_00"
    for step, seed in ((10, 0), (20, 1)):
        model = build_posterior(EncoderConfig(width=16, depth=1, heads=2, n_frequencies=4, summary=8),
                                HeadConfig(width=16, blocks=1, parameters=("amplitude", "frequency", "linewidth",
                                                                           "ratio_bp", "ratio_rp")),
                                jax.random.PRNGKey(seed), TemplatePrior(shape_range=(0.0, 0.0), edges="box"))
        ck.save_checkpoint(model_dir, model, step)
    study = load_study(STUDY)
    run = study.run(local=True)
    out = tmp_path / "runs" / "training-curve-v0"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    rows, cur = study.figures(out / "summary", write_numbers=False)
    assert 1 <= len(rows) <= 2 and list(cur["steps"]) == [10, 20]
    assert cur["efficiency"].shape == (2, 2) and np.all(cur["path_error"][:, 0] == 0)     # the reference vs itself
    assert rows[0]["head_phi"].shape == (2, 2, 64, 5)
    assert "tcStars" in capsys.readouterr().out
    assert (tmp_path / "root" / "figures" / "ah01_training_curve.pdf").exists()
