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
    assert b["train"]["slurm"]["cpus_per_task"] == 13 and b["train"]["script_args"]["steps"] == 500_000
    assert b["stars"]["slurm"]["array"] == "0-23" and b["stars"]["slurm"]["cpus_per_task"] == 1
    assert b["stars"]["script_args"]["solvers"].startswith("rk4:512")
    assert b["stars"]["script_args"]["edges"] == "soft" and b["stars"]["script_args"]["colour_from_teff"] is True
    assert b["train-wide"]["script_args"]["encoder_width"] == 256 and b["train-wide"]["slurm"]["time"] == "24:00:00"
    assert b["stars-wide"]["script_args"]["model_stage"] == "train-wide" and len(b) == 6


@pytest.mark.slow
def test_local_run_end_to_end(tmp_path, capsys, monkeypatch):
    for sub in ("notes/tables", "figures", "data"):
        (tmp_path / "root" / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)
    study = load_study(STUDY)
    run = study.run(local=True)
    out = tmp_path / "runs" / "training-curve-v1"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    rows, cur, cur_w = study.figures(out / "summary", write_numbers=False)
    assert 1 <= len(rows) <= 2 and list(cur["steps"]) == [4, 8]
    assert cur["efficiency"].shape == (2, 2) and np.all(cur["path_error"][:, 0] == 0)     # the reference vs itself
    assert rows[0]["head_phi"].shape == (2, 2, 64, 5)
    printed = capsys.readouterr().out
    assert "tcStars" in printed and "tcWideDensityPaired" in printed and cur_w["efficiency"].shape == (2, 2)
    assert (tmp_path / "root" / "figures" / "ah01_training_curve.pdf").exists()
    assert (tmp_path / "root" / "figures" / "ah03_encoder_width.pdf").exists()


def test_the_loss_at_one_noise_level_draws_every_point_there():
    import jax

    from gaia_asteroseismology.amortized.score import HeadConfig, build_head, score_matching_loss
    head = build_head(HeadConfig(width=16, blocks=1, parameters=("amplitude", "frequency", "linewidth")), 4,
                      jax.random.PRNGKey(0))
    phi, z = jax.random.normal(jax.random.PRNGKey(1), (8, 3)), jax.random.normal(jax.random.PRNGKey(2), (8, 4))
    key = jax.random.PRNGKey(3)
    low, high = (float(score_matching_loss(head, phi, z, key, lam)) for lam in (-2.0, 8.0))
    assert np.isfinite(low) and np.isfinite(high) and low != high
    # the same key and level give the same draws, hence the same loss
    assert float(score_matching_loss(head, phi, z, key, 8.0)) == pytest.approx(high)
