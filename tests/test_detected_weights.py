"""Study 35 (why detected stars' weights collapse): the ensemble sampler, the bundle, and the graph end to end on the
laptop with a tiny model."""
import sys
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.bundles import bundle
from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import run_index
from gaia_asteroseismology.tasks.detected_weights import ensemble

STUDY = Path(__file__).resolve().parents[1] / "studies" / "35_detected_weights.py"


def test_the_ensemble_samples_a_correlated_gaussian():
    cov = np.array([[1e-2, 0.8e-3], [0.8e-3, 1e-4]])
    prec, mean = np.linalg.inv(cov), np.array([0.3, -1.0])

    def log_prob(x):
        d = x - mean
        lp = -0.5 * np.einsum("ij,jk,ik->i", d, prec, d)
        return lp, lp

    rng = np.random.default_rng(0)
    chain, blobs, acc = ensemble(log_prob, mean + 1e-3 * rng.standard_normal((32, 2)), 2000, rng)
    sample = chain[500:].reshape(-1, 2)
    np.testing.assert_allclose(sample.mean(0), mean, atol=0.02)
    np.testing.assert_allclose(np.cov(sample.T), cov, rtol=0.15)
    assert 0.2 < acc < 0.9 and blobs.shape == chain.shape[:2]


def test_bundle():
    b = bundle(load_study(STUDY).run(), "abc")
    assert b["stars"]["slurm"]["array"] == "0-23" and b["stars"]["slurm"]["cpus_per_task"] == 1
    assert b["stars"]["script_args"]["source_run"] == "input-ablation-v0"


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
    model = build_posterior(EncoderConfig(width=16, depth=1, heads=2, n_frequencies=4, summary=8),
                            HeadConfig(width=16, blocks=1, parameters=("amplitude", "frequency", "linewidth",
                                                                       "ratio_bp", "ratio_rp")),
                            jax.random.PRNGKey(0), TemplatePrior(shape_range=(0.0, 0.0), edges="box"))
    model_dir = tmp_path / "runs" / "input-ablation-v0" / "raw"
    ck.save_checkpoint(model_dir / "model_00", model, 1)
    ck.export_model(model_dir / "model_00", model_dir / "model_00.eqx")
    study = load_study(STUDY)
    run = study.run(local=True)
    out = tmp_path / "runs" / "detected-weights-v1"
    for stage in run.stages:
        for i in range(stage.count):
            run_index(run, stage.name, i, out)
    rows = study.figures(out / "summary", write_numbers=False)
    assert 1 <= len(rows) <= 2 and all(np.isfinite(r["delta"]) for r in rows)
    assert "dwStars" in capsys.readouterr().out
    assert all(r["head_theta"].shape[1] == 5 and r["chain_theta"].shape[1] == 5 for r in rows)     # samples kept
    assert (tmp_path / "root" / "figures" / "ad02_detected_samples.pdf").exists()
