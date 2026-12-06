"""The train-posterior task end to end on the laptop: a local held-out run, a tiny model, the stream into the trainer,
validation at checkpoints, a time budget and resuming, and the exported model."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.jobs.commands import load_study
from gaia_asteroseismology.tasks import Run, Stage, run_index

pytest.importorskip("jax")
STUDIES = Path(__file__).resolve().parents[1] / "studies"
TINY = {"prior": "t1-v1", "source_run": "m10-heldout-v0", "steps": 12, "batch": 4, "n_workers": 0, "head_width": 16, "head_blocks": 1,
        "encoder_width": 16, "encoder_depth": 1, "encoder_heads": 2, "summary": 8, "checkpoint_every": 6,
        "validation_batches": 1, "warmup": 2}


def train(tmp_path, **options):
    run = Run("train", (Stage("model", "train-posterior", {**TINY, **options}),))
    return run_index(run, "model", 0, tmp_path / "train")["result"]


@pytest.fixture(scope="module")
def heldout(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    run = load_study(STUDIES / "m10_heldout_v0.py").run(local=True)
    for stage in run.stages:
        if stage.name in ("library", "validation-one-mode"):
            for i in range(stage.count):
                run_index(run, stage.name, i, root / "m10-heldout-v0")
    return root


@pytest.mark.slow
def test_the_stream_trains_the_posterior(heldout):
    from gaia_asteroseismology.amortized import checkpoints as ck

    result = train(heldout)
    out = heldout / "train" / "model"
    assert result["stopped"] == "steps" and result["step"] == 12 and 0 <= result["wait_share"] <= 1
    history = json.loads((out / "model_00" / "validation.json").read_text())
    assert [h["step"] for h in history] == [6, 12] and all(np.isfinite(h["validation_loss"]) for h in history)
    model, header = ck.load_portable(out / "model_00.eqx")
    assert header["hyperparameters"]["model_architecture"] == "posterior_model"
    assert model.space.names == ("amplitude", "frequency", "linewidth", "ratio_bp", "ratio_rp")


@pytest.mark.slow
def test_a_time_budget_stops_and_a_rerun_resumes(heldout, tmp_path):
    from gaia_asteroseismology.amortized import checkpoints as ck
    from gaia_asteroseismology.tasks.posterior_training import TrainingIncomplete

    shutil.copytree(heldout / "m10-heldout-v0", tmp_path / "m10-heldout-v0")
    with pytest.raises(TrainingIncomplete):                       # out of time: a checkpoint, and not marked done
        train(tmp_path, max_minutes=1e-6)
    path = tmp_path / "train" / "model" / "model_00"
    step = ck.load_global_step(path)
    second = train(tmp_path)
    assert second["stopped"] == "steps" and second["step"] == 12 and ck.load_global_step(path) == 12 > step


@pytest.mark.slow
def test_a_training_continues_in_a_second_stage(heldout, tmp_path):
    """``partial_ok`` ends the first stage successfully at its time budget; the next stage (``model_stage``) resumes the
    same model and exports it in the first stage's directory."""
    from gaia_asteroseismology.amortized import checkpoints as ck

    shutil.copytree(heldout / "m10-heldout-v0", tmp_path / "m10-heldout-v0")
    run = Run("train", (Stage("model", "train-posterior", {**TINY, "max_minutes": 1e-6, "partial_ok": True}),
                        Stage("more", "train-posterior", {**TINY, "model_stage": "model"}, depends_on=("model",))))
    first = run_index(run, "model", 0, tmp_path / "train")["result"]
    path = tmp_path / "train" / "model" / "model_00"
    assert first["stopped"] == "time" and first["continues"] and ck.load_global_step(path) < 12
    second = run_index(run, "more", 0, tmp_path / "train")["result"]
    assert second["stopped"] == "steps" and ck.load_global_step(path) == 12
    assert (tmp_path / "train" / "model" / "model_00.eqx").exists()
    assert not (tmp_path / "train" / "more" / "model_00").exists()


@pytest.mark.slow
def test_the_smoke_study_bundle_and_local_graph(heldout, capsys):
    from gaia_asteroseismology.jobs.bundles import bundle

    study = load_study(STUDIES / "e4_loader_smoke.py")
    b = bundle(study.run(), "abc")
    assert set(b) == {"w2", "w4", "w8", "summary"}
    assert [b[f"w{w}"]["slurm"]["cpus_per_task"] for w in (2, 4, 8)] == [3, 5, 9]
    assert b["w4"]["script_args"]["n_workers"] == 4 and b["w4"]["script_args"]["no_posthoc"] is True
    run = study.run(local=True)
    for stage in run.stages:
        run_index(run, stage.name, 0, heldout / "e4-loader-smoke")
    rows = study.figures(heldout / "e4-loader-smoke" / "summary", write_numbers=False)
    assert len(rows) == 3 and all(r["result"]["step"] == 12 for r in rows)
    assert "smallest worker count" in capsys.readouterr().out


@pytest.mark.slow
def test_the_input_ablation_study_runs_end_to_end(heldout, capsys, tmp_path, monkeypatch):
    """Study 32 on the laptop: four tiny arms (raw or mixture inputs, with or without a skip), each checked against the
    exact likelihood on four validation stars, gathered and summarized (lab notebook A29). Figures go to a temporary
    root, never the working tree."""
    import sys

    from gaia_asteroseismology.jobs.bundles import bundle

    for sub in ("notes/tables", "figures", "data"):
        (tmp_path / "root" / sub).mkdir(parents=True)
    monkeypatch.setenv("GAIA_SEISMO_ROOT", str(tmp_path / "root"))
    monkeypatch.delitem(sys.modules, "study_support", raising=False)

    study = load_study(STUDIES / "32_input_ablation.py")
    b = bundle(study.run(), "abc")
    assert len(b) == 9 and b["mix-skip"]["script_args"]["encoder_inputs"] == "mixture"
    assert b["mix-skip"]["script_args"]["skip"] == 32 and b["raw"]["slurm"]["cpus_per_task"] == 13
    assert b["check-raw"]["slurm"]["cpus_per_task"] == 1
    run = study.run(local=True)
    for stage in run.stages:
        run_index(run, stage.name, 0, heldout / "input-ablation-v0")
    summary = study.figures(heldout / "input-ablation-v0" / "summary", write_numbers=False)
    assert set(summary) == {"raw", "raw-skip", "mix", "mix-skip"}
    assert all(0 <= r["coverage"] <= 1 and r["n"] >= 1 for r in summary.values())
    assert "eff clean" in capsys.readouterr().out
    assert (tmp_path / "root" / "figures" / "aa01_input_ablation_efficiency.pdf").exists()


def test_a_training_begun_before_the_lsp_flags_resumes(tmp_path):
    """template-head-v0's training recorded no ``lsp`` or ``g_only`` (they came later); its resumption with both off
    must write the same settings, so that ``save_hyperparameters`` accepts it, while an LSP training records them."""
    from gaia_asteroseismology.amortized.checkpoints import SCRIPT_PARAMS, save_hyperparameters
    from gaia_asteroseismology.amortized.trainer import Training
    from gaia_asteroseismology.tasks.posterior_training import script_parameters
    training = Training(steps=100, batch=4, warmup=10, checkpoint_every=10, posthoc=(0.05, 0.10), snapshot_every=10,
                        log_every=10)
    options = {"n_workers": 12, "seed": 0, "source_run": "", "template": True, "sigma_zero": 1e-5,
               "preset": "calibrated", "encoder_inputs": "raw", "skip": 0, "domain": "t1"}
    old = script_parameters(training, **options)                     # what the code wrote before the flags
    assert "lsp" not in old and "g_only" not in old
    save_hyperparameters(tmp_path, old, SCRIPT_PARAMS)
    save_hyperparameters(tmp_path, script_parameters(training, lsp=False, g_only=False, **options), SCRIPT_PARAMS)
    lsp = script_parameters(training, lsp=True, g_only=True, **options)
    assert lsp["lsp"] is True and lsp["g_only"] is True
