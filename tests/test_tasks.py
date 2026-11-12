"""The work layer of cluster runs (design M5d, D1–D4): run files, the runner, provenance, the entry point."""
import json
import subprocess
import sys

import pytest

from gaia_asteroseismology.tasks import Run, Stage, missing_indices, provenance, run_index, runner
from gaia_asteroseismology.tasks.__main__ import main


def demo_run(count=3, config=None):
    return Run("demo", (Stage("work", "echo", config or {"a": 1}, count=count),
                        Stage("reduce", "gather", depends_on=("work",))))


def test_run_file_round_trip_and_hash(tmp_path):
    run = demo_run()
    path = run.write(tmp_path / "runs" / "demo.json")
    again = Run.read(path)
    assert again == run and again.run_hash == run.run_hash
    assert demo_run(config={"a": 2}).run_hash != run.run_hash


@pytest.mark.parametrize("stages", [
    (Stage("a", "echo"), Stage("a", "echo")),                          # duplicate
    (Stage("b", "echo", depends_on=("a",)), Stage("a", "echo")),       # depends on a later stage
])
def test_run_rejects_bad_graphs(stages):
    with pytest.raises(ValueError):
        Run("bad", stages)


def test_stage_rejects_bad_names_and_non_json():
    with pytest.raises(ValueError):
        Stage("has space", "echo")
    with pytest.raises(TypeError):
        Stage("ok", "echo", {"x": object()})
    with pytest.raises(ValueError):
        Stage("ok", "echo", count=0)


def test_index_runs_once_then_is_skipped(tmp_path):
    run = demo_run()
    rec = run_index(run, "work", 1, tmp_path)
    assert json.loads((tmp_path / "work" / "1.json").read_text())["config"] == {"a": 1}
    assert rec["code_id"] == provenance.code_id() and rec["result"] == {"index": 1}
    assert run_index(run, "work", 1, tmp_path) == {"skipped": True}
    assert "skipped" not in run_index(run, "work", 1, tmp_path, force=True)
    # another run (other config) does not count as done
    assert "skipped" not in run_index(demo_run(config={"a": 2}), "work", 1, tmp_path)


def test_reducer_names_missing_indices_then_gathers(tmp_path):
    run = demo_run()
    run_index(run, "work", 0, tmp_path)
    assert missing_indices(run, "work", tmp_path) == [1, 2]
    with pytest.raises(RuntimeError, match=r"\[1, 2\]"):
        run_index(run, "reduce", 0, tmp_path)
    for i in (1, 2):
        run_index(run, "work", i, tmp_path)
    run_index(run, "reduce", 0, tmp_path)
    assert [x["index"] for x in json.loads((tmp_path / "reduce" / "gathered.json").read_text())] == [0, 1, 2]


def test_index_out_of_range(tmp_path):
    with pytest.raises(ValueError):
        run_index(demo_run(), "work", 3, tmp_path)


def test_entry_point_takes_the_slurm_array_index(tmp_path, monkeypatch):
    path = demo_run().write(tmp_path / "run.json")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert main(["--run", str(path), "--stage", "work", "--output-root", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "work" / "2.json").exists()
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
    with pytest.raises(SystemExit):                          # several indices, none given
        main(["--run", str(path), "--stage", "work", "--output-root", str(tmp_path / "out")])


def test_module_runs_as_a_process(tmp_path):
    path = demo_run(count=1).write(tmp_path / "run.json")
    out = subprocess.run([sys.executable, "-m", "gaia_asteroseismology.tasks", "--run", str(path), "--stage",
                          "work", "--output-root", str(tmp_path / "out")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "out" / "work" / "0.json").exists()
    bad = subprocess.run([sys.executable, "-m", "gaia_asteroseismology.tasks", "--run", str(path), "--stage",
                          "nope", "--output-root", str(tmp_path / "out")], capture_output=True, text=True)
    assert bad.returncode != 0


def test_code_id_is_the_checkout_commit(tmp_path):
    assert provenance.code_id(tmp_path) == "unknown"                 # not a repository
    cid = provenance.code_id()
    assert cid == "unknown" or len(cid.split("+")[0]) == 40


def test_dependency_mismatch_stops_the_first_index(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\ndependencies = ["numpy>=1"]\n')
    monkeypatch.setattr(provenance, "installed_dependency_hash", lambda: "installed")
    with pytest.raises(runner.DependencyMismatch):
        runner.check_dependencies(tmp_path)
    monkeypatch.setattr(provenance, "installed_dependency_hash",
                        lambda: provenance.dependency_hash(tmp_path / "pyproject.toml"))
    runner.check_dependencies(tmp_path)
    runner.check_dependencies(tmp_path / "elsewhere")                # no pyproject: nothing to compare


def test_declared_and_installed_dependencies_hash_alike():
    installed = provenance.installed_dependency_hash()
    if installed is None:
        pytest.skip("package not installed as a distribution")
    assert installed == provenance.dependency_hash()
