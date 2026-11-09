"""The hand-off kit and the generated docs (design M3, D7)."""
import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.observations import file_schema
from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth, sha256

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "data_format.md"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_docs_tables_match_the_schema():
    text = DOC.read_text()
    assert file_schema.update_doc(text) == text, \
        "docs/data_format.md is stale: run python docs/update_data_format.py"


def test_kit_modules_use_only_numpy_h5py_and_each_other():
    allowed = {"__future__", "argparse", "dataclasses", "pathlib", "sys", "typing", "numpy",
               "h5py"}
    for module in load(ROOT / "examples" / "build_handoff_kit.py").KIT_MODULES:
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 1 or node.module in allowed, (module.__name__, node.module)
            elif isinstance(node, ast.Import):
                assert {a.name for a in node.names} <= allowed, module.__name__


def test_kit_builds_and_validates_without_the_package(tmp_path):
    kit = load(ROOT / "examples" / "build_handoff_kit.py").build(tmp_path / "kit", n_stars=6)
    assert (kit / "data_format.md").read_text() == DOC.read_text()
    run = [sys.executable, str(kit / "write_lightcurve_file.py"), str(kit / "mine")]
    subprocess.run(run, check=True, capture_output=True, cwd=kit)
    files = ["example/lightcurves.h5", "example/truth.h5", "mine/lightcurves.h5", "mine/truth.h5"]
    code = ("import sys; sys.modules['gaia_asteroseismology'] = None; sys.path.insert(0, '.'); "
            "from gaia_seismo_files.file_validation import main; "
            f"sys.exit(main(['validate', *{files!r}]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=kit, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count(": valid") == 4

    lcf = read_lightcurves(kit / "example" / "lightcurves.h5")
    assert len(lcf.lightcurves) == 6
    assert sorted(lcf.cleaning.dropped_reason.tolist()) == [1, 2, 4, 5]
    truth = read_truth(kit / "example" / "truth.h5")
    assert truth.attrs["lightcurve_sha256"] == sha256(kit / "example" / "lightcurves.h5")
    assert set(np.unique(lcf.lightcurves.band).tolist()) == {0, 1, 2}
    # injected outliers are not dropped by the clean-up
    assert not np.isin(truth["truth_rows"]["row"], lcf.cleaning.dropped_row).any()
