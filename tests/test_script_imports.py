"""Every name a study imports from the package or from a local study module exists (design M2, D5).

Moves delete the old code in the same commit (D2, D3), so a script that was not updated would
only fail when someone runs it. This test catches that in a second, without running the scripts.
"""
import ast
import importlib
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1] / "studies"
SCRIPTS = sorted(STUDIES.glob("*.py"))


def package_imports(path):
    """(module, name) pairs for every ``gaia_asteroseismology`` import in the file (name may be None)."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gaia_asteroseismology"):
            for alias in node.names:
                yield node.module, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("gaia_asteroseismology"):
                    yield alias.name, None


def test_scripts_found():
    assert SCRIPTS


LOCAL = {p.stem: p for p in SCRIPTS}


def top_level_names(path):
    """Names a module defines at top level (assignments, functions, classes, imports)."""
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return names


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.stem)
def test_local_imported_names_exist(path):
    missing = [f"{node.module}.{a.name}" for node in ast.walk(ast.parse(path.read_text()))
               if isinstance(node, ast.ImportFrom) and node.module in LOCAL
               for a in node.names if a.name not in top_level_names(LOCAL[node.module])]
    assert not missing, f"{path.name} imports names that do not exist: {missing}"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.stem)
def test_imported_names_exist(path):
    missing = []
    for module, name in package_imports(path):
        mod = importlib.import_module(module)
        if name is not None and not hasattr(mod, name):
            try:
                importlib.import_module(f"{module}.{name}")
            except ImportError:
                missing.append(f"{module}.{name}")
    assert not missing, f"{path.name} imports names that do not exist: {missing}"
