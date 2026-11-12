"""Design decision D9: every module documents its maths and symbols.

Each module's docstring has a Symbols table and a pointer to its section of the books
(the model and the code, or the lab notebook) (or says it has none). Package ``__init__`` files list their modules instead.
"""
import importlib
import pkgutil

import pytest

import gaia_asteroseismology as package

MODULES = sorted(m.name for m in pkgutil.walk_packages(package.__path__, package.__name__ + ".")
                 if not m.ispkg)


def test_modules_found():
    assert len(MODULES) > 30


@pytest.mark.parametrize("name", MODULES)
def test_module_docstring_has_symbols_and_reference(name):
    doc = importlib.import_module(name).__doc__ or ""
    assert "Symbols" in doc, f"{name}: docstring needs a Symbols section"
    assert "Reference:" in doc, f"{name}: docstring needs a Reference: line pointing to the books"
