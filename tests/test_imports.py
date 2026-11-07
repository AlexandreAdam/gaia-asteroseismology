"""Smoke test: every module of the package imports."""
import importlib
import pkgutil

import pytest

import gaia_asteroseismology as pkg

MODULES = sorted(m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."))


def test_modules_found():
    assert MODULES


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)
