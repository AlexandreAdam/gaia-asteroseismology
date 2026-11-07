"""Design decision D9: new modules document their maths and symbols.

Add each module to DOCUMENTED as it is written or rewritten; by the end of M2 the list
covers the whole package.
"""
import importlib

import pytest

DOCUMENTED = ["conventions", "sampling.epochs", "source",
              "photometry.photometric_systems", "photometry.unit_conversions", "lightcurve",
              "lightcurve_set", "stars.star_model"]


@pytest.mark.parametrize("name", DOCUMENTED)
def test_module_docstring_has_symbols_and_reference(name):
    doc = importlib.import_module(f"gaia_asteroseismology.{name}").__doc__ or ""
    assert "Symbols" in doc, f"{name}: docstring needs a Symbols section"
    assert "Reference:" in doc, f"{name}: docstring needs a pointer to the LaTeX reference"
