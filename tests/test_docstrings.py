"""Design decision D9: new modules document their maths and symbols.

Add each module to DOCUMENTED as it is written or rewritten; by the end of M2 the list
covers the whole package.
"""
import importlib

import pytest

DOCUMENTED = ["conventions", "coordinates", "sampling.epochs", "sampling.gaia_dr4",
              "sampling.nominal_scanning_law", "sampling.commanded_scanning_law",
              "sampling.data_gaps", "source", "physics.scaling_relations",
              "photometry.noise_model", "stars.oscillators", "stars.solar_like",
              "stars.populations", "spectral.frequency_grid", "spectral.periodograms",
              "spectral.window_function", "spectral.bandpowers", "likelihoods.sinusoid",
              "likelihoods.gaussian_process", "likelihoods.nuisance_regressors",
              "inference.priors", "inference.grid_posterior",
              "population_inference.hierarchical_model",
              "population_inference.likelihood_compression",
              "population_inference.expectation_maximization",
              "population_inference.gradient_optimization",
              "photometry.photometric_systems", "photometry.unit_conversions", "lightcurve",
              "lightcurve_set", "stars.star_model"]


@pytest.mark.parametrize("name", DOCUMENTED)
def test_module_docstring_has_symbols_and_reference(name):
    doc = importlib.import_module(f"gaia_asteroseismology.{name}").__doc__ or ""
    assert "Symbols" in doc, f"{name}: docstring needs a Symbols section"
    assert "Reference:" in doc, f"{name}: docstring needs a pointer to the LaTeX reference"
