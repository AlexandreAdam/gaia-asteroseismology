"""Spectral analysis of irregularly sampled light curves: grids, windows, periodograms, bandpowers.

Modules
-------
frequency_grid    trial frequency grids with resolution ~1/T
periodograms      NUFFT power, the dirty periodogram and its exact expectation
window_function   the spectral window of a set of epochs
bandpowers        bandpower covariance templates and their Fisher matrix
"""
from .bandpowers import band_templates, bandpower_fisher
from .frequency_grid import frequency_grid
from .periodograms import dirty_periodogram, expected_periodogram, nufft_power
from .window_function import window_function

__all__ = ["band_templates", "bandpower_fisher", "dirty_periodogram", "expected_periodogram",
           "frequency_grid", "nufft_power", "window_function"]
