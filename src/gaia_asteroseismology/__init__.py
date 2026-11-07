"""Asteroseismology of luminous red giants with Gaia DR4 sampling.

Modules
-------
gaia_nsl    Gaia nominal scanning law simulator (DR4 epochs, FoV transits, DR3 gaps)
population  toy population of stochastically driven damped oscillators (celerite2)
spectral    NUFFT window function, periodograms, bandpower Fisher matrix
seismo      single-star seismology: toy giants, scaling relations, likelihood grids
seismo_mc   parallel Monte Carlo engine for recovery experiments
hier        hierarchical population prior: marginal likelihood, EM, L-BFGS
common      plotting style, reference sky positions, DR4 sampler, output paths
"""
__version__ = "0.1.0"
