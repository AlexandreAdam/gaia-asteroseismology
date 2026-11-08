"""Asteroseismology of luminous red giants with Gaia DR4 sampling.

Layout (M2 in progress: flat modules move into topic subpackages)
-------
conventions     units, time system, PSD normalisation
coordinates     ICRS / ecliptic / galactic directions
source          Source: one star's identity, position, photometry
lightcurve      LightCurve (one star, all bands); lightcurve_set: LightCurveSet, Batch
population_inference/  hierarchical prior on νmax, Δν: model, compression, EM, L-BFGS
photometry/     photometric systems, unit conversions, per-transit noise model
physics/        scaling relations, solar reference values
sampling/       Gaia scanning laws, data gaps, GaiaDR4Sampler → Epochs
likelihoods/    sinusoid and GP likelihood grids, nuisance regressors
inference/      priors on νmax, grid posteriors
spectral/       frequency grids, NUFFT periodograms, window function, bandpowers
stars/          StarModel protocol, MultiModeStar, SolarLikeStar, populations, light-curve draws

Flat modules still to move
--------------------------
seismo_mc   parallel Monte Carlo engine for recovery experiments
common      plotting style, reference sky positions, output paths
"""
__version__ = "0.1.0"
