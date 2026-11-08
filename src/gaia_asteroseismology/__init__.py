"""Asteroseismology of luminous red giants with Gaia DR4 sampling.

Layout (one subpackage per mathematical topic)
----------------------------------------------
conventions            units, time system, PSD normalisation
coordinates            ICRS / ecliptic / galactic directions
source                 Source: one star's identity, position, photometry
lightcurve             LightCurve (one star, all bands)
lightcurve_set         LightCurveSet (ragged storage), Batch (padded, masked)
photometry/            photometric systems, unit conversions, per-transit noise model
sampling/              Gaia scanning laws, data gaps, GaiaDR4Sampler → Epochs
physics/               scaling relations, solar reference values
stars/                 StarModel protocol, MultiModeStar, SolarLikeStar, populations, light-curve draws
spectral/              frequency grids, NUFFT periodograms, window function, bandpowers
likelihoods/           sinusoid and GP likelihood grids, nuisance regressors
inference/             priors on νmax, grid posteriors
population_inference/  hierarchical prior on νmax, Δν: model, compression, EM, L-BFGS
validation/            recovery criteria, Monte Carlo recovery experiments
paths, plotting        output directories and quoted numbers; figure style
"""
__version__ = "0.1.0"
