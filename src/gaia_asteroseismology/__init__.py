"""Asteroseismology of luminous red giants with Gaia DR4 sampling.

Layout, in the order the package is used (each part imports only the parts above it)
-------------------------------------------------------------------------------------
conventions            units, time system, PSD normalisation
coordinates            ICRS / ecliptic / galactic directions
observations/          Source, Epochs, LightCurve, LightCurveSet; photometric systems, unit conversions
stars/                 StarModel protocol, MultiModeStar, SolarLikeStar (with Δν(νmax), b₁(νmax))
simulation/            Gaia scanning laws, gaps, GaiaDR4Sampler → Epochs; per-transit noise;
                       star populations; exact GP light-curve draws
star_inference/        one star: frequency grids, periodograms, window, bandpowers, sinusoid and GP
                       likelihood grids, nuisance regressors, priors on νmax, grid posteriors
population_inference/  hierarchical prior on νmax, Δν: scaling relations, model, compression, EM, L-BFGS
validation/            recovery criteria, Monte Carlo recovery experiments
"""
__version__ = "0.1.0"
