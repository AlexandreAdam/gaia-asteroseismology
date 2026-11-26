"""Synthetic Gaia light curves: when a star is observed, how it varies, how noisy each transit is.

Modules
-------
gaia_dr4                 GaiaDR4Sampler: scanning law + gaps + transit losses → Epochs
nominal_scanning_law     analytic Gaia Nominal Scanning Law, field-of-view transits, scan angle
commanded_scanning_law   ESA commanded scanning law (via gaiaunlimited)
data_gaps                mission time ranges and the DR3 photometry gap list
photometric_noise        illustrative per-transit G uncertainty σ_G(G)
star_populations         OscillatorPopulation, draw_solar_like_star: random star models
light_curves             draw_light_curve: exact GP draws at given epochs
waveforms                Signal protocol; solar_like, sho, sinusoid, long_period, constant
systematics              S1 FoV offsets, S2 scan-angle signal of blends, S3 shared drift, S4 errors
blend_prior              each star's blend prior: bound companions by L, chance alignments by G and latitude
outliers                 row outliers (spike, scaled, foreign) and bad epochs shared by all stars
star_data                the star half: signal + systematics + noise → one star's rows, truth
dr4_files                simulated stars written as Gaia DR4 serves them (epoch photometry, gaia_source)

Imports observations and star models, never inference code (design M2b D6), so it can serve as
the simulator for simulation-based inference (M10).
"""
from .gaia_dr4 import GaiaDR4Sampler
from .light_curves import draw_light_curve
from .nominal_scanning_law import NominalScanningLaw
from .photometric_noise import per_transit_error
from .star_populations import OscillatorPopulation, draw_solar_like_star

__all__ = ["GaiaDR4Sampler", "NominalScanningLaw", "OscillatorPopulation", "draw_light_curve",
           "draw_solar_like_star", "per_transit_error"]
