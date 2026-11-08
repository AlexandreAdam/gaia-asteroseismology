"""Models of stellar variability as stationary Gaussian processes.

Modules
-------
star_model    StarModel protocol, SHOMode (the backend-neutral kernel parameters)
oscillators   MultiModeStar: independent SHO modes (long-period variables)
solar_like    SolarLikeStar and solar_like_kernel: modes spaced by Δν(νmax), plus granulation b₁(νmax)
populations   population laws, random stars, exact GP light-curve draws
"""
from .oscillators import MultiModeStar
from .populations import OscillatorPopulation, draw_light_curve, draw_solar_like_star
from .solar_like import SolarLikeStar, granulation_frequency, large_separation, solar_like_kernel
from .star_model import SHOMode, StarModel, kernel_from_modes, modes_as_arrays

__all__ = ["MultiModeStar", "OscillatorPopulation", "SHOMode", "SolarLikeStar", "StarModel",
           "draw_light_curve", "draw_solar_like_star", "granulation_frequency", "kernel_from_modes",
           "large_separation", "modes_as_arrays", "solar_like_kernel"]
