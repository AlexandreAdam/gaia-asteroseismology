"""Models of stellar variability as stationary Gaussian processes: what a star's signal is.

This is the physics layer, written once. The simulator draws light curves from it
(``simulation.waveforms``, celerite2) and the likelihood builds its JAX kernels from it
(``star_inference.signal_models``); see ``star_model``'s docstring.

Modules
-------
band_ratios   the amplitude in G, BP, RP: a black-body law in T_eff, each star's scatter about it
star_model    StarModel protocol, SHOMode (the backend-neutral kernel parameters), pole_to_sho
oscillators   MultiModeStar: independent SHO modes (long-period variables; pre-evidence pipeline)
solar_like    SolarLikeStar, template_modes: modes spaced by Δν(νmax), plus granulation b₁(νmax);
              solar_like_kernel (celerite2) for the pre-evidence pipeline
"""
from .oscillators import MultiModeStar
from .solar_like import SolarLikeStar, granulation_frequency, large_separation, solar_like_kernel
from .star_model import SHOMode, StarModel, kernel_from_modes, modes_as_arrays, pole_to_sho

__all__ = ["MultiModeStar", "SHOMode", "SolarLikeStar", "StarModel", "granulation_frequency",
           "kernel_from_modes", "large_separation", "modes_as_arrays", "pole_to_sho",
           "solar_like_kernel"]
