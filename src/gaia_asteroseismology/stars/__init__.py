"""Models of stellar variability as stationary Gaussian processes.

Modules
-------
star_model    StarModel protocol, SHOMode (the backend-neutral kernel parameters)
"""
from .star_model import SHOMode, StarModel, kernel_from_modes, modes_as_arrays

__all__ = ["SHOMode", "StarModel", "kernel_from_modes", "modes_as_arrays"]
