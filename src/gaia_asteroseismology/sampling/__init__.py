"""When a star is observed: Gaia scanning laws, data gaps and the epochs they produce.

Modules
-------
epochs      Epochs (the observation times of one star) and the Sampler protocol
"""
from .epochs import Epochs, Sampler

__all__ = ["Epochs", "Sampler"]
