"""Stellar physics the models rely on: asteroseismic scaling relations and solar reference values.

Modules
-------
scaling_relations   Δν(νmax), granulation frequency, solar reference values
"""
from .scaling_relations import granulation_frequency, large_separation

__all__ = ["granulation_frequency", "large_separation"]
