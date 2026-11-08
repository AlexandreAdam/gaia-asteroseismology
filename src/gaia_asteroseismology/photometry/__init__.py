"""Photometric bands, zero points, and conversions between every unit we store or receive.

Modules
-------
photometric_systems   Band, PhotometricSystem, the Gaia DR3 system
unit_conversions      Gaia flux ↔ Vega/AB magnitude ↔ Jy ↔ relative flux, with errors
noise_model           illustrative per-transit G uncertainty σ_G(G)
"""
from .photometric_systems import GAIA_DR3, Band, PhotometricSystem
from .unit_conversions import Unit, convert

__all__ = ["Band", "PhotometricSystem", "GAIA_DR3", "Unit", "convert"]
