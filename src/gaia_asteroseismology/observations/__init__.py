"""What Gaia gives us: stars, their epochs and light curves, in physical units.

Modules
-------
source                Source: one star's identity, position, photometry
epochs                Epochs (the observation times of one star) and the Sampler protocol
lightcurve            LightCurve (one star, all bands)
lightcurve_set        LightCurveSet (ragged storage), Batch (padded, masked)
photometric_systems   Band, PhotometricSystem, the Gaia DR3 system
unit_conversions      Gaia flux ↔ Vega/AB magnitude ↔ Jy ↔ relative flux, with errors
file_schema           schema v1 of the light-curve, truth and estimates files (stdlib only)
cleaning              clean-up of raw rows: drop unusable rows, group by star, report
file_validation       structural checks of the files; the `gaia-seismo validate` CLI

The HDF5 file contract (M3) lives here too and, like these modules, imports nothing from the
star models, simulation or inference code.
"""
from .epochs import Epochs, Sampler
from .lightcurve import LightCurve
from .lightcurve_set import Batch, LightCurveSet
from .photometric_systems import GAIA_DR3, Band, PhotometricSystem
from .source import Source
from .unit_conversions import Unit, convert

__all__ = ["Band", "Batch", "Epochs", "GAIA_DR3", "LightCurve", "LightCurveSet",
           "PhotometricSystem", "Sampler", "Source", "Unit", "convert"]
