"""What Gaia gives us: stars, their epochs and light curves, in physical units.

Modules
-------
source                Source: one star's identity, position, photometry
epochs                Epochs (the observation times of one star) and the Sampler protocol
lightcurve            LightCurve (one star, all bands)
lightcurve_set        LightCurveSet (ragged storage), Batch (padded, masked)
photometric_systems   Band, PhotometricSystem, the Gaia DR3 system
unit_conversions      Gaia flux ↔ Vega/AB magnitude ↔ Jy ↔ relative flux, with errors
gaia_renormalisation  DR4's added epoch-photometry error a(m) (DPAC CU5's tables)
file_schema           schema v1 of the light-curve, truth and estimates files (stdlib only)
cleaning              clean-up of raw rows: drop unusable rows, group by star, report
file_validation       structural checks of the files; the `gaia-seismo validate` CLI
hdf5_files            read (validate → clean → convert) and write light-curve, truth, estimates files
gaia_archive          the Gaia archive: sliced, counted, resumable queries; batched DataLink epochs
gaia_epochs           Gaia's epoch photometry (DR4, and DR3) into exchange light-curve files: the DR4 reader
scan_law              each transit's scan angle from DR4's commanded_scan_law (the reader's join)
infrared              AllWISE (with 2MASS) cut to bright stars, and the cross-match with Gaia's stars (T1.7)
slow_excess           the excess beyond the reported errors by lag between epochs: the slow term without a model

The file contract (M3: the last four modules) imports nothing from the star models, simulation
or inference code; ``file_schema`` imports only the standard library.
"""
from .epochs import Epochs, Sampler
from .lightcurve import LightCurve
from .lightcurve_set import Batch, LightCurveSet
from .photometric_systems import GAIA_DR3, Band, PhotometricSystem
from .source import Source
from .unit_conversions import Unit, convert

__all__ = ["Band", "Batch", "Epochs", "GAIA_DR3", "LightCurve", "LightCurveSet",
           "PhotometricSystem", "Sampler", "Source", "Unit", "convert"]
