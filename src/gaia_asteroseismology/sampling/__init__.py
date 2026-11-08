"""When a star is observed: Gaia scanning laws, data gaps and the epochs they produce.

Modules
-------
gaia_dr4                 GaiaDR4Sampler: scanning law + gaps + transit losses → Epochs
nominal_scanning_law     analytic Gaia Nominal Scanning Law, field-of-view transits, scan angle
commanded_scanning_law   ESA commanded scanning law (via gaiaunlimited)
data_gaps                mission time ranges and the DR3 photometry gap list
"""
from .gaia_dr4 import GaiaDR4Sampler
from .nominal_scanning_law import NominalScanningLaw

__all__ = ["GaiaDR4Sampler", "NominalScanningLaw"]
