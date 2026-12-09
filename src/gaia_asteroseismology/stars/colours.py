"""A giant's Gaia colour from its temperature (T1.2; lab notebook A30).

Mucciarelli, Bellazzini & Massari (2021, A&A 653, A90; Table 1, giants, log g < 3) calibrate, on infrared-flux-method
temperatures and Gaia EDR3,

    θ = 5040 / T_eff = b₀ + b₁ C + b₂ C² + b₃ [Fe/H] + b₄ [Fe/H]² + b₅ [Fe/H] C,       C = (G_BP − G_RP)₀,

with a scatter of 83 K over C ∈ [0.33, 1.81] (T_eff ≳ 3900 K at solar metallicity). The simulator inverts it: given a
star's T_eff, C₀ is the root on the relation's rising branch,

    b₂ C² + (b₁ + b₅ [Fe/H]) C + (b₀ + b₃ [Fe/H] + b₄ [Fe/H]² − θ) = 0,

after drawing T_eff' = T_eff + N(0, σ_T²) (σ_T the calibration's scatter, 83 K, widened to ``COOL_SCATTER`` below its
coolest calibrated temperature, where the relation is extrapolated: provisional, to be checked against DR3's colours),
and the observed colour adds a reddening E ~ Exp(``REDDENING_MEAN``). [Fe/H] is 0 until metallicity enters the model
(lab notebook, Appendix Q). Each band's mean magnitude follows the colour: G_BP − G = s C, G − G_RP = (1 − s) C, with
s = 0.6/1.3 the split of the simulator's earlier fixed colour.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``MBM21``           b₀…b₅       the relation's coefficients (giants, (G_BP − G_RP)₀; ``colour_temperature``)
``colour``          C           G_BP − G_RP [mag]; C₀ dereddened
``feh``             [Fe/H]      metallicity [dex]
``BP_SHARE``        s           the share of the colour between G_BP and G
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A30, "Colour from temperature"; the model and the code
(notes/model), Chapter B7, "The training data".
"""
from __future__ import annotations

import numpy as np

from .colour_temperature import GIANTS

RELATION = GIANTS["BP-RP"]      # the coefficients, range and scatter live in colour_temperature
MBM21 = RELATION.b
CALIBRATED_COLOUR = RELATION.colour_range
SCATTER = RELATION.scatter      # K, the calibration's
COOL_SCATTER = 150.0            # K, below the coolest calibrated temperature (extrapolated)
REDDENING_MEAN = 0.1            # mag, the mean E(BP − RP)
BP_SHARE = 0.6 / 1.3


def teff_of_colour(colour, feh=0.0):
    """T_eff from (G_BP − G_RP)₀ and [Fe/H] (module docstring)."""
    b0, b1, b2, b3, b4, b5 = MBM21
    c, f = np.asarray(colour, float), np.asarray(feh, float)
    return 5040.0 / (b0 + b1 * c + b2 * c**2 + b3 * f + b4 * f**2 + b5 * f * c)


def colour_of_teff(teff, feh=0.0):
    """(G_BP − G_RP)₀ from T_eff and [Fe/H]: the root of the relation on its rising branch."""
    b0, b1, b2, b3, b4, b5 = MBM21
    f = np.asarray(feh, float)
    a, b = b2, b1 + b5 * f
    c = b0 + b3 * f + b4 * f**2 - 5040.0 / np.asarray(teff, float)
    return (-b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)


def coolest_calibrated(feh=0.0) -> float:
    """The coolest temperature the calibration covers."""
    return float(teff_of_colour(CALIBRATED_COLOUR[1], feh))


def draw_colour(teff, rng, feh=0.0, reddening=None) -> tuple[float, float]:
    """One star's observed colour and its dereddened colour (module docstring); ``reddening``: the star's own
    E(BP − RP) instead of the exponential draw."""
    sd = SCATTER if teff >= coolest_calibrated(feh) else COOL_SCATTER
    intrinsic = float(colour_of_teff(teff + sd * rng.standard_normal(), feh))
    excess = float(rng.exponential(REDDENING_MEAN)) if reddening is None else float(reddening)
    return intrinsic + excess, intrinsic


def band_offsets(colour) -> tuple[float, float, float]:
    """(0, G_BP − G, G_RP − G) for a star of this colour [mag]."""
    return 0.0, BP_SHARE * colour, -(1.0 - BP_SHARE) * colour
