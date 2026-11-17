"""The amplitude of a star's variability in Gaia's three bands: a law in T_eff, and each star's scatter about it.

A pulsation or a granulation cell changes the flux mainly through the temperature. For a fluctuation δT of the
photosphere, the relative flux change in a band of wavelength λ is that of a black body,

    δF_λ / F_λ = (∂ ln B_λ / ∂ ln T) · δT / T,      ∂ ln B_λ / ∂ ln T = x / (1 − e^{−x}),   x = h c / (λ k T),

so the amplitude in band b relative to G is

    r_b(T) = g(x_b) / g(x_G),      g(x) = x / (1 − e^{−x}),

at the bands' pivot wavelengths (``observations.photometric_systems.GAIA_DR3``). For red giants (x ≫ 1) the law is close
to λ_G / λ_b: r_BP ≈ 1.21, r_RP ≈ 0.80 between 3500 and 5000 K, nearly flat in T_eff. Real stars depart from it:
molecular opacity (TiO) raises the blue amplitudes of the coolest giants, the effective wavelength of each band moves
with the star's colour, and modes are not purely thermal. Each star's ratio is therefore drawn about the law with a
log-normal scatter s_r per band (default 15 %, deliberately broad), so that a model which assumes the law is tested
against stars that do not follow it. The law and its scatter are to be calibrated on Gaia's own amplitude ratios.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``teff``            T_eff       effective temperature [K]
``x``               x           h c / (λ k T)
``ratio_law``       r_b(T)      the law's amplitude ratio of band b to G, (1, r_BP, r_RP)
``scatter``         s_r         log-normal scatter of a star's ratio about the law
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A27, "Study 28" (the band ratios); the model and the code
(notes/model), Chapter B4 (the constant ratios the likelihood uses today).
"""
from __future__ import annotations

import numpy as np

from ..observations.photometric_systems import GAIA_DR3, Band

HC_OVER_K = 1.438776877e7          # h c / k [nm K]
DEFAULT_SCATTER = 0.15
PIVOTS = np.array([GAIA_DR3.pivot_wavelength[b] for b in (Band.G, Band.BP, Band.RP)])     # [nm]


def _g(x):
    return x / -np.expm1(-x)


def ratio_law(teff) -> np.ndarray:
    """(1, r_BP, r_RP) at T_eff (module docstring); shape (..., 3)."""
    teff = np.asarray(teff, float)[..., None]
    g = _g(HC_OVER_K / (PIVOTS * teff))
    return g / g[..., :1]


def draw_ratio(teff, rng, scatter: float = DEFAULT_SCATTER) -> tuple[float, float, float]:
    """One star's ratios: the law at T_eff times a log-normal factor of width ``scatter`` in BP and in RP."""
    law = ratio_law(float(teff))
    factor = np.exp(scatter * rng.standard_normal(2))
    return 1.0, float(law[1] * factor[0]), float(law[2] * factor[1])
