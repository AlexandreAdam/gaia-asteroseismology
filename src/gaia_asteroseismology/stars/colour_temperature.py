"""Empirical colour–temperature relations for giants, from the infrared-flux method (T1.7; lab notebook A34).

Two calibrations, each giving θ = 5040 K / T_eff from a dereddened colour C and the metallicity [Fe/H]:

* **Mucciarelli, Bellazzini & Massari (2021, A&A 653, A90), Table 1, giants** (Gaia EDR3 and 2MASS; calibrated on
  González Hernández & Bonifacio's IRFM temperatures):

      θ = b₀ + b₁ C + b₂ C² + b₃ [Fe/H] + b₄ [Fe/H]² + b₅ [Fe/H] C,

  for (BP − RP)₀, (BP − G)₀, (G − RP)₀, (BP − K_s)₀, (RP − K_s)₀, (G − K_s)₀ (their Eq. 1). Their EDR3 passbands are
  those of DR3 (and, until DR4 says otherwise, DR4); the 2020 relations on DR2 magnitudes are not used. The ~200 giants
  (log g < 3) span [Fe/H] ≈ −4 to 0: near-solar and metal-rich giants sit at the calibration's edge, and the [Fe/H]²
  term is not to be trusted far above 0. Their Gaia colours were dereddened with Gaia Collaboration (2018)'s iterative
  coefficients and K_s with McCall (2004), for nearby stars of small E(B − V).
* **González Hernández & Bonifacio (2009, A&A 497, 497), Table 5, giants**, for (J − K_s)₀ in 2MASS, the only one of
  their colours without Johnson V:

      θ = b₀ + b₁ X + b₂ X² + b₃ X [Fe/H] + b₄ [Fe/H] + b₅ [Fe/H]²

  (their Eq. 10, Alonso et al.'s form: the order of the metallicity terms differs from Mucciarelli et al.'s; its
  scatter, 94 K, makes it a check, not a term of the fit).

Each relation holds over its colour range (and GHB09's over its [Fe/H] range); outside it ``teff`` returns NaN unless
``extrapolate`` is set. ``scatter`` is the calibration's dispersion of the fit residuals, in K. Below about 3900 K
(the red ends of the ranges at solar metallicity) the relations thin out; the thermometer uses synthetic photometry
there (``synthetic_photometry``).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``colour``          C, X        the dereddened colour [mag]
``feh``             [Fe/H]      metallicity [dex]
``theta``           θ           5040 K / T_eff
``Relation``        —           one row: colour range, scatter σ_T [K], stars N, b₀…b₅, the form
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Relation:
    """One calibration: θ(C, [Fe/H]) over its ranges (module docstring)."""

    colour: str
    colour_range: tuple
    scatter: float                   # K
    n_stars: int
    b: tuple
    form: str                        # "mbm21" or "ghb09"
    source: str
    feh_range: tuple = (-np.inf, np.inf)

    def theta(self, colour, feh=0.0):
        c, f = np.asarray(colour, float), np.asarray(feh, float)
        b0, b1, b2, b3, b4, b5 = self.b
        if self.form == "mbm21":
            return b0 + b1 * c + b2 * c**2 + b3 * f + b4 * f**2 + b5 * f * c
        return b0 + b1 * c + b2 * c**2 + b3 * c * f + b4 * f + b5 * f**2

    def teff(self, colour, feh=0.0, extrapolate: bool = False):
        """T_eff [K]; NaN outside the calibrated ranges unless ``extrapolate``."""
        t = 5040.0 / self.theta(colour, feh)
        if extrapolate:
            return t
        c, f = np.asarray(colour, float), np.asarray(feh, float)
        inside = ((c >= self.colour_range[0]) & (c <= self.colour_range[1])
                  & (f >= self.feh_range[0]) & (f <= self.feh_range[1]))
        return np.where(inside, t, np.nan)


MBM21 = "Mucciarelli, Bellazzini & Massari 2021, A&A 653, A90, Table 1 (giants)"
GHB09 = "González Hernández & Bonifacio 2009, A&A 497, 497, Table 5 (giants)"

GIANTS = {
    "BP-RP": Relation("BP-RP", (0.33, 1.81), 83.0, 209, (0.5323, 0.4775, -0.0344, -0.0110, -0.0020, -0.0009),
                      "mbm21", MBM21),
    "BP-G": Relation("BP-G", (0.11, 0.89), 83.0, 208, (0.5701, 1.1188, -0.3710, -0.0236, -0.0039, 0.0070),
                     "mbm21", MBM21),
    "G-RP": Relation("G-RP", (0.22, 0.92), 71.0, 201, (0.5472, 0.5914, 0.2347, -0.0119, -0.0012, 0.0060),
                     "mbm21", MBM21),
    "BP-Ks": Relation("BP-Ks", (0.68, 3.97), 49.0, 211, (0.5668, 0.1890, -0.0017, 0.0065, -0.0008, -0.0045),
                      "mbm21", MBM21),
    "RP-Ks": Relation("RP-Ks", (0.35, 2.23), 61.0, 215, (0.5774, 0.3637, -0.0226, 0.0346, 0.0007, -0.0221),
                      "mbm21", MBM21),
    "G-Ks": Relation("G-Ks", (0.57, 3.10), 46.0, 206, (0.5569, 0.2436, -0.0035, 0.0211, 0.0007, -0.0089),
                     "mbm21", MBM21),
    "J-Ks": Relation("J-Ks", (0.1, 0.9), 94.0, 145, (0.6517, 0.6312, 0.0168, -0.0381, 0.0256, 0.0013),
                     "ghb09", GHB09, feh_range=(-4.0, 0.2)),
}


def colour_of_teff(relation: Relation, teff, feh=0.0):
    """The dereddened colour at T_eff: the root of θ(C) = 5040/T_eff on the relation's rising branch (NaN where the
    quadratic has none); not limited to the calibrated range."""
    f = np.asarray(feh, float)
    b0, b1, b2, b3, b4, b5 = relation.b
    target = 5040.0 / np.asarray(teff, float)
    if relation.form == "mbm21":
        a, b, c = b2, b1 + b5 * f, b0 + b3 * f + b4 * f**2 - target
    else:
        a, b, c = b2, b1 + b3 * f, b0 + b4 * f + b5 * f**2 - target
    a = np.broadcast_to(a, np.broadcast(b, c).shape) if np.ndim(a) == 0 else a
    linear = np.isclose(a, 0.0)
    disc = b**2 - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.where(linear, -c / b, (-b + np.sqrt(disc)) / (2 * a))
        other = (-b - np.sqrt(disc)) / (2 * a)
    # the rising branch: dθ/dC = b + 2aC > 0
    root = np.where(linear | (b + 2 * a * root > 0), root, other)
    return np.where(disc >= 0, root, np.nan) if not np.all(linear) else root
