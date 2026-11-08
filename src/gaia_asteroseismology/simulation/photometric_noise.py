"""An illustrative per-transit uncertainty of Gaia G photometry as a function of magnitude.

Three terms add in quadrature: a calibration floor, photon and background noise growing as
10^(0.2 G), and a faint-end term growing as 10^(0.4 G),

    σ_G(G) = √( 0.002² + (0.003 · 10^(0.2 (G − 15)))² + (0.0015 · 10^(0.4 (G − 17)))² )   [mag],

about 2 mmag at G ≤ 13, 4 at 15, 8 at 17, 20 at 19 and 40 at 20. To be replaced by the
empirical DR3/DR4 epoch-photometry errors.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``G``               G           mean G magnitude [mag]
``sigma``           σ_G         uncertainty of one field-of-view transit [mag]
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Simulation: photometric noise" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def per_transit_error(G):
    """σ_G [mag] of one field-of-view transit at mean magnitude ``G`` (see the module docstring)."""
    G = np.asarray(G, float)
    return np.sqrt(0.002**2 + (0.003 * 10 ** (0.2 * (G - 15))) ** 2
                   + (0.0015 * 10 ** (0.4 * (G - 17))) ** 2)
