"""Trial frequency grids for likelihood scans.

A light curve spanning T days resolves frequencies to about 1/T. Likelihood grids are evaluated
on a uniform grid oversampled by a factor m so that no peak falls between grid points:

    f_i = f_min + i / (m T),      f_min ≤ f_i < f_max.

The defaults (10⁻³ to 0.4 d⁻¹, m = 5) cover periods from 2.5 to 1000 days.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``T``               T           time span of the light curve [d]
``fmin``, ``fmax``  f_min,max   grid range [d⁻¹]
``oversample``      m           grid points per resolution element 1/T
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: spectral analysis" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def frequency_grid(T, fmin=1e-3, fmax=0.4, oversample=5):
    """Uniform grid from ``fmin`` to ``fmax`` [d⁻¹] with step 1/(oversample·T)."""
    return np.arange(fmin, fmax, 1.0 / (oversample * T))
