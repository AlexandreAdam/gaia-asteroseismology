"""When an estimate of νmax counts as recovered.

An estimate f̂ recovers νmax if it lies within the mode envelope, ±1.5 Δν, or within two
frequency-resolution elements 2/T when those are wider:

    |f̂ − νmax| < max(1.5 Δν, 2/T).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``f_hat``           f̂           estimated νmax [d⁻¹]
``numax``           νmax        true νmax [d⁻¹]
``dnu``             Δν          true large separation [d⁻¹]
``T``               T           time span of the light curve [d]
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Validation" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def numax_recovered(f_hat, numax, dnu, T):
    """True where |f̂ − νmax| < max(1.5 Δν, 2/T) (element-wise)."""
    return np.abs(f_hat - numax) < np.maximum(1.5 * dnu, 2.0 / T)
