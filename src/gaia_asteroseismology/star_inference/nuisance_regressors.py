"""Linear systematics of Gaia photometry as nuisance regressors.

Each field of view (preceding, following) can carry its own photometric offset, and
scan-angle-dependent errors enter through 2ψ. As columns of a design matrix X,

    X = [ 1(fov = 1),  1(fov = 2),  cos 2ψ,  sin 2ψ,  extra… ],

used by ``sinusoid.sinusoid_loglike_grid`` (``X=``), which profiles them out exactly.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``fov``             —           field of view per epoch (1 or 2)
``psi``             ψ           scan position angle per epoch [rad]
``extra``           —           further regressors, shape (k, n)
``X``               X           design matrix, shape (n, p)
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: likelihoods" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def nuisance_matrix(fov, psi=None, extra=None):
    """Design matrix of systematics: one offset per FoV, scan-angle terms cos/sin 2 psi."""
    cols = [(fov == 1).astype(float), (fov == 2).astype(float)]
    if psi is not None:
        cols += [np.cos(2 * psi), np.sin(2 * psi)]
    if extra is not None:
        cols += list(np.atleast_2d(extra))
    return np.stack(cols, -1)
