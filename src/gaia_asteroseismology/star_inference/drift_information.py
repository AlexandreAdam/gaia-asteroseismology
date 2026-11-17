"""What one star tells about the instrument's drift: its Fisher information on the drift's coefficients (study 28).

The drift of band b is a mean shared by every star, d_b(t) = Σ_m w_bm φ_m(t), with B the basis at a star's rows. Given
the star's covariance S = C + X Λ Xᵀ (signal and noise C, its own linear nuisances X integrated out with prior Λ), the
star's information on w is

    F = Bᵀ S⁻¹ B,      S⁻¹ = C⁻¹ − C⁻¹ X M⁻¹ Xᵀ C⁻¹,      M = Λ⁻¹ + Xᵀ C⁻¹ X     (Woodbury),

and the drift's posterior given many stars has precision Σ_w⁻¹ + Σ_i F_i: the M-step of the drift (the model and the
code, Chapter B10, "The instrument, learned from the data"). For a Gaussian likelihood the information on mean
parameters (w) and on covariance parameters (θ, in C) is block diagonal, so F at the star's true θ is what the star gives
once its signal is modelled; not knowing θ costs the drift nothing to first order.

The drift basis used here is per frequency: for f in a list, the columns 1[b_j = b] cos 2πf t_j and 1[b_j = b] sin 2πf t_j
(t centred on the star's mean time) for the bands asked; ``per_frequency`` returns the mean of the two diagonal entries
of each frequency's block, the information on the amplitude of a drift of that frequency. Comparing a star with a quiet
twin (the same rows and columns, C the noise alone) gives how many quiet stars the star is worth for the drift.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``frequencies``     f           drift frequencies [d⁻¹]
``B``               B           the drift's columns at the star's rows, (n, 2 · len(f) · len(bands))
``X``, ``prior_var``  X, Λ      the star's own nuisance columns and their prior variances
``solver``          C           applies C⁻¹ (``marginal_likelihood.Solver``)
``F``               F           Fisher information on the drift's coefficients, Bᵀ S⁻¹ B
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B10, "The instrument, learned from the data"; the lab notebook
(notes/lab_notebook), Chapter A27, "Study 28".
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .marginal_likelihood import Solver, _inverse_and_logdet


def drift_columns(t, band, frequencies, bands=(0,)) -> np.ndarray:
    """B: for each band of ``bands`` and each frequency, a cosine and a sine at the rows of that band (zero
    elsewhere), in the order (band, frequency, cos/sin)."""
    t = np.asarray(t, float)
    band = np.asarray(band)
    phase = 2 * np.pi * np.outer(t - t.mean(), np.asarray(frequencies, float))
    cols = []
    for b in bands:
        on = (band == b)[:, None]
        cols.append(np.stack([np.cos(phase) * on, np.sin(phase) * on], axis=2).reshape(t.size, -1))
    return np.concatenate(cols, axis=1)


def drift_information(solver: Solver, B, X=None, prior_var=None):
    """F = Bᵀ (C + XΛXᵀ)⁻¹ B (module docstring)."""
    B = jnp.asarray(B, float)
    cb = solver.apply_inverse(B)
    F = B.T @ cb
    if X is None or np.size(X) == 0:
        return F
    X = jnp.asarray(X, float).reshape(solver.n, -1)
    lam_inv, _ = _inverse_and_logdet(prior_var, X.shape[1])
    cx = solver.apply_inverse(X)
    M = lam_inv + X.T @ cx
    xcb = X.T @ cb
    return F - xcb.T @ jnp.linalg.solve(M, xcb)


def per_frequency(F, n_frequencies: int, n_bands: int = 1) -> np.ndarray:
    """The information on a drift's amplitude at each frequency: the mean of the cosine's and the sine's diagonal
    entries, shape (n_bands, n_frequencies)."""
    d = np.asarray(jnp.diag(F)).reshape(n_bands, n_frequencies, 2)
    return d.mean(axis=2)
