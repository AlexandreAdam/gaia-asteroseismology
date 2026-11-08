"""Bandpowers: the power spectrum in a few frequency bands, and how well data constrain it.

Split the frequency axis into bands b = [f_b, f_{b+1}) and write the covariance of the light
curve as a sum of band templates scaled by bandpower amplitudes p_b,

    C = Σ_b p_b Q_b + N,      Q_b(t_i, t_j) = ∫_band b S(f) cos(2π f (t_i − t_j)) df,

with S(f) a fiducial PSD shape and N the white noise. At the fiducial p_b = 1, the Gaussian
Fisher matrix is

    F_bb' = ½ tr( C⁻¹ Q_b C⁻¹ Q_b' ),

and 1/√F_bb is the forecast error on p_b. The band integrals use Gauss–Legendre quadrature in
log f; the trace uses a dense Cholesky factorisation.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``f_edges``         f_b         band edges [d⁻¹]
``shape_psd``       S(f)        fiducial PSD shape (callable)
``Qs``              Q_b         band templates, shape (n_band, n, n)
``noise_var``       N_ii        white-noise variance per epoch
``n_quad``          —           quadrature nodes per band
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: spectral analysis" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def band_templates(t, f_edges, shape_psd, n_quad=48):
    """Q_b(t_i, t_j) = int_{band b} shape(f) cos(2 pi f (t_i - t_j)) df.

    shape_psd: callable P(f). Fiducial covariance is C = sum_b p_b Q_b + N with
    p_b = 1, so p_b are dimensionless bandpower amplitudes.
    Gauss-Legendre in log f within each band.
    """
    t = np.asarray(t, float)
    tau = t[:, None] - t[None, :]
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    Qs = []
    for lo, hi in zip(f_edges[:-1], f_edges[1:], strict=True):
        u = 0.5 * (np.log(hi) - np.log(lo)) * xg + 0.5 * (np.log(hi) + np.log(lo))
        f = np.exp(u)
        wq = 0.5 * (np.log(hi) - np.log(lo)) * wg * f * shape_psd(f)   # df = f du
        Q = np.zeros_like(tau)
        for fk, wk in zip(f, wq, strict=True):
            Q += wk * np.cos(2 * np.pi * fk * tau)
        Qs.append(Q)
    return np.array(Qs)


def bandpower_fisher(Qs, noise_var):
    """F_bb' = 1/2 tr(C^-1 Q_b C^-1 Q_b') at the fiducial p_b = 1 (dense Cholesky)."""
    C = Qs.sum(0) + np.diag(np.broadcast_to(noise_var, Qs.shape[1]))
    L = np.linalg.cholesky(C)
    # A_b = L^-1 Q_b L^-T, then tr(C^-1 Q_a C^-1 Q_b) = tr(A_a A_b)
    A = np.array([np.linalg.solve(L, np.linalg.solve(L, Q).T) for Q in Qs])
    return 0.5 * np.einsum("aij,bji->ab", A, A)
