"""Profile likelihood of a sinusoid at each trial frequency (generalised Lomb–Scargle).

With known per-epoch errors σ_j, the model at trial frequency f is

    y = X β + A cos(2π f t) + B sin(2π f t) + ε,        ε_j ~ N(0, σ_j²),

where the columns of X are nuisance regressors (default: a constant; see
``nuisance_regressors``). Maximising over β, A and B,

    log L(f) − log L₀ = ½ Δχ²(f),

with L₀ the nuisance-only model. In whitened units (divide rows by σ_j), let P project out the
columns of X; with r = P y, c = P cos, s = P sin,

    Δχ²(f) = ( (s·s)(r·c)² − 2 (c·s)(r·c)(r·s) + (c·c)(r·s)² ) / ( (c·c)(s·s) − (c·s)² ).

This is exact and vectorised over all trial frequencies.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``               t_j         epochs [d]
``y``               y_j         data
``sigma``           σ_j         per-epoch error (scalar or array)
``freqs``           f           trial frequencies [d⁻¹]
``X``               X           nuisance regressors, shape (n, p)
``dchi2``           Δχ²         improvement of χ² over the nuisance-only model
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Star inference: likelihoods" (to be written in M6).
"""
from __future__ import annotations

import numpy as np


def sinusoid_loglike_grid(t, y, sigma, freqs, X=None):
    """Profile log-likelihood of a sinusoid at each trial frequency.

    Model: y = X beta + A cos + B sin + white noise (sigma known). X (n, p) holds
    nuisance regressors (default: a constant). Returns Delta chi^2 / 2 relative to
    the nuisance-only model, i.e. log L(f) - log L_0. Exact, vectorised over f.
    """
    t = np.asarray(t, float)
    w = 1.0 / np.broadcast_to(sigma, t.shape)
    X = np.ones((t.size, 1)) if X is None else np.asarray(X, float)
    Xw = X * w[:, None]
    yw = y * w
    Gi = np.linalg.pinv(Xw.T @ Xw)
    proj = lambda V: V - Xw @ (Gi @ (Xw.T @ V))
    r = proj(yw[:, None])[:, 0]
    ph = 2 * np.pi * np.outer(t, freqs)
    C = proj(np.cos(ph) * w[:, None])
    S = proj(np.sin(ph) * w[:, None])
    bc, bs = r @ C, r @ S
    cc, ss, cs = np.sum(C * C, 0), np.sum(S * S, 0), np.sum(C * S, 0)
    det = cc * ss - cs**2
    dchi2 = (ss * bc**2 - 2 * cs * bc * bs + cc * bs**2) / np.where(det > 0, det, np.inf)
    return 0.5 * dchi2
