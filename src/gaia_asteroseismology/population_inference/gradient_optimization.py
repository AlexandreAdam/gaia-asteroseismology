"""Gradient-based maximisation of the hierarchical posterior (L-BFGS).

By Fisher's identity, the gradient of the log marginal likelihood is the expected complete-data
score under the E-step posterior, so one E-step pass gives both the value and the exact
gradient. In the unconstrained θ = (μ_M, log σ_M, f, log s, logit η), with N stars and summed
statistics,

    ∂/∂μ_M = (Σ E m − N μ_M) / σ_M²,          ∂/∂log σ_M = Σ E (m − μ_M)² / σ_M² − N,
    ∂/∂f_i = (Σ E d_i − N f_i) / s_i² − f_i / F_PRIOR²,   ∂/∂log s_i = Σ E (d_i − f_i)² / s_i² − N,
    ∂/∂logit η = Σ P(outlier) − N η.

``run_lbfgs`` maximises log p(ψ | data) with L-BFGS-B under the same floors as the M-step.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``th``              θ           unconstrained hyperparameters
``stats_sum``       —           summed sufficient statistics (7,)
``n_stars``         N           number of stars
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Population inference" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

from .expectation_maximization import batch_slices, e_step
from .hierarchical_model import (
    BOUNDS_LO,
    F_PRIOR,
    THETA_BOUNDS,
    from_theta,
    log_posterior,
    to_theta,
)


def log_posterior_gradient(psi, stats_sum, n_stars):
    """Exact gradient of the log posterior w.r.t. the unconstrained theta (Fisher identity):
    the expected complete-data score under the E-step posterior."""
    Em, Em2, Ed1, Ed2, Ed12, Ed22, Eo = stats_sum
    N = n_stars
    mu, sg = psi.mu_M, psi.sig_M
    g = np.zeros(7)
    g[0] = (Em - N * mu) / sg**2
    g[1] = (Em2 - 2 * mu * Em + N * mu**2) / sg**2 - N
    for i, (Ed, Ed2_) in enumerate(((Ed1, Ed12), (Ed2, Ed22))):
        f, s2 = psi.f[i], psi.s[i] ** 2
        g[2 + i] = (Ed - N * f) / s2 - f / F_PRIOR**2
        g[4 + i] = (Ed2_ - 2 * f * Ed + N * f**2) / s2 - N
    g[6] = Eo - N * psi.eta
    return g


def value_and_grad(th, data, chunk=200):
    psi = from_theta(th)
    N = data["lw"].shape[0]
    tot, st = 0.0, np.zeros(7)
    for sl in batch_slices(N, chunk):
        lz, s_ = e_step(psi, data["lw"][sl], data["mu"][sl], data["S"][sl],
                       data["L_obs"][sl], data["T_obs"][sl], data["M_obs"][sl])
        tot += lz.sum()
        st += s_.sum(0)
    return log_posterior(psi, tot), log_posterior_gradient(psi, st, N)


def run_lbfgs(psi0, data, maxiter=200, chunk=200):
    """L-BFGS on the exact log posterior; each function call is one E-step pass."""
    from scipy.optimize import minimize
    hist = []

    def f(th):
        v, g = value_and_grad(th, data, chunk)
        hist.append(dict(psi=from_theta(th), logL=v, passes=len(hist)))
        return -v, -g

    res = minimize(f, np.maximum(to_theta(psi0), BOUNDS_LO), jac=True, method="L-BFGS-B", bounds=THETA_BOUNDS,
                   options=dict(maxiter=maxiter, gtol=1e-6, ftol=1e-12))
    return hist, from_theta(res.x), res
