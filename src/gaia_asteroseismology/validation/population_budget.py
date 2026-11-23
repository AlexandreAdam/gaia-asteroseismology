"""How much the population can tolerate: the statistical error of the relations' parameters and each star's tolerance
for a computation error, from the stars' Fisher information (T1.15 (a); lab notebook A44).

**Each star's information about y = (log₁₀ ν_max, log₁₀ Δν).** From the nested template's Fisher matrix on the star's
own G epochs (``validation.misspecification``), marginalised over its other parameters (log Γ, s, log A):

    C_y = J F_x⁻¹ Jᵀ,      J = ∂y/∂x,

a Gaussian approximation of the star's likelihood in y (poor at low S/N, where the likelihood is broad and may have
several peaks: checked against exact integrals in T1.15 (b)). The epochs are padded to a ladder of lengths with rows of
huge variance (they carry no information), so that one compilation serves every star of a padded length.

**The budget model** (a stand-in for T1.8's population model, lab notebook A31, until it is built): each relation linear
in the star's (ℓ, τ) = (log₁₀ L/L☉, log₁₀ T_eff/K), centred at (ℓ₀, τ₀), with an intrinsic scatter that also carries
what the model leaves out (mass, metallicity):

    y = a + B (ℓ − ℓ₀, τ − τ₀) + ε,      ε ~ N(0, diag(s₁², s₂²)),      B = [[b₁, c₁], [b₂, c₂]],

and each star's (ℓ̂, τ̂) measured with the thermometer's covariance Σ (A42). With the star's ŷ ~ N(y, C_y), its term is,
to first order in the measurement errors (effective variance),

    ŷ ~ N( a + B (ℓ̂ − ℓ₀, τ̂ − τ₀),  V ),      V = C_y + diag(s₁², s₂²) + B Σ Bᵀ ,

whose Fisher matrix in Λ = (a₁, b₁, c₁, a₂, b₂, c₂, ln s₁, ln s₂) is

    F_Λ = Jμᵀ V⁻¹ Jμ + ½ tr(V⁻¹ ∂V V⁻¹ ∂V).

Over N stars drawn like the simulated ones (T1's S/N mix), H = N F̄; the statistical error is σ_k = √((F̄⁻¹)_kk / N), and
a per-star error whose Λ-gradient is shared by all stars, m, moves Λ by F̄⁻¹ m: the budget ε σ_k on parameter k asks
|(F̄⁻¹ m)_k| < ε σ_k, or, for an error acting on k alone, |m_k| < ε / √(N (F̄⁻¹)_kk) (A44).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``c_y``             C_y         a star's covariance of (log ν_max, log Δν) from its light curve
``ell``, ``tau``    ℓ, τ        log₁₀ L/L☉, log₁₀ T_eff [K]
``sigma_lt``        Σ           the thermometer's covariance of (ℓ, τ)
``LAMBDA``          Λ           the budget model's parameters (above)
``f_bar``           F̄           the mean Fisher matrix per star in Λ
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "The budget"; PLAN T1.15 (a).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import misspecification as ms

LAMBDA = ("a1", "b1", "c1", "a2", "b2", "c2", "ln_s1", "ln_s2")
EXPONENTS = ("b1", "c1", "b2", "c2")
LADDER = (32, 64, 96, 128, 192, 256, 384, 512)
PAD_SIGMA = 1e3                      # relative flux: a padded row's error (no information)
ELL0, TAU0 = 3.0, float(np.log10(4000.0))


def pad(t, sigma, ladder=LADDER):
    """Epochs and errors padded to the ladder's next length (padded rows: the last time + 1000 d steps, huge errors)."""
    n = int(np.size(t))
    m = next((k for k in ladder if k >= n), int(np.ceil(n / ladder[-1]) * ladder[-1]))
    tp = np.concatenate([t, t[-1] + 1e3 * np.arange(1, m - n + 1)])
    return tp, np.concatenate([sigma, np.full(m - n, PAD_SIGMA)])


def _fisher_x(t, sigma, x):
    def cov(xx):
        return ms.template_covariance(t, xx) + ms.noise_covariance(sigma)
    K = cov(x)
    dK = jax.jacfwd(cov)(x)
    A = jnp.einsum("ab,bck->ack", jnp.linalg.solve(K, jnp.eye(K.shape[0])), dK)
    return 0.5 * jnp.einsum("abi,baj->ij", A, A)


_FISHER_X = jax.jit(_fisher_x)


def log_dnu_gradient(x) -> np.ndarray:
    from ..stars.solar_like import large_separation
    h = 1e-5
    slope = (np.log10(large_separation(10 ** (x[0] + h))) - np.log10(large_separation(10 ** (x[0] - h)))) / (2 * h)
    return np.array([slope, 0.0, 0.0, 1.0, 0.0])


def star_c_y(t, sigma, theta) -> np.ndarray:
    """A star's C_y (module docstring) from its G epochs t [d], errors σ [relative flux] and template θ = (ν_c, Γ, s,
    c, A). The shape s is held when it sits at an edge (0 or 1), where its Fisher information is not defined."""
    nu_c, gamma, s, c, a = theta
    x = ms.x_of((nu_c, gamma, s, c, a))
    tp, sp = pad(np.sort(np.asarray(t, float)), np.asarray(sigma, float)[np.argsort(t)])
    F = np.asarray(_FISHER_X(jnp.asarray(tp), jnp.asarray(sp), jnp.asarray(x)))
    keep = [0, 1, 3, 4] if s <= 1e-6 or s >= 1 - 1e-6 else [0, 1, 2, 3, 4]
    Fk = F[np.ix_(keep, keep)]
    C = np.linalg.pinv(Fk)
    J = np.zeros((2, len(keep)))
    g = log_dnu_gradient(x)[keep]
    J[0, 0] = 1.0
    J[1] = g
    return J @ C @ J.T


@dataclass
class BudgetModel:
    """The budget model's truth (module docstring): exponents, scatter, the thermometer's errors."""

    b: tuple = (-1.0, 3.5, -0.75, 3.0)          # b₁, c₁, b₂, c₂: the textbook relations at fixed mass
    scatter: tuple = (0.1, 0.07)                # s₁, s₂ [dex]: mass and metallicity left out
    sigma_l: float = 0.053
    sigma_t: float = 0.008
    rho_lt: float = 0.54

    def star_fisher(self, c_y, ell, tau) -> np.ndarray:
        """F_Λ of one star (module docstring)."""
        b1, c1, b2, c2 = self.b
        B = np.array([[b1, c1], [b2, c2]])
        S = np.array([[self.sigma_l**2, self.rho_lt * self.sigma_l * self.sigma_t],
                      [self.rho_lt * self.sigma_l * self.sigma_t, self.sigma_t**2]])
        s1, s2 = self.scatter
        V = c_y + np.diag([s1**2, s2**2]) + B @ S @ B.T
        Vi = np.linalg.inv(V)
        dl, dt = ell - ELL0, tau - TAU0
        Jmu = np.array([[1, dl, dt, 0, 0, 0, 0, 0], [0, 0, 0, 1, dl, dt, 0, 0]], float)
        dV = np.zeros((8, 2, 2))
        for k, (i, j) in zip((1, 2, 4, 5), ((0, 0), (0, 1), (1, 0), (1, 1)), strict=True):   # ∂(B Σ Bᵀ)/∂B_ij
            E = np.zeros((2, 2))
            E[i, j] = 1.0
            dV[k] = E @ S @ B.T + B @ S @ E.T
        dV[6] = np.diag([2 * s1**2, 0.0])
        dV[7] = np.diag([0.0, 2 * s2**2])
        F = Jmu.T @ Vi @ Jmu
        A = np.einsum("ab,kbc->kac", Vi, dV)
        return F + 0.5 * np.einsum("iab,jba->ij", A, A)


def budget(f_bar, n_stars: float, epsilon: float = 0.1, names=EXPONENTS) -> dict:
    """σ_k at N stars and each named parameter's per-star tolerance on a shared Λ-gradient (module docstring)."""
    Ci = np.linalg.inv(f_bar)
    out = {}
    for name in names:
        k = LAMBDA.index(name)
        out[name] = {"sigma": float(np.sqrt(Ci[k, k] / n_stars)),
                     "tolerance": float(epsilon / np.sqrt(n_stars * Ci[k, k]))}
    return out
