"""Exact misspecification for a Gaussian light curve: where a wrong model's fit lands, and how much a model can tell
(T1.6a, the Fisher study; the jitter study; lab notebook A44).

A star's light curve is Gaussian, y ~ N(0, K) with K the signal's covariance plus the noise's. If the data come from
K_true and are fitted with a model K(θ), the fit converges (as the data grow, and in expectation for any data set) to
the **pseudo-true** θ* that minimises the Kullback–Leibler divergence

    KL(θ) = ½ [ tr(K(θ)⁻¹ K_true) − n + log det K(θ) − log det K_true ],

so θ* − θ_true is the misspecification's bias, exactly, without simulating light curves or running the grid; and the
model's **Fisher matrix** at θ,

    F_ij = ½ tr( K⁻¹ ∂_i K K⁻¹ ∂_j K ),

gives the statistical error, F⁻¹, against which a bias is judged, and, for a flexible model, which of its extra
features the sampling can detect at all (Gaia's sensitivity). At θ_true with a correct model, ∇²KL = F.

The covariances are dense on the star's own epochs (a few tens to a few hundred rows), built from the package's own
kernels (``signal_models.NestedTemplate``, tinygp's SHO terms, the same the likelihood uses), so the engine tests the
model as coded. The fitted model is the nested template θ = (ν_c, Γ, s, c, A) in the coordinates

    x = (log₁₀ ν_c, log₁₀ Γ, s, log₁₀ c, log₁₀ A),

with optional noise parameters (an error scale e and a jitter j: the noise is diag(e² σ_i² + j²)); any subset of x and
the noise parameters may be fitted, the rest held; optionally an LSP term (an SHO of rms 10^a, natural frequency
10^f, quality 10^q: the LSP of T1.13's one model) joins the fitted model. The truth is any covariance: the template itself, a sum of SHO terms
(``sho_covariance``: the full comb, rotational splitting, an LSP), plus its own noise.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``K_true``          K_true      the data's covariance (signal and noise) [relative flux²]
``x``               x           the template's parameters in the coordinates above
``theta``           θ           (ν_c [d⁻¹], Γ [d⁻¹], s, c, A [relative flux])
``error_scale``     e           factor on the reported errors
``jitter``          j           white noise added to every epoch [relative flux]
``LSP``             a, f, q     the LSP term's log₁₀ rms, natural frequency [d⁻¹] and quality
``kl``              KL          the divergence above [nat]
``fisher``          F           the Fisher matrix in x (or in the fitted parameters)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A44, "Choosing the per-star computation"; PLAN T1.6a.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from ..star_inference.signal_models import NestedTemplate, sho_term

PARAMETERS = ("log_nu_c", "log_linewidth", "shape", "log_dnu_factor", "log_amplitude")
NOISE = ("error_scale", "jitter")
LSP = ("log_lsp_amplitude", "log_lsp_frequency", "log_lsp_quality")
TEMPLATE = NestedTemplate()


def theta_of(x) -> tuple:
    """(ν_c, Γ, s, c, A) from x (module docstring)."""
    return (10 ** x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4])


def x_of(theta) -> np.ndarray:
    nu_c, gamma, s, c, a = theta
    return np.array([np.log10(nu_c), np.log10(gamma), s, np.log10(c), np.log10(a)])


def template_covariance(t, x, template: NestedTemplate = TEMPLATE):
    """The nested template's signal covariance at x on the epochs t (dense, JAX)."""
    t = jnp.asarray(t, float)
    nu_c, gamma, s, c, a = theta_of(x)
    return template.kernel((nu_c, gamma, s, c), a)(t, t)


def sho_covariance(t, terms: Sequence[tuple]):
    """A sum of SHO terms, each (σ, ν₀, Q) (rms, natural frequency [d⁻¹], quality factor), on the epochs t: the
    truth's flexible signal (the full comb's modes, split components, an LSP)."""
    t = jnp.asarray(t, float)
    k = None
    for sigma, nu0, q in terms:
        term = sho_term(jnp.asarray(sigma, float), jnp.asarray(nu0, float), jnp.asarray(q, float))
        k = term if k is None else k + term
    return k(t, t)


def noise_covariance(sigma_obs, error_scale=1.0, jitter=0.0):
    """diag(e² σ_i² + j²)."""
    s = jnp.asarray(sigma_obs, float)
    return jnp.diag(error_scale**2 * s**2 + jitter**2)


def kl(K_fit, K_true) -> float:
    """KL(N(0, K_true) ‖ N(0, K_fit)) [nat] (module docstring)."""
    L = jnp.linalg.cholesky(K_fit)
    Lt = jnp.linalg.cholesky(K_true)
    W = jax.scipy.linalg.solve_triangular(L, Lt, lower=True)
    n = K_fit.shape[0]
    return 0.5 * (jnp.sum(W**2) - n + 2 * jnp.sum(jnp.log(jnp.diag(L))) - 2 * jnp.sum(jnp.log(jnp.diag(Lt))))


@dataclass
class TemplateFit:
    """The nested template (and noise, and optionally an LSP) fitted to a truth on the epochs ``t`` with reported
    errors ``sigma_obs``. Every parameter has a name (``PARAMETERS``, ``NOISE``, and ``LSP`` if ``lsp``); ``free``
    names those fitted, the others are held at the values of ``hold`` (a dict, passed per call, so that one compiled
    function serves every configuration on the same epochs). The LSP is an SHO term of rms 10^a, natural frequency
    10^f and quality 10^q (module docstring)."""

    t: np.ndarray
    sigma_obs: np.ndarray
    free: tuple = PARAMETERS
    lsp: bool = False
    template: NestedTemplate = field(default_factory=NestedTemplate)

    def __post_init__(self):
        self.names = PARAMETERS + NOISE + (LSP if self.lsp else ())
        unknown = [n for n in self.free if n not in self.names]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        self._free_index = jnp.array([self.names.index(n) for n in self.free], int)
        self._value_and_grad = jax.jit(jax.value_and_grad(lambda p, h, K_true: kl(self.covariance(p, h), K_true)))
        self._fisher = jax.jit(self._fisher_at)

    def vector(self, hold: dict) -> jnp.ndarray:
        """Every parameter's value from ``hold`` (missing noise: e = 1, j = 0; a missing LSP: an error)."""
        defaults = {"error_scale": 1.0, "jitter": 0.0}
        return jnp.array([float(hold.get(n, defaults.get(n, np.nan))) for n in self.names])

    def covariance(self, p, hold):
        """K at the fitted values p, the others from ``hold`` (a dict, or the vector of ``vector``)."""
        v = self.vector(hold) if isinstance(hold, dict) else jnp.asarray(hold, float)
        v = v.at[self._free_index].set(jnp.asarray(p, float))
        x = v[:5]
        K = template_covariance(self.t, x, self.template) + noise_covariance(self.sigma_obs, v[5], v[6])
        if self.lsp:
            K = K + sho_covariance(self.t, [(10 ** v[7], 10 ** v[8], 10 ** v[9])])
        return K

    def start(self, hold: dict) -> np.ndarray:
        return np.asarray(self.vector(hold))[np.asarray(self._free_index)]

    def pseudo_true(self, K_true, hold: dict, p0=None, bounds=None, tol=1e-12) -> tuple[np.ndarray, float]:
        """The fitted parameters minimising KL to ``K_true``, and the KL there [nat] (L-BFGS-B, gradients by JAX)."""
        from scipy.optimize import minimize
        K_true, h = jnp.asarray(K_true), self.vector(hold)
        p0 = self.start(hold) if p0 is None else np.asarray(p0, float)
        def fun(p):
            v, g = self._value_and_grad(jnp.asarray(p), h, K_true)
            v, g = float(v), np.asarray(g, float)
            if not (np.isfinite(v) and np.all(np.isfinite(g))):    # outside the model (a side mode at ν ≤ 0, K not
                return 1e10, np.zeros_like(g)                       # positive): a wall, so the line search backs off
            return v, g
        res = minimize(fun, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": tol, "gtol": 1e-10, "maxiter": 2000})
        return np.asarray(res.x), float(res.fun)

    def _fisher_at(self, p, h):
        K = self.covariance(p, h)
        dK = jax.jacfwd(lambda q: self.covariance(q, h))(p)       # (n, n, k)
        A = jnp.einsum("ab,bck->ack", jnp.linalg.solve(K, jnp.eye(K.shape[0])), dK)   # K⁻¹ ∂_k K
        return 0.5 * jnp.einsum("abi,baj->ij", A, A)

    def fisher(self, p, hold: dict) -> np.ndarray:
        """F_ij = ½ tr(K⁻¹ ∂_i K K⁻¹ ∂_j K) in the fitted parameters at p (compiled once per instance)."""
        return np.asarray(self._fisher(jnp.asarray(p, float), self.vector(hold)))
