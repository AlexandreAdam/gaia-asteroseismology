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

**A light curve fitted** (``TemplateFit.fit_light_curve``; study 77, the injection tests): for data y on the epochs, the
maximum-likelihood parameters with the mean profiled out,

    −log L(θ) = ½ rᵀr + Σ_i log L_ii + (n/2) log 2π,   r = L⁻¹(y − μ̂ 1),   μ̂ = (1ᵀK⁻¹y)/(1ᵀK⁻¹1),   K = L Lᵀ,

from several starts (L-BFGS-B, JAX gradients), the best kept, with the inverse Hessian of −log L there as the
parameters' covariance. The epoch errors may be given per call (``sigma``), so that one compilation serves every noise
level and every mask (an epoch with a huge error carries no information). ``LightCurveFit`` is the same fit without JAX
(numpy covariances, finite-difference gradients and Hessian): nothing to compile, for CPUs whose JAX compilation is slow
(studies 77 and 78 on the cluster).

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
``BACKGROUND``      β_k         the free background terms' rms over A, log₁₀ (``LightCurveFit(background=True)``)
``background_q``    Q_b         their quality: 1/√2 Harvey's profile, 1/√3 Karoff's
``kl``              KL          the divergence above [nat]
``y``, ``mean``     y, μ̂        a light curve [relative flux], its profiled mean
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
BACKGROUND = ("log_bg_gran", "log_bg_env")          # log₁₀ β_k: the free background terms' rms over A (study 97)
BACKGROUND_KAPPA = (0.295, 1.30)                     # their frequencies over ν_c: model N's medians on the Kepler giants
HARVEY_Q = 1.0 / np.sqrt(2.0)                        # P ∝ 1/(1 + x⁴): Harvey (1985) with Aigrain et al.'s exponent
KAROFF_Q = 1.0 / np.sqrt(3.0)                        # P ∝ 1/(1 + x² + x⁴): Karoff (2008), as Huber et al. (2009)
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


def sho_covariance_numpy(t, terms: Sequence[tuple]) -> np.ndarray:
    """``sho_covariance`` in numpy (celerite2's SHO terms): nothing compiled, for drawing light curves on CPUs whose JAX
    compilation is slow (studies 77 and 78 on the cluster: minutes per epoch count and set of modes)."""
    from ..stars.star_model import SHOMode, kernel_from_modes
    t = np.asarray(t, float)
    modes = [SHOMode(float(s), 1.0 / float(f), float(q)) for s, f, q in terms if s > 0]
    if not modes:
        return np.zeros((t.size, t.size))
    return kernel_from_modes(modes).get_value(np.abs(t[:, None] - t[None, :]))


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
        self._nll_value_and_grad = jax.jit(jax.value_and_grad(self._neg_log_likelihood))
        self._nll_hessian = jax.jit(jax.hessian(self._neg_log_likelihood))

    def vector(self, hold: dict) -> jnp.ndarray:
        """Every parameter's value from ``hold`` (missing noise: e = 1, j = 0; a missing LSP: an error)."""
        defaults = {"error_scale": 1.0, "jitter": 0.0}
        return jnp.array([float(hold.get(n, defaults.get(n, np.nan))) for n in self.names])

    def covariance(self, p, hold, sigma=None):
        """K at the fitted values p, the others from ``hold`` (a dict, or the vector of ``vector``); ``sigma`` the epoch
        errors if not ``sigma_obs``."""
        v = self.vector(hold) if isinstance(hold, dict) else jnp.asarray(hold, float)
        v = v.at[self._free_index].set(jnp.asarray(p, float))
        x = v[:5]
        s = self.sigma_obs if sigma is None else sigma
        K = template_covariance(self.t, x, self.template) + noise_covariance(s, v[5], v[6])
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

    def _neg_log_likelihood(self, p, h, y, sigma):
        """−log L of the light curve y, the mean profiled out (module docstring)."""
        K = self.covariance(p, h, sigma)
        L = jnp.linalg.cholesky(K)
        a = jax.scipy.linalg.solve_triangular(L, y, lower=True)
        b = jax.scipy.linalg.solve_triangular(L, jnp.ones_like(y), lower=True)
        r = a - (b @ a) / (b @ b) * b
        return 0.5 * r @ r + jnp.sum(jnp.log(jnp.diag(L))) + 0.5 * y.size * jnp.log(2 * jnp.pi)

    def fit_light_curve(self, y, hold: dict, starts, bounds=None, sigma=None, tol=1e-10, keep_all: bool = False) -> dict:
        """The maximum-likelihood fit of the light curve y from each start in ``starts`` (arrays of the free
        parameters), the best kept: {"p", "nll", "cov" (the inverse Hessian, NaN if singular), "mean", "converged",
        "starts_ok"} (module docstring); with ``keep_all``, also "all": every start's optimum as (p, −log L), so that a
        caller can compare the best solutions of different regions (study 78: an LSP-like and an oscillation-like ν_c)."""
        from scipy.optimize import minimize
        y = jnp.asarray(y, float)
        sig = jnp.asarray(self.sigma_obs if sigma is None else sigma, float)
        h = self.vector(hold)

        def fun(p):
            v, g = self._nll_value_and_grad(jnp.asarray(p), h, y, sig)
            v, g = float(v), np.asarray(g, float)
            if not (np.isfinite(v) and np.all(np.isfinite(g))):    # outside the model: a wall
                return 1e10, np.zeros_like(g)
            return v, g
        best, ok, every = None, 0, []
        for p0 in starts:
            res = minimize(fun, np.asarray(p0, float), jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"ftol": tol, "gtol": 1e-8, "maxiter": 2000})
            if res.fun < 1e9:
                ok += 1
                every.append((np.asarray(res.x), float(res.fun)))
                if best is None or res.fun < best.fun:
                    best = res
        if best is None:
            n = len(self.free)
            return {"p": np.full(n, np.nan), "nll": np.inf, "cov": np.full((n, n), np.nan), "mean": np.nan,
                    "converged": False, "starts_ok": 0, **({"all": []} if keep_all else {})}
        p = jnp.asarray(best.x)
        H = np.asarray(self._nll_hessian(p, h, y, sig))
        try:
            cov = np.linalg.inv(H) if np.all(np.isfinite(H)) else np.full(H.shape, np.nan)
        except np.linalg.LinAlgError:
            cov = np.full(H.shape, np.nan)
        L = np.linalg.cholesky(np.asarray(self.covariance(p, h, sig)))
        a = np.linalg.solve(L, np.asarray(y))
        b = np.linalg.solve(L, np.ones(y.size))
        out = {"p": np.asarray(best.x), "nll": float(best.fun), "cov": cov, "mean": float((b @ a) / (b @ b)),
               "converged": bool(best.success), "starts_ok": ok}
        if keep_all:
            out["all"] = every
        return out

    def _fisher_at(self, p, h):
        K = self.covariance(p, h)
        dK = jax.jacfwd(lambda q: self.covariance(q, h))(p)       # (n, n, k)
        A = jnp.einsum("ab,bck->ack", jnp.linalg.solve(K, jnp.eye(K.shape[0])), dK)   # K⁻¹ ∂_k K
        return 0.5 * jnp.einsum("abi,baj->ij", A, A)

    def fisher(self, p, hold: dict) -> np.ndarray:
        """F_ij = ½ tr(K⁻¹ ∂_i K K⁻¹ ∂_j K) in the fitted parameters at p (compiled once per instance)."""
        return np.asarray(self._fisher(jnp.asarray(p, float), self.vector(hold)))


@dataclass
class LightCurveFit:
    """``TemplateFit.fit_light_curve`` without JAX: the same model, likelihood and result, the covariance in numpy
    (celerite2's SHO terms of the template's modes, dense on the epochs), the gradient and the Hessian by finite
    differences. Nothing is compiled, so it costs the same on any CPU (on the cluster's CPU nodes a single JAX compilation
    of ``TemplateFit``'s likelihood took 6–12 minutes, 2026-11-27: study 77's tasks timed out compiling). For the few
    hundred epochs of a Gaia star a covariance takes ~0.5 ms. Parameters as ``TemplateFit``'s (``free``, held at
    ``hold``); the error scale is held at 1. With ``background`` (the extended template, study 97, lab notebook A66):
    the template's tied granulation term removed and two free background terms added, oscillators of quality 1/√2 at
    κ_k ν_c (``BACKGROUND_KAPPA``: granulation 0.295, envelope 1.30, model N's medians on the Kepler giants) with rms
    β_k A, log₁₀ β_k the parameters ``BACKGROUND``. Their quality ``background_q`` sets the profile: the SHO's power
    is ∝ 1/[x⁴ + x²(1/Q² − 2) + 1], x = 2πν/ω₀, so Q = 1/√2 (``HARVEY_Q``, the default) gives Harvey's 1/(1 + x⁴) and
    Q = 1/√3 (``KAROFF_Q``) Karoff's 1/(1 + x² + x⁴), with a ν⁻² stretch below the ν⁻⁴ tail (Huber et al. 2009)."""

    t: np.ndarray
    free: tuple = PARAMETERS
    lsp: bool = False
    background: bool = False
    background_q: float = HARVEY_Q

    def __post_init__(self):
        self.names = PARAMETERS + NOISE + (LSP if self.lsp else ()) + (BACKGROUND if self.background else ())
        unknown = [n for n in self.free if n not in self.names]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        self.t = np.asarray(self.t, float)
        self._tau = np.abs(self.t[:, None] - self.t[None, :])
        self._idx = np.array([self.names.index(n) for n in self.free], int)

    def vector(self, hold: dict) -> np.ndarray:
        defaults = {"error_scale": 1.0, "jitter": 0.0}
        return np.array([float(hold.get(n, defaults.get(n, np.nan))) for n in self.names])

    def covariance(self, p, h: np.ndarray, sigma) -> np.ndarray:
        """K at the fitted values p, the others from the vector h; raises ValueError outside the model."""
        from ..stars.solar_like import nested_template_modes
        from ..stars.star_model import SHOMode, kernel_from_modes
        v = h.copy()
        v[self._idx] = p
        nu_c, gamma, s, c, a = theta_of(v[:5])
        sig, nu0, q = nested_template_modes(nu_c, gamma, a, s, c, **({"gran_amp": 0.0} if self.background else {}))
        modes = [SHOMode(si, 1.0 / f, qq) for si, f, qq in zip(sig, nu0, q, strict=True) if si > 0]
        if self.lsp:
            modes.append(SHOMode(10 ** v[7], 1.0 / 10 ** v[8], 10 ** v[9]))
        if self.background:                  # the free background (study 97): its tied granulation term replaced
            b0 = len(PARAMETERS) + len(NOISE) + (len(LSP) if self.lsp else 0)
            for k, kappa in enumerate(BACKGROUND_KAPPA):
                modes.append(SHOMode(10 ** v[b0 + k] * a, 1.0 / (kappa * nu_c), self.background_q))
        K = kernel_from_modes(modes).get_value(self._tau) if modes else np.zeros_like(self._tau)
        return K + np.diag(v[5] ** 2 * np.asarray(sigma) ** 2 + v[6] ** 2)

    def neg_log_likelihood(self, p, h, y, sigma) -> float:
        """−log L of y, the mean profiled out (module docstring); 1e10 outside the model (a wall)."""
        try:
            L = np.linalg.cholesky(self.covariance(np.asarray(p, float), h, sigma))
        except (ValueError, np.linalg.LinAlgError):
            return 1e10
        a = np.linalg.solve(L, y)
        b = np.linalg.solve(L, np.ones_like(y))
        r = a - (b @ a) / (b @ b) * b
        v = 0.5 * r @ r + np.sum(np.log(np.diag(L))) + 0.5 * y.size * np.log(2 * np.pi)
        return float(v) if np.isfinite(v) else 1e10

    def _hessian(self, p, h, y, sigma, step: float = 1e-4) -> np.ndarray:
        n = p.size
        H = np.empty((n, n))
        f0 = self.neg_log_likelihood(p, h, y, sigma)
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    e = np.zeros(n)
                    e[i] = step
                    H[i, i] = (self.neg_log_likelihood(p + e, h, y, sigma) - 2 * f0
                               + self.neg_log_likelihood(p - e, h, y, sigma)) / step**2
                else:
                    ei, ej = np.zeros(n), np.zeros(n)
                    ei[i], ej[j] = step, step
                    H[i, j] = H[j, i] = (self.neg_log_likelihood(p + ei + ej, h, y, sigma)
                                         - self.neg_log_likelihood(p + ei - ej, h, y, sigma)
                                         - self.neg_log_likelihood(p - ei + ej, h, y, sigma)
                                         + self.neg_log_likelihood(p - ei - ej, h, y, sigma)) / (4 * step**2)
        return H

    def fit_light_curve(self, y, hold: dict, starts, bounds=None, sigma=None, tol=1e-10, keep_all: bool = False) -> dict:
        """As ``TemplateFit.fit_light_curve`` (the same result's keys)."""
        from scipy.optimize import minimize
        y = np.asarray(y, float)
        sig = np.ones(y.size) if sigma is None else np.asarray(sigma, float)
        h = self.vector(hold)
        best, ok, every = None, 0, []
        for p0 in starts:
            res = minimize(self.neg_log_likelihood, np.asarray(p0, float), args=(h, y, sig), method="L-BFGS-B",
                           bounds=bounds, options={"ftol": tol, "gtol": 1e-7, "maxiter": 2000, "eps": 1e-7})
            if res.fun < 1e9:
                ok += 1
                every.append((np.asarray(res.x), float(res.fun)))
                if best is None or res.fun < best.fun:
                    best = res
        n = len(self.free)
        if best is None:
            return {"p": np.full(n, np.nan), "nll": np.inf, "cov": np.full((n, n), np.nan), "mean": np.nan,
                    "converged": False, "starts_ok": 0, **({"all": []} if keep_all else {})}
        p = np.asarray(best.x)
        H = self._hessian(p, h, y, sig)
        try:
            cov = np.linalg.inv(H) if np.all(np.isfinite(H)) else np.full(H.shape, np.nan)
        except np.linalg.LinAlgError:
            cov = np.full(H.shape, np.nan)
        L = np.linalg.cholesky(self.covariance(p, h, sig))
        a = np.linalg.solve(L, y)
        b = np.linalg.solve(L, np.ones(y.size))
        out = {"p": p, "nll": float(best.fun), "cov": cov, "mean": float((b @ a) / (b @ b)),
               "converged": bool(best.success), "starts_ok": ok}
        if keep_all:
            out["all"] = every
        return out
