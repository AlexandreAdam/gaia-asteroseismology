"""The hierarchical model linking νmax and Δν of many stars to their mass, luminosity and temperature.

Per star n, in log10 units relative to the Sun:

    latent physics      x_n = (m, l, τ) = (log M/M☉, log L/L☉, log T/T☉)
    population          m ~ N(μ_M, σ_M²);   l, τ broad (Gaia constrains them)
    scaling relations   y_n = (log νmax, log Δν) = A x_n + b₀ + f + e,      e ~ N(0, diag s²)
                        A = [[1, −1, 3.5], [0.5, −0.75, 3]],  b₀ = (log νmax,☉, log Δν,☉)
    Gaia                L_obs = l + N(0, σ_L²)  (an outlier with probability η: N(0, σ_L² + σ_out²))
                        T_obs = τ + N(0, σ_T²)
    anchors (a few %)   M_obs = m + N(0, σ_A²)
    light curve         the likelihood of y_n, a mixture of Gaussian components
                        (``likelihood_compression``)

The hyperparameters are ψ = (μ_M, σ_M, f_ν, f_Δν, s_ν, s_Δν, η), with a weak N(0, F_PRIOR²)
prior on f. Everything below the light-curve likelihood is linear-Gaussian, so the per-star
marginal likelihood and the EM expectations are closed-form sums over components
(``expectation_maximization``).

Without anchors, the likelihood is invariant along (μ_M + d, f_ν − d, f_Δν − d/2):
``DEGENERATE_DIRECTION``. Optimisers work in the unconstrained θ = (μ_M, log σ_M, f, log s,
logit η) (``to_theta``, ``from_theta``).

Symbols
-------
=====================  ==========  ============================================================
code                   math        meaning
=====================  ==========  ============================================================
``m``, ``l``, ``tau``  m, l, τ     log10 M/M☉, L/L☉, Teff/T☉ of a star
``A``, ``B0``          A, b₀       scaling-relation matrix and solar offsets
``mu_M``, ``sig_M``    μ_M, σ_M    population mean and scatter of m
``f``                  f           offsets of the two scaling relations [dex]
``s``                  s           intrinsic scatter of the two relations [dex]
``eta``                η           fraction of luminosity outliers
``SIG_L``, ``SIG_T``   σ_L, σ_T    Gaia errors on l and τ [dex]
``SIG_OUT``            σ_out       extra scatter of outliers [dex]
``SIG_A``              σ_A         error of the mass anchors [dex]
``BROAD``              —           width of the broad priors on l and τ [dex]
``F_PRIOR``            —           width of the N(0, F_PRIOR²) prior on f [dex]
``S_FLOOR``            —           floor on s [dex]
``theta``              θ           unconstrained (μ_M, log σ_M, f, log s, logit η)
=====================  ==========  ============================================================

Reference: LaTeX math reference, section "Population inference" (to be written in M6).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..conventions import per_day_to_microhertz
from ..physics.scaling_relations import LOG_DNU_SUN, LOG_NUMAX_SUN, LOG_TEFF_SUN

A = np.array([[1.0, -1.0, 3.5], [0.5, -0.75, 3.0]])


B0 = np.array([LOG_NUMAX_SUN, LOG_DNU_SUN])


SIG_L, SIG_OUT, SIG_T, SIG_A = 0.08, 0.5, 0.0085, 0.04


BROAD = 10.0


F_PRIOR = 0.1          # weak N(0, 0.1^2) prior on the scaling offsets (MAP-EM)


S_FLOOR = 0.003        # floor on the intrinsic scatters, which Gaia-quality L barely constrains


@dataclass
class Hyperparameters:
    mu_M: float
    sig_M: float
    f: np.ndarray      # (2,)
    s: np.ndarray      # (2,)
    eta: float

    def vec(self):
        return np.array([self.mu_M, self.sig_M, *self.f, *self.s, self.eta])

    @staticmethod
    def from_vec(v):
        return Hyperparameters(v[0], v[1], np.array(v[2:4]), np.array(v[4:6]), v[6])


HYPERPARAMETER_LABELS = [r"$\mu_M$", r"$\sigma_M$", r"$f_\nu$", r"$f_{\Delta\nu}$", r"$s_\nu$", r"$s_{\Delta\nu}$", r"$\eta$"]


def simulate_physics(stars, rng, f_true=(0.05, -0.02), s_true=(0.015, 0.008), eta=0.05, anchor_frac=0.02):
    """Give each toy star physical parameters consistent with the hierarchical model.

    The light curves fix y = (log nu_max, log Dnu). Eliminating l from the two scaling relations
    leaves one constraint  w = y2 - 0.75 y1 - 0.375 tau - const = -0.25 m - 0.75 e1 + e2.
    We draw (m, e1, e2) from the model prior m ~ N(mu_M, sig_M^2), e ~ N(0, s^2) conditioned on
    that constraint (exact Gaussian conditioning), with mu_M and sig_M set so the model reproduces
    the observed distribution of w. Then l follows from the nu_max relation. The sample is
    therefore an exact draw of the generative model given the light curves.
    """
    nu = np.array([r["numax"] for r in stars])
    dnu = np.array([r["dnu"] for r in stars])
    N = nu.size
    y = np.stack([np.log10(nu), np.log10(dnu)], 1)
    logT = np.log10(4100.0) + 0.06 * np.log10(per_day_to_microhertz(nu)) + rng.normal(0, 0.006, N)
    tau = logT - LOG_TEFF_SUN
    f1, f2 = f_true
    s1, s2 = s_true
    w = (y[:, 1] - B0[1] - f2 - 3 * tau) - 0.75 * (y[:, 0] - B0[0] - f1 - 3.5 * tau)
    mu_M = -4 * w.mean()
    sig_M = np.sqrt(max((w.var() - 0.5625 * s1**2 - s2**2) / 0.0625, 1e-4))
    a = np.array([-0.25, -0.75, 1.0])
    Sig = np.diag([sig_M**2, s1**2, s2**2])
    v = np.stack([rng.normal(mu_M, sig_M, N), rng.normal(0, s1, N), rng.normal(0, s2, N)], 1)
    gain = Sig @ a / (a @ Sig @ a)
    v = v + np.outer(w - v @ a, gain)
    m, eps = v[:, 0], v[:, 1:]
    l = m + 3.5 * tau + B0[0] + f1 + eps[:, 0] - y[:, 0]
    out = rng.random(N) < eta
    L_obs = l + rng.normal(0, SIG_L, N) + out * rng.normal(0, SIG_OUT, N)
    T_obs = tau + rng.normal(0, SIG_T, N)
    anchor = rng.random(N) < anchor_frac
    M_obs = np.where(anchor, m + rng.normal(0, SIG_A, N), np.nan)
    truth = Hyperparameters(mu_M, sig_M, np.array(f_true, float), np.array(s_true, float), eta)
    phys = dict(m=m, l=l, tau=tau, eps=eps, out=out, L_obs=L_obs, T_obs=T_obs, anchor=anchor,
                M_obs=M_obs, logy=y)
    return phys, truth


def to_theta(psi):
    """Unconstrained parametrisation used for acceleration and optimisation."""
    return np.array([psi.mu_M, np.log(psi.sig_M), *psi.f, *np.log(psi.s), np.log(psi.eta / (1 - psi.eta))])


def from_theta(th):
    return Hyperparameters(th[0], np.exp(th[1]), np.array(th[2:4]), np.exp(th[4:6]), 1 / (1 + np.exp(-th[6])))


def log_posterior(psi, logL):
    """log L + log prior on psi (the weak N(0, F_PRIOR^2) on f used by the MAP M-step)."""
    return logL - 0.5 * np.sum(psi.f**2) / F_PRIOR**2


DEGENERATE_DIRECTION = np.array([1.0, 0.0, -1.0, -0.5, 0.0, 0.0, 0.0])   # (mu_M, sig_M, f_nu, f_dnu, ...) direction


def shift_along_degeneracy(psi, delta):
    return Hyperparameters.from_vec(psi.vec() + delta * DEGENERATE_DIRECTION)


# same constraints as the EM M-step: scatters floored at S_FLOOR, sigma_M >= 0.005
BOUNDS_LO = np.array([-np.inf, np.log(0.005), -np.inf, -np.inf, np.log(S_FLOOR), np.log(S_FLOOR), -np.inf])


THETA_BOUNDS = [(None if np.isinf(lo) else lo, None) for lo in BOUNDS_LO]


def reference_hyperparameters(kind, truth=None):
    """Reference priors expressed in the same model."""
    if kind == "naive":     # M = 1.2 Msun, exact scaling relations, ~0.1 dex, no outliers
        return Hyperparameters(np.log10(1.2), 0.03, np.zeros(2), np.array([0.05, 0.05]), 1e-6)
    if kind == "flat":      # effectively no prior on (nu_max, Dnu)
        return Hyperparameters(0.0, 3.0, np.zeros(2), np.array([3.0, 3.0]), 1e-6)
    if kind == "oracle":
        return truth
    raise ValueError(kind)
