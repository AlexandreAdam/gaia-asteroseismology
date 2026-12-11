"""The signal of each class the evidences compare: its kernel as a function of its parameters (M5 D10).

The model's classes are those of ``simulation.waveforms.CLASSES`` (the model and the code,
Chapter B2); each gives the covariance K_θ of the G-band signal, which enters one star's likelihood as

    y ~ N(0, R K_θ Rᵀ + D + X Λ Xᵀ)

(``multiband``, ``marginal_likelihood``, ``noise_models``). This module only builds the kernels; the
physics they encode is written once in ``stars/`` (the mode's (ν, Γ) → (ν₀, Q) in
``stars.star_model.pole_to_sho``, the solar-like mode list in ``stars.solar_like.template_modes``), which
the simulator (``simulation.waveforms``, celerite2) uses too. Every kernel is linear in σ², the
amplitude the evidence integrates by Laplace. Kernels are tinygp quasiseparable terms and every
function here is JAX (``jit``, ``vmap``, ``grad``); ``valid`` is for building grids (numpy).

* **constant**: no signal, K = 0; no parameters.
* **mode**: one mode of rms σ, oscillation frequency ν ≥ 0 and linewidth Γ ≥ 0 (its poles,
  s = −πΓ ± 2πiν),

      k(τ) = σ² e^{−πΓ|τ|} [cos 2πντ + (Γ/2ν) sin 2πν|τ|],

  the SHO with ν₀ = √(ν² + Γ²/4) and Q = ν₀/Γ (tinygp's quasiseparable ``SHO``, exact at Q = ½,
  the red-noise edge ν = 0). The coherent edge Γ = 0 is taken at Γ = Γ_coh = 10⁻¹² d⁻¹, a lifetime of
  3×10¹¹ d: indistinguishable from σ² cos 2πντ over any baseline, and one code path under ``jit``.
* **solar_like**: the template of ``stars.solar_like``: radial modes at νmax + j c Δν_SR(νmax),
  j = −n…n, with rms σ (central) and r_side σ, a shared quality factor Q, and granulation
  (Q = 1/√2, knee b₁(νmax), rms r_gran σ). It is parametrised by the central mode's linewidth
  Γ = νmax / Q, so that its prior reads in the same units as the one-mode class; with a shared Q the
  side modes' linewidths scale with their frequencies, exactly as the simulator draws them.
* **nested_template_lsp**: the nested template plus an LSP's SHO term (σ_L, ν_L, Q_L), T1.13's one model (an LSP in every star, 2026-11-24).
* **nested_template** (not one of the classes the evidences compare; the amortized design, lab notebook
  A18): θ = (ν_c, Γ, s, c) with σ the *total* rms A, the terms of ``stars.solar_like.nested_template_modes``:
  a central mode of natural frequency ν_c and linewidth Γ, side modes and granulation grown by the shape
  s ∈ [0, 1]. s = 0 is the one-mode kernel at ν = √(ν_c² − Γ²/4); s = 1 the solar-like kernel at
  νmax = ν_c with central rms A / √(1 + 2 r_side² + r_gran²). Every term is kept at every s (zero
  amplitudes), so the kernel has one structure under ``jit``; side-mode frequencies are floored at Γ_coh,
  harmless where their amplitude is 0 and excluded by ``valid`` where it is not.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``sigma``           σ           rms of the (central) mode [relative flux]
``frequency``       ν           oscillation frequency of the one mode [d⁻¹]
``linewidth``       Γ           linewidth (FWHM of the line) [d⁻¹]; lifetime 1/(πΓ)
``numax``           νmax        frequency of maximum power [d⁻¹]
``dnu_factor``      c           Δν / Δν_SR(νmax)
``variance_per_sigma2``  k(0)/σ²  total variance of the signal per σ²
``ratio``           r_b         band ratios of the signal (G, BP, RP)
``COHERENT_LINEWIDTH``  Γ_coh   the linewidth that stands for Γ = 0 [d⁻¹]
``shape``           s           the nested template's shape, 0 (one mode) … 1 (solar-like)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B2, "One mode"; Appendix BD, "The classes the model compares"; Chapter B4, "JAX".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from tinygp.kernels import quasisep

from ..stars.solar_like import large_separation, nested_template_modes, template_modes
from ..stars.star_model import pole_to_sho
from .marginal_likelihood import DiagonalSolver, Solver
from .multiband import MultibandSolver, transit_index

COHERENT_LINEWIDTH = 1e-12


def sho_term(sigma, natural_frequency, Q):
    """tinygp's SHO term from (σ, ν₀, Q)."""
    return quasisep.SHO(omega=2 * jnp.pi * natural_frequency, quality=Q, sigma=sigma)


def kernel_values(kernel, tau):
    """k(τ) of a tinygp kernel at lags τ ≥ 0 (for checks and figures)."""
    tau = jnp.atleast_1d(jnp.asarray(tau, float))
    return kernel(jnp.zeros(1), tau)[0]


def mode_kernel(sigma, frequency, linewidth):
    """The kernel of one mode (σ, ν, Γ), the coherent edge at Γ_coh (module docstring)."""
    gamma = jnp.maximum(jnp.asarray(linewidth, float), COHERENT_LINEWIDTH)
    return sho_term(sigma, *pole_to_sho(jnp.asarray(frequency, float), gamma))


def _valid_mode(frequency, linewidth) -> bool:
    return bool(frequency >= 0 and linewidth >= 0 and not frequency == linewidth == 0)


@dataclass(frozen=True)
class Constant:
    """No signal."""

    name: str = "constant"
    parameters: tuple = ()
    variance_per_sigma2: float = 0.0

    def kernel(self, theta=(), sigma: float = 0.0):
        return None

    def valid(self, theta=()) -> bool:
        return True


@dataclass(frozen=True)
class OneMode:
    """One mode, θ = (ν, Γ)."""

    name: str = "mode"
    parameters: tuple = ("frequency", "linewidth")
    variance_per_sigma2: float = 1.0

    def kernel(self, theta, sigma):
        frequency, linewidth = theta
        return mode_kernel(sigma, frequency, linewidth)

    def valid(self, theta) -> bool:
        return _valid_mode(*theta)


@dataclass(frozen=True)
class SolarLike:
    """The solar-like template, θ = (νmax, c, Γ) with Γ the central mode's linewidth."""

    side_amp: float = 0.7
    gran_amp: float = 0.5
    n_side: int = 1
    name: str = "solar_like"
    parameters: tuple = ("numax", "dnu_factor", "linewidth")

    @property
    def variance_per_sigma2(self) -> float:
        return 1.0 + 2 * self.n_side * self.side_amp**2 + self.gran_amp**2

    def kernel(self, theta, sigma):
        numax, dnu_factor, linewidth = theta
        terms = [sho_term(s, nu0, q) for s, nu0, q in
                 zip(*template_modes(numax, sigma, numax / linewidth, self.side_amp, self.gran_amp,
                                     self.n_side, dnu_factor), strict=True)]
        k = terms[0]
        for t in terms[1:]:
            k = k + t
        return k

    def valid(self, theta) -> bool:
        """Positive parameters, and every mode at a positive frequency."""
        numax, dnu_factor, linewidth = theta
        return bool(numax > 0 and dnu_factor > 0 and linewidth > 0
                    and numax - self.n_side * dnu_factor * large_separation(numax) > 0)


@dataclass(frozen=True)
class NestedTemplate:
    """The nested template, θ = (ν_c, Γ, s, c), σ its total rms A (module docstring)."""

    side_amp: float = 0.7
    gran_amp: float = 0.5
    n_side: int = 1
    name: str = "nested_template"
    parameters: tuple = ("frequency", "linewidth", "shape", "dnu_factor")
    variance_per_sigma2: float = 1.0

    def kernel(self, theta, sigma):
        nu_c, linewidth, shape, dnu_factor = (jnp.asarray(x, float) for x in theta)
        gamma = jnp.maximum(linewidth, COHERENT_LINEWIDTH)
        sig, nu0, q = nested_template_modes(nu_c, gamma, sigma, shape, dnu_factor, self.side_amp,
                                            self.gran_amp, self.n_side)
        terms = [sho_term(s, jnp.maximum(f, COHERENT_LINEWIDTH), qq) for s, f, qq in
                 zip(sig, nu0, q, strict=True)]
        k = terms[0]
        for t in terms[1:]:
            k = k + t
        return k

    def valid(self, theta) -> bool:
        """Γ > 0, ν_c ≥ Γ/2 (Q ≥ ½), 0 ≤ s ≤ 1, c > 0; and every side mode at a positive frequency if s > 0."""
        nu_c, linewidth, shape, dnu_factor = theta
        if not (linewidth > 0 and nu_c >= linewidth / 2 and 0 <= shape <= 1 and dnu_factor > 0):
            return False
        return bool(shape == 0 or nu_c - self.n_side * dnu_factor * large_separation(nu_c) > 0)


@dataclass(frozen=True)
class NestedTemplateLSP(NestedTemplate):
    """The nested template plus a long secondary period: θ = (ν_c, Γ, s, c, σ_L, ν_L, Q_L), σ the template's total rms
    A; the LSP an SHO term of rms σ_L, natural frequency ν_L and quality Q_L, not scaled by A (T1.13's one model;
    lab notebook A45)."""

    name: str = "nested_template_lsp"
    parameters: tuple = ("frequency", "linewidth", "shape", "dnu_factor", "lsp_sigma", "lsp_frequency", "lsp_quality")

    def kernel(self, theta, sigma):
        lsp_sigma, lsp_nu, lsp_q = (jnp.asarray(x, float) for x in theta[4:7])
        return (super().kernel(theta[:4], sigma)
                + sho_term(lsp_sigma, jnp.maximum(lsp_nu, COHERENT_LINEWIDTH), lsp_q))


MODELS = {m.name: m for m in (Constant(), OneMode(), SolarLike())}
"""The classes the evidences compare (the simulator's ``CLASSES``); the nested template is not one of them."""


def solver_factory(model, theta, sigma, t, band,
                   ratio=(1.0, 1.0, 1.0), noise_kernel=None, inputs=None) -> Callable[..., Solver]:
    """``(variance, scale) ↦ Solver`` of the class's signal plus a diagonal noise, for ``star_likelihood.fit_noise``:
    the multiband covariance R K_θ Rᵀ + diag(variance), or white noise for the constant class. ``t``
    and ``band`` are per-star constants; θ, σ and the variance may be traced. With ``noise_kernel`` (``scale ↦`` the
    instrument's correlated noise λ C_corr, v5, or None; ``multiband``) and its ``inputs``, K_θ + λ C_corr in place of
    K_θ, and λ C_corr alone for the constant class; ``scale`` is λ (the per-star scale mixture's node, 1 by default)."""
    kernel = model.kernel(theta, sigma)
    if kernel is None and noise_kernel is None:
        return DiagonalSolver
    t = np.asarray(t, float)
    band = np.asarray(band, np.int64)
    times, transit = transit_index(t)

    def make(variance, scale=1.0):
        corr = None if noise_kernel is None else noise_kernel(scale)
        if kernel is None and corr is None:
            return DiagonalSolver(variance)
        return MultibandSolver(kernel, t, band, jnp.sqrt(variance), ratio, transit=transit, times=times,
                               noise_kernel=corr, inputs=inputs)

    return make
