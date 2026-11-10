"""The signal of each class the evidences compare: its kernel as a function of its parameters (M5 D10).

The model's classes are those of ``simulation.waveforms.CLASSES`` (notes/evidence.tex, "The space of
models"); each gives the covariance K_θ of the G-band signal, which enters one star's likelihood as

    y ~ N(0, R K_θ Rᵀ + D + X Λ Xᵀ)

(``multiband``, ``marginal_likelihood``, ``noise_models``). Every kernel is linear in σ², the
amplitude the evidence integrates by Laplace.

* **constant**: no signal, K = 0; no parameters.
* **mode**: one mode of rms σ, oscillation frequency ν ≥ 0 and linewidth Γ ≥ 0 (its poles,
  s = −πΓ ± 2πiν),

      k(τ) = σ² e^{−πΓ|τ|} [cos 2πντ + (Γ/2ν) sin 2πν|τ|],

  the SHO with ν₀ = √(ν² + Γ²/4) and Q = ν₀/Γ for Γ > 0, and σ² cos 2πντ (celerite's
  ``ComplexTerm`` with c = 0) on the coherent edge Γ = 0; ν = 0 is critically damped red noise.
* **solar_like**: the template of ``stars.solar_like``: radial modes at νmax + j c Δν_SR(νmax),
  j = −n…n, with rms σ (central) and r_side σ, a shared quality factor Q, and granulation
  (Q = 1/√2, knee b₁(νmax), rms r_gran σ). It is parametrised by the central mode's linewidth
  Γ = νmax / Q, so that its prior reads in the same units as the one-mode class; with a shared Q the
  side modes' linewidths scale with their frequencies, exactly as the simulator draws them.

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
==================  ==========  ===============================================================

Reference: notes/likelihood.tex, section "Signal models"; notes/evidence.tex, "The classes".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from celerite2 import terms

from ..stars.solar_like import large_separation, solar_like_kernel
from ..stars.star_model import SHOMode
from .marginal_likelihood import DiagonalSolver, Solver
from .multiband import MultibandSolver


def mode_kernel(sigma: float, frequency: float, linewidth: float):
    """The celerite kernel of one mode (σ, ν, Γ), exact on both edges (module docstring)."""
    if not (sigma >= 0 and frequency >= 0 and linewidth >= 0) or frequency == linewidth == 0:
        raise ValueError(f"need σ, ν, Γ ≥ 0 and not ν = Γ = 0; got {sigma}, {frequency}, {linewidth}")
    if linewidth == 0:
        return terms.ComplexTerm(a=sigma**2, b=0.0, c=0.0, d=2 * np.pi * frequency)
    return SHOMode.from_pole(sigma, frequency, linewidth).term()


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

    def kernel(self, theta, sigma: float):
        frequency, linewidth = theta
        return mode_kernel(sigma, frequency, linewidth)

    def valid(self, theta) -> bool:
        frequency, linewidth = theta
        return frequency >= 0 and linewidth >= 0 and not frequency == linewidth == 0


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

    def kernel(self, theta, sigma: float):
        numax, dnu_factor, linewidth = theta
        if not self.valid(theta):
            raise ValueError(f"invalid solar-like parameters {theta}")
        return solar_like_kernel(numax, sigma, numax / linewidth, side_amp=self.side_amp,
                                 gran_amp=self.gran_amp, n_side=self.n_side,
                                 dnu_factor=dnu_factor)

    def valid(self, theta) -> bool:
        """Positive parameters, and every mode at a positive frequency."""
        numax, dnu_factor, linewidth = theta
        return (numax > 0 and dnu_factor > 0 and linewidth > 0
                and numax - self.n_side * dnu_factor * large_separation(numax) > 0)


MODELS = {m.name: m for m in (Constant(), OneMode(), SolarLike())}
"""The model's classes by name, the names of ``simulation.waveforms.CLASSES``."""


def solver_factory(model, theta, sigma: float, t, band,
                   ratio=(1.0, 1.0, 1.0)) -> Callable[[np.ndarray], Solver]:
    """``variance ↦ Solver`` of the class's signal plus a diagonal noise, for ``noise_models.fit_noise``:
    the multiband covariance R K_θ Rᵀ + diag(variance), or white noise for the constant class."""
    kernel = model.kernel(theta, sigma)
    if kernel is None:
        return DiagonalSolver
    t = np.asarray(t, float)
    band = np.asarray(band, np.int64)
    return lambda variance: MultibandSolver(kernel, t, band, np.sqrt(variance), ratio)
