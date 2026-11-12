"""What every model of a variable star provides: its kernel, as parameters and as an object.

Every star model in this package is a stationary Gaussian process whose covariance is a sum of
stochastically driven, damped simple harmonic oscillators (SHO), one per mode plus background
terms such as granulation. Mode m has rms amplitude σ_m, undamped period ρ_m = 2π / ω_m, and
quality factor Q_m. Its autocovariance is the celerite2 ``SHOTerm(sigma=σ_m, rho=ρ_m, Q=Q_m)``,
and the star's kernel is

    k(τ) = Σ_m k_SHO(τ; σ_m, ρ_m, Q_m),      k(0) = Σ_m σ_m².

The one-sided PSD in cycles per day follows from ``conventions.one_sided_psd``.

A mode is equally described by its poles s = −πΓ ± 2πiν: the frequency ν at which it oscillates
and its linewidth Γ (FWHM of its Lorentzian line; lifetime 1/πΓ), with (the model and the code, Chapter B2)

    ν₀ = 1/ρ = √(ν² + Γ²/4),      Q = ν₀ / Γ = √((ν/Γ)² + ¼),

so that underdamped and critically damped modes (Q ≥ ½) are the quadrant ν ≥ 0, Γ > 0.
``pole_to_sho`` is that conversion, written once in plain arithmetic so the simulator's celerite2
kernels (``SHOMode.from_pole``) and the likelihood's JAX kernels (``star_inference.signal_models``)
share it, as they share ``solar_like.template_modes``.

Where the signal code lives
---------------------------
* ``stars/`` (here): what a star's signal is, as parameters (``SHOMode``, the solar-like template), with
  celerite2 kernels for the numpy side.
* ``simulation/waveforms.py``: how the simulator draws a light curve of each class (celerite2).
* ``star_inference/signal_models.py``: the kernels the likelihood evaluates (tinygp, JAX).
The physics (the mode parametrisation, the template's mode list) is written once, here; each backend
only builds its own kernel terms from it.

Why parameters as well as a kernel object
-----------------------------------------
``kernel()`` returns a ready-built celerite2 kernel for the NumPy pipeline.
``kernel_terms()`` returns the same kernel as plain numbers: a tuple of :class:`SHOMode`. Another
backend (``celerite2.jax``, ``tinygp``) can rebuild the kernel from those, and a simulator can
write them to a truth table (the JAX and SBI forward constraints in the M1 design). ``kernel_from_modes``
builds the celerite2 kernel from the modes, so the two views cannot drift apart.

Symbols
-------
================  ========  =======================================================
code              math      meaning
================  ========  =======================================================
``sigma``         σ_m       rms amplitude of mode m (units of the light curve)
``period``        ρ_m       undamped period 2π/ω_m of mode m [d]
``Q``             Q_m       quality factor; the mode lifetime is Q_m ρ_m / π [d]
``frequency``     ν₀,m      natural frequency 1/ρ_m [d⁻¹]
``oscillation_frequency``  ν    frequency of the poles, √(ν₀² − Γ²/4) [d⁻¹]
``linewidth``     Γ         ν₀/Q, the FWHM of the mode's line [d⁻¹]
``natural_frequency``  ν₀   1/ρ, returned by ``pole_to_sho`` [d⁻¹]
``kernel``        k(τ)      autocovariance, a celerite2 term
``params``        θ         the model's own parameters (for truth tables)
================  ========  =======================================================

Reference: the model and the code (notes/model), Chapter B2, "One mode".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
from celerite2 import terms

from ..conventions import one_sided_psd

GRANULATION_Q = 1.0 / np.sqrt(2.0)
"""Q of a Harvey-like granulation background (critically damped, PSD ∝ ν⁻⁴ at high ν)."""

CRITICAL_DAMPING_EPS = 1e-9
"""celerite2's ``SHOTerm`` treats |Q − ½| < eps as critically damped through a small perturbation; its
default 1e-5 leaves a kernel error of ~5e-6 σ² at Q = ½ (the red-noise edge, ν = 0), 1e-9 one of
~5e-10, with the same results away from Q = ½."""


@dataclass(frozen=True)
class SHOMode:
    """One stochastically driven damped oscillator: rms ``sigma``, period ``period`` [d], ``Q``."""

    sigma: float
    period: float
    Q: float

    def __post_init__(self):
        for name in ("sigma", "period", "Q"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (self.sigma >= 0 and self.period > 0 and self.Q > 0):
            raise ValueError(f"need sigma ≥ 0, period > 0, Q > 0; got {self}")

    @property
    def frequency(self) -> float:
        """1/ρ [d⁻¹]."""
        return 1.0 / self.period

    @property
    def lifetime(self) -> float:
        """Amplitude e-folding time Q ρ / π = 1/(πΓ) [d]."""
        return self.Q * self.period / np.pi

    @property
    def linewidth(self) -> float:
        """Γ = ν₀ / Q [d⁻¹]."""
        return self.frequency / self.Q

    @property
    def oscillation_frequency(self) -> float:
        """ν = √(ν₀² − Γ²/4) [d⁻¹]; 0 for a critically damped mode."""
        return float(np.sqrt(max(self.frequency**2 - self.linewidth**2 / 4, 0.0)))

    @classmethod
    def from_pole(cls, sigma: float, frequency: float, linewidth: float) -> SHOMode:
        """The mode with rms σ, oscillation frequency ν ≥ 0 and linewidth Γ > 0."""
        if not (frequency >= 0 and linewidth > 0):
            raise ValueError(f"need ν ≥ 0 and Γ > 0, got ν={frequency}, Γ={linewidth}")
        nu0, q = pole_to_sho(float(frequency), float(linewidth))
        return cls(sigma, 1.0 / nu0, q)

    def term(self):
        """The celerite2 ``SHOTerm`` for this mode."""
        return terms.SHOTerm(sigma=self.sigma, rho=self.period, Q=self.Q, eps=CRITICAL_DAMPING_EPS)


def pole_to_sho(frequency, linewidth):
    """(ν₀, Q) of the mode with oscillation frequency ν and linewidth Γ > 0 (module docstring).

    Plain arithmetic, so numpy and JAX arrays both work."""
    natural_frequency = (frequency**2 + linewidth**2 / 4) ** 0.5
    return natural_frequency, natural_frequency / linewidth


def kernel_from_modes(modes: Sequence[SHOMode]):
    """Sum of the modes' celerite2 SHO terms, in order."""
    if not modes:
        raise ValueError("a kernel needs at least one mode")
    k = modes[0].term()
    for m in modes[1:]:
        k = k + m.term()
    return k


def modes_as_arrays(modes: Sequence[SHOMode]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(σ, ρ, Q) as three arrays: the form a vectorised backend consumes."""
    return (np.array([m.sigma for m in modes]), np.array([m.period for m in modes]),
            np.array([m.Q for m in modes]))


@runtime_checkable
class StarModel(Protocol):
    """A variable star as a sum of SHO modes. See the module docstring."""

    def kernel_terms(self) -> tuple[SHOMode, ...]:
        """The kernel as backend-neutral parameters."""
        ...

    def kernel(self):
        """The celerite2 kernel, equal to ``kernel_from_modes(self.kernel_terms())``."""
        ...

    def psd(self, f) -> np.ndarray:
        """One-sided PSD in cycles per day at frequencies ``f`` [d⁻¹]."""
        ...

    @property
    def params(self) -> dict[str, Any]:
        """The model's own parameters (what a truth table records)."""
        ...


def psd_of(model: StarModel, f) -> np.ndarray:
    """One-sided PSD of any ``StarModel``, from its kernel."""
    return one_sided_psd(model.kernel(), f)
