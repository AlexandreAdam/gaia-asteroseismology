"""The signal a star makes, by variability class, in every band (design M4, D2).

Every class implements the :class:`Signal` protocol: ``draw(t, band, rng)`` returns the signal at
the rows (t_i, b_i) in relative flux, and ``truth()`` returns the parameters a truth table records.
The G-band signal is s(t); band b sees it scaled by the band ratio r_b,

    y_i = r_{b_i} · s(t_i),        r = (r_G, r_BP, r_RP), r_G = 1,

so the rows of one transit (same t, three bands) are exactly proportional. Pulsations are larger in
BP than in RP; instrumental signals (``systematics``) have their own ratios, which is what makes the
colour channels a discriminant.

Classes
-------
The model's classes (``CLASSES``; the model and the code, Chapter B2; design M5 D10):

=================  =========================================================================
class              s(t)
=================  =========================================================================
``solar_like``     Gaussian process: radial modes at νmax + kΔν and granulation
                   (``stars.solar_like.SolarLikeStar``); stochastic, Q ~ 5–100
``mode``           one mode of rms σ, oscillation frequency ν ≥ 0 and linewidth Γ ≥ 0:
                   k(τ) = σ² e^{−πΓ|τ|} [cos 2πντ + (Γ/2ν) sin 2πν|τ|]; Γ = 0 is a coherent
                   sinusoid of random (Rayleigh) amplitude, ν = 0 red noise (critically damped)
``constant``       0
=================  =========================================================================

Kept only to test the model under misspecification (``MISSPECIFIED_CLASSES``):

=================  =========================================================================
``sinusoid``       Σ_k A_k sin(2π ν_k t + φ_k), up to three coherent components
``long_period``    one low-Q SHO (red noise) of rms σ, period ρ, plus an optional coherent
                   A sin(2π ν t + φ) (a long secondary period)
=================  =========================================================================

Not a class, the signal of the amortized design (lab notebook A18; ``NestedTemplateSignal``):

=====================  =====================================================================
``nested_template``    the nested template of ``stars.solar_like``: a central mode (ν_c, Γ) whose
                       side modes and granulation grow with the shape s ∈ [0, 1], total rms A;
                       s = 0 is the ``mode`` class at ν = √(ν_c² − Γ²/4), s = 1 ``solar_like``
=====================  =====================================================================

GP classes are exact draws (``light_curves.draw_light_curve``) at the distinct times, so rows of
one transit share one value of s. Their variance is k(0) = Σ_m σ_m².

Truth
-----
Every class reports the same keys, NaN where they do not apply: ``variability_class``, ``numax``,
``dnu`` [d⁻¹], ``amplitude`` (rms of the main mode, or the largest semi-amplitude A), ``frequency``
and ``linewidth`` [d⁻¹] (the oscillation frequency ν and linewidth Γ of the main mode: its poles),
``Q`` (∞ for coherent signals), and the band ratios ``ratio_BP``, ``ratio_RP``. Class-specific
parameters follow, prefixed by the class name.

Symbols
-------
=================  ========  ===================================================================
code               math      meaning
=================  ========  ===================================================================
``t``              t_i       time of row i [d]
``band``           b_i       band code of row i (0 = G, 1 = BP, 2 = RP)
``band_ratio``     r_b       amplitude in band b relative to G
``sigma``          σ         rms of an SHO term (relative flux)
``frequency``      ν         oscillation frequency [d⁻¹]
``linewidth``      Γ         linewidth [d⁻¹]; lifetime 1/(πΓ)
``Q``              Q         quality factor √((ν/Γ)² + ¼); mode lifetime Q ρ / π
``amplitudes``     A_k       semi-amplitudes of coherent sinusoids (relative flux)
``phases``         φ_k       their phases [rad]
=================  ========  ===================================================================

Reference: the model and the code (notes/model), Chapter B2, "What the simulator draws".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from celerite2 import terms

from ..conventions import one_sided_psd
from ..stars.solar_like import (
    SolarLikeStar,
    large_separation,
    nested_template_modes,
    nested_template_variance,
)
from ..stars.star_model import GRANULATION_Q, SHOMode, kernel_from_modes
from .light_curves import draw_light_curve

CLASSES = ("solar_like", "mode", "constant")
"""The model's variability classes, as written in ``variability_class`` of truth files."""

MISSPECIFIED_CLASSES = ("sinusoid", "long_period")
"""Signals the simulator draws that the model does not contain (misspecification tests)."""

SIMULATED_CLASSES = CLASSES + MISSPECIFIED_CLASSES
"""Every class the simulator can draw."""

PULSATION_BAND_RATIO = (1.0, 1.4, 0.8)
"""Rough (G, BP, RP) amplitude ratios of red-giant pulsations; Teff-dependent ratios come with the
population (M4.4)."""

NAN = float("nan")


@runtime_checkable
class Signal(Protocol):
    """What every variability class provides. See the module docstring."""

    variability_class: str
    band_ratio: tuple[float, float, float]

    def draw(self, t, band, rng) -> np.ndarray:
        """Signal at rows (t_i, b_i), relative flux."""
        ...

    def truth(self) -> dict:
        """Parameters for the truth table (common keys, then class-specific ones)."""
        ...


def _check_ratio(ratio) -> tuple[float, float, float]:
    r = tuple(float(x) for x in ratio)
    if len(r) != 3 or r[0] != 1.0 or min(r) < 0:
        raise ValueError(f"band_ratio must be (1, r_BP, r_RP) with r ≥ 0, got {ratio}")
    return r


def _scale(s_g: np.ndarray, band, ratio) -> np.ndarray:
    return s_g * np.asarray(ratio)[np.asarray(band, dtype=np.int64)]


def _draw_gp(model, t, rng) -> np.ndarray:
    """Exact GP draw at the distinct times of ``t``, expanded back to every row."""
    t = np.asarray(t, float)
    if t.size == 0:
        return np.zeros(0)
    times, inverse = np.unique(t, return_inverse=True)
    return draw_light_curve(model, times, rng=rng)[inverse]


def _common(cls, ratio, *, numax=NAN, dnu=NAN, amplitude=NAN, mode=None, Q=NAN, frequency=NAN,
            linewidth=NAN) -> dict:
    """The keys every class reports; ``mode`` (an ``SHOMode``) gives ν, Γ and Q at once."""
    if mode is not None:
        frequency, linewidth, Q = mode.oscillation_frequency, mode.linewidth, mode.Q
    return dict(variability_class=cls, numax=numax, dnu=dnu, amplitude=amplitude,
                frequency=frequency, linewidth=linewidth, Q=Q, ratio_BP=ratio[1],
                ratio_RP=ratio[2])


class _GaussianProcess:
    """Shared ``StarModel`` methods for GP signals (``kernel_terms`` defined by each class)."""

    def kernel(self):
        return kernel_from_modes(self.kernel_terms())

    def psd(self, f):
        return one_sided_psd(self.kernel(), f)

    @property
    def variance(self) -> float:
        """k(0) = Σ σ_m², the variance of the G-band signal."""
        return float(sum(m.sigma ** 2 for m in self.kernel_terms()))


@dataclass(frozen=True)
class SolarLikeSignal(_GaussianProcess):
    """Solar-like oscillations: the template star of ``stars.solar_like``."""

    star: SolarLikeStar
    band_ratio: tuple = PULSATION_BAND_RATIO
    variability_class: str = field(default="solar_like", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))

    def kernel_terms(self):
        return self.star.kernel_terms()

    @property
    def params(self):
        return self.star.params

    def draw(self, t, band, rng) -> np.ndarray:
        return _scale(_draw_gp(self, t, rng), band, self.band_ratio)

    def truth(self) -> dict:
        s = self.star
        return {**_common(self.variability_class, self.band_ratio, numax=s.numax, dnu=s.dnu,
                          amplitude=s.amp, mode=SHOMode(s.amp, 1.0 / s.numax, s.Q)),
                "solar_like_side_amp": s.side_amp, "solar_like_gran_amp": s.gran_amp,
                "solar_like_n_side": s.n_side, "solar_like_dnu_factor": s.dnu_factor}


@dataclass(frozen=True)
class ModeSignal(_GaussianProcess):
    """One mode in (σ, ν, Γ): coherent on Γ = 0, red noise on ν = 0 (module docstring)."""

    sigma: float
    frequency: float
    linewidth: float
    band_ratio: tuple = PULSATION_BAND_RATIO
    variability_class: str = field(default="mode", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))
        for name in ("sigma", "frequency", "linewidth"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (self.sigma >= 0 and self.frequency >= 0 and self.linewidth >= 0):
            raise ValueError(f"need σ, ν, Γ ≥ 0; got {self}")
        if self.frequency == 0 and self.linewidth == 0:
            raise ValueError("ν and Γ cannot both be 0")

    @property
    def coherent(self) -> bool:
        return self.linewidth == 0

    def kernel_terms(self):
        if self.coherent:
            raise ValueError("a coherent mode (Γ = 0) has no SHO term; use kernel()")
        return (SHOMode.from_pole(self.sigma, self.frequency, self.linewidth),)

    def kernel(self):
        if self.coherent:          # σ² cos 2πντ, the Γ → 0 limit
            return terms.ComplexTerm(a=self.sigma**2, b=0.0, c=0.0, d=2 * np.pi * self.frequency)
        return kernel_from_modes(self.kernel_terms())

    @property
    def variance(self) -> float:
        return self.sigma**2

    @property
    def params(self):
        return dict(sigma=self.sigma, frequency=self.frequency, linewidth=self.linewidth)

    def draw(self, t, band, rng) -> np.ndarray:
        if not self.coherent:
            return _scale(_draw_gp(self, t, rng), band, self.band_ratio)
        # exact draw of the coherent limit: Gaussian cos and sin coefficients of variance σ²
        alpha, beta = self.sigma * rng.standard_normal(2)
        phase = 2 * np.pi * self.frequency * np.asarray(t, float)
        return _scale(alpha * np.cos(phase) + beta * np.sin(phase), band, self.band_ratio)

    def truth(self) -> dict:
        if self.coherent:
            return _common(self.variability_class, self.band_ratio, amplitude=self.sigma,
                           frequency=self.frequency, linewidth=0.0, Q=math.inf)
        return _common(self.variability_class, self.band_ratio, amplitude=self.sigma,
                       mode=self.kernel_terms()[0])


@dataclass(frozen=True)
class SinusoidSignal:
    """Sum of coherent sinusoids Σ A_k sin(2π ν_k t + φ_k)."""

    frequencies: tuple
    amplitudes: tuple
    phases: tuple
    band_ratio: tuple = PULSATION_BAND_RATIO
    variability_class: str = field(default="sinusoid", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))
        for name in ("frequencies", "amplitudes", "phases"):
            object.__setattr__(self, name, tuple(float(x) for x in np.atleast_1d(getattr(self, name))))
        k = len(self.frequencies)
        if k == 0 or len(self.amplitudes) != k or len(self.phases) != k:
            raise ValueError("frequencies, amplitudes and phases need the same, non-zero length")
        if min(self.frequencies) <= 0 or min(self.amplitudes) < 0:
            raise ValueError("frequencies must be positive and amplitudes non-negative")

    def signal(self, t) -> np.ndarray:
        """s(t) in G, deterministic."""
        t = np.asarray(t, float)[..., None]
        f, a, p = (np.asarray(x) for x in (self.frequencies, self.amplitudes, self.phases))
        return np.sum(a * np.sin(2 * np.pi * f * t + p), axis=-1)

    def draw(self, t, band, rng=None) -> np.ndarray:
        return _scale(self.signal(t), band, self.band_ratio)

    def truth(self) -> dict:
        k = int(np.argmax(self.amplitudes))
        out = _common(self.variability_class, self.band_ratio, amplitude=self.amplitudes[k],
                      frequency=self.frequencies[k], linewidth=0.0, Q=math.inf)
        out["sinusoid_n"] = len(self.frequencies)
        return out


@dataclass(frozen=True)
class LongPeriodSignal(_GaussianProcess):
    """Red noise (one low-Q SHO) plus an optional coherent sinusoid: Miras and semi-regulars."""

    sigma: float
    period: float
    Q: float = GRANULATION_Q
    sinusoid_frequency: float = NAN
    sinusoid_amplitude: float = 0.0
    sinusoid_phase: float = 0.0
    band_ratio: tuple = PULSATION_BAND_RATIO
    variability_class: str = field(default="long_period", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))
        SHOMode(self.sigma, self.period, self.Q)
        if self.sinusoid_amplitude and not self.sinusoid_frequency > 0:
            raise ValueError("a sinusoid needs a positive frequency")

    def kernel_terms(self):
        return (SHOMode(self.sigma, self.period, self.Q),)

    @property
    def params(self):
        return dict(sigma=self.sigma, period=self.period, Q=self.Q,
                    sinusoid_frequency=self.sinusoid_frequency,
                    sinusoid_amplitude=self.sinusoid_amplitude, sinusoid_phase=self.sinusoid_phase)

    def draw(self, t, band, rng) -> np.ndarray:
        s = _draw_gp(self, t, rng)
        if self.sinusoid_amplitude:
            s = s + self.sinusoid_amplitude * np.sin(
                2 * np.pi * self.sinusoid_frequency * np.asarray(t, float) + self.sinusoid_phase)
        return _scale(s, band, self.band_ratio)

    def truth(self) -> dict:
        out = _common(self.variability_class, self.band_ratio, amplitude=self.sigma,
                      mode=self.kernel_terms()[0])
        out.update(long_period_sinusoid_frequency=self.sinusoid_frequency,
                   long_period_sinusoid_amplitude=self.sinusoid_amplitude)
        return out


@dataclass(frozen=True)
class ConstantSignal:
    """No variability: the false-positive test."""

    band_ratio: tuple = (1.0, 1.0, 1.0)
    variability_class: str = field(default="constant", init=False)

    def draw(self, t, band, rng=None) -> np.ndarray:
        return np.zeros(np.shape(t), float)

    def truth(self) -> dict:
        return _common(self.variability_class, _check_ratio(self.band_ratio), amplitude=0.0)


@dataclass(frozen=True)
class NestedTemplateSignal(_GaussianProcess):
    """The nested template (module docstring): total rms A, central mode (ν_c, Γ), shape s, Δν factor c; with
    ``lsp_sigma`` > 0, plus a long secondary period, one SHO term of rms σ_L, natural period P_L and quality Q_L, not
    scaled by A and seen in every band at the template's band ratios (T1.13; the model's ``NestedTemplateLSP``)."""

    amplitude: float
    frequency: float
    linewidth: float
    shape: float
    dnu_factor: float = 1.0
    band_ratio: tuple = PULSATION_BAND_RATIO
    lsp_sigma: float = 0.0
    lsp_period: float = 1000.0
    lsp_quality: float = 5.0
    variability_class: str = field(default="nested_template", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))
        for name in ("amplitude", "frequency", "linewidth", "shape", "dnu_factor", "lsp_sigma", "lsp_period",
                     "lsp_quality"):
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (self.lsp_sigma >= 0 and self.lsp_period > 0 and self.lsp_quality > 0):
            raise ValueError(f"need σ_L ≥ 0, P_L > 0, Q_L > 0; got {self}")
        if not (self.amplitude >= 0 and self.linewidth > 0 and self.frequency >= self.linewidth / 2
                and 0 <= self.shape <= 1 and self.dnu_factor > 0):
            raise ValueError(f"need A ≥ 0, Γ > 0, ν_c ≥ Γ/2, 0 ≤ s ≤ 1, c > 0; got {self}")
        if self.shape > 0 and self.frequency - self.dnu_factor * large_separation(self.frequency) <= 0:
            raise ValueError(f"a side mode would sit at a non-positive frequency: {self}")

    def kernel_terms(self):
        """The template's SHO terms, those of zero amplitude left out (s = 0: the central mode alone)."""
        sig, nu0, q = nested_template_modes(self.frequency, self.linewidth, self.amplitude, self.shape,
                                            self.dnu_factor)
        kept = tuple(SHOMode(s, 1.0 / f, qq) for s, f, qq in zip(sig, nu0, q, strict=True) if s > 0)
        if self.lsp_sigma > 0:
            kept = kept + (SHOMode(self.lsp_sigma, self.lsp_period, self.lsp_quality),)
        return kept or (SHOMode(0.0, 1.0 / self.frequency, self.frequency / self.linewidth),)

    @property
    def variance(self) -> float:
        return self.amplitude**2

    @property
    def params(self):
        out = dict(amplitude=self.amplitude, frequency=self.frequency, linewidth=self.linewidth,
                   shape=self.shape, dnu_factor=self.dnu_factor)
        if self.lsp_sigma > 0:
            out.update(lsp_sigma=self.lsp_sigma, lsp_period=self.lsp_period, lsp_quality=self.lsp_quality)
        return out

    def draw(self, t, band, rng) -> np.ndarray:
        if self.amplitude == 0 and self.lsp_sigma == 0:
            return np.zeros(np.shape(t), float)
        return _scale(_draw_gp(self, t, rng), band, self.band_ratio)

    def truth(self) -> dict:
        central = SHOMode(self.amplitude / nested_template_variance(self.shape) ** 0.5, 1.0 / self.frequency,
                          self.frequency / self.linewidth)
        return {**_common(self.variability_class, self.band_ratio, numax=self.frequency,
                          dnu=self.dnu_factor * large_separation(self.frequency), amplitude=central.sigma,
                          mode=central),
                "nested_template_total_rms": self.amplitude, "nested_template_shape": self.shape,
                "nested_template_dnu_factor": self.dnu_factor,
                **({"lsp_sigma": self.lsp_sigma, "lsp_period": self.lsp_period, "lsp_quality": self.lsp_quality}
                   if self.lsp_sigma > 0 else {})}
