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
=================  =========================================================================
class              s(t)
=================  =========================================================================
``solar_like``     Gaussian process: radial modes at νmax + kΔν and granulation
                   (``stars.solar_like.SolarLikeStar``); stochastic, Q ~ 5–100
``sho``            Gaussian process: one stochastically driven damped oscillator with any rms σ,
                   frequency ν = 1/ρ and quality factor Q (also unphysical ones)
``sinusoid``       Σ_k A_k sin(2π ν_k t + φ_k): coherent, Q → ∞
``long_period``    Gaussian process: one low-Q SHO (red noise) of rms σ, period ρ, plus an
                   optional coherent A sin(2π ν t + φ) (Miras, semi-regulars)
``constant``       0
=================  =========================================================================

GP classes are exact draws (``light_curves.draw_light_curve``) at the distinct times, so rows of
one transit share one value of s. Their variance is k(0) = Σ_m σ_m².

Truth
-----
Every class reports the same keys, NaN where they do not apply: ``variability_class``, ``numax``,
``dnu`` [d⁻¹], ``amplitude`` (rms of the main mode, or the largest semi-amplitude A), ``frequency``
[d⁻¹] (of the main mode), ``Q`` (∞ for coherent signals), and the band ratios ``ratio_BP``,
``ratio_RP``. Class-specific parameters follow, prefixed by the class name.

Symbols
-------
=================  ========  ===================================================================
code               math      meaning
=================  ========  ===================================================================
``t``              t_i       time of row i [d]
``band``           b_i       band code of row i (0 = G, 1 = BP, 2 = RP)
``band_ratio``     r_b       amplitude in band b relative to G
``sigma``          σ         rms of an SHO term (relative flux)
``frequency``      ν         frequency [d⁻¹]; the SHO period is ρ = 1/ν
``Q``              Q         quality factor; mode lifetime Q ρ / π
``amplitudes``     A_k       semi-amplitudes of coherent sinusoids (relative flux)
``phases``         φ_k       their phases [rad]
=================  ========  ===================================================================

Reference: LaTeX math reference, section "Simulation: signals" (to be written in M6).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..conventions import one_sided_psd
from ..stars.solar_like import SolarLikeStar
from ..stars.star_model import GRANULATION_Q, SHOMode, kernel_from_modes
from .light_curves import draw_light_curve

CLASSES = ("solar_like", "sho", "sinusoid", "long_period", "constant")
"""Variability classes of the simulator, as written in ``variability_class`` of truth files."""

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


def _common(cls, ratio, *, numax=NAN, dnu=NAN, amplitude=NAN, frequency=NAN, Q=NAN) -> dict:
    return dict(variability_class=cls, numax=numax, dnu=dnu, amplitude=amplitude,
                frequency=frequency, Q=Q, ratio_BP=ratio[1], ratio_RP=ratio[2])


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
                          amplitude=s.amp, frequency=s.numax, Q=s.Q),
                "solar_like_side_amp": s.side_amp, "solar_like_gran_amp": s.gran_amp,
                "solar_like_n_side": s.n_side, "solar_like_dnu_factor": s.dnu_factor}


@dataclass(frozen=True)
class SHOSignal(_GaussianProcess):
    """One stochastically driven damped oscillator; any Q, including unphysical ones."""

    sigma: float
    frequency: float
    Q: float
    band_ratio: tuple = PULSATION_BAND_RATIO
    variability_class: str = field(default="sho", init=False)

    def __post_init__(self):
        object.__setattr__(self, "band_ratio", _check_ratio(self.band_ratio))
        SHOMode(self.sigma, 1.0 / self.frequency, self.Q)        # validates

    def kernel_terms(self):
        return (SHOMode(self.sigma, 1.0 / self.frequency, self.Q),)

    @property
    def params(self):
        return dict(sigma=self.sigma, frequency=self.frequency, Q=self.Q)

    def draw(self, t, band, rng) -> np.ndarray:
        return _scale(_draw_gp(self, t, rng), band, self.band_ratio)

    def truth(self) -> dict:
        return _common(self.variability_class, self.band_ratio, amplitude=self.sigma,
                       frequency=self.frequency, Q=self.Q)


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
                      frequency=self.frequencies[k], Q=math.inf)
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
                      frequency=1.0 / self.period, Q=self.Q)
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
