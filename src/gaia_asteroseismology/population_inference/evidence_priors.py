"""The class priors of one star's evidences, from the population model and its Gaia L, Teff (design D6).

Before the population fit (M5b) the evidences use the simulator's own priors. With x = (m, l, τ) =
(log M, log L, log Teff) relative to the Sun, the scaling relations y = A x + b₀ + f + ε give the
star's log νmax and log Δν; given Gaia's l̂ (error σ_L) and τ̂ (σ_T) and the mass prior N(μ_M, σ_M²),

    log₁₀ νmax ~ N(μ, s²),     μ = A₀·(μ_M, l̂, τ̂) + b₀₀ + f₀,
                               s² = A₀₀² σ_M² + A₀₁² σ_L² + A₀₂² σ_T² + s₀²,

with a broad component of weight η and extra width |A₀₁| σ_out for luminosity outliers. The Δν factor
c = Δν / Δν_SR(νmax), with Δν_SR = 0.263 µHz (νmax/µHz)^0.772 the template's relation, is
log₁₀ c = (A₁ − 0.772 A₀)·x + const + (ε₁ − 0.772 ε₀), Gaussian in the same way. The amplitude
prior is the population's relation with its Teff term evaluated at τ̂; for the one-mode class (drawn at
the star's non-seismic νmax, ``ModePopulation``) its centre is the relation at μ and its width the
generator's scatter plus the spread μ carries. The one-mode class's (ν, Γ) distribution is the
generator's own (regime fractions, period and Q ranges), the same for every star.

``PopulationPriors`` is the same as a callable of a star's ``Source``, the form the per-star pipeline
takes its priors in (``star_inference.evidence_pipeline``; picklable, for worker processes).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``L``, ``Teff``     L̂, T̂        Gaia luminosity [L☉] and temperature [K]
``A``, ``B0``       A, b₀       scaling relations (``scaling_relations``)
``hyper``           μ_M, σ_M, f, s, η   population hyperparameters
``SIG_L``, ``SIG_T``, ``SIG_OUT``  σ_L, σ_T, σ_out   Gaia errors and the outlier width [dex]
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BB, "The priors".
"""
from __future__ import annotations

import numpy as np

from ..conventions import PER_DAY_PER_MICROHERTZ
from ..star_inference.class_priors import AmplitudePrior, OneModePrior, SolarLikePrior
from .hierarchical_model import SIG_L, SIG_OUT, SIG_T
from .population_model import TEFF_KEPLER_BAND, PopulationModel, default_population
from .scaling_relations import B0, LOG_TEFF_SUN, A

DNU_SR_EXPONENT = 0.772
DNU_SR_LOG_COEFF = float(np.log10(0.263 * PER_DAY_PER_MICROHERTZ)
                         - DNU_SR_EXPONENT * np.log10(PER_DAY_PER_MICROHERTZ))
"""log₁₀ Δν_SR = DNU_SR_LOG_COEFF + 0.772 log₁₀ νmax, with frequencies in d⁻¹ (stars.solar_like)."""


def class_priors(population: PopulationModel, L: float, Teff: float) -> tuple[SolarLikePrior,
                                                                             OneModePrior]:
    """The solar-like and one-mode priors of a star with Gaia L [L☉] and Teff [K]."""
    h = population.hyper
    x_mean = np.array([h.mu_M, np.log10(L), np.log10(Teff) - LOG_TEFF_SUN])
    x_var = np.array([h.sig_M**2, SIG_L**2, SIG_T**2])
    mu = float(A[0] @ x_mean + B0[0] + h.f[0])
    s = float(np.sqrt(A[0] ** 2 @ x_var + h.s[0] ** 2))
    a_c = A[1] - DNU_SR_EXPONENT * A[0]
    mu_c = float(a_c @ x_mean + B0[1] + h.f[1] - DNU_SR_EXPONENT * (B0[0] + h.f[0])
                 - DNU_SR_LOG_COEFF)
    s_c = float(np.sqrt(a_c**2 @ x_var + h.s[1] ** 2 + DNU_SR_EXPONENT**2 * h.s[0] ** 2))
    rel = population.amplitude
    teff_term = rel.teff_exponent * np.log10(Teff / TEFF_KEPLER_BAND)
    solar = SolarLikePrior(log10_numax=(mu, s),
                           amplitude=AmplitudePrior(rel.log_a0 + teff_term, rel.slope, rel.scatter),
                           outlier_fraction=float(h.eta), outlier_sd=float(abs(A[0, 1]) * SIG_OUT),
                           log10_dnu_factor=(mu_c, s_c))
    centre = rel.log_a0 + teff_term + rel.slope * (mu - np.log10(PER_DAY_PER_MICROHERTZ))
    width = float(np.hypot(population.mode.amplitude_scatter, rel.slope * s))
    mode = population.mode
    one = OneModePrior(amplitude=AmplitudePrior(float(centre), 0.0, width),
                       period_range=tuple(mode.period_range), q_range=tuple(mode.q_range),
                       fractions=tuple(mode.fractions))
    return solar, one


class PopulationPriors:
    """``source ↦ class_priors(population, source.L, source.Teff)`` (module docstring)."""

    def __init__(self, population: PopulationModel | None = None):
        self.population = default_population() if population is None else population

    def __call__(self, source) -> tuple[SolarLikePrior, OneModePrior]:
        return class_priors(self.population, source.L, source.Teff)
