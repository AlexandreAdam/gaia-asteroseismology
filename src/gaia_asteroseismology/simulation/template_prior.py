"""The training prior of the nested template: broad draws of θ = (A, ν_c, Γ, s, c) (lab notebook A18; M10.1a).

The amortized design trains its networks on simulations drawn from a prior that must *contain* every population
fitted later, not resemble one (A18, "The prior: three distributions"). This module is that prior for the signal
of one star, the nested template of ``stars.solar_like`` (``simulation.waveforms.NestedTemplateSignal``):

    log A ~ U(log A_lo, log A_hi),          the total rms, reaching far below Gaia's noise;
    log P ~ U(log P_lo, log P_hi),          ν_c = 1/P, the central mode's natural frequency;
    log Q ~ U(log Q_lo, log Q_hi),          Γ = ν_c / Q, from Q = ½ (red noise) to near-coherent;
    s ~ U(s_lo, s_hi),                      the shape, one mode (0) to solar-like (1); [0, 1] by default,
                                            [0, 0] for the one-mode slice;
    log₁₀ c ~ N(μ_c, s_c²),                 Δν = c Δν_SR(ν_c), broader than the solar-like prior's scatter.

The ranges keep every draw valid: with P ≤ 1000 d and c within ±3 s_c of μ_c (c ≤ 1.28, Δν ≤ 0.93 ν_c), every side mode sits at a positive
frequency (ν_c − c Δν_SR(ν_c) > 0), so no draw is rejected. Draws do not depend on the star yet: the
population-synthesis prior (M10.1b) will tie them to L, T_eff and the Galaxy. There is no point mass at A = 0 or at
s ∈ {0, 1}: the classes are regions of θ (A18, "Classes as regions").

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``amplitude``       A           total rms of the signal [relative flux]
``frequency``       ν_c         natural frequency of the central mode [d⁻¹]
``linewidth``       Γ           its linewidth ν_c / Q [d⁻¹]
``shape``           s           how much of the solar-like template is present, 0 … 1
``dnu_factor``      c           Δν / Δν_SR(ν_c)
``amplitude_range``  A_lo, A_hi  range of A
``period_range``    P_lo, P_hi  range of 1/ν_c [d]
``q_range``         Q_lo, Q_hi  range of the central mode's quality factor
``log10_dnu_factor``  μ_c, s_c  centre and scatter of log₁₀ c
``shape_range``     s_lo, s_hi  range of s
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B9, "The training data", and Chapter B2, "One family: the
nested template"; the lab notebook (notes/lab_notebook), Chapter A18, "What is inferred: one model, classes as regions".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.solar_like import large_separation
from .waveforms import NestedTemplateSignal

PARAMETERS = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor")


@dataclass(frozen=True)
class TemplatePrior:
    """The training prior of the nested template (module docstring)."""

    amplitude_range: tuple = (1e-5, 0.3)
    period_range: tuple = (2.0, 1000.0)
    q_range: tuple = (0.5, 1e4)
    log10_dnu_factor: tuple = (-0.043, 0.05)
    shape_range: tuple = (0.0, 1.0)

    def __post_init__(self):
        a, p, q = self.amplitude_range, self.period_range, self.q_range
        if not (0 < a[0] < a[1] and 0 < p[0] < p[1] and 0.5 <= q[0] < q[1] and self.log10_dnu_factor[1] > 0
                and 0 <= self.shape_range[0] <= self.shape_range[1] <= 1):
            raise ValueError("need 0 < A_lo < A_hi, 0 < P_lo < P_hi, ½ ≤ Q_lo < Q_hi, s_c > 0, 0 ≤ s_lo ≤ s_hi ≤ 1")
        mu, sd = self.log10_dnu_factor
        nu_lo, c_hi = 1.0 / p[1], 10 ** (mu + 3 * sd)
        if not nu_lo - c_hi * large_separation(nu_lo) > 0:
            raise ValueError("the longest period and the largest Δν factor would put a side mode at ν ≤ 0")

    def sample(self, n: int, rng) -> dict:
        """n draws, as arrays named by ``PARAMETERS``."""
        def log_uniform(lo, hi):
            return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

        mu, sd = self.log10_dnu_factor
        amplitude = log_uniform(*self.amplitude_range)
        frequency = 1.0 / log_uniform(*self.period_range)
        q = log_uniform(*self.q_range)
        shape = rng.uniform(*self.shape_range, n)
        dnu_factor = 10 ** np.clip(mu + sd * rng.standard_normal(n), mu - 3 * sd, mu + 3 * sd)
        return dict(amplitude=amplitude, frequency=frequency, linewidth=frequency / q, shape=shape,
                    dnu_factor=dnu_factor)

    def draw(self, rng) -> NestedTemplateSignal:
        """One signal from the prior."""
        theta = {k: float(v[0]) for k, v in self.sample(1, rng).items()}
        return NestedTemplateSignal(**theta)
