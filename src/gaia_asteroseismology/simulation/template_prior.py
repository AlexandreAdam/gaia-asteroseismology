"""The training prior of the nested template: broad draws of θ = (A, ν_c, Γ, s, c) (lab notebook A18; M10.1a).

The amortized design trains its networks on simulations drawn from a prior that must *contain* every population
fitted later, not resemble one (A18, "The prior: three distributions"). This module is that prior for the signal
of one star, the nested template of ``stars.solar_like`` (``simulation.waveforms.NestedTemplateSignal``):

    log A ~ U(log A_lo, log A_hi),          the total rms, reaching far below Gaia's noise;
    log P ~ U(log P_lo, log P_hi),          ν_c = 1/P, the central mode's natural frequency;
    log Q ~ U(log Q_lo, log Q_hi),          Γ = ν_c / Q, from Q = ½ (red noise) to near-coherent;
    s ~ U(s_lo, s_hi),                      the shape, one mode (0) to solar-like (1); [0, 1] by default,
                                            [0, 0] for the one-mode slice;
    n = ν_c/Δν, the number of orders between modes, with u = log₁₀(n − 1) and φ_n = (u − m_n)/h_n drawn from
    e^{−|φ_n|⁴} (lab notebook A28, A30): a flat core over n ∈ [n_lo, n_hi], smooth shoulders, and n > 1 (the side
    modes at positive frequency) at φ_n = −∞. The template keeps c = Δν/Δν_SR(ν_c) = ν_c/(n Δν_SR(ν_c)).

No scaling relation is in this prior: n does not follow Δν_SR or any law, so every Δν law the population may fit, the
one measured with *Kepler* included, lies inside it (A30, "the training prior covers every population").

Every draw is valid: n > 1 puts every side mode at a positive frequency (ν_c − Δν > 0), so no draw is rejected. The
super-Gaussian is drawn by rejection from the uniform on |φ| ≤ ``PHI_MAX`` (beyond it e^{−|φ|⁴} < 10⁻¹⁰), accepted with
probability e^{−|φ|⁴}. Draws do not depend on the star yet: the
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
``orders_range``    n_lo, n_hi  the core of n = ν_c/Δν (φ_n = ∓1)
``n``               n           orders between modes, ν_c/Δν
``shape_range``     s_lo, s_hi  range of s
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data", and Chapter B2, "One family: the
nested template"; the lab notebook (notes/lab_notebook), Chapter A18, "What is inferred: one model, classes as regions",
and Chapter A30, "The Δν prior in orders".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stars.solar_like import large_separation
from .waveforms import NestedTemplateSignal

PARAMETERS = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor")
ORDERS_EXPONENT = 4.0           # the super-Gaussian's p (A28)
PHI_MAX = 2.2


def super_gaussian(rng, n: int, p: float = ORDERS_EXPONENT) -> np.ndarray:
    """n draws of φ ~ e^{−|φ|^p} (module docstring)."""
    out = np.empty(0)
    while out.size < n:
        phi = rng.uniform(-PHI_MAX, PHI_MAX, 2 * (n - out.size) + 16)
        out = np.concatenate([out, phi[rng.random(phi.size) < np.exp(-np.abs(phi) ** p)]])
    return out[:n]


def orders_coordinate(orders_range) -> tuple:
    """(m_n, h_n): the centre and half-width of u = log₁₀(n − 1) over the core of n."""
    a, b = np.log10(orders_range[0] - 1.0), np.log10(orders_range[1] - 1.0)
    return float((a + b) / 2), float((b - a) / 2)


@dataclass(frozen=True)
class TemplatePrior:
    """The training prior of the nested template (module docstring)."""

    amplitude_range: tuple = (1e-5, 0.3)
    period_range: tuple = (2.0, 1000.0)
    q_range: tuple = (0.5, 1e4)
    orders_range: tuple = (1.2, 15.0)
    shape_range: tuple = (0.0, 1.0)

    def __post_init__(self):
        a, p, q = self.amplitude_range, self.period_range, self.q_range
        n = self.orders_range
        if not (0 < a[0] < a[1] and 0 < p[0] < p[1] and 0.5 <= q[0] < q[1] and 1 < n[0] < n[1]
                and 0 <= self.shape_range[0] <= self.shape_range[1] <= 1):
            raise ValueError("need 0 < A_lo < A_hi, 0 < P_lo < P_hi, ½ ≤ Q_lo < Q_hi, 1 < n_lo < n_hi, 0 ≤ s_lo ≤ s_hi ≤ 1")

    def sample(self, n: int, rng) -> dict:
        """n draws, as arrays named by ``PARAMETERS``."""
        def log_uniform(lo, hi):
            return np.exp(rng.uniform(np.log(lo), np.log(hi), n))

        amplitude = log_uniform(*self.amplitude_range)
        frequency = 1.0 / log_uniform(*self.period_range)
        q = log_uniform(*self.q_range)
        shape = rng.uniform(*self.shape_range, n)
        m, h = orders_coordinate(self.orders_range)
        orders = 1.0 + 10 ** (m + h * super_gaussian(rng, n))
        dnu_factor = frequency / (orders * large_separation(frequency))
        return dict(amplitude=amplitude, frequency=frequency, linewidth=frequency / q, shape=shape,
                    dnu_factor=dnu_factor)

    def draw(self, rng) -> NestedTemplateSignal:
        """One signal from the prior."""
        theta = {k: float(v[0]) for k, v in self.sample(1, rng).items()}
        return NestedTemplateSignal(**theta)
