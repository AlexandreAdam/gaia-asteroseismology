"""A solar-like oscillator: radial modes spaced by the large separation, plus granulation.

A luminous red giant oscillates in modes near νmax, spaced by the large separation Δν. The toy
model keeps the radial modes k = −n,…,n at

    f_k = νmax + k Δν,          Δν = c_Δν · Δν(νmax)   (scaling relation, star-to-star factor c_Δν),

each an SHO term with quality factor Q and rms a (central mode) or a·r_side (others), plus a
granulation background: one critically damped term (Q = 1/√2) at the granulation frequency
b₁(νmax) with rms a·r_gran. ``SolarLikeStar`` is the star; ``solar_like_kernel`` builds the same
kernel at a trial νmax for the likelihood template, so data and model share one definition.

**The nested template** (lab notebook A18; milestone M10) joins the one-mode and solar-like signals in
one family. Its central mode has natural frequency ν_c and linewidth Γ (Q = ν_c/Γ); the side modes and
the granulation grow with a shape parameter s ∈ [0, 1],

    side modes  r_side s σ,     granulation  r_gran s σ,     σ = A / √(1 + 2n (r_side s)² + (r_gran s)²),

so that A is the total rms of the signal. s = 0 is one mode (the side and granulation terms vanish), s = 1
the template above with νmax = ν_c and central rms σ (``nested_template_modes``).

The template's two empirical relations are power laws fitted to red giants in µHz, evaluated
here in d⁻¹ through ``conventions``:

    Δν(νmax) = 0.263 · νmax^0.772           (Stello et al. 2009; ``large_separation``)
    b₁(νmax) = 0.317 · νmax^0.97            (Kallinger et al. 2014, first granulation component;
                                             ``granulation_frequency``)

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``numax``           νmax        frequency of maximum power [d⁻¹]
``amp`` / ``a``     a           rms of the central mode (units of the light curve)
``Q``               Q           mode quality factor; coherence time Q / (π f)
``side_amp``        r_side      rms of the side modes relative to a
``gran_amp``        r_gran      rms of the granulation relative to a
``n_side``          n           side modes on each side of νmax
``dnu_factor``      c_Δν        scatter about the Δν(νmax) scaling relation
``dnu``             Δν          large separation [d⁻¹]
``b1``              b₁          characteristic granulation frequency [d⁻¹]
``mode_freqs``      f_k         mode frequencies [d⁻¹]
``nu_c``            ν_c         natural frequency of the nested template's central mode [d⁻¹]
``linewidth``       Γ           its linewidth ν_c / Q [d⁻¹]
``amplitude``       A           total rms of the nested template's signal
``shape``           s           how much of the solar-like template is present, 0 … 1
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B2, "Solar-like oscillations: the template".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from celerite2 import terms

from ..conventions import PER_DAY_PER_MICROHERTZ, one_sided_psd
from .star_model import GRANULATION_Q, SHOMode, kernel_from_modes


def large_separation(numax):
    """Δν from νmax [d⁻¹] (Stello et al. 2009 fit, made in µHz). Plain arithmetic: numpy or JAX."""
    return PER_DAY_PER_MICROHERTZ * 0.263 * (numax / PER_DAY_PER_MICROHERTZ) ** 0.772


def granulation_frequency(numax):
    """Characteristic granulation frequency b₁ from νmax [d⁻¹] (Kallinger et al. 2014)."""
    return PER_DAY_PER_MICROHERTZ * 0.317 * (numax / PER_DAY_PER_MICROHERTZ) ** 0.97


def template_modes(f, a, Q, side_amp=0.7, gran_amp=0.5, n_side=1, dnu_factor=1.0):
    """The template's terms at trial νmax ``f`` as three tuples (σ, ν₀, Q): radial modes at
    f + j c Δν(f), j = −n…n, then granulation (if ``gran_amp`` > 0). Plain arithmetic, so the same
    list builds the simulator's celerite kernel and the inference's JAX kernel."""
    dnu = dnu_factor * large_separation(f)
    js = range(-n_side, n_side + 1)
    sig = [a * (1.0 if j == 0 else side_amp) for j in js]
    nu0 = [f + j * dnu for j in js]
    q = [Q for _ in js]
    if gran_amp > 0:
        sig.append(gran_amp * a)
        nu0.append(granulation_frequency(f))
        q.append(GRANULATION_Q)
    return tuple(sig), tuple(nu0), tuple(q)


def nested_template_variance(shape, side_amp=0.7, gran_amp=0.5, n_side=1):
    """k(0)/σ² of the nested template at shape s: 1 + 2n (r_side s)² + (r_gran s)². Numpy or JAX."""
    return 1.0 + 2 * n_side * (side_amp * shape) ** 2 + (gran_amp * shape) ** 2


def nested_template_modes(nu_c, linewidth, amplitude, shape, dnu_factor=1.0, side_amp=0.7, gran_amp=0.5,
                          n_side=1):
    """The nested template's terms as three tuples (σ, ν₀, Q) (module docstring): radial modes at
    ν_c + j c Δν(ν_c), j = −n…n, then granulation. Every term is present (an amplitude may be 0), so the
    list has one length under JAX. Plain arithmetic: numpy or JAX."""
    sigma = amplitude / nested_template_variance(shape, side_amp, gran_amp, n_side) ** 0.5
    q = nu_c / linewidth
    dnu = dnu_factor * large_separation(nu_c)
    js = range(-n_side, n_side + 1)
    sig = [sigma * (1.0 if j == 0 else side_amp * shape) for j in js] + [gran_amp * shape * sigma]
    nu0 = [nu_c + j * dnu for j in js] + [granulation_frequency(nu_c)]
    quality = [q for _ in js] + [GRANULATION_Q]
    return tuple(sig), tuple(nu0), tuple(quality)


@dataclass
class SolarLikeStar:
    """Radial modes at νmax + kΔν and granulation (``StarModel``); see the module docstring."""

    numax: float               # d^-1
    amp: float                 # rms of the central mode [mag]
    Q: float                   # mode quality factor (coherence ~ Q / (pi f) days)
    side_amp: float = 0.7      # rms of the nu_max +- Delta nu modes, relative
    gran_amp: float = 0.5      # rms of the granulation background, relative
    n_side: int = 1
    dnu_factor: float = 1.0    # star-to-star scatter about the Delta nu scaling relation

    @property
    def dnu(self):
        return self.dnu_factor * large_separation(self.numax)

    @property
    def mode_freqs(self):
        k = np.arange(-self.n_side, self.n_side + 1)
        return self.numax + k * self.dnu

    def kernel_terms(self):
        """Radial modes at νmax + kΔν, then granulation (``StarModel`` protocol)."""
        modes = [SHOMode(self.amp * (1.0 if j == self.n_side else self.side_amp), 1.0 / f, self.Q)
                 for j, f in enumerate(self.mode_freqs)]
        if self.gran_amp > 0:
            modes.append(SHOMode(self.gran_amp * self.amp, 1.0 / granulation_frequency(self.numax),
                                 GRANULATION_Q))
        return tuple(modes)

    def kernel(self):
        return kernel_from_modes(self.kernel_terms())

    @property
    def params(self):
        return dict(numax=self.numax, amp=self.amp, Q=self.Q, side_amp=self.side_amp,
                    gran_amp=self.gran_amp, n_side=self.n_side, dnu_factor=self.dnu_factor,
                    dnu=float(self.dnu))

    def psd(self, f):
        return one_sided_psd(self.kernel(), f)


def solar_like_kernel(f, a, Q, side_amp=0.7, gran_amp=0.5, n_side=1, dnu_factor=1.0):
    """Template kernel at trial νmax ``f`` (celerite2): the terms of ``template_modes``. Used by the
    pre-evidence pipeline (``gaussian_process_likelihood``); the evidences build the same terms in JAX
    (``star_inference.signal_models.SolarLike``)."""
    k = None
    for s, nu0, q in zip(*template_modes(f, a, Q, side_amp, gran_amp, n_side, dnu_factor),
                         strict=True):
        term = terms.SHOTerm(sigma=s, rho=1.0 / nu0, Q=q)
        k = term if k is None else k + term
    return k
