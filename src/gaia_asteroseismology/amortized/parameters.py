"""The parameter space of the per-star posterior: θ ↔ φ = T(θ) (M10.4; lab notebook A19).

The posterior head works in standardized, unbounded coordinates φ = T(θ), one per inferred parameter, fixed from the
training prior so that the prior is of order one in every coordinate:

    amplitude   φ = (log₁₀ A − m_A) / h_A                     (log-uniform A: φ uniform on [−1, 1])
    frequency   φ = (log₁₀ ν_c − m_ν) / h_ν
    linewidth   φ = (log₁₀ Q − m_Q) / h_Q,  Q = ν_c / Γ       (the coherence, not Γ itself)
    shape       φ = logit(s) / κ,  κ = 1.8                    (uniform s: φ ≈ unit logistic)
    dnu_factor  φ = (log₁₀ c − μ_c) / (3 s_c)
    ratio_bp    φ = (log₁₀ r_BP − log₁₀ r_BP^law) / (3 s_r / ln 10)     (the band ratios, lab notebook A27: centred on
    ratio_rp    φ = (log₁₀ r_RP − log₁₀ r_RP^law) / (3 s_r / ln 10)      the law at 4000 K, three times their scatter)

with m, h the centre and half-width of each log-uniform range. The map is triangular (Q uses ν_c), so

    log |∂φ/∂θ| = Σ_i log |∂φ_i/∂θ_i|,

and a density in φ becomes one in θ by adding it (``ParameterSpace.log_jacobian``). Which parameters are inferred is a
choice: the one-mode slice ``ONE_MODE`` infers (A, ν_c, Γ) and the two band ratios, ``TEMPLATE`` all seven: the ratios are
each star's parameters (A27), inferred so that importance sampling needs no integral over them in the likelihood.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           physical parameters (``stream.PARAMS`` order) [d⁻¹ for ν_c, Γ]
``phi``             φ           standardized coordinates of the inferred parameters
``centres``         m           centre of each coordinate before scaling
``scales``          h           half-width (scale) of each coordinate
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B9, "The training data"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapter A19.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..simulation.template_prior import TemplatePrior
from ..stars.band_ratios import DEFAULT_SCATTER, ratio_law
from .stream import PARAMS

LOGIT_SCALE = 1.8
ONE_MODE_SIGNAL = ("amplitude", "frequency", "linewidth")          # the signal's own (the benchmarks' 3-D heads)
RATIOS = ("ratio_bp", "ratio_rp")
ONE_MODE = ONE_MODE_SIGNAL + RATIOS
RATIO_REFERENCE_TEFF = 4000.0
TEMPLATE = PARAMS


def _log_range(lo, hi):
    a, b = np.log10(lo), np.log10(hi)
    return float((a + b) / 2), float((b - a) / 2)


@dataclass(frozen=True)
class ParameterSpace:
    """θ ↔ φ for a chosen subset of the template's parameters (module docstring)."""

    names: tuple
    centres: tuple
    scales: tuple

    @classmethod
    def from_prior(cls, names=ONE_MODE, prior: TemplatePrior | None = None):
        prior = prior or TemplatePrior()
        p_lo, p_hi = prior.period_range
        table = {"amplitude": _log_range(*prior.amplitude_range), "frequency": _log_range(1 / p_hi, 1 / p_lo),
                 "linewidth": _log_range(*prior.q_range), "shape": (0.0, LOGIT_SCALE),
                 "dnu_factor": (prior.log10_dnu_factor[0], 3 * prior.log10_dnu_factor[1])}
        law = np.log10(ratio_law(RATIO_REFERENCE_TEFF))
        width = 3 * DEFAULT_SCATTER / np.log(10.0)
        table.update({"ratio_bp": (float(law[1]), width), "ratio_rp": (float(law[2]), width)})
        unknown = set(names) - set(table)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}; choose from {PARAMS}")
        names = tuple(n for n in PARAMS if n in names)              # always in stream order
        return cls(names, tuple(table[n][0] for n in names), tuple(table[n][1] for n in names))

    @property
    def dim(self) -> int:
        return len(self.names)

    def _raw(self, theta):
        """The unscaled coordinate of each inferred parameter, and its derivative, from θ (…, len(PARAMS))."""
        th = {n: theta[..., i] for i, n in enumerate(PARAMS)}
        ln10 = jnp.log(10.0)
        out, der = [], []
        for n in self.names:
            if n == "linewidth":
                out.append(jnp.log10(th["frequency"] / th["linewidth"]))
                der.append(-1.0 / (th["linewidth"] * ln10))
            elif n == "shape":
                s = jnp.clip(th["shape"], 1e-6, 1 - 1e-6)
                out.append(jnp.log(s / (1 - s)))
                der.append(1.0 / (s * (1 - s)))
            else:
                out.append(jnp.log10(th[n]))
                der.append(1.0 / (th[n] * ln10))
        return jnp.stack(out, -1), jnp.stack(der, -1)

    def forward(self, theta):
        """φ (…, d) from θ (…, len(PARAMS)) in ``stream.PARAMS`` order."""
        raw, _ = self._raw(jnp.asarray(theta))
        return (raw - jnp.asarray(self.centres)) / jnp.asarray(self.scales)

    def log_jacobian(self, theta):
        """log |∂φ/∂θ| of the inferred parameters (…,)."""
        _, der = self._raw(jnp.asarray(theta))
        return jnp.sum(jnp.log(jnp.abs(der)) - jnp.log(jnp.asarray(self.scales)), -1)

    def inverse(self, phi) -> dict:
        """The inferred parameters, by name, from φ (…, d) (the linewidth needs the frequency: inferred, always with it)."""
        raw = jnp.asarray(phi) * jnp.asarray(self.scales) + jnp.asarray(self.centres)
        r = {n: raw[..., i] for i, n in enumerate(self.names)}
        out = {}
        for n in self.names:
            if n == "linewidth":
                out[n] = 10 ** r["frequency"] / 10 ** r[n]
            elif n == "shape":
                out[n] = jax.nn.sigmoid(r[n])
            else:
                out[n] = 10 ** r[n]
        return out
