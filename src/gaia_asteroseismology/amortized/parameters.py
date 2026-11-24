"""The parameter space of the per-star posterior: θ ↔ φ = T(θ) (M10.4; lab notebook A19).

The posterior head works in standardized, unbounded coordinates φ = T(θ), one per inferred parameter, fixed from the
training prior so that the prior is of order one in every coordinate:

    amplitude   φ = (log₁₀ A − m_A) / h_A                     (log-uniform A: φ uniform on [−1, 1])
    frequency   φ = (log₁₀ ν_c − m_ν) / h_ν
    linewidth   φ = (log₁₀(Q − ½) − m_Q) / h_Q,  Q = ν_c / Γ  (the coherence, not Γ itself; Q = ½ at φ = −∞)
    shape       φ = logit(s) / κ,  κ = 1.8                    (uniform s: φ ≈ unit logistic)
    dnu_factor  φ = (log₁₀(n − 1) − m_n) / h_n,  n = ν_c / (c Δν_SR(ν_c))  (orders between modes; n = 1 at φ = −∞)
    ratio_bp    φ = (ln r_BP − ln r_BP^law(T_eff)) / s_r                (the band ratios, lab notebook A27: standardized
    ratio_rp    φ = (ln r_RP − ln r_RP^law(T_eff)) / s_r                 by each star's own prior)
    lsp_sigma   φ = (log₁₀ σ_L − m_σ) / h_σ                   (the LSP's rms, T1.13)
    lsp_frequency φ = (log₁₀ ν_L − m_L) / h_L                 (its natural frequency 1/P_L)
    lsp_quality φ = (log₁₀(Q_L − ½) − m_QL) / h_QL             (its quality, the limit ½ at −∞ as Q's)

The band ratios' prior is the star's own, ln r_b ~ N(ln r_b^law(T_eff), s_r²), so in φ it is exactly N(0, 1), the head's
reference distribution: a fresh head is already exact in the ratios, and the network learns only what the data add to
the prior (for most stars, nothing). The centre depends on the star's T_eff (the context; 4000 K when it is missing);
the scale does not, so the Jacobian is unchanged by it.

with m, h the centre and half-width of each range's core (``TemplatePrior.coordinates``: the prior is e^{−|φ|⁴} in these
coordinates, lab notebook A28). Q ≥ ½ is a physical limit (the critically damped
oscillator), not a range we chose: its coordinate puts it at −∞, so that no φ, and no smooth training prior's shoulder,
reaches past it (lab notebook A28). For Q ≫ ½ the coordinate is log₁₀ Q; Q's range in φ is [Q_lo, Q_hi] with
Q_lo − ½ at least ½ (Q = 1 at φ = −1, so that a smooth prior's lower shoulder spreads over ½ < Q < 1 rather than piling
up at ½). A log-uniform Q has in it the density ∝ 1 − ½/Q: a smooth tail toward −∞, no wall. The map is triangular (Q uses ν_c), so

    log |∂φ/∂θ| = Σ_i log |∂φ_i/∂θ_i|,

and a density in φ becomes one in θ by adding it (``ParameterSpace.log_jacobian``). Which parameters are inferred is a
choice: the one-mode slice ``ONE_MODE`` infers (A, ν_c, Γ) and the two band ratios, ``TEMPLATE`` all seven: the ratios are
each star's parameters (A27), inferred so that importance sampling needs no integral over them in the likelihood;
``TEMPLATE_LSP`` the seven and the LSP's three (T1.13's one model; its coordinates from a ``TemplatePrior(lsp=True)``);
``TEMPLATE_G_LSP`` the same without the band ratios, for a head trained on the G band alone, as the likelihood it
proposes for (2026-11-24: G only until the whole chain moves to three bands).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           physical parameters (``stream.PARAMS`` order) [d⁻¹ for ν_c, Γ]
``phi``             φ           standardized coordinates of the inferred parameters
``centres``         m           centre of each coordinate before scaling
``scales``          h           half-width (scale) of each coordinate
``teff``            T_eff       the star's temperature, which centres its band ratios' coordinates [K]
``Q_LIMIT``         ½           the quality factor's physical lower limit
``Q_CORE_OFFSET``   —           Q − ½ at φ = −1 when the prior's range reaches ½
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B7, "The training data"; how it was chosen: the lab notebook (notes/lab_notebook),
Chapters A19 and A28.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..simulation.template_prior import Q_CORE_OFFSET, Q_LIMIT, TemplatePrior  # noqa: F401  (Q_CORE_OFFSET re-exported)
from ..stars.band_ratios import DEFAULT_SCATTER, HC_OVER_K, PIVOTS, ratio_law
from ..stars.solar_like import large_separation
from .stream import PARAMS

LOGIT_SCALE = 1.8
ONE_MODE_SIGNAL = ("amplitude", "frequency", "linewidth")          # the signal's own (the benchmarks' 3-D heads)
RATIOS = ("ratio_bp", "ratio_rp")
ONE_MODE = ONE_MODE_SIGNAL + RATIOS
RATIO_REFERENCE_TEFF = 4000.0           # the ratios' centre when a star's T_eff is missing
LSP = ("lsp_sigma", "lsp_frequency", "lsp_quality")
TEMPLATE = tuple(n for n in PARAMS if n not in LSP)
TEMPLATE_LSP = TEMPLATE + LSP
TEMPLATE_G_LSP = tuple(n for n in TEMPLATE_LSP if n not in RATIOS)


def ln_ratio_law(teff):
    """ln (r_BP, r_RP) of the band-ratio law at T_eff (JAX; ``stars.band_ratios``), (…, 2); 4000 K where T_eff is
    missing or not positive."""
    t = jnp.where(jnp.isfinite(teff) & (teff > 0), teff, RATIO_REFERENCE_TEFF)
    x = HC_OVER_K / (jnp.asarray(PIVOTS) * t[..., None])
    g = x / -jnp.expm1(-x)
    return jnp.log(g[..., 1:] / g[..., :1])


@dataclass(frozen=True)
class ParameterSpace:
    """θ ↔ φ for a chosen subset of the template's parameters (module docstring)."""

    names: tuple
    centres: tuple
    scales: tuple

    @classmethod
    def from_prior(cls, names=ONE_MODE, prior: TemplatePrior | None = None):
        prior = prior or TemplatePrior()
        table = {**prior.coordinates(), "shape": (0.0, LOGIT_SCALE)}
        law = np.log(ratio_law(RATIO_REFERENCE_TEFF))
        table.update({"ratio_bp": (float(law[1]), DEFAULT_SCATTER), "ratio_rp": (float(law[2]), DEFAULT_SCATTER)})
        unknown = set(names) - set(table)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}; choose from {PARAMS}")
        names = tuple(n for n in PARAMS if n in names)              # always in stream order
        return cls(names, tuple(table[n][0] for n in names), tuple(table[n][1] for n in names))

    @property
    def dim(self) -> int:
        return len(self.names)

    def _raw(self, theta):
        """The unscaled coordinate of each inferred parameter, and its derivative, from θ (…, len(PARAMS)); a θ of the
        template's seven columns (before the LSP's) serves a space without the LSP."""
        th = {n: theta[..., i] for i, n in enumerate(PARAMS[: theta.shape[-1]])}
        ln10 = jnp.log(10.0)
        out, der = [], []
        for n in self.names:
            if n == "linewidth":
                q = th["frequency"] / th["linewidth"]
                out.append(jnp.log10(q - Q_LIMIT))
                der.append(-q / ((q - Q_LIMIT) * th["linewidth"] * ln10))
            elif n == "lsp_quality":
                out.append(jnp.log10(th[n] - Q_LIMIT))
                der.append(1.0 / ((th[n] - Q_LIMIT) * ln10))
            elif n == "shape":
                s = jnp.clip(th["shape"], 1e-6, 1 - 1e-6)
                out.append(jnp.log(s / (1 - s)))
                der.append(1.0 / (s * (1 - s)))
            elif n in RATIOS:
                out.append(jnp.log(th[n]))
                der.append(1.0 / th[n])
            elif n == "dnu_factor":
                orders = th["frequency"] / (th[n] * large_separation(th["frequency"]))
                out.append(jnp.log10(orders - 1.0))
                der.append(-orders / (th[n] * (orders - 1.0) * ln10))
            else:
                out.append(jnp.log10(th[n]))
                der.append(1.0 / (th[n] * ln10))
        return jnp.stack(out, -1), jnp.stack(der, -1)

    def centres_at(self, teff=None):
        """The centres, the ratios' at the star's T_eff (broadcast against θ's leading axes; None: the reference)."""
        centres = jnp.asarray(self.centres)
        if teff is None or not any(n in RATIOS for n in self.names):
            return centres
        law = ln_ratio_law(jnp.asarray(teff))                                  # (…, 2): ln r_BP, ln r_RP
        cols = [law[..., RATIOS.index(n)] if n in RATIOS else jnp.broadcast_to(centres[i], law.shape[:-1])
                for i, n in enumerate(self.names)]
        return jnp.stack(cols, -1)

    def forward(self, theta, teff=None):
        """φ (…, d) from θ (…, len(PARAMS)) in ``stream.PARAMS`` order, the ratios standardized by the prior at
        ``teff`` (…,)."""
        raw, _ = self._raw(jnp.asarray(theta))
        return (raw - self.centres_at(teff)) / jnp.asarray(self.scales)

    def log_jacobian(self, theta):
        """log |∂φ/∂θ| of the inferred parameters (…,)."""
        _, der = self._raw(jnp.asarray(theta))
        return jnp.sum(jnp.log(jnp.abs(der)) - jnp.log(jnp.asarray(self.scales)), -1)

    def inverse(self, phi, teff=None) -> dict:
        """The inferred parameters, by name, from φ (…, d) (the linewidth and the Δν factor need the frequency: inferred,
        always with them)."""
        raw = jnp.asarray(phi) * jnp.asarray(self.scales) + self.centres_at(teff)
        r = {n: raw[..., i] for i, n in enumerate(self.names)}
        out = {}
        for n in self.names:
            if n == "linewidth":
                out[n] = 10 ** r["frequency"] / (Q_LIMIT + 10 ** r[n])
            elif n == "lsp_quality":
                out[n] = Q_LIMIT + 10 ** r[n]
            elif n == "shape":
                out[n] = jax.nn.sigmoid(r[n])
            elif n in RATIOS:
                out[n] = jnp.exp(r[n])
            elif n == "dnu_factor":
                nu = 10 ** r["frequency"]
                out[n] = nu / ((1.0 + 10 ** r[n]) * large_separation(nu))
            else:
                out[n] = 10 ** r[n]
        return out
